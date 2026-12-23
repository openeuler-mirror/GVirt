# flash_attention

## 功能概述

MHA/GQA 的 flash(在线 softmax)注意力算子,是 attention 的长序列版本:当 KV 运行期总长 `blockTables.shape[1] * blockSize`(即表运行期行宽,不取 block table 分配跨度)超过 host 侧 tile 阈值(`_tileSizeOfCachedKV`,默认 `MAX_KV_TILE_SIZE=8192`,`csrc/auto_tuner.h` 的 `MAX_KV_TILE_SIZE`)时,模型层路由到本算子(`csrc/model.cpp` 的 `ForwardAttnMHA`,flash 路由分支关键字 `XliteOpFlashAttention`)。KV 维按 `tileSizeOfCachedKV` 分块,AIC/AIV 流水地在每个 KV tile 上做 QK^T → 局部 softmax → SV,AIV 再用 online softmax 增量合并各 tile 的部分和,最终 `out = softmax(mask(QK^T)) · V` 与 attention 完全等价,但 qk workspace 只需一个 tile 的宽度。

## 输入输出参数

Python 侧调用(规范签名见 `xlite/_C.pyi` 的 `attention`,关键字参数 `enable_flash_attention: bool = False`、`tile_size_of_cached_kv: int = 8192`;置 `enable_flash_attention=True` 即路由到本算子。`tests/kernels/test_attention.py` 原生参数化 `flash ∈ {False, True}`,flash=True 一半即本算子的全量回归;`tests/kernels/test_attention_native_tail.py` 同样参数化 `flash ∈ {False, True}`(decode NaN 尾块场景),两者均直达本算子):

```python
attention(
    rt,
    qkv,
    k_cache,
    v_cache,
    output,
    query_start_loc,
    query_lens,
    cached_lens,
    block_tables,
    n_heads,
    n_kv_heads,
    head_dim,
    BLOCK_SIZE,
    batch,
    enable_flash_attention=True,
    tile_size_of_cached_kv=8192,
)
```

host 封装 `Attention(enableFlashAttention=true)` 分支 → `XliteOpFlashAttention`(`csrc/_C.cpp` 的 `Attention`(`enableFlashAttention=true` 分支)、`csrc/op.cpp` 的 `XliteOpFlashAttention`)。kernel 签名(`csrc/kernels/flash_attention.h` 的 `flash_attention_<dtype>` 入口,宏 `FLASH_ATTN_FUNC_DEFINE`):

```cpp
flash_attention_<dtype>(input, kCache, vCache, qk, sv, max, sum, lastMax, lastSum,
                        sync, output, queryStartLoc, queryLens, cachedLens, blockTables,
                        kCacheStride, vCacheStride, nHeads, nKVHeads, headSize,
                        blockSize, batch, blockTableStride, tileSizeOfCachedKV, zeroGm)
```

末尾的 `zeroGm` 与 attention 同源(host 自动提供的 `rt._attnZeroBuffer`),`AicHelper::Init` 用它把两份 L1B ping-pong 缓冲预填零,避免上一 tile 残留 K 数据导致 mmad NaN(nan bug 修复,见 attention 文档)。

| 参数 | 方向 | Shape | Dtype | 说明 |
|---|---|---|---|---|
| input (qkv) | 输入 | `[total_tokens, (nHeads+2*nKVHeads)*headSize]` | FP16/BF16 | 融合 QKV,只读 Q 段 |
| kCache / vCache | 输入 | `[numBlocks, blockSize, nKVHeads, headSize]` | FP16/BF16 | paged KV cache |
| qk | workspace | `[aicNum * XLITE_MAX_M0 * 2, tileSizeOfCachedKV]` | FP16/BF16 | 当前 KV tile 的 QK^T 分数,按核双缓冲 |
| sv | workspace | `[aicNum * XLITE_MAX_M0 * 2, headSize]` | FP16/BF16 | 当前 tile 的 softmax·V 部分和(未归一化),按核双缓冲 |
| max / sum | workspace | `[aivNum * XLITE_MAX_M0 * 2]` | FP32 | 当前 tile 每行的局部 max / Σexp,按核×subblock 双缓冲 |
| lastMax / lastSum | workspace | `[total_tokens, nHeads]` | FP32 | 跨 tile 的全局 max / Σexp(online softmax 状态) |
| sync | workspace | `[1, aivNum]` | INT32 | RingSync 跨核同步计数器(host Memset(0),见 `csrc/_C.cpp` 的 `Attention` flash 分支,关键字 `sync.Memset(0)`) |
| output | 输出 | `[total_tokens, nHeads * headSize]` | FP16/BF16 | 最终注意力输出 |
| queryStartLoc / queryLens / cachedLens | 输入 | `[batch]` | INT32 | 同 attention |
| blockTables | 输入 | `[rows >= batch, blockTableStride]` | INT32 | 逻辑块→物理块映射;持久化缓冲,行跨度为分配跨度(`blockTables.stride[0]`),行宽为每步运行期宽度 `shape[1]`,仅每行 lens 推导的有效前缀被读取(同 attention) |
| kCacheStride / vCacheStride | 标量 | - | uint32 | 同 attention:K/V cache 的 dim-0 跨度(元素数),host 传 `XTensor.stride[0]` |
| nHeads / nKVHeads / headSize / blockSize / batch / blockTableStride | 标量 | - | uint32 | 同 attention(blockTableStride 为表行跨度,仅用于行寻址) |
| tileSizeOfCachedKV | 标量 | - | uint32 | KV tile 长度,host 侧经 `csrc/op.h` 的 `static_assert(MAX_KV_TILE_SIZE <= MAX_SOFTMAX_PINGPONG_LEN)` 保证 `MAX_KV_TILE_SIZE(8192) ≤ MAX_SOFTMAX_PINGPONG_LEN`(10496 @C220 / 14592 @C310,issue #47),由 auto-tuner 在 8192 内选取 |
| zeroGm | 标量 | - | GM | host 自动提供的零缓冲(`rt._attnZeroBuffer`),非 Python API 参数;`AicHelper::Init` 用它预填零 L1B(见上文) |

## 支持的数据类型

| dtype | 实例化文件 | kernel 符号 |
|---|---|---|
| float16_t | `csrc/kernels/flash_attention_float16_t.cpp` | `flash_attention_float16_t` |
| bfloat16_t | `csrc/kernels/flash_attention_bfloat16_t.cpp` | `flash_attention_bfloat16_t` |

host 校验 qkv/qk/kCache/vCache/output dtype 一致(`csrc/op.cpp` 的 `XliteOpFlashAttention`,关键字 `EachXDtype`)。

## 实现原理

混合 AIC/AIV kernel,`KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2)`(`csrc/kernels/flash_attention.h` 的 `FlashAttention::Init`,关键字 `KERNEL_TYPE_MIX_AIC_1_2`)。相对 attention 的核心差异:任务空间多了 KV tile 维(`taskNum = queryNum * nKVHeads * kvNum`,`kvNum = ceil((cachedLen+queryLen)/tileSizeOfCachedKV)`,见 `csrc/kernels/flash_attention.h` 的 `RunAic`,关键字 `kvNum`),并且多出 AIV 的 **online softmax update** 阶段。

### 五级软件流水

每个 (query tile, kvHead, kv tile) 任务的执行顺序在时间上错开为:

1. AIC `RunAicQK`(复用 `AicHelper`,见 attention 文档;`kvOffset/kvLen` 表达 KV tile 窗口)→ `CrossCoreSetFlag<2, PIPE_FIX>(0)`(R15-2 换出,原 `ffts_cross_core_sync(PIPE_FIX, softmaxConfig)`)通知 AIV;
2. AIV 对 qk tile 做 `RunAivSoftmaxPingPong`(单趟版 softmax,行宽 tileSizeOfCachedKV ≤ MAX_SOFTMAX_PINGPONG_LEN,UB 常量校验见 `csrc/kernels/softmax_attn_aiv.h` 的 `static_assert` UB 校验块,关键字 `UB_SIZE`),同时把每行局部 max/sum 存到 `max/sum` workspace → `CrossCoreSetFlag<2, PIPE_MTE3>(2)`(原 `ffts_cross_core_sync(PIPE_MTE3, config)`);
3. AIC `CrossCoreWaitFlag(2)`(原 `wait_flag_dev(2)`)等 softmax 完成,`RunAicSV`(gqaScatter=false,紧凑写 sv,行距 headSize)算出 `Σ softmax_local(qk)·V` → `CrossCoreSetFlag<2, PIPE_FIX>(1)`;
4. AIV `CrossCoreWaitFlag(1)`(原 `wait_flag_dev(1)`)等 SV 完成,`RunAivSoftmaxUpdate` 把 sv/max/sum 并入 output/lastMax/lastSum。

相邻任务错峰:AIC 发起任务 i+1 的 QK 后回头做任务 i 的 SV;AIV 做完任务 i+1 的 softmax 后回头做任务 i 的 update(`csrc/kernels/flash_attention.h` 的 `RunAic`(关键字 `RunAicQK`/`RunAicSV`)与 `RunAiv`(关键字 `RunAivSoftmaxPingPong`/`RunAivSoftmaxUpdate`)),QK/SV 在 Cube、softmax/update 在 Vector 各自成流水。

### online softmax 合并(RunAivSoftmaxUpdate,softmax_attn_aiv.h 并入)

`RunAivSoftmaxUpdate`(`csrc/kernels/softmax_attn_aiv.h` 的 `RunAivSoftmaxUpdate`)实现标准 flash 在线归并,对每行:

```text
new_max = max(max_prev, max_curr)
scale_prev = exp(max_prev - new_max);  scale_curr = exp(max_curr - new_max)
new_sum = sum_prev*scale_prev + sum_curr*scale_curr
sv_out  = sv_prev*scale_prev + sv_curr*scale_curr
output  = sv_out / new_sum
```

要点:

- **首 tile 快路径**:`isFirstKvTile` 时直接把 sv/max/sum 拷到 output/lastMax/lastSum,无归并(`csrc/kernels/softmax_attn_aiv.h` 的 `RunAivSoftmaxUpdate`,关键字 `isFirstKvTile`)。注意 AIV 用的 `actualCalcSoftmaxLen = cachedLen + queryTaskStart + 1 - kvOffset`(clip 到 kvLen),行内 causal 位置在此长度内由 softmax 的 maskOff 机制处理。
- **精度**:sv 经 `ConvertInput` 升 fp32 参与归并,scale/sum 全程 fp32,最后 `ConvertOutput` 舍回 dtype;由于每次 update 都除以 new_sum,数值上等价于全局 softmax。
- **归一化时机**:非首 tile 的 update 每步都除 new_sum(而非最后一步才除,见 `csrc/kernels/softmax_attn_aiv.h` 的 `RunAivSoftmaxUpdate`,关键字 `Add<float, false>(newSumLt`,这样 output 始终保持归一化形态,lastSum/lastMax 记录未归一化的统计量。

### 跨核 RingSync

一个 query 块的连续 KV tile 会被 `totalIdx % block_num` 轮转分到不同核,而 update 需要读前一 tile 写入的 output/lastMax/lastSum。`RingSync`(`csrc/kernels/ring_sync.h`)用 GM 计数器解决:每核在 `sync[blockIdx*2+subBlockIdx]` 写递增 generation,做 update 前 `WaitPrevCore()` 自旋等待前一个核的 generation 到位;最后一个 tile 不再 `SetNextCore()`,收尾 `ResetPrevCore()` 清零供下次使用(`csrc/kernels/flash_attention.h` 的 `RunAiv`,RingSync 调用点关键字 `ringSync.WaitPrevCore`/`SetNextCore`/`ResetPrevCore`)。

### 任务分配与 GQA

- `queryTileSize = XLITE_MAX_M0 / headNumInGroup`(固定 m0=128,不分档),GQA 组内 query 头拼满 Cube 的 M 维(`csrc/kernels/flash_attention.h` 的 `RunAic`,关键字 `queryTileSize = XLITE_MAX_M0`)。
- AIV 按 `get_subblockid()` 把 `queryTaskLen * headNumInGroup` 行对半分给 2 个 subblock;max/sum workspace 因此按 `block_idx * M0 * 2 + subblock * M0` 布局(`csrc/kernels/flash_attention.h` 的 `FlashAttention::Init`,关键字 `block_idx * XLITE_MAX_M0`)。
- causal:每个 query tile 的 `calcLen = cachedLen + queryTaskStart + queryTaskLen`,整 tile 落在 calcLen 之外的 KV tile 直接跳过(`calcLen <= kvOffset` continue,见 `csrc/kernels/flash_attention.h` 的 `RunAic`,关键字 `calcLen <= kvOffset`)。

### 关键代码位置

- 主类与流水调度:`csrc/kernels/flash_attention.h` 的 `FlashAttention::RunAic` / `FlashAttention::RunAiv`
- QK/SV:`csrc/kernels/attention_aic_helper.h`(与 attention 共用;SV 的 flash 紧凑写分支见 `AicHelper::RunAicSV`,关键字 `gqaScatter=false` / `static_cast<int>(headSize)`)
- tile 内 softmax(ping-pong 单趟):`csrc/kernels/softmax_attn_aiv.h` 的 `RunAivSoftmaxPingPong`
- online softmax update:`csrc/kernels/softmax_attn_aiv.h` 的 `RunAivSoftmaxUpdate`
- 跨核同步:`csrc/kernels/ring_sync.h`
- host launch:`csrc/op.cpp` 的 `XliteOpFlashAttention`、workspace 分配 `csrc/_C.cpp` 的 `Attention`(`enableFlashAttention=true` 分支)、路由 `csrc/model.cpp` 的 `ForwardAttnMHA`

### 片上缓冲分配与占用汇总(AIC L1/L0A/L0B/L0C、AIV UB)

本算子是混合核(1 个 AIC + 2 个 AIV subblock),AIC 与 AIV 两级各自排布。AIC 侧与 attention 共用 `AicHelper`(`csrc/kernels/attention_aic_helper.h` 的 `AicHelper::Init`):L1 上 `l1aBuf`(A1)/`l1bBuf`(B1)连续累进、各两份乒乓;L0A/L0B/L0C 物理独立、各从偏移 0 起排,`l0aBuf[1]` 置于 `l0aSvBytes` 偏移(QK 的 Q 固定 buf0,SV 阶段 buf0/buf1 乒乓,两阶段顺序执行复用同一 64KB)。AIV 侧无 Init 静态布局,同一任务循环内两个函数先后执行、各自在入口从偏移 0 排布 UB、退出即释放:softmax 段用 `RunAivSoftmaxPingPong`(`csrc/kernels/softmax_attn_aiv.h` 的 `RunAivSoftmaxPingPong`),update 段用 `RunAivSoftmaxUpdate`(`csrc/kernels/softmax_attn_aiv.h` 的 `RunAivSoftmaxUpdate`),UB 峰值取两段较大者(softmax 段)。硬件容量(910B/dav C220,NpuArch 2201,CANN 平台配置):L0A 64KB、L0B 64KB、L1 512KB,L0C 总容量 128KB（`l0_c_size=131072`，16 bank × 8KB），Mmad 累加缓冲即 `TPosition::CO1` 且占满整个 L0C;AIV UB 预算取 `UB_SIZE=192KB`(`csrc/kernels/kernel_param.h` 的 `UB_SIZE`),每 subblock 一份独立 UB。

dtype 记法:`Dtype` 为 qkv/KV cache/qk/sv 的元素类型,fp16 与 bf16 实例化均为 2B,占用与 dtype 无关,下表只给单占用列。典型配置取 llama_7B_TP1 的 MHA:nHeads=nKVHeads=32、headSize=128、blockSize=128,flash 特有参数取满 KV tile `tileSizeOfCachedKV=8192`(`MAX_KV_TILE_SIZE`,auto-tuner 默认);`AicHelper` 布局只依赖 headSize/blockSize/`XLITE_MAX_M0`/dtype,与 nHeads/nKVHeads/tileSizeOfCachedKV 无关,`cubeKvTile` 维持 128 不收缩。AIV softmax 段按满 tile 计(`outN = ROUND_UP(8192, 128) = 8192`;flash 调用下 `topK/swaSegWidth/attnSink` 均关闭、相关槽位不分配,`saveMaxSum=true` 使 `maxOut`/`sumOut` 槽位启用);update 段按 headSize=128 计。

**AIC L1(A1/B1,容量 512KB)**

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | 占用(B) |
|---|---|---|---|---|---|
| `l1aBuf` | `(128, MAX(headSize, cubeKvTile))`(QK 的 Q / SV 的 A) | Dtype | 2(事件0/1,SV 阶段;QK 阶段固定 buf0,事件0) | `XLITE_MAX_M0*MAX(headSize,cubeKvTile)*sizeof(Dtype)` | 65536 |
| `l1bBuf` | `(cubeKvTile, headSize)`(QK 的 K / SV 的 V tile) | Dtype | 2(事件2/3) | `cubeKvTile*headSize*sizeof(Dtype)` | 65536 |
| **合计** | | | | | **131072** |

**AIC L0A(A2,容量 64KB)**

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | 占用(B) |
|---|---|---|---|---|---|
| `l0aBuf` | `(128, cubeKvTile)`(QK 的 Q 固定 buf0:`(128, headSize)`) | Dtype | 2(槽位,SV 阶段事件0/1 乒乓,`l0aBuf[1]` 置于 `l0aSvBytes` 偏移) | `XLITE_MAX_M0*cubeKvTile*sizeof(Dtype)` | 65536 |
| **合计** | | | | | **65536** |

**AIC L0B(B2,容量 64KB)**

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | 占用(B) |
|---|---|---|---|---|---|
| `l0bBuf` | `(cubeKvTile, headSize)` | Dtype | 2(事件2/3) | `cubeKvTile*headSize*sizeof(Dtype)` | 65536 |
| **合计** | | | | | **65536** |

**AIC L0C(CO1 区,容量 128KB)**

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | 占用(B) |
|---|---|---|---|---|---|
| `l0cBuf` | `(mBlockPad, nBlockPad)`,两维均 ≤ 128(QK:`mBlockPad × ROUND_UP(nSize,16)`;SV:`mBlockPad × headSize`) | float | 1(事件0) | `XLITE_MAX_M0*MAX(ROUND_UP(cubeKvTile,16),ROUND_UP(headSize,16))*sizeof(float)` | 65536 |
| **合计** | | | | | **65536** |

**AIV UB——softmax 段(`RunAivSoftmaxPingPong` 运行期排布,行宽 len = MAX(outN, topK+swaSegWidth) = outN)**

| 变量 | shape(每份) | dtype | 乒乓个数 | 大小(每份) | 占用(B) |
|---|---|---|---|---|---|
| `in`(in1/in2) | 8192 个 Dtype | Dtype | 2(事件2/3) | `ROUND_UP(len*sizeof(Dtype),VECTOR_MAX_BYTESIZE)` | 32768 |
| `out`(out1/out2) | 8192 个 Dtype | Dtype | 2(事件2/3) | `ROUND_UP(len*sizeof(Dtype),VECTOR_MAX_BYTESIZE)` | 32768 |
| `cal` | 8192 个 float | float | 1 | `ROUND_UP(len*sizeof(float),VECTOR_MAX_BYTESIZE)` | 32768 |
| `temp` | 64×256B | float | 1 | `(DIV_ROUND_UP(len*sizeof(float),VECTOR_MAX_BYTESIZE)/2)*VECTOR_MAX_BYTESIZE` | 16384 |
| `maxOut`(maxOut0/1) | 64 个 float(saveMaxSum 局部 max 槽) | float | 2(事件2/3) | `VECTOR_MAX_BYTESIZE` | 512 |
| `sumOut`(sumOut0/1) | 64 个 float(saveMaxSum 局部 sum 槽) | float | 2(事件2/3) | `VECTOR_MAX_BYTESIZE` | 512 |
| **合计** | | | | | **115712** |

**AIV UB——update 段(`RunAivSoftmaxUpdate` 运行期排布,nBytes = ROUND_UP(headSize*sizeof(Dtype),VECTOR_MAX_BYTESIZE) = 256B,nFloatBytes = 512B)**

| 变量 | shape(每份) | dtype | 乒乓个数 | 大小(每份) | 占用(B) |
|---|---|---|---|---|---|
| `svPrevUb`/`svCurrUb`/`svOutUb` | 128 个 Dtype | Dtype | 3 变量×2(事件0/1) | `nBytes` | 1536 |
| `maxPrevUb`/`sumPrevUb`/`maxCurrUb`/`sumCurrUb`/`newSumOutUb`/`newMaxOutUb` | 64 个 float | float | 6 变量×2(事件0/1) | `VECTOR_MAX_BYTESIZE` | 3072 |
| `scalePrevUb`/`scaleCurrUb`/`tempUb`/`newSumUb`/`newMaxUb`/`sumPrevCalUb`/`sumCurrCalUb` | 64 个 float | float | 7 变量×1 | `VECTOR_MAX_BYTESIZE` | 1792 |
| `svPrevFloatUb`/`svCurrFloatUb`/`svOutFloatUb` | 128 个 float(fp32 高精度合并) | float | 3 变量×1 | `nFloatBytes` | 1536 |
| **合计** | | | | | **7936** |

**占用汇总**(各表占用列之和 vs 硬件容量;UB 行取两段较大者;字节数):

| 存储级 | 硬件容量 | 占用 | 占比 |
|---|---|---|---|
| L1 | 512 KB | 131072 B | 25.0% |
| L0A | 64 KB | 65536 B | 100% |
| L0B | 64 KB | 65536 B | 100% |
| L0C(CO1) | 128 KB | 65536 B | 50.0% |
| UB(每 AIV subblock) | 192 KB | 115712 B | 58.9% |

要点:

- **L0A/L0B 双双占满 64KB,与 attention 完全相同**:`cubeKvTile` 收缩循环(`csrc/kernels/attention_aic_helper.h` 的 `AicHelper::Init`,关键字 `cubeKvTile`)保证两份 KV tile 放进 L0,headDim 增大时自动减半;
- AIC 布局与 attention 一字不差(同一 `AicHelper`、同一典型配置;flash 的 `RunAicSV` 走 `gqaScatter=false` 紧凑写分支,只改写出路径,不新增片上缓冲),`qk`/`sv`/`max`/`sum`/`lastMax`/`lastSum`/`sync` 全在 GM,不占片上;
- AIV UB 峰值在 softmax 段(115712B,58.9%),大头是 `in`/`out` 的乒乓 4×16KB(65536B,占该段 56.7%);update 段仅 7936B(sv 系 fp32 精度缓冲与乒乓统计槽),两段先后执行不叠加;
- softmax 段的容量上界由编译期断言给出:`csrc/kernels/softmax_attn_aiv.h` 的 static_assert UB 校验块(关键字 `UB_SIZE`,按 `MAX_SOFTMAX_PINGPONG_LEN`(10496 @C220 上限)、`MAX_TOPK_NUM=2048` 满配验算 ≤ `UB_SIZE`),host 侧再经 `csrc/op.h` 的 `static_assert(MAX_KV_TILE_SIZE <= MAX_SOFTMAX_PINGPONG_LEN)` 保证 `tileSizeOfCachedKV ≤ 8192 ≤ MAX_SOFTMAX_PINGPONG_LEN`——这是 `tileSizeOfCachedKV` 参数的容量来源(尾 tile 行宽更小,占用只会更低)。

### CCE→AscendC 迁移面与保留面

本 wrapper 已完成**路线 A**收尾迁移(`csrc/kernels/flash_attention.h`):迁移前协作者均已是 AscendC——AIC 侧 `AicHelper`(`csrc/kernels/attention_aic_helper.h`,与 attention 共用)与 AIV 侧 `RunAivSoftmaxPingPong`/`RunAivSoftmaxUpdate`(`csrc/kernels/softmax_attn_aiv.h`,R12)——本文件自身仅剩少量 CCE 残留,本轮补齐;函数骨架、调用关系、入口签名、事件对语义与迁移前逐位一致(`tests/kernels/test_attention_native_tail.py` 12 场景的逐场景 max_abs_error 与基线 md5 级一致;`attention` 156 flash 场景零误差,两轮对拍一致):

| 原 CCE 调用 | AscendC 替换 | 备注 |
|---|---|---|
| `set_atomic_none()`(RunAic/RunAiv 入口两处) | `SetAtomicNone()` | 逐条平移 |
| `set_flag`/`wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0)`(update 完成后 `ringSync.SetNextCore()` 前两对,含循环内与收尾) | `SetFlag`/`WaitFlag<HardEvent::MTE3_S>(EVENT_ID0)` | 逐条平移;MTE3 写排空后 S 侧才写 RingSync 计数器的语义不变 |
| `get_subblockid()`(Init 的 max/sum 布局 4 处 + RunAiv 的 `nWorkStart` 行切分与调试输出 4 处) | `GetSubBlockIdx()` | 1:1 直落同一 intrinsic |

**有意保留的 CCE 表面**:

- `ffts_cross_core_sync` ×4(PIPE_FIX/PIPE_MTE3)/ `wait_flag_dev` ×5(AIC↔AIV 组内同步):R15-2 已换 AscendC `CrossCoreSetFlag<2, PIPE_FIX/PIPE_MTE3/PIPE_MTE2>` / `CrossCoreWaitFlag`(dav_c220 impl 即同两条原语:NotifyEventImpl=ffts_cross_core_sync(pipe, 1|mode<<4|flag<<8)、WaitEventImpl=wait_flag_dev(flag),逐位等价;先前"无 1:1 等价"判断系未核 impl,已更正);
- `block_idx`/`block_num`(qk/sv/max/sum workspace 条带布局 + `RunAic`/`RunAiv` 的 `totalIdx % block_num` 任务切分):**MIX_AIC_1_2 内核必须保留裸内建**——AscendC `GetBlockIdx()` 在 AIV 返回 subblock 展平值(`get_block_idx()*get_subblockdim()+get_subblockid()`)、AIC 返回裸值,两侧不一致会打断任务切分与 ffts 握手(indexer_prepare_c8 实证死锁);AIC 侧 `dbg_printf` 现已换用裸 `block_idx`;
- `set_padding(0)`/`set_nd_para(1)`(`RunAic` 入口,CUBE 侧 matmul 配置):CANN 9.1.0 无 AscendC 等价(flash_cxa/flash_mla_v2 等同款保留面);
- `set_mask_norm()`+`set_vector_mask(-1,-1)`(`RunAiv` 入口):保守保留——RunAiv 自身无向量指令、两个 softmax 函数入口各自重置,但它们混用 Level-0 位掩码调用与树归约 helper(判据;helper 内部自 R15 起 AscendC 化、仍不自管掩码),入口全掩码 norm 初态与迁移前保持一致。
