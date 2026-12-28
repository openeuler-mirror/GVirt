# topk

## 功能概述

对一批变长序列做 topK 选取的通用向量算子(DSA indexer 的 topk 后处理路径):每个 query token 在自身 `cachedLen + queryLen` 长度的得分行上选出最大的 `topK`(仅支持 2048)个元素的**索引**。等价于 `torch.topk(scores, k=K, dim=-1)[1]`,但按 2048 元素的 chunk 流式处理,支持远大于 UB 容量的序列长度(测试覆盖到 131072)。注意与 `indexer_topk` 的区别:本算子输入是**已经算好的 scores 矩阵**,不包含得分计算与核间接力。

## 输入输出参数

Python 侧调用(`tests/kernels/test_topk.py` 的 `check_topk` 中 `xlite_topk` 调用):

```python
topk(rt, scores, indices, out_indices, query_lens, cached_lens, K)
```

host 侧 launch 见 `csrc/op.cpp` 的 `XliteOpTopK`:`maxSeqLen = scores.shape[1]`;`maxSeqLen <= k` 时直接跳过;`k != 2048` 抛错(注释明确 "Only topK equals 2048 is supported",`csrc/kernels/topk.h` 顶部 `XliteTopK` 类注释)。kernel 签名(`csrc/kernels/topk.h` 的 `TOPK_FUNC_DEFINE` 宏 / `topk_<dtype>` 入口):

```cpp
topk_<dtype>(GM_ADDR scores, GM_ADDR indices, GM_ADDR outIndices, GM_ADDR queryLens,
             GM_ADDR cachedLens, uint32_t maxSeqLen, uint32_t numBatches, uint32_t topK)
```

| 参数 | 方向 | Shape | Dtype | 说明 |
|---|---|---|---|---|
| scores | 输入 | `[numBatches, maxSeqLen]`(每 batch 一行,padded) | bf16 / fp32 | 得分矩阵;行内前 `queryLens[i]+cachedLens[i]` 个有效,其余为 padding(测试用 0 填充,`tests/kernels/test_topk.py` 的 `build_xlite_input`) |
| indices | 输入 | `[maxSeqLen]` | int32 | `arange(maxSeqLen)` 恒等索引表 |
| outIndices | 输出 | `[sum(query_lens), topK]` | int32 | 每 query token 一行,由全局计数 `mIdx × topK` 写出(host/测试按 `sum(query_lens) × K` 分配,见 `xlite/_C.pyi` 的 `topk` docstring 与 `tests/kernels/test_topk.py` 的 `check_topk` 中 `torch.empty(sum(query_lens), K, ...)`;仅当每 batch query 长度均为 1 时才等于 `[numBatches, topK]`) |
| queryLens | 输入 | `[numBatches]` | int32 | 各 batch query 长度(行数) |
| cachedLens | 输入 | `[numBatches]` | int32 | 各 batch 已缓存长度;有效序列长 = queryLen + cachedLen |
| maxSeqLen / numBatches / topK | — | 标量 | uint32 | maxSeqLen 来自 scores 第二维;topK 固定 2048 |

## 支持的数据类型

| dtype 变体 | 源文件 | 说明 |
|---|---|---|
| `topk_bfloat16_t` | `csrc/kernels/topk_bfloat16_t.cpp` | scores 为 bf16(核内 `Cast` 转 fp32 再排序) |
| `topk_float` | `csrc/kernels/topk_float.cpp` | scores 为 fp32 |

dtype 分派见 `csrc/op.cpp` 的 `XliteOpTopK`(dtype 分派分支,要求 indices 为 INT32)。纯向量核(双架构守卫 `#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)`,以 `rt.aivNum` launch)。

## 实现原理

### 任务划分

`Run`(`csrc/kernels/topk.h` 的 `XliteTopK::Run`):外层 batch,内层遍历该 batch 的每个 query token,全局计数 `mIdx` 作为工作项 id,按 `mIdx % block_num == block_idx` 静态分配到向量核(`XliteTopK::Run` 内 `mIdx % block_num` 分支)。每个工作项独立完成一行的完整 topk,核间无同步。测试中 batch≤8、query 总数不大时多数核空闲(最长行长 131072),并行度来自 query 行数(全局 `mIdx`)。

### 分块流式 topk 算法(CHUNK_SIZE=2048)

每行的处理(`XliteTopK::Run` 内 query 循环体,关键字 `initTopk`/`Sort`/`FillOutScores`):

1. **`initTopk()`**(`XliteTopK::initTopk`):把当前全局候选缓冲 `topkBufF32[0]` 初始化为 topK 个 `(-inf, 0)`(值+索引)对 —— 用偶/奇 lane 掩码的两次 `Duplicate`(Level-0 `mask[]` 形态,`mask[0]`/`mask[1]` 为低/高 64 位掩码,内部落同一条 `vector_dup`)分别填充 2048 个 float 的 `-inf` 与 0;
2. **chunk 循环**:`for (processed = 0; processed < len;)` 每次取 `length = min(len - processed, CHUNK_SIZE=2048)`(`XliteTopK::Run` 内 chunk 循环,常量定义 `csrc/kernels/topk.h` 的 `CHUNK_SIZE`);
   - `CopyInIndices/CopyInScores`:该 chunk 的索引与得分 GM→UB(`DataCopyPad` + `DataCopyExtParams` 按 sizeof(dtype) 编译期落 b16/b32 align 原语,写入固定的 `indicesInUb`/`scoresDtypeUb` 槽,逐 chunk 复用);
   - `PadInputs`(`XliteTopK::PadInputs`):不足 2048 时尾块填 `-inf`(float)或 `-3.4e38`(bf16,避免 bf16 的 inf 表示问题)—— 尾段用 Level-0 `mask[]` 形态的 `Duplicate`(基址对齐 vbatch 边界,掩码精确 gate 尾 lanes)后 `set_vector_mask(-1,-1)` 恢复全窗,整段用 Level-0 `isSetMask=false` 全窗 `Duplicate` 按 repeat 计数填充(读恢复后的全窗 mask,不再逐调用发 count 掩码);
   - `ConvertInput`(共享 helper,`csrc/kernels/kernel_macro.h`):bf16 时升精度 `Cast`(`CAST_NONE`)统一转 fp32(全掩码 repeat 包络 == 原 count 包络,len 恒为 CHUNK_SIZE,fp32 路径为 no-op);
   - `Sort(CHUNK_SIZE, current)`(`XliteTopK::Sort`):
     - `Sort32(scratch, scoresIn, indicesIn, 2048/32)`(AscendC proposal API):64 组、每组 32 元素的位排序(值+索引成对,每组输出 64 元素),2201 上落同一条 `vbitsort` 原语;
     - `MrgSort(scratchUb[current], scratchUb[1 - current], repeat, localSortUb)`(`csrc/kernels/kernel_macro.h` 的 `MrgSort`,裸指针签名:`__ubuf__ float*` 双 sort 槽 + `__ubuf__ float**` 出参):`vmrgsort4` 四路归并循环把 64 组归并为整块降序序列,结果所在缓冲经裸指针出参 `localSort` 直接写回(默认 `topK=0` 即归并全部、`preferredDst=nullptr`);
     - `Merge2(topk1, topk0, localSort, 1, 2048)`(`XliteTopK::Merge2`):用 AscendC `MrgSort`(proposal API,只开 2 个有效队列 `validBit=0b11`,两队列长度均为 2048;2201 上落同一条 `vmrgsort4`)把"上一轮的全局候选 topk0"与"本 chunk 的 localSort"二路归并成新的全局候选 `topk1` —— 归并结果天然截断在前 2048 对;
3. **`FillOutScores(mIdx, current)`**(`XliteTopK::FillOutScores`):最终候选在 `topkBufF32[current]`,奇 lane 隔 2 取 1(GatherMask pattern 2)抽出索引载荷——两分支均走 kernel_macro.h `GatherMask`(c220 dst/src 用使用点 `UbView` 视图的 `ReinterpretCast<uint32_t>()` 现场派生 u32 面,c310 dst/src 经 `UbView` 开窗 32/64×repeat 入参),分叉理由见 `csrc/kernels/kernel_macro.h` 的 `GatherMask` 注释;`DataCopyPad` 写到 `outIndicesGm + mIdx*topK`。

因此本算法本质是 **k 路归并式流式 topk**:维护一个始终有序的 topK 候选集,每个 2048 chunk 完整排序后与候选集做一次二路归并,复杂度 O(len/2048 × 归并代价),无需堆或位图,完全由 `vbitsort`/`vmrgsort4` 硬件排序指令承担(经 AscendC `Sort32`/`MrgSort` proposal API 下发)。

### CCE→AscendC 迁移面与保留面

本内核已完成路线 A 迁移(`csrc/kernels/topk.h`),CCE 内联调用替换为 AscendC API:

| 原 CCE 调用 | AscendC 替换 | 备注 |
|---|---|---|
| `copy_gm_to_ubuf_align_b32`/`_b16`、`copy_ubuf_to_gm_align_b32` | `DataCopyPad` + `DataCopyExtParams`(GM→UB 另传 `DataCopyPadExtParams<T>()`) | uint32/int32 恒落 b32 同一条原语;**fp32 得分搬入原走 b16、现按 `LocalTensor<float>` 落 b32**(同字节不同原语,与 int4→b32 轮备案同款,设备逐位一致);bf16 得分仍落 b16 |
| `vector_dup`(偶/奇 lane 掩码) | `Duplicate` Level-0 `mask[]` 形态 | `mask[0]`/`mask[1]` 为低/高 64 位;impl 内 `set_vector_mask(mask[1], mask[0])` 后发同一条 `vector_dup`,repeat/stride 实参一致 |
| `vconv_bf162f32`(`set_vector_1src_xt` 打包) | 共享 `ConvertInput`(Level-0 全掩码 repeat 形态) | 升精度仅支持 `CAST_NONE`;包络 = repeat×64 == 原 count 精确值(len 恒为 CHUNK_SIZE) |
| `vbitsort` | `Sort32`(proposal API) | 2201 上经 `VbitsortCal` 落同一条 `vbitsort` 原语(AIV 路径) |
| `vmrgsort4`(`Merge2`;原 `Merge4` 为零引用死代码,已删除) | `MrgSort`(proposal API 6 参公共形态:`MrgSortSrcList` + `elementCountList` + `validBit` + `repeatTime`) | config(`repeat[7:0]` \| `validBit[11:8]` \| `suspension[12]`)与 lengths(每 16bit 一路)打包与原手工位拼逐位一致;未用路绑 src 同址视图(validBit 硬件屏蔽,与原 nullptr 槽位等价)。注意 3 参 `MrgSort4(MrgSort4Info)` 形态在 2201 上是 unsupported 空转,勿用 |
| `set_flag`/`wait_flag`、`pipe_barrier`、`set_atomic_none`、`block_idx`/`block_num` | `SetFlag`/`WaitFlag<HardEvent::…>`、`PipeBarrier`、`SetAtomicNone`、裸内建 `block_idx`/`block_num`(先前的 AscendC 轮曾换 `GetBlockIdx`/`GetBlockNum`,后随 raw block geometry 恢复统一回裸内建) | 逐条平移,事件编排不变 |
| `__gm__`/`__ubuf__` 裸指针 | 裸指针成员 + 使用点 `GmView`/`UbView` 重绑(auto-sync 修复的 baseline 形态) | UB/GM 布局偏移逐字节不变;`scoresInF32`/`indicesInUb`/`topkBufF32`/`scratchUb`/`scoresDtypeUb`/`queryLensInUb`/`cachedLensInUb` 与 GM 地址簿均持 raw 指针成员,`*Elems` 元素计数随成员保存,DumpBuffer 调试直接吃 raw 成员 |

**有意保留的 CCE 表面**(与树归约 helper 同类;`ffts_cross_core_sync` 于 R15-2 核验 impl 逐位等价后换出、`vreducev2` 于 R16 经用户指令换 GatherMask 后换出):

- `vreducev2`:双架构分叉——dav_c220 走 kernel_macro.h **`GatherMask`**(GatherMask deprecated 1:1 形态:impl 直发裸 vreducev2、零掩码副作用,窗口取钉住的全掩码 ambient;src1 由 wrapper 同址绑定,勿用 4 参形态的 +4KB 派生哑指针);dav_c310 无 1:1 `GatherMaskImpl`,走 **`GatherMask`**——原 `vlds DIST_DINTLV_B32` 路径在 dav-c310-vec 后端无降级(A5 编译失败),现按非弃用 GatherMask pattern 形态的 count-mode squeeze 软件挤压实现,留 (0,count) 残留并借用 `UB_SIZE` 上方 8KB VF 栈保留区起始的 32B 库 scratch(u32 squeeze 不访问它——pattern 经 `MoveMask` 取自掩码寄存器),helper 尾部恢复全掩码 + norm 模式,稠密输出包络不变;
- `kernel_macro.h` 的 `MrgSort` helper:共享头,裸指针签名(`__ubuf__ float*` 出参直接写回结果缓冲窗口,喂 `Merge2`;helper 内部以 `UbView` 派生张量视图喂 AscendC 原语);
- `set_mask_norm`/`set_vector_mask` 全局:Level-0 `Duplicate` 不自管掩码状态、c220 分叉的 deprecated 1:1 形态按 ambient 取全掩码窗口(判据:存在不自管掩码的指令时不可删);dav_c310 的 count-mode squeeze 留 (0,count) 残留,但 helper 尾部的全掩码 + norm 恢复行即刻清除——两条分叉都以全掩码状态退出。

**迁移陷阱(设备实证)**:PadInputs 的尾部填充不能折叠成 `Duplicate(buf[len], …)` 的元素粒度基址形式——非 32B 对齐基址直接 507035(len=1 的 bf16 用例复现);掩码写法必须把基址对齐在 vbatch(64/128 元素,256B)边界,越界尾 lanes 用 `mask[]` gate,即保持原两条指令的结构(尾段 Level-0 位掩码 + 整段 Level-0 全窗,后者基址 256B 对齐故 count 包络可折为全窗形态)。

当 `len < topK` 时,参考实现用索引 0 补齐(`tests/kernels/test_topk.py` 的 `generate_sequences` padding 分支,`torch.zeros(K - n_tokens)` 填充),kernel 输出中 padding 部分为候选集残余(值 `-inf`,索引 0),两侧一致。

### UB 内存布局

`Init`(`XliteTopK::Init`)按 `topK` 上界静态分配(全部按 fp32 字节数对齐 `pad = ROUND_UP(topK, 64)*4`;槽位持裸 `__ubuf__` 指针成员,使用点经 `UbView` 重绑、`*Elems` 计数随成员保存):

| 缓冲 | 大小 | 用途 |
|---|---|---|
| `scoresInF32` | pad | fp32 得分(或 float 直接搬入) |
| `indicesInUb` | pad | 恒等索引 chunk |
| (预留空洞) | pad | 无成员,仅 `off += pad` |
| `topkBufF32[2]` | 各 4*pad | 全局 topK 候选乒乓(值+索引交错,4 倍) |
| `scratchUb[2]` | 各 2*pad | vbitsort/MrgSort 工作区乒乓 |
| `scoresDtypeUb`(仅 bf16 的 `scoresInTmp` 槽) | pad/2 | 仅 bf16:原始 dtype 搬入中转 |
| `queryLensInUb`/`cachedLensInUb` | numBatches×u32 | 长度表 |

乒乓语义:`current` 在 chunk 间翻转,`topkBuf[current]` 为上一轮候选、`topkBuf[1-current]` 为归并输出;`scratch` 同理,使相邻 chunk 的排序写回不冲突。

### 流水线同步

MTE2 搬入与 V 计算用计数事件 ID0(数据)/ID1(得分搬入的上一轮释放)配对;`PipeBarrier<PIPE_ALL>` 在工作项切换时确保 UB 状态干净(`XliteTopK::Run` 内 `PipeBarrier<PIPE_ALL>()`)。S 管线在循环前读 `queryLensIn`/`cachedLensIn`(`XliteTopK::Run` 内 MTE2→S 的 `SetFlag`/`WaitFlag<HardEvent::MTE2_S>` 配对,读走 `*(queryLensInUb + batchIdx)` raw 成员裸读——GetValue 的 `__inout_pipe__(S)` 隐式同步由 MTE2_S 配对取代)。

### 片上缓冲分配与占用汇总(AIV UB)

`Init`(`csrc/kernels/topk.h` 的 `XliteTopK::Init`)自偏移 0 起在 UB 上顺序累进排布全部槽位,一律按 fp32 字节数定尺(`pad = ROUND_UP(topK, VECTOR_MAX_NUM_OF_FP32)*4`),bf16 路径在 `scratch` 之后追加 `scoresInTmp` 槽;排序、归并与候选集全程 fp32,GM 得分按 CHUNK_SIZE=2048 分块流式搬入,行长不参与定尺。硬件容量基准(910B/dav C220,NpuArch 2201):UB 预算取 `UB_SIZE=192KB`(`csrc/kernels/kernel_param.h` 的 `UB_SIZE`,4KB×48 bank),每个 AIV subblock 各持一份独立 UB、布局相同。dtype 记法:`Dtype` 为 scores 元素类型(fp32/bf16),bf16 经 dtype 中转槽(`scoresDtypeUb` 成员,即 `scoresInTmp` 槽位)后由共享 `ConvertInput` 转 fp32 进 `scoresInF32`。典型配置:topK=2048(算子唯一支持值)、numBatches=8(测试最大 batch;`queryLensInUb`/`cachedLensInUb` 是仅有的随 numBatches 缩放的槽位)、maxSeqLen=131072(不影响布局)。两条 dtype 路径同取该配置,占用差异仅来自 bf16 中转槽。

**AIV UB(预算 `UB_SIZE=192KB`,每 subblock 一份)**

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | fp32 占用(B) | bf16 占用(B) |
|---|---|---|---|---|---|---|
| `scoresInF32` | 2048 float(一个 chunk 的得分) | float | 1 | `pad` | 8192 | 8192 |
| `indicesInUb` | 2048 uint32(一个 chunk 的恒等索引) | uint32 | 1 | `pad` | 8192 | 8192 |
| (预留空洞) | 2048 uint32 | uint32 | 1 | `pad` | 8192 | 8192 |
| `topkBufF32[2]` | 8192 float 槽位(2048 值+索引交错对) | float | 2(chunk 乒乓,current 翻转) | `4*pad` | 65536 | 65536 |
| `scratchUb[2]` | 4096 float(2048 值+索引交错对) | float | 2(chunk 乒乓,current 翻转) | `2*pad` | 32768 | 32768 |
| `scoresDtypeUb`(scoresInTmp 槽) | 2048 Dtype(仅 bf16) | Dtype | 1 | `pad/2` | — | 4096 |
| `queryLensInUb` | 8 uint32 | uint32 | 1 | `ROUND_UP(numBatches*4, UB_BUF_ALIGN_SIZE)` | 32 | 32 |
| `cachedLensInUb` | 8 uint32 | uint32 | 1 | `ROUND_UP(numBatches*4, UB_BUF_ALIGN_SIZE)` | 32 | 32 |
| **合计** | | | | | **122944** | **127040** |

**占用汇总**(各表占用列之和 vs 硬件容量;字节数):

| 存储级 | 硬件容量 | fp32 路径占用 | 占比 | bf16 路径占用 | 占比 |
|---|---|---|---|---|---|
| UB(每 AIV subblock) | 192 KB | 122944 B | 62.5% | 127040 B | 64.6% |

要点:

- **`topkBuf` 与 `scratch` 是占用大头**:fp32 路径合计 98304 B(占该路径总占用的 80%)——`topkBuf` 槽位取 `4*pad`(逻辑上 2048 值+索引对只需 `2*pad`,槽位留有 2 倍冗余),`scratch` 恰为 vbitsort/vmrgsort4 值+索引交错输出的宽度;
- 布局由固定 topK=2048 静态定尺,`maxSeqLen` 与行长完全不参与(2048 分块流式),唯一随配置缩放的槽位 `queryLensIn`/`cachedLensIn` 每 batch 仅 4B;
- 容量来源是 host 侧硬校验 + kernel 侧守卫断言:`csrc/op.cpp` 的 `XliteOpTopK` 对 `k != 2048` 直接抛错,`XliteTopK::Init` 末尾另有 `assert(off <= UB_SIZE)`(布局可容纳 UB 的快速失败断言);UB 占用被钉在 62.5%–64.6%,无越界风险。
