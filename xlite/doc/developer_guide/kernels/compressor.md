# compressor

## 功能概述

DeepSeek-V4 KV Compressor 融合算子(核内模板 `compressor`,见 `csrc/kernels/compressor.h` 的 `compressor` 模板函数)。镜像 `deepseek_v4.py` 的 `Compressor.forward`(在 wkv/wgate GEMM 之后):overlap_transform + softmax-gated 加权求和 + RMSNorm + rotary + 压缩 KV cache 写入,多 batch 融合于单 kernel。

核心数学:对每个压缩块(mergeSize = `(1+overlap)*ratio` 行)计算

```text
weightedSum[block] = sum_k softmax(score[k] + ape[k]) * kv[k]      # k ∈ [0, mergeSize)
```

随后对 `weightedSum` 做 RMSNorm 与 RoPE,按 `compressSlotMapping` 写入 paged 压缩 KV cache。prefill 尾段与 decode token 额外"溢写"(spill)到流式 `state`,供下一 chunk 的窗口读取。

**统一路径**:同一 launch 覆盖 prefill / chunked-prefill / decode 三种场景——块数 `((cached+qLen)/ratio - cached/ratio)` 在 decode 压缩步为 1、非压缩步为 0,故 decode 无需独立分支。核间按全局压缩块索引 `totalBlockIdx % block_num == block_idx` 切分,norm/rope 尾部遍历同一区间,每个核只读自己写的 `weightedSum` 行,**无跨核 GM 同步**。

退化/分支:

- `nTotalBlocks == 0`(decode 非压缩步、或短 prefill 段无完整 ratio 窗口):compress pass 仍写 decode token + spill 到 state,但 norm/rope 尾部区间为空,直接 return(`csrc/kernels/compressor.h` 的 `compressor`(关键字 `if (nTotalBlocks == 0)`))。
- `ratio=128, overlap=0` 走**分块列切片**(tiled)路径;`ratio=2/4` 走非分块路径(`csrc/kernels/compressor.h` 的 `compressor_blocks_weighted_sum`(关键字 `useTiled`))。
- **C8 模式**(`compressKv == nullptr`,Python 侧 `compress_kv=None`):rope 尾部不写 paged cache,改为**原地** rope `weightedSum`(non-cache 路径的 in-place 形态),caller 随后用 [quant_cache_c8](quant_cache_c8.md) 把行量化入 int8 + fp16 scale cache。该模式下 dtype 实例按 `weightedSum.dtype` 分派(host `csrc/op.cpp` 的 `XliteOpCompressor`,关键字 `compressKv.ptr == nullptr`),且**不应用 rotate**——rotate 是均匀行缩放,被逐行量化 scale 吸收(int8 值与排序不变),non-cache 路径的 doRotate 也只会缩放 rope 区间(`csrc/kernels/compressor.h` 的 `compressor`(关键字 `compressKv == nullptr`))。

## 输入输出参数

Python 侧调用(`xlite/_C.pyi`,测试 `tests/kernels/test_compressor.py` 的 `compressor(...)` 调用(关键字 `compressor(rt, kv, score`)):

```python
compressor(rt, kv, score, *, ape=None, norm=None, freqs=None, weighted_sum, query_start_loc,
           query_lens, cached_lens=None, batch, n_total_blocks, ratio, overlap, head_dim,
           rope_head_dim, norm_eps, compress_kv=None, compress_positions, compress_slot_mapping,
           compress_block_size, state=None, state_slot_mapping=None, state_block_table=None,
           state_block_size, do_rotate=False)
```

host 侧 launch 见 `csrc/op.cpp` 的 `XliteOpCompressor`(以 `rt.aivNum` 个 block 启动)。kernel 签名(`csrc/kernels/compressor.h` 的 `COMPRESSOR_FUNC_DEFINE` 宏,关键字 `compressor_##dtype`):

```cpp
compressor_<dtype>(GM_ADDR kv, GM_ADDR score, GM_ADDR ape, GM_ADDR normWeight, GM_ADDR freqs,
                   GM_ADDR weightedSum, GM_ADDR queryStartLoc, GM_ADDR queryLens, GM_ADDR cachedLens,
                   uint32_t batch, uint32_t nTotalBlocks, uint32_t ratio, uint32_t overlap,
                   uint32_t head_dim, uint32_t rope_head_dim, float norm_eps, GM_ADDR compressKv,
                   GM_ADDR compressPositions, GM_ADDR compressSlotMapping, uint32_t compressBlockSize,
                   uint32_t compressKvStride, GM_ADDR state, GM_ADDR stateSlotMapping,
                   GM_ADDR stateBlockTable, uint32_t stateBlockSize, uint32_t maxStateBlocks,
                   uint64_t stateCacheStrideDim0, uint32_t doRotate, float rotateScale)
```

`coff = 1 + overlap`,`full_dim = coff * head_dim`。`normWeight`/`freqs`/`ape`/`state` 等可为空(nullptr),kernel 据此跳过对应步骤。

| 参数 | 方向 | Shape | Dtype | 说明 |
| --- | --- | --- | --- | --- |
| kv | 输入 | `[batchedTokens, coff*head_dim]` | fp32 | 压缩前 KV(每行前半 KV、后半 overlap KV) |
| score | 输入 | `[batchedTokens, coff*head_dim]` | fp32 | 压缩前 score;与 kv 同 shape |
| ape | 输入 | `[ratio, coff*head_dim]` | fp32 / null | 绝对位置编码;null 表示用原始 score(不加 ape) |
| norm(normWeight) | 输入 | `[head_dim]` | fp32 / null | RMSNorm weight;null 跳过 norm |
| freqs | 输入 | `[max_seq_len, rope_head_dim/2]` | complex64 / null | 预计算复数 RoPE 频率;null 跳过 rope+cache 写 |
| weightedSum | 输出(scratch GM) | `[nTotalBlocks, head_dim]` | 同 compressKv 非空时的 dtype / bf16 / fp16(C8) | 加权求和结果(norm/rope 原地更新);最终为压缩 KV 写入前的中间量;写出侧(转换段与 `head_dim*sizeof(Dtype)` 行写回)按实例 dtype 处理,host 强制与 compressKv 配对(issue #42) |
| queryStartLoc | 输入 | `[batch]` 或 `[batch+1]` | int32 | 每 batch 请求在 batchedTokens 中的起始行;host 校验 `numel >= batch`,故 v2 cu_seqlens 布局(带终止项)同样合法 |
| queryLens | 输入 | `[batch]` | int32 | 每 batch 请求长度(decode 为 1) |
| cachedLens | 输入 | `[batch]` | int32 / null | 每 batch 已缓存长度;null 时按 0 处理 |
| compressKv | 输出 | `[blocks, compressBlockSize, 1, head_dim]` | bf16 / fp16 / fp32 / null | paged 压缩 KV cache;RoPE 后按 `compressSlotMapping` 写入;fp32 要求 weightedSum 同为 fp32(host 配对校验,issue #42);null(空存储)→ C8 模式(见上) |
| compressPositions | 输入 | `[nTotalBlocks]` | int64 | 压缩块的绝对位置(压缩 token 空间) |
| compressSlotMapping | 输入 | `[nTotalBlocks]` | int32 | 压缩块 → cache 平坦槽位 |
| state | 输入/输出 | `[blocks, stateBlockSize, 1, 2*coff*head_dim]` | fp32 / null | 流式 state(prefill 溢写、decode 读);null 禁用 spill |
| stateSlotMapping | 输入 | `[batchedTokens]` | int32 / null | prefill token → state 平坦槽位(FLAT id) |
| stateBlockTable | 输入 | `[batch, maxStateBlocks]` | int32 / null | paged state-cache 块表;条目 0 = 未分配哨兵 |
| batch / nTotalBlocks / ratio / overlap / head_dim / rope_head_dim / compressBlockSize / stateBlockSize | — | 标量 | uint32 | `ratio ∈ {2,4,128}`;`overlap ∈ {0,1}` |
| compressKvStride | — | 标量 | uint32 | compressKv 的 dim-0 跨度(元素数);连续时等于 compressBlockSize×head_dim,非连续时由宿主传入真实跨距(host 取 `compressKv.stride[0]`,C8 模式 compressKv 为空时传 0) |
| maxStateBlocks | — | 标量 | uint32 | host 取 `stateBlockTable.stride[0]` |
| stateCacheStrideDim0 | — | 标量 | uint64 | state 的 dim0 步长;host 由 `state.stride[0]` 推导(pitched 视图经 binding 传入),无 state 时回退 `stateBlockSize*2*coff*head_dim` |
| norm_eps | — | 标量 | float | RMSNorm epsilon |
| doRotate / rotateScale | — | 标量 | bool / float | `doRotate` 时 `rotateScale = 1/√head_dim`,传给 `rope_complex_and_cache` |

host 校验见 `csrc/op.cpp` 的 `XliteOpCompressor` 的 `compCheck` 校验 lambda(`kv/score` 必须 fp32 且同 shape、`ape`/`norm` fp32、`freqs` complex64、`weightedSum` 为 `numel == nTotalBlocks*head_dim` 且 dtype 与实例一致(compressKv 非空时必须等于 `compressKv.dtype`,C8 时为 bf16/fp16——原校验钉死 bf16/fp16 却仍分派 fp32 实例,是 issue #42 越界写的入口)、`compressKv` 末维 == head_dim、`ratio ∈ {2,4,128}` 等)。

## 支持的数据类型

| dtype 变体 | 源文件 | 说明 |
| --- | --- | --- |
| `compressor_float16_t` | `csrc/kernels/compressor_float16_t.cpp` | compressKv/weightedSum 为 fp16(kv/score 仍 fp32) |
| `compressor_bfloat16_t` | `csrc/kernels/compressor_bfloat16_t.cpp` | compressKv/weightedSum 为 bf16 |
| `compressor_float` | `csrc/kernels/compressor_float.cpp` | compressKv/weightedSum 为 fp32(kv/score 仍 fp32);写回按 `head_dim*sizeof(float)` 字节/行落在 fp32 行内,转换段以 2D `DataCopy` 替代对 float 不发射的 Cast(issue #42) |

dtype 分派见 `csrc/op.cpp` 的 `XliteOpCompressor`(关键字 `compressKv.dtype`,按 `compressKv.dtype` 选;`compressKv.ptr == nullptr` 的 C8 模式改按 `weightedSum.dtype` 选)。kernel 为 `__DAV_C220_VEC__ || __DAV_C310_VEC__` 双架构守卫、任务类型 `KERNEL_TYPE_MIX_AIV_1_0`(`csrc/kernels/compressor.h` 的 `compressor`(关键字 `KERNEL_TYPE_MIX_AIV_1_0`),纯 AIV)。

> **fp32 compressKv 修复(issue #42)**:原缺陷链条是"host 校验钉死 `weightedSum.dtype ∈ {BF16, FP16}`(2B 行)却仍按 `compressKv.dtype == FP32` 分派 `compressor_float`"——实例的写出侧按 4B 元素寻址 weightedSum(`head_dim*sizeof(float)` 字节/行、行距 `i*head_dim*4`),越出 2B 行边界,总写足迹达分配的 2 倍;且转换段(`ConvertOutput`/`ConvertInput` 与 `rope_complex_and_cache`/`norm` 内联 Cast)的 `if constexpr(fp16/bf16)` 分支对 float 全部不发射,加权求和/norm/rope 结果从未落盘,写出的是 UB 陈旧数据。修复分两层:host 改为配对契约(compressKv 非空时 `weightedSum.dtype == compressKv.dtype`,同时堵住原校验放过的 fp16/bf16 混搭静默错位);kernel 的 float 路径全部补上 2D `DataCopy` 搬运(compressor.h 两处 kvOut 暂存、norm.h 输入/输出暂存、rope_complex_and_cache.h 上变换/三处写回/rotate 原地 Muls),fp32 compress_kv + fp32 weighted_sum 全链路数值对拍 torch 参考。下游语义:`XliteOpCXA`/`XliteOpFlashCXA` 仍只读 bf16 cache,模型内 `weightedSum` 恒为 bf16——fp32 路径面向 op 直调方(python `compressor()`),C++ 模型路径配 fp32 cache 会在配对校验处明确报错。

## 实现原理

### AscendC 实现说明

本内核已按**路线 A**(保结构换 API)完成 CCE→AscendC 迁移:函数骨架、UB 布局、事件编排与迁移前逐字节一致;UB 乒乓槽现为**裸 `__ubuf__` 指针**(四段 pass 共 15 组乒乓数组,数组元素按运行期 `curr` 取半会让张量 position 变成运行期值、令 DataCopy 位置分派无法折叠并给每条搬运武装 `--cce-auto-sync`,故恢复 a6d 的裸指针形态),每个使用点经 `kernel_macro.h` 的 `UbView(ptr, elems)` 重绑编译期 position 视图;GM 侧仍 `GlobalTensor` + `SetGlobalBuffer` 一次 + `gm[elemOffset]` 视图寻址(GM position 是类型级,不触发上述问题;state 行地址来自 paged 块表查找,逐 burst 重绑);GM 标量读主要走 `GlobalTensor::GetValue`,唯一例外是 decode 请求循环的位置读 `pos = (uint32_t)cachedLens[b]`(裸 `__gm__` 解引用——GetValue 的 S 管道注解会让编译器为其后的 MTE3 state 行写地址发射 0x40000005 同步字,每个 decode 请求一次 S→MTE3 停顿;裸解引用同值零同步字);向量调用已收敛为 **Level-0 `isSetMask=false` 形态**——各调用携带 repeat 包络(repeat 实参)与 `mask[]` 文档值,读掩码寄存器里已 pin 的窗口,不再逐调用发射 `set_mask_count`/动态 `set_vector_mask`/`set_mask_norm`/全窗恢复序列。掩码窗口的 pin 策略:内核入口 `set_mask_norm()+set_vector_mask(-1,-1)` 钉死模式与全窗(防同核上一内核残留 count 模式,保留判据);非分块路径的 noPredecessor 填充 `Duplicate` 与 ape 后缀 `Add` 读该环境全窗(dCur==0 的 `softmax_weighted_sum` 调用读同一窗口且不改写,其后的 `ConvertOutput` 也读它);分块路径逐 slice 把 `dcurMask`(低 `dCur` lane 窗口)`set_vector_mask` pin 一次,片内 ape 后缀 `Add` 与 `softmax_weighted_sum` 内部调用均读该 pin;分块 `ConvertOutput` 调用点仍显式 `SetMask(dCur)` 编程低 `dCur` lane 窗口(32 元素 slice 单 repeat 覆盖,helper 内 `isSetMask=false` 的 Cast 读寄存器;全掩码会越出 slice 张量);spill/decode 子函数入口各自重新 pin 全窗(分块 compress pass 可能在寄存器里留下部分 slice 窗口)。dtype 转换与 32B 对齐字节写出直调共享 helper `ConvertOutput`/`CopyUbufToGmAligned`(`kernel_macro.h`)。

### 总体流程

顶层 `compressor`(`csrc/kernels/compressor.h` 的 `compressor` 模板函数)按序:

1. **compress pass** `compressor_blocks_weighted_sum`(`csrc/kernels/compressor.h` 的 `compressor_blocks_weighted_sum`):统一处理 prefill/chunked/decode——写 `weightedSum[0..nTotalBlocks)`,并把 prefill 尾段与 decode token 溢写到 `state`;
2. `nTotalBlocks == 0` 则 return(`csrc/kernels/compressor.h` 的 `compressor`(关键字 `if (nTotalBlocks == 0)`));
3. **RMSNorm** `norm`(复用 `norm.h`,`NormKind::Rms`)原地作用于 `[0, nTotalBlocks)`(`csrc/kernels/compressor.h` 的 `compressor`(关键字 `if (hasNorm)`));
4. **RoPE + cache 写** `rope_complex_and_cache`(复用 `rope_complex_and_cache.h`)按 `compressPositions`/`compressSlotMapping` 写 `compressKv`(`csrc/kernels/compressor.h` 的 `compressor`(关键字 `if (hasRope)`))。

### paged state 寻址

state 按 paged 块表寻址(`csrc/kernels/compressor.h` 的 `state_block_id` / `state_row_addr` / `state_rows_in_block`):`state_slot = blockId*stateBlockSize + rowInBlock`,其中 `blockId = stateBlockTable[b*maxStateBlocks + slot/stateBlockSize]`;`state_row_addr` 给出 GM 行地址;`state_rows_in_block` 计算从某 slot 起在同一块内的最大连续行数(2D copy 需连续性)。**块表条目 0 = 未分配哨兵**:写跳过、读不保护(stale)。

### spill:prefill 尾段溢写

`compressor_spill_prefill_to_state`(`csrc/kernels/compressor.h` 的 `compressor_spill_prefill_to_state`)把每请求尾部 `[spillBeginAbs, absEnd)`(overlap 且 `cutoff>=ratio+cached` 时含上一个完整窗口)溢写到 state——`state[slot] = [kv | score+ape]`(kv 原值、score 含 ape)。decode(`qLen==1`)跳过(其 state 写由 `compressor_decode_token_state` 完成)。运行长度受 `SPILL_ROWS=4` 上限,并在 state 块边界拆分;**乒乓**双缓冲(`curr = 1-curr`):MTE2 载入 k+1 行时 V 计算 k 行。

### decode token 写 state

`compressor_decode_token_state`(`csrc/kernels/compressor.h` 的 `compressor_decode_token_state`)把每个 decode 请求(`qLen==1`)的单 token 按**绝对位置** `cachedLens[b]`(裸 `__gm__` 解引用读取,理由见上文「AscendC 实现说明」)写入 state(kv 原值、score+ape),与 host 的 per-token 约定一致;prefill 请求跳过。每步(无论是否压缩)都执行,保证下一步窗口读取能命中。

### 加权求和 softmax_weighted_sum

`softmax_weighted_sum`(`csrc/kernels/compressor.h` 的 `softmax_weighted_sum`)计算 `out = sum_k softmax(score[k]+ape[k]) * kv[k]`,8 步:`score += ape` → `max` → `sub` → `exp` → `sum` → `div` → `mul(kv)` → `sum`。`dCur > 0`(分块路径)时仅计算低 `dCur` lane:helper 内全部调用均为 Level-0 `isSetMask=false`,读**调用方预编程**的掩码寄存器窗口——分块 caller 逐 slice pin `dcurMask`(等价旧 `SetMask(dCur)` 写入的同一掩码寄存器值,fp32 掩码取低 64 位、逐 repeat 生效),`dCur == 0` 的 caller 在环境全窗下调用(`mask[]` 实参仅记录期望窗口值);UB 步长不变。入口约定:caller pin 窗口、helper 自身不编程寄存器,也无尾部恢复(退出时保留 caller 窗口,后续调用继续读)。`kv` 与 `out` 可别名(Mul 先消费 kv 再写 out)。

### 窗口加载 load_window

`load_window`(`csrc/kernels/compressor.h` 的 `load_window`)统一加载 `ratio` 行的 `rowWidth`-float 列切片到 UB。逐行按绝对位置选源:`abs < cached` → paged **state** 行(score 已含 ape);`abs >= cached` → **gmKv** 行(原始 score)。同源连续行合并为一次 2D DMA,在 state/gmKv 边界拆分。两种调用形态:

- 非分块半窗口:`rowWidth=head_dim`,加载前半 `[:head_dim]` 或后半 `[head_dim:]`;
- 分块列切片(`ratio=128, overlap=0`):`rowWidth=dCur`(32 float 列),加载 `[:head_dim]` 的 `[c0, c0+dCur)` 切片。

### 非分块路径(ratio=2/4)

`csrc/kernels/compressor.h` 的 `compressor_blocks_weighted_sum`(关键字 `if (!useTiled)` 非分块分支)。overlap 时 mergeSize=2*ratio,前半 `[0,ratio)` = 上一窗口 `[:head_dim]`(从 state 读),后半 `[ratio,2*ratio)` = 当前窗口 `[head_dim:]`。`noPredecessor`(overlap 且 `bStart<ratio`,即首个窗口)跳过前半加载、用 `Duplicate` 填 0(kv)/-inf(score)。ape 处理:state 行已含 ape(spill 时烘焙),gmKv 行按**连续后缀** `Add` 预加 ape,随后 softmax 以 `ape=null` 运行(避免重复加)。乒乓:加载(MTE2)↔ 计算(V)↔ 写回(MTE3)用 `EVENT_ID0/1`(MTE2↔V)与 `EVENT_ID2/3`(V↔MTE3)交叉同步,`curr = 1-curr`。

### 分块路径(ratio=128, overlap=0)

`csrc/kernels/compressor.h` 的 `compressor_blocks_weighted_sum`(关键字 `} else {` 分块列切片分支,`const uint32_t slice = calcPad / 2`)。head_dim 按列切成 `slice = 32` float 的 `nSlice` 片,逐片完成全部块的 compress(降低 UB 占用:head_dim=512/ratio=128 时约 128KB ≤ 192KB)。每片入口把 `dcurMask`(低 `dCur` lane 窗口)`set_vector_mask` pin 进寄存器一次,片内 ape 后缀 `Add` 与 `softmax_weighted_sum` 内部调用均以 `isSetMask=false` 读该 pin(等价旧 `SetMask(dCur)` 的掩码寄存器值),ape 预加同样按连续后缀 `Add`。片间复用同一套乒乓缓冲。该路径无 overlap、无 noPredecessor 填充。

### 流水线同步

compress pass 与两个 spill 子函数均用 MTE2(载入)↔ V(计算)↔ MTE3(写回)的 `SetFlag`/`WaitFlag`(AscendC `HardEvent` 形态,事件 ID 交叉计数)同步(无 S 管线标量归约——`softmax_weighted_sum` 全向量),乒乓双缓冲隐藏搬运延迟。spill 子函数进入前预设全部依赖 flag(`csrc/kernels/compressor.h` 的 `compressor_spill_prefill_to_state`(关键字 `SetFlag<HardEvent::MTE3_V>(EVENT_ID2)` 预设段)、`compressor_decode_token_state`(关键字 `SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0)` 预设段))、结束时 `WaitFlag` 清空(`csrc/kernels/compressor.h` 的 `compressor_spill_prefill_to_state`(关键字 `WaitFlag` 清空段)、`compressor_decode_token_state`(关键字 `WaitFlag` 清空段))。compress pass 末尾 `PipeBarrier<PIPE_ALL>()`(`csrc/kernels/compressor.h` 的 `compressor_blocks_weighted_sum`(关键字 `PipeBarrier<PIPE_ALL>`))保证 state 写完成后再进 norm/rope。norm/rope 尾部因核间切分同一 `totalBlockIdx` 区间,每核只读自写行,无需跨核 GM 屏障。

### 关键内存布局要点

- 非分块 UB:8×(mergeSize×paddedHeadDim) + 4×paddedHeadDim 个 float(kv/score 乒乓 + calc + tmp + ape + mx/sm + kvOut 乒乓),`assert(off <= UB_SIZE)`(`csrc/kernels/compressor.h` 的 `compressor_blocks_weighted_sum`(关键字 `assert(off <= UB_SIZE)` 非分块));
- 分块 UB:列切片 32 float,`assert` 验证 head_dim=512/ratio=128 约 128KB ≤ UB(`csrc/kernels/compressor.h` 的 `compressor_blocks_weighted_sum`(关键字 `assert(off <= UB_SIZE)` 分块));
- state 行布局 `[kv | score]`:前 `coff*head_dim` float 为 kv、后 `coff*head_dim` float 为 score(含 ape),`stateRowFloats = 2*coff*head_dim`。

### 片上缓冲分配与占用汇总(AIV UB)

compressor 的全部片上缓冲都在 UB(纯 AIV,`KERNEL_TYPE_MIX_AIV_1_0`,无 L1/L0A/L0B/L0C 占用),分散在四段串行执行的代码里、各自从偏移 0 累加 `off` 排布并复用同一块 UB:compress pass 的非分块/分块两分支(`csrc/kernels/compressor.h` 的 `compressor_blocks_weighted_sum`)按 `useTiled` 二选一,其后 spill 溢写(`compressor_spill_prefill_to_state`)与 decode token 写 state(`compressor_decode_token_state`)依次执行,每段布局各自以 `assert(off <= UB_SIZE)` 把守,峰值取四段最大者而非求和(与上文「关键内存布局要点」的 assert 描述一致)。硬件容量基准(910B/dav C220,NpuArch 2201):UB 192KB(`csrc/kernels/kernel_param.h` 的 `UB_SIZE`,C220 侧 196608B)。dtype 记法:Dtype 为 weightedSum/compressKv 元素类型(bf16/fp16 2B、float 4B;kv/score/state 恒 fp32),布局中仅 `kvOutUb` 两份槽位随 Dtype 变化,下表给两列。典型配置:head_dim=512、ratio=128、overlap=0(DSV4 compress 层),mergeSize=(1+overlap)*ratio=128、coff=1、分块列切片 slice=calcPad/2=32 float(head_dim=512 切 16 片);非分块代表配置取 ratio=4、overlap=1(mergeSize=8,测试矩阵中最重的非分块组合)。

**compress pass,分块路径(ratio=128 时 useTiled 必为真;下表为典型 head_dim=512、ratio=128、overlap=0)**

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | bf16/fp16 占用(B) | float 占用(B) |
|---|---|---|---|---|---|---|
| `kvUb` | `(mergeSize, slice)` | float | 2(事件 ID0/1) | `mergeSize*slice*sizeof(float)` | 32768 | 32768 |
| `scoreUb` | `(mergeSize, slice)` | float | 2(事件 ID0/1) | `mergeSize*slice*sizeof(float)` | 32768 | 32768 |
| `kvCalcUb` | `(mergeSize, slice)` | float | 1 | `mergeSize*slice*sizeof(float)` | 16384 | 16384 |
| `scoreCalcUb` | `(mergeSize, slice)` | float | 1 | `mergeSize*slice*sizeof(float)` | 16384 | 16384 |
| `kvOutF32Ub` | `(slice,)` | float | 1 | `slice*sizeof(float)` | 128 | 128 |
| `kvOutUb` | `(slice,)` | Dtype | 2(事件 ID2/3) | `slice*sizeof(Dtype)` | 128 | 256 |
| `mxUb` | `(slice,)` | float | 1 | `slice*sizeof(float)` | 128 | 128 |
| `smUb` | `(slice,)` | float | 1 | `slice*sizeof(float)` | 128 | 128 |
| `tmpUb` | `(mergeSize, slice)` | float | 1 | `mergeSize*slice*sizeof(float)` | 16384 | 16384 |
| `apeUb` | `(mergeSize, slice)` | float | 1 | `mergeSize*slice*sizeof(float)` | 16384 | 16384 |
| **合计** | | | | | **131584** | **131712** |

**compress pass,非分块路径(ratio=2/4;下表为 head_dim=512、ratio=4、overlap=1,mergeSize=8、paddedHeadDim=ROUND_UP(head_dim, 64)=512)**

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | bf16/fp16 占用(B) | float 占用(B) |
|---|---|---|---|---|---|---|
| `kvUb` | `(mergeSize, paddedHeadDim)` | float | 2(事件 ID0/1) | `mergeSize*paddedHeadDim*sizeof(float)` | 32768 | 32768 |
| `scoreUb` | `(mergeSize, paddedHeadDim)` | float | 2(事件 ID0/1) | `mergeSize*paddedHeadDim*sizeof(float)` | 32768 | 32768 |
| `kvOutUb` | `(paddedHeadDim,)` | Dtype | 2(事件 ID2/3) | `paddedHeadDim*sizeof(Dtype)` | 2048 | 4096 |
| `kvCalcUb` | `(mergeSize, paddedHeadDim)` | float | 1 | `mergeSize*paddedHeadDim*sizeof(float)` | 16384 | 16384 |
| `scoreCalcUb` | `(mergeSize, paddedHeadDim)` | float | 1 | `mergeSize*paddedHeadDim*sizeof(float)` | 16384 | 16384 |
| `mxUb` | `(paddedHeadDim,)` | float | 1 | `paddedHeadDim*sizeof(float)` | 2048 | 2048 |
| `smUb` | `(paddedHeadDim,)` | float | 1 | `paddedHeadDim*sizeof(float)` | 2048 | 2048 |
| `tmpUb` | `(mergeSize, paddedHeadDim)` | float | 1 | `mergeSize*paddedHeadDim*sizeof(float)` | 16384 | 16384 |
| `apeUb` | `(mergeSize, paddedHeadDim)` | float | 1 | `mergeSize*paddedHeadDim*sizeof(float)` | 16384 | 16384 |
| **合计** | | | | | **137216** | **139264** |

**spill:prefill 尾段溢写(`compressor_spill_prefill_to_state`;典型 head_dim=512、overlap=0,rowStride=ROUND_UP(coff*head_dim, 64)=512,SPILL_ROWS=4;全 float,与 Dtype 无关)**

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | 占用(B) |
|---|---|---|---|---|---|
| `kvUb` | `(SPILL_ROWS, rowStride)` | float | 2(事件 ID0/1) | `SPILL_ROWS*rowStride*sizeof(float)` | 16384 |
| `scoreUb` | `(SPILL_ROWS, rowStride)` | float | 2(事件 ID0/1) | 同上 | 16384 |
| `apeUb` | `(SPILL_ROWS, rowStride)` | float | 2(事件 ID0/1) | 同上 | 16384 |
| `scoreOutUb` | `(SPILL_ROWS, rowStride)` | float | 2(事件 ID2/3) | 同上 | 16384 |
| `calcUb` | `(SPILL_ROWS, rowStride)` | float | 1 | 同上 | 8192 |
| **合计** | | | | | **73728** |

**decode token 写 state(`compressor_decode_token_state`;典型 head_dim=512、overlap=0,full_dim=512;全 float,与 Dtype 无关)**

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | 占用(B) |
|---|---|---|---|---|---|
| `kvUb` | `(full_dim,)` | float | 2(事件 ID0/1) | `full_dim*sizeof(float)` | 4096 |
| `scoreUb` | `(full_dim,)` | float | 2(事件 ID0/1) | 同上 | 4096 |
| `apeUb` | `(full_dim,)` | float | 2(事件 ID0/1) | 同上 | 4096 |
| `calcUb` | `(full_dim,)` | float | 2(事件 ID0/1) | 同上 | 4096 |
| `outUb` | `(full_dim,)` | float | 2(事件 ID2/3) | 同上 | 4096 |
| **合计** | | | | | **20480** |

**占用汇总**(四段布局串行复用同一 UB,各行 = 对应表合计 vs 容量;峰值取最大一段,非求和):

| 布局(阶段) | 硬件容量 | bf16/fp16 占用(B) | 占比 | float 占用(B) | 占比 |
|---|---|---|---|---|---|
| compress pass(分块,head_dim=512/ratio=128) | 192 KB | 131584 | 66.9% | 131712 | 67.0% |
| compress pass(非分块,head_dim=512/ratio=4/overlap=1) | 192 KB | 137216 | 69.8% | 139264 | 70.8% |
| spill 溢写(head_dim=512/overlap=0) | 192 KB | 73728 | 37.5% | 73728 | 37.5% |
| decode token 写 state(head_dim=512/overlap=0) | 192 KB | 20480 | 10.4% | 20480 | 10.4% |

要点:

- **分块路径的约 128KB 断言即容量来源**:`compressor_blocks_weighted_sum` 分块分支末尾 `assert(off <= UB_SIZE)` 在典型 head_dim=512、ratio=128 下合计 131584 B(约 128.5KB ≤ 192KB),与上文「分块列切片 32 float、head_dim=512/ratio=128 时约 128KB ≤ 192KB」一致;host 的 `compCheck` 只做 shape/dtype 一致性校验,容量边界全部由 kernel 侧各段 `assert` 把守;
- 8 个 `(mergeSize, slice)` 大缓冲(kv/score 乒乓 + kvCalc + scoreCalc + tmp + ape,共 131072 B)占分块布局的 99% 以上,是绝对大头;Dtype 仅影响 `kvOutUb` 两份槽位(bf16/fp16 共 128 B,float 共 256 B);
- `useTiled` 判据 `(8*mergeSize + 4)*paddedHeadDim*sizeof(float) > UB_SIZE` 把 `kvOutUb` 按 float 上界估算(即上文「8×(mergeSize×paddedHeadDim) + 4×paddedHeadDim 个 float」),对 2B Dtype 偏保守;ratio=128 时 mergeSize=128,判据必然为真,必走分块;
- 四段串行复用同一 UB,峰值取最大段——ratio=4/overlap=1 时 spill 反超 compress(rowStride=1024,合计 147456 B = 75%),是该配置下的峰值段;norm/RoPE 尾部(`norm.h`/`rope_complex_and_cache.h`)另有独立 UB 布局,容量见对应文档。

## 关键代码位置

- 模板入口/统一路径分派:`csrc/kernels/compressor.h` 的 `compressor` 模板函数
- compress pass(加权求和 + spill/decode 触发):`csrc/kernels/compressor.h` 的 `compressor_blocks_weighted_sum`
- prefill 尾段溢写:`csrc/kernels/compressor.h` 的 `compressor_spill_prefill_to_state`
- decode token 写 state:`csrc/kernels/compressor.h` 的 `compressor_decode_token_state`
- softmax 加权求和:`csrc/kernels/compressor.h` 的 `softmax_weighted_sum`
