# concat

## 功能概述

通用字节级拼接：把最多 8 个输入张量的原始字节顺序拼成一个连续输出缓冲区（一维 flat concat，即 torch.cat(dim=0) 的字节版）。kernel 按"packet（行）× 列宽"的统一模型实现，`concat` 是 `numPackets=1` 的退化情形；列拼接版本见 `concat_col`（同文件导出）。纯字节搬运，dtype 无关，不同 dtype/shape 的输入可混合拼包，只要输出字节数等于输入字节数之和。单次 kernel launch 取代逐 tensor 的 memcpy 序列（MoE packedSend 打包路径）。

## 输入输出参数

以 `concat`（flat）入口为准（`csrc/kernels/concat.cpp` 的 `concat` 函数）：

| 参数 | 方向 | Shape | Dtype | 说明 |
|------|------|-------|-------|------|
| in0..in7 (inputs) | 输入 | 任意（取字节数 s_i = tensor.bytes） | 任意 | 最多 8 个（`XLITE_CONCAT_SPLIT_MAX_INPUTS = 8`，`csrc/kernels/concat.cpp` 的 `XLITE_CONCAT_SPLIT_MAX_INPUTS` 宏）；不足 8 个时多余指针/size 为 0 |
| out | 输出 | 一维（totalBytes 字节） | 任意 | out.bytes 必须等于 Σ s_i（host 侧校验，`csrc/_C.cpp` 的 `Concat` wrapper，关键字 `output bytes` / `sum(inputs bytes)` 校验段） |
| s0..s7 | 标量 | - | uint64_t | 各输入的字节数 |
| nInputs | 标量 | - | uint32_t | 实际输入个数 |
| totalBytes | 标量 | - | uint64_t | Σ s_i，即 flat 输出总字节数 |

统一模型（`concat_kernel`，`csrc/kernels/concat.cpp` 的 `concat_kernel` 函数签名段）中每个输入视为 `[numPackets, sizes[i]]`（sizes[i] = 每行字节数），输出为 `[numPackets, totalSize]`（totalSize = Σ sizes[i]），语义：`out[pkt, inOff[i] : inOff[i]+sizes[i]] = inputs[i][pkt, :]`。flat concat 即 numPackets=1、pkt 恒为 0、源地址退化为平铺的 inOff（`csrc/kernels/concat.cpp` 的 `concat` 函数，关键字 `Flat concat: a single packet` 注释）。

Python 调用方式（`tests/kernels/test_concat.py` 的 `concat(rt, inputs, out)` 调用）：`concat(rt, inputs, out)`；列拼接 `concat_col(rt, inputs, out)`（`tests/kernels/test_concat_col.py` 的 `concat_col` 调用段）。

## 支持的数据类型

| 变体 | 源文件 | kernel 符号 |
|------|--------|-------------|
| 纯 cpp，dtype 无关（byte-wise 拷贝） | `csrc/kernels/concat.cpp` | `concat`（flat）、`concat_col`（按行/列） |

host 侧不做 dtype 分派；测试覆盖 float16/bfloat16/float32/int32/int8 及混合 dtype 字节拼包（`tests/kernels/test_concat.py` 的 `run_test` / `run_test_mixed_dtypes` 用例段）。仅支持 `__DAV_C220_VEC__` / `__DAV_C310_VEC__`（双架构守卫，C220 与 C310/A5 向量核均有实现）。

## 实现原理

以下针对统一 kernel `concat_kernel`（`csrc/kernels/concat.cpp` 的 `concat_kernel` 函数），`concat`/`concat_col` 都只是它的封装。

### 列偏移表与任务切分

- `inOff[i]`：输入 i 在输出行内的起始列（字节）偏移，前缀和计算（`csrc/kernels/concat.cpp` 的 `concat_kernel`，关键字 `inOff[i] = inOff[i - 1] + sizes[i - 1]` 前缀和段）；
- 总工作量 = `totalBytes = numPackets * totalSize`（输出总字节数）。block 以 `segBufSize`（半个 UB）为步长跨步切分平坦的 `[0, totalBytes)` 区间：`for (bo = block_idx * segBufSize; bo < totalBytes; bo += block_num * segBufSize)`（`csrc/kernels/concat.cpp` 的 `concat_kernel`，关键字 `for (uint64_t bo = (uint64_t)block_idx * segBufSize`），保证不论 packet/输入多少所有核均分数据（头注释：替代旧的按 `numPackets*nInputs` 分任务在少量 job 时闲置大量核的做法，见 split 同源说明）。
- block 数由 host 侧按总字节缩放（`CopyKernelBlockNum`，tilePerCore≈2MB：小传输只起 1 个 block 避免多核 launch+同步开销，大传输打满 AIV，`csrc/op.cpp` 的 `CopyKernelBlockNum` 定义与 `XliteOpConcat` 中的调用点）。

### 子段分解与乒乓搬运（`csrc/kernels/concat.cpp` 的 `concat_kernel`，关键字 `while (remain > 0)` 子段分解段）

每个 block 处理 `[bo, bo+remain)` 区间，按输入边界切成子段：

1. 把平坦输出偏移 `segDstOff` 分解为 `pkt = segDstOff / totalSize`（行号）、`inPkt = segDstOff % totalSize`（行内列偏移）；
2. 线性查找覆盖 inPkt 的输入 idx（`while (idx+1 < nInputs && inPkt >= inOff[idx+1]) idx++`）；
3. 本次取 `take = min(remain, sizes[idx] - localOff, segBufSize)` 字节，源地址为 `inputs[idx] + pkt * sizes[idx] + localOff`（跨行 strided 读，`csrc/kernels/concat.cpp` 的 `concat_kernel`，关键字 `take =` / `CopyGmToUbufAligned` strided 读段）；
4. 乒乓：先把上一子段从 `dataBuf[1-curr]` 写出到输出（连续目标地址 `out + pendDstOff`），再把本子段读入 `dataBuf[curr]` —— 两半 UB 交替，读下一段与写上一段重叠（`csrc/kernels/concat.cpp` 的 `concat_kernel`，关键字 `hasPending` / `CopyUbufToGmAligned` 乒乓段）；
5. 循环结束 flush 最后一个 pending 子段（`csrc/kernels/concat.cpp` 的 `concat_kernel`，关键字 `Flush the last buffered sub-segment` 段）。

每个子段固定从所在半区的偏移 0 开始，因为 MTE2 写 UB 目的、MTE3 读 UB 源都要求 block 对齐（`csrc/kernels/concat.cpp` 的 `concat_kernel`，关键字 `Ping-pong UB staging` 注释段）。

### 流水线同步

初始各 `set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0/1)` 一次预置两个半区可用（`csrc/kernels/concat.cpp` 的 `concat_kernel`，关键字 `Seed both MTE3->MTE2 flags` 段）；每轮"写上一段（wait MTE2→MTE3 + CopyUbufToGmAligned + set MTE3→MTE2）/ 读当前段（wait MTE3→MTE2 + CopyGmToUbufAligned + set MTE2→MTE3）"用对应 EVENT_ID 握手；末尾 `wait_flag` ID0/1 + `pipe_barrier(PIPE_ALL)` 收尾（`csrc/kernels/concat.cpp` 的 `concat_kernel`，关键字 `pipe_barrier(PIPE_ALL)` 收尾段）。搬运原语为 kernel_macro.h 的 `CopyGmToUbufAligned` / `CopyUbufToGmAligned`（张量签名，调用点在裸 `__ubuf__`/`__gm__` 指针上经 `UbView`/`GmView` 构造视图直调，见下节），按字节数 32B 整倍数与否二分派：整倍数走块计数 `DataCopy`，其余按 dtype 宽度落 b8/b16/b32 的 `DataCopyPad`（本 kernel 为 uint8，即 1B 粒度 b8），因此任意奇数字节尾段（如 bf16 奇数宽度、int8 尾巴）都能正确搬运。

### 边界处理与 host 侧校验

- `nInputs == 0 || numPackets == 0 || totalSize == 0` 直接返回（`csrc/kernels/concat.cpp` 的 `concat_kernel`，关键字 `if (nInputs == 0 || numPackets == 0 || totalSize == 0)` 早返回段）；
- 超过 8 个输入时 host 侧回退为逐 tensor 的 `aclrtMemcpyAsync`（`csrc/op.cpp` 的 `XliteOpConcat`，关键字 `Fallback for the rare > maxInputs case` 段）；
- Python 侧校验 `out.bytes == Σ inputs.bytes`，不符抛错（`csrc/_C.cpp` 的 `Concat` wrapper，关键字 `output bytes` / `sum(inputs bytes)` 校验段）；`concat_col` 额外校验各输入 dtype 与前导维一致、out 为 `[times, Σ lastDim]`（`csrc/op.cpp` 的 `XliteOpConcatCol`，关键字 `XliteOpConcatCol: inputs must share dtype` / `out must be [times, sum(inputs last dim)]` 校验段）。

### 片上缓冲分配与占用汇总（AIV UB）

`concat_kernel`（`csrc/kernels/concat.cpp` 的 `concat_kernel`）把 UB 静态均分为两半作乒乓 staging：`dataBuf[0]` 在偏移 0、`dataBuf[1]` 在偏移 `halfBuf = UB_SIZE / PINGPONG`；每个子段固定从所在半区偏移 0 起排（MTE2 写 UB 目的、MTE3 读 UB 源均要求 32B block 对齐）。硬件容量基准（910B/dav C220，NpuArch 2201）：AIV UB 预算取 `UB_SIZE=192KB`（`csrc/kernels/kernel_param.h` 的 `UB_SIZE`，4KB×48 bank），各 AIV block 各持一份独立 UB、布局相同。dtype 记法：kernel 按 `__ubuf__ uint8_t` 字节搬运，任意 dtype 只影响字节总数、不影响缓冲布局，占用单列。典型配置：MoE packedSend 打包（bf16、hidden=7168，最大输入为 token 批，14336 B/token；hoist 量化时 int8 行 7168 B/token，fp16/bf16 同取）——子段按输入/包边界切分，单段上限 `segBufSize = halfBuf`，占用不随配置变化。

**AIV UB（预算 `UB_SIZE=192KB`）**

| 变量 | shape（每份） | dtype | 乒乓个数 | 单份大小 | 占用(B) |
|---|---|---|---|---|---|
| `dataBuf[curr]` | 单个子段，上限 `segBufSize` 字节 | uint8 | 2（事件0/1） | `UB_SIZE / PINGPONG` | 196608 |
| **合计** | | | | | **196608** |

**占用汇总**（占用 vs 硬件容量；字节数）：

| 存储级 | 硬件容量 | 占用 | 占比 |
|---|---|---|---|
| UB | 192 KB | 196608 B | 100% |

要点：

- **UB 静态均分两半、恰好占满 192KB**：槽位由 `UB_SIZE / PINGPONG` 编译期固定，占比恒 100%，与输入个数、行宽、dtype 均无关；
- 单个子段上限 `segBufSize = 98304 B`（半个 UB）：单行（单输入）超过它时在输入内连续再切，行宽小于它时按输入/包边界切分（见上文「子段分解与乒乓搬运」）；
- 无 kernel 侧容量断言；容量相关的 host 侧控制只有按 `totalBytes` 缩放 block 数（`CopyKernelBlockNum`，tilePerCore≈2MB）与超过 8 个输入回退 `aclrtMemcpyAsync`（见上文「边界处理与 host 侧校验」）；
- 乒乓以 `EVENT_ID0/1` 区分两个半区，读当前段与写上一段重叠（见上文「流水线同步」）。

## AscendC 迁移说明（CCE → AscendC，路线 A）

`concat_kernel` 已按路线 A（保结构换 API）从 CCE 内联迁移到 AscendC：函数骨架、乒乓 UB 半区布局（字节偏移 0 与 `UB_SIZE/2`）、MTE3↔MTE2 事件种子与逐子段握手编排、`concat`/`concat_col` 入口签名与 `__DAV_C220_VEC__`/`__DAV_C310_VEC__` 双架构守卫（迁移后由 DAV 双架构化改为 C220/C310 两通道，结构不变）保留，仅把每条 CCE 调用替换为 AscendC 等价 API，搬运字节语义逐位一致。迁移初版曾把 GM 基址绑成 `GlobalTensor` 数组、乒乓半区存成运行时下标选择的 `LocalTensor` 数组；后随 auto-sync 修复（`ceae6b93`）恢复 a6d49217 的裸指针存储形态——GM 基址（含逐输入数组）与 UB 半区均回到裸 `__gm__ uint8_t *` / `__ubuf__ uint8_t *`，每次搬运在调用点经 `kernel_macro.h` 的 `GmView`/`UbView` 构造局部张量视图，使张量 position 保持编译期常量（运行时下标选 tensor 会让 `GetPosition()` 退化为运行期加载，`--cce-auto-sync` 因此给每个搬运点武装 `set_flag/wait_flag` 对，见 `ceae6b93`：concat TU 同步字 24 → 0）。逐项映射（"AscendC"列为现行形态）：

| 原 CCE | AscendC（现行形态） | 备注 |
|---|---|---|
| `(__ubuf__ uint8_t *)dataBuf[2]`（裸整数定址 0 / halfBuf） | 同款裸 `__ubuf__ uint8_t *dataBuf[2]`，每次搬运在调用点 `UbView(dataBuf[i], segBufSize)` 构造视图 | 字节包络（两半 × 96KB）不变；view 就地绑定，position 编译期固定 |
| `(__gm__ uint8_t *)inputs[idx] + off` / `(__gm__ uint8_t *)out + off` | 裸 `__gm__ uint8_t *inGms[8]` / `outGm`，搬运点 `GmView(outGm + off)` / `GmView(inGms[idx] + off)` | 与原裸指针算术同一形态 |
| `CopyGmToUbufAligned` / `CopyUbufToGmAligned`（kernel_macro.h helper，裸指针签名） | 同名共享 helper 直调（张量签名，`kernel_macro.h`），`concat_kernel` 调用点传 `UbView`/`GmView` 视图 | 32B 整倍数 → `DataCopy` count 形态（内部即 `copy_gm_to_ubuf/copy_ubuf_to_gm(0, 1, bytes/32, 0, 0)`）；其余 → `DataCopyPad`（uint8_t 落 `copy_*_align_b8`，与原 helper 偶数尺寸所选 b16 搬运字节一致，R3 unpack_activation 实证） |
| `set_flag` / `wait_flag(PIPE_MTE3, PIPE_MTE2 / PIPE_MTE2, PIPE_MTE3, EVENT_ID0+buf)` | `SetFlag` / `WaitFlag<HardEvent::MTE3_MTE2 / MTE2_MTE3>` | 事件编排逐条平移，动态 EVENT_ID 为运行时实参 |
| `pipe_barrier(PIPE_ALL)` | `PipeBarrier<PIPE_ALL>()` | |
| `block_idx` / `block_num` | 裸内建 `block_idx` / `block_num`（迁移初版曾换 `GetBlockIdx()`/`GetBlockNum()`，后随全仓 `6e342119` 恢复：AscendC 包装每次求值重派生，裸内建步进均匀标量更省） | |
| `set_mask_norm()` + `set_vector_mask(-1,-1)` | `SetAtomicNone()` 后原样保留（legacy 内建形式） | 入口 mask 初始化已恢复，避免依赖前序算子的 mask 状态 |

共享 helper（`kernel_macro.h`）对齐分派的两点说明：

- **字节粒度 pad 路径用 `DataCopyExtParams`（`blockLen` 为 uint32）而非 `DataCopyParams`（`blockLen` 为 uint16）**：子段上限 98304 B（半个 UB），65535 B 以上且非 32B 对齐的子段会截断 uint16 blockLen 造成长度错误；原 CCE `copy_*_align_b8/b16` 的 `lenBurst` 本就是 uint32，ext 形态在 dav_c220 直落同一 intrinsic、字段值一一相同，保住全尺寸语义（当前测试未覆盖 >64KB 非对齐段，属生产可入路径，故必须保留）。GM→UB 方向第 4 参 `DataCopyPadExtParams<uint8_t>()` 须显式传（本 arch 无默认值），全 0 NSDMI 恰等价原 helper 的全 0 padding 实参。
- 原 helper 按字节数奇偶在 b16/b8 间选择、不看地址奇偶；uint8_t 的 `DataCopyPad` 统一落 b8（1B 对齐）。偶数字节数行为与 b16 一致（已实证）；"偶数尺寸 + 奇数 GM 地址"（需前置输入字节宽为奇数、后续偶宽输入才出现）在原实现走 b16 属潜在缺陷场景，迁移后走 b8 反而正确——常规输入（各输入字节宽全偶，平坦偏移恒偶）不会触达，属行为差异备案。
