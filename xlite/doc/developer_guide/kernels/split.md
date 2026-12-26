# split

## 功能概述

通用字节级拆分（deinterleave）：把一个连续输入缓冲区按"packet（包）× 段"模型拆散到最多 8 个输出张量。输入被视为 `numPackets` 个包，每包由 nOutputs 段顺序组成、第 j 段长 `sizes[j]` 字节；对包 i 和段 j：`sizes[j]` 字节从 `in + i*totalSize + outOff[j]` 拷到 `outputs[j] + i*sizes[j]`。它是 MoE packedRecv（AllGather 后）解包路径的核心，单次 kernel launch 取代逐包逐段的 memcpy 风暴。列拆分 `split_col` 也复用同一 kernel（host 侧以 numPackets=行数调用）。

## 输入输出参数

| 参数 | 方向 | Shape | Dtype | 说明 |
|------|------|-------|-------|------|
| in | 输入 | [numPackets * totalSize] 字节 | 任意 | 连续输入；totalSize = Σ sizes[j] |
| out0..out7 (outputs) | 输出 | out_j 为 [numPackets * sizes[j]] 字节 | 任意 | 最多 8 个输出；`split_col` 场景为 `[rows, widths[j]]`（每行取一段） |
| s0..s7 (sizes) | 标量 | - | uint64_t | 各段字节数。flat split 由 Python 侧显式传入（字节，`tests/kernels/test_split.py` 的 `split(rt, in_, outputs, sizes_bytes, num_packets)` 调用）；split_col 由 host 侧按 `outputs[i].shape.back() * elemSize` 计算（`csrc/op.cpp` 的 `XliteOpSplitCol`，关键字 `s[i] = static_cast<uint64_t>(outputs[i].shape.back()) * elemSize`） |
| nOutputs | 标量 | - | uint32_t | 输出个数 |
| numPackets | 标量 | - | uint32_t | 包数；split_col 场景 = 输入的前导维乘积（行数，`csrc/op.cpp` 的 `XliteOpSplitCol`，关键字 `height = std::accumulate` / `static_cast<uint32_t>(height)`） |
| totalSize | 标量 | - | uint64_t | 单包字节数 Σ sizes[j] |

Python 调用方式：

- flat：`split(rt, in_, outputs, sizes_bytes, num_packets)`（`tests/kernels/test_split.py` 的 `split(...)` 调用段），sizes 为每段字节数；
- 列拆分：`split_col(rt, x, [q, k, v])`（`tests/kernels/test_split_col.py` 的 `split_col` 调用段），等价 `torch.split(x, width, dim=2)`。

## 支持的数据类型

| 变体 | 源文件 | kernel 符号 |
|------|--------|-------------|
| 纯 cpp，dtype 无关（byte-wise 拷贝） | `csrc/kernels/split.cpp` | `split` |

host 侧不做 dtype 分派；测试覆盖 float16/bfloat16/float32/int32/int8（`tests/kernels/test_split.py` 的 `check_split` 用例段）、split_col 覆盖 bf16/fp16（`tests/kernels/test_split_col.py` 的 `test_split_col` 用例段）。仅支持 `__DAV_C220_VEC__` / `__DAV_C310_VEC__`（双架构守卫，C220 与 C310/A5 向量核均有实现）。`concat`（`csrc/kernels/concat.cpp`）是其镜像操作。

## 实现原理

### 段偏移表与任务切分（`csrc/kernels/split.cpp` 的 `split_kernel`，关键字 `outOff[i] = outOff[i - 1] + sizes[i - 1]` 前缀和与 `for (uint64_t gbo =` 任务切分段）

- `outOff[j]`：输出 j 的段在包内的起始字节偏移（前缀和，`csrc/kernels/split.cpp` 的 `split_kernel`，关键字 `outOff[i] = outOff[i - 1] + sizes[i - 1]` 前缀和段）；
- 总工作量 = `totalBytes = numPackets * totalSize`。block 以 `segBufSize`（半个 UB）为步长跨步切分平坦源区间 `[0, totalBytes)`：`for (gbo = (uint64_t)block_idx * segBufSize; gbo < totalBytes; gbo += (uint64_t)block_num * segBufSize)`。头注释说明该平坦切分让所有块均分工作、不随 packet/输出数变少而闲置（`csrc/kernels/split.cpp` 的 `split_kernel`，关键字 `a job-per-packet split leaves cores idle` 注释段——旧的按 job 分任务在 numPackets==1 时大量核闲置）；
- block 数由 host 侧按 `numPackets * totalSize` 字节缩放（`CopyKernelBlockNum`，tilePerCore≈2MB，`csrc/op.cpp` 的 `CopyKernelBlockNum` 定义与 `XliteOpSplitCol` / `XliteOpSplit` 中的调用点）。

### 子段分解与乒乓搬运（`csrc/kernels/split.cpp` 的 `split_kernel`，关键字 `while (remain > 0)` 子段分解段）

每个 block 处理 `[gbo, gbo+remain)` 源区间，按"输出/包边界"切子段：

1. 包内偏移 `inPkt = segGbo % totalSize`，线性查找覆盖它的输出 o（`while (o+1 < nOutputs && inPkt >= outOff[o+1]) o++`，`csrc/kernels/split.cpp` 的 `split_kernel`，关键字 `while (o + 1 < nOutputs && inPkt >= outOff[o + 1])` 查找段）；
2. `take = min(remain, sizes[o] - localOff, segBufSize)`；take 以 segBufSize 为上限的兜底仅发生在单段超过半个 UB 时（源在单个输出内仍连续，直接再切，`csrc/kernels/split.cpp` 的 `split_kernel`，关键字 `cap to UB half` 注释段）；
3. 源段是连续的：`CopyGmToUbufAligned(UbView(dataBuf[curr], segBufSize), GmView(inGm + segGbo), take)`（kernel_macro.h 的字节粒度 GM→UB 读 helper，UB/GM 侧为裸指针上的 `UbView`/`GmView` 视图，见「AscendC 迁移说明」）；
4. 写出目标需要重算（挂起的 pendGbo 是平坦偏移，写时重新分解为 `(pkt', o', localOff')`，nOutputs≤8 所以代价很低）：`CopyUbufToGmAligned(GmView(outGm[o'] + pkt'*sizes[o'] + localOff'), UbView(dataBuf[1-curr], segBufSize), pendSize)`（`csrc/kernels/split.cpp` 的 `split_kernel`，关键字 `pendGbo maps to` / 写出重算段）；
5. 乒乓：读当前段入 `dataBuf[curr]` 与写上一段出 `dataBuf[1-curr]` 重叠；循环外 flush 最后一段。

与 concat 相同，每个子段固定从所在半区偏移 0 开始以满足 MTE3 读 UB 源的 block 对齐要求（`csrc/kernels/split.cpp` 的 `split_kernel`，关键字 `Ping-pong UB staging` 注释段）。

### 流水线同步

初始 `SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0/1)` 预置两半区（`csrc/kernels/split.cpp` 的 `split_kernel`，关键字 `Seed both MTE3->MTE2 flags` 段）；每轮"写上一段 / 读当前段"用 `HardEvent::MTE2_MTE3`、`HardEvent::MTE3_MTE2` 的对应 EVENT_ID 握手；末尾 `WaitFlag` ID0/1 + `PipeBarrier<PIPE_ALL>()` 收尾（`csrc/kernels/split.cpp` 的 `split_kernel`，关键字 `PipeBarrier<PIPE_ALL>` 收尾段）。搬运原语按字节数 32B 整倍数与否二分派（32B 整倍数走元素计数 `DataCopy`，其余走字节粒度 `DataCopyPad`，kernel_macro.h 的 `CopyGmToUbufAligned` / `CopyUbufToGmAligned`，调用点在裸指针上经 `UbView`/`GmView` 构造视图），支持任意奇数字节段。

### AscendC 迁移说明（路线 A）

内核已从 CCE 内联 API 迁移到 AscendC 官方 API（路线 A：保结构换 API）。函数骨架、ping-pong UB 半区布局与"写上一段/读当前段"事件编排、`__DAV_C220_VEC__`/`__DAV_C310_VEC__` 双架构守卫、`extern "C" split` 入口签名（launch stub `aclrtlaunch_split` 参数不变）全部保留；UB 偏移布局与迁移前逐字节一致。迁移初版曾把输入/逐输出 GM 基址绑成 `GlobalTensor` 对象、乒乓半区存成运行时下标选择的 `LocalTensor` 数组；后随 auto-sync 修复（`acb91cb4`）恢复 a6d49217 的裸指针存储形态——GM 基址（含逐输出数组）与 UB 半区均回到裸 `__gm__ uint8_t *` / `__ubuf__ uint8_t *`，每次搬运在调用点经 `kernel_macro.h` 的 `GmView`/`UbView` 构造局部张量视图，使张量 position 保持编译期常量（运行时下标选 tensor 会让 `GetPosition()` 退化为运行期加载，`--cce-auto-sync` 因此给每个搬运点武装 `set_flag/wait_flag` 对，见 `acb91cb4`：split TU 同步字 12 → 0）。替换映射（"AscendC"列为现行形态，逐条与 dav_c220 实现核对，Level-2/count 调用落到同一条 CCE 指令）：

| 原 CCE | AscendC（现行形态） | 说明 |
|---|---|---|
| `(__ubuf__ uint8_t *)((uintptr_t)0 / (uintptr_t)halfBuf)` ping-pong 裸指针数组 | 同款裸 `__ubuf__ uint8_t *dataBuf[2]`，每次搬运在调用点 `UbView(dataBuf[i], segBufSize)` 构造视图 | 与原形态同一指针数组；半区起点 0 与 98304 均 32B 对齐（字节粒度 Pad 路径的 UB 侧硬约束） |
| `(__gm__ uint8_t *)in + segGbo` / `(__gm__ uint8_t *)outputs[o] + ...` | 裸 `__gm__ uint8_t *inGm` / `outGm[8]`，搬运点 `GmView(inGm + segGbo)` / `GmView(outGm[o] + ...)` | 与原裸指针算术同一形态 |
| `CopyGmToUbufAligned` / `CopyUbufToGmAligned` 三分派（共享 helper，裸指针签名） | 同名共享 helper 直调（张量签名，`kernel_macro.h`）：32B 整倍数 → 元素计数 `DataCopy`（uint8_t 元素数=字节数）；其余 → `DataCopyPad` + `DataCopyExtParams` | uint8_t 下 Pad 固定落到 `copy_gm_to_ubuf_align_b8` / `copy_ubuf_to_gm_align_b8`，与原 helper 偶数字节走的 b16 原语搬同样字节（奇数字节本就走 b8）；`DataCopyExtParams` 的 `blockLen`（字节）是 uint32，等价原 helper 的 lenBurst 位宽——`DataCopyParams.blockLen` 是 uint16，>64KiB 的非对齐 take 会被截断 |
| `set_flag/wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0 + 半区)` | `SetFlag/WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0 + 半区)`（MTE2↔MTE3 反向同式） | 事件 ID 为运行时实参（0/1 动态选择），编排逐条平移不重设计 |
| `pipe_barrier(PIPE_ALL)` | `PipeBarrier<PIPE_ALL>()` | |
| `set_atomic_none()` + `set_mask_norm()` + `set_vector_mask(-1,-1)` | `SetAtomicNone()` + `set_mask_norm()` + `set_vector_mask((uint64_t)-1,(uint64_t)-1)`（原样保留） | 入口 mask 初始化已恢复，避免依赖前序算子的 mask 状态 |
| `block_idx` / `block_num` | 裸内建 `block_idx` / `block_num`（迁移初版曾换 `GetBlockIdx()`/`GetBlockNum()`，后随全仓 `6e342119` 恢复） | |

验证（Ascend910B3 / CANN 9.1.0，NPU 6，迁移前后各跑一遍）：`tests/kernels/test_split.py` 全部 166 例 PASS（小尺寸 5 dtype × numPackets{1,2,4,8} × 7 组 sizes 含奇数字节段 [1]/[7,3]、多核大尺寸 fp16/bf16、minimax_m2 规模（m=32768，~230MB/packet）），迁移前后逐场景一致；`tests/kernels/test_split_col.py`（8×4096×6144 bf16 三等分，numPackets=32768 的列拆分路径）迁移前后均通过。数值为纯字节搬运，天然逐位一致。

### 边界处理与 host 侧校验

- `numPackets == 0 || nOutputs == 0 || totalSize == 0` 直接返回（`csrc/kernels/split.cpp` 的 `split_kernel`，关键字 `if (numPackets == 0 || nOutputs == 0 || totalSize == 0)` 早返回段）；
- 超过 8 个输出时 host 侧回退为逐包逐段 `aclrtMemcpyAsync`（`csrc/op.cpp` 的 `XliteOpSplit`，关键字 `Fallback for the rare > maxOutputs case` 段）；
- Python 侧校验：`outputs.size() == sizes.size()`、`totalSize * numPackets == in.bytes`、每个 `outputs[j].bytes >= sizes[j] * numPackets`（防止越界写设备内存，`csrc/_C.cpp` 的 `Split` wrapper，关键字 `outputs count` / `input bytes` / `numPackets*sizes` 校验段，测试 `tests/kernels/test_split.py` 的 undersized output 拒绝用例段 专门验证 undersized output 被拒绝）；`split_col` 额外校验各输出 dtype/前导维一致且列宽之和等于输入列宽（`csrc/op.cpp` 的 `XliteOpSplitCol`，关键字 `XliteOpSplitCol: outputs must share dtype` / `sum(outputs last dim)` 校验段）。

### 片上缓冲分配与占用汇总（AIV UB）

`split_kernel`（`csrc/kernels/split.cpp` 的 `split_kernel`）把 UB 静态均分为两半作乒乓 staging：`dataBuf[0]` 在偏移 0、`dataBuf[1]` 在偏移 `halfBuf = UB_SIZE / PINGPONG`；每个子段固定从所在半区偏移 0 起排（MTE3 读 UB 源要求 32B block 对齐）。硬件容量基准（910B/dav C220，NpuArch 2201）：AIV UB 预算取 `UB_SIZE=192KB`（`csrc/kernels/kernel_param.h` 的 `UB_SIZE`，4KB×48 bank），各 AIV block 各持一份独立 UB、布局相同。dtype 记法：kernel 按字节搬运（`__ubuf__ uint8_t` 裸指针 + `UbView` 视图），任意 dtype 只影响字节总数、不影响缓冲布局，占用单列。典型配置：MoE packedRecv 解包镜像（bf16、hidden=7168，最大输出段 14336 B/包；hoist 量化时 int8 段 7168 B/包，fp16/bf16 同取）——子段按输出/包边界切分，单段上限 `segBufSize = halfBuf`，占用不随配置变化。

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

- **UB 静态均分两半、恰好占满 192KB**：槽位由 `UB_SIZE / PINGPONG` 编译期固定，占比恒 100%，与输出个数、段宽、dtype 均无关；
- 单个子段上限 `segBufSize = 98304 B`（半个 UB），`take` 的钳位只在单个输出段超过半 UB 时触发（源仍连续、直接再切，见上文「子段分解与乒乓搬运」）；
- 无 kernel 侧容量断言；容量相关的 host 侧控制只有按 `numPackets*totalSize` 缩放 block 数（`CopyKernelBlockNum`，tilePerCore≈2MB）、超过 8 个输出回退 `aclrtMemcpyAsync` 与 Python 侧 `outputs[j].bytes >= sizes[j]*numPackets` 防越界校验（见上文「边界处理与 host 侧校验」）；
- 乒乓以 `EVENT_ID0/1` 区分两个半区，读当前段与写上一段重叠（见上文「流水线同步」）。
