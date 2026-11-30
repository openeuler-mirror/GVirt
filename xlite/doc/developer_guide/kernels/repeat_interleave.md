# repeat_interleave

## 功能概述

线性注意力（GDN Step 6）的头扩展（head expansion）：把 K 头个数的每个 head 复制 `expand = nVHeads/nKHeads` 份到 V 头维度，语义为 `dst[t, h*expand + e, :] = src[t, h, :]`（等价 ExpandLinearHeads / torch.repeat_interleave 在头维的扩展）。纯按字节的 GM→GM 拷贝，dtype 无关；用单次 kernel launch 取代原先 host 侧每层 `nKHeads*expand` 次小尺寸 `aclrtMemcpyAsync`（decode 场景约 96 次 256B 拷贝/层，主导 host 耗时约 1ms/层，`csrc/kernels/repeat_interleave.cpp` 文件头注释，`repeat_interleave_kernel` 语义说明）。

## 输入输出参数

| 参数 | 方向 | Shape | Dtype | 说明 |
|------|------|-------|-------|------|
| in | 输入 | [num_tokens, nKHeads * headBytes]（按字节，token 主序、头内连续） | 任意（按字节搬运） | 输入 token×K 头矩阵 |
| out | 输出 | [num_tokens, nVHeads * headBytes] | 同 in（字节层面无需一致） | 输出 token×V 头矩阵，nVHeads == nKHeads * expand |
| numTokens | 标量 | - | uint32_t | token 数 T |
| nKHeads | 标量 | - | uint32_t | 源头数 |
| nVHeads | 标量 | - | uint32_t | 目标头数，须被 nKHeads 整除（host 侧强校验，`csrc/op.cpp` 的 `XliteOpRepeatInterleave`，关键字 `nVHeads % nKHeads != 0`） |
| headBytes | 标量 | - | uint32_t | 每头字节数 = headDim * elemSize（原由 `csrc/model.cpp` 的 `ExpandLinearHeads` 以 `headBytes = headDim * XDtypeBit(in.dtype) / 8` 计算，该调用方已移除），上限 96KB（`csrc/op.cpp` 的 `XliteOpRepeatInterleave`，关键字 `kMaxHeadBytes`、`96 * 1024`） |

Python 侧无独立测试脚本，C++ 侧亦无测试触达。host 入口 `XliteOpRepeatInterleave`（`csrc/op.cpp` 的 `XliteOpRepeatInterleave`）在当前代码树中**无任何调用方**：原调用方为模型层 `ExpandLinearHeads`（其 per-token `aclrtMemcpyAsync` 小拷贝循环已被 `ac48faed` 融合为本 kernel），后随 GDN 原生 paged 算子替换（`d5347ad5`）移除 `ExpandLinearHeads`，本 kernel 自此成为无调用方的死代码。host 侧对非法维度与 `headBytes > 96KB` 的校验仍在（关键字 `invalid dims`、`kMaxHeadBytes`），作为将来复用时的防御保留。

## 支持的数据类型

| 变体 | 源文件 | kernel 符号 |
|------|--------|-------------|
| 纯 cpp，dtype 无关（byte-wise 拷贝） | `csrc/kernels/repeat_interleave.cpp` | `repeat_interleave` |

host 侧不做 dtype 分派，元素大小通过 headBytes（字节数）传入；仅支持 `__DAV_C220_VEC__`。

## 实现原理

### 任务切分：按输出头段并行（`csrc/kernels/repeat_interleave.cpp` 的 `repeat_interleave_kernel`，关键字 `totalSegs`、`for (uint64_t seg = (uint64_t)GetBlockIdx()`）

工作单元 = 一个输出头段 `(t, hv)`，共 `totalSegs = numTokens * nVHeads` 段。block 以步长 `GetBlockNum()` 认领段：`for (seg = (uint64_t)GetBlockIdx(); seg < totalSegs; seg += (uint64_t)GetBlockNum())`。每段：

- `t = seg / nVHeads`，`hv = seg % nVHeads`，源头 `kh = hv / expand`；
- 源地址 `src = t * (nKHeads*headBytes) + kh * headBytes`（同一 K 头被 expand 个输出段读取，`csrc/kernels/repeat_interleave.cpp` 的 `repeat_interleave_kernel`，关键字 `uint64_t src = t * nkRowBytes`）；
- 目标地址 `dst = t * (nVHeads*headBytes) + hv * headBytes`。

block 数由 host 侧按段数缩放：decode（约 48 段）只起几个 block，prefill（约 24576 段）打满全部 AIV（`csrc/op.cpp` 的 `ConvKernelBlockNum`，及其在 `XliteOpRepeatInterleave` 中以 `tilePerCore=4096` 调用处，关键字 `ConvKernelBlockNum(rt, totalSegs, /*tilePerCore=*/4096)`）。

### UB staging 与乒乓（`csrc/kernels/repeat_interleave.cpp` 的 `repeat_interleave_kernel`，关键字 `PINGPONG`、`halfBuf`）

- UB 分成两半（`PINGPONG=2`，`halfBuf = UB_SIZE/2`）：`dataBuf[0]`、`dataBuf[1]`。headBytes 通常很小（≤512B），单段总能放进半个 UB；防御性地把 `segBytes` 钳到 halfBuf（`csrc/kernels/repeat_interleave.cpp` 的 `repeat_interleave_kernel`，关键字 `if (segBytes > halfBuf)`）。
- 每段数据路径：GM(src) --MTE2--> UB(dataBuf[curr]) --MTE3--> GM(dst)。段 i 读入 `dataBuf[i%2]`，同时上一段从 `dataBuf[(i-1)%2]` 写出 —— 乒乓使读写下一次段可重叠。
- 由于 MTE2 写 UB 目的地址、MTE3 读 UB 源地址都要求 block 对齐，每段固定从所在半区的偏移 0 开始（`csrc/kernels/repeat_interleave.cpp` 的 `repeat_interleave_kernel` 头注释，关键字 `// UB ping-pong staging`）。

### 流水线同步

- 初始 `SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0/1)` 各一次，预置两个半区可用（`csrc/kernels/repeat_interleave.cpp` 的 `repeat_interleave_kernel`，关键字 `SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0)`、`SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1)`）；
- 每轮：先写上一段（`WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0+wbuf)` 确保 wbuf 已读完 → UB→GM 搬运 → `SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0+wbuf)` 归还 wbuf），再读当前段（`WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0+curr)` 等 curr 空闲 → GM→UB 搬运 → `SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0+curr)` 通知可写）（`csrc/kernels/repeat_interleave.cpp` 的 `repeat_interleave_kernel`，关键字 `WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0 + wbuf)`）；
- 循环外 flush 最后一个 pending 段，末尾 `WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0/1)` + `PipeBarrier<PIPE_ALL>()` 收尾（`csrc/kernels/repeat_interleave.cpp` 的 `repeat_interleave_kernel`，关键字 `PipeBarrier<PIPE_ALL>`）。
- 搬运原语：连续字节搬运直调共享 helper `CopyGmToUbufAligned`/`CopyUbufToGmAligned`——helper 内部按 32B 对齐自适应分派（32B 整倍数字节数走块计数 `DataCopy`，其余走字节粒度 `DataCopyPad`，GM→UB 方向补默认零填充实参），uint8 元素视图下元素数==字节数。

### 边界处理

`numTokens/nKHeads/nVHeads/headBytes` 为 0、`nVHeads % nKHeads != 0`、`expand == 0` 时 kernel 直接返回（`csrc/kernels/repeat_interleave.cpp` 的 `repeat_interleave_kernel`，关键字 `if (numTokens == 0 || nKHeads == 0 || nVHeads == 0 || headBytes == 0)`、`if (nVHeads % nKHeads != 0)`、`if (expand == 0)`）；host 侧对非法维度与 `headBytes > 96KB` 提前抛错（`csrc/op.cpp` 的 `XliteOpRepeatInterleave`，关键字 `kMaxHeadBytes`、`invalid dims`）。

### 片上缓冲分配与占用汇总（AIV UB）

`repeat_interleave_kernel`（`csrc/kernels/repeat_interleave.cpp` 的 `repeat_interleave_kernel`）把 UB 静态均分为两半作乒乓 staging：`dataBuf[0]` 在偏移 0、`dataBuf[1]` 在偏移 `halfBuf = UB_SIZE / PINGPONG`；每个输出头段固定从所在半区偏移 0 起排（MTE2 写 UB 目的、MTE3 读 UB 源均要求 32B block 对齐）。硬件容量基准（910B/dav C220，NpuArch 2201）：AIV UB 预算取 `UB_SIZE=192KB`（`csrc/kernels/kernel_macro.h` 的 `UB_SIZE`，4KB×48 bank），各 AIV block 各持一份独立 UB、布局相同。dtype 记法：kernel 按 `LocalTensor<uint8_t>`（迁移自 `__ubuf__ uint8_t` 裸指针，两个槽位以 `(TPosition, addr, size)` 三参构造绑定原偏移 0 / halfBuf）字节搬运，headBytes 以字节数传入，dtype 不影响缓冲布局，占用单列。典型配置：GDN 头扩展 headDim=128、bf16（headBytes=256 B），decode 约 48 段/层、prefill 约 24576 段——单段数据远小于槽位，占用不随配置变化。

**AIV UB（预算 `UB_SIZE=192KB`）**

| 变量 | shape（每份） | dtype | 乒乓个数 | 单份大小 | 占用(B) |
|---|---|---|---|---|---|
| `dataBuf[curr]` | 单段 `min(headBytes, halfBuf)` 字节 | uint8 | 2（事件0/1） | `UB_SIZE / PINGPONG` | 196608 |
| **合计** | | | | | **196608** |

**占用汇总**（占用 vs 硬件容量；字节数）：

| 存储级 | 硬件容量 | 占用 | 占比 |
|---|---|---|---|
| UB | 192 KB | 196608 B | 100% |

要点：

- **UB 静态均分两半、恰好占满 192KB**：槽位由 `UB_SIZE / PINGPONG` 编译期固定，占比恒 100%，与 headBytes、头数、dtype 均无关；
- host 侧 `kMaxHeadBytes = 96KB`（`csrc/op.cpp` 的 `XliteOpRepeatInterleave`）恰等于半个 UB（98304 B），即 host 校验的容量来源就是 UB 半区槽位；kernel 内 `segBytes` 钳到 `halfBuf` 是同一边界的防御性兜底；
- 实际段数据典型仅 256 B（decode，headDim=128、bf16），槽位利用率很低，是以固定半区乒乓换取「读下一段与写上一段重叠」的设计选择（见上文「UB staging 与乒乓」）；
- 乒乓以 `EVENT_ID0/1` 区分两个半区（见上文「流水线同步」）。
