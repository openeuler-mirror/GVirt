# experts_counts_sum

## 功能概述

MoE AllToAll 通信前的计数归约：对"每个 DP rank × 每个专家"的 token 计数矩阵做两个方向的求和——(1) 按专家所属 EP 组聚合，得到每个 DP rank 发往各 EP 组的 token 总数 `tokens_per_epgroup`（用于 AllToAll 通信量规划）；(2) 按专家列求和，得到每个专家的全局 token 总数 `experts_counts_output`（用于分组 GEMM 的 counts 输入）。

## 输入输出参数

| 参数 | 方向 | Shape | Dtype | 说明 |
|------|------|-------|-------|------|
| experts_counts_input | 输入 | [ep_size, n_routed_experts] | int32 | 每行对应一个 DP rank，每列一个专家的 token 计数 |
| tokens_per_epgroup | 输出 | [ep_size, ep_size] | int32 | `tokens_per_epgroup[dp_idx, ep_id]` = DP rank dp_idx 发往 EP 组 ep_id 的 token 总和；ep_id = expert // (n_routed_experts/ep_size)。host 侧取 `tokensPerEpgroup.shape[0]` 作 ep_size（`csrc/op.cpp` 的 `XliteOpExpertsCountsSum`，关键字 `tokensPerEpgroup.shape[0]`） |
| experts_counts_output | 输出 | [n_routed_experts] | int32 | `output[e] = Σ_dp counts[dp, e]`，每个专家跨全部 DP rank 的总计数 |
| n_routed_experts | 标量 | - | uint32_t | 专家总数，须被 ep_size 整除（测试约束，`tests/kernels/experts_counts_sum.py` 测试约束段，关键字 `if n_routed_experts % ep_size != 0`） |
| ep_size | 标量 | - | uint32_t | DP/EP rank 数（隐含等于输入行数） |

Python 调用方式（`tests/kernels/experts_counts_sum.py` 中 `experts_counts_sum(rt, experts_counts_input, tokens_per_epgroup, experts_counts_output, n_routed_experts)` 调用）。

## 支持的数据类型

| 变体 | 源文件 | kernel 符号 |
|------|--------|-------------|
| 纯 cpp，元数据固定 int32 | `csrc/kernels/experts_counts_sum.cpp` | `experts_counts_sum` |

仅支持 `__DAV_C220_VEC__`。

## 实现原理

单 kernel 两阶段，launch 时使用全部 AIV block（`rt.aivNum`，`csrc/op.cpp` 的 `XliteOpExpertsCountsSum`，关键字 `aclrtlaunch_experts_counts_sum(rt.aivNum`）。

### 任务切分（`csrc/kernels/experts_counts_sum.cpp` 的 `experts_counts_sum_kernel`，关键字 `row_start`、`row_end`、`phase2Block`）

- Phase 1 按输入行（DP rank）切分：`ep_size` 行按 block 均分（带余数补偿），每 block 负责 `[row_start, row_end)` 行；
- Phase 2 固定由一个 block 执行：取第一个空闲 block（`ep_size < GetBlockNum()` 时为 block `ep_size`，否则 block 0，`csrc/kernels/experts_counts_sum.cpp` 的 `experts_counts_sum_kernel`，关键字 `uint32_t phase2Block = (ep_size < GetBlockNum()) ? ep_size : 0`）。Phase 1 与 Phase 2 无依赖（都是对输入的独立归约），可以并行执行。

### Phase 1：tokens_per_epgroup（`csrc/kernels/experts_counts_sum.cpp` 的 `experts_counts_sum_kernel`，关键字 `Phase 1: compute tokens_per_epgroup`）

对每个负责的 DP rank 行：

1. GM→UB 搬入整行 `c_row`（n_routed_experts 个 int32，`csrc/kernels/experts_counts_sum.cpp` 的 `experts_counts_sum_kernel`，关键字 `DataCopy(cRowLocal, inputGm[ep_idx * n_routed_experts]`）；
2. `Duplicate` 清零 `ep_counts_row`（ep_size 个 int32，按 legacy 重复包络清到 256B 边界，见下文 AscendC 迁移说明）；
3. 标量循环：`ep_counts_row[curr_expert / experts_ep_group] += c_row[curr_expert]`（experts_ep_group = n_routed_experts / ep_size，`csrc/kernels/experts_counts_sum.cpp` 的 `experts_counts_sum_kernel`，关键字 `ep_counts_row[ep_id] += c_row[curr_expert]`）；
4. UB→GM 写到 `tokens_per_epgroup[ep_idx, :]`（`csrc/kernels/experts_counts_sum.cpp` 的 `experts_counts_sum_kernel`，关键字 `DataCopyPad(epgGm[ep_idx * ep_size], epCountsLocal`）。

### Phase 2：experts_counts_output（`csrc/kernels/experts_counts_sum.cpp` 的 `experts_counts_sum_kernel`，关键字 `Phase 2: one block computes experts_counts_output`）

单个 block 把整张输入（`ep_size * n_routed_experts` 个 int32）一次性搬入 UB `c`，`Duplicate` 清零 `experts_counts`（重复包络，见下文）后按行列双重标量循环累加：`experts_counts[curr_expert] += c_row[curr_expert]`（`csrc/kernels/experts_counts_sum.cpp` 的 `experts_counts_sum_kernel`，关键字 `experts_counts[curr_expert] += c_row[curr_expert]`），最后写回 GM 的 experts_counts_output。

### 流水线同步

各阶段内部用 MTE2→S、S→MTE3 的 EVENT_ID0 握手保证"搬入完成→标量读写→写出完成"的顺序（`csrc/kernels/experts_counts_sum.cpp` 的 `experts_counts_sum_kernel`，关键字 `SetFlag<HardEvent::MTE2_S>(EVENT_ID0)`、`SetFlag<HardEvent::S_MTE3>(EVENT_ID0)`）；`Duplicate` 后用 `PipeBarrier<PIPE_V>()` + V→S flag 等向量写生效（`csrc/kernels/experts_counts_sum.cpp` 的 `experts_counts_sum_kernel`，关键字 `PipeBarrier<PIPE_V>`、`SetFlag<HardEvent::V_S>(EVENT_ID0)`）。Phase 2 结束处 `PipeBarrier<PIPE_ALL>()` 收尾。两阶段间不需要跨 block 同步（输出互不相交）。

### 约束

整张计数矩阵须能放进单个 block 的 UB（Phase 2 一次性搬入 `ep_size * n_routed_experts * 4` 字节）；测试覆盖 ep_size ∈ {8,16}、n_routed_experts ∈ {160,256}（`tests/kernels/experts_counts_sum.py` 测试参数段，关键字 `for n_routed_experts in [160, 256]`、`for ep_size in [8, 16]`），即最大 1KB×16 行量级。

### 片上缓冲分配与占用汇总(AIV UB)

`experts_counts_sum_kernel`(`csrc/kernels/experts_counts_sum.cpp`)无 Init/InitBuffer,两个执行阶段各自从 UB 偏移 0 起就地排布两段缓冲、段间按 `VECTOR_MAX_BYTESIZE`(256B)对齐;Phase 1 与 Phase 2 布局先后复用同一 UB 区(程序顺序执行,两阶段的 `off` 各自从 0 重新起排),单 block 峰值取两布局之大者。硬件容量基准(910B/dav C220):UB 192KB(`csrc/kernels/kernel_macro.h` 的 `UB_SIZE`)。dtype 记法:全路径 uint32(int32 计数矩阵),无 dtype 分化,单占用列。典型模型配置:GLM-5.x 类 MoE,ep_size=16、n_routed_experts=160(每 EP 组 10 个专家)。

**AIV UB(容量 192KB;Phase 1 / Phase 2 两布局先后复用同一区域)**

Phase 1 布局(持有 DP 行的每个 block):

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | 占用(B) |
|---|---|---|---|---|---|
| `c_row` | n_routed_experts | uint32 | 1(串行,事件 EVENT_ID0) | `ROUND_UP(n_routed_experts*4, VECTOR_MAX_BYTESIZE)` B | 768 |
| `ep_counts_row` | ep_size | uint32 | 1(串行,事件 EVENT_ID0) | `ROUND_UP(ep_size*4, VECTOR_MAX_BYTESIZE)` B | 256 |
| **合计** | | | | | **1024** |

Phase 2 布局(单 block(phase2Block)独占执行):

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | 占用(B) |
|---|---|---|---|---|---|
| `c` | (ep_size, n_routed_experts) | uint32 | 1(串行,事件 EVENT_ID0) | `ROUND_UP(ep_size*n_routed_experts*4, VECTOR_MAX_BYTESIZE)` B | 10240 |
| `experts_counts` | n_routed_experts | uint32 | 1(串行,事件 EVENT_ID0) | `ROUND_UP(n_routed_experts*4, VECTOR_MAX_BYTESIZE)` B | 768 |
| **合计** | | | | | **11008** |

**占用汇总**(单 block 峰值 = max(Phase 1, Phase 2);字节数):

| 存储级 | 硬件容量 | 占用 | 占比 |
|---|---|---|---|
| UB | 192 KB | 11008 B(Phase 2 布局) | 5.6% |

要点:

- **Phase 2 的 `c` 是占用大头**:整张计数矩阵一次性搬入(10240 B),占单 block 峰值的 93%;Phase 1 布局合计仅 1024 B,且两布局先后复用同一 UB 区、不叠加;
- 无 assert;容量约束的唯一来源是上文「约束」小节的规模假设(`ep_size*n_routed_experts*4` 字节须放进单 block UB)——host 侧无对应校验,靠 MoE 规模兜底(测试覆盖的 16×256 int32 = 16KB 也仅占 UB 的 8%);
- 全程标量归约,单缓冲 + EVENT_ID0 三管线握手串行复用,无乒乓双缓冲需求。

## AscendC 迁移说明（路线 A：保结构换 API）

内核已从 CCE 内联 API 迁移到 AscendC 官方 API，函数骨架、UB 布局（0 基字节偏移、`ROUND_UP(..., VECTOR_MAX_BYTESIZE)` 段距）、事件编排、两阶段任务切分、入口签名（`extern "C" experts_counts_sum`，launch stub `aclrtlaunch_experts_counts_sum`）与 `__DAV_C220_VEC__` 守卫全部保留，数值逐位一致。

主要替换（`csrc/kernels/experts_counts_sum.cpp`）：

| CCE（迁移前） | AscendC（迁移后） |
|---|---|
| `set_atomic_none()` + `set_mask_norm`/`set_vector_mask` | `SetAtomicNone()` + `set_mask_norm()` + `set_vector_mask((uint64_t)-1,(uint64_t)-1)`（原样保留） |
| `block_num` / `block_idx`（变量形态） | `GetBlockNum()` / `GetBlockIdx()` |
| `copy_gm_to_ubuf(..., 0, 1, DIV_ROUND_UP(bytes, 32), 0, 0)` | `DataCopy(local, gmView, DataCopyParams(1, (uint16_t)DIV_ROUND_UP(bytes, BLOCK_SIZE), 0, 0))`（Level-0，字段一一对应；32B 块取整读语义不变） |
| `vector_dup(dst, 0, DIV_ROUND_UP(bytes, 256), 1, 0, 8, 0)`（repeat 粒度） | `Duplicate(dstLocal, 0, dupZeroElems(bytes))`（count = repeat × 每 repeat 64 个 uint32 lane 的包络，见下） |
| `copy_ubuf_to_gm_align_b32(dst, src, 0, 1, bytes, 0, 0, 0, 0)`（字节粒度写出原语） | `DataCopyPad(gmView, srcLocal, DataCopyExtParams(1, bytes, 0, 0, 0))`（`DataCopyExtParams.blockLen` 为 uint32 字节；dav_c220 按 `sizeof(T)==4` 编译期直落同一条 `copy_ubuf_to_gm_align_b32`，字段逐一相同） |
| `set_flag`/`wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0)` | `SetFlag`/`WaitFlag<HardEvent::MTE2_S>(EVENT_ID0)` |
| `set_flag`/`wait_flag(PIPE_V, PIPE_S, EVENT_ID0)` | `SetFlag`/`WaitFlag<HardEvent::V_S>(EVENT_ID0)` |
| `set_flag`/`wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0)` | `SetFlag`/`WaitFlag<HardEvent::S_MTE3>(EVENT_ID0)`（本迁移序列首个 S→MTE3 方向实证；枚举成员在 CANN 9.1.0 `kernel_event.h`） |
| `pipe_barrier(PIPE_V)` / `pipe_barrier(PIPE_ALL)` | `PipeBarrier<PIPE_V>()` / `PipeBarrier<PIPE_ALL>()` |
| `(__gm__ uint32_t *)base + off` 指针算术 | `GlobalTensor<uint32_t>` 入口 `SetGlobalBuffer` 一次 + `gm[elemOffset]` 视图（三个 GM 张量各绑一个） |

绑定方式：

- 标量累加游标 `c_row`/`ep_counts_row`/`c`/`experts_counts` 保留 `__ubuf__` 裸指针做 S 管道标量读写；MTE 与 `Duplicate` 触达的缓冲按同地址另绑 `LocalTensor<uint32_t>`（`(TPosition::VECCALC, addr, size)` 三参构造）——同址双绑定（与 reorder_moe/unpermutation 同款），addr 即原 0 基字节偏移。
- `Duplicate` 的 count 取 legacy 重复包络（文件内 `dupZeroElems(bytes)` = `DIV_ROUND_UP(bytes, VECTOR_MAX_BYTESIZE) * 64`），不取精确字节数：legacy full-mask 重复写覆盖到 256B 取整边界，改精确值会静默缩小清零区；本内核被清零区仅由后继标量累加在 `[0, len)` 内改写、写出只拷精确字节，包络内外数值均无外泄路径，两种计数在现网 shape 行为一致，仍按包络写以保持指令级一致。

验证（NPU，`tests/kernels/experts_counts_sum.py`，atol=0/rtol=0 对 CPU 参考逐位一致）：n_routed_experts ∈ {160,256} × ep_size ∈ {8,16} 共 4 场景，迁移前基线 4/4 PASS，迁移后 4/4 PASS（另加跑一轮随机数据复测稳定）；基线与迁移后均无 error 输出（注意该测试以 logging.error 记录失配、不置非零退出码，判据须查日志）。

迁移不修、维持一致的预存在行为（备案）：

- GM→UB 行装载按 32B 块取整（`DIV_ROUND_UP(row_bytes, 32)`），行字节数非 32 倍数时末行会多读 ≤31B（现网 n_routed_experts×4 恒为 32B 倍数，无触达）；
- Phase 2 与 Phase 1 在同一 block 上先后复用同一 UB 区（`ep_size >= GetBlockNum()` 时 phase2Block=0 与 Phase 1 重叠），legacy 在"Phase 1 末次 MTE3 写出"与"Phase 2 首次 MTE2 装载"之间无跨 MTE 同步，存在理论竞态窗口——测试/现网配置（ep_size < aivNum，Phase 2 落在空闲 block）不触达，事件编排按迁移前逐条平移；
- legacy 的 `ep_counts_row_bytes` 变量声明后未使用（dead 变量），迁移后将其用于 `Duplicate` 包络与 Phase 1 写出长度（数值与原 inline 表达式相同），无行为变化。
