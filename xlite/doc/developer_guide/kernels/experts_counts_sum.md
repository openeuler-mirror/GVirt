# experts_counts_sum

## 功能概述

MoE AllToAll 通信前的计数归约：对"每个 DP rank × 每个专家"的 token 计数矩阵做两个方向的求和——(1) 按专家所属 EP 组聚合，得到每个 DP rank 发往各 EP 组的 token 总数 `tokens_per_epgroup`（用于 AllToAll 通信量规划）；(2) 按专家列求和，得到每个专家的全局 token 总数 `experts_counts_output`（用于分组 GEMM 的 counts 输入）。

## 输入输出参数

| 参数 | 方向 | Shape | Dtype | 说明 |
|------|------|-------|-------|------|
| experts_counts_input | 输入 | [ep_size, n_routed_experts] | int32 | 每行对应一个 DP rank，每列一个专家的 token 计数 |
| tokens_per_epgroup | 输出 | [ep_size, ep_size] | int32 | `tokens_per_epgroup[dp_idx, ep_id]` = DP rank dp_idx 发往 EP 组 ep_id 的 token 总和；ep_id = expert // (n_routed_experts/ep_size)。host 侧取 `tokensPerEpgroup.shape[0]` 作 ep_size（`csrc/op.cpp` 的 `XliteOpExpertsCountsSum`，关键字 `tokensPerEpgroup.shape[0]`） |
| experts_counts_output | 输出 | [n_routed_experts] | int32 | `output[e] = Σ_dp counts[dp, e]`，每个专家跨全部 DP rank 的总计数 |
| n_routed_experts | 标量 | - | uint32_t | 专家总数，须被 ep_size 整除（kernel 合同：不整除时 `experts_ep_group` 向下取整致 ep_id 越界写 UB；测试约束，`tests/kernels/test_experts_counts_sum.py` 的 `_same_block_shapes` docstring，关键字 `n_routed_experts % ep_size == 0`） |
| ep_size | 标量 | - | uint32_t | DP/EP rank 数（隐含等于输入行数） |

Python 调用方式（`tests/kernels/test_experts_counts_sum.py` 中 `experts_counts_sum(runtime, experts_counts_input, tokens_per_epgroup, experts_counts_output, n_routed_experts)` 调用）。

## 支持的数据类型

| 变体 | 源文件 | kernel 符号 |
|------|--------|-------------|
| 纯 cpp，元数据固定 int32 | `csrc/kernels/experts_counts_sum.cpp` | `experts_counts_sum` |

仅支持 `__DAV_C220_VEC__` / `__DAV_C310_VEC__`（双架构守卫，C220 与 C310/A5 向量核均有实现）。

## 实现原理

单 kernel 两阶段，launch 时使用全部 AIV block（`rt.aivNum`，`csrc/op.cpp` 的 `XliteOpExpertsCountsSum`，关键字 `aclrtlaunch_experts_counts_sum(rt.aivNum`）。

### 任务切分（`csrc/kernels/experts_counts_sum.cpp` 的 `experts_counts_sum_kernel`，关键字 `row_start`、`row_end`、`phase2Block`）

- Phase 1 按输入行（DP rank）切分：`ep_size` 行按 block 均分（带余数补偿），每 block 负责 `[row_start, row_end)` 行；
- Phase 2 固定由一个 block 执行：取第一个空闲 block（`ep_size < block_num` 时为 block `ep_size`，否则 block 0，`csrc/kernels/experts_counts_sum.cpp` 的 `experts_counts_sum_kernel`，关键字 `uint32_t phase2Block = (ep_size < block_num) ? ep_size : 0`）。Phase 1 与 Phase 2 无依赖（都是对输入的独立归约），可以并行执行。

### Phase 1：tokens_per_epgroup（`csrc/kernels/experts_counts_sum.cpp` 的 `experts_counts_sum_kernel`，关键字 `Phase 1: compute tokens_per_epgroup`）

对每个负责的 DP rank 行：

1. GM→UB 搬入整行 `c_row`（n_routed_experts 个 int32，`csrc/kernels/experts_counts_sum.cpp` 的 `experts_counts_sum_kernel`，关键字 `DataCopy(cRowLocal, inputGm[ep_idx * n_routed_experts]`）；
2. `Duplicate` 清零 `ep_counts_row`（ep_size 个 int32，按 legacy 重复包络清到 256B 边界，见下文 AscendC 迁移说明）；
3. 标量循环：`ep_counts_row[curr_expert / experts_ep_group] += c_row[curr_expert]`（experts_ep_group = n_routed_experts / ep_size，`csrc/kernels/experts_counts_sum.cpp` 的 `experts_counts_sum_kernel`，关键字 `ep_counts_row[ep_id] += c_row[curr_expert]`）；
4. UB→GM 写到 `tokens_per_epgroup[ep_idx, :]`（`csrc/kernels/experts_counts_sum.cpp` 的 `experts_counts_sum_kernel`，关键字 `DataCopyPad(epgGm[ep_idx * ep_size], epCountsLocal`）。

### Phase 2：experts_counts_output（`csrc/kernels/experts_counts_sum.cpp` 的 `experts_counts_sum_kernel`，关键字 `Phase 2: one block computes experts_counts_output`）

单个 block 把整张输入（`ep_size * n_routed_experts` 个 int32）一次性搬入 UB `c`，随后在 `c` 内做**成对行归约**（V 管道原地向量化，列和留在行 0，无独立输出缓冲与其清零段）：

1. `MTE2_V` + `MTE2_S` 双握手：装载结果同时喂给 V 管道（整 64 列块的 `Add`）与 S 管道（<64 列的标量尾部）（`csrc/kernels/experts_counts_sum.cpp` 的 `experts_counts_sum_kernel`，关键字 `SetFlag<HardEvent::MTE2_V>(EVENT_ID0)`）；
2. 按 level = 1, 2, 4, …（共 log2(ep_size) 轮）成对累加不相交行对：每轮把行 `i+level` 加进行 `i`（`i` 以 `2*level` 步进遍历所有满足 `i+level < ep_size` 的行对）。整 64 列块走 `Add<int32_t, false>`（`kernel_macro.h` 的 `UbView` 裸指针视图，dst 与 src0 同址原地累加，`BinaryRepeatParams(1, 1, 1, 8, 8, 8)` 连续全 lane 重复，Level-0 `isSetMask=false` 入口钉满掩码，repeat 数 = `n_routed_experts / VECTOR_MAX_NUM_OF_FP32`(64)；`csrc/kernels/experts_counts_sum.cpp` 的 `experts_counts_sum_kernel`，关键字 `Pairwise in-place row reduction`、`Add<int32_t, false>`），尾列 `[64*fullBlocks, n_routed_experts)`（n_routed_experts 非 64 倍数时；n<64 时整行）由 S 管道标量 `dst[e] += src[e]` 补齐（尾列 lane 与向量块不相交）；每轮 `PipeBarrier<PIPE_V>()` 收敛。int32 视图与 uint32 逐位一致（计数恒非负），整数加法精确结合，归约顺序与 CPU 参考逐位一致；
3. 写出前行 0 有两个生产者（V 管道整块列 + S 管道标量尾列），`V_MTE3` + `S_MTE3` 双握手等两者都完成后 `DataCopyPad` 写出行 0 前 `n_routed_experts*4` 字节到 GM 的 experts_counts_output，`PipeBarrier<PIPE_ALL>()` 收尾。

### 流水线同步

Phase 1（标量归约）用 MTE2→S、MTE3→V、V→S、S→MTE3 的 EVENT_ID0 握手保证"搬入完成→上一写出在途 UB 读排空→清零→标量读写→写出完成"的顺序（`csrc/kernels/experts_counts_sum.cpp` 的 `experts_counts_sum_kernel`，关键字 `SetFlag<HardEvent::MTE2_S>(EVENT_ID0)`、`SetFlag<HardEvent::MTE3_V>(EVENT_ID0)`、`SetFlag<HardEvent::V_S>(EVENT_ID0)`、`SetFlag<HardEvent::S_MTE3>(EVENT_ID0)`）；清零 `Duplicate` 后用 `PipeBarrier<PIPE_V>()` 等向量写生效。

Phase 2（V 管道归约）装载后 `MTE2_V` + `MTE2_S` 双握手把数据同时交给 V 管道与 S 管道，每轮归约 `PipeBarrier<PIPE_V>()` 收敛，写出前 `V_MTE3` + `S_MTE3` 双握手等行 0 的两个生产者（V 整块列 + S 标量尾列）都完成（`csrc/kernels/experts_counts_sum.cpp` 的 `experts_counts_sum_kernel`，关键字 `SetFlag<HardEvent::MTE2_V>(EVENT_ID0)`、`SetFlag<HardEvent::V_MTE3>(EVENT_ID0)`、`SetFlag<HardEvent::S_MTE3>(EVENT_ID0)`）。Phase 2 结束处 `PipeBarrier<PIPE_ALL>()` 收尾。两阶段间不需要跨 block 同步（输出互不相交，UB 区隔离见下）。

同块竞态修复（issue #45，方案 = **UB 隔离 + 循环内窄域 fence**）：`ep_size > block_num` 时出现两类跨 MTE 复用/交接同一 UB 区的竞态；早先实现以双 MTE3 排空 fence 兜住，后按两阶段 UB 隔离重做——

1. **Phase 1→Phase 2 交接（phase2Block=0 且该 block 跑过 Phase 1）——已由 UB 隔离消除**：Phase 2 的 `c` 基址排到 `phase1Bytes`（Phase 1 窗口 `[0, phase1Bytes)` 闭合处）之后，两阶段 UB 区恒不相交，Phase 1 末次写出的在途 MTE3 UB 读（`DataCopyPad` 读 `epCountsLocal`）与 Phase 2 首次 MTE2 装载永不相遇，原 MTE3→MTE2 fence 随之删除。跨块路径（phase2Block 为空闲 block）基址抬高无任何影响。观测形态（无修复基线）：block 0 末行 `tokens_per_epgroup` 整行输出 0。
2. **循环内（multi-row block 的第二行起）——保留 MTE3→V fence**：下一迭代的 `Duplicate`(V) 重新清零 `epCountsLocal` 会赶上上一迭代写出的 UB 读，与两阶段隔离无关（两个访问者都在 Phase 1 循环内），仍用 MTE3→V fence（放在 `Duplicate` 前，`csrc/kernels/experts_counts_sum.cpp` 的 `experts_counts_sum_kernel`，关键字 `SetFlag<HardEvent::MTE3_V>(EVENT_ID0)`）；后续标量累加经既有 V_S 握手传递性覆盖。观测形态（无修复基线）：双行 block 的首行 `tokens_per_epgroup` 整行输出 0。

该 fence 无条件发射：首迭代/空闲 phase2 block 的 MTE3 队列为空，set_flag 立即置位、wait 退化为 no-op（先例：`split.cpp` 初始信号量、`conv1d_and_silu_paged.h` 的 `FinishStore`），单机生产路径（ep_size < 块数，每 block ≤1 行）功能零变化，仅每行多两条标量指令。

### 约束

形状包络（与 kernel UB 布局解耦）：`n_routed_experts ≤ EXPERTS_COUNTS_SUM_MAX_EXPERTS(384)` 且 `ep_size ≤ EXPERTS_COUNTS_SUM_MAX_EP_SIZE(120)`（`csrc/kernels/kernel_param.h`，关键字 `EXPERTS_COUNTS_SUM_MAX_EXPERTS`）。正确性论证：隔离布局的 UB 需求 `need(n, e) = ROUND_UP(4n) + ROUND_UP(4e) + ROUND_UP(4en)`（B，256B 取整；Phase 2 归约原地化后列和留在 `c` 行 0，无独立 experts_counts 段）对 n、e 分别单调，故包络内任意形状 ≤ corner(384, 120) = 186368 B ≤ UB_SIZE(192KB)——该推导只在 `csrc/kernels/experts_counts_sum.cpp` 的 static_assert 一处编译期验证（softmax_attn_aiv.h 同款模式）；host 侧 `XliteOpExpertsCountsSum` 只做分量界检查抛 RuntimeError（`csrc/op.cpp`，关键字 `exceeds the supported envelope`），不镜像算子布局。矩形包络对不平衡形状**保守拒绝**（如 512×16、256×128 实际都能放下 UB 但会被拒）——这是解耦的代价；超界形状在旧实现是静默 UB 越界。kernel 内 `assert(off <= UB_SIZE)` 作设备侧兜底（reorder_moe 先例）。pytest 用例 `tests/kernels/test_experts_counts_sum.py` 探针 `bench_empty(runtime, "aiv")` 取块数 N，覆盖跨块（(160,8)/(160,16)/(256,8)/(256,16)/(384,16)，`CROSS_BLOCK_SHAPES`）、同块边界（ep_size=N）、同块（ep_size≥max(64, N+8)，即 issue #45 形状，另加贴包络 corner 的 (360,120) 高占用形状）与包络外 host 拒绝（n 超界/e 超界各一）四个 regime，并做 200 次高频循环压力跑。按块数派生的形状一律钳入 384/120 包络（`_same_block_shapes`：n 的乘子退化为包络内最大因子、ep_hi 饱和到 120；块数是架构相关的——910B 48 块钳位是 no-op，950PR A5 的 72 块派生 (360,72)/(320,80)，裸派生 n=400 会触发 host fail-fast 即 issue #47；块数 > 120 时 same-block regime 在包络内不可达，用例显式 skip）。

### 片上缓冲分配与占用汇总(AIV UB)

`experts_counts_sum_kernel`(`csrc/kernels/experts_counts_sum.cpp`)无 Init/InitBuffer,两个执行阶段的缓冲就地排布、段间按 `VECTOR_MAX_BYTESIZE`(256B)对齐;Phase 2 的基址是 `phase1Bytes`(Phase 1 窗口的闭合处),两阶段 UB 区恒不相交,单 block 峰值取两阶段之和。硬件容量基准(910B/dav C220):UB 192KB(`csrc/kernels/kernel_param.h` 的 `UB_SIZE`)。dtype 记法:全路径 uint32(int32 计数矩阵),无 dtype 分化,单占用列。典型模型配置:GLM-5.x 类 MoE,ep_size=16、n_routed_experts=160(每 EP 组 10 个专家)。

**AIV UB(容量 192KB;Phase 1 [0, phase1Bytes) 与 Phase 2 [phase1Bytes, ...) 隔离排布)**

Phase 1 布局(持有 DP 行的每个 block,基址 0):

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | 占用(B) |
|---|---|---|---|---|---|
| `c_row` | n_routed_experts | uint32 | 1(串行,事件 EVENT_ID0) | `ROUND_UP(n_routed_experts*4, VECTOR_MAX_BYTESIZE)` B | 768 |
| `ep_counts_row` | ep_size | uint32 | 1(串行,事件 EVENT_ID0) | `ROUND_UP(ep_size*4, VECTOR_MAX_BYTESIZE)` B | 256 |
| **合计（= phase1Bytes）** | | | | | **1024** |

Phase 2 布局(单 block(phase2Block)独占执行,基址 phase1Bytes=1024;归约原地化后仅剩整表缓冲 `c`,列和留在其行 0,无独立输出段):

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | 占用(B) |
|---|---|---|---|---|---|
| `c` | (ep_size, n_routed_experts) | uint32 | 1(串行,事件 EVENT_ID0) | `ROUND_UP(ep_size*n_routed_experts*4, VECTOR_MAX_BYTESIZE)` B | 10240 |
| **合计** | | | | | **10240** |

**占用汇总**(单 block 峰值 = Phase 1 + Phase 2;字节数):

| 存储级 | 硬件容量 | 占用 | 占比 |
|---|---|---|---|
| UB | 192 KB | 11264 B(Phase 1 + Phase 2) | 5.7% |

其它形状的隔离峰值(n_routed_experts × ep_size,含 256B 取整):256×16=17664 B、384×16=26368 B、256×64=66816 B(issue #45 同块形状)、360×72=105728 B / 320×80=104192 B(950PR A5 的 72 块钳位派生同块形状,issue #47)、360×120=174848 B(包络内最高受测占用,贴 corner(384,120)=186368 B)——均不超包络 corner 与 192KB。包络 corner 由 `csrc/kernels/experts_counts_sum.cpp` 的 static_assert 编译期把守,包络内形状经单调性论证恒 ≤ corner。

要点:

- **Phase 2 的 `c` 是占用大头**:整张计数矩阵一次性搬入并在其中原地归约(10240 B),占单 block 峰值的 91%;Phase 1 布局合计仅 1024 B,隔离(不再复用)的代价即这 1024 B 量级;
- 容量约束由 kernel 内 static_assert(corner ≤ UB_SIZE,布局推导唯一处) + host 分量界包络检查(与布局解耦) + kernel 内 `assert(off <= UB_SIZE)` 设备兜底三重把守;
- 单缓冲 + EVENT_ID0 握手串行复用,无乒乓双缓冲需求;Phase 2 归约已在 V 管道向量化(整 64 列块 `Add` + <64 尾列标量),并消除了独立输出缓冲与其清零段(旧布局峰值较此多一个 `ROUND_UP(4n)` 段)。

## AscendC 迁移说明（路线 A：保结构换 API）

内核已从 CCE 内联 API 迁移到 AscendC 官方 API，函数骨架、两阶段任务切分、入口签名（`extern "C" experts_counts_sum`，launch stub `aclrtlaunch_experts_counts_sum`）与 `__DAV_C220_VEC__`/`__DAV_C310_VEC__` 双架构守卫保留，数值逐位一致。UB 布局迁移时保留 0 基字节偏移与 `ROUND_UP(..., VECTOR_MAX_BYTESIZE)` 段距，其后 Phase 2 归约原地化删除了独立 `experts_counts` 段（两阶段隔离与段距原则不变）；事件编排随 Phase 2 向量化增加 `MTE2_V`/`V_MTE3` 握手（见上文流水线同步）。

主要替换（`csrc/kernels/experts_counts_sum.cpp`）：

| CCE（迁移前） | AscendC（迁移后） |
|---|---|
| `set_atomic_none()` + `set_mask_norm`/`set_vector_mask` | `SetAtomicNone()` + `set_mask_norm()` + `set_vector_mask((uint64_t)-1,(uint64_t)-1)`（原样保留） |
| `block_num` / `block_idx`（变量形态） | 现为裸块几何 `block_num` / `block_idx`（`GetBlockNum()` / `GetBlockIdx()` 的等值原始形态，6e342119 恢复） |
| `copy_gm_to_ubuf(..., 0, 1, DIV_ROUND_UP(bytes, 32), 0, 0)` | `DataCopy(local, gmView, DataCopyParams(1, (uint16_t)DIV_ROUND_UP(bytes, BLOCK_SIZE), 0, 0))`（Level-0，字段一一对应；32B 块取整读语义不变） |
| `vector_dup(dst, 0, DIV_ROUND_UP(bytes, 256), 1, 0, 8, 0)`（repeat 粒度） | `Duplicate<uint32_t, false>(dstLocal, uint32_t(0), fullMask, DIV_ROUND_UP(bytes, VECTOR_MAX_BYTESIZE), 1, 8)`（Level-0 isSetMask=false 全掩码 + repeat 粒度 count，覆盖跨距 = repeat × 每 repeat 64 个 uint32 lane 的包络，见下） |
| `copy_ubuf_to_gm_align_b32(dst, src, 0, 1, bytes, 0, 0, 0, 0)`（字节粒度写出原语） | `DataCopyPad(gmView, srcLocal, DataCopyExtParams(1, bytes, 0, 0, 0))`（`DataCopyExtParams.blockLen` 为 uint32 字节；dav_c220 按 `sizeof(T)==4` 编译期直落同一条 `copy_ubuf_to_gm_align_b32`，字段逐一相同） |
| `set_flag`/`wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0)` | `SetFlag`/`WaitFlag<HardEvent::MTE2_S>(EVENT_ID0)` |
| `set_flag`/`wait_flag(PIPE_V, PIPE_S, EVENT_ID0)` | `SetFlag`/`WaitFlag<HardEvent::V_S>(EVENT_ID0)` |
| `set_flag`/`wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0)` | `SetFlag`/`WaitFlag<HardEvent::S_MTE3>(EVENT_ID0)`（本迁移序列首个 S→MTE3 方向实证；枚举成员在 CANN 9.1.0 `kernel_event.h`） |
| `pipe_barrier(PIPE_V)` / `pipe_barrier(PIPE_ALL)` | `PipeBarrier<PIPE_V>()` / `PipeBarrier<PIPE_ALL>()` |
| `(__gm__ uint32_t *)base + off` 指针算术 | `GlobalTensor<uint32_t>` 入口 `SetGlobalBuffer` 一次 + `gm[elemOffset]` 视图（三个 GM 张量各绑一个） |

绑定方式：

- 标量累加游标 `c_row`/`ep_counts_row`/`c` 保留 `__ubuf__` 裸指针做 S 管道标量读写（Phase 2 归约向量化后，`c` 的整 64 列块经 `kernel_macro.h` 的 `UbView` 以 `Add<int32_t, false>` 在 V 管道原地累加——`UbView` 是裸指针上的常量 position `LocalTensor` 视图）；MTE 与 `Duplicate` 触达的缓冲按同地址另绑 `LocalTensor<uint32_t>`（`(TPosition::VECCALC, addr, size)` 三参构造）——同址双绑定（与 reorder_moe/unpermutation 同款），addr 即原 0 基字节偏移。
- 清零（Phase 1 的 `ep_counts_row`；Phase 2 归约原地化后已无清零段）走 Level-0 `isSetMask=false` 全掩码形态（入口 `set_vector_mask` 钉满 + 显式 `fullMask`）：repeat 次数取 legacy 重复粒度 `DIV_ROUND_UP(bytes, VECTOR_MAX_BYTESIZE)`，覆盖跨距 = repeat × 每 repeat 64 个 uint32 lane（文件内 `dupZeroElems(bytes)` = `DIV_ROUND_UP(bytes, VECTOR_MAX_BYTESIZE) * 64`，登记为 `LocalTensor` 元素数），与 legacy full-mask 重复写覆盖到 256B 取整边界的行为一致——改精确字节数会静默缩小清零区；本内核被清零区仅由后继标量累加在 `[0, len)` 内改写、写出只拷精确字节，包络内外数值均无外泄路径。

验证（NPU，`tests/kernels/test_experts_counts_sum.py`，atol=0/rtol=0 对 CPU 参考逐位一致）：`CROSS_BLOCK_SHAPES` 覆盖跨 block 场景，另有动态同块形状、输入包络拒绝与 200 轮压力测试；pytest 断言失败会以非零退出码结束。早期 legacy 脚本在 n_routed_experts ∈ {160,256} × ep_size ∈ {8,16} 共 4 场景的迁移对照为 4/4 PASS。

迁移不修、维持一致的预存在行为（备案）：

- GM→UB 行装载按 32B 块取整（`DIV_ROUND_UP(row_bytes, 32)`），行字节数非 32 倍数时末行会多读 ≤31B（现网 n_routed_experts×4 恒为 32B 倍数，无触达）；
- Phase 2 与 Phase 1 在同一 block 上先后复用同一 UB 区、无跨 MTE 同步——迁移时按原文逐条平移的预存在竞态，现已修复（issue #45）：Phase 2 基址隔离到 Phase 1 窗口之后消除交接竞态，循环内清零复用保留 MTE3→V fence，见上文"流水线同步"；
- legacy 的 `ep_counts_row_bytes` 变量声明后未使用（dead 变量），迁移后将其用于 `Duplicate` 包络与 Phase 1 写出长度（数值与原 inline 表达式相同），无行为变化。
