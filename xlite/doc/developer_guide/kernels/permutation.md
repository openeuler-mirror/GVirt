# permutation

## 功能概述

MoE token 重排（permutation）：按路由位图 `routing_map` 将每个 token 的 hidden 向量散射（scatter）到按专家分组排序的输出缓冲区中，同时产出每个专家的 token 计数 `counts`、每个 token 在其专家组内的序号 `unp_idx`（供 `unpermutation` 逆操作使用）。它是 MoE dispatch 侧的核心算子，与 `unpermutation` 配对完成"按专家分组 → 计算 → 还原 token 顺序"的流程。

## 输入输出参数

| 参数 | 方向 | Shape | Dtype | 说明 |
| ------ | ------ | ------- | ------- | ------ |
| input (in) | 输入 | [num_tokens, dim] | bfloat16 / int8 | 原始 token hidden。元素大小由 dtype 推断（`elem_bytes = XDtypeBit(in.dtype)/8`）：bfloat16=2B（legacy），int8=1B（w8a8 dispatch 量化前置路径，行已预先量化）。host 要求 `dim*elem_bytes` 为 32B 的倍数（`dim*elemBytes must be a multiple of 32`，32B MTE 行对齐）：bfloat16 即 `dim` 为 16 的倍数、int8 即 `dim` 为 32 的倍数 |
| routing_map (routing) | 输入 | [num_tokens, n_routed_experts] 位图（BIT1，每行 n_routed_experts/8 字节） | uint8 位图 | token→专家路由结果，bit(t*n_routed_experts+e)=1 表示 token t 路由到专家 e（测试中由 int32 张量按位拼出，`tests/kernels/test_permutation.py` 的 `_routing_bitmap` helper，关键字 `routing[batch, k // 32] \|= torch.tensor`） |
| output (out) | 输出 | [max_expert_sorted, dim] | 同 input | 按专家分组排序后的 token；第 e 个专家的段起始偏移由 unp_idx 的 starts 列给出 |
| unp_idx | 输出 | [n_routed_experts, num_tokens+1] | int32 | 布局见下文：`[e, t]` = token t 在专家 e 段内的行号；最后一列为各专家段起始偏移；`[0,0]` 被复用存放总 token 数 |
| counts | 输出 | [n_routed_experts, 1] | int32 | 每个专家收到的 token 数（host 侧取 `counts.shape[0]` 作 n_routed_experts，`csrc/op.cpp` 的 `XliteOpPermutation`，关键字 `counts.shape[0]`） |
| scale_in | 输入（可选） | [num_tokens] | float32 | 逐 token 反量化 scale。提供时，每个 token 的 scale 搭带（piggyback）散射到与该 token 行相同的专家槽，使下游 `group_matmul_dequant` 拿到 bit-exact 的输入（逐 token 量化与行置换可交换）。BF16 路径传 `nullptr` |
| scale_out | 输出（可选） | [max_expert_sorted] | float32 | 置换后的逐 token scale，与 `output` 行 1:1 对齐。提供 `scale_in` 时必须提供 |
| expert_load | 输入输出（可选） | [n_routed_experts] | int32 | EPLB 负载录制视图（上游 `expert_load_view`，物理专家宽度，须与 `counts` 同长）。提供时，阶段 1 刚算完、还驻留 UB 的本块专家计数切片就地累加进 `expert_load[start..end)`：`expert_load[e] += counts[e] * record_flag`。各块专家切片互不相交，就地读改写无竞争；flag 在 device 端读取，捕获图内 launch 恰好在 controller 使能的步上录制。不提供则零开销跳过 |
| record_flag | 输入（可选） | [1] | int32 / int8 | EPLB 共享 should-record 标志（上游 `should_record_tensor`；vLLM #37234 起为 0 维 bool 标量，前端以零拷贝 int8 view 绑定），0/1。kernel 单字节读取：int8/bool 原生覆盖，int32 0/1 取小端低字节。提供 `expert_load` 时必须提供 |
| n_tokens / dim | 标量 | - | uint32_t | `in.shape[0]` / `in.shape[1]` |
| max_expert_sorted | 标量 | - | uint32_t | `out.shape[0]`，即排序缓冲区容量，kernel 内 assert 总数不超过它（`csrc/kernels/permutation.cpp` 的 `permutation2`，关键字 `assert(sum <= max_expert_sorted)`） |
| experts_start_idx / experts_end_idx | 标量 | - | uint32_t | 本卡（EP rank）负责的专家区间 [start, end)，区间外专家不计数、不搬数 |

Python 调用方式（`tests/kernels/test_permutation.py` 中 `permutation(runtime, x, routing_xlite, start, end, experts_sorted, unp_idx, experts_counts)` 调用；EPLB 录制路径见 `tests/kernels/test_eplb_gate_topk.py` 的 record 用例，传 `expert_load`/`record_flag` 关键字参数）。

## 支持的数据类型

| 变体 | 源文件 | kernel 符号 |
|------|--------|-------------|
| 纯 cpp（无模板实例化） | `csrc/kernels/permutation.cpp` | `permutation` |

kernel 内部按 `elem_bytes`（由 `in.dtype` 推断：bfloat16=2、int8=1）参数化行搬运粒度（`csrc/kernels/permutation.cpp` 的 `permutation3`，关键字 `rowParams`、`dim * elem_bytes`）；元数据（counts/unp_idx）固定 int32；支持 `__DAV_C220_VEC__` 与 `__DAV_C310_VEC__` 两个向量核通道（C220 与 C310/A5 均有实现），文件以该宏对整体门控、非向量核平台编译为空（无 #else 空桩）。

## 实现原理

kernel 分三个阶段（`csrc/kernels/permutation.cpp` 的 `permutation` 入口依次调用 `permutation1`/`permutation2`/`permutation3`），阶段间用 AscendC `CrossCoreSetFlag<0, PIPE_MTE3>` + `CrossCoreWaitFlag`（原 `ffts_cross_core_sync` + `wait_flag_dev`，R15-2 换出，指令逐位等价）做全 block 同步：

### 阶段 1：permutation1 —— 计数与组内序号（`csrc/kernels/permutation.cpp` 的 `permutation1`）

- 专家区间按 block 切分：`experts_local / experts_remain` 均分 [start, end)，边界 block（block 0 与最后一个 block）被强制扩展到 [0, n_routed_experts)，但循环内跳过区间外的专家（`csrc/kernels/permutation.cpp` 的 `permutation1`，关键字 `experts_local`、`local_start = 0`、`local_end = n_routed_experts`）。
- token 按动态适配的 tile 分块（`csrc/kernels/permutation.cpp` 的 `permutation1`，关键字 `max_token_tile`）：`per_token_bytes = n_routed_experts/8 + 4`，`max_token_tile = (UB_SIZE - 2*n_routed_experts*4) / per_token_bytes`（`2*E*4` 同时预算 `c` 与 EPLB load 暂存段 `load` 各一份 E×4，源码注释明言须 "budget the EPLB load staging ... too"）再减 32B 取整余量，最后封顶 `TOKEN_TILE = 4096`（关键字 `#define TOKEN_TILE 4096`）。固定 4096 的 tile 在 384 专家时仅位图就占满整个 UB（192KB，向量核 507035），适配后大专家数自动缩小 tile；小专家模型（如 E=256）仍取满 4096。每块把 routing 位图 tile 从 GM 搬到 UB（`routing`，`ROUND_UP(max_token_tile * n_routed_experts / 8, BLOCK_SIZE)` 字节）。
- 对本 block 负责的每个专家 e：标量扫描 tile 内所有 token，若位图命中则 `routing_count[i] = c[e]；c[e]++`（c 为该专家的 UB 计数器），随后把整段 `routing_count` 写到 `unp_idx[e, token_start : token_start+token_tile]`（`csrc/kernels/permutation.cpp` 的 `permutation1`，关键字 `routing_count[i] = c[curr_expert - local_start]`）。即 `[e, t]` 记录 token t 在专家 e 段内的相对行号。
- 结束后把每个本地专家的计数 c 写到 GM 的 `counts[e]`（`csrc/kernels/permutation.cpp` 的 `permutation1`，关键字 `countsGm`、`DataCopyPad(GmView(countsGm + local_start)`）。
- **EPLB 负载录制（融合进本阶段）**：提供 `expert_load` 时，紧随 counts 写出之后，本 block 把 `expert_load[local_start..local_end)` 切片经 `DataCopyPad` 读入 UB（MTE2→S EVENT_ID1 配对），S 管线按单字节读一次 device 端 `record_flag`（0/1；int8/bool 原生，int32 0/1 走小端低字节），就地累加 `load[i] += c[i] * flag` 后写回（S→MTE3 EVENT_ID1 配对，`csrc/kernels/permutation.cpp` 的 `permutation1`，关键字 `expert_load != nullptr`）。因为 counts 本就驻留 UB，录制不增加 kernel launch、也不重读 counts；累加走 S 管线标量循环——切片仅 n/block_num（~2-40）个元素，低于向量化固定开销（掩码/跨管线可见性栅栏），且与 MTE3 搬出重叠；各块专家切片互不相交，就地读改写无竞争；末尾 `PipeBarrier<PIPE_ALL>` 在跨核同步前保证写回可见。DP>1 语义（有意为之，勿"修复"）：`ForwardMoEDispatch` 先 all-gather 门控输出，各 rank 对全量 DP token 做 permutation 但只录制本卡专家切片 —— EP all-reduce 使每个（token, expert）激活恰被求和一次，比上游文档中 naive all-to-all 的 dp_size 倍增语义更严格（精确）。

### 阶段 2：permutation2 —— 前缀和（仅 block 0，`csrc/kernels/permutation.cpp` 的 `permutation2`）

- 从 GM 读回 counts，标量累加得到每个专家的排他前缀和 `s[e]`（专家 e 段在 output 中的起始行号）与总和 `sum`（assert `sum <= max_expert_sorted`）。
- `s[0..n_routed_experts)` 写入 `unp_idx` 的最后一列（即 `unp_idx + n_routed_experts*n_tokens*4` 处，`csrc/kernels/permutation.cpp` 的 `permutation2`，关键字 `DataCopyPad(GmView(unpIdxGm + (uint64_t)n_routed_experts * n_tokens)`）；总和 `psum` 写入 `unp_idx[0]`（`csrc/kernels/permutation.cpp` 的 `permutation2`，关键字 `*psum = sum`），因此 `[0,0]` 位置的序号被覆盖 —— 阶段 3/`unpermutation` 读取时对 `off_T == 0` 特判为 0（`csrc/kernels/permutation.cpp` 的 `permutation3`，关键字 `off_T == 0 ? 0`；`csrc/kernels/unpermutation.h` 的 `unpermutation` 模板，关键字 `off_T == 0 ? 0`）。

### 阶段 3：permutation3 —— 数据散射（`csrc/kernels/permutation.cpp` 的 `permutation3`）

- token 维多 block 并行：`for (curr_token = block_idx; curr_token < n_tokens; curr_token += block_num)`（`csrc/kernels/permutation.cpp` 的 `permutation3`，关键字 `for (curr_token = block_idx`）。
- 每个 token：把该 token 的 routing 位图行搬入 UB（双缓冲 `routing[2]`），对 [start, end) 内每个命中专家 e：
    - 首个命中专家时把 `input[curr_token, :]` 整行搬入 UB（双缓冲 `row[2]`），后续命中专家复用该行（一个 token 被多个专家接收时只读一次 GM，`csrc/kernels/permutation.cpp` 的 `permutation3`，关键字 `first_iter`、`row[curr]`）；当提供 `scale_in` 时，同一批次把该 token 的 FP32 scale 搬入 UB（双缓冲 `scaleSlot[2]`，与 `row[]` 共享同一 `curr` 事件 ID 序列）；
    - 读 `unp_idx[e, curr_token]` 得组内行号 j，把该行写到 `output[s[e] + j, :]`（`csrc/kernels/permutation.cpp` 的 `permutation3`，关键字 `DataCopy(GmView(outputGm + rowOff)`；s 为阶段 2 的前缀和，从 `starts` 区域重新搬入 UB，`csrc/kernels/permutation.cpp` 的 `permutation3`，关键字 `DataCopyPad(sUb, GmView(startsGm)`）；提供 `scale_out` 时，把该 token 的 scale 散射到 `scale_out[s[e] + j]`，使 scale 与行 1:1 对齐喂给 `GroupMatmulDeQuant`。

### 流水线同步

- 阶段 1/2 内部用 MTE2/MTE3 ↔ S 的 `SetFlag`/`WaitFlag<HardEvent::MTE2_S/MTE3_S/S_MTE3>`（迁移前 `set_flag`/`wait_flag`）保证搬运与标量读写顺序；
- 阶段 3 用 `routing`/`row`/`scaleSlot` 双缓冲 + `HardEvent::MTE3_MTE2` 的 EVENT_ID0/1 乒乓（迁移前 `PIPE_MTE3 → PIPE_MTE2`），使上一 token 的 MTE3 写回与下一 token 的位图读入重叠（`csrc/kernels/permutation.cpp` 的 `permutation3`，关键字 `routing[2]`、`rowUb[2]`、`scaleSlotUb[2]`、`curr = 1 - curr`）；`scaleSlot` 与 `row` 一样按 `curr` 索引，确保相邻 token（不同 `curr`）的 scale 槽不交叠，由同一 `curr` flag 序列串行化 MTE2 载入与 MTE3 散射；
- 三个阶段之间 `CrossCoreSetFlag<0, PIPE_MTE3>(0)` + `CrossCoreWaitFlag(0)` 全核同步（`csrc/kernels/permutation.cpp` 的 `permutation` 入口，关键字 `CrossCoreSetFlag`），保证 counts/starts 全部就绪后再进入下一阶段。

### 片上缓冲分配与占用汇总（AIV UB）

三个阶段在各自函数入口手工排布 UB（整数偏移，`csrc/kernels/permutation.cpp` 的 `permutation1` / `permutation2` / `permutation3`），阶段间以 AscendC `CrossCoreSetFlag` + `CrossCoreWaitFlag` 全核同步，同一 UB 地址空间被串行复用、每阶段从偏移 0 重新起排，占用取三阶段峰值而非求和。硬件容量基准（910B/dav C220，NpuArch 2201）：AIV UB 预算取 `UB_SIZE=192KB`（`csrc/kernels/kernel_param.h` 的 `UB_SIZE`，4KB×48 bank），各 AIV block 各持一份独立 UB、布局相同。dtype 记法：阶段 1/2 的缓冲与 dtype 无关（单占用列）；阶段 3 的 `row[]` 行缓冲按 `dim * elem_bytes` 缩放——BF16 路径 elem_bytes=2（行 14336 B）、INT8 路径（量化前置 dispatch）elem_bytes=1（行 7168 B），其余缓冲两条路径相同。典型配置（两路径同取）：n_routed_experts=256（DSV3 系 256 专家）、dim=7168，阶段 1 的 `max_token_tile` 在该专家数下封顶取 4096，占用差异仅来自 `elem_bytes`。

**AIV UB——阶段 1：permutation1（计数与组内序号；与 dtype 无关）**

| 变量 | shape（每份） | dtype | 乒乓个数 | 单份大小 | 占用(B) |
|---|---|---|---|---|---|
| `c` | `n_routed_experts` 个专家计数器 | uint32 | 1 | `n_routed_experts*4` | 1024 |
| `load`（EPLB 负载暂存，仅提供 `expert_load` 时读写，槽位恒保留） | `n_routed_experts` 个计数 | uint32 | 1 | `n_routed_experts*4` | 1024 |
| `routing` | `max_token_tile × n_routed_experts` 位图 tile | uint8 位图 | 1 | `ROUND_UP(max_token_tile*n_routed_experts/8, BLOCK_SIZE)` | 131072 |
| `routing_count` | `max_token_tile` 个组内序号 | uint32 | 1 | `max_token_tile*4` | 16384 |
| **合计** | | | | | **149504** |

**AIV UB——阶段 2：permutation2（前缀和，仅 block 0；与 dtype 无关）**

| 变量 | shape（每份） | dtype | 乒乓个数 | 单份大小 | 占用(B) |
|---|---|---|---|---|---|
| `c` | `n_routed_experts` 个计数（读回） | uint32 | 1 | `ROUND_UP(n_routed_experts*4, VECTOR_MAX_BYTESIZE)` | 1024 |
| `s` | `n_routed_experts` 个排他前缀和 | uint32 | 1 | `ROUND_UP(n_routed_experts*4, VECTOR_MAX_BYTESIZE)` | 1024 |
| `psum` | 1 个总和 | uint32 | 1 | `sizeof(uint32_t)` | 4 |
| **合计** | | | | | **2052** |

**AIV UB——阶段 3：permutation3（数据散射）**

| 变量 | shape（每份） | dtype | 乒乓个数 | 单份大小 | BF16 占用(B) | INT8 占用(B) |
|---|---|---|---|---|---|---|
| `s` | `n_routed_experts` 个段起始偏移 | uint32 | 1 | `n_routed_experts*4` | 1024 | 1024 |
| `routing[ping]` | 单 token 位图行（`n_routed_experts/8` B） | uint8 位图 | 2（事件0/1） | `ROUND_UP(n_routed_experts/8, BLOCK_SIZE)` | 64 | 64 |
| `row[ping]` | 单 token 整行 `dim` 个元素 | uint8（按 `elem_bytes`） | 2（事件0/1） | `ROUND_UP(dim*elem_bytes, BLOCK_SIZE)` | 28672 | 14336 |
| `scaleSlot[ping]` | 1 个 FP32 scale 搭带槽 | float（32B 对齐） | 2（事件0/1） | `BLOCK_SIZE` | 64 | 64 |
| **合计** | | | | | **29824** | **15488** |

**占用汇总**（三阶段串行复用同一 UB，占用取各阶段合计的峰值；字节数）：

| 存储级 | 硬件容量 | 阶段 | 占用 | 占比 |
|---|---|---|---|---|
| UB | 192 KB | 阶段 1（峰值，与 dtype 无关） | 149504 B | 76.0% |
| UB | 192 KB | 阶段 2（仅 block 0，与 dtype 无关） | 2052 B | 1.0% |
| UB | 192 KB | 阶段 3（BF16） | 29824 B | 15.2% |
| UB | 192 KB | 阶段 3（INT8） | 15488 B | 7.9% |

要点：

- **UB 峰值在阶段 1**：E=256 下 tile 封顶 4096，路由位图 tile（131072 B）占阶段 1 的 88%，是整个 kernel 的绝对大头；阶段 1 与 dtype 无关，两条路径峰值同为 149504 B（76.0%）；
- 阶段 1 占用 = `2*n_routed_experts*4 + ROUND_UP(max_token_tile*n_routed_experts/8, BLOCK_SIZE) + max_token_tile*4`（`2*E*4` 为 `c` + EPLB load 暂存段两份 E×4），tile 由 UB 预算推导（`(UB_SIZE - 2*E*4) / (E/8+4)` 再减 `BLOCK_SIZE` 取整余量、封顶 4096）：E ≤ 343 时 tile 保持 4096（E 为 8 的倍数时最大 336，已计入 `headroom for ROUND_UP` 的 BLOCK_SIZE 扣减）（占用随 E 线性增长，E=256 时约 520E+16384 B 尚余 1/4 容量），更大专家数下 tile 自动缩小、布局不再越界（修复 384 专家时位图独占 192KB 致 507035 的问题）；
- 阶段 3 的 `row[ping]` 双缓冲按 `dim*elem_bytes` 分档：BF16 每槽 14336 B、INT8 每槽 7168 B；`scaleSlot[ping]` 是 1 个 FP32 scale 的 32B 对齐搭带槽（`BLOCK_SIZE`），仅提供 `scale_in` 时使用；
- kernel 内 `assert(sum <= max_expert_sorted)`（`csrc/kernels/permutation.cpp` 的 `permutation2`）校验的是 GM 排序缓冲区容量而非 UB；UB 布局无显式断言，容量约束隐含在 TOKEN_TILE 与专家数的取值中。

## AscendC 迁移说明（路线 A：保结构换 API）

内核已从 CCE 内联 API 迁移到 AscendC 官方 API：三个阶段函数骨架、UB 布局（偏移逐字节不变，`get_imm` 已换算为等值整数偏移）、事件编排、`extern "C" permutation` 入口签名与 `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0)`、`__DAV_C220_VEC__` 守卫全部保留，数值逐位一致。全核阶段同步原为 `ffts_cross_core_sync`/`wait_flag_dev`（R13 判为无等价而保留），R15-2 核验 dav_c220 impl 后已换 AscendC `CrossCoreSetFlag<0, PIPE_MTE3>(0)`/`CrossCoreWaitFlag(0)`（NotifyEventImpl=ffts_cross_core_sync(pipe, 1|mode<<4|flag<<8)、WaitEventImpl=wait_flag_dev(flag)，逐位等价；mode 0 = 同核型广播）。逐项映射：

| 原 CCE | AscendC | 备注 |
|---|---|---|
| `vector_dup(c, 0, rep, 1, 1, 8, 1)` | `Duplicate(cUb, 0, rep * 64)` | count 取包络（rep × 每 repeat 64 个 uint32 lane），repeat 取整的尾部越写行为与迁移前一致 |
| `copy_gm_to_ubuf(routing, …, DIV_ROUND_UP(bytes, BLOCK_SIZE), 0, 0)` | `DataCopy(routingUb, GmView(routingGm + …), DataCopyParams(1, lenBurst, 0, 0))` | lenBurst 仍为 32B 块数；块取整的 GM 尾部越读（最后一个 tile）逐位保留 |
| `copy_ubuf_to_gm_align_b32(gm, ub, 0, 1, bytes, 0, 0, 0, 0)` | `DataCopyPad(GmView(gmPtr + …), ubT, DataCopyExtParams(1, bytes, 0, 0, 0))` | dav_c220 上 T=uint32/float 的 DataCopyPad 直落同一条 align_b32 原语，blockLen 即原 uint32 字节 lenBurst |
| `copy_gm_to_ubuf_align_b32(s, starts, …)` | `DataCopyPad(sUb, startsGm, DataCopyExtParams, DataCopyPadExtParams<uint32_t>())` | GM→UB 方向须显式第 4 参，NSDMI 全零 = 原 left/rightPadding 0 |
| `copy_gm_to_ubuf_align_b16(scaleSlot, …, sizeof(float), …)` | `DataCopyPad(scaleSlotUb, scaleInGm[…], …, DataCopyPadExtParams<float>())` | T=float 落 b32 而非原 b16：同样搬 4 字节，GM 侧 float 张量天然 4B 对齐 |
| `__set_dmi_config(0, 1, lenBurst, 0, 0)` + config 形态 copy | `DataCopyParams(1, lenBurst, 0, 0)` + `DataCopy(…)` | 字段一一对应（blockLen 单位 32B 块），sid 固化 0 |
| `set_flag`/`wait_flag(PIPE_A, PIPE_B, ID)` | `SetFlag`/`WaitFlag<HardEvent::A_B>(ID)` | 运行时 curr 事件 ID（0/1 乒乓）合法 |
| `pipe_barrier(PIPE_V)` / `pipe_barrier(PIPE_ALL)` | `PipeBarrier<PIPE_V>()` / `PipeBarrier<PIPE_ALL>()` | |
| `block_idx` / `block_num` | 现为裸块几何 `block_idx` / `block_num`（`GetBlockIdx()` / `GetBlockNum()` 的等值原始形态，6e342119 恢复） | 含入口处的 `block_idx == 0` 判定 |
| `*((__gm__ uint32_t *)(unp_idx + off_T))` | `unpIdxGm[off_T / sizeof(uint32_t)]` 裸解引用（GM 基址为裸 `__gm__ uint32_t*`） | GM 标量读（S 管道同一条解引用） |
| `set_atomic_none` + `set_mask_norm` + `set_vector_mask(-1,-1)` | `SetAtomicNone()` + `set_mask_norm()` + `set_vector_mask((uint64_t)-1,(uint64_t)-1)`（permutation1/permutation3 入口，原样保留） | 入口 mask 初始化已恢复，避免依赖前序算子的 mask 状态（permutation2 基线本无此对，不添加） |

迁移决策与保留项：

- **同址双绑定**：`c`/`s`/`psum`/`routing_count` 标量表保留裸 `__ubuf__` 指针供 S 管道标量读写，同时按同地址绑 `LocalTensor` 供 AscendC 搬运/向量调用（permutation3 的 `sUb` 即此形态）；routing 位图保留 `__ubuf__ uint64_t *`（permutation3 为数组形态）供共享头 `bitmapTest`。GM 基址（`routingGm`/`unpIdxGm`/`countsGm`/`inputGm`/`outputGm`/`startsGm`/`scaleInGm`/`scaleOutGm`）均为裸 `__gm__` 指针，每个使用点经 `GmView`（`kernel_macro.h`）现取 `GlobalTensor` 视图。
- **UB 布局**：三阶段偏移改为整数表达式（原 `get_imm(s + n_routed_experts)` 等指针算术换算为等值字节偏移），布局与迁移前逐字节一致；permutation3 的 token 循环乒乓数组（`routingUb`/`rowUb`/`scaleSlotUb`）维持裸 `__ubuf__` 指针形态、在每个使用点经 `UbView` 现取视图（运行时索引的 LocalTensor 数组会洗掉张量位置的编译期性、激活 `--cce-auto-sync`，c6103587 的 auto-sync 回归修复即恢复该形态）。
- **空 scale 指针**：`scaleInGm`/`scaleOutGm` 为裸指针、从不主动构视图，拷贝由 `scale_in != nullptr` 守卫，空基址从不解引用。
- **保留的预存在行为**（迁移前后一致，不修）：① permutation1 末 tile 的 routing 位图 GM 读按 32B 块取整（越读 ≤31B，multi-tile 场景实际触达且通过）；② n_routed_experts 非 64 整倍数（如 160）时 `Duplicate` 的 repeat 包络把 `c` 越写进 routing 区（routing 随后被 GM 搬入覆盖，无外泄）；③ 位图行宽 `n_routed_experts/8` 非 32 整倍数时（如 160 → 20B）GM 源/目的地址非 32B 对齐（MTE 对 GM 侧宽容）。

迁移后的后续变更（不影响迁移结论）：DAV 编译守卫已从单一 `__DAV_C220_VEC__` 扩展为 `__DAV_C220_VEC__ || __DAV_C310_VEC__` 双架构形态；上表 `Duplicate` 一行的 count 形态已换为 Level-0 `isSetMask=false` repeat 形态（`Duplicate<uint32_t, false>(cUb, 0, fullMask, cRepeat, 1, 8)`，读入口 `set_mask_norm()` + `set_vector_mask(-1,-1)` 钉住的满窗，覆盖同一 `cRepeat × 64` 包络）。

验证（NPU，`tests/kernels/test_permutation.py`）：160/256/384 × fp32/bf16/int8（int8 含 scale 搭带，`experts_sorted`/`scales_out` 对拍 atol=0）+ 8192 token 三 tile 尾块场景，迁移前后 13/13 全 PASS、输出逐行一致；bf16 场景同时复验已迁移的 unpermutation 组合路径。
