# silu_and_mul

## 功能概述

SwiGLU 激活：输入 x 按最后一维分成两半 gate 和 up，输出 `y = silu(gate) * up`，其中 `silu(x) = x / (1 + e^-x)`。可选 `swiglu_limit` 截断（clamp）：`up = clamp(up, -L, L)`、`gate = clamp(gate, max=L)`。本算子由小艺团队贡献（参考论文 XY-Serve, ASPLOS 2026，见 `csrc/kernels/silu_and_mul.h` 文件头注释，关键字 `XY-Serve`）。

注意：fp16 与 bf16 的实现是两套不同的 kernel——fp16/float 走 `silu_and_mul.h` 的通用模板，bf16 走 `silu_and_mul_bfloat16_t.cpp` 中单独手写的实现。

## 输入输出参数

| 参数 | 方向 | Shape | Dtype | 说明 |
|------|------|-------|-------|------|
| x | 输入 | [num_tokens, 2*dim] | float / float16 / bfloat16 | gate 占前 dim 列，up 占后 dim 列 |
| y | 输出 | [num_tokens, dim] | 同 x | 激活结果 |
| pnum_tokens | 输入(可选) | [1] | uint32 | 实际 token 数指针（动态 batch 场景），取 min(*pnum_tokens, num_tokens)；可为空 |
| num_tokens | 标量 | - | uint32_t | token 数，host 侧传 `in.shape[0]` |
| dim | 标量 | - | uint32_t | 输出列宽，host 侧传 `out.shape[1]`（`csrc/op.cpp` 的 `XliteOpSiluAndMul`，关键字 `out.shape[1]`） |
| swiglu_limit | 标量 | - | float | 截断阈值 L，<= 0 表示不启用 clamp |

Python 调用方式（`tests/kernels/test_silu_and_mul.py` 的用例，关键字 `silu_and_mul(rt, input, output)`）：`silu_and_mul(rt, input, output)`，带 clamp 时 `silu_and_mul(rt, input, output, swiglu_limit=L)`。

## 支持的数据类型

| dtype | 实例化文件 | kernel 符号 | 计算类型 CalType |
|-------|-----------|-------------|------------------|
| float | `csrc/kernels/silu_and_mul_float.cpp` | `silu_and_mul_float` | float |
| float16_t | `csrc/kernels/silu_and_mul_float16_t.cpp` | `silu_and_mul_float16_t` | float16_t |
| bfloat16_t | `csrc/kernels/silu_and_mul_bfloat16_t.cpp` | `silu_and_mul_bfloat16_t` | 独立实现（片内 fp32 计算） |

fp16 变体的 CalType 也是 fp16，即 silu 的中间计算（exp、div 等）在 fp16 上完成；float 变体全程 fp32。bf16 变体升精度到 fp32 计算。

## 实现原理（fp16 / float 通用模板，`csrc/kernels/silu_and_mul.h`）

### 并行切分

- 先用 pnum_tokens 修正实际 token 数（`csrc/kernels/silu_and_mul.h` 的 `silu_and_mul` 函数体，关键字 `if (pnum_tokens)`）；
- 按行（token）静态均分给各 block：`tokens_per_block = DIV_ROUND_UP(num_tokens, block_dims)`，当前 block 处理 `[tokens_per_block * block_idx, ...)` 范围内的行，行数不足时截断（`csrc/kernels/silu_and_mul.h` 的 `silu_and_mul` 函数体，关键字 `tokens_per_block`；`block_dims = block_num`）——注意这里不是跨 block 的 stride 循环，而是连续分段。

### 数据流与 UB 布局

UB 分成 5 等份，每份 `SILU_AND_MUL_MAX_HIDDENSIZE_BYTES` 字节（C220 38912 = (196608 - 2048 尾部余量) / 5，恰为 256B 倍数；C310(3510) 50176，5×50176 + 3072 = 253952 恰满 248KB，issue #47；注意单位是字节而非元素，元素容量 = 该值 / sizeof(元素类型)，`csrc/kernels/silu_and_mul.h` 的 `silu_and_mul` 函数体 UB 偏移分配段，关键字 `ubuf0`/`ubuf1`/`ubuf2`/`ubuf3`/`cal_ubuf`）：

| 缓冲区 | 作用 |
|--------|------|
| ubuf0 / ubuf2 | gate 半区（x 前 dim 列），ping-pong 双缓冲 |
| ubuf1 / ubuf3 | up 半区（x 后 dim 列），ping-pong 双缓冲 |
| cal_ubuf | 中间计算缓冲（e^-x、1+e^-x、silu 结果） |

每个 tile 一次搬运 `tokens_per_tile = SILU_AND_MUL_MAX_HIDDENSIZE_BYTES / token_len` 个 token，行在 UB 内以 32B 块粒度紧密暂存（每行占 `ceil32(token_len)` 字节）。搬运形态：读侧每半区一条按 token 的多 burst `DataCopy`（`token_copy_config(tokens_per_tile, token_len_burst, token_len_burst, 0)`，blockCount=行数、blockLen/srcStride=`token_len_burst = DIV_ROUND_UP(token_len, BLOCK_SIZE)` 个 32B 块；gate 半区源 `GmView((__gm__ SrcType *)x + x_offset)`、up 半区源 `GmView((__gm__ SrcType *)x + x_offset + dim)`），写侧一条整 tile 块拷贝 `out_copy_config(1, DIV_ROUND_UP(to_copy * token_len, BLOCK_SIZE), 0, 0)`（目的 `GmView((__gm__ SrcType *)y + y_offset)`；尾 tile 就地改写 blockLen/blockCount 缩小规模）。操作数均以使用点视图 `UbView`/`GmView` 寻址——PR !791 位置不透明修复后的存储形态：五段为裸 `__ubuf__` 指针、GM 为裸 `__gm__` 指针。

**行宽对齐契约（issue #38）**：上述形态要求 `token_len = dim * sizeof(CalType)` 是 32B 整倍数（fp16 dim%16==0、fp32 dim%8==0）。`DataCopyParams` 的行长与行距以 32B 块计，非整倍数行宽把每行 burst 量化到 ceil32(token_len)：行搬运逐行漂移越过行边界（读到错位数据）、块取整写回越过输出行尾（issue #38 原缺陷，基线实测 fp16 dim=2306 max_err 7.49、fp32 5.99 且 16/41 行坏）。内核侧不存在该行宽的正确替代形态（实测契约证据，留作守卫依据）：字节粒度 `DataCopyPad` 要求 UB 侧基址 32B 对齐、且每个非 32B 块长的行落 UB 时硬件补齐到 32B（Atlas A2 文档）——密集 `i * dim` 布局实测即触发 vector core exception（507035，fp16 dim=1025 M=100、fp32 dim=2306 M=410，单 block 搬多行余数行宽必现；行距补齐后写侧也无连续源：UB→GM 的 `srcStride` 以 32B 块计，0~31B 垫片间隙无法表达，单条连续写会把垫片字节带进 GM）；多 burst `DataCopyPad` blockCount ≥ 3 实测不可靠（奇数序 burst 迟到 ceil32(token_len) − token_len 字节）；C220 向量算子要求 UB 操作数基址 32B 对齐（不拆行的交错暂存不可行）。真实模型的行宽天然满足契约（fp16 dim%16==0、fp32 dim%8==0），因此修复方向为 host 侧拦截：`XliteOpSiluAndMul`（`csrc/op.cpp`）对 fp16/fp32 非对齐行宽在 launch 前抛 RuntimeError（见"边界处理"），内核保持原形态零改动。

（`csrc/kernels/silu_and_mul.h` 的 `silu_and_mul` 函数体，关键字 `token_copy_config`/`out_copy_config`。）

### 计算步骤（`csrc/kernels/silu_and_mul.h` 的 `silu_and_mul` 函数体计算段，关键字 `SwiGLU clamp`；C220/dav_c310 membase 路径）

按 silu(x) = x / (1 + e^-x) 分解为向量指令序列（x_ubuf=gate，y_ubuf=up，全部在 CalType 上运算，相邻指令间插 `PipeBarrier<PIPE_V>()` 保序）：

1. （可选 clamp）`Mins<CalType, false>(x_ubuf, x_ubuf, L, fullMask, repeat_dtype, ...)`、`Mins(y_ubuf, y_ubuf, L, ...)` + `Maxs(y_ubuf, y_ubuf, -L, ...)`：gate 只截上界，up 截上下界；
2. `Muls<CalType, false>(cal_ubuf, x_ubuf, -1, fullMask, repeat_dtype, ...)`：求 -x；
3. `Exp<CalType, false>(cal_ubuf, cal_ubuf, fullMask, repeat_dtype, ...)`：求 e^-x；
4. `Adds<CalType, false>(cal_ubuf, cal_ubuf, 1.0, fullMask, repeat_dtype, ...)`：求 1 + e^-x；
5. `Div<CalType, false>(cal_ubuf, x_ubuf, cal_ubuf, fullMask, repeat_dtype, ...)`：silu = x / (1 + e^-x)；
6. `Mul<CalType, false>(x_ubuf, y_ubuf, cal_ubuf, fullMask, repeat_dtype, ...)`：up * silu(gate)，结果写回 gate 缓冲后直接搬出到 GM。

向量指令均为 Level-0 `isSetMask=false` repeat 形态（`fullMask` 全 1 位图 + repeat 计数）：入口先 `set_mask_norm()` + `set_vector_mask((uint64_t)-1, (uint64_t)-1)` 把掩码模式与寄存器窗口钉死为 norm + 满窗，tile 循环内的调用直接读该满窗、不再逐调用发射 mask 状态。`lanes_per_repeat = VECTOR_MAX_BYTESIZE / sizeof(CalType)`、`repeat_dtype = DIV_ROUND_UP(tokens_per_tile * dim, lanes_per_repeat)`（每 repeat 的 lane 数按 CalType 计），循环内恒定（`csrc/kernels/silu_and_mul.h` 的 `silu_and_mul` 函数体，关键字 `repeat_dtype`/`lanes_per_repeat`）；包络取 repeat 数 × 每 repeat lane 数而非 tile 精确元素数（尾 tile 也不缩小），块取整的 GM 写回会把这些尾部 lane 带出，repeat 语义保证其为已搬入数据的刷新结果。

### 流水线同步

ping-pong 双缓冲 + 2 个 event id（`csrc/kernels/silu_and_mul.h` 的 `silu_and_mul` 函数体流水段，关键字 `SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0)`）：

- 初始对 ID0/ID1 各发一条 `SetFlag<HardEvent::MTE3_MTE2>` 使两个缓冲初始可用；
- `WaitFlag<HardEvent::MTE3_MTE2>(event_id)` 等该缓冲上一轮写回完成 → 两路 `DataCopy` 分别搬 gate 半区和 up 半区 → `SetFlag<HardEvent::MTE2_V>(event_id)`；`WaitFlag<HardEvent::MTE2_V>(event_id)` 后进入计算；
- 计算完成 `SetFlag<HardEvent::V_MTE3>(event_id)` → `WaitFlag<HardEvent::V_MTE3>(event_id)` 后 `DataCopy` 搬出 → `SetFlag<HardEvent::MTE3_MTE2>(event_id)` 归还缓冲；
- `ping = 1 - ping` 切换缓冲，下一 tile 的 MTE2 搬入与当前 tile 的 V 计算/MTE3 搬出重叠。

退出前对 ID0/ID1 各做一次 `WaitFlag<HardEvent::MTE3_MTE2>` 收尾 + `PipeBarrier<PIPE_ALL>()`（`csrc/kernels/silu_and_mul.h` 的 `silu_and_mul` 函数体末尾，关键字 `PipeBarrier<PIPE_ALL>`）。

### 边界处理

- 最后一个 tile 的 token 数不足 tokens_per_tile 时就地缩小搬运规模：`out_copy_config.blockLen` 与 `token_copy_config.blockCount` 改写为实际 `to_copy`（`csrc/kernels/silu_and_mul.h` 的 `silu_and_mul` 函数体，关键字 `if (copied + to_copy > tokens_to_copy)`）；
- token 数小于本 block 分段起点时直接 return；
- **行宽对齐契约（issue #38）**：fp16/fp32 模板的多 burst 搬运与块取整写回要求 `dim * sizeof(CalType)` 是 32B 整倍数——fp16 dim 必须是 16 的倍数、fp32 必须是 8 的倍数（真实模型天然满足；契约依据与实测证据见"数据流与 UB 布局"）。违反时（如 fp16/fp32 dim=2306/2311/1025）host 侧 `XliteOpSiluAndMul`（`csrc/op.cpp`，守卫紧随 issue #40 宽度守卫之后）在 launch 前抛 RuntimeError，报错文本钉死 32B 契约、每 dtype 元素模数、漂移后果（MTE 块搬运行距量化逐行漂移越过行边界）与 issue #38 指引，不提交任何设备工作；bf16 变体走 kernel 内拆段路径，不受 fp16/fp32 宽度上限守卫（issue #40 豁免先例），但有自己的 16 元素对齐守卫（issue #55，见下）。
- dim 上限：单个 hidden 半区（dim 个 CalType，即输出列宽）暂存需放入一个子缓冲，即 `dim * sizeof(CalType) <= SILU_AND_MUL_MAX_HIDDENSIZE_BYTES`（`csrc/kernels/kernel_param.h`，C220 38912 / C310 50176 字节且为 32B 整倍数）。超限时 `tokens_per_tile = SILU_AND_MUL_MAX_HIDDENSIZE_BYTES / token_len` 整除为 0，tile 循环推进条件永不成立、kernel 挂起不返回（fp32 dim≥9729、fp16 dim≥19457 触发，issue #40）；因此 host 侧 `XliteOpSiluAndMul`（`csrc/op.cpp`）对 fp16/fp32 超限 hidden 宽直接抛异常 fail fast（bf16 变体在 kernel 内按行拆段，不受此限）。回归测试见 `tests/kernels/test_silu_and_mul.py`。

## 实现原理（bf16 变体，`csrc/kernels/silu_and_mul_bfloat16_t.cpp`）

bf16 采用不同的切分与布局：

- 任务切分：`index = block_idx; index < n_tokens * split; index += block_num` 跨 block stride 循环；若 dim 超过单段容量上限 `max_dim`（见下文"UB 容量契约"），对半减半 `dim_split` 至上限内、再向下取整到 16 元素边界，并取 `split = DIV_ROUND_UP(dim, dim_split)` 覆盖整行（issue #55，见"段对齐与尾列覆盖契约"）：行 × 段并行（`row = index / split, line = index % split`），行内末段更短（`seg_dim = dim - (split-1) * dim_split`），补写尾列；
- UB 布局：`x32_ub0/x32_ub1`（fp32 gate+up，双缓冲，每块 2*padded_dim 个 fp32）、`tmp`（fp32 中间量）、`output_ub`（bf16 输出）、`x32_ub0_bf16/x32_ub1_bf16`（bf16 原始输入，双缓冲）；
- 计算流程与 fp16 模板相同（clamp → Muls(-1) → Exp → Adds(1) → Div → Mul，均 Level-0 `isSetMask=false` 形态：`fullMask` + `repeat_cal = DIV_ROUND_UP(seg_dim, 64)`——循环内按当前段宽计算满 repeat 包络，行内更短的末段相应缩小，读入口钉住的满窗），但显式插入升/降精度转换：升精度为两条 `Cast<float, bfloat16_t, false>(..., RoundMode::CAST_NONE, fullMask, repeat_cal, ...)`（gate/up 两半区各一条，使单条 repeat 在 248KB-UB 的架构上也保 ≤ `VECTOR_MAX_REPEAT`）、降精度 `Cast<bfloat16_t, float, false>(output_ub, tmp, RoundMode::CAST_RINT, fullMask, repeat_cal, ...)`（`csrc/kernels/silu_and_mul_bfloat16_t.cpp` 的 `silu_and_mul_bfloat16_t` 函数体，关键字 `RoundMode::CAST_NONE` 与 `RoundMode::CAST_RINT`）；
- 尾部处理：段宽 `seg_dim` 恒为 16 元素倍数，`burst_copy = DIV_ROUND_UP(seg_dim * 2, 32)` 恰为精确段长的 32B 块数（`DataCopyParams burst_copy_config(1, burst_copy, 0, 0)`，循环内按 seg_dim 计算，搬入/搬出共用），GM 读写均精确止于段尾；repeat 包络超出 `seg_dim` 的 lane 读到垫片内的陈旧数据，但从不被搬出（精确 burst）。段内 `[seg_dim, padded_dim)` 的 fp32 尾部 padding 无需清零（写回精确），迁移期曾用 `Duplicate` 尾清零的路径已随 issue #55 的段对齐修复整体移除；
- 同步：与 fp16 模板同构的 `SetFlag`/`WaitFlag` 双缓冲流水：输入缓冲的占用/归还走 `WaitFlag<HardEvent::V_MTE2>(event_id)` / `SetFlag<HardEvent::V_MTE2>(event_id)`（EVENT_ID0/ID1 随 event_id 切换），`MTE2_V`/`V_MTE3`/`MTE3_V` 三个同步段固定用 EVENT_ID0。

### UB 容量契约（issue #39）

六个缓冲每"padded 列"消耗 30 字节（5 个 fp32 视图：x32 双缓冲 2×2、tmp 1；5 个 bf16 视图：output 1、bf16 双缓冲 2×2），且布局内所有偏移/大小都是 `padded_dim = ROUND_UP(dim_split, 64)` 的整倍数，总布局恰为 `30 × padded_dim` 字节。因此单段容量上限须按 padded 预算推导（`csrc/kernels/silu_and_mul_bfloat16_t.cpp` 文件级 `SILU_AND_MUL_BF16_MAX_SPLIT_DIM` 常量与两条 static_assert，关键字 `SILU_AND_MUL_BF16_BYTES_PER_COL`）：

```text
max_dim = ROUND_DOWN(UB_SIZE / 30, 64)          # C220: 6528（30×6528=195840 ≤ 196608）; C310: 8448
```

旧实现取裸列预算 `DIV_ROUND_UP(UB_SIZE, 30) = 6554`，忽略了 `ROUND_UP(dim_split, 64)` 的垫片：`dim_split ∈ (6528, 6554]` 时 `padded_dim = 6592`，布局 `30×6592 = 197760B` 超出 UB 1152B（issue #39）。危险形状不只有单段 `dim ∈ (6528, 6554]`：对半拆分链若停在 `dim_split ∈ (6528, 6554]` 同样越界，即 `dim ∈ ∪k [6529·2^k, 6554·2^k + 2^k - 1]`（如 13058~13109、26116~26219……实测 507035 向量核异常挂死或静默越界）。收紧后这些形状多拆一段即回到 UB 内，bf16 仍无 host 侧宽度上限。PR#753 的 19520 用例能通过的原因：拆分链 19520→9760→4880，`dim_split = 4880`（64 对齐，30×4880=146400B）远在预算内，从未踩到越界区间。

注意：原越界形状收紧后进入拆分路径，其段宽（如 6554→2×3277）非 32B 整倍数的问题已由 issue #55 的段对齐契约处置（见下节）。

### 段对齐与尾列覆盖契约（issue #55）

GM 搬运以 32B 块计、段边界落在 `line * dim_split` 列，因此所有段宽（减半后向下取整到 16 元素边界的 `dim_split` 与行内更短的末段）都必须是 16 元素倍数，每段搬运才精确止于段尾：`split = DIV_ROUND_UP(dim, dim_split)` 保证末段覆盖 `[line * dim_split, dim)` 尾列、整行无未写列，且无块取整越段写与越张量尾 16B 写。基线缺陷族与处置：

1. **尾列丢失**（dim 非整除，如 19521→4×4880 覆盖 19520，末列静默垃圾）——`split` 覆盖整行、行末短段补写，已修；
2. **段边界 32B 漂移 / 越张量尾 16B**（段宽如 3272 非 16 元素倍数，6544/13088/26176 实测边界列竞争清零、末行末段越出张量尾）——段宽向下取整 + host 拒绝 `dim % 16 != 0`（末段宽 ≡ dim mod 16，非 16 倍数无精确搬运形态，与 #38 守卫同理），已修/已拦截；
3. **`dim_split` 非 8 倍数挂死（507035）**——根因是尾清零 `Duplicate` 的 fp32 目的址 `x32_ub[dim_split]` 仅在 `dim_split % 8 == 0`（8 fp32 = 32B）时对齐，非对齐向量操作数触发向量核异常（实测 11/11：残数 1~6 全 507035、0 全正常；GM 错位不致挂——dim=19521 行基址错位仍完成）；该 `Duplicate` 为死代码已移除，叠加 host 守卫后此类形状转为 launch 前拒绝；
4. **补充观察（dim=19520、M=4 不写输出）**——定位为**跨流调用契约问题**（issue #56）：算子跑在 XRuntime 私有 ACL 流、与 torch 当前流无排序，进程首个 launch 若张量 fill 后无 pre-call sync，torch 首用算子的 TBE 编译可令 fill 晚于 kernel 执行、fill 覆盖输出（全 dtype 同现；fresh 进程实测 M=4/19520 无 sync 整张量未写、补 sync 后整行精确）。调用方负责调用前 `torch.npu.synchronize()`（测试统一走 `_sync_before_call()`），不改内核。

host 守卫（`csrc/op.cpp` 的 `XliteOpSiluAndMul`，紧随 fp16/fp32 行对齐守卫之后）：bf16 `dim % 16 != 0` 在 launch 前抛 RuntimeError，报错钉死 32B 契约、16 元素模数与漂移/越尾后果；bf16 仍无宽度上限（`SILU_AND_MUL_BF16_MAX_SPLIT_DIM` 静态断言族不变）。

### 片上缓冲分配与占用汇总

两套实现各自静态划分 UB:fp16/float 通用模板(`csrc/kernels/silu_and_mul.h` 的 `silu_and_mul`)把 UB 按字节五等分,槽位即字节偏移、无对齐垫片(行按 ceil32(token_len) 字节紧密暂存,见上文"数据流与 UB 布局");bf16 独立实现(`csrc/kernels/silu_and_mul_bfloat16_t.cpp` 的 `silu_and_mul_bfloat16_t`)按 `padded_dim = ROUND_UP(dim_split,64)` 动态排布,dim 超过 max_dim(6528,见"UB 容量契约")时对半 split 缩减 dim_split。硬件容量基准(910B/dav C220):UB 192KB(`csrc/kernels/kernel_param.h` 的 `UB_SIZE=196608`)。dtype 记法:`CalType` 为模板计算类型(fp16 实例 2B、float 实例 4B,但槽位按字节等分,占用与 CalType 无关);bf16 路径片内升 fp32 计算。典型配置同取测试上限用例 dim=6400(`tests/kernels/test_silu_and_mul.py`):fp16 模板 tokens_per_tile=38912/(6400×2)=3、float 模板 tokens_per_tile=1;bf16 变体 6400 ≤ max_dim=6528,split=1、padded_dim=6400。

**UB(fp16/float 模板,预算 `UB_SIZE=192KB`;五等分与 dim、dtype 无关)**

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | 占用(B) |
|---|---|---|---|---|---|
| `ubuf0`/`ubuf2`(gate 半区) | `tokens_per_tile × dim` | CalType | 2(事件0/1) | `SILU_AND_MUL_MAX_HIDDENSIZE_BYTES=38912` B | 77824 |
| `ubuf1`/`ubuf3`(up 半区) | 同上 | CalType | 2(事件0/1) | 38912 B | 77824 |
| `cal_ubuf`(e^-x 等中间量) | 同上 | CalType | 1 | 38912 B | 38912 |
| **合计** | | | | | **194560** |

**UB(bf16 变体,预算 `UB_SIZE=192KB`;dim=6400、split=1、padded_dim=6400)**

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | 占用(B) |
|---|---|---|---|---|---|
| `x32_ub0`/`x32_ub1` | `2×padded_dim`(gate+up) | float | 2(事件0/1) | `2*padded_dim*4` | 102400 |
| `tmp` | `padded_dim` | float | 1 | `padded_dim*4` | 25600 |
| `output_ub` | `padded_dim` | bfloat16_t | 1 | `padded_dim*2` | 12800 |
| `x32_ub0_bf16`/`x32_ub1_bf16` | `2×padded_dim` | bfloat16_t | 2(事件0/1) | `2*padded_dim*2` | 51200 |
| **合计** | | | | | **192000** |

**占用汇总**(各表占用列之和 vs 硬件容量;字节数):

| 存储级 | 硬件容量 | fp16/float 模板占用 | 占比 | bf16 变体占用 | 占比 |
|---|---|---|---|---|---|
| UB | 192 KB | 194560 B | 99.0% | 192000 B | 97.7% |

要点:

- **两套实现同时逼近 UB 顶格**(99.0% 与 97.7%):模板五等分后仅余 2048 B,bf16 变体在 dim=6400 时距上限余 4608 B;fp16/float 模板已有 host 侧 dim 上限校验(XliteOpSiluAndMul,fp16 dim≤19456、float dim≤9728,超限抛错)与行宽对齐守卫(fp16 dim%16==0、fp32 dim%8==0,issue #38),bf16 变体无 host 侧宽度上限校验、但有行宽对齐守卫(dim%16==0,issue #55),kernel 内 static_assert 钉死单段容量上限(见"UB 容量契约",issue #39),超限形状由对半拆分兜底。
- **模板的单行硬上限是 `dim*sizeof(CalType) ≤ 38912` B**(fp16 dim ≤ 19456、float dim ≤ 9728),否则 tokens_per_tile 归零;bf16 变体按 padded 列 30B 预算推导单段上限 max_dim=`ROUND_DOWN(UB_SIZE/30,64)`=6528(见"UB 容量契约",issue #39),dim 超限时对半 split 自动兜底,dim_split 减半后布局线性缩小。
- **bf16 路径的大头是 `x32` 双缓冲**(102400 B,53%):升精度到 fp32 计算是 bf16 的数值要求,占走近半 UB;fp16 模板则把预算均匀摊给 IO 双缓冲与中间量。

## dav_c310（A5）Reg-base VF 计算路径（issue #47 T4）

3510（950PR/950DT）的 Vector Core 是 Regbase 架构：寄存器间运算不受"UB 每 cycle 只读 2 个 VL"的带宽约束，基础算术/逻辑指令可双发。两个变体的整条激活链在 dav_c310 上改写为一个 `__simd_vf__` Vector Function（`asc_vf_call` 同步直调，指令按程序序进 V 管线），中间结果全部驻留寄存器：

- fp16/float 模板：`SiluMulVF<CalType, CLAMP>`（`csrc/kernels/silu_and_mul.h`，关键字 `SiluMulVF`）——`LoadAlign` 载入 gate/up 两个 RegTensor（AddrReg 寻址，每迭代 256B），（clamp 臂内联 `Mins/Maxs`）`Muls(-1)→Exp→Adds(1)→Div→Mul` 五步链式计算，`StoreAlign` 单次写回。替代 C220 链的 6 次 UB 往返与逐 op `PipeBarrier`。
- bf16 变体：`SiluMulBf16VF<CLAMP>`（`csrc/kernels/silu_and_mul_bfloat16_t.cpp`，关键字 `SiluMulBf16VF`）——`LoadAlign` 以 `DIST_UNPACK_B16` 分布载入两个 bf16 RegTensor（每 16bit 元素占一个 32bit 槽），`Cast` 加宽到 f32（trait `RoundMode::UNKNOWN`），链式计算后 `Cast` 收窄（trait `RoundMode::CAST_RINT`，与 membase 出口 `Cast<bfloat16_t, float, CAST_RINT>` 逐位一致）经 `DIST_PACK_B32` 写回。融合替代了 Cast-in 对、五步链与 Cast-out 共约 15 次 UB 元素往返。

要点（VF 编码规范与语义，详细规范见 `doc/developer_guide/reg_vector_compute.md`）：

- **HardwareLoop 形态**：循环变量 `uint16_t` 从 0 起、步长 +1、循环内无跳转——clamp 用模板参 `CLAMP` 在编译期选臂（`if constexpr`），运行期 `if (swiglu_limit > 0.0f)` 在主侧调用点选模板实例，VF 循环体保持无分支。
- **掩码语义**：`UpdateMask<T>(remain)` 按"链上最宽类型"取掩码（bf16 走 `UpdateMask<float>`）；count 取本段/tile 的精确有效元素数，尾 repeat 掩码关闭——membase 路径的 repeat 包络会计算陈旧 lane（写出边界外、从不比对），VF 路径掩码关闭这些 lane，有效 lane 逐位同 results。fp16/fp32 的行宽契约（issue #38，dim%16/%8==0）保证 count 是 16 元素倍数；bf16 段宽 16 元素倍数（issue #55）同理。
- **数值 parity**：链上每条 Reg API 与 membase 调用降低到同一条硬件指令（`Muls/Exp/Adds/Div/Mul/Cast` 分别对应 VMULS/VEXP/VADDS/VDIV/VMUL/VCVT），故 dav_c310 上 vdiv 的已知输入相关误差（issue #57）两条路径同侧共享，逐位一致。
- **同步编排**：模板路径 VF 调用夹在既有 `WaitFlag<MTE2_V>` 与 `SetFlag<V_MTE3>` 之间不变；bf16 路径把 `WaitFlag<MTE3_V>`（保护 output_ub 的上一轮 MTE3 读）提前到 VF 之前、`SetFlag<V_MTE2>`（bf16 暂存的 WAR 释放）移到 VF 之后——membase 形态能在 Cast-in 后即释放暂存，融合 VF 只能在整条链完成后释放，copy-in 重叠窗口缩小链时长，换来约 15 次 UB 元素往返的消除。
- **UB 布局钉死**：VF 路径退役了模板的 `cal_ubuf` 与 bf16 的 f32 `x32`/`tmp` 视图（寄存器驻留），但各缓冲字节偏移保持不变——两路径保持单变量 A/B（msprof 归因干净）；布局收缩（bf16 30B/列 → 10B/列、单段容量 3 倍放宽）作为 VF 收益实测定案后的后续项。
- **C220 零变化**：全部 VF 代码 `#if __NPU_ARCH__ == 3510` 守卫，2201 编译走原 membase 链。

性能对拍：`tests/perf/silu_and_mul.py`（msprof application 模式，覆盖单 token/多 tile/bf16 拆段/预算边界形状与 clamp 臂）；基线（membase 树）与 VF 树同参数各跑一轮，导出 timeline 对比 `silu_and_mul_*` kernel 时长与 veccore busy。

## AscendC 迁移说明(路线 A,保结构换 API)

两个 kernel 主体(通用模板 `silu_and_mul.h` 与 bf16 专版 `silu_and_mul_bfloat16_t.cpp`)已从 CCE 内联接口迁移到 AscendC 官方 API:保留原函数骨架、UB 字节偏移布局、`set_flag`/`wait_flag` 手工流水编排与 `SILU_AND_MUL_FUNC_DEFINE` 入口宏(`__DAV_C220_VEC__` 守卫与 `#else` 空桩不变),只逐条替换 CCE 调用。本算子特有的处理:

| 迁移点 | AscendC 处理 |
|---|---|
| 裸 `__ubuf__` 指针(模板五等分槽位 / bf16 按 padded_dim 排布) | 迁移期改用 `LocalTensor(TPosition::VECCALC, 字节偏移, 元素容量)` 三参构造,addr 即原裸指针的字节值:模板 0/38912/77824/116736/155648,bf16 0/8p/16p/20p/22p/26p(p=padded_dim 字节偏移系数);现已回归裸 `__ubuf__` 指针,在使用点经 `UbView` 绑定视图(位置编译期常量) |
| `__gm__` 裸指针算术 | 迁移期改用 `GlobalTensor<SrcType>` 一次 `SetGlobalBuffer`,寻址 `gm[elemOffset]` 视图;现已回归裸 `__gm__` 指针,在使用点经 `GmView` 构造视图 |
| GM 标量读 `*((__gm__ uint32_t *)pm)` | 迁移期改用 `GlobalTensor<uint32_t>` + `GetValue(0)`;现已回归裸指针解引用 `*(reinterpret_cast<__gm__ uint32_t *>(pm))`,`if (pm)` 判空保留 |
| `copy_gm_to_ubuf`/`copy_ubuf_to_gm` 的 `__set_dmi_config` config 形态 | `DataCopy(..., DataCopyParams)`,字段一一对应(blockCount=nBurst、blockLen=lenBurst[32B 块]、srcStride=srcGap、dstStride=dstGap,sid 固化 0)。模板的按 token 多 burst 搬运(相邻 burst 间隔 token_len_burst)直接平移;尾 tile 只改 blockCount/blockLen 字段,与原重建 config 等价。token_len 非 32B 整倍数的行宽由 host 侧 `XliteOpSiluAndMul` 行宽对齐守卫在 launch 前拒绝(issue #38,见上文"数据流与 UB 布局"与"边界处理"),内核搬运形态不变 |
| `set_vector_xt`/`set_vector_1src_xt` 打包 config | 删除,向量算子换 Level-2 count 形态 |
| `vmins/vmaxs/vmuls/vadds/vexp/vdiv/vmul` | `Mins/Maxs/Muls/Adds/Exp/Div/Mul(dst, src[, scalar], (int32_t)count)`,底层为同一裸指令+count mask。count 取原 repeat **处理包络**而非精确元素数(见下),模板 `vec_count = repeat_dtype × 每 repeat lane 数`且循环内恒定,bf16 `vec_count = padded_dim`(= repeat_cal × 64) |
| `vconv_bf162f32`/`vconv_f322bf16r` | `Cast(..., RoundMode::CAST_NONE, 2*padded_dim)` / `Cast(..., RoundMode::CAST_RINT, padded_dim)`,包络计数与原 repeat 数 × lane 数一致 |
| bf16 尾部清零 `SetMaskFromHighBit`+`vector_dup` | 迁移期为 `Duplicate(视图[dim_split], 0.0f, padded_dim-dim_split)`;该清零随 issue #55 的段对齐修复整体移除(段搬运精确 32B,垫片不再写出,无需清零) |
| `set_flag/wait_flag(PIPE_A, PIPE_B, id)` | `SetFlag/WaitFlag<HardEvent::A_B>(id)`,事件方向与 ID 编排逐条平移(模板 MTE3_MTE2/MTE2_V/V_MTE3 双 ID ping-pong;bf16 保留其 EVENT_ID0 固定 MTE2_V/V_MTE3 段 + event_id 切换缓冲的原编排) |
| `pipe_barrier`/`set_atomic_none` | `PipeBarrier<PIPE_V/PIPE_ALL>()` / `SetAtomicNone()` |
| `set_mask_norm`/`set_vector_mask` 初始化与收尾 | 模板 `.h` 与 bf16 `.cpp` 入口两行均已恢复(r11,`.h` 紧跟 `SetAtomicNone()`,`.cpp` 按基线位置在 `SetAtomicNone()` 之前);基线 `.cpp` 的循环内与出口 mask 恢复行不再恢复(count API 每次调用自设自恢复 mask) |
| `get_block_num()`/`get_block_idx()` | `block_num`/`block_idx`(迁移期短暂改用 `GetBlockNum()`/`GetBlockIdx()`,现按 CANN 重命名回归原生全局量,返回 int64_t,显式转 int) |

**包络计数**:原实现的向量 config 以 repeat_dtype(模板)/repeat_cal(bf16)个 repeat、全掩码、连续 stride 处理数据,处理的 lane 数是 repeat 数 × 每 repeat lane 数(≥ 精确 token 数,循环内恒定,尾 tile 也不缩小)。GM 写回按 32B 块取整会把这些尾部 lane 带出 GM,原 repeat 语义会将其刷新为已搬入数据的计算结果;Level-2 count 若改传精确元素数,尾部 lane 会保留陈旧 UB 内容,属于行为变更。因此迁移统一取 repeat 包络,保持逐位一致。

**迁移后的后续变更**(不影响迁移结论):迁移期采用的 Level-2 count 形态已换为上文"计算步骤"所述的入口钉满窗 + Level-0 `isSetMask=false` repeat 形态(模板 8 个 tile 循环调用点、bf16 12 个调用点;掩码入口两行从"恢复性保留"升级为 Level-0 调用的承载状态,bf16 的权重升精度拆为 gate/up 两条 Cast);bf16 的段对齐与尾列覆盖随 issue #55 重做——`dim_split` 向下取整到 16 元素、`split = DIV_ROUND_UP(dim, dim_split)` 覆盖整行、行内末段更短、repeat 包络按段宽计算、搬运精确 32B、尾部清零整体移除(见上文 bf16 变体小节与"段对齐与尾列覆盖契约");UB 段与 GM 操作数回归裸指针存储、在使用点经 `UbView`/`GmView` 绑定视图;DAV 编译守卫已扩展为 `__DAV_C220_VEC__ || __DAV_C310_VEC__` 双架构形态。模板的覆盖 lane 集合与包络语义不变(bf16 的包络语义随 issue #55 调整为按段宽覆盖、写回精确)。

**预存缺陷与拦截(迁移保持原行为)**:

- 模板(fp16/fp32):`token_len` 非 32B 整倍数时多 burst 行搬运逐行漂移越过行边界、块取整写回越过输出行尾——迁移前后行为一致的预存缺陷(基线实测见"数据流与 UB 布局");内核侧不存在该行宽的正确替代形态(实测契约证据同上),**已由 host 侧 `XliteOpSiluAndMul` 行宽对齐守卫在 launch 前拦截**(issue #38 修复,守卫写法参照 PR #779 hc_post 行对齐守卫)。
- 模板:`tokens_per_tile` 因整除截断后,尾 tile 的向量包络会处理到上一轮残留的 UB 内容(包络计数保持该行为;对齐行宽下写回精确,该部分结果不写出有效行之外)。
- bf16:拆段只覆盖 `split × dim_split` 列、`dim % split != 0` 时尾列静默不写;段宽非 16 元素倍数时块取整越段写 16B(跨段竞争、越张量尾);`dim_split` 非 8 倍数时尾清零 `Duplicate` 非对齐目的址触发 507035——该缺陷族**已由 issue #55 修复**(见"段对齐与尾列覆盖契约")。

(原"`max_dim = DIV_ROUND_UP(UB_SIZE, 30) = 6554` 忽略 ROUND_UP(64) 垫片,`dim_split ∈ (6528, 6554]` 时布局越界 1152B"一项已由 issue #39 修复,不再列入。)

**验证**:`tests/kernels/silu_and_mul.py` 18 场景(fp32/fp16/bf16 × dim 2304/6400 × 无 clamp/limit=2/limit=10)迁移前后均 PASS;另以固定 seed 做了 24 例基线 vs 迁移后输出 md5 对拍(上述 18 例 + 6 个小 token 数尾 tile 情形),全部**逐位一致**。 该 18 场景现已随脚本迁移进 `tests/kernels/test_silu_and_mul.py`(pytest 稳定集,另含 issue #40 行宽预算回归、issue #38 非对齐行宽 host 拒绝负例——逐字报错匹配 + 哨兵输出不动(无设备工作提交)+ 拒绝后 canary 正例,与对齐宽度 M=1/M=410 边界正例——M=410 多 tile 子进程隔离,规避同进程前缀 launch 触发的预存流水线竞争;issue #55 起另含 bf16 段对齐契约用例:非 16 元素倍数行宽 host 拒绝负例(含 6554/78 等 507035 形状)、尾段形状族(6544/9776/13088/13104/26176/78176)整行数值对拍、M=1/4/41/410 边缘与 clamp 正例)。
