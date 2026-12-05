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
- 按行（token）静态均分给各 block：`tokens_per_block = DIV_ROUND_UP(num_tokens, block_dims)`，当前 block 处理 `[tokens_per_block * GetBlockIdx(), ...)` 范围内的行，行数不足时截断（`csrc/kernels/silu_and_mul.h` 的 `silu_and_mul` 函数体，关键字 `tokens_per_block`）——注意这里不是跨 block 的 stride 循环，而是连续分段。

### 数据流与 UB 布局

UB 分成 5 等份，每份 `MAX_HIDDENSIZE_PER_PIECE = 38912` 字节（≈ UB_SIZE 196608 / 5 向下取整到 128 的倍数；注意单位是字节而非元素，元素容量 = 38912 / sizeof(元素类型)，`csrc/kernels/silu_and_mul.h` 的 `MAX_HIDDENSIZE_PER_PIECE` 宏定义与 `silu_and_mul` 函数体 UB 偏移分配段，关键字 `ubuf0`/`ubuf1`/`ubuf2`/`ubuf3`/`cal_ubuf`）：

| 缓冲区 | 作用 |
|--------|------|
| ubuf0 / ubuf2 | gate 半区（x 前 dim 列），ping-pong 双缓冲 |
| ubuf1 / ubuf3 | up 半区（x 后 dim 列），ping-pong 双缓冲 |
| cal_ubuf | 中间计算缓冲（e^-x、1+e^-x、silu 结果） |

每个 tile 一次搬运 `tokens_per_tile = 38912 / token_len` 个 token，行在 UB 内以 32B 块粒度紧密暂存（每行占 `ceil32(token_len)` 字节）。搬运形态：读侧每半区一条按 token 的多 burst `DataCopy`（`token_copy_config(tokens_per_tile, token_len_burst, token_len_burst, 0)`，blockCount=行数、blockLen/srcStride=`token_len_burst = DIV_ROUND_UP(token_len, BLOCK_SIZE)` 个 32B 块；gate 半区源 `GmView((__gm__ SrcType *)x + x_offset)`、up 半区源 `GmView((__gm__ SrcType *)x + x_offset + dim)`），写侧一条整 tile 块拷贝 `out_copy_config(1, DIV_ROUND_UP(to_copy * token_len, BLOCK_SIZE), 0, 0)`（目的 `GmView((__gm__ SrcType *)y + y_offset)`；尾 tile 就地改写 blockLen/blockCount 缩小规模）。操作数均以使用点视图 `UbView`/`GmView` 寻址——PR !791 位置不透明修复后的存储形态：五段为裸 `__ubuf__` 指针、GM 为裸 `__gm__` 指针。

**行宽对齐契约（issue #38）**：上述形态要求 `token_len = dim * sizeof(CalType)` 是 32B 整倍数（fp16 dim%16==0、fp32 dim%8==0）。`DataCopyParams` 的行长与行距以 32B 块计，非整倍数行宽把每行 burst 量化到 ceil32(token_len)：行搬运逐行漂移越过行边界（读到错位数据）、块取整写回越过输出行尾（issue #38 原缺陷，基线实测 fp16 dim=2306 max_err 7.49、fp32 5.99 且 16/41 行坏）。内核侧不存在该行宽的正确替代形态（实测契约证据，留作守卫依据）：字节粒度 `DataCopyPad` 要求 UB 侧基址 32B 对齐、且每个非 32B 块长的行落 UB 时硬件补齐到 32B（Atlas A2 文档）——密集 `i * dim` 布局实测即触发 vector core exception（507035，fp16 dim=1025 M=100、fp32 dim=2306 M=410，单 block 搬多行余数行宽必现；行距补齐后写侧也无连续源：UB→GM 的 `srcStride` 以 32B 块计，0~31B 垫片间隙无法表达，单条连续写会把垫片字节带进 GM）；多 burst `DataCopyPad` blockCount ≥ 3 实测不可靠（奇数序 burst 迟到 ceil32(token_len) − token_len 字节）；C220 向量算子要求 UB 操作数基址 32B 对齐（不拆行的交错暂存不可行）。真实模型的行宽天然满足契约（fp16 dim%16==0、fp32 dim%8==0），因此修复方向为 host 侧拦截：`XliteOpSiluAndMul`（`csrc/op.cpp`）对 fp16/fp32 非对齐行宽在 launch 前抛 RuntimeError（见"边界处理"），内核保持原形态零改动。

（`csrc/kernels/silu_and_mul.h` 的 `silu_and_mul` 函数体，关键字 `token_copy_config`/`out_copy_config`。）

### 计算步骤（`csrc/kernels/silu_and_mul.h` 的 `silu_and_mul` 函数体计算段，关键字 `SwiGLU clamp`）

按 silu(x) = x / (1 + e^-x) 分解为向量指令序列（x_ubuf=gate，y_ubuf=up，全部在 CalType 上运算，相邻指令间插 `PipeBarrier<PIPE_V>()` 保序）：

1. （可选 clamp）`Mins(x_ubuf, x_ubuf, L, vec_count)`、`Mins(y_ubuf, y_ubuf, L, vec_count)` + `Maxs(y_ubuf, y_ubuf, -L, vec_count)`：gate 只截上界，up 截上下界；
2. `Muls(cal_ubuf, x_ubuf, -1, vec_count)`：求 -x；
3. `Exp(cal_ubuf, cal_ubuf, vec_count)`：求 e^-x；
4. `Adds(cal_ubuf, cal_ubuf, 1.0, vec_count)`：求 1 + e^-x；
5. `Div(cal_ubuf, x_ubuf, cal_ubuf, vec_count)`：silu = x / (1 + e^-x)；
6. `Mul(x_ubuf, y_ubuf, cal_ubuf, vec_count)`：up * silu(gate)，结果写回 gate 缓冲后直接搬出到 GM。

向量指令均为 Level-2 count 形态（末位参数为 count），count 取 repeat 包络而非 tile 精确元素数：`lanes_per_repeat = VECTOR_MAX_BYTESIZE / sizeof(CalType)`、`repeat_dtype = DIV_ROUND_UP(tokens_per_tile * dim, lanes_per_repeat)`、`vec_count = repeat_dtype * lanes_per_repeat`，循环内恒定（`csrc/kernels/silu_and_mul.h` 的 `silu_and_mul` 函数体，关键字 `vec_count`/`lanes_per_repeat`；包络覆盖整 tile 的 `tokens_per_tile × dim` 元素，块取整写回把尾部 lane 一起带出 GM，故包络必须覆盖并刷新它们）。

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
- **行宽对齐契约（issue #38）**：fp16/fp32 模板的多 burst 搬运与块取整写回要求 `dim * sizeof(CalType)` 是 32B 整倍数——fp16 dim 必须是 16 的倍数、fp32 必须是 8 的倍数（真实模型天然满足；契约依据与实测证据见"数据流与 UB 布局"）。违反时（如 fp16/fp32 dim=2306/2311/1025）host 侧 `XliteOpSiluAndMul`（`csrc/op.cpp`，守卫紧随 issue #40 宽度守卫之后）在 launch 前抛 RuntimeError，报错文本钉死 32B 契约、每 dtype 元素模数、漂移后果（MTE 块搬运行距量化逐行漂移越过行边界）与 issue #38 指引，不提交任何设备工作；bf16 变体走 kernel 内拆段路径，不受此守卫（issue #40 豁免先例）。
- dim 上限：单个 hidden 半区（dim 个 CalType，即输出列宽）暂存需放入一个子缓冲，即 `dim * sizeof(CalType) <= SILU_AND_MUL_MAX_HIDDENSIZE_BYTES`（`csrc/kernels/kernel_param.h`，38912 字节且为 32B 整倍数，模板内 `MAX_HIDDENSIZE_PER_PIECE` 别名同值）。超限时 `tokens_per_tile = 38912 / token_len` 整除为 0，tile 循环推进条件永不成立、kernel 挂起不返回（fp32 dim≥9729、fp16 dim≥19457 触发，issue #40）；因此 host 侧 `XliteOpSiluAndMul`（`csrc/op.cpp`）对 fp16/fp32 超限 hidden 宽直接抛异常 fail fast（bf16 变体在 kernel 内按行拆段，不受此限）。回归测试见 `tests/kernels/test_silu_and_mul.py`。

## 实现原理（bf16 变体，`csrc/kernels/silu_and_mul_bfloat16_t.cpp`）

bf16 采用不同的切分与布局：

- 任务切分：`index = GetBlockIdx(); index < n_tokens * split; index += GetBlockNum()` 跨 block stride 循环；若 dim 超过单段容量上限 `max_dim`（推导见下文"UB 容量契约"），将 dim 对半拆分成 `split` 段，行 × 段作为并行任务（`row = index / split, line = index % split`）；
- UB 布局：`x32_ub0/x32_ub1`（fp32 gate+up，双缓冲，每块 2*padded_dim 个 fp32）、`tmp`（fp32 中间量）、`output_ub`（bf16 输出）、`x32_ub0_bf16/x32_ub1_bf16`（bf16 原始输入，双缓冲）；
- 计算流程与 fp16 模板相同（clamp → Muls(-1) → Exp → Adds(1) → Div → Mul，Level-2 count 形态、count 恒为 `vec_count = padded_dim`），但显式插入升/降精度转换：升精度 `Cast(x32_ub, x32_ub_bf16, RoundMode::CAST_NONE, 2 * padded_dim)`、降精度 `Cast(output_ub, tmp, RoundMode::CAST_RINT, padded_dim)`（`csrc/kernels/silu_and_mul_bfloat16_t.cpp` 的 `silu_and_mul_bfloat16_t` 函数体，关键字 `RoundMode::CAST_NONE` 与 `RoundMode::CAST_RINT`）；
- 尾部处理：`dim_split % 64 != 0` 时用 `Duplicate`（count 形态）把 fp32 缓冲尾部 padding 置零（`csrc/kernels/silu_and_mul_bfloat16_t.cpp` 的 `silu_and_mul_bfloat16_t` 函数体，关键字 `Duplicate(x32_ub[dim_split]`），count 形态自管 mask、无需恢复；搬运用 32B 块取整的 `burst_copy`（`DataCopyParams burst_copy_config(1, burst_copy, 0, 0)`，按 dim_split 算固定长度，搬入/搬出共用）；
- 同步：与 fp16 模板同构的 `SetFlag`/`WaitFlag` 双缓冲流水：输入缓冲的占用/归还走 `WaitFlag<HardEvent::V_MTE2>(event_id)` / `SetFlag<HardEvent::V_MTE2>(event_id)`（EVENT_ID0/ID1 随 event_id 切换），`MTE2_V`/`V_MTE3`/`MTE3_V` 三个同步段固定用 EVENT_ID0。

### UB 容量契约（issue #39）

六个缓冲每"padded 列"消耗 30 字节（5 个 fp32 视图：x32 双缓冲 2×2、tmp 1；5 个 bf16 视图：output 1、bf16 双缓冲 2×2），且布局内所有偏移/大小都是 `padded_dim = ROUND_UP(dim_split, 64)` 的整倍数，总布局恰为 `30 × padded_dim` 字节。因此单段容量上限须按 padded 预算推导（`csrc/kernels/silu_and_mul_bfloat16_t.cpp` 文件级 `SILU_AND_MUL_BF16_MAX_SPLIT_DIM` 常量与两条 static_assert，关键字 `SILU_AND_MUL_BF16_BYTES_PER_COL`）：

```text
max_dim = ROUND_DOWN(UB_SIZE / 30, 64)          # C220: 6528（30×6528=195840 ≤ 196608）
```

旧实现取裸列预算 `DIV_ROUND_UP(UB_SIZE, 30) = 6554`，忽略了 `ROUND_UP(dim_split, 64)` 的垫片：`dim_split ∈ (6528, 6554]` 时 `padded_dim = 6592`，布局 `30×6592 = 197760B` 超出 UB 1152B（issue #39）。危险形状不只有单段 `dim ∈ (6528, 6554]`：对半拆分链若停在 `dim_split ∈ (6528, 6554]` 同样越界，即 `dim ∈ ∪k [6529·2^k, 6554·2^k + 2^k - 1]`（如 13058~13109、26116~26219……实测 507035 向量核异常挂死或静默越界）。收紧后这些形状多拆一段即回到 UB 内，bf16 仍无 host 侧宽度上限。PR#753 的 19520 用例能通过的原因：拆分链 19520→9760→4880，`dim_split = 4880`（64 对齐，30×4880=146400B）远在预算内，从未踩到越界区间。

注意：原越界形状收紧后进入拆分路径，其段宽（如 6554→2×3277）非 32B 整倍数，GM 搬运会漂移过段/行边界，尾列与边界列的正确性受 bf16 变体自身的段对齐缺陷影响（issue #38 只修了 fp16/fp32 模板路径，bf16 待独立修复）；issue #39 只修 UB 容量越界，测试 `tests/kernels/test_silu_and_mul.py` 对这些形状只断言"正常完成、流健康"，不断言输出数值。其中 6544/13088/26176 收紧前是"GM 搬运精确、仅 UB 越界"的形状，收紧后段宽 3272 非 16 元素倍数，最后一行末段的 32B 块取整搬运越出张量尾 16B（写 y 与读 x 的 up 半区同越）——收紧后新引入可达的 GM 越界（根因同上），且实测连带破坏远超 16B 本身：同进程后续分配的张量整段行被清零（约半数运行、随布局变化）。测试中这三个宽度由子进程隔离运行、只断言完成，避免污染同进程的其它用例。

### 片上缓冲分配与占用汇总

两套实现各自静态划分 UB:fp16/float 通用模板(`csrc/kernels/silu_and_mul.h` 的 `silu_and_mul`)把 UB 按字节五等分,槽位即字节偏移、无对齐垫片(行按 ceil32(token_len) 字节紧密暂存,见上文"数据流与 UB 布局");bf16 独立实现(`csrc/kernels/silu_and_mul_bfloat16_t.cpp` 的 `silu_and_mul_bfloat16_t`)按 `padded_dim = ROUND_UP(dim_split,64)` 动态排布,dim 超过 max_dim(6528,见"UB 容量契约")时对半 split 缩减 dim_split。硬件容量基准(910B/dav C220):UB 192KB(`csrc/kernels/kernel_param.h` 的 `UB_SIZE=196608`)。dtype 记法:`CalType` 为模板计算类型(fp16 实例 2B、float 实例 4B,但槽位按字节等分,占用与 CalType 无关);bf16 路径片内升 fp32 计算。典型配置同取测试上限用例 dim=6400(`tests/kernels/test_silu_and_mul.py`):fp16 模板 tokens_per_tile=38912/(6400×2)=3、float 模板 tokens_per_tile=1;bf16 变体 6400 ≤ max_dim=6528,split=1、padded_dim=6400。

**UB(fp16/float 模板,预算 `UB_SIZE=192KB`;五等分与 dim、dtype 无关)**

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | 占用(B) |
|---|---|---|---|---|---|
| `ubuf0`/`ubuf2`(gate 半区) | `tokens_per_tile × dim` | CalType | 2(事件0/1) | `MAX_HIDDENSIZE_PER_PIECE=38912` B | 77824 |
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

- **两套实现同时逼近 UB 顶格**(99.0% 与 97.7%):模板五等分后仅余 2048 B,bf16 变体在 dim=6400 时距上限余 4608 B;fp16/float 模板已有 host 侧 dim 上限校验(XliteOpSiluAndMul,fp16 dim≤19456、float dim≤9728,超限抛错)与行宽对齐守卫(fp16 dim%16==0、fp32 dim%8==0,issue #38),bf16 变体无 host 侧校验,但 kernel 内 static_assert 钉死单段容量上限(见"UB 容量契约",issue #39),超限形状由对半拆分兜底。
- **模板的单行硬上限是 `dim*sizeof(CalType) ≤ 38912` B**(fp16 dim ≤ 19456、float dim ≤ 9728),否则 tokens_per_tile 归零;bf16 变体按 padded 列 30B 预算推导单段上限 max_dim=`ROUND_DOWN(UB_SIZE/30,64)`=6528(见"UB 容量契约",issue #39),dim 超限时对半 split 自动兜底,dim_split 减半后布局线性缩小。
- **bf16 路径的大头是 `x32` 双缓冲**(102400 B,53%):升精度到 fp32 计算是 bf16 的数值要求,占走近半 UB;fp16 模板则把预算均匀摊给 IO 双缓冲与中间量。

## AscendC 迁移说明(路线 A,保结构换 API)

两个 kernel 主体(通用模板 `silu_and_mul.h` 与 bf16 专版 `silu_and_mul_bfloat16_t.cpp`)已从 CCE 内联接口迁移到 AscendC 官方 API:保留原函数骨架、UB 字节偏移布局、`set_flag`/`wait_flag` 手工流水编排与 `SILU_AND_MUL_FUNC_DEFINE` 入口宏(`__DAV_C220_VEC__` 守卫与 `#else` 空桩不变),只逐条替换 CCE 调用。本算子特有的处理:

| 迁移点 | AscendC 处理 |
|---|---|
| 裸 `__ubuf__` 指针(模板五等分槽位 / bf16 按 padded_dim 排布) | `LocalTensor(TPosition::VECCALC, 字节偏移, 元素容量)` 三参构造,addr 即原裸指针的字节值:模板 0/38912/77824/116736/155648,bf16 0/8p/16p/20p/22p/26p(p=padded_dim 字节偏移系数) |
| `__gm__` 裸指针算术 | `GlobalTensor<SrcType>` 一次 `SetGlobalBuffer`,行进改用元素偏移变量累加,寻址用 `gm[elemOffset]` 视图 |
| GM 标量读 `*((__gm__ uint32_t *)pm)` | `GlobalTensor<uint32_t>` + `GetValue(0)`,`if (pm)` 判空保留 |
| `copy_gm_to_ubuf`/`copy_ubuf_to_gm` 的 `__set_dmi_config` config 形态 | `DataCopy(..., DataCopyParams)`,字段一一对应(blockCount=nBurst、blockLen=lenBurst[32B 块]、srcStride=srcGap、dstStride=dstGap,sid 固化 0)。模板的按 token 多 burst 搬运(相邻 burst 间隔 token_len_burst)直接平移;尾 tile 只改 blockCount/blockLen 字段,与原重建 config 等价。token_len 非 32B 整倍数的行宽由 host 侧 `XliteOpSiluAndMul` 行宽对齐守卫在 launch 前拒绝(issue #38,见上文"数据流与 UB 布局"与"边界处理"),内核搬运形态不变 |
| `set_vector_xt`/`set_vector_1src_xt` 打包 config | 删除,向量算子换 Level-2 count 形态 |
| `vmins/vmaxs/vmuls/vadds/vexp/vdiv/vmul` | `Mins/Maxs/Muls/Adds/Exp/Div/Mul(dst, src[, scalar], (int32_t)count)`,底层为同一裸指令+count mask。count 取原 repeat **处理包络**而非精确元素数(见下),模板 `vec_count = repeat_dtype × 每 repeat lane 数`且循环内恒定,bf16 `vec_count = padded_dim`(= repeat_cal × 64) |
| `vconv_bf162f32`/`vconv_f322bf16r` | `Cast(..., RoundMode::CAST_NONE, 2*padded_dim)` / `Cast(..., RoundMode::CAST_RINT, padded_dim)`,包络计数与原 repeat 数 × lane 数一致 |
| bf16 尾部清零 `SetMaskFromHighBit`+`vector_dup` | `Duplicate(视图[dim_split], 0.0f, padded_dim-dim_split)`:清零同一 lane 区间 [dim_split, padded_dim),count 形态自管 mask,无需手工恢复 |
| `set_flag/wait_flag(PIPE_A, PIPE_B, id)` | `SetFlag/WaitFlag<HardEvent::A_B>(id)`,事件方向与 ID 编排逐条平移(模板 MTE3_MTE2/MTE2_V/V_MTE3 双 ID ping-pong;bf16 保留其 EVENT_ID0 固定 MTE2_V/V_MTE3 段 + event_id 切换缓冲的原编排) |
| `pipe_barrier`/`set_atomic_none` | `PipeBarrier<PIPE_V/PIPE_ALL>()` / `SetAtomicNone()` |
| `set_mask_norm`/`set_vector_mask` 初始化与收尾 | 模板 `.h` 与 bf16 `.cpp` 入口两行均已恢复(r11,`.h` 紧跟 `SetAtomicNone()`,`.cpp` 按基线位置在 `SetAtomicNone()` 之前);基线 `.cpp` 的循环内与出口 mask 恢复行不再恢复(count API 每次调用自设自恢复 mask) |
| `get_block_num()`/`get_block_idx()`/`block_idx`/`block_num` | `GetBlockNum()`/`GetBlockIdx()`(返回 int64_t,显式转 int) |

**包络计数**:原实现的向量 config 以 repeat_dtype(模板)/repeat_cal(bf16)个 repeat、全掩码、连续 stride 处理数据,处理的 lane 数是 repeat 数 × 每 repeat lane 数(≥ 精确 token 数,循环内恒定,尾 tile 也不缩小)。该包络保持至今:块取整写回会把尾部 lane 一起带出 GM,包络必须覆盖并刷新它们;对齐行宽下 `to_copy * token_len` 本身是 32B 整倍数、写回精确止于行尾,而非对齐行宽的块取整越界已由 host 对齐守卫从源头杜绝(issue #38)。

**预存缺陷与拦截(迁移保持原行为)**:

- 模板(fp16/fp32):`token_len` 非 32B 整倍数时多 burst 行搬运逐行漂移越过行边界、块取整写回越过输出行尾——迁移前后行为一致的预存缺陷(基线实测见"数据流与 UB 布局");内核侧不存在该行宽的正确替代形态(实测契约证据同上),**已由 host 侧 `XliteOpSiluAndMul` 行宽对齐守卫在 launch 前拦截**(issue #38 修复,守卫写法参照 PR #779 hc_post 行对齐守卫)。
- 模板:`tokens_per_tile` 因整除截断后,尾 tile 的向量包络会处理到上一轮残留的 UB 内容(包络计数保持该行为;对齐行宽下写回精确,该部分结果不写出有效行之外)。
- bf16:split 对半整除只覆盖 `split × dim_split` 列,`dim % split != 0` 时(如 dim=19457 → 4×4864=19456)尾部 `dim % split` 列既不读也不写,输出为未初始化垃圾(2026-12 修 issue #40 时发现,静默错误结果、非挂起);测试用例因此取对齐安全宽度 19520(=4×4880,段边界 32B 对齐)。另注:`dim_split × 2B` 非 32B 整倍数时,段边界 DataCopy 块取整会越段写 16B,相邻段跨 block 并发存在竞争,同样要求 dim_split 为 16 的倍数;C220 实测 dim_split 非 8 的倍数时 MTE 直接报 507035 向量核异常(挂死当前进程的流),issue #39 的字面形状 6554(拆分后 3277)即属此类——UB 容量已修(见"UB 容量契约"),数值正确性为 bf16 变体自身的段对齐缺陷(issue #38 已在 host 拦截 fp16/fp32 非对齐行宽,bf16 待独立修复)。

(原"`max_dim = DIV_ROUND_UP(UB_SIZE, 30) = 6554` 忽略 ROUND_UP(64) 垫片,`dim_split ∈ (6528, 6554]` 时布局越界 1152B"一项已由 issue #39 修复,不再列入。)

**验证**:`tests/kernels/silu_and_mul.py` 18 场景(fp32/fp16/bf16 × dim 2304/6400 × 无 clamp/limit=2/limit=10)迁移前后均 PASS;另以固定 seed 做了 24 例基线 vs 迁移后输出 md5 对拍(上述 18 例 + 6 个小 token 数尾 tile 情形),全部**逐位一致**。 该 18 场景现已随脚本迁移进 `tests/kernels/test_silu_and_mul.py`(pytest 稳定集,另含 issue #40 行宽预算回归、issue #38 非对齐行宽 host 拒绝负例——逐字报错匹配 + 哨兵输出不动(无设备工作提交)+ 拒绝后 canary 正例,与对齐宽度 M=1/M=410 边界正例——M=410 多 tile 子进程隔离,规避同进程前缀 launch 触发的预存流水线竞争)。
