# add

## 功能概述

二维矩阵逐元素加法 `z = x + y`，用于推理过程中的残差累加等场景。fp16/bf16 输入会在片内转换为 float32 完成加法后再舍入回原 dtype，以保证计算精度。

## 输入输出参数

| 参数 | 方向 | Shape | Dtype | 说明 |
|------|------|-------|-------|------|
| x | 输入 | [x_numel, y_numel] | float16 / bfloat16 | 加数，行数为 `x_numel`（block 切分维度），每行 `y_numel` 个元素 |
| y | 输入 | [x_numel, y_numel] | float16 / bfloat16 | 加数，与 x 同形状 |
| z | 输出 | [x_numel, y_numel] | float16 / bfloat16 | 结果，可与 x/y 为同一 tensor（原地更新） |
| x_numel | 标量 | - | uint32_t | 矩阵行数（host 侧传入 `in1.shape[0]`，见 `csrc/op.cpp` 的 `XliteOpAdd`） |
| y_numel | 标量 | - | uint32_t | 每行元素个数（host 侧传入 `in1.shape[1]`；host 校验 `y_numel % 16 == 0`（32B 行对齐）且 `y_numel <= 16320`（`csrc/kernels/kernel_param.h` 的 `ADD_MAX_ROW_ELEMS`，uint8 repeat 上限，超限 fail fast 抛错）） |

Python 调用方式（`tests/kernels/test_add.py` 的 `add(rt, x, y, z)` 调用）：`add(rt, x, y, z)`，要求 x/y/z dtype 一致（`EachXDtype` 检查，`csrc/op.cpp` 的 `XliteOpAdd`）。

## 支持的数据类型

| dtype | 实例化文件 | kernel 符号 |
|-------|-----------|-------------|
| float16_t | `csrc/kernels/add_float16_t.cpp` | `add_float16_t` |
| bfloat16_t | `csrc/kernels/add_bfloat16_t.cpp` | `add_bfloat16_t` |

支持 `__DAV_C220_VEC__` 与 `__DAV_C310_VEC__` 两个向量核通道（`csrc/kernels/add.h` 的编译守卫，C220 与 C310/A5 均有实现），其余架构下 `ADD_FUNC_DEFINE` 宏导出空实现。

## 实现原理

### 整体数据流

`csrc/kernels/add.h` 的模板函数 `add<Dtype>`（无 kernel 类、无 TPipe/TQue，UB 缓冲为裸 `__ubuf__` 指针、按字节偏移手工排布，调用处经 `csrc/kernels/kernel_macro.h` 的 `UbView`/`GmView` 构造 LocalTensor/GlobalTensor 视图）。每个 block（AIV）以"行"为单位处理：`for (process = block_idx; process < x_numel; process += uint32_t(block_num))`，行间多 block 并行；行整体搬入 UB（无行内分块），单行数据流为：

```text
GM(x 行) --MTE2: DataCopy(块取整 copy_len)--> UB(t1_dtype)
GM(y 行) --MTE2: DataCopy(块取整 copy_len)--> UB(t2_dtype)
UB(t1_dtype) --V: Cast CAST_NONE--> UB(t1_float)
UB(t2_dtype) --V: Cast CAST_NONE--> UB(t2_float)
UB(t1_float) --V: Add(t1_float, t1_float, t2_float)--> UB(t1_float)   // fp32 原地
UB(t1_float) --V: Cast CAST_RINT--> UB(t2_out == t2_float 同址)        // 舍回 dtype
UB(t2_out)  --MTE3: DataCopy(块取整 copy_len)--> GM(z 行)
```

### 向量计算步骤

fp16/bf16 输入均升精度到 fp32 计算。入口先 `set_mask_norm()` + `set_vector_mask((uint64_t)-1, (uint64_t)-1)` 把掩码模式与寄存器窗口一次性钉死为 norm + 全 1 位掩码，此后所有向量调用均为 Level-0 `isSetMask=false` 形式（直接读钉住的满窗，不再逐调用发射 mask 状态）。计算按 **64 lane 满 repeat 包络** 进行：`envElems = DIV_ROUND_UP(y_numel, 64) * 64`（行宽向上取整到 64 的倍数）、`envRep = envElems / 64`，所有 UB 段均按 `envElems` 垫片排布，`envRep` 次满窗 repeat 一次覆盖整行（含尾段），不再有 SetMask 部分窗口的尾段路径：

1. x/y 升精度：`Cast<float, Dtype, false>(UbView(t1_float, envElems), UbView(t1_dtype, envElems), RoundMode::CAST_NONE, (uint64_t)-1, envRep, UnaryRepeatParams(1, 1, 8, 4))`（t2 同款）；
2. `Add<float, false>(UbView(t1_float, envElems), UbView(t1_float, envElems), UbView(t2_float, envElems), (uint64_t)-1, envRep, BinaryRepeatParams(1, 1, 1, 8, 8, 8))`：fp32 原地加法（dst == src0，等价 legacy `vadd(t1, t1, t2)`；向量单元按 lane 升序先读后写，无写后读冲突）；
3. 结果舍回：`Cast<Dtype, float, false>(UbView(t2_out, envElems), UbView(t1_float, envElems), RoundMode::CAST_RINT, (uint64_t)-1, envRep, UnaryRepeatParams(1, 1, 4, 8))`：按 round-to-nearest-even 舍回原 dtype（对应 legacy `vconv_f322f16r` / `vconv_f322bf16r`），结果写入 `t2_out`（与 `t2_float` 同址，舍回后的 dtype 视图复用该 fp32 缓冲）。

包络内超出 `y_numel` 的垫片 lane 会随 repeat 被顺带计算，但落在各 UB 段自身的 slack 内（段长即 `envElems`），既不越段读写、也不会越过 GM 搬运窗口污染相邻数据。`envRep` 以 uint8 repeat 计数发射，上限 255，因此 `envElems <= 16320`，host 侧以 `ADD_MAX_ROW_ELEMS = 16320` 显式拒绝更宽的行（见参数表）。

### 流水线同步（手工 set_flag/wait_flag 编排）

不使用 TQue：三级流水（MTE2 搬入 / V 计算 / MTE3 搬出）由 `SetFlag`/`WaitFlag` 手工编排（与迁移前 CCE 事件编组逐条对应）：

- `HardEvent::V_MTE2`（EVENT_ID0=x、EVENT_ID1=y）：MTE2 装载完成 → V 可读；V 读完释放缓冲 → MTE2 可复用（下一行迭代）；
- `HardEvent::MTE3_V`（EVENT_ID0）：V 写完 t2_out → MTE3 可搬出；MTE3 搬完 → V 可复用 t2_out（下一行）；
- 入口先置三面旗语（`SetFlag<V_MTE2>` ×2 + `SetFlag<MTE3_V>`），使首次迭代免等；
- `t2_out` 与 `t2_float` 绑定同一 UB 地址：fp32 中转与 MTE3 搬出缓冲按行复用（上轮搬出完成后经 `WaitFlag<MTE3_V>` 才重新写）；
- kernel 退出前 `WaitFlag` 三面收尾 + `PipeBarrier<PIPE_ALL>` 保证在飞事件清空。

原地更新（z 与 x 为同一 GM tensor）安全性：每行只归属一个 block，同一行的 MTE3 写在其 MTE2 读之后（同 block 内事件严格排序），无读写竞争。

### UB 内存布局

四段布局（UB 字节偏移，段长按包络 `envElems = DIV_ROUND_UP(y_numel, 64) * 64` 垫片），fp16/bf16（2B）下总占用 `12 * envElems` B：

| 缓冲 | 偏移（字节） | 大小（字节） | 用途 |
|------|-------------|-------------|------|
| t1_dtype | `0` | 2*envElems | x 行原始 dtype（MTE2 搬入 / Cast 源），尾段垫片吸收溢出 lane |
| t2_dtype | `envElems * 2` | 2*envElems | y 行原始 dtype |
| t1_float | `envElems * 4` | 4*envElems | x 升精度 fp32；Add 的原地目的 |
| t2_float / t2_out | `envElems * 8` | 4*envElems | y 升精度 fp32；结果舍回 dtype 后同址复用为 MTE3 搬出缓冲 |

容量基准（910B/dav C220，NpuArch 2201）：UB 192KB（`csrc/kernels/kernel_macro.h` 的 UB_BANK_SIZE 4KB × UB_BANK_NUM 48）。fp16/bf16 同为 2B，占用与 dtype 无关。行宽上限由 uint8 repeat 计数决定：`envRep <= 255` 即 `envElems <= 16320`，host 侧以 `csrc/kernels/kernel_param.h` 的 `ADD_MAX_ROW_ELEMS = 16320` 显式拒绝更宽行；该行宽下 UB 占用 `12 * 16320 = 195840 B` 仍在 192KB 内，UB 容量不构成额外约束。

### 边界处理

- **行宽必须 32B 对齐**：行整体经块对齐 GM/UB DMA 窗口搬运，`y_numel` 非 16 倍数时 GM 行地址与 t2_out UB 窗口双双失对齐，设备以 507035 拒绝（legacy 同样如此，实测确认）。host 侧 `XliteOpAdd` 以 `y_numel % 16` 校验 fail fast（非对齐直接抛错，见 `tests/kernels/test_add.py` 的 `test_add_unaligned_rows_rejected`）；
- **行宽不得超过 64 lane repeat 包络的 uint8 上限**：`envRep = envElems / 64` 以 uint8 发射，`y_numel > 16320` 时 repeat 计数回绕清零、静默污染输出（迁移前 kernel 同样受此硬件字段限制）。host 侧 `XliteOpAdd` 以 `ADD_MAX_ROW_ELEMS = 16320`（`csrc/kernels/kernel_param.h`）fail fast（见 `tests/kernels/test_add.py` 的 `test_add_row_width_over_repeat_limit_rejected`）；
- GM→UB 搬入按 `ROUND_UP(y_numel * sizeof(Dtype), BLOCK_SIZE)` 取 32B 粒度（`copy_len` 元素），对齐行宽下 `copy_len == y_numel` 无多读；GM←UB 搬出同窗块拷贝，与搬入对称，行尾之后的 GM 垫片字节不会被越窗写出；
- 行宽非 64 倍数时（32B 对齐但落在包络内，如 `y_numel = 2080`），超出的尾 lane 在 UB 段垫片内被 repeat 顺带计算但不参与正确性（见 `tests/kernels/test_add.py` 的 `test_add_repeat_envelope_tail`）。

### 片上缓冲分配与占用汇总

`csrc/kernels/add.h` 的 `add` 模板函数为纯 AIV 算子，片上缓冲只有 UB：自偏移 0 手工排布 4 个单份缓冲（裸 `__ubuf__ Dtype*` / `__ubuf__ float*` 指针按字节偏移定位，调用处经 `csrc/kernels/kernel_macro.h` 的 `UbView` 构造视图），段长按包络 `envElems = DIV_ROUND_UP(y_numel, 64) * 64` 垫片，`t2_out` 与 `t2_float` 同址（fp32 中转与 MTE3 搬出缓冲按行复用）。硬件容量基准（910B/dav C220，NpuArch 2201）：UB 192KB（`csrc/kernels/kernel_macro.h` 的 `UB_BANK_SIZE` 4KB × `UB_BANK_NUM` 48）；无 L1/L0A/L0B/L0C 占用。dtype 记法：`Dtype` 为 x/y/z 元素类型，fp16 与 bf16 实例均为 2B，布局按字节偏移排布、占用与 dtype 无关，下表单占用列。典型配置：`tests/kernels/test_add.py` 的基准形状 8×2048（行宽 `y_numel = 2048`，64 的倍数，`envElems = y_numel`）。

**AIV UB（容量 192KB）**

| 变量 | shape（每份） | dtype | 乒乓个数 | 单份大小 | y_numel=2048（envElems=2048）占用（B） |
|---|---|---|---|---|---|
| `t1_dtype` | `envElems` 个 Dtype | Dtype | 1（MTE2↔V，事件 ID0） | `envElems*sizeof(Dtype)` | 4096 |
| `t2_dtype` | `envElems` 个 Dtype | Dtype | 1（MTE2↔V，事件 ID1） | `envElems*sizeof(Dtype)` | 4096 |
| `t1_float` | `envElems` 个 float | float | 1（V 管道内串行复用） | `envElems*sizeof(float)` | 8192 |
| `t2_float` / `t2_out` | `envElems` 个 float / Dtype | float（同址双视图） | 1（MTE3↔V，事件 ID0） | `envElems*sizeof(float)` | 8192 |
| **合计** | | | | | **24576** |

**占用汇总**（vs 硬件容量）：

| 存储级 | 硬件容量 | 占用（B） | 占比 |
|---|---|---|---|
| UB | 192 KB | 24576 | 12.5% |

要点：

- 占用大头是 fp32 中转（`t1_float` + `t2_float` 共 8B/包络元素）与 dtype 双输入（4B/包络元素）：合计 `12 * envElems` B，随包络行宽线性增长；`y_numel` 非 64 倍数时按向上取整的 `envElems` 计（最多多垫 63 lane）；
- 容量无 kernel 断言；host 校验两条：`y_numel % 16 == 0`（32B DMA 对齐）与 `y_numel <= 16320`（`csrc/kernels/kernel_param.h` 的 `ADD_MAX_ROW_ELEMS`，uint8 repeat 上限）。行宽达上限时 UB 占用 `12 * 16320 = 195840 B`（99.6%），是全 UB 最紧的合法配置；
- 上限行宽 16320 由 repeat 计数字段而非 UB 容量决定：`12 * envElems ≤ 192KB` 本可容 16384，但 `envRep ≤ 255` 收得更紧，host 显式拒绝；
- GM↔UB 搬入/搬出共用同一 `copy_len = ROUND_UP(y_numel * sizeof(Dtype), 32)/sizeof(Dtype)` 窗口、均按 32B 粒度块拷贝，多读/多写不越过行尾最后一个 32B 块（对齐行宽下 `copy_len == y_numel`，无垫片）。
