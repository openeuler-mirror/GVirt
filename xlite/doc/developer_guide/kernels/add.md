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
| y_numel | 标量 | - | uint32_t | 每行元素个数（host 侧传入 `in1.shape[1]`） |

Python 调用方式（`tests/kernels/test_add.py` 的 `add(rt, x, y, z)` 调用）：`add(rt, x, y, z)`，要求 x/y/z dtype 一致（`EachXDtype` 检查，`csrc/op.cpp` 的 `XliteOpAdd`）。

## 支持的数据类型

| dtype | 实例化文件 | kernel 符号 |
|-------|-----------|-------------|
| float16_t | `csrc/kernels/add_float16_t.cpp` | `add_float16_t` |
| bfloat16_t | `csrc/kernels/add_bfloat16_t.cpp` | `add_bfloat16_t` |

仅支持向量核通道（`__DAV_C220_VEC__`，`csrc/kernels/add.h` 的编译守卫），非该架构时 `ADD_FUNC_DEFINE` 宏导出空实现。

## 实现原理

### 整体数据流

`csrc/kernels/add.h` 的模板函数 `add<Dtype>`（无 kernel 类、无 TPipe/TQue，LocalTensor 经 (TPosition, addr, size) 三参构造直接绑定 UB 字节偏移）。每个 block（AIV）以"行"为单位处理：`for (process = GetBlockIdx(); process < x_numel; process += GetBlockNum())`，行间多 block 并行；行整体搬入 UB（无行内分块），单行数据流为：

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

fp16/bf16 输入均升精度到 fp32 计算：

1. `Cast(t1_float, t1_dtype, RoundMode::CAST_NONE, y_numel)` / `Cast(t2_float, t2_dtype, ...)`：x、y 分别转 float32（Level-2 count API，count 为行内精确元素个数，内部按 mask count 模式自动跨 repeat 迭代）；
2. `Add(t1_float, t1_float, t2_float, y_numel)`：fp32 原地加法（dst == src0，等价 legacy `vadd(t1, t1, t2)`；向量单元按 lane 升序先读后写，无写后读冲突）；
3. `Cast(t2_out, t1_float, RoundMode::CAST_RINT, y_numel)`：结果按 round-to-nearest-even 舍回原 dtype（对应 legacy `vconv_f322f16r` / `vconv_f322bf16r`）。

### 流水线同步（手工 set_flag/wait_flag 编排）

不使用 TQue：三级流水（MTE2 搬入 / V 计算 / MTE3 搬出）由 `SetFlag`/`WaitFlag` 手工编排（与迁移前 CCE 事件编组逐条对应）：

- `HardEvent::V_MTE2`（EVENT_ID0=x、EVENT_ID1=y）：MTE2 装载完成 → V 可读；V 读完释放缓冲 → MTE2 可复用（下一行迭代）；
- `HardEvent::MTE3_V`（EVENT_ID0）：V 写完 t2_out → MTE3 可搬出；MTE3 搬完 → V 可复用 t2_out（下一行）；
- 入口先置三面旗语（`SetFlag<V_MTE2>` ×2 + `SetFlag<MTE3_V>`），使首次迭代免等；
- `t2_out` 与 `t2_float` 绑定同一 UB 地址：fp32 中转与 MTE3 搬出缓冲按行复用（上轮搬出完成后经 `WaitFlag<MTE3_V>` 才重新写）；
- kernel 退出前 `WaitFlag` 三面收尾 + `PipeBarrier<PIPE_ALL>` 保证在飞事件清空。

原地更新（z 与 x 为同一 GM tensor）安全性：每行只归属一个 block，同一行的 MTE3 写在其 MTE2 读之后（同 block 内事件严格排序），无读写竞争。

### UB 内存布局

四段同址布局（UB 字节偏移），fp16/bf16（2B）下总占用 `12 * y_numel` B：

| 缓冲 | 偏移（字节） | 大小（字节） | 用途 |
|------|-------------|-------------|------|
| t1_dtype | `0` | 2*y_numel | x 行原始 dtype（MTE2 搬入 / Cast 源） |
| t2_dtype | `y_numel * 2` | 2*y_numel | y 行原始 dtype |
| t1_float | `y_numel * 4` | 4*y_numel | x 升精度 fp32；Add 的原地目的 |
| t2_float / t2_out | `y_numel * 8` | 4*y_numel | y 升精度 fp32；结果舍回 dtype 后同址复用为 MTE3 搬出缓冲 |

容量基准（910B/dav C220，NpuArch 2201）：UB 192KB（`csrc/kernels/kernel_macro.h` 的 UB_BANK_SIZE 4KB × UB_BANK_NUM 48）。fp16/bf16 同为 2B，占用与 dtype 无关：`12 * y_numel` ≤ 192KB 给出 **y_numel ≤ 16384 的隐性上限**（与 legacy 相同，无解除、无保护——超大 y_numel 需 host 侧先行切分）。

### 边界处理

- **行宽必须 32B 对齐**：行整体经块对齐 GM/UB DMA 窗口搬运，`y_numel` 非 16 倍数时 GM 行地址与 t2_out UB 窗口双双失对齐，设备以 507035 拒绝（legacy 同样如此，实测确认）。host 侧 `XliteOpAdd` 以 `y_numel % 16` 校验 fail fast（非对齐直接抛错，见 `tests/kernels/test_add.py` 的 `test_add_unaligned_rows_rejected`）；
- GM→UB 搬入按 `ROUND_UP(y_numel * sizeof(Dtype), BLOCK_SIZE)` 取 32B 粒度（`copy_len` 元素），对齐行宽下 `copy_len == y_numel` 无多读；GM←UB 搬出同窗块拷贝，与搬入对称；
- 每 step 的 `Cast`/`Add` 均以精确 `y_numel` 计数，padding 数据不参与正确性。

### 占用汇总（AIV UB）

| 存储级 | 硬件容量 | 占用 |
|---|---|---|
| UB | 192 KB | `12 * y_numel` B（4096 → 24%，8192 → 48.1%，16384 → 100% 上限） |

要点：

- 占用大头是 fp32 中转（8B/元素）与 dtype 双缓冲（4B/元素）；
- 与 legacy 完全同布局、同上限：本迁移是等价重写（API 替换 + 精确 pad 搬出加固），不改流水结构、不加行内分块；
- GM↔UB 搬运中读入按 32B 粒度取整（多读不计算）、写出按精确字节 pad。
