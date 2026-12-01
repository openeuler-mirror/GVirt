# muls

## 功能概述

二维矩阵逐元素乘以标量：`output = input * scale`，可用于权重/激活缩放等场景。fp16/bf16 输入升精度到 float32 完成乘法后舍回原 dtype。host 侧还支持只计算每行 `[calcOffset, calcOffset + calcNum)` 区间的列（用于张量并行时只处理本卡负责的切片）。

## 输入输出参数

| 参数 | 方向 | Shape | Dtype | 说明 |
|------|------|-------|-------|------|
| input | 输入 | [shape0, shape1] | float16 / bfloat16 | 输入矩阵；shape0 为行数（block 切分维度），shape1 为列数（一维 tensor 时按 shape1=1 处理，`csrc/op.cpp` 的 `XliteOpMuls`） |
| scale | 标量 | - | float | 乘法系数（kernel 端为 fp32） |
| output | 输出 | [shape0, shape1] | 同 input | 结果，可与 input 为同一 tensor |
| shape0 | 标量 | - | uint32_t | 行数，host 侧传 `input.shape[0]` |
| shape1 | 标量 | - | uint32_t | 列数，host 侧传 `input.shape[1]`（不足 2 维时为 1） |
| calcOffset | 标量 | - | uint32_t | 每行参与计算的起始列偏移（默认 0） |
| calcNum | 标量 | - | uint32_t | 每行参与计算的元素个数（默认 UINT32_MAX，即取 shape1 - calcOffset；上限 `MAX_MULS_CALC_NUM = 16320`，`csrc/kernels/kernel_param.h` 的 `MAX_MULS_CALC_NUM` 宏) |

kernel 侧实际寻址为 `inputGm[process * shape1 + calcOffset]`（`csrc/kernels/muls.h` 的 `muls` 模板函数，关键字 `inputGm[process * shape1 + calcOffset]`，GlobalTensor 偏移视图），即每行只处理 `[calcOffset, calcOffset+calcNum)` 这段连续数据。Python 调用方式（`tests/kernels/test_muls.py` 的 `muls(rt, x, scale, y)` 调用）：`muls(rt, x, scale, y)`（calcOffset/calcNum 走默认值，全量计算）。

## 支持的数据类型

| dtype | 实例化文件 | kernel 符号 |
|-------|-----------|-------------|
| float16_t | `csrc/kernels/muls_float16_t.cpp` | `muls_float16_t` |
| bfloat16_t | `csrc/kernels/muls_bfloat16_t.cpp` | `muls_bfloat16_t` |

仅支持 `__DAV_C220_VEC__`，其余架构导出空实现（`csrc/kernels/muls.h` 的 `MULS_FUNC_DEFINE` 宏 `#else` 空实现分支）。注意：模板里虽然按 `float` 分支保留了 off 布局逻辑，但当前 host 侧（`csrc/op.cpp` 的 `XliteOpMuls`，`EachXDtype` 校验段）与实例化文件都只提供 fp16/bf16。

## 实现原理

### 整体数据流

主循环 `for (process = first; process < shape0; process += GetBlockNum())`（`csrc/kernels/muls.h` 的 `muls` 模板函数，关键字 `for (uint32_t process = first`），行间多 block 并行。每行处理 `calcNum` 个元素（GM 地址带 calcOffset 偏移）：

GM(行切片) --MTE2--> UB(in[curr]) --V: Cast 升精度--> UB(calc) --V: Muls 标量乘--> UB(calc) --V: Cast 舍入--> UB(out[curr]) --MTE3--> GM(行切片)

起始行 `first = (GetBlockIdx() + GetBlockNum() - coreOffset) % GetBlockNum()`：coreOffset 默认 0，用于多处 kernel 协作时错开起始 block（`csrc/kernels/muls.h` 的 `muls` 模板函数，关键字 `first = (GetBlockIdx() + GetBlockNum() - coreOffset)`）。

### UB 内存布局

UB 偏移手工累加分配（`csrc/kernels/muls.h` 的 `muls` 模板函数，关键字 `LocalTensor<Dtype> in1` / `off += len` 的 UB 布局段），`len = ROUND_UP(calcNum * sizeof(Dtype), VECTOR_MAX_BYTESIZE)`（256B 对齐）；各缓冲用 `LocalTensor<T>(TPosition::VECCALC, 偏移, 容量)` 三参构造直接绑址，不引入 TPipe：

| 缓冲区 | 大小 | 用途 |
|--------|------|------|
| in1 / in2 | len（各） | 原始 dtype 输入，双缓冲（ping-pong） |
| calc | ROUND_UP(calcNum*4, 256) | fp32 计算缓冲 |
| out1 / out2 | len（各） | 原始 dtype 输出，双缓冲 |

双缓冲（`in[2]`、`out[2]`，`curr` 在 0/1 之间翻转）使当前行的 MTE3 写回与下一行的 MTE2 搬入可以重叠。

### 向量计算步骤（`csrc/kernels/muls.h` 的 `muls` 模板函数，关键字 `RoundMode::CAST_NONE` / `Muls(calc, calc, scale` / `RoundMode::CAST_RINT` 的 V 计算段）

AscendC Level-2 count API 按精确 `calcNum` 计数（无 repeat 取整）：

1. `Cast(calc, in[curr], RoundMode::CAST_NONE, calcNum)`：输入升精度到 fp32（升精度仅支持 CAST_NONE；dtype 由 LocalTensor 模板参数区分，迁移前 `vconv_f162f32`/`vconv_bf162f32` 的分支不再需要）；
2. `Muls(calc, calc, scale, calcNum)`：fp32 标量乘（scale 为 fp32，因此 fp16 输入不会因半精度标量损失精度；底层与迁移前 `vmuls` 同一条指令）；
3. `Cast(out[curr], calc, RoundMode::CAST_RINT, calcNum)`：round-to-nearest-even 舍回原 dtype（对应迁移前 `vconv_f322f16r`/`vconv_f322bf16r`）。

每步之间 `PipeBarrier<PIPE_V>()` 保证顺序。

### 流水线同步

初始置 4 个 flag（V→MTE2 的 ID0/ID1、MTE3→V 的 ID0/ID1，`csrc/kernels/muls.h` 的 `muls` 模板函数，关键字 `SetFlag<HardEvent::V_MTE2>(EVENT_ID0)` 初始置旗段）。每轮迭代（`csrc/kernels/muls.h` 的 `muls` 模板函数，关键字 `WaitFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr)` 循环体）：

- `WaitFlag<HardEvent::V_MTE2>(ID0+curr)` 等输入缓冲空闲 → 经共享 helper `CopyGmToUbufAligned`（`csrc/kernels/kernel_macro.h`）搬入（按字节数自适应：32B 整倍数走块计数 `DataCopy`，否则字节粒度 `DataCopyPad`）→ `SetFlag<HardEvent::MTE2_V>(ID0)`；
- Cast 升精度完成后 `SetFlag<HardEvent::V_MTE2>(ID0+curr)` 归还输入缓冲；
- `WaitFlag<HardEvent::MTE3_V>(ID0+curr)` 等输出缓冲空闲 → Cast 转回 dtype → `SetFlag<HardEvent::V_MTE3>(ID0)` → `WaitFlag` 后 `CopyUbufToGmAligned` 写回（只写精确字节）→ `SetFlag<HardEvent::MTE3_V>(ID0+curr)` 归还输出缓冲；
- `curr = 1 - curr` 切换 ping-pong。

退出前 `WaitFlag` 收尾（`csrc/kernels/muls.h` 的 `muls` 模板函数，关键字 `WaitFlag<HardEvent::MTE3_V>(EVENT_ID1)` 收尾段）。

### 边界处理

- 搬运经共享 helper `CopyGmToUbufAligned`/`CopyUbufToGmAligned` 按 `actualLen = calcNum * sizeof(Dtype)` 字节自适应（32B 整倍数走块计数 `DataCopy`，否则字节粒度 `DataCopyPad`），支持 calcNum 非 32B 整数倍的场景，写回长度为精确的 `calcNum * sizeof(Dtype)` 字节；
- host 侧校验 `calcOffset < shape1`（越界抛错）；`calcNum` 超出 `shape1 - calcOffset` 时**静默 clamp** 到行尾（不报错）；`calcNum == 0` 或 `> MAX_MULS_CALC_NUM = 16320` 抛错（`csrc/op.cpp` 的 `XliteOpMuls`，关键字 `calcOffset` / `MAX_MULS_CALC_NUM` 校验段）；
- calcNum 上限 16320（迁移前 = 255 repeat × 64 fp32；迁移后 Level-2 count API 无 repeat 上限，该上界由 host 的 `MAX_MULS_CALC_NUM` 与 UB 包络把守），即单行切片需一次性放入 UB 计算缓冲（无行内二次分块）。

### 片上缓冲分配与占用汇总（AIV UB）

`muls`（`csrc/kernels/muls.h` 的 `muls` 模板函数）为纯 AIV 算子，片上缓冲只有 UB：函数体内自偏移 0 手工累加 `off` 排布 5 个槽位，依次为输入乒乓 in1/in2、fp32 计算缓冲 calc、输出乒乓 out1/out2，`len = ROUND_UP(calcNum*sizeof(Dtype), VECTOR_MAX_BYTESIZE=256)`，布局随运行期每行切片 calcNum 缩放。硬件容量基准（910B/dav C220，NpuArch 2201）：UB 192KB（`csrc/kernels/kernel_macro.h` 的 `UB_SIZE`）；无 L1/L0A/L0B/L0C 占用。dtype 记法：Dtype 为 input/output 元素类型，host 仅提供 fp16/bf16（均 2B），占用与 dtype 无关，下表单占用列（模板保留的 float 分支未实例化）。典型配置取上限 calcNum=MAX_MULS_CALC_NUM=16320（`csrc/kernels/kernel_param.h` 的 `MAX_MULS_CALC_NUM`，host 校验上界，即单行切片的最大处理能力；模型路径 DSA indexer 的 nope/权重切片实际远小于此）。

**AIV UB（容量 192KB）**

| 变量 | shape（每份） | dtype | 乒乓个数 | 单份大小 | calcNum=16320 占用（B） |
|---|---|---|---|---|---|
| `in`（in1/in2） | `calcNum` 个 Dtype | Dtype | 2（MTE2↔V，事件 ID0/1） | `len` | 65536 |
| `calc` | `calcNum` 个 float | float | 1（V 内顺序复用） | `ROUND_UP(calcNum*sizeof(float), 256)` | 65280 |
| `out`（out1/out2） | `calcNum` 个 Dtype | Dtype | 2（V↔MTE3，事件 ID0/1） | `len` | 65536 |
| **合计** | | | | | **196352** |

**占用汇总**（vs 硬件容量）：

| 存储级 | 硬件容量 | 占用（B） | 占比 |
|---|---|---|---|
| UB | 192 KB | 196352 | 99.9% |

要点：

- **上限配置把 UB 用到 99.9%**：196352 B 对 192KB 仅余 256 B；`MAX_MULS_CALC_NUM=16320` 在迁移前由 repeat 上限决定（255 repeat × 64 fp32=16320），迁移后由 host 上界与 UB 包络共同把守（Level-2 count API 无 repeat 上限），该点 UB 布局恰好收敛到近满——host 侧 `calcNum > MAX_MULS_CALC_NUM` 抛错（`csrc/op.cpp` 的 `XliteOpMuls`），「单行切片需一次性放入 UB 计算缓冲（无行内二次分块）」即指此约束；
- in/out 各 65536 B、calc 65280 B，近似三等分，布局无冗余；占用随 calcNum 按 256B 粒度线性缩放，模型路径典型 calcNum=64（nopeDim）时合计仅 1280 B；
- fp16/bf16 同为 2B，占用与 dtype 无关；`Dtype=float` 分支的 off 布局逻辑保留但未实例化（host 与实例化文件均只有 fp16/bf16，见上文支持的数据类型）；
- kernel 侧无 assert，容量边界完全由 host 的 16320 上界把守。

## AscendC 迁移说明

muls 内核已从 CCE 内联 API 迁移到 AscendC 官方 API，采用**路线 A（保结构换 API）**，与 `add.h` 同批样板。

### 迁移方式（`csrc/kernels/muls.h`）

保留原函数骨架、UB 五段布局（字节偏移、双缓冲轮转）、手工 set/wait flag 流水编排、`__DAV_C220_VEC__` 守卫与 `MULS_FUNC_DEFINE` 入口宏（导出 stub 签名不变），仅做调用替换：

| 迁移前（CCE） | 迁移后（AscendC） |
|---|---|
| `(__ubuf__ Dtype *)off` 裸指针 | `LocalTensor<Dtype>(TPosition::VECCALC, off, 容量)` 三参构造绑址（不引入 TPipe） |
| `__gm__ Dtype *` 指针算术 | `GlobalTensor` 入口 `SetGlobalBuffer` 一次，`gm[elemOff]` 偏移视图 |
| `CopyGmToUbufAligned` / `CopyUbufToGmAligned` | 直调共享 helper（r11 起张量化新签名，内部 32B 整倍数块计数 `DataCopy` / 否则字节粒度 `DataCopyPad`） |
| `vconv_f162f32` / `vconv_bf162f32` | `Cast(..., RoundMode::CAST_NONE, calcNum)`（dtype 由模板参数区分，分支合并） |
| `vmuls(calc, calc, scale, repeat, ...)` | `Muls(calc, calc, scale, (int32_t)calcNum)`（Level-2 count，底层同一条 vmuls 指令） |
| `vconv_f322f16r` / `vconv_f322bf16r` | `Cast(..., RoundMode::CAST_RINT, calcNum)`（round-to-nearest-even） |
| `set_flag`/`wait_flag`/`pipe_barrier` | `SetFlag`/`WaitFlag<HardEvent::...>`、`PipeBarrier<PIPE_V>()`（逐条平移，事件 ID 与编排不变） |
| `set_mask_norm`/`set_vector_mask`/`set_atomic_none` | `SetAtomicNone()`；mask 入口两行 r11 已恢复（紧跟 `SetAtomicNone()`，与全仓保留文件一致） |
| `block_idx`/`block_num` | `GetBlockIdx()`/`GetBlockNum()`（均为 int64_t，算术语义不变） |

### 行为与 UB 包络

- UB 布局逐字节一致：in1/in2/calc/out1/out2 五段偏移与段长公式不变，段地址恒为 256B 对齐（`len = ROUND_UP(actualLen, 256)`），上限配置 UB 占用仍为 196352 B / 192KB；
- 事件 choreography 逐条平移：4 个初始 flag、`EVENT_ID0 + curr` 双缓冲轮转 ID、MTE2→V 固定 ID0 的 set-wait 对、退出收尾 4 连 wait，顺序与配对全部保持；
- Level-2 count 按精确 `calcNum` 计数：迁移前 repeat 写法会多算到 256B repeat 边界的尾随 lane，但这些 lane 从不写回 GM（写回长度为精确 actualLen 字节），GM 可见结果迁移前后一致；计算用指令（vconv 舍入模式、vmuls）不变，逐位一致。

### 验证结果（NPU 实测，910B3）

- `tests/kernels/test_muls.py`：fp16/bf16 各 2 个基础场景 + 3 组 large-N 多迭代（N=5120，20 seeds）共 **122/122 场景通过，0 失败**，与迁移前基线逐场景一致；
- `tests/kernels/test_indexer_prepare.py`（下游回归，该内核已完成迁移，其 `#include "muls.h"` 组合路径）：**104/104 场景 `All tensors match`，0 mismatch**，与迁移前基线一致。

### 预存在缺陷

无。muls 的 UB 偏移恒 256B 对齐，非 32B 整倍数的 `calcNum` 由 DataCopyPad 字节粒度路径正确处理（与迁移前 `align_b16` 原语一致），迁移过程未发现亦未引入任何对齐缺陷。
