# sigmoid_gate_mul

## 功能概述

门控注意力输出融合算子：`out = attn * sigmoid(gate) [+ add]`。gate 支持两种形态：逐元素（gate 与 attn 同形）或按行广播（gate 每行只有一个标量，`gateDim == 1`，此时先算出每行的 sigmoid 标量再对整行 attn 做标量乘）。fp16/bf16 均升精度到 fp32 计算后舍回原 dtype。`add` 为可选融合加数（MoE 共享专家尾部的 routed 输出残差，`csrc/model.cpp` 的 `XModel::ForwardMoE`，关键字 `Fused tail`）：与门控乘法在同一 pass 内以 fp32 求和，省去一次独立 elementwise add 的 kernel 发射与中间结果 GM 往返；传 `nullptr`（Python 传 `None`/缺省）禁用。add 以 Dtype 载入，故要求 `!attnFp32`（kernel 内 `assert(!(add != nullptr && attnFp32))`），`silu_gate_mul` 入口恒传 `nullptr`。

## 输入输出参数

| 参数 | 方向 | Shape | Dtype | 说明 |
|------|------|-------|-------|------|
| attn | 输入 | [numTokens, dim] | float16 / bfloat16 | 注意力输出 |
| gate | 输入 | [numTokens, dim] 或 [numTokens, 1] | 同 attn | 门控值；最后一维为 1 时按行广播 |
| out | 输出 | [numTokens, dim] | 同 attn | 结果，可与 attn 为同一 tensor（原地更新，`csrc/model.cpp` 的 `XModel::ForwardAttnMHA` 使用 in-place 路径） |
| add | 输入（可选） | [numTokens, dim] | 同 attn | 融合加数，与 attn 同形同 dtype；host 侧传 `add->ptr`，`nullptr` 禁用（`csrc/op.cpp` 的 `XliteOpSigmoidGateMul`，关键字 `add must be 2D`） |
| numTokens | 标量 | - | uint32_t | token 数（行数），host 侧传 `attn.shape[0]` |
| dim | 标量 | - | uint32_t | 每行元素数，host 侧传 `attn.shape[1]` |
| gateDim | 标量 | - | uint32_t | gate 的最后一维大小（1 或 dim），host 侧传 `gate.shape[1]`（`csrc/op.cpp` 的 `XliteOpSigmoidGateMul`，关键字 `gate.shape[1]`） |

Python 调用方式（`tests/kernels/test_sigmoid_gate_mul.py` 的 `test_sigmoid_gate_mul`，关键字 `sigmoid_gate_mul(rt, attn, gate, out, add)`）：`sigmoid_gate_mul(rt, attn, gate, out, add=None)`。host 侧校验三者必须为 2D、行数一致、gate 最后一维为 1 或等于 dim（`csrc/op.cpp` 的 `XliteOpSigmoidGateMul`，关键字 `gate last dim must be 1`）；`add` 给定时必须为 2D 且与 attn 同形同 dtype。

## 支持的数据类型

| dtype | 实例化文件 | kernel 符号 |
|-------|-----------|-------------|
| float16_t | `csrc/kernels/sigmoid_gate_mul_float16_t.cpp` | `sigmoid_gate_mul_float16_t` |
| bfloat16_t | `csrc/kernels/sigmoid_gate_mul_bfloat16_t.cpp` | `sigmoid_gate_mul_bfloat16_t` |

仅支持 `__DAV_C220_VEC__` 与 `__DAV_C310_VEC__`（`#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)` 双架构守卫），其余架构导出空桩（`csrc/kernels/sigmoid_gate_mul.h` 的 `#else` 分支 `SIGMOID_GATE_MUL_FUNC_DEFINE`，以及单独 `#if !defined(__DAV_C220_VEC__) && !defined(__DAV_C310_VEC__)` 块的 `SILU_GATE_MUL_FUNC_DEFINE` 空桩）。

## 实现原理

### 整体数据流

入口按 `siluGate && dim <= tile` 二分（`csrc/kernels/sigmoid_gate_mul.h` 的 `sigmoid_gate_mul` 函数体，关键字 `flat [numTokens, dim] elementwise stream`）：

- **flat-stream 分块快路径**（仅 `silu_gate_mul` 入口可达，dim ≤ tile）：把 `[numTokens, dim]` 元素流按 tile 折行打包，一次 tile 级搬算写回覆盖多行——`chunkTokens = tile / dim`（整除），每 chunk 覆盖 `chunkElems = chunkTokens * dim` 个元素（整行数），chunk 总数 `DIV_ROUND_UP(numTokens, chunkTokens)`，各 block 从 `chunk = block_idx` 起步按 `block_num` 步进认领，`tokenOff = chunk * chunkElems` 直接作为平坦元素偏移，尾 chunk 收剩余元素。小 dim 下逐行单 tile 的标量与流水开销占主导，折行后按 chunk 摊薄。
- **逐行路径**（sigmoid 入口恒走此路径；silu 入口 dim > tile 时回退）：外层按行（token）跨 block 并行：`for (token = block_idx; token < numTokens; token += uint32_t(block_num))`；内层按列 tile 分块：`for (col = 0; col < dim; col += tile)`，`calcNum = min(dim - col, tile)`。广播模式（gateDim == 1）在每行开头先单独搬运该行单个 gate 元素、算出标量 sigmoid。

tile 上限是架构分支常量（`csrc/kernels/kernel_param.h` 的 `SILU_GATE_MUL_MAX_TILE`）：非 3510 为 2048、3510 为 4096（宏注释注明实测 950PR 4096 比 2048 快 2-5%）；host 侧 `SiluGateMulTileCap` 按 `hw.ubSize`（196608 vs 253952）镜像同一判定。tile 为固定值，不再随 dim 缩小或对齐——UB 布局按上限预留，实际搬运与写回按 `calcNum` 精确字节。

每个 tile/chunk 的数据流（`add` 给定时多一条 addend 搬运与求和，仅逐行路径；快路径无 add、gate 恒整 chunk 搬运）：

GM(attn tile) --MTE2--> UB(attnIn[curr]) --V: Cast--> UB(attnF[curr]) \
GM(gate tile) --MTE2--> UB(gateIn[curr]) --V: Cast--> UB(gateF[curr]) \
GM(add tile) --MTE2--> UB(addBuf[curr]) --V: Cast--> UB(addF[curr]) \
--V: sigmoid/silu(gate) + Mul (+ Add)--> UB(attnF[curr]) --V: Cast 舍入--> UB(outBuf[curr]) --MTE3--> GM(out tile)

### UB 内存布局

按 `off` 字节累进分配（`csrc/kernels/sigmoid_gate_mul.h` 的 `sigmoid_gate_mul` 函数体 UB 偏移分配段，关键字 `attnIn0`/`gateIn0`/`addBuf0`）：两个主 ping-pong 槽（slot0/slot1）各按顺序分配 5 段 `attnIn|gateIn|attnF|gateF|out`，随后是融合加数的两套槽 `addBuf0|addF0|addBuf1|addF1`，尾部接全局共享的 `rawGate` 与 `ones`；各段按 `UB_BUF_ALIGN_SIZE=32` 对齐累进：

| 缓冲区（每槽） | 大小 | 用途 |
|--------|------|------|
| attnIn | ROUND_UP(tile*2B, 32)（attnFp32 时 ROUND_UP(tile*4B, 32)） | attn 原始 dtype（attnFp32 路径按 float 直读，同址另绑 float 视图） |
| gateIn | ROUND_UP(tile*2B, 32) | gate 原始 dtype |
| attnF | ROUND_UP(tile*4B, 32) | attn 的 fp32 |
| gateF | 同上 | gate 的 fp32（广播模式下存单元素） |
| out | ROUND_UP(tile*2B, 32) | 输出 dtype |
| addBuf | 同 gateIn | 融合加数原始 dtype（无条件预留，`add == nullptr` 时闲置） |
| addF | 同 attnF | 融合加数的 fp32（同上） |
| rawGate（共享） | ROUND_UP(tile*4B, 32) | fp32 中间量：sigmoid/silu 公共分母 `1 + exp(-gate)`（全路径使用） |
| ones（共享） | ROUND_UP(tile*4B, 32) | 常量 1.0，sigmoid Div 的分子（silu Div 直接 gate/分母，不用 ones） |

`ones` 在循环前用 `Duplicate(ones, float(1), tile)` 一次性填充（`csrc/kernels/sigmoid_gate_mul.h` 的 `sigmoid_gate_mul` 函数体，关键字 `Duplicate(ones`）。tile 上限（2048/4096 按架构）正是按「两套 ping-pong 槽 + 融合加数槽 + 共享区」放得进 UB 反推的（见下文占用汇总）。

### 计算步骤

sigmoid 用 `1 / (1 + exp(-x))` 分解、silu 用 `x / (1 + exp(-x))` 分解（`csrc/kernels/sigmoid_gate_mul.h` 的 `sigmoid_gate_mul` 函数体，关键字 `sigmoid(gate) = 1 / (1 + exp(-gate))` 与 `silu(gate) = gate / (1 + exp(-gate))`）；两式分母 `1 + exp(-gate)` 统一落在共享 `rawGate`，`gateF` 保持原始 gate 值直至 Div 覆盖：

逐元素模式（gateDim == dim，逐行路径；各步均为 Level-0 `isSetMask=false` 形态，读入口 pin 的全 1 掩码窗口，repeat 实参加 repeat 包络，`repeat = DIV_ROUND_UP(calcNum, calcPad)`，lane 包络 = `repeat * calcPad` 与原 count 形态一致）：

1. `Cast(attnF[curr], attnIn[curr], RoundMode::CAST_NONE, ...)` / `Cast(gateF[curr], gateIn[curr], RoundMode::CAST_NONE, ...)`：attn、gate 分别升精度（dtype 由 LocalTensor 模板参数携带，升精度 RoundMode 恒为 CAST_NONE）；
2. `Muls(rawGate, gateF[curr], -1.0, ...)` → `Exp(rawGate)` → `Adds(rawGate, 1.0, ...)`：得 1 + e^-gate 存入 rawGate；
3. `Div(gateF[curr], ones, rawGate, ...)`：得 sigmoid(gate) = 1 / (1 + e^-gate)；
4. `Mul(attnF[curr], attnF[curr], gateF[curr], ...)`：attn * sigmoid(gate)；
5. （`add` 给定时）`Add(attnF[curr], attnF[curr], addF[curr], ...)`：与融合加数求和（关键字 `Add(attnF[curr], attnF[curr], addF[curr]`）；
6. `Cast(outBuf[curr], attnF[curr], RoundMode::CAST_RINT, ...)`：舍回原 dtype。

silu 模式（`siluGate=true`，flat-stream 快路径与逐行路径共用同一指令链，关键字 `silu(gate) = gate / (1 + exp(-gate))`）：

1. gate 侧 `Cast(gateF[curr], gateIn[curr], CAST_NONE, ...)` 升精度；attn 侧 `attnFp32=true` 不做 Cast，代以 `Adds(attnF[curr], attnInF[curr], 0.0f, ...)` 的 fp32 原样搬运（保留 -0.0→+0.0 的加零语义）；
2. `Muls(rawGate, gateF[curr], -1.0, ...)` → `Exp` → `Adds(1.0)`：1 + e^-gate 存入 rawGate；
3. `Div(gateF[curr], gateF[curr], rawGate, ...)`：silu(gate) = gate / (1 + e^-gate)（= gate·sigmoid(gate)，比「算出 sigmoid 再乘回原 gate」少一次 Mul）；
4. `Mul(attnF[curr], attnF[curr], gateF[curr], ...)`：normed * silu(gate) → `Cast` 舍回。

广播模式（`broadcast = (gateDim == 1 && !siluGate)`，仅逐行路径，`csrc/kernels/sigmoid_gate_mul.h` 的 `sigmoid_gate_mul` 函数体，关键字 `const bool broadcast` 与 `if (broadcast)`）：每行只搬 1 个 gate 元素，用单 repeat（repeat=1，64 个 lane，仅 lane 0 有效）的 Level-0 `Cast`→`Muls`/`Exp`/`Adds`（分母链进 rawGate）→`Div(gateF[curr], ones, rawGate)` 链（读入口 pin 的全窗）算出 sigmoid 标量，再通过 Scalar 流水（`SetFlag`/`WaitFlag<HardEvent::V_S>(EVENT_ID2)` 与 `S_V` 回握）把 `gateF[curr]` 首元素直接对 `__ubuf__ float*` 裸解引用（`sig = *gateF[curr]`，绕开 `GetValue` 的 `__inout_pipe__(S)` 隐式按读管道处理）读入标量变量 `sig`；随后每 tile 只需对 attnF 做 `Muls(attnF[curr], attnF[curr], sig, ...)` 标量乘（`csrc/kernels/sigmoid_gate_mul.h` 的 `sigmoid_gate_mul` 函数体，关键字 `Muls(attnF[curr], attnF[curr], sig`），省去整行 gate 的搬运与逐元素 sigmoid。

各模式下 gate 激活与 attn 乘法全程保持 FP32，sigmoid/silu 结果不做中间 dtype 舍入（区别于 native MHA 在 gate dtype 域求 sigmoid 的数值路径，是有意的精度选择）。

### 流水线同步

初始 4 个 flag：V→MTE2 的 ID0/ID1（两个输入槽空闲）、MTE3→V 的 ID0/ID1（两个输出槽空闲）（`csrc/kernels/sigmoid_gate_mul.h` 的 `sigmoid_gate_mul` 函数体，关键字 `SetFlag<HardEvent::V_MTE2>(EVENT_ID0)`）。每 tile（flat-stream 快路径为每 chunk）迭代：

- `WaitFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr)` 等输入槽空闲 → `CopyGmToUbufAligned` 搬 attn（广播模式的单个 gate 元素已在每行开头单独搬运，非广播模式再搬 gate tile——快路径无广播分支，gate tile 恒整 chunk 搬运；`add` 给定时再搬 add tile，各路搬运共用同一对 V_MTE2/MTE2_V 事件）→ `SetFlag<HardEvent::MTE2_V>(EVENT_ID0)` → `WaitFlag` 同步后进入 V 计算；
- Cast 升精度完成后 `SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr)` 归还输入槽；
- 计算完成 → `WaitFlag<HardEvent::MTE3_V>(EVENT_ID0 + curr)` 等输出槽空闲 → `Cast` 舍回 dtype → `SetFlag<HardEvent::V_MTE3>(EVENT_ID0)` → `WaitFlag` 后 `CopyUbufToGmAligned` 写回 → `SetFlag<HardEvent::MTE3_V>(EVENT_ID0 + curr)` 归还输出槽；
- `curr = 1 - curr` 切换 ping-pong，当前 tile 的 MTE3 写回与下一 tile 的 MTE2 搬入重叠。

退出前 `WaitFlag` 收尾（`csrc/kernels/sigmoid_gate_mul.h` 的 `sigmoid_gate_mul` 函数体末尾，关键字 `WaitFlag<HardEvent::MTE3_V>(EVENT_ID1)`）。

### 边界处理

- tile 恒为编译期上限 `SILU_GATE_MUL_MAX_TILE`（2048/4096 按架构），不随 dim 缩小或向下对齐（UB 按上限预留，dim < tile 时单 tile、`calcNum = dim`，实际搬运按精确字节）；
- 逐行路径行内尾 tile：`calcNum = min(dim - col, tile)`，搬运与写回均用精确字节数 `calcNum * sizeof(Dtype)`，`CopyGmToUbufAligned`/`CopyUbufToGmAligned` 对 32B 整倍数走块计数 `DataCopy`、其余走字节粒度 `DataCopyPad`（pad 原语按元素宽度选择）；
- 快路径尾 chunk：`calcNum = flatTotal - tokenOff`（中间 chunk 恒为 `chunkElems`）；`chunkTokens = tile / dim` 整除保证 chunk 边界与行边界重合、GM 访问恒为整行连续；尾 chunk 元素数可不足 64，repeat 包络照常覆盖；
- repeat 数按 `DIV_ROUND_UP(calcNum, 64)` 计算，UB 中 padding 数据不参与写回。

### 片上缓冲分配与占用汇总

`sigmoid_gate_mul`(`csrc/kernels/sigmoid_gate_mul.h` 的 `sigmoid_gate_mul`)把 UB 排成「两个主乒乓槽 + 融合加数槽 + 共享尾区」:两槽各五段 `attnIn|gateIn|attnF|gateF|out` 按 `UB_BUF_ALIGN_SIZE=32` 对齐累进,槽后接 `addBuf0|addF0|addBuf1|addF1`,尾部共享 `rawGate` 与 `ones`;`tile = SILU_GATE_MUL_MAX_TILE` 固定(非 3510 为 2048、3510 为 4096,见上文),占用与行宽、行数均无关。硬件容量基准(910B/dav C220):UB 192KB(`csrc/kernels/kernel_param.h` 的 `UB_SIZE=196608`,C220 侧;3510/C310 侧同宏取 `UB_SIZE=253952` 即 248KB);本算子为纯 AIV 向量算子,不使用 L1/L0A/L0B/L0C。dtype 记法:模板实参 `Dtype` 为 attn/gate/out 元素类型,fp16/bf16 两个实例均为 2B、占用不分列;片内计算全程 fp32。典型配置取 dim=4096(Qwen3.5-MoE 注意力输出门控,16 头×headDim 256,`tests/models/qwen3_5_moe.py`),C220 下 tile=2048;`silu_gate_mul` 入口(见下文)以 attnFp32=true 启动同一模板,`attnIn` 槽改按 fp32 尺寸分配,两列同取该配置。`addBuf`/`addF` 槽无条件预留(`add == nullptr` 时闲置,仅占地址空间,无额外初始化开销),两入口占用一致;flat-stream 分块快路径只是把多行折进同一 tile,不改变每份缓冲大小。

**UB(预算 `UB_SIZE=192KB`;tile=2048,两 dtype 实例占用相同)**

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | sigmoid 入口占用(B) | silu_gate 入口占用(B) |
|---|---|---|---|---|---|---|
| `attnIn` | `(tile,)` | Dtype(silu_gate 入口为 float) | 2(事件0/1) | `ROUND_UP(tile*4,32)`(attnFp32)/ `ROUND_UP(tile*2,32)` | 8192 | 16384 |
| `gateIn` | `(tile,)` | Dtype | 2(事件0/1) | `ROUND_UP(tile*2,32)` | 8192 | 8192 |
| `attnF` | `(tile,)` | float | 2(事件0/1) | `ROUND_UP(tile*4,32)` | 16384 | 16384 |
| `gateF` | `(tile,)` | float | 2(事件0/1) | 同上 | 16384 | 16384 |
| `outBuf`(`out0`/`out1`) | `(tile,)` | Dtype | 2(事件0/1) | `ROUND_UP(tile*2,32)` | 8192 | 8192 |
| `addBuf` | `(tile,)` | Dtype | 2(事件0/1) | 同 `gateIn` | 8192 | 8192 |
| `addF` | `(tile,)` | float | 2(事件0/1) | 同 `attnF` | 16384 | 16384 |
| `rawGate` | `(tile,)` | float | 1(共享,sigmoid/silu 公共分母 1+exp(-gate),全路径使用) | 同 `attnF` | 8192 | 8192 |
| `ones` | `(tile,)` | float | 1(共享,常量 1.0,sigmoid Div 分子) | 同上 | 8192 | 8192 |
| **合计** | | | | | **98304** | **106496** |

**占用汇总**(各表占用列之和 vs 硬件容量;字节数):

| 存储级 | 硬件容量 | sigmoid 入口 | 占比 | silu_gate 入口 | 占比 |
|---|---|---|---|---|---|
| UB(非 3510,tile=2048) | 192 KB | 98304 B | 50.0% | 106496 B | 54.2% |
| UB(3510,tile=4096) | 248 KB | 196608 B | 77.4% | 212992 B | 83.9% |

要点:

- **tile 上限是架构分支,host 侧镜像**:设备侧 `SILU_GATE_MUL_MAX_TILE`(非 3510=2048、3510=4096,宏注释注明实测 950PR 4096 比 2048 快 2-5%),host 侧 `SiluGateMulTileCap` 按 `hw.ubSize`(196608 vs 253952)镜像同一判定,`SiluGateMulGridRows` 再按 `tile/dim` 折行镜像出快路径 grid 行数(`csrc/op.cpp` 的 `XliteOpSiluGateMul`)。UB 占用与 tile 成线性:sigmoid 入口 48B/tile 元素、silu_gate 入口 52B/tile 元素——tile=2048 时 sigmoid 入口恰为 C220 UB 的一半,tile=4096 时 sigmoid 入口 196608 B 恰等于 C220 全容量。host 侧(`csrc/op.cpp` 的 `XliteOpSigmoidGateMul`/`XliteOpSiluGateMul`)不校验 dim,更大的行宽由逐行路径内层 tile 循环按上限分块消化,占用不再增长——tile cap 宏即容量来源,无 kernel 断言。
- **fp32 计算缓冲是大头**:`attnF`/`gateF`/`addF`/`rawGate`/`ones` 五类 fp32 槽共 65536 B(tile=2048),sigmoid 入口下占 2/3;Dtype 原始槽(`attnIn`/`gateIn`/`outBuf`/`addBuf`)合计 32768 B——全程 fp32 计算的精度选择决定了占用结构。
- 广播模式(gateDim==1)不改变布局:`gateF` 槽恒按 tile 预留(只写首元素),逐元素与广播两模式占用一致;`silu_gate_mul` 入口仅 `attnIn` 槽翻倍为 fp32 尺寸(+8192 B,tile=2048),其余槽位不变;flat-stream 分块快路径复用同一布局,不新增缓冲。

## SiLU gate 入口

`silu_gate_mul(rt=..., normed=..., gate=..., out=...)` 计算 `out = normed * silu(gate)`。
三个张量为连续同形 `[T,D]`，normed 为 FP32，gate/out 为 BF16 或 FP16（host 校验见 `csrc/op.cpp` 的 `XliteOpSiluGateMul`，关键字 `GDN output gate`）。
FP32 norm 保留到 gate 乘法后再舍入，不支持 sigmoid 入口的单列广播。
silu 与 sigmoid 共用同一 fp32 指令链，按 `gate / (1 + exp(-gate))` 实现。
dim 不超过 tile 上限时走 flat-stream 分块快路径：`chunkTokens = tile/dim` 把多行折进同一 tile，每 chunk 覆盖 `chunkElems = chunkTokens*dim` 个元素，grid 行数 = `DIV_ROUND_UP(numTokens, chunkTokens)`（host 侧 `csrc/kernels/kernel_param.h` 的 `SiluGateMulGridRows` 按 `rt.hw.ubSize` 镜像同一折行）；dim 超过 tile 上限时回退逐行路径、行内按 tile 分块。
实现复用本 header，实例为 `silu_gate_mul_{bfloat16_t,float16_t}.cpp`。
该入口不改变 `sigmoid_gate_mul` 的数学语义。测试见 `tests/kernels/test_silu_gate_mul.py`。

## AscendC 迁移说明(路线 A,保结构换 API)

`csrc/kernels/sigmoid_gate_mul.h` 的通用模板已从 CCE 内联接口迁移到 AscendC 官方 API:
`SIGMOID_GATE_MUL_FUNC_DEFINE` 与 `SILU_GATE_MUL_FUNC_DEFINE` 两个入口共用该模板,一并迁移
(`#else` 空桩与两个入口宏/内核签名均不变;守卫初始为 `__DAV_C220_VEC__`,后续统一扩展为
`__DAV_C220_VEC__ || __DAV_C310_VEC__` 双架构)。保留原函数骨架、
`off` 累进的 UB 字节偏移布局、`set_flag`/`wait_flag` 手工流水编排(含广播模式的
V_S/S_V 标量握手),只逐条替换 CCE 调用(迁移后新增的 flat-stream 分块快路径与
tile cap 架构分支属后续性能演进,见上文实现原理)。
本算子特有的处理:

| 迁移点 | AscendC 处理 |
|---|---|
| 裸 `__ubuf__` 指针(运行时 `off` 累进的字节偏移) | 迁移期改用 `LocalTensor(TPosition::VECCALC, 字节偏移, 元素容量)` 三参构造,槽布局逐字节一致;现已回归裸 `__ubuf__` 指针,在使用点经 `UbView` 绑定视图(位置编译期常量);`attnFp32` 路径把 attnIn 槽当 float 用,故该地址按 Dtype/float 各持一个指针(同址双 dtype 视图) |
| `__gm__` 裸指针算术 | 迁移期改用 `GlobalTensor<Dtype>` 一次 `SetGlobalBuffer`(attn 同基址另绑 `GlobalTensor<float>`);现已回归裸 `__gm__` 参数指针,线性寻址 `GmView(attn + tokenOff)`(逐行路径 `tokenOff = token*dim + col`,分块快路径 `tokenOff = chunk*chunkElems`;attnFp32 时 `GmView((__gm__ float *)attn + tokenOff)`);`add` 可能为空,只在 `add != nullptr` 分支被索引 |
| `CopyGmToUbufAligned`/`CopyUbufToGmAligned`(kernel_macro.h 共享 helper) | 直调共享 helper(r11 起张量化新签名,内部:字节数 32B 整倍数走块计数 `DataCopy`,否则字节粒度 `DataCopyPad`)。fp16/bf16 字节数恒为偶数,`DataCopyPad` 的 pad 原语按元素宽度落 b16/b32;广播 gate 的 2/4 字节单元素拷贝同样走 helper 字节支路 |
| `vconv_f162f32`/`vconv_bf162f32` 与 `vconv_f322f16r`/`vconv_f322bf16r` 的 dtype 分支 | 各自收敛为单条 `Cast`:升精度两 dtype 同为 `CAST_NONE`(升精度仅支持 NONE),降精度 `r` 后缀两 dtype 同为 `CAST_RINT`,LocalTensor 模板参数携带 dtype(muls 轮收敛判据:两 dtype 舍入模式相同才可收敛);现为 Level-0 `isSetMask=false` 形态(`fullMask` + repeat) |
| `vmuls/vadds/vexp/vdiv/vmul/vadd` | `Muls/Adds/Exp/Div/Mul/Add`(Level-0 `isSetMask=false`,`fullMask` + repeat,读入口 pin 的全窗),底层同一裸指令;`vadds(attnF, attnIn, 0.0)` 的 fp32 原样搬运原样保留为 `Adds(..., 0.0f)`(不改成 DataCopy,保持 -0.0→+0.0 的加零语义) |
| `vector_dup(ones, 1.0, DIV_ROUND_UP(tile, calcPad), ...)` | `Duplicate(ones, 1.0f, tile)`:原 repeat×每 repeat 64 lane = tile(tile 为 calcPad 整倍数),lane 覆盖一致 |
| `set_flag/wait_flag(PIPE_A, PIPE_B, id)` | `SetFlag/WaitFlag<HardEvent::A_B>(id)`,V_MTE2/MTE2_V/MTE3_V/V_MTE3/V_S/S_V 六个方向与 EVENT_ID0+curr 动态 ID 逐条平移 |
| 广播模式标量读 `sig = gateF[curr][0]` | 迁移期为 `*(reinterpret_cast<__ubuf__ float *>(gateF[curr].GetPhyAddr()))` 裸解引用;现随裸指针回归直接写 `sig = *gateF[curr]`(绕开 `GetValue` 的 `__inout_pipe__(S)` 隐式按读管道处理;读序由前置 V_S 事件对保证),V_S/S_V 事件编排不变 |
| `pipe_barrier(PIPE_V)`/`set_atomic_none()` | `PipeBarrier<PIPE_V>()`/`SetAtomicNone()` |
| `set_mask_norm`/`set_vector_mask(-1,-1)` | 入口两行 r11 已恢复(紧跟 `SetAtomicNone()`,legacy 内建形式)并升级为全窗 pin:全部向量计算为 Level-0 `isSetMask=false`,读该 pin 的全 1 寄存器值,不再逐调用自发射掩码(`ones` 的 `Duplicate` 仍为 count 形态) |
| `block_idx`/`block_num` | `block_idx`/`block_num`(迁移期短暂改用 `GetBlockIdx()`/`GetBlockNum()`,现按 CANN 重命名回归原生全局量,均为 int64_t) |

**包络计数**:原实现的向量指令均为 repeat 形态+全掩码,每条处理 `repeat × calcPad(=64)` 个
lane(≥ 精确 calcNum);Level-0 `isSetMask=false` 调用的 repeat 实参统一取同一包络(repeat 次
× calcPad lane,广播链单 repeat),逐位复刻 lane 覆盖。本算子 GM 写回为字节精确
(`CopyUbufToGmAligned` 的 actualLen),包络处理的尾部 lane 本就不会漏到 GM——取包络是保守
的逐位一致选择(与同族 silu_and_mul 轮一致)。

**预存在行为(迁移保持原样,未顺手修)**:

- 广播模式的 sigmoid 链以单 repeat 处理 64 个 lane,仅 lane 0 有效:gateIn 只搬了 1 个
  元素,其余 63 个 lane 读陈旧 UB 数据参与运算后丢弃(仅 `sig` 取 lane 0);包络计数保持
  该行为。
- `attnFp32`(silu_gate_mul 入口)的 4B 非对齐搬运:原 helper 走 b16 原语,DataCopyPad 对
  4B 类型编译期落 b32 原语——同字节不同原语(第 6 轮 int32 实证逐位一致),32B 整倍数时
  两者都走块计数拷贝。
- `assert(!(add != nullptr && attnFp32))` 原样保留;`addBuf`/`addF` 槽在 `add == nullptr`
  时无条件预留(见上文占用表),布局不变。
- 尾 tile 的 repeat 包络会处理到槽内陈旧的尾部 lane(不写回 GM),行为与迁移前一致。

**验证（迁移时点）**:`tests/kernels/test_sigmoid_gate_mul.py` 112 场景(7 组 shape × fp16/bf16 × out/inplace ×
逐元素/广播/融合加/广播+融合加)与 `tests/kernels/test_silu_gate_mul.py`(10 例 SiLU-gate + 20 例
MHA sigmoid 回归 + 4 例 rmsnorm→silu_gate 端到端)迁移前后逐场景 PASS 一致;另以固定 seed
对 CCE 基线与 AscendC 迁移后内核做 122 例输出 md5 对拍(sigmoid 入口 2 dtype × 7 shape ×
广播/逐元素 × 融合加/无 × out/inplace = 112 例 + silu 入口 2 dtype × 5 shape = 10 例),
全部**逐位一致**。
