# muls

## 功能概述

二维矩阵逐元素乘以标量：`output = input * scale`，可用于权重/激活缩放等场景。fp16/bf16 输入升精度到 float32 完成乘法后舍回原 dtype。host 侧还支持只计算每行 `[calcOffset, calcOffset + calcNum)` 区间的列（如 DSA indexer Q 的 nope 区缩放，`csrc/model.cpp` 的 `XliteOpMuls` 调用传 `calcOffset=0`、`calcNum=nopeDim`）；32B 粒度对齐的行区域内核会走 2D-burst 分块快路径，把多行打包进同一任务（见实现原理）。

## 输入输出参数

| 参数 | 方向 | Shape | Dtype | 说明 |
|------|------|-------|-------|------|
| input | 输入 | [shape0, shape1] | float16 / bfloat16 | 输入矩阵；shape0 为行数（block 切分维度），shape1 为列数（一维 tensor 时按 shape1=1 处理，`csrc/op.cpp` 的 `XliteOpMuls`） |
| scale | 标量 | - | float | 乘法系数（kernel 端为 fp32） |
| output | 输出 | [shape0, shape1] | 同 input | 结果，可与 input 为同一 tensor |
| shape0 | 标量 | - | uint32_t | 行数，host 侧传 `input.shape[0]` |
| shape1 | 标量 | - | uint32_t | 列数，host 侧传 `input.shape[1]`（不足 2 维时为 1） |
| calcOffset | 标量 | - | uint32_t | 每行参与计算的起始列偏移（默认 0） |
| calcNum | 标量 | - | uint32_t | 每行参与计算的元素个数（默认 UINT32_MAX，即取 shape1 - calcOffset；上限 `MAX_MULS_CALC_NUM = 16320`，即 255×64 的 uint8 repeat 回绕上限、架构无关，`csrc/kernels/kernel_param.h` 的 `MAX_MULS_CALC_NUM` 宏) |

kernel 侧实际寻址为 `GmView(input + baseRow * shape1 + calcOffset)`（`csrc/kernels/muls.h` 的 `muls` 模板函数；分块快路径时 `baseRow = chunk * rowsPerChunk`，回退形态 `rowsPerChunk = 1` 即逐行，`__gm__` 裸指针在调用处经 `csrc/kernels/kernel_macro.h` 的 `GmView` 构造视图），即每行只处理 `[calcOffset, calcOffset+calcNum)` 这段连续数据。Python 调用方式（`tests/kernels/test_muls.py` 的 `muls(rt, x, scale, y)` 调用）：`muls(rt, x, scale, y)`（calcOffset/calcNum 走默认值，全量计算）。

## 支持的数据类型

| dtype | 实例化文件 | kernel 符号 |
|-------|-----------|-------------|
| float16_t | `csrc/kernels/muls_float16_t.cpp` | `muls_float16_t` |
| bfloat16_t | `csrc/kernels/muls_bfloat16_t.cpp` | `muls_bfloat16_t` |

支持 `__DAV_C220_VEC__` 与 `__DAV_C310_VEC__` 两个向量核通道（`csrc/kernels/muls.h` 的编译守卫，C220 与 C310/A5 均有实现），其余架构导出空实现（`MULS_FUNC_DEFINE` 宏 `#else` 空实现分支）。注意：模板里虽然按 `float` 分支保留了 off 布局逻辑，但当前 host 侧（`csrc/op.cpp` 的 `XliteOpMuls`，`EachXDtype` 校验段）与实例化文件都只提供 fp16/bf16。

## 实现原理

### 整体数据流

任务粒度按对齐性二分：`MULS_CHUNK_ELIGIBLE`（`csrc/kernels/kernel_param.h` 的表达式宏，host 与 device 镜像共用同一宏）判定通过时走 **2D-burst 分块快路径**——`rowsPerChunk = MULS_ROWS_PER_CHUNK(calcNum) = DIV_ROUND_UP(MULS_CHUNK_ELEMS, calcNum)`（`MULS_CHUNK_ELEMS = MAX_MULS_CALC_NUM/2 = 8160`）行打包为一个 chunk 任务，一次 strided `DataCopy` 搬完整个 chunk、摊薄逐行标量协议开销；任一条件不满足则回退逐行任务（`rowsPerChunk = 1`）。chunk 总数 `chunks = DIV_ROUND_UP(shape0, rowsPerChunk)`，主循环 `for (chunk = first; chunk < chunks; chunk += block_num)`（`csrc/kernels/muls.h` 的 `muls` 模板函数，关键字 `for (uint64_t chunk = first`），chunk 间多 block 并行；每个 chunk 处理 `rows = MIN(rowsPerChunk, shape0 - baseRow)` 行、`elems = rows * calcNum` 个元素（尾部 chunk 收缩），GM 基址 `input + baseRow * shape1 + calcOffset`。

host 侧任务数与 kernel 打包一致：`tasks = MULS_CHUNK_ELIGIBLE(...) ? DIV_ROUND_UP(shape0, MULS_ROWS_PER_CHUNK(calcNum)) : shape0`，再 `PickMinBlockNum(rt.aivNum, tasks)`（`csrc/op.cpp` 的 `XliteOpMuls`；`csrc/auto_tuner.cpp` 的 `PickMinBlockNum` 取任务数与可用 AIV 数的较小值）。kernel 链相位接力：退出时 `*nextCoreOffset = (coreOffset + chunks) % block_num`，按 chunk 数而非行数记相位（`csrc/kernels/indexer_prepare.h` 的 `indexer_prepare` 组合链在 `norm_ropex_cache_muls` → `rope_complex_and_cache` 间使用）。

每个任务的数据流（GM 地址带 calcOffset 偏移；chunked 时整 chunk 一次搬运，回退时逐行连续搬运）：

GM(rows×calcNum 行切片) --MTE2: chunked 走 2D-burst DataCopy / 回退走 CopyGmToUbufAligned--> UB(in[curr]) --V: Cast 升精度--> UB(calc) --V: Muls 标量乘--> UB(calc) --V: Cast 舍入--> UB(out[curr]) --MTE3: chunked 走 2D-burst DataCopy / 回退走 CopyUbufToGmAligned--> GM(行切片)

起始 chunk `first = (block_idx + block_num - coreOffset) % block_num`：coreOffset 默认 0，用于多处 kernel 协作时错开起始 block（`csrc/kernels/muls.h` 的 `muls` 模板函数，关键字 `first = (block_idx + block_num - coreOffset)`）。

### UB 内存布局

UB 偏移手工累加分配（`csrc/kernels/muls.h` 的 `muls` 模板函数，关键字 `__ubuf__ Dtype *in1` / `off += len` 的 UB 布局段），段长按 chunk 包络 `chunkElems = rowsPerChunk * calcNum` 计算：`len = ROUND_UP(chunkElems * sizeof(Dtype), VECTOR_MAX_BYTESIZE)`（256B 对齐；尾部 chunk 与回退形态实际搬运行数更少，只减不增）；五个 UB 段保持裸 `__ubuf__` 指针、按字节偏移定位，GM 操作数保留 `__gm__` 参数指针，各使用点经 `csrc/kernels/kernel_macro.h` 的 `UbView`/`GmView` 构造视图（tensor 位置保持编译期常量），不引入 TPipe：

| 缓冲区 | 大小 | 用途 |
|--------|------|------|
| in1 / in2 | len（各） | 原始 dtype 输入，双缓冲（ping-pong） |
| calc | ROUND_UP(chunkElems*4, 256) | fp32 计算缓冲 |
| out1 / out2 | len（各） | 原始 dtype 输出，双缓冲 |

双缓冲（`in[2]`、`out[2]`，`curr` 在 0/1 之间翻转）使当前任务（chunk，回退即单行）的 MTE3 写回与下一任务的 MTE2 搬入可以重叠。

### 向量计算步骤（`csrc/kernels/muls.h` 的 `muls` 模板函数，关键字 `RoundMode::CAST_NONE` / `Muls(calc, calc, scale` / `RoundMode::CAST_RINT` 的 V 计算段）

入口先 `set_mask_norm()` + `set_vector_mask((uint64_t)-1, (uint64_t)-1)` 把掩码模式与寄存器窗口钉死为 norm + 全 1 位掩码，行内向量调用均为 Level-0 `isSetMask=false` 形式（`fullMask` 位图 + repeat 计数，直接读钉住的满窗，不再逐调用发射 mask 状态）。`calcRep = DIV_ROUND_UP(elems, VECTOR_MAX_NUM_OF_FP32)` 次满窗 repeat（`elems` 为当前 chunk 实际搬入的元素数 `rows * calcNum`）；五个 UB 段长度均按 256B（一个 repeat 的字节跨度）向上取整，repeat 包络恰好落在各自段内、不越段（chunk 尾部多算到的 lane 从不写回 GM——写回为精确 `rows × blockLen` 块的 2D-burst 或回退路径的精确字节）：

1. `Cast<float, Dtype, false>(calc, in[curr], RoundMode::CAST_NONE, fullMask, calcRep, ...)`：输入升精度到 fp32（升精度仅支持 CAST_NONE；dtype 由 LocalTensor 模板参数区分，迁移前 `vconv_f162f32`/`vconv_bf162f32` 的分支不再需要）；
2. `Muls<float, false>(calc, calc, scale, fullMask, calcRep, ...)`：fp32 标量乘（scale 为 fp32，因此 fp16 输入不会因半精度标量损失精度；底层与迁移前 `vmuls` 同一条指令）；
3. `Cast<Dtype, float, false>(out[curr], calc, RoundMode::CAST_RINT, fullMask, calcRep, ...)`：round-to-nearest-even 舍回原 dtype（对应迁移前 `vconv_f322f16r`/`vconv_f322bf16r`）。

每步之间 `PipeBarrier<PIPE_V>()` 保证顺序。

### 流水线同步

初始置 4 个 flag（V→MTE2 的 ID0/ID1、MTE3→V 的 ID0/ID1，`csrc/kernels/muls.h` 的 `muls` 模板函数，关键字 `SetFlag<HardEvent::V_MTE2>(EVENT_ID0)` 初始置旗段）。每轮迭代（`csrc/kernels/muls.h` 的 `muls` 模板函数，关键字 `WaitFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr)` 循环体）：

- `WaitFlag<HardEvent::V_MTE2>(ID0+curr)` 等输入缓冲空闲 → 搬入：chunked 走 2D-burst `DataCopy(UbView(in[curr], inElems), GmView(gmBase), DataCopyParams(rows, blockLen, rowGap, 0))`（rows 个块、每块 blockLen 个 32B 块、GM 侧行距 rowGap 个 32B 块、UB 侧紧排 dstStride=0），否则经共享 helper `CopyGmToUbufAligned`（`csrc/kernels/kernel_macro.h`）按 `actualLen` 字节连续搬入 → `SetFlag<HardEvent::MTE2_V>(ID0)`；
- Cast 升精度完成后 `SetFlag<HardEvent::V_MTE2>(ID0+curr)` 归还输入缓冲；
- `WaitFlag<HardEvent::MTE3_V>(ID0+curr)` 等输出缓冲空闲 → Cast 转回 dtype → `SetFlag<HardEvent::V_MTE3>(ID0)` → `WaitFlag` 后写回：chunked 走 2D-burst `DataCopy(GmView(...), UbView(out[curr], inElems), DataCopyParams(rows, blockLen, 0, rowGap))`（UB 侧紧排 srcStride=0、GM 侧行距 rowGap，只写精确的 rows×blockLen 块），否则 `CopyUbufToGmAligned` 写回（只写精确字节）→ `SetFlag<HardEvent::MTE3_V>(ID0+curr)` 归还输出缓冲；
- `curr = 1 - curr` 切换 ping-pong。

退出前 `WaitFlag` 收尾（`csrc/kernels/muls.h` 的 `muls` 模板函数，关键字 `WaitFlag<HardEvent::MTE3_V>(EVENT_ID1)` 收尾段）。

### 边界处理

- 搬运路径按 `MULS_CHUNK_ELIGIBLE` 二分：对齐区域走 2D-burst 块计数 `DataCopy`（`blockLen = calcNum*sizeof(Dtype)/BLOCK_SIZE`、`rowGap = (shape1-calcNum)*sizeof(Dtype)/BLOCK_SIZE`，均以 32B 块为单位、计每块之后的间隙，`BLOCK_SIZE=32`），准入条件即宏的四项：`calcOffset`/`calcNum`/`shape1-calcNum` 的字节宽度均为 32B 整倍数，且 `rowGap` 落在 uint16 stride 场宽内（≤ 65535 块）；
- 非 32B 对齐的区域回退共享 helper `CopyGmToUbufAligned`/`CopyUbufToGmAligned`（`csrc/kernels/kernel_macro.h`）字节粒度 `DataCopyPad`，按 `actualLen` 字节自适应，支持 calcNum 非 32B 整数倍的场景，写回长度为精确的 `calcNum * sizeof(Dtype)` 字节；
- host 侧校验 `calcOffset < shape1`（越界抛错）；`calcNum` 超出 `shape1 - calcOffset` 时**静默 clamp** 到行尾（不报错）；`calcNum == 0` 或 `> MAX_MULS_CALC_NUM = 16320` 抛错（`csrc/op.cpp` 的 `XliteOpMuls`，关键字 `calcOffset` / `MAX_MULS_CALC_NUM` 校验段）；
- calcNum 上限 16320：Level-0 repeat 形态下单条调用 repeat 计数受 uint8_t `repeatTimes` 字段限制（≤ `VECTOR_MAX_REPEAT`=255），255 repeat × 64 fp32 = 16320，`csrc/kernels/kernel_param.h` 注明为 uint8 repeat 回绕上限、架构无关；host 侧 `MAX_MULS_CALC_NUM=16320` 上界与 chunk 打包共同把守——`MULS_ROWS_PER_CHUNK` 的 DIV_ROUND_UP 打包保证任意 chunk 包络 `chunkElems = rowsPerChunk * calcNum ≤ MAX_MULS_CALC_NUM`（calcNum > `MULS_CHUNK_ELEMS`=8160 时 `rowsPerChunk=1` 退回单行），即单个任务包络需一次性放入 UB 计算缓冲（无包络内二次分块）。

### 片上缓冲分配与占用汇总（AIV UB）

`muls`（`csrc/kernels/muls.h` 的 `muls` 模板函数）为纯 AIV 算子，片上缓冲只有 UB：函数体内自偏移 0 手工累加 `off` 排布 5 个槽位，依次为输入乒乓 in1/in2、fp32 计算缓冲 calc、输出乒乓 out1/out2，`len = ROUND_UP(chunkElems*sizeof(Dtype), VECTOR_MAX_BYTESIZE=256)`，布局随 chunk 包络 `chunkElems = rowsPerChunk * calcNum` 按 256B 粒度缩放（对齐回退与超宽行 `rowsPerChunk=1` 退回单行布局；尾部 chunk 实际搬运行数更少，段长按满 chunk 预留）。硬件容量基准（910B/dav C220，NpuArch 2201）：UB 192KB（`csrc/kernels/kernel_param.h` 的 `UB_SIZE`）；无 L1/L0A/L0B/L0C 占用。dtype 记法：Dtype 为 input/output 元素类型，host 仅提供 fp16/bf16（均 2B），占用与 dtype 无关，下表单占用列（模板保留的 float 分支未实例化）。典型配置取上限 calcNum=MAX_MULS_CALC_NUM=16320（`csrc/kernels/kernel_param.h` 的 `MAX_MULS_CALC_NUM`，host 校验上界；此时 `MULS_ROWS_PER_CHUNK(16320)=1`、chunkElems=16320，与打包前单行形态同布局，是全形状最大占用点；模型路径 DSA indexer 的 nope/权重切片小于此，对齐时走 chunk 打包，占用见要点）。

**AIV UB（容量 192KB）**

| 变量 | shape（每份） | dtype | 乒乓个数 | 单份大小 | 上限配置（chunkElems=16320）占用（B） |
|---|---|---|---|---|---|
| `in`（in1/in2） | `chunkElems` 个 Dtype | Dtype | 2（MTE2↔V，事件 ID0/1） | `len` | 65536 |
| `calc` | `chunkElems` 个 float | float | 1（V 内顺序复用） | `ROUND_UP(chunkElems*sizeof(float), 256)` | 65280 |
| `out`（out1/out2） | `chunkElems` 个 Dtype | Dtype | 2（V↔MTE3，事件 ID0/1） | `len` | 65536 |
| **合计** | | | | | **196352** |

**占用汇总**（vs 硬件容量）：

| 存储级 | 硬件容量 | 占用（B） | 占比 |
|---|---|---|---|
| UB | 192 KB | 196352 | 99.9% |

要点：

- **上限配置把 UB 用到 99.9%**：196352 B 对 192KB 仅余 256 B（恰一个 256B repeat 跨度）；`MAX_MULS_CALC_NUM=16320` 由 uint8 repeat 回绕上限决定（255 repeat × 64 fp32=16320，`csrc/kernels/kernel_param.h` 注明架构无关），当前 Level-0 repeat 形态下单条调用 repeat 计数受 uint8_t `repeatTimes` 字段限制（≤ `VECTOR_MAX_REPEAT`=255）——host 侧 `calcNum > MAX_MULS_CALC_NUM` 抛错（`csrc/op.cpp` 的 `XliteOpMuls`），「单个任务包络需一次性放入 UB 计算缓冲（无包络内二次分块）」即指此约束；
- **chunk 打包改变典型占用**：模型路径典型对齐形状 calcNum=64（nopeDim，shape1=128）时 `MULS_ROWS_PER_CHUNK(64)=128`、chunkElems=8192，合计 98304 B（恰为 UB 的 50%）；仅非对齐回退（`rowsPerChunk=1`）时 calcNum=64 才回落到 1280 B；占用随 chunk 包络按 256B 粒度线性缩放；
- in/out 各 65536 B、calc 65280 B，近似三等分，布局无冗余；
- fp16/bf16 同为 2B，占用与 dtype 无关；`Dtype=float` 分支的 off 布局逻辑保留但未实例化（host 与实例化文件均只有 fp16/bf16，见上文支持的数据类型）；
- kernel 侧无 assert，容量边界完全由 host 的 16320 上界把守。

## AscendC 迁移说明

muls 内核已从 CCE 内联 API 迁移到 AscendC 官方 API，采用**路线 A（保结构换 API）**，与 `add.h` 同批样板。

### 迁移方式（`csrc/kernels/muls.h`）

保留原函数骨架、UB 五段布局（字节偏移、双缓冲轮转）、手工 set/wait flag 流水编排、`__DAV_C220_VEC__` 守卫与 `MULS_FUNC_DEFINE` 入口宏（导出 stub 签名不变），仅做调用替换：

| 迁移前（CCE） | 迁移后（AscendC） |
|---|---|
| `(__ubuf__ Dtype *)off` 裸指针 | 裸 `__ubuf__ Dtype *` 指针保留（迁移期短暂改用 `LocalTensor<T>(TPosition::VECCALC, off, 容量)` 三参构造，现已回归裸指针，调用处经 `UbView` 构造视图，不引入 TPipe） |
| `__gm__ Dtype *` 指针算术 | `__gm__ Dtype *` 裸指针保留（迁移期短暂改用 `GlobalTensor` 入口 `SetGlobalBuffer`，现调用处经 `GmView` 构造视图） |
| `CopyGmToUbufAligned` / `CopyUbufToGmAligned` | 直调共享 helper（r11 起张量化新签名，内部 32B 整倍数块计数 `DataCopy` / 否则字节粒度 `DataCopyPad`） |
| `vconv_f162f32` / `vconv_bf162f32` | `Cast(..., RoundMode::CAST_NONE, calcNum)`（dtype 由模板参数区分，分支合并） |
| `vmuls(calc, calc, scale, repeat, ...)` | `Muls(calc, calc, scale, (int32_t)calcNum)`（Level-2 count，底层同一条 vmuls 指令） |
| `vconv_f322f16r` / `vconv_f322bf16r` | `Cast(..., RoundMode::CAST_RINT, calcNum)`（round-to-nearest-even） |
| `set_flag`/`wait_flag`/`pipe_barrier` | `SetFlag`/`WaitFlag<HardEvent::...>`、`PipeBarrier<PIPE_V>()`（逐条平移，事件 ID 与编排不变） |
| `set_mask_norm`/`set_vector_mask`/`set_atomic_none` | `SetAtomicNone()`；mask 入口两行 r11 已恢复（紧跟 `SetAtomicNone()`，与全仓保留文件一致） |
| `block_idx`/`block_num` | `block_idx`/`block_num`（迁移期短暂改用 `GetBlockIdx()`/`GetBlockNum()`，现按 CANN 重命名回归原生全局量，均为 int64_t，算术语义不变） |

迁移后的后续变更（不影响迁移结论）：DAV 编译守卫已从单一 `__DAV_C220_VEC__` 扩展为 `__DAV_C220_VEC__ || __DAV_C310_VEC__` 双架构形态（C220 与 C310/A5 均有实现）；上表"Level-2 count"一行描述的 count 形态随后已换为上文"向量计算步骤"所述的入口钉满窗 + Level-0 `isSetMask=false` repeat 形态（每段 256B 对齐、包络落段内），覆盖 lane 集合与 GM 可见行为不变；UB 段与 GM 操作数已回归裸指针存储、在使用点经 `UbView`/`GmView` 绑定视图（tensor 位置保持编译期常量）；此后又引入 2D-burst 分块快路径（`MULS_CHUNK_ELIGIBLE` 准入、`MULS_ROWS_PER_CHUNK` 打包）：对齐区域单任务打包多行、2D-burst `DataCopy` 整块搬运、UB 段长按 chunk 包络 `chunkElems` 缩放，`nextCoreOffset` 链相位由行数改为 chunk 数，非对齐区域保留 helper 连续搬运路径、逐行语义不变。

### 行为与 UB 包络

- UB 布局逐字节一致：in1/in2/calc/out1/out2 五段偏移与段长公式不变（后续 chunk 打包把 `actualLen` 从 `calcNum*sizeof(Dtype)` 改为 chunk 包络 `chunkElems*sizeof(Dtype)`，见上文"迁移后的后续变更"），段地址恒为 256B 对齐（`len = ROUND_UP(actualLen, 256)`），上限配置 UB 占用仍为 196352 B / 192KB；
- 事件 choreography 逐条平移：4 个初始 flag、`EVENT_ID0 + curr` 双缓冲轮转 ID、MTE2→V 固定 ID0 的 set-wait 对、退出收尾 4 连 wait，顺序与配对全部保持；
- 向量计算现为入口钉满窗 + Level-0 repeat 形态（见上文"向量计算步骤"）：repeat 包络会多算到 256B repeat 边界的尾随 lane，但这些 lane 从不写回 GM（写回长度精确：回退路径为 actualLen 字节、chunked 路径为 rows×blockLen 的 2D-burst 块，尾部 chunk 只写实际行数），GM 可见结果迁移前后一致；计算用指令（vconv 舍入模式、vmuls）不变，逐位一致。迁移期短暂使用过的 Level-2 count 精确计数形态已被该转换取代。

### 验证结果（迁移时 NPU 实测，910B3）

- `tests/kernels/test_muls.py`：fp16/bf16 各 1 个基础场景 + 3 组 large-N 多迭代（N=5120，20 seeds）共 **122/122 场景通过，0 失败**，与迁移前基线逐场景一致；
- `tests/kernels/test_indexer_prepare.py`（下游回归，该内核已完成迁移，其 `#include "muls.h"` 组合路径）：**104/104 场景 `All tensors match`，0 mismatch**，与迁移前基线一致；
- 此后 `test_muls.py` 新增 `test_muls_chunk_paths` chunk/回退矩阵（7 形状 × 2 dtype × 2 seed = 28 场景：chunk 尾部、全行 flat、单宽行、带 calcOffset 的 chunk，及 pitch/calc/offset 三种非对齐回退），覆盖 2D-burst 分块与逐行回退两条路径的算值一致性与计算窗口外位精确性。

### 预存在缺陷

无。muls 的 UB 偏移恒 256B 对齐，非 32B 整倍数的 `calcNum` 由 DataCopyPad 字节粒度路径正确处理（与迁移前 `align_b16` 原语一致；32B 对齐区域由 2D-burst 块计数路径处理，准入由 `MULS_CHUNK_ELIGIBLE` 把守），迁移过程未发现亦未引入任何对齐缺陷。
