# cast

## 功能概述

dtype 转换算子。当前实现两个方向：bf16 → float32（cast_up，升精度）和 float32 → bf16（cast_down 内部使用，舍入到偶数）。基于向量转换指令 `vconv_bf162f32` / `vconv_f322bf16r` 完成逐元素转换（2026-11 起经 AscendC `Cast` API 发起：升精度 `RoundMode::CAST_NONE`，降精度 round-to-nearest-even 为 `RoundMode::CAST_RINT`，见下文 AscendC 迁移说明）。

## 输入输出参数

| 参数 | 方向 | Shape | Dtype | 说明 |
|------|------|-------|-------|------|
| x | 输入 | 任意（按长度 length 的一维流处理） | bfloat16（cast_up）/ float（fp32→bf16 方向） | 输入张量，shape 不参与计算，只取元素总数 |
| y | 输出 | 同 x | float（cast_up）/ bfloat16（fp32→bf16 方向） | 输出张量，长度与 x 相同 |
| length | 标量 | - | uint32_t | 元素总数，host 侧传 `in.numel`（`csrc/op.cpp` 的 `XliteOpCastUp`） |

Python 绑定：

- `cast_up(rt, x, y)`（`csrc/_C.cpp` 的 `CastUp` wrapper 与 `m.def("cast_up", ...)` 绑定，`tests/kernels/test_cast.py` 的 `cast_up(rt, x, y)` 调用）：bf16 → float32，host 侧 `XliteOpCastUp` 只接受 `in.dtype == BF16 && out.dtype == FP32`，其余抛异常；inScale 参数当前实现中仅作占位；
- fp32→bf16 方向（`aclrtlaunch_cast_float_bfloat16_t`）目前作为 matmul 等 host 侧组合路径的内部 kernel 使用（例如 `csrc/op.cpp` 的 `XliteOpMatmul`，关键字 `aclrtlaunch_cast_float_bfloat16_t` 在 matmul 输出 FP32 转 BF16 时调用），未单独导出 Python 接口；`XliteOpCastDown` 为 TODO。

## 支持的数据类型

| 转换方向 | 实例化文件 | kernel 符号 |
|----------|-----------|-------------|
| bfloat16_t → float | `csrc/kernels/cast_bfloat16_t_float.cpp` | `cast_bfloat16_t_float` |
| float → bfloat16_t | `csrc/kernels/cast_float_bfloat16_t.cpp` | `cast_float_bfloat16_t` |

仅支持 `__DAV_C220_VEC__`，其余架构导出空实现（`csrc/kernels/cast.h` 的 `CAST_FUNC_DEFINE` 宏 `#else` 空实现分支）。

## 实现原理

### 整体数据流

把张量当作长度为 `length` 的一维数据流，切成 `process_num` 个 tile，跨 block 并行：`for (process = GetBlockIdx(); process < process_num; process += GetBlockNum())`（`csrc/kernels/cast.h` 的 `cast_kernel` 模板函数，关键字 `for (uint32_t process = GetBlockIdx`）。每个 tile 的数据流：

GM --MTE2--> UB(t1, 源 dtype) --V: vconv--> UB(t2, 目标 dtype) --MTE3--> GM

### tiling 策略

单次 vconv 的 repeat 数上限为 `VECTOR_MAX_REPEAT`(255)，每个 repeat 最多处理 256B，因此单 tile 上限 `max_num = MAX_REPEAT_TIMES * 256 / 4`（MAX_REPEAT_TIMES = 255，即 fp32 计 16320 个元素，`csrc/kernels/cast.h` 的 `cast_kernel` 模板函数，关键字 `max_num = MAX_REPEAT_TIMES * VECTOR_MAX_BYTESIZE`）：

- 若 `length <= max_num * block_num`：`tile_size = DIV_ROUND_UP(length, block_num)`，让所有 block 均分（小块均衡负载）；
- 否则 `tile_size = max_num`，每个 block 分到多个整 tile；
- tile_size 最后按输出粒度向上对齐到 32B（`tile_size = DIV_ROUND_UP(tile_size, elem_per_blk) * elem_per_blk`，`elem_per_blk = BLOCK_SIZE / sizeof(目标dtype)`，关键字 `elem_per_blk`）：未对齐的 interior 分片会让按块取整的 GM 写把 UB 陈旧尾槽写进下一分片区域（核间竞争，16B 坏段），用例 `tests/kernels/test_cast.py` S2；
- `process_num = DIV_ROUND_UP(length, tile_size)`。

每个 tile 的实际长度 `actual_len = min(tile_size, length - process * tile_size)`（`csrc/kernels/cast.h` 的 `cast_kernel` 模板函数，关键字 `actual_len =` 计算）。

### UB 内存布局

两个缓冲区（`csrc/kernels/cast.h` 的 `cast_kernel` 模板函数，关键字 `t1_addr`/`t2_addr` 分配段）：

| 缓冲区 | 偏移 | 大小 | 用途 |
|--------|------|------|------|
| t1 | 0 | max_num * sizeof(源dtype) | 源数据（bf16 2B 或 fp32 4B） |
| t2 | max_num * sizeof(源dtype) | max_num * sizeof(目标dtype)（实际按 fp32 布局） | 转换结果 |

t2 的偏移表达式统一写为 `max_num * (bf16 ? 2 : 4)`，即按源 dtype 大小留出 t1 空间；bf16→fp32 时 t2 需要的 4B*max_num 由后续 UB 空间承接（fp32→bf16 时 t2 只需 2B*max_num，空间富余）。

### 向量计算指令

- bf16 → fp32：`Cast(t2_float, t1_bf16, RoundMode::CAST_NONE, cast_count)`（`csrc/kernels/cast.h` 的 `cast_kernel` 模板函数，关键字 `Cast(t2_float` 分支），对应原 `vconv_bf162f32`；
- fp32 → bf16：`Cast(t2_bf16, t1_float, RoundMode::CAST_RINT, cast_count)`（`csrc/kernels/cast.h` 的 `cast_kernel` 模板函数，关键字 `Cast(t2_bf16` 分支），对应原 `vconv_f322bf16r`，round-to-nearest-even 舍入；
- `cast_count = DIV_ROUND_UP(actual_len * sizeof(float), VECTOR_MAX_BYTESIZE) * (VECTOR_MAX_BYTESIZE / sizeof(float))`，即原 vconv 的 repeat 包络（repeat 数 × 每 repeat 64 lane，= ROUND_UP(actual_len, 64)），刻意不取精确 actual_len：块取整的 GM 写会把 t2 的 [actual_len, 写回块长) 尾部 lane 带出，原 vconv 会把这些 lane 刷新为已加载数据的转换结果，用例 S4 依赖该行为（详见 AscendC 迁移说明）。

### 流水线同步

两个方向使用同一套 flag 协议（以 bf16→fp32 为例，`csrc/kernels/cast.h` 的 `cast_kernel` 模板函数，关键字 `SetFlag<HardEvent::V_MTE2>(EVENT_ID0)` / `WaitFlag` 同步段；AscendC 形态下 set/wait 侧与事件 ID 与原 CCE 编排逐条对应，语义不变）：

- 初始：`set_flag(PIPE_V, PIPE_MTE2, ID0)`（t1 空闲）、`set_flag(PIPE_MTE3, PIPE_V, ID0)`（t2 空闲）；
- 每迭代：`WaitFlag(V_MTE2, ID0)` 等 t1 空闲 → `DataCopy`(GM→UB) 搬入 → `SetFlag(MTE2_V, ID0)` → V `WaitFlag` 等数据就绪 → `WaitFlag(MTE3_V, ID0)` 等 t2 空闲 → `Cast` → `SetFlag(V_MTE2, ID0)` 归还 t1 → `SetFlag(V_MTE3, ID0)` 通知 MTE3 → MTE3 `WaitFlag` 后 `DataCopy`(UB→GM) 搬出 → `SetFlag(MTE3_V, ID0)` 归还 t2。

该 kernel 为单缓冲（t1/t2 各一份），重叠来自不同迭代间 MTE2 搬入与 MTE3 搬出的跨流水并发。退出前 `WaitFlag` 收尾 + `PipeBarrier<PIPE_ALL>()`（`csrc/kernels/cast.h` 的 `cast_kernel` 模板函数，关键字 `PipeBarrier<PIPE_ALL>` 收尾段）。

### 边界处理

- 尾 tile 的 actual_len 可能小于 tile_size 且非 32B 对齐：搬运 burst 数按 `DIV_ROUND_UP(actual_len * sizeof(dtype), BLOCK_SIZE)` 向上取整（DMA 粒度 32B），UB 尾部 padding 数据无效；
- vconv 的 repeat 数同样按 actual_len 字节数折算取整，转换与写回都基于同一长度，GM 不会多写（最后一个 tile 的写回长度按取整后的字节数计，需保证输出缓冲区长度按 32B 块预留，实际使用中 length 为张量元素数，末尾多余字节落在本 tile 与下一 tile 之间时由 block 间不重叠保证正确性）。

### 片上缓冲分配与占用汇总（AIV UB）

`cast_kernel`（`csrc/kernels/cast.h` 的 `cast_kernel` 模板函数）为纯 AIV 算子，片上缓冲只有 UB：以 UB 字节偏移排布两个单份缓冲，t1 在偏移 0、t2 紧随其后，大小由编译期常量 `max_num = MAX_REPEAT_TIMES*VECTOR_MAX_BYTESIZE/sizeof(float) = 16320` 决定，布局不随运行期 length 缩放。硬件容量基准（910B/dav C220，NpuArch 2201）：UB 192KB（`csrc/kernels/kernel_macro.h` 的 `UB_SIZE`）；无 L1/L0A/L0B/L0C 占用。dtype 记法：SrcType/TarType 为源/目标元素类型，两个实例化方向互为镜像（bf16→float 与 float→bf16），下表给两列，两方向布局总占用相同。

**AIV UB（容量 192KB）**

| 变量 | shape（每份） | dtype | 乒乓个数 | 单份大小 | bf16→fp32 占用（B） | fp32→bf16 占用（B） |
|---|---|---|---|---|---|---|
| `t1` | `max_num` 个源元素 | bfloat16_t / float | 1（MTE2↔V，事件 ID0） | `max_num*sizeof(SrcType)` | 32640 | 65280 |
| `t2` | `max_num` 个目标元素 | float / bfloat16_t | 1（V↔MTE3，事件 ID0） | `max_num*sizeof(TarType)` | 65280 | 32640 |
| **合计** | | | | | **97920** | **97920** |

**占用汇总**（vs 硬件容量）：

| 存储级 | 硬件容量 | 占用（B） | 占比 |
|---|---|---|---|
| UB | 192 KB | 97920 | 49.8% |

要点：

- **布局是编译期静态的**：总占用恒为 `6*max_num = 97920` B（49.8%），与运行期 length 无关，短张量时空间常驻闲置；
- 容量上限来源是单次 vconv 的 repeat 能力：255 repeat × 256B ÷ 4B = 16320 个元素（见上文 tiling 策略），`max_num` 由此而来，与 muls 的 `MAX_MULS_CALC_NUM=16320` 同源；静态占用 97920 B ≤ 192KB 恒成立，无需运行期校验；
- t2 偏移按源 dtype 计（`max_num*(bf16 ? 2 : 4)`，见上文 UB 内存布局）：bf16→fp32 方向 t2 直达布局末端；fp32→bf16 方向 t2 仅用 32640 B、末尾留有富余；
- 两方向均为单缓冲（t1/t2 各 1 份，事件 ID0），重叠只来自迭代间 MTE2 搬入与 MTE3 搬出的跨流水并发。

## AscendC 迁移说明

2026-11 将 `csrc/kernels/cast.h` 从 CCE 内联 API 迁移到 AscendC 官方 API，**路线 A（保结构换 API）**，与 `add.h` 的迁移同款。

### 迁移要点

- 保留：函数骨架与 kernel 签名、UB 两段布局（原 `get_imm` 偏移，r11 起改写为裸偏移表达式）、手工 set/wait flag 流水编排（逐条平移，无新增栅栏）、`__DAV_C220_VEC__` 守卫、`CAST_FUNC_DEFINE` 入口宏（launch stub 签名不变）；
- 替换：`set_atomic_none` → `SetAtomicNone()`；`set_mask_norm`/`set_vector_mask` 入口两行 r11 已恢复（紧跟 `SetAtomicNone()`，legacy 内建形式）；`__gm__`/`__ubuf__` 裸指针 → `GlobalTensor`/`LocalTensor`（入口 `SetGlobalBuffer` 一次 + `gm[off]` 视图；LocalTensor 用 `(TPosition::VECCALC, addr, size)` 三参构造绑 UB 字节偏移，同址按 dtype 绑两个视图：t1_bf16/t1_float 共 t1_addr，t2_float/t2_bf16 共 t2_addr）；`copy_gm_to_ubuf`/`copy_ubuf_to_gm` → `DataCopy` 的 `DataCopyParams{1, lenBurst, 0, 0}` 块参数形态，字段与原 CCE 位置参数一一对应（blockLen 仍以 32B 块计）；`vconv_bf162f32`/`vconv_f322bf16r` → `Cast`（`CAST_NONE`/`CAST_RINT`）；`set_flag`/`wait_flag` → `SetFlag`/`WaitFlag<HardEvent::...>`；`pipe_barrier` → `PipeBarrier`；`block_idx`/`block_num`/`get_block_num()` → `GetBlockIdx()`/`GetBlockNum()`；
- 删除：`UBA(T)`/`GMA(T)` 宏（迁移后无剩余引用，仓库内无其他使用方依赖 cast.h 的定义）；
- 类型检查陷阱：kernel 体内两个方向分支是普通 `if`（非 `if constexpr`），非活跃分支也要通过实例化——`DataCopy`/`Cast` 要求 dst/src 张量 dtype 一致，因此 GM/UB 张量必须按具体类型绑 4 个（xBf16Gm/xFloatGm/yFloatGm/yBf16Gm + 4 个 LocalTensor），不能写成模板类型 `GlobalTensor<SrcType>` 单个（死分支里 bf16 视图配 float GM 会编译失败；原 CCE 靠 `GMA(float)` 裸指针强转规避）。

### 行为与 UB 包络

迁移前后逐位一致：

- UB 布局不变：t1@0（max_num×源 sizeof）、t2@max_num×源 sizeof（max_num×目标 sizeof），合计 97920B（49.8% UB），与迁移前相同；
- 搬运字节数不变：`DataCopyParams` 的 blockLen 表达式与原 burst 数逐一相同，含 fp32→bf16 方向按 bf16 块对齐的加载块数（`2*DIV_ROUND_UP(actual_len*2, 32)`，即 0d31c55 之后的 load-count 修正行为）；
- `Cast` 计数取原 vconv 的 repeat 包络（`ROUND_UP(actual_len, 64)`）而非精确 actual_len：保留对 t1 的尾部越界读与对 t2 的尾部越写。块取整的 GM 写回会把 t2 的 [actual_len, 写回块长) 带出 GM，vconv 包络保证这些 lane 是"已加载数据的转换结果"而非陈旧 UB，用例 S4（两输入交替 ×9 个触发长度）依赖此行为；若改用精确 actual_len 计数，S4 会在 padding lane 上 FAIL。

### 验证结果

`tests/kernels/test_cast.py` 全部 4 个场景迁移前后均 PASS（Ascend910B3 / CANN 9.1.0，2026-11-25 实测）：

| 场景 | 基线 | 迁移后 |
|---|---|---|
| S1-cast_up-basic | PASS | PASS |
| S2-cast_up-tailburst | PASS | PASS |
| S3-castedOut-tailburst | PASS | PASS |
| S4-cast_down-tailoverread | PASS | PASS |

### 预存在缺陷（迁移未触碰）

- 尾 tile 的块取整写回可越过 `length` 最多 28B（bf16→fp32，ceil-to-8 f32）/ 30B（fp32→bf16，ceil-to-16 bf16），落在输出张量的对齐 padding 内——预存在行为，S4 以 narrowed-view + 全 footprint 比较的方式固化验收，迁移后逐位一致；
- `Cast` 包络对 t1 的越界读只覆盖已加载区域之后最多一个 repeat（64 lane）的 UB 内容，属预存在行为（vconv 指令自身特性），不影响正确性（垃圾 lane 不进入 GM 写回窗口）。
