# dequant

## 功能概述

将 int8 量化矩阵乘的 fp16 中间输出反量化为 bf16：`out[i, :] = (float)in[i, :] * scale[i]`（scale 可选）。每个 token 一行 scale（per-token scale），无 scale 时等价于纯 dtype 转换 fp16 → bf16。常与 `matmul_dequant` 组合使用（`csrc/op.cpp` 的 `XliteOpMatmulDeQuant`：int8×int8 matmul 输出 FP16 后接本算子）。

## 输入输出参数

| 参数 | 方向 | Shape | Dtype | 说明 |
|------|------|-------|-------|------|
| in | 输入 | [m, n] | float16 | 量化矩阵乘的中间输出（fp16 视图的 int32 累加结果已缩放后的数据） |
| scale | 输入(可选) | [m] | float32 | 每 token（行）一个缩放系数；`hasScale == false` 时传空 tensor |
| out | 输出 | [m, n] | bfloat16 | 反量化结果；测试中与 in 为同一 buffer（fp16/bf16 均为 2 字节，原地覆盖安全） |
| pnum_tokens | 输入(可选) | [1] | uint32 | 实际 token 数指针（动态 batch），取 min(*pnum_tokens, m)；可为空 |
| m | 标量 | - | uint32_t | 行数，host 侧传 `in.shape[0]` |
| n | 标量 | - | uint32_t | 列数，host 侧传 `in.numel / in.shape[0]`（`csrc/op.cpp` 的 `XliteOpDeQuant`，关键字 `in.numel / in.shape[0]`） |

Python 调用方式（`tests/kernels/test_dequant.py` 测试主循环）：`dequant(rt, inout, scales, inout, has_scale)`。

注意：kernel 实例化中 dtype 模板参数是 fp16 的 `in` 类型；输出固定为 bfloat16_t（`csrc/kernels/dequant.h` 的 `Dequant::Init`，`outUbBuf` 为 `bfloat16_t`）。host 侧 `XliteOpDeQuant` 仅接受 `in.dtype == FP16`（`csrc/op.cpp` 的 `XliteOpDeQuant`，关键字 `in.dtype == FP16`），out 的 dtype 由调用方保证（通常通过 `View(BF16)` / `View(FP16)` 切换，见 `csrc/op.cpp` 的 `XliteOpMatmulDeQuant`，关键字 `out.View(FP16)`）。

## 支持的数据类型

| dtype（in） | 实例化文件 | kernel 符号 | 输出 dtype |
|-------|-----------|-------------|-----------|
| float16_t | `csrc/kernels/dequant_float16_t.cpp` | `dequant_float16_t` | bfloat16_t（kernel 内固定） |

仅支持 `__DAV_C220_VEC__` / `__DAV_C310_VEC__`（双架构守卫 `#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)`，C220 与 C310/A5 向量核均有实现），其余架构导出空实现（`csrc/kernels/dequant.h` 的 `DEQUANT_FUNC_DEFINE` 宏 #else 分支）。

dtype 实例化面由编译期硬约束守卫（issue #44）：`Dequant` 模板入口（类域）带 `static_assert(sizeof(dtype) == 2)`——输出位流固定 `bfloat16_t`（2B）而模板形参只约束输入侧，非 2 字节 dtype 会造成 in/out 搬运长度失配，且六段乒乓 UB 预算按 2+4+2 B/elem（`DEQUANT_N_TILE=12288` 恰填满 192KB）推导；非 2 字节 dtype 的任何新实例化在编译期即失败。

## 实现原理

实现为 `Dequant<dtype>` 类（`csrc/kernels/dequant.h` 的 `Dequant`），流程 `Run → SetFlags → TaskTilesInit → RunTileByIdx（跨 block）→ WaitFlags`（`csrc/kernels/dequant.h` 的 `Dequant::Run`）。

融合 group 算子另有镜像入口 `Dequant::RunGroupExpertTile(GroupTileWalker &w)`（单 tile）：消费与 AIC 侧同一份共享遍历骨架 `GroupTileWalker`（`csrc/kernels/group_tile_walker.h`）；专家/tile 循环由融合壳 AIV 分支自带，每 tile 先显式 `WaitC2VFlag()` 排空一次 `CrossCoreWaitFlag(C2V_CROSS_CORE_FLAG)` 再调本方法——wait 先于方法内部的空尾跳过，per-pair wait 数恒等于 AIC set 数，本可复用算子内部不含跨核同步；方法内按半行块（`sub = GetSubBlockIdx()`、`rowOffset = w.off + w.midx*parentM0 + sub*halfM0`，行/列局部量取 `int64_t`——尾半块 `localRows` 可为负，无符号回绕会被半块钳位放行为越界 GM 访问，故负值直接跳过）调用 `RunTile` 原位转换（见 [fused_group_matmul_dequant.md](fused_group_matmul_dequant.md)）。

### 任务切分与数据流

- `TaskTilesInit`（`csrc/kernels/dequant.h` 的 `Dequant::TaskTilesInit`）：以 `__gm__` 裸指针成员绑定 in/scale/out 的 GM 基址（out 按实际写出的 `bfloat16_t` 类型，行寻址经 `GmView` 视图，见迁移说明）；若有 pnum_tokens 用其修正实际行数 m；返回 `mTiles * nTiles` 作为 tile 总数（`mTiles = DIV_ROUND_UP(m, m0)`，`m0` 由 `Dequant::PickM0(m, n)` 选取；standalone 路径 `n0=0` 故 `nTiles=1`）；
- 主循环 `for (idx = block_idx; idx < tiles; idx += block_num)`：以 `m0` 行 × `n0` 列块为 tile（standalone 路径 `n0=0` 即整行宽），跨 block 并行（`csrc/kernels/dequant.h` 的 `Dequant::Run`，关键字 `block_idx`）；
- `RunTileByIdx` 把第 idx 个 `(mIdx, nIdx)` 块交给 `RunTile(GmView(inGmBuf + rowOffset*n + colOffset), GmView(scaleGmBuf + rowOffset), GmView(outGmBuf + rowOffset*n + colOffset), actualRows, localCols)`（`RunTile` 形参仍为 `GlobalTensor` 视图，调用侧以 `GmView` 构造），其中 `actualRows = MIN(m-rowOffset, m0)`、`localCols = MIN(n-colOffset, n0)`；融合路径（`isInFused`）下 tile 线性索引按 `idx>>1`（AIC tile）与 `idx&1`（AIC m-tile 的行半）重映射、`mTiles` 按 `AIC_AIV_RATIO` 补齐 1:2（`csrc/kernels/dequant.h` 的 `Dequant::RunTileByIdx`）。

每个 tile 内部按列分块：`nTile = 12288`（`DEQUANT_N_TILE`），列块内做多行批量——一组行共享一次 2D DMA（`rows = MIN(localRows, nTile/colsPad)`、`numGroups = DIV_ROUND_UP(localRows, rows)`，`colsPad = ROUND_UP(colChunk, 256/sizeof(dtype))`；`csrc/kernels/dequant.h` 的 `Dequant::RunTile`，关键字 `Row-batched tile processing`）。单个列块的数据流：

GM(fp16 行块) --MTE2: DataCopy(2D burst)--> UB(inUbBuf) --V: Cast--> UB(tmpUbBuf) --V: Muls(scale, 原地)--> UB(tmpUbBuf) --V: Cast 舍入--> UB(outUbBuf, bf16) --MTE3: DataCopy(2D burst)--> GM(out 行块)

### UB 内存布局

`Init`（`csrc/kernels/dequant.h` 的 `Dequant::Init`）以 `nPad = ROUND_UP(12288, 128)`（fp16 按 256B 对齐粒度）为单位手工排布，ping-pong 双缓冲（`eventId` 在 0/1 之间翻转，见 `csrc/kernels/dequant.h` 的 `Dequant::RunTile`，关键字 `this->eventId = 1 - eventId`）：

| 缓冲区 | dtype | 数量 | 用途 |
|--------|-------|------|------|
| inUbBuf[2] | fp16 | nPad×2 | 原始 fp16 输入（双缓冲） |
| tmpUbBuf[2] | fp32 | nPad×2 | Cast 升精度结果，兼作 Muls 原地乘 scale 的目标（双缓冲） |
| outUbBuf[2] | bf16 | nPad×2 | 舍入后的 bf16 输出（双缓冲） |
| scaleValue | fp32 | 1 标量 | 当前行的 scale 标量（Scalar 流水从 GM 直接读） |

注意布局按各缓冲区自身 dtype 的元素计数排布（inUbBuf/outUbBuf 步进 nPad 个 2 字节元素，fp32 缓冲各占 nPad*4 字节），三对 nPad 缓冲总占用约 `16 * nPad + 4` 字节，需不超过 UB_SIZE（192KB）。各段为 `__ubuf__` 裸指针数组成员（0 起累进字节偏移绑定），使用点经 `UbView(指针, nTile)` 重绑常量 position 视图（kernel_macro.h）——运行期下标的 LocalTensor 数组会把 tensor position 洗成运行期值、激活 DataCopy/转换包装的 auto-sync（135c06df），UB 包络与迁移前逐字节一致。

### 计算步骤（`csrc/kernels/dequant.h` 的 `Dequant::RunTile`）

`kRepeats = colsPad / VECTOR_MAX_NUM_OF_FP32`（64 fp32/repeat）、`rRepeats = r * kRepeats`（一组 r 行共用一次批量计算；`r ≤ nTile/colsPad`（行组容量上限）保证 `rRepeats ≤ nTile/64 = 192`，恒低于 uint8 repeat 上限 255，故无需 quant 家族的 `repeatMax` 钳制——issue #47 的批量 vconv 包络回绕在此不可达）：

1. `ConvertInput(tmpUbBuf, inUbBuf, rRepeats)`：fp16 → fp32，fullRepeat 取原 repeat 包络（`rRepeats × 64` 恰等于 r 行 × colsPad 的元素总数，含 pad 列，与原 `vconv_f162f32` 的 repeat 覆盖集完全一致，kernel_macro.h 共享 helper 直调）；
2. （有 scale 时）`Muls(tmpUbBuf[row*colsPad] 视图, 同视图, scaleValue, kRepeats*64)`：整行块**原地**乘以该行的 fp32 scale 标量；scale 由 Scalar 流水直接从 GM 读 `tileScaleGm.GetValue(base+row)`，经 `SetFlag/WaitFlag<HardEvent::S_V>(EVENT_ID0)` 同步后内联到 Muls 立即数（`csrc/kernels/dequant.h` 的 `Dequant::RunTile`，关键字 `HardEvent::S_V`），无需 MTE2 搬入 UB；
3. `ConvertOutput(outUbBuf, tmpUbBuf, rRepeats)`：fp32 舍入（round-to-nearest-even；bf16 分支 CAST_RINT）转 bf16，共享 helper 直调。无 scale 时直接从 tmpUbBuf 转换。

### 流水线同步

`SetFlags` 初始化 4 个 flag（V→MTE2 的 ID0/ID1、MTE3→V 的 ID0/ID1，`csrc/kernels/dequant.h` 的 `Dequant::SetFlags`）。每个行组迭代（`csrc/kernels/dequant.h` 的 `Dequant::RunTile`）：

- `WaitFlag<HardEvent::V_MTE2>(ID0+eventId)` 等输入缓冲空闲 → `DataCopy(inUbBuf, chunkInGm, DataCopyParams(r, colChunk/16, strideGap, padGap))` 搬入 fp16 行块（r burst × colChunk 元素的 2D DMA，srcGap 跳过 GM 行距 n-colChunk、dstGap 跳过 UB 行 pad colsPad-colChunk）→ `SetFlag<HardEvent::MTE2_V>(ID0+eventId)`；
- 有 scale 时 Scalar 流水直接从 GM 读 `tileScaleGm.GetValue(base+row)` 到 `scaleValue` 标量，经 `SetFlag/WaitFlag<HardEvent::S_V>(EVENT_ID0)` 同步（`csrc/kernels/dequant.h` 的 `Dequant::RunTile`，关键字 `HardEvent::S_V`），每行读一次、行内所有 nTile 块复用，不经 MTE2/UB；
- V 侧 `WaitFlag<HardEvent::MTE2_V>(...)` 等数据、`WaitFlag<HardEvent::MTE3_V>(...)` 等输出缓冲空闲 → `ConvertInput`（升精度）→ `PipeBarrier<PIPE_V>()` → `SetFlag<HardEvent::V_MTE2>(...)` 归还输入缓冲；
- `Muls`（原地 `tmpUbBuf` 视图，scale 已由 S→V 同步到位）→ `PipeBarrier<PIPE_V>()` → `ConvertOutput` 转 bf16 → `SetFlag<HardEvent::V_MTE3>(...)` 通知 MTE3；
- MTE3 `WaitFlag<HardEvent::V_MTE3>(...)` 后 `DataCopy(chunkOutGm, outUbBuf, DataCopyParams(r, colChunk/16, padGap, strideGap))` 写回 bf16 行块（gap 方向反转：srcGap 跳 UB 行 pad、dstGap 跳 GM 行距）→ `SetFlag<HardEvent::MTE3_V>(...)` 归还输出缓冲；
- `eventId = 1 - eventId` 切换 ping-pong，当前块的写回与下一块的搬入重叠。

`WaitFlags` 收尾 4 个 `WaitFlag`（与原实现一致，无 `pipe_barrier(PIPE_ALL)`）。

### 边界处理

- 列尾块：`colChunk = colRemain < colAlign ? colRemain : MIN(colRemain, nTile)/colAlign*colAlign`（最后一块可能小于 nTile），`colsPad = ROUND_UP(colChunk, colAlign)` 用于 repeat 计算；2D DMA 的 lenBurst 与两个 gap 均以 32B 块表达，故 **colChunk 与 (n - colChunk) 必须 32B 可整除**（fp16 即 n%16==0，kernel 内有 `assert` 契约，见 `Dequant::RunTile` 入口）；
- UB 内 padding 部分为无效数据，会被 ConvertInput/Muls/ConvertOutput 照常计算但从不写出（写回 gap 跳过 pad 段）；
- pnum_tokens 动态 token 数：只处理前 min(*pnum_tokens, m) 行。

### 片上缓冲分配与占用汇总（AIV UB）

本算子为纯向量（AIV）算子，只使用 UB 一级片上缓冲，无 L1/L0A/L0B/L0C 占用。`csrc/kernels/dequant.h` 的 `Dequant::Init` 手工排布：UB 偏移 0 起按 `inUbBuf[0] → inUbBuf[1] → tmpUbBuf[0] → tmpUbBuf[1] → outUbBuf[0] → outUbBuf[1]` 顺序累进，以 `nPad = ROUND_UP(DEQUANT_N_TILE=12288, VECTOR_MAX_BYTESIZE/sizeof(dtype)=128) = 12288` 为每份宽度，三对乒乓缓冲共用事件族 `EVENT_ID0 + eventId`（`eventId` 每行组翻转）。与 quant 家族不同，该布局是**编译期固定**的：`DEQUANT_N_TILE` 为常量，占用与运行期 m/n 无关——任意 n 只影响各槽位的使用宽度（`colChunk ≤ nTile`），不改变分配总量。硬件容量基准（910B/dav C220，NpuArch 2201）：UB 预算取 `kernel_param.h` 的 `UB_SIZE=192KB`（4KB×48 bank），每个 AIV subblock 各持一份独立 UB。dtype 记法：模板实参 `dtype` 唯一实例化为 `float16_t`（2B，inUbBuf），`tmpUbBuf` 为 float32（4B），`outUbBuf` 固定 `bfloat16_t`（2B），单条 dtype 路径无需分列。

**AIV UB（预算 `UB_SIZE=192KB`）**

| 变量 | shape（每份） | dtype | 乒乓个数 | 单份大小 | 占用（B） |
|---|---|---|---|---|---|
| `inUbBuf` | `(12288,)` | float16 | 2（事件0/1，eventId） | `nPad*sizeof(dtype)` | 49152 |
| `tmpUbBuf` | `(12288,)` | float32 | 2（事件0/1，eventId） | `nPad*sizeof(float32_t)` | 98304 |
| `outUbBuf` | `(12288,)` | bfloat16 | 2（事件0/1，eventId） | `nPad*sizeof(bfloat16_t)` | 49152 |
| **合计** | | | | `16*nPad` | **196608** |

**占用汇总**：

| 存储级 | 硬件容量 | 占用 | 占比 |
|---|---|---|---|
| UB（每 AIV subblock） | 192 KB | 196608 B | 100% |

要点：

- **UB 是唯一也是恰好顶满的一级**：每套乒乓 in（fp16，2B）+ tmp（fp32，4B）+ out（bf16，2B）= 8B/元素，两套共 16B/元素 × `nPad=12288` = 196608 B，恰等于 `UB_SIZE`——这正是 `csrc/kernels/dequant.h` 的 `DEQUANT_N_TILE=12288` 的取值来源（其注释「exactly fill the 192KB UB」），也是该常量的硬上限约束：调大即溢出，且无运行期 `assert` 与 host 容量校验兜底；
- `tmpUbBuf`（fp32 中转双缓冲，98304 B）独占 50%，是绝对大头；两份 2B 缓冲（inUbBuf/outUbBuf）各占 25%；
- 行 scale 由 Scalar 流水直接从 GM 读入 `Muls` 立即数（`scaleValue` 标量），不占 UB 槽位——上文「+4 字节」为近似口径，精确合计即 `16*nPad` = 196608 B；
- 占用与 m/n 无关，n 的实际约束只有 `RunTile` 的 2D DMA 契约（列宽与行间 gap 须 32B 可表达），与 UB 容量无关。

## AscendC 迁移说明（路线 A，保结构换 API）

`Dequant<dtype>` 类已从 CCE 内联接口迁移到 AscendC 官方 API：保留原类结构、UB 字节偏移布局、`set_flag`/`wait_flag` 手工流水编排与 `DEQUANT_FUNC_DEFINE` 入口宏（`__DAV_C220_VEC__`/`__DAV_C310_VEC__` 双架构守卫与 `#else` 空桩不变，下游 `fused_quant_matmul_dequant.h` / `fused_group_matmul_dequant.h` / `fusion_operator_matmul_dequant_pipeline.h` 通过 `Init/TaskTilesInit/SetFlags/WaitFlags/RunTileByIdx/RunGroupExpertTile` 公开方法消费，签名均未动），只逐条替换 CCE 调用。本算子特有的处理：

| 迁移点 | AscendC 处理 |
|---|---|
| 裸 `__ubuf__` 指针（六段乒乓，原指针算术定址） | 保持 `__ubuf__` 裸指针数组成员（0 起累进字节偏移绑定），使用点经 `UbView(指针, nTile)` 重绑常量 position 视图（kernel_macro.h）；初版迁移引入的 LocalTensor 成员数组已回退（135c06df auto-sync 修复——运行期下标的 tensor 数组会把 position 洗成运行期值） |
| 裸 `__gm__` 指针 + 指针算术 | 保持 `__gm__` 裸指针成员，行/块寻址改 `GmView(指针 + elemOffset)` 视图；`RunTile` 形参为 `GlobalTensor` 视图（调用侧 `RunTileByIdx`/`RunGroupExpertTile` 以 `GmView` 构造） |
| out 侧 GM 类型 | 原 `GMA(dtype)` 裸指针实际接收 `vconv_f322bf16r` 产出的 bf16 位流（CCE 搬运无类型检查）；AscendC `DataCopy` 要求 dst/src dtype 一致，故 `outGmBuf` 按实际写出的 `bfloat16_t` 绑定——字节地址与长度不变，仅类型标注对齐真实语义 |
| `copy_gm_to_ubuf`/`copy_ubuf_to_gm` 的 `__set_dmi_config` config 形态 | `DataCopy(..., DataCopyParams)`，字段一一对应（blockCount=nBurst、blockLen=lenBurst[32B 块]、srcGap/dstGap 同为 32B 块、sid 固化 0）。带 gap 的 2D 多 burst（r burst × colChunk 元素、gap 跳行距/pad）Level-2 count 形态表达不了，必用本形态 |
| GM 标量读 `*(tileScaleGm + base + row)` / `*((__gm__ uint32_t *)pnumTokens)` | 行 scale 仍走 `tileScaleGm.GetValue(base+row)`（`GlobalTensor` 形参，同一 S 管道解引用）；pnumTokens 改回 `__gm__` 裸指针直读 `*((__gm__ uint32_t *)pnumTokens)`（单次读，免 `GetValue` 的隐式 pipe 处理） |
| `vconv_f162f32` / `vconv_f322bf16r` | `ConvertInput(..., rRepeats)` / `ConvertOutput(..., rRepeats)`（kernel_macro.h 共享 helper 直调）；fullRepeat 取原 repeat 包络，`rRepeats × 64` 恰等于 r 行 × colsPad（含 pad 列）的元素总数，与原 repeat 覆盖集逐元素一致（fp16 升精度 CAST_NONE、bf16 由 helper 按 dtype 选 CAST_RINT） |
| `vmuls`（按行原地，kRepeats 个 repeat） | `Muls(tmpUbBuf[eventId][row*colsPad] 视图, 同视图, scaleValue, kRepeats*64)`（= colsPad，包络计数；dst==src 原地合法） |
| `set_flag/wait_flag(PIPE_A, PIPE_B, EVENT_ID0+eventId)` | `SetFlag/WaitFlag<HardEvent::A_B>(EVENT_ID0+eventId)`（V_MTE2/MTE2_V/V_MTE3/MTE3_V 全部逐条平移；scale 标量的 `PIPE_S→PIPE_V` 同步换 `HardEvent::S_V`，每行 set/wait 一次的编排不变） |
| `pipe_barrier(PIPE_V)`（两处：升精度 Cast 后、scale 行循环后） | `PipeBarrier<PIPE_V>()`，位置不变；`WaitFlags` 收尾无 barrier（原样保留） |
| `set_mask_norm` + `set_vector_mask(-1,-1)` 初始化 | 恢复（legacy 内建形式，紧跟 `SetAtomicNone()`）：ConvertInput/ConvertOutput 为 isSetMask=false 的裸 vconv，依赖调用方入口的全 1 mask；Level-2 count API 逐调用自设自恢复 |
| `UBA/GMA` 文件局部宏 | 删除（迁移后无使用方，下游三个 include 方均不使用） |

**包络计数**：原实现的 `vconv/vmuls` 以 rRepeats（或每行 kRepeats）个 repeat、全掩码、连续 stride 处理，覆盖元素数 = repeat 数 × 64；因 `colsPad` 恒为 128（fp16 colAlign）的倍数，该覆盖集恰为 r 行 × colsPad（含 pad 列），无 repeat 向上取整产生的垃圾尾 lane。`ConvertInput/ConvertOutput` 以同一 repeat 包络直调（fullRepeat = `rRepeats`，`Muls` 仍为 Level-2 count `kRepeats*64` = colsPad），元素覆盖集与迁移前逐位一致；pad 段照旧参与计算但从不写出（写回 gap 跳过），写回 GM 的字节与迁移前完全相同。

**预存在特性（迁移保持原行为，未顺手修）**：

- 输出 dtype 与模板参数不对称：`vconv_f322bf16r` 固定产 bf16 位流写回，而模板形参 `dtype`（唯一实例化 `float16_t`）只约束输入侧；若换 2 字节以外的 dtype 实例化，in 侧搬运长度（`sizeof(dtype)`）与 out 侧（`sizeof(bfloat16_t)`）将失配——迁移前如此，迁移后以 `GlobalTensor<bfloat16_t>` 显式表达 out 侧真实类型，行为不变；该实例化陷阱已由模板入口的 `static_assert(sizeof(dtype) == 2)` 编译期封堵（issue #44，见「支持的数据类型」），现有 4 处实例化（`dequant_float16_t` 与三个融合下游，均为 2 字节 dtype）不受影响；
- 2D DMA 的 32B 可表达契约（colChunk 与 n-colChunk 须 32B 块整数，即 fp16 n%16==0）与 kernel `assert` 原样保留；文档早前「`*_align_b16` 按字节搬运、支持非 32B 对齐 n」的描述与迁移前实际代码不符（陈旧文档），已在本版修正为真实契约；
- UB 顶满 100%（196608/196608）原样保留；
- `scaleGmBuf` 为空时原以三目传 `nullptr` 进 `RunTile`；迁移后统一传 `gm[rowOffset]` 视图（空基址 + 偏移，从不解引用），安全性等价（读取仅发生在 `hasScale` 为真时）。

**验证**：`tests/kernels/test_dequant.py` 12 个 shape × {无 scale, 有 scale} = 24 场景（含 2D 行批路径 n%16==0 但 n%64!=0 的 5 个 shape），迁移前后均 PASS（0 AssertionError）；下游组合回归 `tests/kernels/test_fused_quant_matmul_dequant.py` 32/32、`tests/kernels/test_fused_group_matmul_dequant.py` 36/36 迁移前后均 PASS，`tests/kernels/test_fusion_operator_matmul_dequant_pipeline.py` 42/42 迁移后 PASS（该测试为加分项，未采集迁移前基线）。
