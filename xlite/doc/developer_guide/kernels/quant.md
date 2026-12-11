# quant

## 功能概述

静态 per-channel 量化:对 `[m, k]` 的 BF16 激活矩阵按列(channel)施加预先标定好的 scale/offset,转成 INT8。计算式:

```text
out = int8(x * scale_reciprocal + offset)
```

其中 `scale_reciprocal` 是量化 scale 的倒数(`1/scale`,由离线校准给出),`offset` 为量化偏置;host 语义上等价 `clamp(round(x/scale + offset), -128, 127)`(饱和由 `Cast(..., RoundMode::CAST_RINT)` 落到的 `vconv_f162s8r` 饱和舍入指令完成)。scale/offset 与激活同一 k 维按列对齐,属于 W8A8 推理管线的激活量化步骤([csrc/model.cpp](../../../csrc/model.cpp) 的 `XModel::ForwardLinear`)。与 [`quant_dyn`](quant_dyn.md) 的区别:scale/offset 是离线标定的输入而非逐行在线统计,故无 absmax 归约、不输出 per-row scale。

## 输入输出参数

Python 入口 `quant(rt, x, scale_reciprocal, offset, out)`(`csrc/_C.cpp` 的 `Quant`)。kernel 签名见 `QUANT_FUNC_DEFINE` 宏([csrc/kernels/quant.h](../../../csrc/kernels/quant.h)):

| 参数 | 方向 | Shape | Dtype | 说明 |
|---|---|---|---|---|
| in (x) | 输入 | `[m, k]` | bfloat16 | 激活矩阵 |
| scale_reciprocal | 输入 | `[k]` | bfloat16 | 每列量化 scale 的倒数(1/scale) |
| offset | 输入 | `[k]` | bfloat16 | 每列量化偏置 |
| out | 输出 | `[m, k]` | int8 | 量化结果 |
| m | 标量 | - | uint32_t | 行数,host 传 `x.shape[0]` |
| k | 标量 | - | uint32_t | 列数,host 传 `x.shape[1]` |

测试参考:[tests/kernels/test_quant.py](../../../tests/kernels/test_quant.py),覆盖 `[8192, 2048]`、`[20000, 96]`、`[20000, 12288]` 等 18 个多行/单行/kLoop/尾部 tile 场景,与 `torch_npu.npu_quantize` 参考逐位对齐(atol=0, rtol=0);下游组合回归见 [tests/kernels/test_fused_quant_matmul_dequant.py](../../../tests/kernels/test_fused_quant_matmul_dequant.py)(融合算子内嵌本类做静态量化级)。

## 支持的数据类型

- 输入 `bfloat16_t` → 输出 `int8_t`([quant_bfloat16_t.cpp](../../../csrc/kernels/quant_bfloat16_t.cpp))

host 侧仅接受 `x.dtype == BF16`,kernel 入口符号为 `quant_static_bfloat16_t`(host 经 `aclrtlaunch_quant_static_bfloat16_t` 启动,见 `csrc/op.cpp` 的 `XliteOpQuant`)。

## 实现原理

实现位于 [csrc/kernels/quant.h](../../../csrc/kernels/quant.h),类模板 `Quant<dtype>`(BF16 实例化见 [quant_bfloat16_t.cpp](../../../csrc/kernels/quant_bfloat16_t.cpp),由 `QUANT_FUNC_DEFINE` 宏展开为入口符号 `quant_static_bfloat16_t`,入口依次调用 `Init()` + `Run()`)。类接口与 `Dequant` 一致,可独立启动也可作为融合算子的子算子:

- `Init()`:原子与 mask 设置(`SetAtomicNone()` + legacy 内建 `set_mask_norm`/`set_vector_mask(-1,-1)` 恢复:ConvertInput 为 isSetMask=false 的裸 vconv,依赖入口全 1 mask;其余 Level-2 count API 逐调用自设自恢复 mask);
- `TaskTilesInit(in, scaleReciprocal, offset, out, m, k, taskRatio=1)`:绑定 GM 地址,按 `tileRows = ceil(m / GetBlockNum()*taskRatio)` 推导 tile 几何,据 `tileRows == 1` 选择单行/多行路径,返回 tile 数;
- `SetFlags()`/`WaitFlags()`:预置与排空事件 flag(单行/多行各一套);
- `RunTileByIdx(idx)`:按 tile 索引分发,内部据 `isSingleRow` 走 `RunTileByIdxSingleRow` 或 `RunTileByIdxMultiRow`;
- `Run(in, scaleReciprocal, offset, out, m, k)`:独立入口,`TaskTilesInit` → `SetFlags` → grid-stride `RunTileByIdx` → `WaitFlags`。

### 分块策略

- **k 维切块**:`maxOneRowKTile = ROUND_DOWN(UB_SIZE/24, VECTOR_REPEAT_BYTESIZE/sizeof(dtype))`([csrc/kernels/quant.h](../../../csrc/kernels/quant.h) 的 `Quant::TaskTilesInit`,关键字 `maxOneRowKTile`),`kLoop = ceil(k / maxOneRowKTile)`;`kPad = ROUND_UP(ceil(k/kLoop), align)`(`align = VECTOR_REPEAT_BYTESIZE/sizeof(dtype)`),整 tile 按 `kPad` 宽度做向量计算,尾部按实际 `kSize` 搬运/写出。
- **m 维多 Block 并行**:`Run` 中 `for (idx = GetBlockIdx(); idx < tiles; idx += GetBlockNum())`([csrc/kernels/quant.h](../../../csrc/kernels/quant.h) 的 `Quant::Run`);每 tile 处理 `tileRows` 行,多行路径 tile 内再按 `rows`(UB 容量上限)分组。
- **rows 适配(多行路径)**:`rMax = MAX(1, (UB_SIZE - 12*kPad) / (12*kPad))`,`repeatMax = VECTOR_MAX_REPEAT*VECTOR_MAX_NUM_OF_FP32 / kPad`,`rows = MIN(MIN(rMax, repeatMax), tileRows)`([csrc/kernels/quant.h](../../../csrc/kernels/quant.h) 的 `Quant::TaskTilesInitMultiRow`,关键字 `rMax`)。`repeatMax` 把批量 vconv 包络 `rows*kPad/VECTOR_MAX_NUM_OF_FP32` 压在 uint8 repeat 上限(255)以内——2201 的 192KB UB 下 `rMax*kRepeats ≤ 254` 恒成立(该 clamp 为 no-op),3510 的 248KB UB 会让 `rMax` 增大(如 kPad=128 时 127→164),包络 `rMax*kRepeats` 越过 255,使 `(uint8_t)rRepeats` 回绕、批内超出回绕前缀的行读陈旧 UB(与 quant_dyn 的 `repeatMax` 同款约束,issue #47)。

### UB 内存布局

各段以 `LocalTensor(TPosition::VECCALC, 字节偏移, 段容量元素数)` 三参构造绑定(运行偏移累进,偏移即原 `__ubuf__` 裸指针算术的字节值,0 起点 UB 窗口),UB 包络与迁移前逐字节一致。

**多行路径**(`TaskTilesInitMultiRow`),按 `rows × kPad` ping-pong([csrc/kernels/quant.h](../../../csrc/kernels/quant.h) 的 `Quant::TaskTilesInitMultiRow`):

| 缓冲 | dtype | 用途 |
|---|---|---|
| x1 / x2 | bfloat16 | 行输入 ping-pong(每份 `rows*kPad`) |
| xf32 | float | BF16→FP32 转换结果(单份,`rows*kPad`) |
| xf16 | half | FP32→FP16(ODD)中转(单份) |
| z1 / z2 | int8 | INT8 输出 ping-pong |
| scale / offset | bfloat16 | 每段 scale/offset(`kPad`,所有行共享,不需 ping-pong) |
| scale_f32 / offset_f32 | float | scale/offset 的 FP32(`kPad`) |

`xf16` 排在 `z1` 之前,使 `vconv` 硬件 overread 落在 `z1`/固定缓冲的 padding 上。UB 总占用 `12*(rows+1)*kPad`,`rMax` 保证 ≤ `UB_SIZE`(`TaskTilesInitMultiRow` 末尾 `assert(off <= UB_SIZE)` 兜底)。

**单行路径**(`tileRows == 1`,`TaskTilesInitSingleRow`):无 ping-pong、无多行数组,单份缓冲 `s_x`/`s_xf32`/`s_z`/`s_xf16`/`s_scale`/`s_offset`/`s_scale_f32`/`s_offset_f32`,总占用 `21*kPad`(< 多行下限 `24*kPad`)。

### 数据流与流水线同步

**多行路径**(`RunTileByIdxMultiRow`,[csrc/kernels/quant.h](../../../csrc/kernels/quant.h) 的 `Quant::RunTileByIdxMultiRow`):外层按 `kLoop` 切 k,内层按 `rows` 分组处理 `[base, base+r)`:

1. **scale/offset 载入**:`WaitFlag<HardEvent::V_MTE2>(EVENT_ID2)` → `CopyGmToUbufAligned`(kernel_macro.h 共享 helper 直调,内置 32B 整倍数/字节粒度分派)搬 scale/offset → `SetFlag<HardEvent::MTE2_V>(EVENT_ID2)` → V 侧 `ConvertInput` 升 FP32 → `PipeBarrier<PIPE_V>` → `SetFlag<HardEvent::V_MTE2>(EVENT_ID2)`(scale/offset 缓冲可被下一 k 段复用)。
2. **x 载入(乒乓)**:`WaitFlag<HardEvent::V_MTE2>(EVENT_ID0+xId)` → `DataCopy(..., DataCopyParams)` 2D burst 搬 `r` 行 → `SetFlag<HardEvent::MTE2_V>(EVENT_ID0+xId)` → `ConvertInput` 升 FP32 → `PipeBarrier` → `SetFlag<HardEvent::V_MTE2>(EVENT_ID0+xId)`(xBuf 可被下一组复用),`xId = 1-xId`。
3. **量化计算**:逐行 `Mul(行视图, 行视图, scale_f32)` → `PipeBarrier` → `Add(行视图, 行视图, offset_f32)` → `PipeBarrier`(原地 vmul→barrier→vadd 同行读写次序是关键编排,保持不变)。
4. **cast 链 + 写回**:`Cast(xf16, xf32, CAST_ODD)`(ODD 舍入)→ `PipeBarrier` → `WaitFlag<HardEvent::MTE3_V>(EVENT_ID0+eventId)` → `Cast(zBufs[eventId], xf16, CAST_RINT)`(RINT 饱和舍入)→ `SetFlag<HardEvent::V_MTE3>(EVENT_ID0+eventId)` → `WaitFlag<HardEvent::V_MTE3>(...)` → `DataCopy(..., DataCopyParams)` 2D burst 写回 → `SetFlag<HardEvent::MTE3_V>(EVENT_ID0+eventId)`,`eventId = 1-eventId`。

**单行路径**(`RunTileByIdxSingleRow`):结构同上但单缓冲、无乒乓、无逐行循环——每 k 段一次性搬 1 行 x(`CopyGmToUbufAligned`)、`Mul`+`Add` 单次、cast 链单次、写回单行(`CopyUbufToGmAligned`);事件号 `EVENT_ID0`(x/z)与 `EVENT_ID2`(scale/offset)各一套。

### 关键计算步骤

静态量化无 absmax 归约,核心是 `Mul` + `Add` + cast 链([csrc/kernels/quant.h](../../../csrc/kernels/quant.h) 的 `Quant::RunTileByIdxMultiRow`/`RunTileByIdxSingleRow`):

1. `ConvertInput`(BF16→FP32 升精度,kernel_macro.h 共享 helper 直调);
2. `Mul(xf32, xf32, scale_f32)`(乘 scale 倒数,原地);
3. `Add(xf32, xf32, offset_f32)`(加偏置,原地);
4. `Cast(..., CAST_ODD)`(FP32→FP16,ODD 舍入);
5. `Cast(..., CAST_RINT)`(FP16→INT8,RINT 舍入 + 饱和到 [-128,127])。

cast 链用 `Cast(CAST_ODD)`(FP32→FP16)→`Cast(CAST_RINT)`(FP16→INT8)两步(dav_c220 分别落 `vconv_f322f16o`/`vconv_f162s8r` 同一条指令):ODD 舍入使 FP16 值停在 k.5 的同侧,`RINT(ODD(x)) == RINT(x)`,数值等价于旧的三步链 `f322int16(RINT)→int162fp16(ROUND)→fp162int8(RINT)` 但少一次 vconv([csrc/kernels/quant.h](../../../csrc/kernels/quant.h) 的 `Quant::RunTileByIdxMultiRow`,关键字 `ODD rounding` 注释)。

### 边界处理

- 尾部 k 段(`kSize < kPad`)按实际 `kSize` 搬运与写出,计算侧仍按 `kPad` 宽度做向量运算(超出 `kSize` 的 stale lane 不参与 store)。
- tile 越界(`rowStart >= m`)直接 return([csrc/kernels/quant.h](../../../csrc/kernels/quant.h) 的 `Quant::RunTileByIdxMultiRow`,关键字 `skip when tile out of range`)。
- m 不足 block_num 时循环自然跳过空闲核。
- host 侧拒绝 `k % 32 != 0`(ragged k,2D DMA 步长要求 32B 对齐),kernel 内 `assert(this->k % 32 == 0)` 守护([csrc/op.cpp](../../../csrc/op.cpp) 的 `XliteOpQuant`,关键字 `must be a multiple of 32`)。

### 片上缓冲分配与占用汇总(AIV UB)

本算子为纯向量(AIV)算子,只使用 UB 一级片上缓冲,无 L1/L0A/L0B/L0C 占用。`TaskTilesInit` 按运行期 `kPad`(`ROUND_UP(ceil(k/kLoop), 128)`)推导布局:多行路径(`csrc/kernels/quant.h` 的 `Quant::TaskTilesInitMultiRow`)在 UB 偏移 0 处按 `x1 → x2 → xf32 → xf16 → z1 → z2 → scale → offset → scale_f32 → offset_f32` 顺序累进指针排布,`xf16` 特意排在 `z1` 之前吸收 `vconv` 硬件 overread;单行路径(`Quant::TaskTilesInitSingleRow`)按 `s_x → s_xf32 → s_z → s_xf16 → s_scale → s_offset → s_scale_f32 → s_offset_f32` 单份排布。硬件容量基准(910B/dav C220,NpuArch 2201):UB 预算取 `kernel_macro.h` 的 `UB_SIZE=192KB`(4KB×48 bank),每个 AIV subblock 各持一份独立 UB。dtype 记法:模板实参 `dtype` 唯一实例化为 `bfloat16_t`(2B,见 [quant_bfloat16_t.cpp](../../../csrc/kernels/quant_bfloat16_t.cpp)),cast 链中转 half 2B、float 4B、int8 1B,单条 dtype 路径无需分列。

典型配置取 k=4096(W8A8 线性层 hiddenSize,即测试注释的 `kPad=4096, rows=3` 引擎边界档):`kLoop=1`、`kPad=4096`;多行路径 `rMax = (UB_SIZE - 12*kPad)/(12*kPad) = 3`,行数足够(tileRows ≥ 3)时 `rows=3`;单行路径(tileRows == 1,小 batch decode)同取 `kPad=4096`。两条路径互斥,占用差异仅来自乒乓份数。

**AIV UB(预算 `UB_SIZE=192KB`)——多行路径**

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | 占用(B,kPad=4096/rows=3) |
|---|---|---|---|---|---|
| `x1`/`x2` | `(rows, kPad)` | bfloat16 | 2(事件0/1,xId) | `rows*kPad*sizeof(dtype)` | 49152 |
| `xf32` | `(rows, kPad)` | float | 1 | `rows*kPad*sizeof(float)` | 49152 |
| `xf16` | `(rows, kPad)` | half | 1 | `rows*kPad*sizeof(half)` | 24576 |
| `z1`/`z2` | `(rows, kPad)` | int8 | 2(事件0/1,eventId) | `rows*kPad*sizeof(int8_t)` | 24576 |
| `scale` | `(kPad,)` | bfloat16 | 1(事件2) | `kPad*sizeof(dtype)` | 8192 |
| `offset` | `(kPad,)` | bfloat16 | 1(事件2) | `kPad*sizeof(dtype)` | 8192 |
| `scale_f32` | `(kPad,)` | float | 1 | `kPad*sizeof(float)` | 16384 |
| `offset_f32` | `(kPad,)` | float | 1 | `kPad*sizeof(float)` | 16384 |
| **合计** | | | | `12*(rows+1)*kPad` | **196608** |

**AIV UB(预算 `UB_SIZE=192KB`)——单行路径(tileRows == 1)**

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | 占用(B,kPad=4096) |
|---|---|---|---|---|---|
| `s_x` | `(kPad,)` | bfloat16 | 1(事件0) | `kPad*sizeof(dtype)` | 8192 |
| `s_xf32` | `(kPad,)` | float | 1 | `kPad*sizeof(float)` | 16384 |
| `s_z` | `(kPad,)` | int8 | 1(事件0) | `kPad*sizeof(int8_t)` | 4096 |
| `s_xf16` | `(kPad,)` | half | 1 | `kPad*sizeof(half)` | 8192 |
| `s_scale` | `(kPad,)` | bfloat16 | 1(事件2) | `kPad*sizeof(dtype)` | 8192 |
| `s_offset` | `(kPad,)` | bfloat16 | 1(事件2) | `kPad*sizeof(dtype)` | 8192 |
| `s_scale_f32` | `(kPad,)` | float | 1 | `kPad*sizeof(float)` | 16384 |
| `s_offset_f32` | `(kPad,)` | float | 1 | `kPad*sizeof(float)` | 16384 |
| **合计** | | | | `21*kPad` | **86016** |

**占用汇总**(两条路径互斥,各对 UB 容量;字节数):

| 存储级 | 硬件容量 | 多行路径占用 | 占比 | 单行路径占用 | 占比 |
|---|---|---|---|---|---|
| UB(每 AIV subblock) | 192 KB | 196608 B | 100% | 86016 B | 43.8% |

要点:

- **UB 是唯一也是顶满的一级**:多行路径 k=4096 时 `12*(rows+1)*kPad` = 196608 B 恰好占满 192KB——`rMax = (UB_SIZE - 12*kPad)/(12*kPad)` 的推导保证 12*(rows+1)*kPad ≤ `UB_SIZE`,这是 `rows` 行组上限的容量来源,`Quant::TaskTilesInitMultiRow` 末尾的 `assert(off <= UB_SIZE)` 兜底;
- `x1`/`x2` 与 `xf32` 各 49152 B(各占 25%)是占用大头,行输入乒乓与 FP32 升精度缓冲合计占 50%;
- `kPad` 的切块上限 `maxOneRowKTile = ROUND_DOWN(UB_SIZE/24, 128) = 8192` 保证 k > 8192 时裂成 kLoop 段后 `kPad ≤ 8192`、12*(rows+1)*kPad 仍不越界,即任意合法 k 的 UB 占用均由运行期公式自适应,host 侧无需容量校验(`k % 32 == 0` 是 2D DMA 步长约束而非容量约束);
- 单行路径合计 `21*kPad`(86016 B,43.8%)恒小于多行路径下限 `24*kPad`(rows=1 时),路径选择天然安全。

## AscendC 迁移说明(路线 A,保结构换 API)

`Quant<dtype>` 类已从 CCE 内联接口迁移到 AscendC 官方 API:保留原类结构、`QUANT_FUNC_DEFINE` 入口宏与内核签名、`__DAV_C220_VEC__` 守卫和 `#else` 空桩、UB 字节偏移布局(多行 `12*(rows+1)*kPad`/单行 `21*kPad` 与迁移前逐字节一致)及 `set_flag`/`wait_flag` 手工流水编排,只逐条替换 CCE 调用。本算子特有处理:

| 迁移点 | AscendC 处理 |
|---|---|
| 裸 `__ubuf__` 指针成员(多行 10 段/单行 8 段,原指针算术定址) | `LocalTensor(TPosition::VECCALC, 字节偏移, 段容量元素数)` 三参构造后拷贝赋值;偏移为运行期累进字节值,与原指针算术逐字节一致 |
| 裸 `__gm__` 指针(`inGm`/`scaleReciprocalGm`/`offsetGm`/`outGm`) | `GlobalTensor<dtype>::SetGlobalBuffer` 入口绑定一次;行寻址 `operator[]` 元素偏移视图替代指针算术 |
| `convert_input<dtype>` 升精度 | `ConvertInput(dst, src, fullRepeat)` 共享 helper 直调,dtype 由模板推导;fullRepeat 取原 repeat 包络(见下) |
| `vmul`/`vadd`(逐行原地) | `Mul`/`Add(row, row, scale/offset, (int32_t)count)`,行窗口用 `LocalTensor::operator[](i*kPad)` 视图;原地 dst==src0 合法 |
| `vconv_f322f16o`/`vconv_f162s8r` | `Cast(..., RoundMode::CAST_ODD/CAST_RINT, count)`,dav_c220 落同一指令且 Level-2 自动 stride({1,1,4,8})与原位置实参相同 |
| 包络计数 | kPad 恒为 128 的整倍数,故 repeat 包络恒等于精确段容量:升精度 `ConvertInput` fullRepeat = `kRepeats`(=kPad/64,单条)或 `rRepeats`(=r*kPad/64,整批)、ODD/s8 cast 链 Level-2 count = `rRepeats*64`/`r*kPad`(或单行对应值)——与原 repeat 覆盖集逐 lane 一致,无 envelope/exact 差异 |
| 2D 多 burst 搬运(`copy_gm_to_ubuf`/`copy_ubuf_to_gm`,r burst × kSize,gap 跳行距/pad) | `DataCopy(..., DataCopyParams(blockCount=r, blockLen=kSize 块, srcGap, dstGap))`,字段数值与 CCE 一一对应(sid 固化 0);带 gap 的 2D burst count 形态表达不了,必用本形态 |
| 单 burst 无 gap(x 载入/z 写回,单行路径) | `CopyGmToUbufAligned`/`CopyUbufToGmAligned` 共享 helper 直调(内置 32B 整倍数/字节粒度分派) |
| `copy_gm_to_ubuf_align_b16`(scale/offset,字节粒量) | `CopyGmToUbufAligned` 共享 helper 直调,分派内置于 helper(32B 整倍数走块计数 `DataCopy`,否则字节粒度 `DataCopyPad`;k%32==0 由 host 保证恒走对齐分支) |
| `set_flag`/`wait_flag`/`pipe_barrier` | `SetFlag`/`WaitFlag<HardEvent::A_B>(ID)` 与 `PipeBarrier<PIPE_V>()` 逐条平移(V_MTE2/MTE2_V/V_MTE3/MTE3_V 四个方向,事件编排不变) |
| `set_atomic_none` + `set_mask_norm` + `set_vector_mask(-1,-1)` | `SetAtomicNone()`;mask 两行以 legacy 内建形式恢复(紧跟原子设置)——ConvertInput 为 isSetMask=false 的裸 vconv,依赖入口全 1 mask |

下游消费方不动:`fused_quant_matmul_dequant.h`(已 AscendC)经 `Init`/`TaskTilesInit`/`SetFlags`/`RunTileByIdx`/`WaitFlags` 公开方法驱动本类做融合算子的静态量化级,签名均未变;`quant_dyn.h` 同为 AscendC(见 [quant_dyn.md](quant_dyn.md)),仅 `#include "quant.h"`、不引用其内部成员。验证:`tests/kernels/test_quant.py` 18/18 场景(atol=0/rtol=0,与迁移前基线一致),`tests/kernels/test_fused_quant_matmul_dequant.py` 32/32 场景(静态/动态量化两路,基线一致)。
