# quant_dyn

## 功能概述

动态 per-token 量化:对 `[m, k]` 的 BF16 激活**逐行**统计绝对值最大值,在线计算量化 scale,输出 INT8 量化矩阵和每行一个 fp32 scale。计算式:

```text
scale_row  = abs_max(x_row) / 127        (fp32, 输出)
x_scaled   = x_row * (127 / abs_max)
out        = int8(x_scaled)              (Cast(F16→S8, RINT) 舍入)
```

与 `torch_npu.npu_dynamic_quant` 语义一致(测试直接与其对齐)。它是 MSD W4A8 MoE 管线第一步 "QuantDyn"([csrc/model.cpp](../../../csrc/model.cpp) 的 `XModel::ForwardMoEMSD`,关键字 `XliteOpQuantDyn`),输出供后续 unpack_activation 与 group_matmul 使用;也可独立用于 W8A8 动态量化(`csrc/model.cpp` 的 `XModel::ForwardLinear`,DYNAMIC_QUANT 分支)。与 [`quant`](quant.md) 的区别:scale 在线逐行统计而非离线标定,故需 absmax 归约并输出 per-row scale。

## 输入输出参数

Python 入口 `quant_dynamic(rt, x, scale, out)`(`csrc/_C.cpp` 的 `QuantDyn`)。kernel 签名见 `QUANT_DYN_FUNC_DEFINE` 宏([csrc/kernels/quant_dyn.h](../../../csrc/kernels/quant_dyn.h)):

| 参数 | 方向 | Shape | Dtype | 说明 |
|---|---|---|---|---|
| x | 输入 | `[m, k]` | bfloat16 | 激活矩阵 |
| scale | 输出 | `[m]` | float32 | 每行量化 scale = absmax/127 |
| out (z) | 输出 | `[m, k]` | int8 | 量化结果 |
| pnum_tokens | 输入(可选) | `[1]` | uint32 | 动态 token 数(DP padding 的真实行数);为 null 时用 m |
| m | 标量 | - | uint32_t | 行数上限,host 传 `x.shape[0]` |
| k | 标量 | - | uint32_t | 列数,host 传 `x.shape[1]` |

测试参考:[tests/kernels/test_quant_dyn.py](../../../tests/kernels/test_quant_dyn.py),覆盖单行/多行/分块(kLoop>1)/尾组不整/tile 边界共 23 个 shape + 3 个全零输入边界,z 与 scale 同时与 `torch_npu.npu_dynamic_quant` 对比;下游组合回归为 [tests/kernels/test_fused_quant_matmul_dequant.py](../../../tests/kernels/test_fused_quant_matmul_dequant.py)(其 `dyn_quant=True` 场景经 `fused_quant_matmul_dequant.h` 驱动本算子的 QuantDyn 动态路径)。

## 支持的数据类型

- 输入 `bfloat16_t` → 输出 `int8_t` + `float` scale([quant_dyn_bfloat16_t.cpp](../../../csrc/kernels/quant_dyn_bfloat16_t.cpp))

host 仅接受 `x.dtype == BF16`,kernel 入口符号为 `quant_dynamic_bfloat16_t`(host 经 `aclrtlaunch_quant_dynamic_bfloat16_t` 启动,见 `csrc/op.cpp` 的 `XliteOpQuantDyn`)。

## 实现原理

实现位于 [csrc/kernels/quant_dyn.h](../../../csrc/kernels/quant_dyn.h),类模板 `QuantDyn<dtype>`(BF16 实例化见 [quant_dyn_bfloat16_t.cpp](../../../csrc/kernels/quant_dyn_bfloat16_t.cpp),由 `QUANT_DYN_FUNC_DEFINE` 宏展开为入口符号 `quant_dynamic_bfloat16_t`,入口依次调用 `Init()` + `Run()`)。继承 `Quant` 的接口风格,可独立启动也可作为融合算子的子算子:

- `Init()`:原子模式设置(`SetAtomicNone()`);legacy 的全局 `set_mask_norm`/`set_vector_mask(-1,-1)` 初始化**恢复**(紧跟原子设置)——`ConvertInput` 与全部 Level-0 `isSetMask=false` 向量调用(逐行 `Abs`/`Muls` 与 ODD/RINT cast 链)都读该全窗,须防同核前序内核残留 count 模式;1-lane `Max` 标量合并自带 `SetMask(1)`/`ResetMask()` 窗口 pin/恢复;保留的 `ReduceMax` 树归约 helper(内部张量化:逐层 `WholeReduceMax` + 尾段 min 垫 `Duplicate`)入口自调 `SetMaskNorm()`、出口恢复 `ResetMask()`(公开 API,掩码状态行为与原 set_mask_norm/set_vector_mask(-1,-1) 一致,已逐 helper 核实);
- `TaskTilesInit(x, scales, z, pnumTokens, m, k, taskRatio=1)`:绑定 GM 地址,`pnumTokens` 非空时 `m = min(*pnumTokens, m)` 收缩,推导 `tileRows` 并据 `tileRows == 1` 选单行/多行路径,返回 tile 数;
- `SetFlags()`/`WaitFlags()`:单行/多行各一套 flag;
- `RunTileByIdx(idx)`:据 `isSingleRow` 走 `RunTileByIdxSingleRow` 或 `RunTileByIdxMultiRow`;
- `Run(x, scale, out, pnumTokens, m, k)`:独立入口,`TaskTilesInit` → `SetFlags` → grid-stride → `WaitFlags`。

### 分块策略

- **k 维切块**:`maxOneRowKTile = ROUND_DOWN((UB_SIZE-32)/16, VECTOR_REPEAT_BYTESIZE/sizeof(dtype))`([csrc/kernels/quant_dyn.h](../../../csrc/kernels/quant_dyn.h) 的 `QuantDyn::TaskTilesInit`,关键字 `maxOneRowKTile`),`kLoop = ceil(k / maxOneRowKTile)`,`kPad = ROUND_UP(ceil(k/kLoop), align)`。整行 absmax 必须先于缩放完成,故每行分 phase1(absmax)/phase2(缩放)两阶段执行;`kLoop == 1` 时 phase1 的 `xf32` 常驻 UB,phase2 直接复用、不重读 x,`kLoop > 1` 时 phase2 逐段重载。
- **m 维多 Block 并行**:`Run` 中 `for (idx = block_idx; idx < tiles; idx += block_num)`([csrc/kernels/quant_dyn.h](../../../csrc/kernels/quant_dyn.h) 的 `QuantDyn::Run`);多行路径 tile 内再按 `rows` 分组。
- **rows 适配(多行路径)**:`rowMax = MAX(1, (UB_SIZE - 4*kPad) / (12*kPad + 40))`(40*R 为 rowAbs + scaleStage),`repeatMax = VECTOR_MAX_REPEAT * VECTOR_MAX_NUM_OF_FP32 / kPad`,`rows = MIN(MIN(rowMax, repeatMax), tileRows)`([csrc/kernels/quant_dyn.h](../../../csrc/kernels/quant_dyn.h) 的 `QuantDyn::TaskTilesInitMultiRow`,关键字 `rowMax`/`repeatMax`)。

### UB 内存布局

**多行路径**(`TaskTilesInitMultiRow`,[csrc/kernels/quant_dyn.h](../../../csrc/kernels/quant_dyn.h) 的 `QuantDyn::TaskTilesInitMultiRow`):

| 缓冲 | dtype | 用途 |
|---|---|---|
| x1 / x2 | bfloat16 | 行输入 ping-pong(`rows*kPad`) |
| xf32 | float | BF16→FP32 转换结果(`rows*kPad`,phase1/phase2 串行复用) |
| z1 / z2 | int8 | INT8 输出 ping-pong |
| xAbs | float | `Abs` 中间 + `ReduceMax` 结果落点(`kPad`,逐行复用) |
| xf16 | half | FP32→FP16(ODD)中转(`rows*kPad`) |
| rowAbs | float | 每 `rows` 行 absmax 标量槽(32B 对齐,供 `Max(count=1)` 合并;`rows*8`) |
| scaleStage | float | scale 暂存:`[0,r)` = absmax/127,`[rows, rows+r)` = 127/absmax(`2*rows`) |

UB 总占用 `12*rows*kPad + 4*kPad + 40*rows`,`rowMax` 保证 ≤ `UB_SIZE`(`assert`)。

**单行路径**(`tileRows == 1`,`TaskTilesInitSingleRow`):单份缓冲 `s_x`/`s_xf32`/`s_z`/`s_xf16`/`s_xAbs` + 32B 对齐的 `s_scaleUbuf`(1 个 float,供 MTE3 DMA 回填 GM);scaleRec 作为 S 管线标量 `s_scaleRec` 直接传给 `Muls`,不落 UB 数组。

### 数据流与流水线同步

每行两阶段串行(phase1 absmax → phase2 缩放),`x/z` 用 `EVENT_ID0+id` ping-pong,absmax 经 `V→S` 事件交标量核算 scale,再 `S→MTE3` 写 scale 到 GM。

**多行路径**(`RunTileByIdxMultiRow`,[csrc/kernels/quant_dyn.h](../../../csrc/kernels/quant_dyn.h) 的 `QuantDyn::RunTileByIdxMultiRow`)按 `[base, base+r)` 分组:

1. **phase1(逐 k 段搬入 → absmax 合并)**:`DataCopy` 2D burst(`DataCopyParams`,带 gap 的 2D burst 保留内联)搬 `r` 行 x → `ConvertInput`(fullRepeat = `r*kPad/64`,kernel_macro.h 共享 helper 直调)升 FP32 → 逐行 Level-0 `Abs<..., false>`(读 Init pin 的全窗,repeat 包络 `kPad`)→ `ReduceMax(xAbs, xAbs, kSize)` → `Max(rowAbs[i*8], ..., xAbs, ...)` 把标量结果合并到 `rowAbs[i]` 的 32B 槽(首段 copy、后续段 merge;`SetMask(1)` pin 1-lane 位窗 + Level-0 `isSetMask=false` `Max` + `ResetMask()` 恢复全窗);跨 k 段累加得整行 absmax。
2. **V→S**:`SetFlag<HardEvent::V_S>(EVENT_ID0)` 让 `rowAbs` 表对 S 可见;S 逐行以 `__ubuf__` 裸指针解引用(`*(rowAbs + i*8)`)读 absmax(成员现为裸指针,免 `GetValue` 的隐式 `__inout_pipe__` 处理),算 `scale = absmax/127`、`scaleRec = 127/absmax`,标量直写 `scaleStage` 的 `[0..r)` 与 `[rows..rows+r)`。
3. **写 scale**:`SetFlag<HardEvent::S_MTE3>` → `DataCopyPad(scalesGm[base], scaleStage, DataCopyExtParams(1, r*4, 0,0,0))`(float 走 b32 原语,与 legacy `copy_ubuf_to_gm_align_b32` 同指令)→ `SetFlag/WaitFlag<HardEvent::MTE3_S>`(同时 gate V:scaleStage 已消费)。
4. **phase2(缩放 + 写回)**:`kLoop==1` 复用 phase1 的 `xf32`;`kLoop>1` 重载 x 段并 `ConvertInput` 升 FP32;逐行以 `__ubuf__` 裸指针解引用从 `scaleStage` 取 `scaleRec`(写入方为同 S pipe 的标量直写、且 `MTE3_S` 等待已过,同 pipe 程序序保证次序)后 Level-0 `Muls<..., false>(xf32[i*kPad], ..., scaleRec, fullMask, kRepeats)`(原地视图)→ Level-0 `Cast<..., false>(xf16, xf32, CAST_ODD)` → `WaitFlag<HardEvent::MTE3_V>(EVENT_ID0+eId)` → Level-0 `Cast<..., false>(zBufs[eId], xf16, CAST_RINT)` → `SetFlag<HardEvent::V_MTE3>` → `DataCopy` 2D burst 写回(`DataCopyParams` 同值),`eId = 1-eId`。

**单行路径**(`RunTileByIdxSingleRow`):结构同上但单缓冲、无乒乓、无逐行循环——phase1 把整行 absmax 合并到 `s_scaleUbuf[0]`,V→S 后 S 以 `__ubuf__` 裸指针解引用读 absmax、标量直写回 `s_scaleUbuf[0]`,算出 `scale`/`s_scaleRec`,`DataCopyPad`(b32,1 个 float)写单 scale;phase2 Level-0 `Muls<..., false>`(用标量 `s_scaleRec`,经 `SetFlag/WaitFlag<HardEvent::S_V>` 事件可见)→ cast 链 → 写回。

### 关键计算步骤

两路径共享 phase1(absmax)/phase2(缩放)框架,差异在归约范围与 x 是否常驻 UB([csrc/kernels/quant_dyn.h](../../../csrc/kernels/quant_dyn.h) 的 `QuantDyn::RunTileByIdxMultiRow`/`RunTileByIdxSingleRow`):

1. **升精度**:`ConvertInput`(BF16→FP32,kernel_macro.h 共享 helper 直调,fullRepeat = 段包络);
2. **absmax 归约**:Level-0 `Abs<..., false>`(读入口 pin 的全窗)→ `ReduceMax`(kernel_macro.h 树归约,裸指针重载,内部经 `UbView` 重建入口视图)或 `SetMask(1)` 1-lane 位窗下的 Level-0 `Max` 跨段合并到 `rowAbs`/`s_scaleUbuf`(合并后 `ResetMask()` 恢复全窗);
3. **scale 计算(S 管线)**:`scale = absmax/127`(写 GM)、`scaleRec = 127/absmax`(留作 `Muls` 标量);
4. **rescale**:Level-0 `Muls<..., false>(xf32, xf32, scaleRec, fullMask, kRepeats)`(原地);
5. **cast 链**:`Cast(FP32→FP16, CAST_ODD)` → `Cast(FP16→INT8, CAST_RINT)`(RINT 舍入 + 饱和)。

cast 链用 ODD→RINT:量化值已按 scale 压缩到 [-127,127] 范围内,`RINT(ODD(x)) == RINT(x)`,数值等价于旧的三步链但少一次 cast([csrc/kernels/quant_dyn.h](../../../csrc/kernels/quant_dyn.h) 的 `QuantDyn::RunTileByIdxMultiRow`,关键字 `ODD rounding` 注释)。通用归约实现见 [kernel_macro.h](../../../csrc/kernels/kernel_macro.h) 的 `ReduceMax`(二分折叠;单条层 `WholeReduceMax`、逐层 Level-0 `Max`)。

### 边界处理

- `pnum_tokens` 非空时 `m = min(*pnum_tokens, m)`([csrc/kernels/quant_dyn.h](../../../csrc/kernels/quant_dyn.h) 的 `QuantDyn::TaskTilesInit`,关键字 `pnumTokensValue`),跳过 DP padding 出来的无效行。
- k 非 `align` 整数倍时由 `kPad`/`kSize` 补齐做向量计算,搬运/写出仍按真实 `kSize` 字节;尾部 k 段 `kSize < kPad`。
- tile 越界(`rowStart >= m`)直接 return。
- host 侧 `x.numel == 0` 直接返回([csrc/op.cpp](../../../csrc/op.cpp) 的 `XliteOpQuantDyn`,关键字 `x.numel == 0`)。
- host 侧拒绝 `k % 32 != 0`(ragged k,2D DMA 步长要求 32B 对齐;[csrc/op.cpp](../../../csrc/op.cpp) 的 `XliteOpQuantDyn`,关键字 `must be a multiple of 32`)。

### 片上缓冲分配与占用汇总(AIV UB)

本算子为纯向量(AIV)算子,只使用 UB 一级片上缓冲,无 L1/L0A/L0B/L0C 占用。`TaskTilesInit` 按运行期 `kPad`(`ROUND_UP(ceil(k/kLoop), 128)`)推导布局:多行路径(`csrc/kernels/quant_dyn.h` 的 `QuantDyn::TaskTilesInitMultiRow`)在 UB 偏移 0 处按 `x1 → x2 → xf32 → z1 → z2 → xAbs → xf16 → rowAbs → scaleStage` 顺序累进字节偏移把各段绑定为 `__ubuf__` 裸指针成员,使用点经 `UbView`(kernel_macro.h:常量 position + 运行期地址的 `LocalTensor` 视图)重绑,无 TPipe——成员 tensor 对象会把 position 变成运行期加载、激活 DataCopy/转换包装的 auto-sync 路径,故保持裸指针;`xAbs` 裸指针直供 `ReduceMax`(裸指针重载)调用;`rowAbs` 每 8 个 float(32B)一个标量槽供 `Max(count=1)` 合并、`scaleStage` 紧随其后。单行路径(`QuantDyn::TaskTilesInitSingleRow`)按 `s_x → s_xf32 → s_z → s_xf16 → s_xAbs → s_scaleUbuf` 单份排布,`s_scaleUbuf` 起点对齐 32B,`s_xAbs` 亦为裸指针直调。硬件容量基准(910B/dav C220,NpuArch 2201):UB 预算取 `kernel_param.h` 的 `UB_SIZE=192KB`(4KB×48 bank),每个 AIV subblock 各持一份独立 UB。dtype 记法:模板实参 `dtype` 唯一实例化为 `bfloat16_t`(2B,见 [quant_dyn_bfloat16_t.cpp](../../../csrc/kernels/quant_dyn_bfloat16_t.cpp)),cast 链中转 half 2B、float 4B、int8 1B,单条 dtype 路径无需分列。

典型配置取 k=4096(即测试注释的 `engine boundary k=4096, rows=3` 档):`kLoop=1`、`kPad=4096`;多行路径 `rowMax = (UB_SIZE - 4*kPad)/(12*kPad + 40) = 3`、`repeatMax = 255*64/kPad = 3`,行数足够时 `rows=3`;单行路径(tileRows == 1)同取 `kPad=4096`。两条路径互斥,占用差异仅来自乒乓份数与行组标量槽。

**AIV UB(预算 `UB_SIZE=192KB`)——多行路径**

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | 占用(B,kPad=4096/rows=3) |
|---|---|---|---|---|---|
| `x1`/`x2` | `(rows, kPad)` | bfloat16 | 2(事件0/1,xId) | `rows*kPad*sizeof(dtype)` | 49152 |
| `xf32` | `(rows, kPad)` | float | 1 | `rows*kPad*sizeof(float)` | 49152 |
| `z1`/`z2` | `(rows, kPad)` | int8 | 2(事件0/1,eId) | `rows*kPad*sizeof(int8_t)` | 24576 |
| `xAbs` | `(kPad,)` | float | 1(逐行复用) | `kPad*sizeof(float)` | 16384 |
| `xf16` | `(rows, kPad)` | half | 1 | `rows*kPad*sizeof(half)` | 24576 |
| `rowAbs` | `(rows*8,)` | float | 1 | `rows*8*sizeof(float)` | 96 |
| `scaleStage` | `(2*rows,)` | float | 1 | `2*rows*sizeof(float)` | 24 |
| **合计** | | | | `12*rows*kPad + 4*kPad + 40*rows` | **163960** |

**AIV UB(预算 `UB_SIZE=192KB`)——单行路径(tileRows == 1)**

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | 占用(B,kPad=4096) |
|---|---|---|---|---|---|
| `s_x` | `(kPad,)` | bfloat16 | 1(事件0) | `kPad*sizeof(dtype)` | 8192 |
| `s_xf32` | `(kPad,)` | float | 1 | `kPad*sizeof(float)` | 16384 |
| `s_z` | `(kPad,)` | int8 | 1(事件0) | `kPad*sizeof(int8_t)` | 4096 |
| `s_xf16` | `(kPad,)` | half | 1 | `kPad*sizeof(half)` | 8192 |
| `s_xAbs` | `(kPad,)` | float | 1 | `kPad*sizeof(float)` | 16384 |
| `s_scaleUbuf` | `(8,)` | float | 1(32B 对齐槽) | `8*sizeof(float)` | 32 |
| **合计** | | | | `13*kPad + 32` | **53280** |

**占用汇总**(两条路径互斥,各对 UB 容量;字节数):

| 存储级 | 硬件容量 | 多行路径占用 | 占比 | 单行路径占用 | 占比 |
|---|---|---|---|---|---|
| UB(每 AIV subblock) | 192 KB | 163960 B | 83.4% | 53280 B | 27.1% |

要点:

- **多行路径占用 83.4%,UB 是唯一也是最紧的一级**:`rowMax = (UB_SIZE - 4*kPad)/(12*kPad + 40)` 的推导保证 `12*rows*kPad + 4*kPad + 40*rows ≤ UB_SIZE`,`QuantDyn::TaskTilesInitMultiRow` 末尾对累进字节偏移的 `assert(off <= UB_SIZE)` 兜底;
- `x1`/`x2` 与 `xf32` 各 49152 B(合计占 60%)是占用大头;`xAbs`(`kPad` float)是唯一的每段固定大缓冲,而 `rowAbs`+`scaleStage` 仅 40*rows = 120 B——`rowMax` 公式中的「+40」即这两组行组标量槽的每行开销;
- `rows` 受双约束:除 UB 的 `rowMax` 外还有 `repeatMax = VECTOR_MAX_REPEAT*VECTOR_MAX_NUM_OF_FP32/kPad = 255*64/kPad`(k=4096 时两者同为 3),保证整组升精度 `ConvertInput`/cast 链的包络元素数(`rows*kPad`)对应的 repeat 数不超过单指令上限;
- `kPad` 切块上限 `maxOneRowKTile = ROUND_DOWN((UB_SIZE - 32)/16, 128) = 12160` 保证单行路径 `13*kPad + 32 ≤ UB_SIZE`,k > 12160 时裂成 kLoop 段;单行路径合计 53280 B(27.1%),恒低于多行路径。

### CCE → AscendC 迁移(R7,路线 A)

本内核已从 CCE 内联 API 迁移到 AscendC 官方 API(路线 A:保结构换 API,函数骨架、事件编排、`__DAV_C220_VEC__ || __DAV_C310_VEC__` 双架构守卫(CANN dual-arch 形态)、`QUANT_DYN_FUNC_DEFINE` 入口宏与类公开方法签名均保持不变,下游 `fused_quant_matmul_dequant.h` 的调用面不受影响)。本内核用到的映射:

| CCE(迁移前) | AscendC(迁移后) | 说明 |
|---|---|---|
| `set_atomic_none` + 全局 `set_mask_norm`/`set_vector_mask` | `SetAtomicNone()` + legacy 内建 mask 两行**恢复** | `ConvertInput` 与 Level-0 `isSetMask=false` 向量调用(Abs/Muls/cast 链)均读入口 pin 的全窗;1-lane `Max` 合并自带 `SetMask(1)`/`ResetMask()` pin/恢复;保留的 `ReduceMax` helper 入口/出口掩码状态已核实 |
| `copy_gm_to_ubuf`(2D,r burst × kSize) | `DataCopy` + `DataCopyParams(r, kSize*sizeof/32, ...)` | 块参数与 legacy 同值(sid 固化 0) |
| `copy_gm_to_ubuf`(1D 单 burst) | `DataCopy(local, gm[off], kSize)` | kSize 32B 整倍数(host 拒绝 ragged k),count 形态等价 |
| `copy_ubuf_to_gm`(2D int8) | `DataCopy` + `DataCopyParams` | 同上 |
| `copy_ubuf_to_gm_align_b32(scalesGm+base, scaleStage, ..., r*4, ...)` | `DataCopyPad(gm, local, DataCopyExtParams(1, r*4, 0, 0, 0))` | float(4B)编译期直落同一条 b32 原语;Ext 形态保住 uint32 字节长度 |
| `convert_input<dtype>`(bf16/f16→f32) | `ConvertInput(dst, src, fullRepeat)` 共享 helper 直调 | 升精度只支持 NONE,dtype 由模板推导;fullRepeat 取原 repeat 包络(r*kPad/64 等) |
| `vabs` | Level-0 `Abs<..., false>(dst, src, fullMask, kRepeats)` | repeat × 64 lane 包络;`isSetMask=false` 读入口全窗 |
| `SetMask(1)` + `vmax(..., 1, ...)` + `set_vector_mask(-1,-1)` | `SetMask(1)` pin 1-lane 位窗 + Level-0 `Max<..., false>(rowAbs[i*8], ..., xAbs, fullMask, 1)` + `ResetMask()` | 单 lane 标量链折叠;`ResetMask()` 恢复全窗供相邻 `isSetMask=false` 调用读取 |
| `vmuls(xf32+i*kPad, ..., scaleRec, kRepeats, ...)` | Level-0 `Muls<..., false>(xf32[i*kPad], xf32[i*kPad], scaleRec, fullMask, kRepeats)` | 原地视图合法;repeat × 64 lane 包络 |
| `vconv_f322f16o` / `vconv_f162s8r` | Level-0 `Cast<..., false>(..., CAST_ODD, rRepeats)` / `Cast<..., false>(..., CAST_RINT, r*kPad/128)` | 舍入模式保真(CAST_ODD=截尾,CAST_RINT=round-to-nearest-even);repeat × lane 包络 |
| `ReduceMax(LocalTensor, LocalTensor, dim)` | 共享 helper 双签名:裸指针重载 + `LocalTensor` 视图重载(softmax 热循环专用,见 kernel_macro.h 注释) | 树归约内部张量化为逐层 `WholeReduceMax`(+尾段 min 垫 `Duplicate`);quant_dyn 调用侧传裸指针 `xAbs`/`s_xAbs`,helper 内部经 `UbView` 重建入口视图 |
| `set_flag`/`wait_flag`/`pipe_barrier` | `SetFlag`/`WaitFlag<HardEvent::A_B>`/`PipeBarrier<PIPE_V>` | 逐条平移,V_S/S_V/S_MTE3/MTE3_S 方向与 CCE 参数序一致 |
| `(__gm__ T*)` 裸指针 + 标量解引用 | 保持 `__gm__` 裸指针 + 直接解引用(`*((__gm__ uint32_t*)pnumTokens)`) | pnumTokens 单次 GM 标量读;曾改道 `GlobalTensor<T>::GetValue`,现为免 `__inout_pipe__` 处理的裸读 |
| `__ubuf__` 标量读写(`*(rowAbs+i*8)` 等) | 保持 `__ubuf__` 裸指针解引用读写(rowAbs/scaleStage/s_scaleUbuf 的 S 管线消费点) | 成员现为裸指针,免 `GetPhyAddr`/`GetValue`/`SetValue` 的隐式 pipe 处理;次序分别由 `V_S` 事件对(rowAbs/s_scaleUbuf)、同 S pipe 程序序 + `MTE3_S` 等待(scaleStage 的 phase-2 读取)保证 |
| `__ubuf__` 指针计划 | `__ubuf__` 裸指针成员 + 使用点 `UbView(ptr, size)` 重绑 | 段字节偏移与 legacy 逐字节一致,UB 包络不变;tensor position 保持编译期常量(68288de7 auto-sync 修复) |

数值与行为验证(910B3、CANN 9.1.0):`tests/kernels/test_quant_dyn.py` 23 shape + 3 全零边界共 49 项 check 全部通过,输出与迁移前基线逐行一致;下游 `tests/kernels/test_fused_quant_matmul_dequant.py`(含 `dyn_quant=True` 动态路径场景)32 场景全部执行且与基线输出一致。UB 布局与占用不变(见上表);迁移中未发现需要新增到映射表的新映射。
