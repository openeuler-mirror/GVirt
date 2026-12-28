# quant_dyn_mx

## 功能概述

MXFP8 动态激活量化(issue #47 T5 Phase B1,PR !906):把 `[m, k]` 的 fp16/bf16 激活按 **(row, k 维 32 元素组)** 块粒度量化为 fp8 e4m3 码,每组输出一个 e8m0 共享 scale 字节,作为 MXFP8 e4m3 Mmad(matmul 的 mx 路径,另行成文)的激活侧输入。单组计算式(CEIL 算法):

```text
absmax_g   = max(|x_g|)                        # 组内 32 元素绝对值最大值
e          = ceil(log2(absmax_g / 448))        # 448 = fp8 e4m3fn 有限最大值
scale_byte = clamp(e + 127, 0, 254)            # e8m0 偏置码,scale = 2^(byte-127);255 保留为 e8m0 NaN 编码,不产出
out_g      = fp8_e4m3(x_g * 2^(-e))            # Cast(CAST_RINT) 舍入
```

CEIL(向上取整)保证 `|x_g| * 2^(-e) ≤ 448`,rescale 后不超出 e4m3 表示域,无需额外饱和;scale 是纯 2 的幂,反量化仅为 `x_q * 2^(byte-127)`(见 [tests/kernels/fp8_mx_reference.py](../../../tests/kernels/fp8_mx_reference.py) 的 `dequant_mx`,fp64 组反量化)。

与姊妹算子 quant_dyn 的差异(quant_dyn 文档见 [quant_dyn.md](quant_dyn.md),本算子不复用其 scale 语义):

| | quant_dyn | quant_dyn_mx |
|---|---|---|
| scale 粒度 | per-row(每行 1 个) | per-(row, 32 元素组)(每行 k/32 个) |
| scale 语义 | fp32 标量 = absmax/127 | uint8 e8m0 码,scale = 2^(byte-127) 纯 2 的幂(无尾数舍入) |
| 输出码 | int8 | fp8 e4m3 |
| k 约束 | k % 32 == 0 | k % 64 == 0(每行 group 数为偶数,pair-packed scales) |
| SoC | 910B/dav C220 系 | dav_3510(A5)专属 |

k % 64 的约束来自 MXFP8 matmul 硬件按 2 字节对读取 e8m0 scale 的几何——每行 scale 字节数必须为偶数。v1 实现为逐 group 串行(vector `ReduceMax` + S 管线编码 + masked `Muls`);基于 `GatherMask` 的向量化展开是 prefill 性能的后续方向(`csrc/kernels/quant_dyn_mx.h` 的 `QuantDynMx` 头注释)。

## 输入输出参数

Python 入口 `quant_dynamic_mx(rt, x, scale, out)`(`xlite/_C.pyi` 的 `quant_dynamic_mx` docstring → [csrc/_C.cpp](../../../csrc/_C.cpp) 的 `QuantDynMx` → [csrc/op.cpp](../../../csrc/op.cpp) 的 `XliteOpQuantDynMx`)。kernel 签名见 `QUANT_DYN_MX_FUNC_DEFINE` 宏([csrc/kernels/quant_dyn_mx.h](../../../csrc/kernels/quant_dyn_mx.h)):

| 参数 | 方向 | Shape | Dtype | 说明 |
|---|---|---|---|---|
| x | 输入 | `[m, k]` | bfloat16 / float16 | 激活矩阵;k 必须为 64 的倍数 |
| scale | 输出(原位写入) | `[m, k/32]` | uint8(语义为 e8m0 码) | 每 (row, 32 元素组) 一个 e8m0 码 = e+127;torch 无原生 e8m0,[csrc/_C.cpp](../../../csrc/_C.cpp) 的 `QuantDynMx` 把 UINT8 scale 重标为 E8M0 供调试转储解码 |
| out (z) | 输出(原位写入) | `[m, k]` | fp8 e4m3(`fp8_e4m3fn_t`) | 量化码;测试以 uint8 创建再 `view(torch.float8_e4m3fn)` |
| m | 标量 | - | uint32_t | 行数,host 传 `x.shape[0]` |
| k | 标量 | - | uint32_t | 列数,host 传 `x.shape[1]` |

无 workspace 参数;也无 quant_dyn 的 `pnum_tokens` 动态行数收缩(mx 路径不支持 DP padding 行数收缩)。host 侧约束([csrc/op.cpp](../../../csrc/op.cpp) 的 `XliteOpQuantDynMx`):`IsDummyRuntime` 或 `x.numel == 0` 直接返回;空指针 fail-fast;scale dtype 必须为 1 字节 e8m0 码(E8M0/UINT8,否则报 "scale must be 1-byte e8m0 codes!");k 非 64 倍数 fail-fast("k (=shape[1]) must be a multiple of 64 for the mx path!")。

测试 [tests/kernels/test_quant_dyn_mx.py](../../../tests/kernels/test_quant_dyn_mx.py) 覆盖 m ∈ {1, 8, 32, 128} × k ∈ {64, 128, 7168, 16384}(16384 强制 kLoop=2 多 chunk 路径,对应 MLA o_proj 的 k),外加 ragged-k 与 scale-dtype 两个拒绝用例;scale 字节与 CPU 参考(`fp8_mx_reference.py` 的 `mx_quant_cpu`/`e8m0_ceil_byte`)逐字节相等,量化码经 `dequant_mx` 的 fp64 组反量化按一个 e4m3 ULP(rtol=0.125)容差比对(fp8 D2H 在 A5 上被拒,z 读回走 uint8 视图)。

## 支持的数据类型

- 输入 `bfloat16_t` → 入口符号 `quant_dynamic_mx_bfloat16_t`([quant_dyn_mx_bfloat16_t.cpp](../../../csrc/kernels/quant_dyn_mx_bfloat16_t.cpp))
- 输入 `float16_t` → 入口符号 `quant_dynamic_mx_float16_t`([quant_dyn_mx_float16_t.cpp](../../../csrc/kernels/quant_dyn_mx_float16_t.cpp))

host 接受 `x.dtype == BF16` 或 `FP16`(其余报 "not supported!")。两条实例化路径的 dtype 均为 2B,UB 布局字节完全一致。SoC 门控为双层:

- **kernel**:`csrc/kernels/quant_dyn_mx.h` 整份实现包在 `#if defined(__DAV_C310_VEC__)` 内(`fp8_e4m3fn_t` 及其向量 cast 仅 dav_c310 提供);其它 SoC 上 `QUANT_DYN_MX_FUNC_DEFINE` 展开为空体入口函数。
- **host**:非 Ascend950 构建定义 `XLITE_DISABLE_FP8_MATMUL`(CMakeLists.txt 的 `SOC_VERSION` 分支,与 fp8 matmul / MmadMx 同一门控),`XliteOpQuantDynMx` 的派发整体编译掉并抛 "mx quant not supported on this SoC!"。测试侧以 `fp8_mx_skip_reason`([tests/models/weight_utils.py](../../../tests/models/weight_utils.py),非 Ascend950 SoC 跳过)镜像同一门控。

## 实现原理

实现位于 [csrc/kernels/quant_dyn_mx.h](../../../csrc/kernels/quant_dyn_mx.h),类模板 `QuantDynMx<dtype>`,纯 AIV(向量核)算子,无 AIC/L1/L0 参与。入口(`QUANT_DYN_MX_FUNC_DEFINE` 展开)依次调用 `Init()` 与 `Run(in, scale, out, m, k)`:

- `Init()`:`SetAtomicNone()` + legacy `set_mask_norm`/`set_vector_mask(-1,-1)` 全窗初始化——为 `ConvertInput`、`Abs`、`Muls` 等 `isSetMask=false` Level-0 调用提供确定的掩码状态,防同核前序内核残留 count 模式;
- `TaskTilesInit(x, scale, out, m, k)`:绑定 GM 地址、k 维切块、推导 UB 布局;
- `SetFlags()`:预置三个 flag(见下);
- `ProcessRow(row)`:单行全部 kLoop 个 chunk 的流水线;
- `Run(...)`:grid-stride 行循环,退出前兜底等待最后一个 z DMA。

### 并行与分块

- **m 维多 AIV 并行**:`Run` 中 `for (row = block_idx; row < m; row += block_num)` 行级 grid-stride,每个 AIV 独占整行的全部 k。启动 block 数为 `PickMinBlockNum(rt.aivNum, m)`([csrc/auto_tuner.cpp](../../../csrc/auto_tuner.cpp):m ≥ aivNum 时取 aivNum,否则取 m)。
- **k 维切块**(`TaskTilesInit`):`maxOneRowKTile = ROUND_DOWN(MIN((UB_SIZE - 256) / 12, 63 * 256), 128)`,两个上界中取小:
    - `63 * 256 = 16128`(`kMaxChunkKPad`)是 8-bit repeat 字段保护:每 chunk 的 `ConvertInput`/`Abs` repeat 数为 `kSize / 64`,16128/64 = 252,低于 uint8 repeat 字段回绕阈值 255(回绕会静默跳过整段 cast);
    - `(UB_SIZE - 256) / 12` 是 UB 预算:每元素 12B(x 2B + xf32 4B + absBuf 4B + zBuf 1B ≈ 11B,加 group 侧 ~9B/32 元素余量),-256 为防越界垫;3510 的 UB 248KB 下该上界约 21141,恒大于 16128,不起作用。
    - `kLoop = ceil(k / maxOneRowKTile)`;`kPad = ROUND_UP(ceil(k / kLoop), kLoop > 1 ? 256 : 64)`。单 chunk 时 64 对齐即可;多 chunk 时 pad 到 256,保证除尾段外每个 chunk 的 scale pad DMA ≥ 8 字节(256 元素 / 32 = 8 组),与 A5 实测过的配置一致。
- 行内各 chunk **串行复用同一组 UB 缓冲**,无乒乓;跨 chunk 的 xBuf/zBuf 复用由 `V_MTE2`/`MTE3_V` 事件对保证(见下)。

### UB 布局

`TaskTilesInit` 从 byte offset 0 起按序累进,把各段绑定为 `__ubuf__` 裸指针成员,使用点经 `UbView`/`GmView`([csrc/kernels/kernel_macro.h](../../../csrc/kernels/kernel_macro.h):常量 position + 运行期地址的 `LocalTensor`/`GlobalTensor` 视图)重绑,无 TPipe——与 quant_dyn 同款处理:成员 tensor 对象会把 position 变成运行期加载、激活 DataCopy/转换包装的 auto-sync 路径,故保持裸指针。布局中夹三个 32B `ROUND_UP` 对齐垫:

- `groupAbs` 前对齐:zBuf 段(1B 码)终点可能非 32B 对齐;
- `groupAbs` 后对齐:`(groups + 32) * 4` 的终点落在 `4*groups mod 32`,groups 非 8 的倍数时不对齐,而 MTE3 pad 引擎要求 32B 对齐的 UB src(quant_dyn 的 `s_scaleUbuf` 同款 `ROUND_UP`);
- `scaleStage` 后对齐:同理保证 `recipStage` 32B 对齐。

`groupAbs` 按 `groups + 32` 个 float 过量分配:官方 `ReduceMax` 写 `dst[0]` 且需要 dst 尺寸的 scratch,故每个 `[g]` 视图后保留 32 个 float 垫。末尾 `assert(off <= UB_SIZE)` 兜底(kernel assert 在 NDEBUG 下编译掉,真正防线是切块上界)。

### 数据流与流水线同步

每行 `ProcessRow` 按 kLoop 个 chunk 串行,全部事件共用 `EVENT_ID0`(行内自回收);`SetFlags` 预置 `V_MTE2`/`MTE3_V`/`MTE3_S` 三个 flag 使首轮 `Wait` 直通。单 chunk 流程(标注实际执行管道):

1. **GM→UB**: `WaitFlag<HardEvent::V_MTE2>` → `DataCopy(xBuf, xGm[row*k + kOffset], kSize)`(MTE2;kSize 为 64 的倍数,2B dtype 下单 burst ≥128B,满足 32B 对齐)→ `SetFlag`+`WaitFlag<MTE2_V>`。
2. **升精度 + abs**(V):`ConvertInput(xf32, xBuf, kSize/64)`(kernel_macro.h 共享 helper,CAST_NONE)→ `PipeBarrier<PIPE_V>` → Level-0 `Abs<float, false>(absBuf, xf32, fullMask, kSize/64 repeats)` → `PipeBarrier<PIPE_V>`。kSize 恒为 64 的倍数,无尾段。abs 进独立侧缓冲,不破坏带符号的 `xf32`(输出码需符号)。
3. **组 absmax**(V):逐 group `ReduceMax(groupAbs[g], absBuf[g*32], 32)`(官方 API count 形态,32 元素一步归约)+ `PipeBarrier<PIPE_V>`。
4. **V→S 交接**:`SetFlag`+`WaitFlag<HardEvent::V_S>`,groupAbs 表对 S 管线可见。
5. **e8m0 编码 + 倒数表**(S):逐 group 标量读 `groupAbs[g]` → `E8m0CeilByte` 编码写 `scaleStage[g]` → 由 byte 反推 e,`rbits = (127 - e) << 23` 直接位构造倒数 2^(-e) 写 `recipStage[g]`(无除法、无 Exp,纯位场操作;`recipStage` 供 V 管线标量广播乘)。
6. **scale 写出**:`SetFlag`+`WaitFlag<HardEvent::S_MTE3>` → `DataCopyPad(scaleGm[row*kGroups + kOffset/32], scaleStage, DataCopyExtParams(1, groups, 0, 0, 0))`(MTE3;blockLen 为 groups 字节,sub-32B 短行也走 pad 形态,同 quant_dyn 的 scale DMA;src 视图恒取 `MAX(groups, 32)` 保证 ≥32B)→ `SetFlag`+`WaitFlag<MTE3_S>`——该等待既为下一 chunk 的编码腾出 scaleStage(对应预置的 MTE3_S flag),也把 `recipStage` 的后续消费排在本轮 scale DMA 完成之后。
7. **rescale**(S 读 + V 写):逐 group `SetMask(32)` + Level-0 `Muls<float, false>(xf32[g*32] 原地, recip, fullMask, 1 repeat)` + `ResetMask()`(每 group 一条单 repeat 乘法,掩码窗口 pin/恢复);recip 取自 S 管线标量读 `recipStage`(写入方为同 S pipe 的标量直写、且 MTE3_S 等待已过,同 pipe 程序序保证次序,quant_dyn 的 scaleStage 同款模式)。
8. **cast + 写出**:`WaitFlag<MTE3_V>`(zBuf 上一 chunk 的 DMA 已落地)→ `Cast<fp8_e4m3fn_t, float>(zBuf, xf32, RoundMode::CAST_RINT, kSize)`(Level-2 count 形态,fp32→e4m3 对降到连续 VF 路径,避开 packed-store 的 repeat-stride 问题)→ `PipeBarrier<PIPE_V>` → `SetFlag`+`WaitFlag<V_MTE3>` → `DataCopy(zGm[...], zBuf, kSize)`(MTE3,kSize 字节)→ `SetFlag<MTE3_V>`(下一 chunk zBuf 复用)+ `SetFlag<V_MTE2>`(下一 chunk xBuf 复用)。

行循环结束后 `Run` 再 `WaitFlag<HardEvent::MTE3_V>(EVENT_ID0)` 一次:AIV 退出前等最后一个 z DMA 真正落地——pending 的 MTE3 store 不会被隐式 drain。

### E8m0CeilByte(CEIL 编码)

[csrc/kernels/quant_dyn_mx.h](../../../csrc/kernels/quant_dyn_mx.h) 的 `QuantDynMx::E8m0CeilByte`,S 管线纯 fp32 位场操作:

- `a = absmax * fl(1/448)`:先乘以 fp32 舍入后的倒数再取位,而非直接除以 448.0——两者可差 1 ULP 并翻转 e;CPU 参考 `e8m0_ceil_byte` 用同一乘法逐位对齐;
- 指数域 `exp = (bits >> 23) & 0xFF - 127`;尾数域非零(非 2 的整数幂)时 `e = exp + 1`,否则 `e = exp`,即 ceil(log2);
- FTZ 下 subnormal 输入折叠为 0:bits = 0 → e = -127 → byte = 0;全零 group 的 absmax = 0 亦产出 byte 0,与参考的 `absmax > 0` 分支在码值上一致;
- `CLAMP(e + 127, 0, 254)`:e8m0 的 255 编码是 NaN,不产出。

### 边界处理

- k 约束双保险:host fail-fast(k % 64,含 ragged-k 拒绝用例);kernel `assert(k % 64 == 0)`(NDEBUG 下编译掉)。
- k > 16128 时裂 kLoop 段;尾段 `kSize = k - kOffset < kPad`,搬运/写出均按真实 kSize,group 数按 `kSize / 32`;UB 布局按 kPad 满额预留,尾段直接复用。
- scale GM 编址按真实 `kGroups = k / 32`(`row * kGroups + kOffset / 32`),与 pad 无关,故 pad 段的 scale 不会写到下一行的地址。
- 无 `pnum_tokens`:mx 路径不支持 DP padding 行数收缩(与 quant_dyn 的差异点)。
- SoC/dtype 门控与空体 stub 见「支持的数据类型」。

### 片上缓冲分配与占用汇总

本算子为纯 AIV 算子,只使用 UB 一级片上缓冲,无 L1/L0A/L0B/L0C 占用。SoC 门控:kernel 实现体仅在 dav_c310(3510,A5)下编译(`__DAV_C310_VEC__` 守卫),故 UB 预算取 [csrc/kernels/kernel_param.h](../../../csrc/kernels/kernel_param.h) 的 3510 分支 `UB_SIZE = 253952`(248KB 可用,256KB bank 总量留 8KB 给库顶 scratch);`UB_SIZE` 的 192KB(2201)分支在本算子不适用——其它 SoC 上实现体是空 stub,无 UB 占用。dtype 记法:两条实例化路径的 `dtype` 均为 2B(bfloat16_t/float16_t),`xBuf` 字节数两路径一致,UB 布局与 dtype 无关,单占用列即可。

典型配置取 k=7168(测试 KS 集合中的典型 LLM 隐藏维):kLoop=1、kPad=7168、groups=224;多 chunk 对照取 k=16384(测试注释的 MLA o_proj k):kLoop=2、kPad=8192、groups=256。

**AIV UB(预算 `UB_SIZE=253952`)——典型配置 k=7168(kLoop=1, kPad=7168, groups=224)**

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | 占用(B) |
|---|---|---|---|---|---|
| `xBuf` | `(kPad,)` | dtype(2B) | 1(事件0) | `kPad*sizeof(dtype)` | 14336 |
| `xf32` | `(kPad,)` | float | 1 | `kPad*sizeof(float)` | 28672 |
| `absBuf` | `(kPad,)` | float | 1 | `kPad*sizeof(float)` | 28672 |
| `zBuf` | `(kPad,)` | fp8_e4m3fn_t | 1(事件0) | `kPad*sizeof(fp8_e4m3fn_t)` | 7168 |
| (对齐垫) | - | - | - | `ROUND_UP(off, 32)` | 0 |
| `groupAbs` | `(groups+32,)` | float | 1(事件0,ReduceMax dst+scratch) | `(groups+32)*sizeof(float)` | 1024 |
| (对齐垫) | - | - | - | `ROUND_UP(off, 32)` | 0 |
| `scaleStage` | `(groups,)` | uint8(e8m0 码) | 1(事件0) | `groups*sizeof(uint8_t)` | 224 |
| (对齐垫) | - | - | - | `ROUND_UP(off, 32)` | 0 |
| `recipStage` | `(groups,)` | float | 1 | `groups*sizeof(float)` | 896 |
| **合计** | | | | `11*kPad + 9*groups + 128 + 对齐垫` | **80992** |

**AIV UB(预算 `UB_SIZE=253952`)——多 chunk 对照 k=16384(kLoop=2, kPad=8192, groups=256)**

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | 占用(B) |
|---|---|---|---|---|---|
| `xBuf` | `(kPad,)` | dtype(2B) | 1(事件0) | `kPad*sizeof(dtype)` | 16384 |
| `xf32` | `(kPad,)` | float | 1 | `kPad*sizeof(float)` | 32768 |
| `absBuf` | `(kPad,)` | float | 1 | `kPad*sizeof(float)` | 32768 |
| `zBuf` | `(kPad,)` | fp8_e4m3fn_t | 1(事件0) | `kPad*sizeof(fp8_e4m3fn_t)` | 8192 |
| (对齐垫) | - | - | - | `ROUND_UP(off, 32)` | 0 |
| `groupAbs` | `(groups+32,)` | float | 1(事件0,ReduceMax dst+scratch) | `(groups+32)*sizeof(float)` | 1152 |
| (对齐垫) | - | - | - | `ROUND_UP(off, 32)` | 0 |
| `scaleStage` | `(groups,)` | uint8(e8m0 码) | 1(事件0) | `groups*sizeof(uint8_t)` | 256 |
| (对齐垫) | - | - | - | `ROUND_UP(off, 32)` | 0 |
| `recipStage` | `(groups,)` | float | 1 | `groups*sizeof(float)` | 1024 |
| **合计** | | | | `11*kPad + 9*groups + 128 + 对齐垫` | **92544** |

**占用汇总**(两组典型配置共用同一布局公式,各对 UB 容量;字节数):

| 存储级 | 硬件容量 | k=7168 占用 | 占比 | k=16384(kLoop=2) 占用 | 占比 |
|---|---|---|---|---|---|
| UB(每 AIV subblock) | 248 KB = 253952 B | 80992 B | 31.9% | 92544 B | 36.4% |

要点:

- **UB 是唯一占用级且不紧**(≤36.4%):真正约束 chunk 大小的是 `kMaxChunkKPad = 63*256 = 16128` 的 8-bit repeat 字段保护(`ConvertInput`/`Abs` repeat 数 = `kSize/64` ≤ 252 < 255,防 uint8 回绕静默跳过整段 cast),而非 UB 容量——`(UB_SIZE-256)/12 ≈ 21141` 的 UB 预算上界在 248KB 下不起作用;
- `xf32` 与 `absBuf` 各 28672 B(k=7168 时合计 57344 B,占总占用 71%)是占用大头;group 侧三级(`groupAbs`/`scaleStage`/`recipStage`)合计仅 2144 B;
- 行内无乒乓、跨 chunk 串行复用,全部缓冲乒乓个数为 1(`EVENT_ID0` 自回收);每行独占一个 AIV,AIV 间无共享片上状态、无 CrossCore 同步;
- 布局按 kPad 满额预留且含 3 个 32B 对齐垫;`kPad` 为 64 的倍数(单 chunk)或 256 的倍数(多 chunk)时对齐垫为 0,小 k(如 k=64)时对齐垫合计 54 B,末尾 `assert(off <= UB_SIZE)` 兜底。
