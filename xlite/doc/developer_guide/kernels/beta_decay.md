# beta_decay

## 功能概述

线性注意力/RWKV 类模型的门控预处理算子,一次 kernel 同时计算两个逐元素公式(按 v_head 维度并行,`num_v_heads` 很小,典型 16):

```text
beta = sigmoid(b)                          # 门控系数
g    = -exp(A_log) * softplus(a + dt_bias) # 衰减系数
```

即 `Beta()` 与 `Decay()` 两个阶段(`csrc/kernels/beta_decay.h` 的 `BetaDecay::Beta` 与 `BetaDecay::Decay`)。模型前向中用于 `beta = sigmoid(Bx)`, `g = -exp(A_log) * softplus(Ax + dt_bias)` 的 fused 计算([csrc/model.cpp](../../../csrc/model.cpp) 的 `XModel::ForwardAttnLinear`,关键字 `XliteOpBetaDecay`)。

## 输入输出参数

Python 入口 `beta_decay(rt, b, a, A_log, dt_bias, beta, g, bsz, seqlen, num_v_heads)`(`csrc/_C.cpp` 的 `BetaDecay`,关键字 `.def("beta_decay"`)。kernel 签名见 `csrc/kernels/beta_decay.h` 的 `BetaDecay` 类(入口符号 `beta_decay_<dtype>` 由 `BETA_DECAY_FUNC_DEFINE` 宏展开):

| 参数 | 方向 | Shape | Dtype | 说明 |
|---|---|---|---|---|
| b | 输入 | `[bsz, seqlen, num_v_heads]` | float / float16 / bfloat16 | beta 分支输入 |
| a | 输入 | `[bsz, seqlen, num_v_heads]` | 同上 | decay 分支输入 |
| A_log | 输入 | `[num_v_heads]` | 同上 | 每头 A_log(= log(-A)) |
| dt_bias | 输入 | `[num_v_heads]` | 同上 | 每头 dt 偏置 |
| beta | 输出 | `[bsz, seqlen, num_v_heads]` | 同上 | `sigmoid(b)` |
| g | 输出 | `[bsz, seqlen, num_v_heads]` | 同上 | `-exp(A_log) * softplus(a + dt_bias)` |
| bsz | 标量 | - | uint32_t | batch;模型侧展平 token 后传 m、seqlen=1 |
| seqlen | 标量 | - | uint32_t | 序列长度;总行数 = bsz × seqlen |
| num_v_heads | 标量 | - | uint32_t | v head 数(每行元素数) |

测试参考:[tests/kernels/test_beta_decay.py](../../../tests/kernels/test_beta_decay.py):batch 1~8 × seq_len 2^0~2^12 × fp32/fp16/bf16 全组合,与 `torch.sigmoid` / `-A_log.exp() * F.softplus(a + dt_bias)` 对比;另有 num_v_heads=192 边界用例(跨 Cast 第二 repeat 窗口,fp32/fp16/bf16)、host envelope 负向用例(issue #69),以及窄行字节精确搬运回归用例(bf16/fp16 4 头、fp32 2 头,连续 buffer + sentinel,覆盖 native 与同 dtype 分支,issue #75)。

## 支持的数据类型

- `float`([beta_decay_float.cpp](../../../csrc/kernels/beta_decay_float.cpp))
- `float16_t`([beta_decay_float16_t.cpp](../../../csrc/kernels/beta_decay_float16_t.cpp))
- `bfloat16_t`([beta_decay_bfloat16_t.cpp](../../../csrc/kernels/beta_decay_bfloat16_t.cpp))

host 要求 b、a 同 dtype 且为 FP32/FP16/BF16(`csrc/op.cpp` 的 `XliteOpBetaDecay`,关键字 `EachXDtype(FP32, b, a)`)。

## 实现原理

实现位于 [csrc/kernels/beta_decay.h](../../../csrc/kernels/beta_decay.h),采用类封装(`BetaDecay<Dtype>`,Init / Beta / Decay)。

### 数据流与 UB 布局(`csrc/kernels/beta_decay.h` 的 `BetaDecay::Init`)

数据流:GM(一行 `num_v_heads` 个元素)→ UB → 转 fp32 向量计算 → 转回 Dtype → GM。每行数据量极小(16 个头),一次一行,不做 k 切块。GM/UB 操作数为裸 `__gm__`/`__ubuf__` 指针(成员直接持有),fp32-gated 路径(A_log/dt_bias/g 的 native 视角)通过对同一基址的 `reinterpret_cast` 以 float 读写;各使用点经 `csrc/kernels/kernel_macro.h` 的 `UbView`/`GmView` 绑定视图(tensor 位置保持编译期常量)。

UB 缓冲(全部按 `DIV_ROUND_UP(num_v_heads * sizeof, 256) * 256` 对齐分配):

| 缓冲 | dtype | 用途 |
|---|---|---|
| conv_b / conv_a / conv_A_log / conv_dt_bias | Dtype(非 fp32 时) | GM 搬入的原始 dtype 中转 |
| b_buf / a_buf / A_log_buf / dt_bias_buf / beta_buf / g_buf | float | fp32 计算缓冲 |
| ones_buf | float | 常量 1,供 `vdiv` 求倒数(sigmoid 用 1/x) |

`rowBytes = num_v_heads * sizeof(Dtype)`(每行真实字节数;GM↔UB 搬运按字节精确执行,32B 整数倍走块搬运、非整数倍走对齐字节搬运——历史版本用 `num = ceil(num_v_heads * sizeof(Dtype) / 32)` 作为 32B 块数搬运,窄行会越界写相邻存储,已随 issue #75 修正)。`calcRepeat = ceil(num_v_heads * sizeof(float) / 256)`(向量 repeat 数,按 fp32 计算缓冲的包络推导——所有 Level-0 向量指令都在 fp32 缓冲上执行、每 repeat 消费 8 块 256B;历史版本按窄侧块数 `ceil(num / 8)` 推导,fp16/bf16 且 num_v_heads > 64 时包络减半致尾窗永不执行,已随 issue #69 修正)。

### 多 Block 并行

按行轮转:`for (i = 0; i < bsz * seqlen; i++) { if (i % block_num != block_idx) continue; ... }`(`csrc/kernels/beta_decay.h` 的 `BetaDecay::Beta` 与 `BetaDecay::Decay`,关键字 `i % block_num`),每个 AIV 处理自己份额的 token 行。A_log / dt_bias / ones 只加载一次(Decay 中 A_log、dt_bias 在行循环外,见 `BetaDecay::Decay`)。

### 流水线同步

由于每行数据量小、搬运与计算交替密集,采用逐行 MTE2/MTE3 事件握手 + `PipeBarrier`:

- 搬入前 `SetFlag<HardEvent::MTE3_MTE2>` / `WaitFlag` 确保上一次 GM 写出完成、UB 缓冲可复用(`csrc/kernels/beta_decay.h` 的 `BetaDecay::Beta`,关键字 `SetFlag<HardEvent::MTE3_MTE2>`);
- `CopyGmToUbufAligned` + `PipeBarrier<PIPE_MTE2>` + `MTE2→V` 事件等待数据就绪(`csrc/kernels/beta_decay.h` 的 `BetaDecay::Beta`,关键字 `CopyGmToUbufAligned(UbView(b_buf`);
- 计算完 `V→MTE3` 事件后写出,`PipeBarrier<PIPE_MTE3>` 收尾(`csrc/kernels/beta_decay.h` 的 `BetaDecay::Beta`,关键字 `CopyUbufToGmAligned(GmView(beta + bOffset)`);

fp32 直接在计算缓冲上搬运;fp16/bf16 先搬入 conv 缓冲再 `Cast`(f16/bf16→fp32,`RoundMode::CAST_NONE`)转 fp32,输出前反向转换按 dtype 选模式(fp16 用 `CAST_NONE`、bf16 用 `CAST_RINT`——两者同义 round-to-nearest-even,分派原因是 dav_c220 无 f32→bf16 的 `CAST_NONE` 指令实现,见 kernel_macro.h `ConvertOutput` 注释)。

### 关键计算步骤

**Beta()**(`csrc/kernels/beta_decay.h` 的 `BetaDecay::Beta`),对每行 b:

1. `Muls(-1.0)` → `Exp` → `Adds(1.0)`:得 `1 + e^-x`;
2. `Div(b_buf, ones_buf, b_buf)`:sigmoid(x) = 1 / (1 + e^-x)(用 ones_buf 做被除数实现求倒);
3. 写回 `beta`。

**Decay()**(`csrc/kernels/beta_decay.h` 的 `BetaDecay::Decay`):

1. 循环外:A_log 搬入转 fp32 → `Exp` → `Muls(-1.0)` 得每头 `-exp(A_log)`(`csrc/kernels/beta_decay.h` 的 `BetaDecay::Decay`,关键字 `Exp<float, false>(A_log_buf`);dt_bias 搬入转 fp32 备用;
2. 对每行 a:`Add(a + dt_bias)` → `Exp` → `Adds(1.0)` → `Ln`:softplus(x) = ln(1 + e^x)(`csrc/kernels/beta_decay.h` 的 `BetaDecay::Decay`,关键字 `Ln<float, false>(a_buf`);
3. `Mul` 乘上 `-exp(A_log)`:得 g,写回(`csrc/kernels/beta_decay.h` 的 `BetaDecay::Decay`,关键字 `Mul<float, false>(a_buf, a_buf, A_log_buf`)。

### 边界处理

- `num_v_heads` 非 32B 块整数倍时按 `rowBytes` 做字节精确搬运,不再向上取整多写(历史版本按 32B 块搬运会越界覆盖相邻 `g`/`beta` 存储,issue #75 修复);向量计算 `calcRepeat` 覆盖有效元素;
- bsz × seqlen 不是 block_num 整数倍时轮转条件自然跳过空闲核;
- 每行元素数(num_v_heads)的支持范围由 host 侧 envelope 守卫界定(`csrc/kernels/kernel_param.h` 的 `BETA_DECAY_MAX_V_HEADS`,`csrc/op.cpp` 的 `XliteOpBetaDecay` fail-fast):上限 5120 为 fp16/bf16 布局 11 个 UB 槽位字节预算(184320B)的零 padding 整角,原始 dav_c220 184KB TPipe 边界实际允许到 5184,取 5120 保守;`calcRepeat` 可以大于 1,Cast 的 repeat stride 已按规范值寻址(issue #69)。

### AscendC 迁移注记(路线 A)

本算子已按路线 A 完成 CCE 内联 API → AscendC 迁移:函数骨架、UB 布局、逐行事件编排逐字节保持,仅替换调用表面(`set_atomic_none`→`SetAtomicNone`、`copy_gm_to_ubuf`/`copy_ubuf_to_gm`→`DataCopy`(块参数形态)、`CopyGmToUbufAligned`/`CopyUbufToGmAligned`→直调共享 helper(张量化签名;现调用点从裸 `__gm__`/`__ubuf__` 指针经 `GmView`/`UbView` 构造视图传入)、`vector_dup`→`Duplicate`、`vmuls/vexp/vadds/vdiv/vadd/vln/vmul`→`Muls/Exp/Adds/Div/Add/Ln/Mul`、`set_flag`/`wait_flag`/`pipe_barrier`→`SetFlag`/`WaitFlag`/`PipeBarrier`;入口 `set_mask_norm`+`set_vector_mask` 两行紧跟 `SetAtomicNone()`(legacy 内建形式)。掩码发射现为 Level-0 false 形态:sigmoid/softplus 全链 `Muls/Exp/Adds/Div/Add/Ln/Mul` 及 `Duplicate`/`Cast` 均为 `isSetMask=false`(携 `fullMask` 读入口 pin 的全窗,repeat 仍取 `calcRepeat` × 每 repeat lane 数的包络,不再逐调用发 count-mode 掩码指令;本核无部分窗算子,pin 全程有效)。本次迁移捆绑更新共享调试头 [debug.h](../../../csrc/kernels/debug.h) 中仅有的 2 处 `pipe_barrier(PIPE_ALL)` → `PipeBarrier<PIPE_ALL>()`(1:1 平移,位于 `XLITE_KERNEL_DEBUG` 死分支内,编译行为不变,所有 include 它的内核受益)。迁移期 GM/UB 操作数曾短暂改用 `GlobalTensor`/`LocalTensor` 成员(含 A_log/dt_bias/g 的 fp32 三视图),现已回归裸指针成员 + 使用点 `UbView`/`GmView` 视图;block 几何按 CANN 重命名回归 `block_idx`/`block_num` 原生全局量(int64_t,算术语义不变)。窄行 GM↔UB 搬运现为 `CopyGmToUbufAligned`/`CopyUbufToGmAligned(..., rowBytes)` 字节精确形态(见边界处理,issue #75)。

`vconv_f162f32`/`vconv_bf162f32`/`vconv_f322f16`/`vconv_f322bf16r` 采用 CANN `Cast` 混合位宽规范 repeat stride(位宽不同时每 repeat 按宽类型计 64 个元素:f32 侧 8 块、f16/bf16 侧 4 块),以 Level-0 `Cast` 形态(全掩码 + 显式 repeat)发射以复用入口 pin 的全窗掩码——count 形态会逐调用重发掩码编程。历史版本曾用对称 `1,1,8,8`,fp16/bf16 侧每 repeat 前进 128 元素,致 `calcRepeat > 1`(历史窄侧包络公式下即 num_v_heads > 128)时头 [64,128) 未写入(垃圾输出),已修复为规范 stride(issue #69;`calcRepeat == 1` 时 stride 参数无效,在役形状行为逐位不变)。fp32 一元/二元指令 stride 均为规范连续值,Level-0 false 形态(读入口 pin 全窗、repeat 取包络)与之逐位一致。

### 片上缓冲分配与占用汇总(AIV UB)

`BetaDecay::Init`(`csrc/kernels/beta_decay.h` 的 `BetaDecay::Init`)为纯 AIV 算子(向量核守卫为 `#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)` 双架构形式),片上缓冲只有 UB:自偏移 0 手工累加排布,非 fp32 路径先放 4 个原始 dtype 中转缓冲(conv_b/conv_a/conv_A_log/conv_dt_bias),随后是 7 个 fp32 计算缓冲(b_buf/a_buf/A_log_buf/dt_bias_buf/beta_buf/g_buf/ones_buf),每个槽位按 `DIV_ROUND_UP(num_v_heads*sizeof, 256)*256` 字节做 256B 粒度对齐。硬件容量基准(910B/dav C220,NpuArch 2201):UB 192KB(`csrc/kernels/kernel_param.h` 的 `UB_SIZE`);无 L1/L0A/L0B/L0C 占用。dtype 记法:Dtype 为 b/a/A_log/dt_bias 元素类型,实例化 fp16/bf16(2B,多 4 个 conv 中转槽位)与 fp32(4B,GM 直接搬入 fp32 计算缓冲)两档,下表给两列;`beta_decay_native_*` 变体(按真实 dtype 读 fp32 的 A_log/dt_bias,见下章)复用同一布局。典型配置:num_v_heads=16(RWKV 类模型 v head 数,每次处理元素数即 16)。

**AIV UB(容量 192KB)**

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | fp16/bf16 占用(B) | fp32 占用(B) |
|---|---|---|---|---|---|---|
| `conv_b` | `num_v_heads` 个 Dtype | Dtype | 1(事件 ID0;兼输出回转) | `DIV_ROUND_UP(num_v_heads*sizeof(Dtype), 256)*256` | 256 | — |
| `conv_a` | `num_v_heads` 个 Dtype | Dtype | 1(事件 ID0;兼输出回转) | 同上 | 256 | — |
| `conv_A_log` | `num_v_heads` 个 Dtype | Dtype | 1(循环外一次) | 同上 | 256 | — |
| `conv_dt_bias` | `num_v_heads` 个 Dtype | Dtype | 1(循环外一次) | 同上 | 256 | — |
| `b_buf` | `num_v_heads` 个 float | float | 1(事件 ID0) | `DIV_ROUND_UP(num_v_heads*4, 256)*256` | 256 | 256 |
| `a_buf` | `num_v_heads` 个 float | float | 1(事件 ID0) | 同上 | 256 | 256 |
| `A_log_buf` | `num_v_heads` 个 float | float | 1(常驻) | 同上 | 256 | 256 |
| `dt_bias_buf` | `num_v_heads` 个 float | float | 1(常驻) | 同上 | 256 | 256 |
| `beta_buf` | `num_v_heads` 个 float | float | 1(保留占位,当前未用) | 同上 | 256 | 256 |
| `g_buf` | `num_v_heads` 个 float | float | 1(保留占位,当前未用) | 同上 | 256 | 256 |
| `ones_buf` | `num_v_heads` 个 float | float | 1(常量 1) | 同上 | 256 | 256 |
| **合计** | | | | | **2816** | **1792** |

**占用汇总**(vs 硬件容量):

| 存储级 | 硬件容量 | fp16/bf16 占用 | 占比 | fp32 占用 | 占比 |
|---|---|---|---|---|---|
| UB | 192 KB | 2816 B | 1.4% | 1792 B | 0.9% |

要点:

- 占用可忽略(16 头时 2816/1792 B,占比 ≤1.4%),UB 从不是本算子的瓶颈;全部槽位按 256B 粒度对齐,16 头时每槽恰 256B——槽位数量(fp16/bf16 共 11 个、fp32 共 7 个)而非行宽主导占用,num_v_heads 再小也是每槽 256 B;
- **`beta_buf`/`g_buf` 为保留占位**:Init 分配但当前计算路径未使用——Beta/Decay 的结果分别经 b_buf→conv_b、a_buf→conv_a 舍回原 dtype 后写 GM(见上文关键计算步骤),两槽位属冗余布局;
- fp16/bf16 路径比 fp32 多 4 个 conv 中转槽位(共 1024 B);fp32 及 native 变体读 fp32 的 A_log/dt_bias 时经字节粒度 `DataCopy`/`DataCopyPad` 直达 fp32 缓冲,conv 槽位仍分配但闲置;
- host 侧 envelope 校验(`csrc/op.cpp` 的 `XliteOpBetaDecay`,issue #69):`num_v_heads` 超过 5120(`csrc/kernels/kernel_param.h` 的 `BETA_DECAY_MAX_V_HEADS`)直接抛 `runtime_error`,防 UB 布局静默溢出。

## FP32 native gate 变体

当 activation 为 BF16/FP16 且 g 输出为 FP32 时，host 选择 `beta_decay_native_*`。
beta 保留 activation dtype；A_log 和 dt_bias 可分别为 activation dtype 或 FP32，
按真实 dtype 读取。原同精度入口保留，FP32 activation 使用原 FP32 实例。
`tests/kernels/test_beta_decay.py` 的 `test_beta_decay_native` 覆盖这些组合。

## dav_c310（A5）Reg-base VF 计算路径

issue #47 T4：dav_c310（3510）上，Beta() 的 sigmoid 链与 Decay() 的门控链/softplus 行链由 membase 形态（每 op UB 往返 + 逐 op `PipeBarrier`）改写为 Reg-base Vector Function（`__simd_vf__` + `asc_vf_call` 同步直调），中间量全部驻留寄存器。全部新代码在 `csrc/kernels/beta_decay.h` 内以 `#if __NPU_ARCH__ == 3510` 守卫；2201 路径（含 issue #69 的 Cast stride/envelope 修复）逐字保留，2201 .text 零变化（同路径 A/B manifest 全等实证）。

五个 VF 模板函数（编译期 dtype 臂）：

| VF | 替换的 membase 段 | 说明 |
|---|---|---|
| `BetaSigmoidVF` | Beta() 入口 Cast + Muls/Exp/Adds/Div 链 + 出口 Cast | sigmoid 整链寄存器驻留；ones 分子改为 `Reg::Duplicate` 寄存器常量，`ones_buf` 暂存退役（槽位保留以保持 A/B 单变量）；fp16/bf16 的 dtype↔fp32 Cast 对以 UNPACK/PACK 位宽链范式内联（`DIST_UNPACK_B16` 加载 + `Cast` trait 加宽/收窄 + `DIST_PACK_B32` 存储） |
| `DecayGateVF` | Decay() A_log 入口 Cast + Exp + Muls(-1) | 每头 -exp(A_log)；fp32 输入原地（A_log_buf），16-bit 输入从 conv_A_log 解包加宽 |
| `CastWidenVF` | Decay() dt_bias 入口 Cast | 仅 16-bit 路径（fp32/native-fp32 输入直达 fp32 槽位） |
| `DecayRowF32VF` | Decay() 行入口 Cast + Add/Exp/Adds/Ln/Mul 链 | g 输出为 fp32 的臂（fp32 行 + native fp32 gate）：结果写 a_buf 供 `CopyUbufToGmAligned` |
| `DecayRowNarrowVF` | 同上 + 出口 Cast | 16-bit plain-dtype 输出臂：整链（加宽、softplus、收窄）在 conv_a 槽位上原地寄存器驻留，a_buf 往返与两个 Cast barrier 全部省去 |

关键实现约束：

- **位宽转换链范式**：链上最宽类型（float）决定掩码格式与每迭代 lane 数（64）；16-bit 端用 `DIST_UNPACK_B16`（每个 16-bit lane 占一个 32-bit 槽）加载、`DIST_PACK_B32` 存储；加宽 trait round/sat 为 UNKNOWN，收窄 trait `CAST_RINT`（与 membase 出口 `Cast<Dtype, float>` 的 RNE 一致——fp16 侧 membase 传 CAST_NONE，Reg 层映射到同一条 RNE 指令）。窄侧与 fp32 侧指针均按 64 元素/repeat 步进。
- **寻址采用裸指针步进**（`srcAddr + i * 64`，CANN `CastIntrinsicsImplVF` 同款）：repeat>1 时 `CreateAddrReg` 的 index/stride 组合在 3510 的 vag 内建上只携带单一 stride、index 被丢弃（camodel 实证 heads=192 时第二个 repeat 窗口寻址错误、g 链失败；改指针步进后全绿）。注意与 silu_and_mul 先例的差异：silu 的同 dtype 单 AddrReg 形态可用，本算子混合 dtype 双 AddrReg 形态不可用。
- **硬件循环形态**：`uint16_t` 归纳、步进 +1、循环内无跳转（dtype 臂与输出臂均为 `if constexpr` 编译期选择；membase 的 gFp32 运行期输出分支在调用点选模板实例）；尾 repeat `UpdateMask<float>(remain)` 掩码关闭。
- **数值 parity**：`Reg::Div` 与 membase `Div` 降低到同条 vdiv（issue #57 误差两路径共享）；Exp/Ln 在 FTZ 构建下同条 vexp/vln（dav_3510 impl 头实证，membase 默认 config INTRINSIC 在 FTZ 下映射到 PRECISION_1ULP_FTZ_FALSE 分支）。
- **同步编排**：`asc_vf_call` 为同步直调，VF 指令按程序序进 V 管线——既有 `WaitFlag<MTE2_V>`（VF 载入前）/`SetFlag<V_MTE3>`（VF 存储后）握手对 VF 同样成立，逐行 MTE2/MTE3 事件编排不变。
- **RegTensor 配额**：单 VF 内 ≤8 个（含链上中间量与 side-input），远离 32 上限。

验证（本机 A3 无 A5 卡；camodel 终点 + 2201 零变化 + 910B 回归 + 950 编译）：

1. 2201 .text 零变化：同路径 A/B 构建设备符号 md5 manifest 全等（318/318）；
2. 910B pytest：`tests/kernels/test_beta_decay.py` 321/321 全绿（含 #69 边界与守卫负例）；
3. 950 交叉编译：exit 0 零 error；
4. camodel 对拍：15 用例（3 dtype × {h16 单行, h192 单行, h192 多行, h16 多行} + native fp32-gate 3 组合）全 PASS；期间发现并修复 VF 混合 dtype 双 AddrReg 寻址回归（membase 基线全绿、VF 失败 → 定位 → 指针步进修复 → VF 全绿）。

A5 实机复验（用户执行）：`pytest tests/kernels/test_beta_decay.py` 全量 + `tests/perf/beta_decay.py` msprof before/after（基线树与 VF 树同参数各一轮，`msprof --delay=8 --duration=5 python tests/perf/beta_decay.py -T 10`，导出 timeline 后按 kernel 名对比时长与 veccore busy）。
