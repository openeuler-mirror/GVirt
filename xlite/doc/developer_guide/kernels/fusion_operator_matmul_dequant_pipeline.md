# fusion_operator_matmul_dequant_pipeline

## 功能概述

W8A8 量化矩阵乘与反量化的**跨核流水融合算子**：单个 MIX kernel 内 AIC（Cube）核计算 `matmul + fixpipe 反量化`（int8×int8 → int32 累加 × deqScale → fp16 中间结果写 GM），AIV（Vector）核逐 tile 等待 AIC 通知后将 fp16 中间结果反量化为 bf16（`out[i,:] = fp16中间[i,:] * outScale[i]`，outScale 可选）并原地写回同一 GM buffer。数学上等价于串行路径 `matmul_dequant → dequant`（`csrc/op.cpp` 的 `XliteOpMatmulDeQuant` 中 fallback 串行分支，关键字 `XliteOpMatmul` → `XliteOpDeQuant`），目的是让不同 AIC block 的 matmul 与 dequant 在时间上重叠（block b 的 AIV 做 dequant 时，block c 的 AIC 还在算 matmul），省去第二个 kernel 的 launch 与全量 GM 往返等待。

## 输入输出参数

kernel 入口（`csrc/kernels/fusion_operator_matmul_dequant_pipeline.h` 的 `fusion_operator_matmul_dequant_pipeline_##dtype`，由宏 `FUSION_OPERATOR_MATMUL_DEQUANT_PIPELINE_FUNC_DEFINE` 定义）：

```cpp
fusion_operator_matmul_dequant_pipeline_##dtype(x, weight, out, bias, weightScale,
                                                outScale, num, m, n, k, weightNz,
                                                transposeWeight, m0, n0, k0)
```

| 参数 | 方向 | Shape | Dtype | 说明 |
|------|------|-------|-------|------|
| x | 输入 | [M, K]（ND，行主序） | int8 | 已量化的激活矩阵 A |
| weight | 输入 | [N, K]（ND）或 NZ；transpose 时 [K, N] | int8 | 权重矩阵 B，语义同 matmul 的 y |
| out | 输入输出（原位） | [M, N] | bfloat16 | AIC 先写 fp16 中间结果（低 16bit 视图），AIV 原地转 bf16 覆盖；fp16/bf16 同为 2 字节，原地安全。host 侧**不做** `View(FP16)`/`View(BF16)` 切换（`csrc/op.cpp` 的 `XliteOpFusionOperatorMatmulDequantPipeline`） |
| bias | 输入（可选） | [N] | int32 | Mmad bias 表，传空 tensor 时 `hasBias=false` |
| weightScale | 输入（可选） | [2N] | float32（偶数位为 scale、奇数位补 0，即 uint64 视角的 fp32 流） | fixpipe 反量化 scale，约定同 matmul 的 deqScale |
| outScale | 输入（可选） | [M] | float32 | per-token（行）缩放，AIV 侧 vmuls 使用；传空 tensor 时跳过乘法 |
| num | 输入（可选） | [1] | int32 | 动态 token 数指针（pnumTokens），取 min(*num, M)；传空 tensor 时用 M |
| m, n, k | 标量 | - | uint64_t | GEMM 维度，host 侧 `n = transpose ? weight.shape[1] : weight.shape[0]`（`csrc/op.cpp` 的 `XliteOpFusionOperatorMatmulDequantPipeline`，关键字 `n = transpose ? weight.shape[1]`） |
| weightNz / transposeWeight | 标量 | - | uint64_t | 同 matmul 的 nz / transpose |
| m0, n0, k0 | 标量 | - | uint64_t | host 侧 `PickMatmulTiling` 自动选择的分块（`csrc/op.cpp` 的 `XliteOpFusionOperatorMatmulDequantPipeline`，关键字 `PickMatmulTiling`），与独立 matmul 完全同一策略 |

Python 调用方式（`tests/kernels/test_fusion_operator_matmul_dequant_pipeline.py` 的 `run_case`，调用 `fusion_operator_matmul_dequant_pipeline`，关键字 `fused_out`）：`fusion_operator_matmul_dequant_pipeline(rt, x, weight, out, bias, scale, weight_nz, transpose, out_scale, num)`。`weight_nz` 已废弃并将被移除：传入值被忽略，`weight` 的 FRACTAL_NZ 存储格式由 `InitXTensor` 自动检测（host 侧取 `weight.nz` 传入 kernel，见 `csrc/op.cpp` 的 `XliteOpFusionOperatorMatmulDequantPipeline`，关键字 `const bool weightNZ`）。host 侧 `XliteOpFusionOperatorMatmulDequantPipeline`（`csrc/op.cpp` 的 `XliteOpFusionOperatorMatmulDequantPipeline`）做 dtype/shape/参数完整性校验后直接 launch，不经过任何 dtype 视图转换。

模型路径开关：`XliteOpMatmulDeQuant`（`csrc/op.cpp`）按 shape **自动**决定走融合还是串行路径，不再由环境变量控制。判定条件为收益门限 `FusedMatmulDeQuantBeneficial(m, k, dynQuant)`（替代原 `XLITE_FUSED_DENSE_W8A8` 全局开关，门限来自 910B3 气泡校准的单算子收益实测——融合 MIX 核有 ~3µs 固定气泡，小 shape 收益为负；实现位于 `csrc/auto_tuner.cpp` 的 `FusedMatmulDeQuantBeneficial`）：`m ≥ 8192` 恒融合；动态量化（outScale 非空，per-token dequant）时 `m ≥ 6144 && k > 2048` 融合；静态量化时 `m ≥ 6144 && k ≥ 1024` 融合。此外 `XliteOpMatmulDeQuant` 的门控还要求 `in/out` 均为 2D 且 `weightScale` 非空（fixpipe 反量化是该融合路径的固定组成）。

门限不满足即走串行 `matmul_dequant → dequant` fallback。

## 支持的数据类型

| Dtype（x/weight） | bias | out | 实例化文件 | kernel 符号 |
|------|------|------|------|------|
| int8_t | int32_t | bfloat16（kernel 内先 half 后 bfloat16） | `csrc/kernels/fusion_operator_matmul_dequant_pipeline_int8_t.cpp` | `fusion_operator_matmul_dequant_pipeline_int8_t` |

模板实例化为 `FusionMatmulDequantPipeline<int8_t, int32_t, half>`（`csrc/kernels/fusion_operator_matmul_dequant_pipeline.h` 的宏 `FUSION_OPERATOR_MATMUL_DEQUANT_PIPELINE_FUNC_DEFINE`，关键字 `FusionMatmulDequantPipeline<dtype, int32_t, half>`）。kernel 任务类型 `KERNEL_TYPE_MIX_AIC_1_2`（同宏，关键字 `KERNEL_TYPE_MIX_AIC_1_2`）：每个物理 block = 1 个 AIC + 2 个 AIV，AIC 与 AIV 同时执行同一 kernel 代码，靠 `__DAV_C220_CUBE__ || __DAV_C310_CUBE__` / `__DAV_C220_VEC__ || __DAV_C310_VEC__`（CANN 双架构守卫）宏分成两条路径。

## 实现原理

### 整体结构

`FusionMatmulDequantPipeline` 是一个薄编排层（`csrc/kernels/fusion_operator_matmul_dequant_pipeline.h` 的 `FusionMatmulDequantPipeline` 类），内部按核型持有不同 subOp：

- **AIC 路径**：`Matmul<int8_t, int32_t, half>` 子算子（复用独立 matmul 全部实现，含 bias/deqScale fixpipe 路径），外加一行跨核通知；
- **AIV 路径**：`Dequant<half>` 子算子（复用独立 dequant 的 fp16→bf16 行处理），外加 tile 映射改造与跨核等待。

两侧 subOp 的其余细节（L1/L0 布局、UB 布局、行内流水）见 [matmul.md](matmul.md) 与 [dequant.md](dequant.md)，本文只描述融合编排层。

### tiling：AIC 与 AIV 的行块配对

host 传入的 `m0/n0/k0` 与独立 matmul 完全一致（`PickMatmulTiling`，`csrc/op.cpp` 的 `XliteOpFusionOperatorMatmulDequantPipeline`，关键字 `PickMatmulTiling`）。AIC 侧直接以 `(m0, n0)` 划分 tile：`tileCount_AIC = ceil(m/m0) * ceil(n/n0)`（`csrc/kernels/matmul.h` 的 `Matmul::TaskTilesInit`，关键字 `mLoop = DIV_ROUND_UP(m, m0)`）。

AIV 侧行块减半：`Init` 中 `m0_aiv = m0 / GetTaskRatio()`（taskRatio=2，`csrc/kernels/fusion_operator_matmul_dequant_pipeline.h` 的 `FusionMatmulDequantPipeline::Init`，AIV 分支关键字 `m0 / GetTaskRatio()`），即一个 AIC m-tile 的 `m0` 行对半分给同组的 2 个 AIV。AIV 的 tile 总数为 AIC 的 2 倍：`mTiles = ceil(m / (m0_aiv*2)) * 2`、`nTiles = ceil(n/n0)`（`csrc/kernels/dequant.h` 的 `Dequant::TaskTilesInit`，关键字 `mTiles = DIV_ROUND_UP`），`tileCount_AIV = mTiles * nTiles = 2 * tileCount_AIC`。

### 跨核同步与锁步 tile 映射（核心机制）

物理配对由硬件 flag 语义决定：`KERNEL_TYPE_MIX_AIC_1_2` 下 AIC block b 的 `CrossCoreSetFlag<0x2, PIPE_FIX>` 只唤醒同组的 AIV `2b` 与 `2b+1`。两侧调度循环以**扁平 worker id** 统一起跑（`csrc/kernels/fusion_operator_matmul_dequant_pipeline.h` 的 `FusionMatmulDequantPipeline::Run`，关键字 `for (int64_t tileIdx = block_idx * GetTaskRatio() + GetSubBlockIdx()`）——AIC 侧 `GetTaskRatio()=1`、`GetSubBlockIdx()=0`，id 即裸 `block_idx`；AIV 侧 id = `block_idx*2 + sub`（即 `get_block_idx()*2 + get_subblockid()` 的裸块几何展开）：

```cpp
worker = block_idx * GetTaskRatio() + GetSubBlockIdx();   // AIC: b；AIV: 2b+sub
for (t = worker; t < tileCount; t += block_num * GetTaskRatio())   // AIC 步长 N，AIV 步长 2N
```

任意一轮迭代中 AIV t 与 AIC `a = t/2` 严格同物理 block、同轮次（**锁步**）。因此 AIV 的 tile 分解（`csrc/kernels/dequant.h` 的 `Dequant::RunTileByIdx`，fused 分支关键字 `aicIdx = idx >> 1`）必须先把线性索引映射到 AIC tile 再选行半块：

```cpp
aicIdx = idx >> 1;                          // 对应的 AIC tile 线性序
sub    = idx & 1;                           // 组内第几个 AIV → 负责哪个行半块
mIdx   = (aicIdx / nTiles) * 2 + sub;       // AIV 行块编号（行方向粒度是 m0/2）
nIdx   = aicIdx % nTiles;                   // 列块与 AIC tile 相同
```

`rowOffset = mIdx * m0_aiv` 恰为该 AIC m-tile 的第 sub 个半块。这样保证 **AIV 等待 flag 的核（block t/2）与写它所读数据的核是同一个**。若直接用独立模式的线性化 `mIdx = idx/nTiles`，会产生"等 A 核信号、读 B 核数据"的错位（历史上 15/24 case 失败、稀疏漂移坏点的 root cause，修复见 `csrc/kernels/dequant.h` 的 `Dequant::RunTileByIdx`，fused 分支关键字 `aicIdx = idx >> 1`）。

每个 tile 的同步时序（`csrc/kernels/fusion_operator_matmul_dequant_pipeline.h` 的 `FusionMatmulDequantPipeline::RunTileByIdx`，关键字 `CrossCoreSetFlag`/`CrossCoreWaitFlag`）：

- **AIC**：`subOp.RunTileByIdx(tileIdx)` 完成（含 `CopyToGmWithDequant` 把 fp16 结果写 GM）后执行 `CrossCoreSetFlag<0x2, PIPE_FIX>(C2V_CROSS_CORE_FLAG)`（模板参数 0x2 为 ffts 同步模式 modeId——MIX 子块同步，AIC↔AIV 双向通用；实参才是 flagId=8，`csrc/kernels/fusion_operator_matmul_dequant_pipeline.h` 的 `C2V_CROSS_CORE_FLAG` 宏）。通知指令挂在 FIX 管线队列尾，天然排在 CopyToGm 之后发出——被唤醒的 AIV 看到的 GM 数据必然已落地，无需额外的标量流等待；
- **AIV**：`CrossCoreWaitFlag<0x2>(C2V_CROSS_CORE_FLAG)` 阻塞至同组 AIC 的通知（模板参数与 set 侧配对，均须显式写 0x2——`CrossCoreWaitFlag` 省略模板参数会落到默认 mode 0），再执行 `subOp.RunTileByIdx(tileIdx)`（GM fp16 → UB → vconv/vmuls/vconv → GM bf16，见 [dequant.md](dequant.md)）。

**V2C 反压（flag 9，批粒度回执）**：AIC 的 C2V set 领先 AIV wait 过多时，单一 ffts flag 槽位会被连续 set 併发吞掉，尾部 AIV 的 wait 永远等不到新 set，kernel 以 AI Core "timeout or trap" 挂死（!609 dense 侧故障形态，!654 引入同款 ack 修复）。为此反方向增加 `V2C_CROSS_CORE_FLAG=9`：AIV 每处理 `V2C_SYNC_INTERVAL=4` 个 tile 补一个 `CrossCoreSetFlag<0x2, PIPE_MTE2>(V2C_CROSS_CORE_FLAG)`（挂 MTE2 队列，待该批原位 FP16 视图的 GM 读回全部落地后才发出，数据已被消费）；AIC 在自身 `tilesProcessed` 每 4 个且 ≥ `FUSION_PIPELINE_DEPTH×4` 时先 `CrossCoreWaitFlag<0x2>(V2C_CROSS_CORE_FLAG)` 再算下一 tile（同步延迟 `FUSION_PIPELINE_DEPTH=1` 个周期启动），C2V set 流对 AIV wait 消费流的超前由此钳在约 `V2C_SYNC_INTERVAL×(FUSION_PIPELINE_DEPTH+1)`（=8）个 tile 内。主循环结束后 `FusionMatmulDequantPipeline::DrainBatchedV2CSync` 消化剩余 `FUSION_PIPELINE_DEPTH` 个回执，保证两侧 set/wait 计数平衡。

flagId 8/9 的选择避开了 matmul（EVENT_ID0-5）与 dequant（EVENT_ID0-1）内部已占用的事件号；跨核 flag 是独立的 16 个编号空间（CANN ffts 消息按 `flagId & 0xf` 编码），与核内 `set_flag/wait_flag` 不冲突。modeId 则与 flagId 无关：MIX 块内跨核同步统一走 0x2（子块同步模式）。

### 数据流总览

```text
AIC block b:  x,y GM --MTE2--> L1 --MTE1--> L0A/L0B --Mmad--> L0C(int32)
              --FIX: ×deqScale(VDEQF16)--> GM[out 的 fp16 视图, tile (mIdx_aic, nIdx)]
              --CrossCoreSetFlag<0x2, PIPE_FIX>(8)-->
              （每 4 tile 先 CrossCoreWaitFlag<0x2>(9) 反压，见下文 V2C）
AIV 2b/2b+1:  CrossCoreWaitFlag<0x2>(8)
              GM fp16 半块 --MTE2--> UB --V: vconv_f162f32--> --V: vmuls(outScale)-->
              --V: vconv_f322bf16r--> UB bf16 --MTE3--> GM[out 同一地址, 原位覆盖]
              （每 4 tile 补 CrossCoreSetFlag<0x2, PIPE_MTE2>(9) 回执）
```

流水收益：block b 的 AIV 做 dequant 时，其它 block 的 AIC 仍在算 matmul，两类工作跨核重叠；相比串行两 kernel，省去第二次 launch 与"全量 matmul 完成后才能开始 dequant"的全局串行点。

### 边界处理

- **m0 为奇数或 m0 < 2**：AIV 的 `m0/GetTaskRatio()` 下限保护为 1（`csrc/kernels/fusion_operator_matmul_dequant_pipeline.h` 的 `FusionMatmulDequantPipeline::Init`，关键字 `m0 / GetTaskRatio() == 0 ? 1`），此时 AIC/AIV 行块粒度不再严格 1:2，配对假设退化（当前 host 侧 `PickMatmulTiling` 产生的 m0 恒为 ≥32 的偶数，该分支仅防御）；
- **tileCount 为奇数**：`mTiles` 公式 `ceil(m/(m0_aiv*2))*2` 强制 AIV 行块成对（needPad 语义，`csrc/kernels/dequant.h` 的 `Dequant::TaskTilesInit`，关键字 `fusion operator need AIC_tilecount:AIV_tilecount=1:2` 注释），多余的空 tile 在 `RunTileByIdx` 的越界检查（`csrc/kernels/dequant.h` 的 `Dequant::RunTileByIdx`，关键字 `skip when tile out of range`）中直接返回，不会死等没有任务的 AIC flag；
- **尾部行列**：AIC 侧 `mActual/nActual` + 分形 pad（见 matmul.md）；AIV 侧 `actualRows = min(m-rowOffset, m0_aiv)`、`localCols = min(n-colOffset, n0)`（`csrc/kernels/dequant.h` 的 `Dequant::RunTileByIdx`，关键字 `actualRows = MIN`），行内列尾块按 2D DMA 的 32B 块契约分组搬运（`colChunk`/`strideGap`/`padGap` 以 32B 块为单位，`csrc/kernels/dequant.h` 的 `Dequant::RunTile`，见 dequant.md）；
- **num 动态 token**：`pnumTokens` 非空时 AIV 的 m 收缩为 min(*num, m)（`csrc/kernels/dequant.h` 的 `Dequant::TaskTilesInit`，关键字 `pnumTokensValue < m`），跳过 padding 行。

### 片上缓冲分配与占用汇总（AIC L1/L0A/L0B/L0C、AIV UB）

编排层 `FusionMatmulDequantPipeline`（`csrc/kernels/fusion_operator_matmul_dequant_pipeline.h` 的 `FusionMatmulDequantPipeline`）无自有片上缓冲，布局完全继承两侧子算子：AIC 侧（`__DAV_C220_CUBE__` 或 `__DAV_C310_CUBE__`）`Matmul::Init`（`csrc/kernels/matmul.h` 的 `Matmul::Init`）——L1 上 `l1aBuf`/`l1bBuf` 两对乒乓自偏移 0 累进，`l1BiasBuf`/`l1DeqScaleBuf` 逻辑位为 C1、共享 `l1bBuf[0]` 槽位，L0A（A2）/L0B（B2）/L0C（CO1）三级物理独立、各自从 0 起排；AIV 侧（`__DAV_C220_VEC__` 或 `__DAV_C310_VEC__`）`Dequant<half>::Init` 的固定 UB 布局（`csrc/kernels/dequant.h` 的 `Dequant::Init`），行块缩为 m0/GetTaskRatio()=64 不影响 UB 尺寸。MIX 块内 AIC 与 AIV 分属不同物理核，L1/L0 与 UB 互不挤占。硬件容量（910B/dav C220，NpuArch 2201，CANN 平台配置 `l0_a_size`/`l0_b_size`/`l0_c_size`/`l1_size`）：L0A 64KB、L0B 64KB、L1 512KB，L0C 总容量 128KB（`l0_c_size=131072`，16 bank × 8KB），Mmad 累加缓冲即 `TPosition::CO1` 且占满整个 L0C；AIV UB 预算取 `UB_SIZE=192KB`（`csrc/kernels/kernel_param.h` 的 `UB_SIZE`，4KB×48 bank），每个 AIV subblock 各持一份独立 UB、布局相同。

dtype 记法（宏 `FUSION_OPERATOR_MATMUL_DEQUANT_PIPELINE_FUNC_DEFINE` 固定）：AIC 侧 `Matmul<int8_t, int32_t, half>`，AIV 侧 `Dequant<half>`。典型配置取 GLM-5.1 TP16 per-rank dense W8A8 线性（`tests/performance/perf_fused_quant_matmul_dequant.py` 的 `MODEL_SIZES` 中 `dense_gate_up`：m=4096、n=1536、k=6144，dyn outScale）：host `PickMatmulTiling` 与独立 matmul 完全同一策略，产出 m0=128、n0=256、k0=128；融合门限（`csrc/auto_tuner.cpp` 的 `FusedMatmulDeQuantBeneficial`：m≥8192 恒融合，dyn 时 m≥6144 且 k>2048）保证 m 较大，m0 触顶 128。仅 int8 一个实例化，占用列取单列；占用只由分块决定，与 m/n/k 规模无关。

**AIC L1（A1/B1/C1，容量 512KB）**

| 变量 | shape（每份） | dtype | 乒乓个数 | 单份大小 | 占用（B） |
|---|---|---|---|---|---|
| `l1aBuf` | `(m0, k8TileSize)`=`(128, 8×k0)`=`(128, 1024)` | int8_t | 2（事件0/1） | `m0*k8TileSize*sizeof(Dtype)` | 262144 |
| `l1bBuf` | `(n0, k4TileSize)`=`(256, 4×k0)`=`(256, 512)` | int8_t | 2（事件2/3） | `n0*k4TileSize*sizeof(Dtype)` | 262144 |
| `l1BiasBuf` | `(n0,)`=`(256,)`，仅 bias 路径 | int32_t | 1（事件4） | `n0*sizeof(MatDtype)` | 0（与 `l1bBuf[0]` 共享槽位） |
| `l1DeqScaleBuf` | `(n0,)`=`(256,)` | uint64_t | 1（事件5） | `n0*sizeof(uint64_t)` | 0（与 `l1bBuf[0]` 共享槽位） |
| **合计** | | | | | **524288** |

**AIC L0A（A2，容量 64KB）**

| 变量 | shape（每份） | dtype | 乒乓个数 | 单份大小 | 占用（B） |
|---|---|---|---|---|---|
| `l0aBuf` | `(m0, k0)`=`(128, 128)` | int8_t | 2（事件0/1，kIdx2） | `m0*k0*sizeof(Dtype)` | 32768 |
| **合计** | | | | | **32768** |

**AIC L0B（B2，容量 64KB）**

| 变量 | shape（每份） | dtype | 乒乓个数 | 单份大小 | 占用（B） |
|---|---|---|---|---|---|
| `l0bBuf` | `(n0, k0)`=`(256, 128)` | int8_t | 2（事件0/1，kIdx2） | `n0*k0*sizeof(Dtype)` | 65536 |
| **合计** | | | | | **65536** |

**AIC L0C（CO1 区，容量 128KB）**

| 变量 | shape（每份） | dtype | 乒乓个数 | 单份大小 | 占用（B） |
|---|---|---|---|---|---|
| `l0cBuf` | `(m0, n0)`=`(128, 256)` | int32_t | 1（事件0） | `m0*n0*sizeof(MatDtype)`（Mmad 分形累加，按满 tile 计） | 131072 |
| **合计** | | | | | **131072** |

**AIV UB（每 AIV 一份，固定布局）**

`nTile = DEQUANT_N_TILE = 12288`：in（half）+tmp（f32）+out（bf16）三段共 8B/元素，两套乒乓恰好填满 192KB（`csrc/kernels/dequant.h` 的 `DEQUANT_N_TILE` 注释）。

| 变量 | shape（每份） | dtype | 乒乓个数 | 单份大小 | 占用（B） |
|---|---|---|---|---|---|
| `inUbBuf` | `(nTile,)`=12288 | half | 2（事件0/1） | `nTile*sizeof(half)` | 49152 |
| `tmpUbBuf` | `(nTile,)` | float32_t | 2（事件0/1） | `nTile*sizeof(float32_t)` | 98304 |
| `outUbBuf` | `(nTile,)` | bfloat16_t | 2（事件0/1） | `nTile*sizeof(bfloat16_t)` | 49152 |
| **合计** | | | | | **196608** |

**占用汇总**（各表占用列之和 vs 硬件容量；字节数）：

| 存储级 | 硬件容量 | 占用 | 占比 |
|---|---|---|---|
| L1（AIC） | 512 KB | 524288 B | 100% |
| L0A（AIC） | 64 KB | 32768 B | 50% |
| L0B（AIC） | 64 KB | 65536 B | 100% |
| L0C（CO1，AIC） | 128 KB | 131072 B | 100% |
| UB（AIV） | 192 KB | 196608 B | 100% |

要点：

- **AIV UB 由 `DEQUANT_N_TILE=12288` 恰好填满**（100%）：两套 in/tmp/out 乒乓共 8B/元素×2×12288=192KB，UB 是 AIV 侧唯一也是最紧的级，n 维按 12288 元素列块循环、不随 n 扩张；
- AIC 侧默认分块恰好同时顶满 L1、L0B 与 L0C CO1（同 [matmul.md](matmul.md)），L0A 半满——AIC 与 AIV 两级容量各自独立预算，跨核流水不产生挤占；
- **融合零新增缓冲**：编排层只加 `CrossCoreSetFlag/WaitFlag`（占 ffts flagId 8/9 编号空间，不占存储），两侧布局与独立 matmul/dequant 完全一致；
- `n0` 钳制（2201 256；3510 host 钳 512）与 bias/deqScale 专用区（C2 Bias Table——数据块 `C2_DATABLOCK`：2201 64B / 3510 32B，见 [matmul.md](matmul.md) 的 bias staging 说明；C2PIPE2GM fixpipe buffer 2201 2KB / 3510 deq 钳 512 列，均在 CO1 之外）同 [matmul.md](matmul.md)，是 host 分块的容量来源。
