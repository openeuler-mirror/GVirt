# gather_mla_v2（DSA 稀疏 gather 注意力融合核）

## 功能概述

DSA 大 prefill / 大 batch decode 的 tile 级融合算子：每 query 行的 gather DMA（MTE2/MTE3）与 softmax V 计算（AIV）流水交错，消除串行 gather-then-softmax 的等待。fused-only，无内部串行回退（`csrc/op.cpp` 的 `XliteOpGatherMLAV2`）；host 检查输入布局和分块约束。

## 输入输出参数

kernel 签名（`csrc/kernels/gather_mla_v2.h` 的 `GATHER_MLA_V2_FUNC_DEFINE`；host 封装 `csrc/op.cpp` 的 `XliteOpGatherMLAV2`，workspace 由调用方分配）：

```cpp
gather_mla_v2_bfloat16_t(qAbsorb, qr, kDense, peDense, pagedKCache, pagedPeCache, topkIndices,
                         qk, oAbsorb, queryStartLoc, queryLens, cachedLens, blockTables, nHeads,
                         ropeHeadDim, kvLoraRank, blockSize, batch, blockTableStride, maxSeqLen,
                         scale, topK, pagedKCacheStride, pagedPeCacheStride, compressRatio,
                         burstCopySize, zeroGm)
```

| 参数 | 方向 | Shape | Dtype | 说明 |
|---|---|---|---|---|
| qAbsorb | 输入 | `[numQueryTokens, nHeads, kvLoraRank]` | BF16 | 吸收 WUK 后的 Q latent 部分 |
| qr | 输入 | `[numQueryTokens, nHeads, ropeHeadDim]` | BF16 | Q 的 RoPE 部分 |
| pagedKCache / pagedPeCache | 输入 | `[numBlocks, blockSize, kvLoraRank]` / `[..., ropeHeadDim]` | BF16 | paged latent K / RoPE K（gather 源；两通道必须同时在场，融合核按位置绑定不换位） |
| pagedKCache / pagedPeCache（SFA-C8） | 输入 | `[numBlocks, blockSize, packedBytes]` / 空 | INT8 / — | 连续打包的 latent、PE 和 FP32 scale，行布局见 [mla_cache_c8](mla_cache_c8.md) |
| topkIndices | 输入 | `[numQueryTokens, indexTopK]` | INT32 | 每行 query 的 top-k token 下标（升序，indexer 契约；顺序任意亦可，dense 行不读） |
| kDense / peDense | workspace | `[tileWsRows, indexTopK, kvLoraRank]` / `[..., ropeHeadDim]`，`tileWsRows = XLITE_GATHER_MLA_TILE_WS_PHASES(3) × XLITE_GATHER_MLA_ROW_TILE(1) × aicNum` | BF16 | 三相位 tile dense 工作区：gather 写 tile N 到相位 `N%3`，QK 读一拍前的相位，延迟 SV 读两拍前的相位（两相位会撞：tile N-2 的 SV 会读 tile N 的 gather 写）；相位内行 `r*block_num + block_idx`（组对齐，组间不别名） |
| qk | workspace | `[aicNum × XLITE_MAX_M0 × 2, indexTopK]` | BF16 | 每核两槽乒乓（各 `XLITE_MAX_M0=128` 行，`qk[0/1]` 基址 = `qk + (block_idx [+ block_num]) × XLITE_MAX_M0 × maxSeqLen`）；QK 写入、softmax 原位覆写；行 `[nHeads, nHeads+4)` 是 softmax expBuf 停靠区（host 校验 `ROW_TILE·nHeads+4 ≤ XLITE_MAX_M0` 保证停靠不越槽，无停靠空间时 expBuf 置空走免暂存路径） |
| oAbsorb | 输出 | `[numQueryTokens, nHeads, kvLoraRank]` | BF16 | `softmax(QK)·kCache` |
| queryStartLoc / queryLens / cachedLens | 输入 | `[batch]` | INT32 | 变长 batch 元数据 |
| blockTables | 输入 | `[rows >= batch, blockTableStride]` | INT32 | 逻辑块 → 物理块；gather 按行 `blockTableStride*batchIdx` 取视图 |
| nHeads / ropeHeadDim / kvLoraRank / blockSize / batch / blockTableStride | 标量 | - | uint32 | 本卡头数 / RoPE 维 / latent 秩 / KV 块大小 / batch 数 / 表行距；host 校验 `nHeads <= XLITE_MAX_M0`、`blockSize` 为 32（SFA-C8 为 16）的正整数倍、`kvLoraRank >= ropeHeadDim` 且两通道 16 元素(32B)对齐 |
| maxSeqLen / topK | 标量 | - | uint32 | fused 路径两者同为 `indexTopK`（dense cache 每 query 容量 = gather 输出宽）；`indexTopK <= MAX_TOPK_NUM=2048` 且为 16 的倍数（32B 块对齐的 QK 行读） |
| scale | 标量 | - | float | softmax 缩放 |
| pagedKCacheStride / pagedPeCacheStride | 标量 | - | uint32 | 两 paged 通道的 dim-0 跨度（元素数）；SFA-C8 按打包行宽寻址 |
| compressRatio | 标量 | - | uint32 | fused 路径必须为 1（host fail-loud；压缩 gather 属 cxa 路线） |
| burstCopySize | 标量 | - | uint32 | gather 每 burst 拷入上限（字节），只能收紧（见 [gather_sparse_kv_cache](gather_sparse_kv_cache.md)） |
| zeroGm | 输入 | 零缓冲 | BF16 | host 提供（`rt._attnZeroBuffer`），`MlaAicHelper::Init` 用它预填零 L1B 防 mmad NaN |

## 支持的数据类型

| dtype | 实例化文件 | kernel 符号 |
|---|---|---|
| bfloat16_t | `csrc/kernels/gather_mla_v2_bfloat16_t.cpp` | `gather_mla_v2_bfloat16_t` |
| int8_t（输出 bfloat16_t） | `csrc/kernels/gather_mla_v2_int8_t.cpp` | `gather_mla_v2_int8_t` |

SFA-C8 仅通过独立的 `gather_mla_v2` 入口启用。`kvLoraRank` 为 128 的正整数倍且不超过 512，`ropeHeadDim` 为 16 的正整数倍且不超过 128。两种输入共用 BF16 工作区和 MLA 计算。

## 路由（谁进入这个核）

以下模型路由仅对 BF16 缓存启用融合，SFA-C8 的模型路径不变：

1. **家族选择**（`csrc/model.cpp` 的 `ForwardAttnMLAV2`）：DSA 且 `topkIndices != nullptr`，且 cached KV 越过 tile（大 prefill / 长序列）或 `per-seq cached KV > XLITE_MLA_DENSE_THRESHOLD(280)·batch`（dense 短 prompt 大 batch）。**大 prefill（`maxQueryLen > XLITE_SMALL_PREFILL_THRESHOLD(6)`）额外要求 cost model 判 fused 有收益**（见下节），否则留在 mla 家族（flash）。
2. **家族内部**（`csrc/op.cpp` 的 `XliteOpGatherMLA`）：`GatherMlaV2FusedEligible`（`csrc/op.h`，检查 BF16 融合几何条件：`indexTopK ≤ MAX_TOPK_NUM` 且 16 对齐、`ROW_TILE·nHeads+4 ≤ XLITE_MAX_M0`、`kvLoraRank ≥ ropeHeadDim`、`blockSize % GATHER_SPARSE_KV_CACHE_CNT_ONE_LOOP == 0`、`kvLoraRank/ropeHeadDim` 32B 对齐）且（大 prefill 恒真——家族门控已放行；或 `batch ≥ XLITE_GATHER_MLA_FUSED_BATCH_THRESHOLD(12)`）。小 batch 走串行两算子（`XliteOpGatherSparseKVCache` → `XliteOpMLAV2` dense，实测 910B3 decode 小 batch 强制融合 wall 劣化至 0.77–0.99×）。

## cost model：`GatherMlaLargePrefillFusedPays`（`csrc/auto_tuner.{h,cpp}`）

单条 query 行上，融合核逐行物化 indexTopK 个 latent-KV（MTE2、head-shared、对 cached 基底平坦，成本 = 矩形 `q·μ`）；flash 逐行因果 walk（mma-bound、L2 常驻 K，成本 = 三角 `γ·q·(c+q/2)`）。行数与维度抵消后，fused 占优 iff 有效 walk 超过拐点 L\*：

```text
c + q/2 > L* = WALK_EQUIV · topkWidth / nLocalHeads     (WALK_EQUIV 按部件: 默认 40, 910B4 纯 prefill 78 / 混合步 200)
```

walk 的取值口径是**逐 entry**:对步内每个大 prefill entry(`queryLen > XLITE_SMALL_PREFILL_THRESHOLD(6)`)各自算 `cached_i + q_i/2` 取最大(`GatherMlaLargePrefillWalkMax`)。混合步(decode 与 chunk 同调度,chunked prefill 常态)不得用批次最大值拼接——那是解码者的 cached 配上切块者的 query,一个不存在的几何,曾把真实 walk 只有 4053 的 chunk 推进融合(26.12.18 定位)。

- 同时覆盖两种 regime：chunked prefill 的 c 随 chunk 递增逐步越过 L\*；单步 prefill（c=0）需 q/2 > L\*。
- `nLocalHeads == 0`（非法 TP/head 配置）返回 false（fail-safe 走 flash）。
- T/H 缩放是模型预测：头数越多 flash per-token 计算越重而 fused 物化保持 head-shared；topk 越宽物化越重。

### 标定网格——默认部件（`Ascend910_93xx` 代如 9382 等；GLM-5.2-w8a8 每卡视角：T=2048 / H=8 / block 128，batch=1）

算子级 device-time A/B（torch_npu.profiler 聚合 device kernel dur，5 预热 + 20 中位，逐 shape 独立进程）。**L\*=10240 落在 (8192, 12288)，使全部实测点路由到更快一方。**

单步形态（c=0，walk = q/2）：

| q | walk | 判定 | fused ms | flash ms | fused/flash | 一致 |
|---|---|---|---|---|---|---|
| 8192 | 4096 | flash | 17.4 | 13.1 | 1.324× 慢 | ✓ |
| 16384 | 8192 | flash | 40.1 | 39.3 | 1.020× 持平 | ✓ |
| 32768 | 16384 | fused | 86.3 | 94.4 | 0.914× 赢 | ✓ |
| 49152 | 24576 | fused | 133.9 | 164.3 | 0.815× 赢 | ✓ |
| 73728 | 36864 | fused | 210.0 | 336.9 | 0.623× 赢 | ✓ |

chunk 形态（q=8192，walk = c + q/2）：

| cached | walk | 判定 | fused ms | flash ms | fused/flash | 一致 |
|---|---|---|---|---|---|---|
| 8192 | 12288 | fused | 22.7 | 26.6 | 0.855× 赢 | ✓ |
| 16384 | 20480 | fused | 23.1 | 27.3 | 0.845× 赢 | ✓ |
| 24576 | 28672 | fused | 23.5 | 29.6 | 0.794× 赢 | ✓ |
| 32768 | 36864 | fused | 23.7 | 35.3 | 0.672× 赢 | ✓ |
| 40960 | 45056 | fused | 23.8 | 35.2 | 0.677× 赢 | ✓ |
| 49152 | 53248 | fused | 24.2 | 57.6 | 0.420× 赢 | ✓ |

fused 对 cached 平坦（~23–24 ms/launch），flash 随 cached 单调增长；chunk-1（cached ≤ tile）走 paged 不进本门控，chunk-2 起进入且 fused 即胜。

### WALK_EQUIV 可行区间

fused 侧逐行物化走 MTE2/DMA（对 HBM 带宽敏感），flash 侧走 mma（对带宽不敏感），因此低带宽部件上物化成本约 ×2、L\* 相应约 ×2。该差异是**单部件级而非代际级**（910B3 与 910B4 同为 20 核而带宽 1.6T/0.8T；910Bx 类也有 1.8T 机型），故按 SoC 名字做**点名匹配**：运行期由 `GatherMlaFusedWalkEquiv`（auto_tuner.cpp）判别（`XRuntime::Init` 经 `aclrtGetSocName` 读一次存 `socName` 成员，算子侧不再查询），仅 `Ascend910B4` 有自己的比值（纯 large-prefill 步 78 / 混合步 200，见下节），**其余一律默认 40**。

**默认（`XLITE_GATHER_MLA_FUSED_WALK_EQUIV` = 40；含 `Ascend910_93xx` 代如 9382、910B3 及全部未点名部件；上述本机算子级网格）**，以「全部实测点最优」为约束：

- 16384 单步走 flash：L\* > 8192 → WALK_EQUIV > 32
- 32768 单步走 fused：L\* < 16384 → WALK_EQUIV < 64
- chunk-2（cached=8192）走 fused：L\* < 12288 → WALK_EQUIV < 48

取中值 **WALK_EQUIV = 40（L\* = 10240）**。标定口径为算子级 device-time（不含 host 开销）。

**910B4（~0.8T HBM 带宽；按步构成分裂：纯 large-prefill 步 `XLITE_GATHER_MLA_FUSED_WALK_EQUIV_910B4` = 78,混合步 `XLITE_GATHER_MLA_FUSED_WALK_EQUIV_910B4_MIXED` = 200）**：

两个上下文在同一 walk 上实测出相反结果，故分裂：

- **纯 large-prefill 步（步内无 decode entry）= 78（L\* = 19968）**：离线 32k prefill 锚点（fused chunk-3 实测快 1.57×）原样保留；路由结果 8k/16k/32k 单步 flash（-29% 形状继续避开）,chunk-3 起 fused。
- **混合步（decode 与 chunk 同调度,chunked prefill 常态）= 200（L\* = 51200）**：fused 路由还要服务同步的 decode entry,26.12.18 箱上单变量 A/B 实测该带（真实 walk 20437~28629,即 32k 格 chunk-3/4）fused 亏于 flash ~90ms/chunk（W=78 下 32k TPOT +0.46ms）→ L\* > 28629；60k chunk-7 设计收益（walk ~53248）→ L\* ≤ 53248；取 51200。路由结果 8k/16k/32k 全程 flash,chunk-7 起 fused。

历史单一锚点（交集 [64,80) → 78）测量于混合步被批次最大值假 walk 慢性过融合的部署态,不能作混合语境的纯 walk 锚点;最终拐点待 fused-vs-flash walk 网格扫描精标。其余部件的旧锚点同样测量于污染口径,需要时按同法分裂重标。

## softmax 契约（`gather_mla_v2.h` 私有实现）

融合核的 staged softmax 用**本头文件私有的** `RunAivSoftmaxLongCapped`（带 `maxSubContextSize` cap 的 `RunAivSoftmaxLong` 拷贝，含 dav_c310 reciprocal-mul 修复），不调用共享 `softmax_attn_aiv.h` 的函数：

- 不并入共享头的原因：`softmax_attn_aiv.h` 被内联进 mla_v2/attention/cxa 热核 TU，任何文本编辑（含语义等价的加默认尾参、抽 plan 辅助）都会重掷这些 kernel 的代码生成，曾致共享路径 3-4% 回退（日报 20261210）。融合 TU 是新增 TU、无基线可保护，cap 与 plan 放这里。
- `maxSubContextSize` 的 clamp 单点在 `PlanSoftmaxLongUb`（同时是融合侧 `LayoutAivFusedUb` 的 softmax 区域水位 `.total` 与运行期布局的唯一来源，预留与实际占用恒一致）。
- **非零 `maxSubContextSize` 要求每行单子块**（`maxSubContextSize ≥` 行的 actualCalcLen）：向量算子按固定 `curRepeat = maxRepeat` 粒度读写 in/calc，多子块会越出按钳制值分配的区域。融合侧经 host 门控 `indexTopK ≤ MAX_TOPK_NUM` 恒单子块；`RunAivSoftmaxLongCapped` 入口有 debug assert 兜底。

## 实现原理

单次 `KERNEL_TYPE_MIX_AIC_1_2` launch（一个 CUBE 核 + 2 个 VEC subcore）融合 DSA dense 注意力的全部四个阶段，以 `ROW_TILE=1` 行的 tile 为流水单位（`csrc/kernels/gather_mla_v2.h` 的 `FusionGatherMLAV2::RunTileByIdx`）：

- **数据流（GM 级）**：paged K/PE --AIV gather（MTE2/MTE3，32 槽 chunk burst 合段；SFA-C8 为 16 槽，另做反量化）--> kDense/peDense 三相位 tile 工作区 --AIC QK--> qk 工作区（每核 2×`XLITE_MAX_M0` 行乒乓）--AIV softmax 原位覆写--> --AIC SV--> oAbsorb。全部阶段共享同一份 GM 工作区，无中间回读。
- **任务划分**：`Run` 按 batch 扫描，组对齐 `firstCore = (block_idx − aicCoreOffset) mod block_num`（`aicCoreOffset` 跨 batch 累计 `queryLen` 轮转，负载均衡）；组内行是等差数列 `firstCore + k·block_num`（`nGroupRows` 计算式推导，无行数上限），连续 `ROW_TILE` 行组成一个 tile。CUBE 与 VEC 两半边对每个 tile 各执行一次 `RunTileByIdx`。
- **tile 流水与两条延迟链**：CUBE 侧先 wait flag2（本 tile gather 完成）→ 上一 tile 的延迟 SV（wait flag1）→ 本 tile 各行 QK（每行 set flag0）→ `aicWsPhase` 前进；VEC 侧先 gather 本 tile 各行（槽位 0/1 轮转，行 i+1 的 MTE2 与行 i 的 MTE3 重叠）→ set flag2 → 上一 tile 的延迟 softmax（wait flag0 × curRows → 批量 softmax → 末尾 set flag1，`AivSoftmaxBatch` 内置，骑 `PIPE_MTE3`）→ 暂存本 tile 的 softmax 几何 ctx（`AivBuildSoftmaxCtx`）→ `aivWsPhase` 前进。尾批由 `WaitFlags` 两侧对称 flush（CUBE 冲尾批延迟 SV、VEC 冲尾批暂存 softmax 并排空 gather 管道 flag）。flag0/flag1 的 set/wait 计数逐核 1:1 配平。
- **跨核同步**：三个 inner-group mode=2 flag 通道——flag2（AIV→AIC，gather tile 完成）与 flag1（AIV→AIC，softmax 完成）骑 `PIPE_MTE3`（存储退役后才触发），flag0（AIC→AIV，逐行 QK 完成）骑 `PIPE_FIX`（`CopyToGm` 退役后触发），与 FusedQuantMatmulDequant 的通知形式同构。
- **子件复用**：gather 阶段嵌入 `GatherSparseKVCache` 子对象的 fused 路径（`isFused=true`：EVENT_ID6/7 双槽、`RunRow` 逐行、chunk 按子核奇偶分裂、rowBase 相位偏移由算子侧轮转，实现细节见 [gather_sparse_kv_cache](gather_sparse_kv_cache.md) 的融合契约）；QK/SV 复用 `MlaAicHelper` 吸收式双 GEMM（`dense=1`，`qkn0=MAX_N0=128`，见 [mla_v2](mla_v2.md)）；softmax 复用本 TU 私有的 `RunAivSoftmaxLongCapped`（见上文「softmax 契约」，非共享头 `softmax_attn_aiv.h` 的入口）。

### 关键代码位置

- 主类与 tile 流水:`csrc/kernels/gather_mla_v2.h` 的 `FusionGatherMLAV2::Run`(batch 扫描 + 组对齐任务枚举)与 `FusionGatherMLAV2::RunTileByIdx`(单 tile 四阶段编排)、`WaitFlags`(尾批 flush)
- CUBE 半边单阶段助手:同文件的 `AicQkRows`(本 tile QK,逐行 flag0)与 `AicRunDeferredSV`(延迟 SV,兼 flush)
- VEC 半边单阶段助手:同文件的 `AivBuildSoftmaxCtx`(暂存 softmax ctx)与 `AivSoftmaxBatch`(批量 softmax + flag0/flag1 握手)
- UB 单源布局:同文件的 `LayoutAivFusedUb`(softmax 区 + gather 槽)与 `PlanSoftmaxLongUb`(softmax 区水位;`RunAivSoftmaxLongCapped` 为本 TU 私有 capped softmax,见上文「softmax 契约」)
- host 契约与路由:`csrc/op.cpp` 的 `XliteOpGatherMLAV2`(几何校验与 launch)、`csrc/op.h` 的 `GatherMlaV2FusedEligible`(融合资格)、`csrc/auto_tuner.cpp` 的 `GatherMlaLargePrefillFusedPays` / `GatherMlaFusedWalkEquiv`(cost model)

### 片上缓冲分配与占用汇总(AIC L1/L0A/L0B/L0C、AIV UB)

AIC 侧 12 个 L1/L0 缓冲由共用的 `MlaAicHelper::Init`（`csrc/kernels/mla_aic_helper.h`）手动排布：QK 组与 SV 组各自在 L1(`TPosition::A1`)/L0A(`A2`)/L0B(`B2`)/L0C(`CO1`) 上从偏移 0 累进 `bufferAddr`，L0 三级物理独立、各自从 0 重排；**QK 组与 SV 组复用同一物理空间**（`AicRunDeferredSV` 与 `AicQkRows` 在 CUBE 上严格串行、各阶段尾部等待排空 MTE 管线），各存储级物理占用按两相位取 max。AIV 侧 UB 由 `FusionGatherMLAV2::LayoutAivFusedUb` 一次排布：softmax 区域在前（大小 = `PlanSoftmaxLongUb` 的 `.total`，按 `ROUND_UP(maxSeqLen, 128)` 的钳制 maxSubCtx 单源派生，与 `RunAivSoftmaxLong` 运行期布局同源），其后 2 组 gather pingpong 槽（K、PE 和索引大小由 `GatherSparseKVCache::KSlotBytes/PeSlotBytes/TopkSlotBytes` 计算，32B 对齐；C8 另需反量化空间）；`assert(off <= UB_SIZE)` 是布局断言（debug 构建），对应 host 门控 `indexTopK <= MAX_TOPK_NUM`。硬件容量基准（910B/dav C220，NpuArch 2201，CANN 平台配置）：L1 512KB、L0A 64KB、L0B 64KB，L0C 总容量 128KB（`l0_c_size=131072`，16 bank × 8KB），Mmad 累加缓冲即 `TPosition::CO1`；AIV UB 192KB（`csrc/kernels/kernel_param.h` 的 `UB_SIZE`），MIX_AIC_1_2 下每个 VEC subcore 各持一份独立 UB、布局相同。下表以 BF16 缓存为例（`Dtype=bfloat16_t`，2B）。典型配置取 GLM-5.2-w8a8 大 prefill 视角：kvLoraRank=512、ropeHeadDim=64、blockSize=128、indexTopK=topK=maxSeqLen=2048（AIC 缓冲大小只依赖 `XLITE_MAX_M0`/kvLoraRank/ropeHeadDim，与 nHeads 无关）。

**AIC L1(A1,容量 512KB;QK/SV 两相位自偏移 0 复用)**

| 变量 | 相位 | shape(每份) | dtype | 乒乓个数 | 单份大小 | 占用(B) |
|---|---|---|---|---|---|---|
| `aqnl1aBuf` | QK | `(XLITE_MAX_M0, kvLoraRank)`=(128,512) | Dtype | 1(事件0) | `XLITE_MAX_M0*kvLoraRank*sizeof(Dtype)` | 131072 |
| `aqrl1aBuf` | QK | `(XLITE_MAX_M0, ropeHeadDim)`=(128,64) | Dtype | 1(事件0) | `XLITE_MAX_M0*ropeHeadDim*sizeof(Dtype)` | 16384 |
| `akl1bBuf` | QK | `(qkn0, 4*qkk0)`=(128,512) | Dtype | 2(事件4/5) | `qkn0*4*qkk0*sizeof(Dtype)` | 262144 |
| `akrl1bBuf` | QK | `(qkn0, ropeHeadDim)`=(128,64) | Dtype | 2(事件2/3) | `qkn0*ropeHeadDim*sizeof(Dtype)` | 32768 |
| **QK 相位小计** | | | | | | **442368** |
| `aqkl1aBuf` | SV | `(XLITE_MAX_M0, 4*svk0)`=(128,256) | Dtype | 2(事件0/1) | `XLITE_MAX_M0*4*svk0*sizeof(Dtype)` | 131072 |
| `aktl1bBuf` | SV | `(svn0, 2*svk0)`=(256,128) | Dtype | 2(事件4/5) | `svn0*2*svk0*sizeof(Dtype)` | 131072 |
| **SV 相位小计** | | | | | | **262144** |
| **合计(峰值 = max(两相位))** | | | | | | **442368** |

**AIC L0A(A2,容量 64KB;两相位复用)**

| 变量 | 相位 | shape(每份) | dtype | 乒乓个数 | 单份大小 | 占用(B) |
|---|---|---|---|---|---|---|
| `qkl0aBuf` | QK | `(XLITE_MAX_M0, qkk0)`=(128,128) | Dtype | 2(事件0/1) | `XLITE_MAX_M0*qkk0*sizeof(Dtype)` | 65536 |
| `svl0aBuf` | SV | `(XLITE_MAX_M0, svk0)`=(128,64) | Dtype | 2(事件0/1) | `XLITE_MAX_M0*svk0*sizeof(Dtype)` | 32768 |
| **合计(峰值 = max(两相位))** | | | | | | **65536** |

**AIC L0B(B2,容量 64KB;两相位复用)**

| 变量 | 相位 | shape(每份) | dtype | 乒乓个数 | 单份大小 | 占用(B) |
|---|---|---|---|---|---|---|
| `qkl0bBuf` | QK | `(MAX_N0, qkk0)`=(128,128) | Dtype | 2(事件0/1) | `MAX_N0*qkk0*sizeof(Dtype)` | 65536 |
| `svl0bBuf` | SV | `(svn0, svk0)`=(256,64) | Dtype | 2(事件0/1) | `svn0*svk0*sizeof(Dtype)` | 65536 |
| **合计(峰值 = max(两相位))** | | | | | | **65536** |

**AIC L0C(CO1 区,容量 128KB;两相位复用)**

| 变量 | 相位 | shape(每份) | dtype | 乒乓个数 | 单份大小 | 占用(B) |
|---|---|---|---|---|---|---|
| `qkl0cBuf` | QK | `(XLITE_MAX_M0, MAX_N0)`=(128,128) | float | 2(事件0/1) | `XLITE_MAX_M0*MAX_N0*sizeof(float)` | 131072 |
| `svl0cBuf` | SV | `(XLITE_MAX_M0, svn0)`=(128,256) | float | 1(事件0) | `XLITE_MAX_M0*svn0*sizeof(float)` | 131072 |
| **合计(峰值 = max(两相位))** | | | | | | **131072** |

**BF16 AIV UB(容量 192KB,每 VEC subcore 一份;`LayoutAivFusedUb` 排布)**

softmax 区域按 `maxSubCtx = ROUND_UP(maxSeqLen=2048, 128)` 代入 `PlanSoftmaxLongUb`（`totalSubBlockNum = DIV_ROUND_UP(2048, 2048) = 1`，单子块契约）：in/out/calc/calcDst 定长随钳制 maxSubCtx 缩放（与 mla_v2 全量路径的 16256 上限不同，融合路径被 indexTopK 压到 2048），max/sum 各 `totalSubBlockNum+1 = 2` 个 256B 槽，sink 槽 `hasSink=false` 不分配。gather 槽按 `cnt = GATHER_SPARSE_KV_CACHE_CNT_ONE_LOOP = 32` 槽代入。

| 变量 | shape(每份) | dtype | 乒乓个数 | 单份大小 | 占用(B) |
|---|---|---|---|---|---|
| softmax `in`/`out` | 2048（钳制 maxSubCtx） | Dtype(bf16) | 各 1 | `maxSubCtx*sizeof(Dtype)` | 4096+4096 |
| softmax `calc` | 2048 | float | 1 | `maxSubCtx*sizeof(float)` | 8192 |
| softmax `calcDst` | 127 个 256B repeat 槽 | float | 1 | `(VECTOR_MAX_REPEAT-1)/2*VECTOR_MAX_BYTESIZE` | 32512 |
| softmax `max`/`sum` | 2 个 256B 槽 | float | 各 1 | `(totalSubBlockNum+1)*VECTOR_MAX_BYTESIZE` | 512+512 |
| `kBufs` | (32, kvLoraRank=512) | OutDtype(bf16) | 2（EVENT_ID6+slot，S↔MTE2/MTE3↔MTE2 握手） | `ROUND_UP(32*kvLoraRank*2, 32B)` | 65536 |
| `peBufs` | (32, ropeHeadDim=64) | OutDtype(bf16) | 2（同上） | `ROUND_UP(32*ropeHeadDim*2, 32B)` | 8192 |
| `topkBufs` | 32 个 int32 | uint32 | 2（同上） | `ROUND_UP(32*4, 32B)` | 256 |
| **合计** | | | | | **123904** |

**占用汇总**(各存储级按两相位/两路径取峰值 vs 硬件容量;字节数):

| 存储级 | 硬件容量 | 占用(B) | 占比 |
|---|---|---|---|
| L1 | 512 KB | 442368 | 84.4% |
| L0A | 64 KB | 65536 | 100% |
| L0B | 64 KB | 65536 | 100% |
| L0C(CO1) | 128 KB | 131072 | 100% |
| UB(每 VEC subcore) | 192 KB | 123904 | 63.0% |

要点:

- AIC 侧 L1/L0 布局与 [mla_v2](mla_v2.md) 完全同源（同一 `MlaAicHelper`、dense 路径 `qkn0=MAX_N0=128`），L0 三级峰值顶满 100%、L1 峰值在 QK 相位 442368 B（84.4%，大头是双份 K 预取 `akl1bBuf`）——M/N/K 任一维度增大都会先撞 L0；host 侧 `nHeads <= XLITE_MAX_M0` 校验是「单 token 全部头落进一个 M0 tile」的容量前提；
- AIV UB 的占用大头是双组 gather K 槽 `kBufs`（65536 B，53%）：逐行 32 槽 × kvLoraRank=512 的 latent 搬运暂存；softmax 区域 49920 B（40%）被 indexTopK=2048 钳制后远小于 mla_v2 全量路径（16256 上限时 163584 B）——**融合路径的 softmax 区按 indexTopK 而非 16256 上限分配**，这正是 host 门控 `indexTopK <= MAX_TOPK_NUM` 的容量动机（该门控保证 softmax 区 + gather 槽整体落进 UB，`LayoutAivFusedUb` 的 `assert(off <= UB_SIZE)` 是其设备侧镜像）；
- 固定缓存类型、Top-K 和维度时，UB 占用不随 batch/nHeads 变化（softmax 行按子核分裂、gather chunk 按奇偶分裂，均复用同一 UB 布局）。
- SFA-C8 每槽另有 `inputBufs`（INT8 输入和 scale）及 `xBufs`（FP32 临时区），由 `RunRow` 接收对应槽的地址。FP16 中间值转为 FP32 后，原位置复用为 BF16 K 输出。上述配置下含对齐共占 170560 B。`CopyChunk` 通过 MTE2→V、MTE2→S 等待数据和 scale 就绪，V→MTE3 后写回，沿用融合核的 EVENT_ID6/7。
