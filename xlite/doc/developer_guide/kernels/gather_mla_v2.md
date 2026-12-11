# gather_mla_v2（DSA 稀疏 gather 注意力融合核）

DSA 大 prefill / 大 batch decode 的 tile 级融合算子：每 query 行的 gather DMA（MTE2/MTE3）与 softmax V 计算（AIV）流水交错，消除串行 gather-then-softmax 的等待。fused-only，无内部串行回退（`XliteOpGatherMLAV2`，`csrc/kernels/gather_mla_v2.h`）；几何/宽度前置由 host 路由谓词保证（违规配置在算子内 fail-loud）。

## 路由（谁进入这个核）

两层判定，单一来源：

1. **家族选择**（`csrc/model.cpp` 的 `ForwardAttnMLAV2`）：DSA 且 `topkIndices != nullptr`，且 cached KV 越过 tile（大 prefill / 长序列）或 `per-seq cached KV > XLITE_MLA_DENSE_THRESHOLD(280)·batch`（dense 短 prompt 大 batch）。**大 prefill（`maxQueryLen > XLITE_SMALL_PREFILL_THRESHOLD(6)`）额外要求 cost model 判 fused 有收益**（见下节），否则留在 mla 家族（flash）。
2. **家族内部**（`csrc/op.cpp` 的 `XliteOpGatherMLA`）：`GatherMlaV2FusedEligible`（`csrc/op.h`，覆盖 `XliteOpGatherMLAV2` 的全部 throw 前置：`indexTopK ≤ MAX_TOPK_NUM` 且 16 对齐、`ROW_TILE·nHeads+4 ≤ XLITE_MAX_M0`、`kvLoraRank ≥ ropeHeadDim`、`blockSize % GATHER_SPARSE_KV_CACHE_CNT_ONE_LOOP == 0`、`kvLoraRank/ropeHeadDim` 32B 对齐）且（大 prefill 恒真——家族门控已放行；或 `batch ≥ XLITE_GATHER_MLA_FUSED_BATCH_THRESHOLD(12)`）。小 batch 走串行两算子（`XliteOpGatherSparseKVCache` → `XliteOpMLAV2` dense，实测 910B3 decode 小 batch 强制融合 wall 劣化至 0.77–0.99×）。

## cost model：`GatherMlaLargePrefillFusedPays`（`csrc/auto_tuner.{h,cpp}`）

单条 query 行上，融合核逐行物化 indexTopK 个 latent-KV（MTE2、head-shared、对 cached 基底平坦，成本 = 矩形 `q·μ`）；flash 逐行因果 walk（mma-bound、L2 常驻 K，成本 = 三角 `γ·q·(c+q/2)`）。行数与维度抵消后，fused 占优 iff 有效 walk 超过拐点 L\*：

```text
c + q/2 > L* = WALK_EQUIV · topkWidth / nLocalHeads     (WALK_EQUIV 按部件: 默认 40, 910B4=78)
```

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

fused 侧逐行物化走 MTE2/DMA（对 HBM 带宽敏感），flash 侧走 mma（对带宽不敏感），因此低带宽部件上物化成本约 ×2、L\* 相应约 ×2。该差异是**单部件级而非代际级**（910B3 与 910B4 同为 20 核而带宽 1.6T/0.8T；910Bx 类也有 1.8T 机型），故按 SoC 名字做**点名匹配**：运行期由 `GatherMlaFusedWalkEquiv`（auto_tuner.cpp）判别（`XRuntime::Init` 经 `aclrtGetSocName` 读一次存 `socName` 成员，算子侧不再查询），仅 `Ascend910B4` → 78，**其余一律默认 40**。

**默认（`XLITE_GATHER_MLA_FUSED_WALK_EQUIV` = 40；含 `Ascend910_93xx` 代如 9382、910B3 及全部未点名部件；上述本机算子级网格）**，以「全部实测点最优」为约束：

- 16384 单步走 flash：L\* > 8192 → WALK_EQUIV > 32
- 32768 单步走 fused：L\* < 16384 → WALK_EQUIV < 64
- chunk-2（cached=8192）走 fused：L\* < 12288 → WALK_EQUIV < 48

取中值 **WALK_EQUIV = 40（L\* = 10240）**。标定口径为算子级 device-time（不含 host 开销）。

**910B4（`XLITE_GATHER_MLA_FUSED_WALK_EQUIV_910B4` = 78；~0.8T HBM 带宽；标定锚点为该部件的 daily bench 实测）**：

- 32768 单步（walk 16384）fused 亏 29% → L\* ≥ 16384 → WALK_EQUIV ≥ 64
- 73728 单步（walk 36864）fused 赢 6% → L\* < 36864 → WALK_EQUIV < 144
- chunk-3（walk 20480）fused 实测快 1.57× → L\* < 20480 → WALK_EQUIV < 80

交集 [64, 80)，理论值（带宽 ×1/2 → L\* ×2 ≈ 80）恰在界上；取 **WALK_EQUIV(910B4) = 78（L\* = 19968）**（也是合并者 c69cec1a 在同一 daily e2e 上的原始标定值）。910B4 路由结果：8k/16k/32k 单步 flash，49k+ 单步 fused，chunk-1/2 flash、chunk-3+ fused。

部署侧若观察到某配置实际收益与所属部件的标定不符，应从 host 侧排查，而非调整本标定。

## softmax 契约（`gather_mla_v2.h` 私有实现）

融合核的 staged softmax 用**本头文件私有的** `RunAivSoftmaxLongCapped`（带 `maxSubContextSize` cap 的 `RunAivSoftmaxLong` 拷贝，含 dav_c310 reciprocal-mul 修复），不调用共享 `softmax_attn_aiv.h` 的函数：

- 不并入共享头的原因：`softmax_attn_aiv.h` 被内联进 mla_v2/attention/cxa 热核 TU，任何文本编辑（含语义等价的加默认尾参、抽 plan 辅助）都会重掷这些 kernel 的代码生成，曾致共享路径 3-4% 回退（日报 20261210）。融合 TU 是新增 TU、无基线可保护，cap 与 plan 放这里。
- `maxSubContextSize` 的 clamp 单点在 `PlanSoftmaxLongUb`（同时是融合侧 `LayoutAivFusedUb` 的 softmax 区域水位 `.total` 与运行期布局的唯一来源，预留与实际占用恒一致）。
- **非零 `maxSubContextSize` 要求每行单子块**（`maxSubContextSize ≥` 行的 actualCalcLen）：向量算子按固定 `curRepeat = maxRepeat` 粒度读写 in/calc，多子块会越出按钳制值分配的区域。融合侧经 host 门控 `indexTopK ≤ MAX_TOPK_NUM` 恒单子块；`RunAivSoftmaxLongCapped` 入口有 debug assert 兜底。
