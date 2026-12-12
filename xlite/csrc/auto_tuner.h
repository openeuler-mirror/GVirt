/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 */
#ifndef XLITE_AUTO_TUNER_H
#define XLITE_AUTO_TUNER_H

#include <string>
#include <vector>
#include <cstdint>
#include <cmath>

#define SINGLE_BATCH_MIN_KV_TILE_SIZE 1024
#define MIN_KV_TILE_SIZE 4096
#define MAX_KV_TILE_SIZE 8192

// Large-prefill fused-vs-flash cost model (single comparison, consumed by
// GatherMlaLargePrefillFusedPays). Per query row the fused kernel materializes
// exactly indexTopK latent-KV tokens via MTE2 (head-shared, DMA-bound, flat in
// the cached base), so its launch cost is the RECTANGLE q*mu. Flash walks each
// row's whole causal window (mma-bound with L2-resident K), launch cost the
// TRIANGLE gamma*q*(c+q/2). The row count and dims cancel; fused pays iff
//
//     c + q/2 > L* = T * F_cube / (B_mte * nHeads)
//
// the walk length whose flash cost equals one topk materialization. L* folds
// into one calibrated hardware ratio (910B / CANN 9.2 / bf16):
// L* = WALK_EQUIV * topkWidth / nHeads. The fused side is DMA-bound (per-row
// topk materialization) while flash is mma-bound, so a part with half the
// HBM bandwidth roughly doubles the ratio. Resolved once per host from the
// SoC name (XRuntime::socName <- aclrtGetSocName(); the classifier is
// GatherMlaFusedWalkEquiv below). The distinction is a single part, not a
// generation: 910B3 reports the same 20 AI cores as 910B4 at double the
// bandwidth (1.6T vs 0.8T), and other 910Bx-class parts reach 1.8T, so the
// name must be matched per part and everything unlisted keeps the default:
//   default (incl. the 93xx generation "Ascend910_93xx", e.g. Ascend910_9382
//     with full bandwidth, and every other known part): WALK_EQUIV = 40,
//     L* = 10240 at T=2048/H=8, from the op-level device-time A/B (GLM
//     per-card geometry): 8k/16k single-step stays flash, 32k+ single-step
//     and chunk-2+ go fused (grid in doc/developer_guide/kernels/gather_mla_v2.md).
//   910B4 ("Ascend910B4", ~0.8T HBM bandwidth): WALK_EQUIV = 78,
//     L* = 19968 at T=2048/H=8, from that part's daily-bench anchors:
//     32k single-step fused lost 29% (needs W >= 64), 73k single-step fused
//     won 6% (W < 144), chunk-3 fused measured 1.57x faster (W < 80) --
//     intersection [64, 80), theory (x2 bandwidth ratio) predicts ~80.
// The T/H scaling is the model's prediction (higher head count raises
// flash's per-token compute while the fused gather stays head-shared; wider
// topk raises the materialization).
#define XLITE_GATHER_MLA_FUSED_WALK_EQUIV 40
#define XLITE_GATHER_MLA_FUSED_WALK_EQUIV_910B4 78

// Sentinel for "use the auto tiling policy"; m0/n0/k0 passed as this value
// (or left 0) make PickMatmulTiling derive the tiling itself.
#define MATMUL_M0_N0_K0_DEFAULT_VALUE ((uint64_t)(-1))

uint32_t GetTileSizeOfCachedKV(std::vector<uint32_t> &cachedLens, std::vector<uint32_t> &queryLens,
                               uint32_t headNumInGroup, uint32_t nKVHeads, uint32_t blockSize,
                               uint32_t aicNum);

// Pick the indexer_topk query-tile length, tiered by the largest sparse
// prefill qlen (decode-only batches are tile-invariant): <= 2048 -> 22,
// <= 4096 -> 17, else MAX_INDEXER_Q_TILE_LEN. Measured optima; see the
// implementation for the measurement basis. Called once per forward from
// XRuntime::PrepareAttn on the host lens.
uint32_t PickIndexerQTile(const std::vector<uint32_t> &cachedLens,
                          const std::vector<uint32_t> &queryLens, uint32_t topK,
                          uint32_t compressRatio);

// Pick the indexer_topk partitioning mode: kvSplit=0 schedules one (batch,
// query tile) task per block (serial KV-chunk walk), so it wins once the
// sparse tiles (last-token causal boundary p0End >= topK, with p0End in token
// space for compressRatio<=1 and completed-block space otherwise) reach
// blockNum / 2 - counting chunks instead would wrongly keep few-tile/many-
// chunk decode in the serial mode (the half-fill bound is measured; see
// doc/developer_guide/kernels/indexer_topk.md). Otherwise return 1: (tile,
// chunk) tasks with the cross-core topK relay. Called once per forward from
// XRuntime::PrepareAttn on the host lens (no D2H); queryTileSize should
// match the kernel's tile (PickIndexerQTile)
// to count the real task granularity - 0 or values above
// MAX_INDEXER_Q_TILE_LEN fall back to the macro default (mirroring the
// kernel's Init clamp).
uint8_t PickIndexerKvSplit(const std::vector<uint32_t> &cachedLens,
                           const std::vector<uint32_t> &queryLens, uint32_t blockNum, uint32_t topK,
                           uint32_t compressRatio, uint32_t queryTileSize);

// Pick the AIC matmul tiling (m0, n0, k0) and the number of AIC blocks to
// launch, shared by XliteOpMatmul and the fused matmul+dequant pipeline so
// both paths always use the same tiling policy. Pass m0/n0/k0 as
// MATMUL_M0_N0_K0_DEFAULT_VALUE (or leave them 0) to use the auto policy.
// aicNum is the hardware AIC count (e.g. rt.aicNum); launchAicNum receives the
// actual number of AIC blocks to launch for this matmul.
void PickMatmulTiling(uint32_t aicNum, uint64_t m, uint64_t n, uint64_t k, uint64_t weightDtypeBits,
                      bool hasBias, bool hasDeqScale, uint64_t &m0, uint64_t &n0, uint64_t &k0,
                      uint32_t &launchAicNum);

// Since the per-core overhead grows with the number of cores used, for operators whose overall
// execution time is on the order of microseconds and whose single-core computation time is
// relatively small, performance can be improved by reducing the number of launched cores and
// increasing the per-core workload.
uint32_t PickMinBlockNum(uint32_t coreNum, uint64_t totalRows);

// Fused-vs-serial dispatch for the dense W8A8 matmul+dequant remainder
// (XliteOpMatmulDeQuant): fused iff m >= 8192, or m >= 6144 with k > 2048
// (dynamic per-token quant) / k >= 1024 (static per-channel quant).
bool FusedMatmulDeQuantBeneficial(uint64_t m, uint64_t k, bool dynQuant);

// Fused-vs-serial dispatch for the routed-expert W8A8 group_matmul+dequant
// remainder (XliteOpGroupMatmulDeQuant): fused iff m >= 4096 && k >= 1024 &&
// n >= 2048. m is the host-side expectation of sum(counts[start:end)); the
// full calibration audit (g in {1..32} does not move the boundary) lives in
// the kernel doc (fused_group_matmul_dequant.md).
bool FusedGroupMatmulDequantBeneficial(uint64_t m, uint64_t n, uint64_t k);

// Large-prefill route dispatch for the DSA fused gather_mla_v2 kernel
// (ForwardAttnMLAV2): whether the fused gather kernel pays over the flash
// (online-softmax) MLA family for a large prefill whose cached KV already
// exceeds the tile (so it has left the paged route). Single cost-model
// comparison (derivation and calibration at the WALK_EQUIV macros above).
// Covers both regimes: chunked prefill ramps c past L* by its second
// chunk, an un-chunked single step needs q > 2*(L* - c). nLocalHeads is the
// per-card head count (the model's T/H scaling); maxCachedLen/maxQueryLen are
// the batch-max tracked in the attn-meta prep. socName is XRuntime's
// SoC-name member (selects the part-specific WALK_EQUIV).
bool GatherMlaLargePrefillFusedPays(const std::string &socName, uint32_t maxQueryLen,
                                    uint32_t maxCachedLen, uint32_t topkWidth,
                                    uint32_t nLocalHeads);

// The walk-equivalence ratio for the part socName identifies. socName comes
// from XRuntime's socName member (aclrtGetSocName(), read once in
// XRuntime::Init -- no per-op queries). Only 910B4 ("Ascend910B4", the
// ~0.8T part) has its own reduced-bandwidth ratio; everything else --
// including the full-bandwidth 93xx generation, 910B3 (same 20 cores as
// B4 but 1.6T), and 1.8T 910Bx-class parts, or an empty/unknown name --
// keeps the default ratio (fail safe on the listed low-bandwidth part
// only: the observed regression mode was fused losing on 910B4).
uint32_t GatherMlaFusedWalkEquiv(const std::string &socName);
#endif
