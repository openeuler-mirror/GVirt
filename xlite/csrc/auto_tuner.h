/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 */
#ifndef XLITE_AUTO_TUNER_H
#define XLITE_AUTO_TUNER_H

#include <string>
#include <utility>
#include <vector>
#include <cstdint>
#include <cmath>

#define SINGLE_BATCH_MIN_KV_TILE_SIZE 1024
#define MIN_KV_TILE_SIZE 4096
#define MAX_KV_TILE_SIZE 8192

// Large-prefill fused-vs-flash cost model (single comparison, consumed by
// GatherMlaLargePrefillFusedPays). Per query row the fused kernel materializes exactly
// indexTopK latent-KV tokens via MTE2 (head-shared, DMA-bound), so its cost is the
// RECTANGLE q*mu; flash walks each row's whole causal window (mma-bound with L2-resident
// K), cost the TRIANGLE gamma*q*(c+q/2). Row count and dims cancel; fused pays iff
//     c + q/2 > L* = T * F_cube / (B_mte * nHeads)
//
// L* = WALK_EQUIV * topkWidth / nHeads (910B / CANN 9.2 / bf16). WALK_EQUIV is resolved
// per part from the SoC name (XRuntime::socName <- aclrtGetSocName; classifier
// GatherMlaFusedWalkEquiv) — bandwidth, not generation, drives the ratio. Default
// (every part except 910B4, incl. the 93xx generation): WALK_EQUIV = 40, L* = 10240 at
// T=2048/H=8, from the op-level device-time A/B (GLM per-card geometry; grid in
// doc/developer_guide/kernels/gather_mla_v2.md). 910B4 (~0.8T HBM vs 910B3's 1.6T)
// splits the ratio by step composition (mixedStep, see GatherMlaLargePrefillWalkMax):
// PURE large-prefill steps keep WALK_EQUIV = 78, L* = 19968 — the offline 32k
// prefill anchor (fused chunk-3 measured 1.57x over flash there); MIXED decode+chunk
// steps use XLITE_GATHER_MLA_FUSED_WALK_EQUIV_910B4_MIXED = 200, L* = 51200. The
// split exists because the two contexts measure OPPOSITE outcomes at the same walk:
// in mixed steps the fused route also serves the co-batched decode entries and lost
// to flash by ~0.46ms TPOT across the 32k cell's chunk-3/4 band (real walks
// 20437-28629, on-line box A/B 26.12.18), while the 60k chunked-prefill design win
// (walk ~53248, chunk-7) stays fused under both ratios. The historical single-ratio
// anchors ([64, 80) -> 78) were measured in a deployment where mixed steps were
// chronically over-fused by the batch-maxima walk, so they cannot serve as clean
// pure-walk anchors for the mixed context; a fused-vs-flash walk-grid sweep should
// eventually replace both. The T/H scaling is the model's prediction: higher head
// count raises flash's per-token compute while the fused gather stays head-shared;
// wider topk raises the materialization. Other parts keep their earlier anchors for
// both contexts -- those were measured against the same over-fusing regime and may
// need the same split.
#define XLITE_GATHER_MLA_FUSED_WALK_EQUIV 40
#define XLITE_GATHER_MLA_FUSED_WALK_EQUIV_910B4 78
#define XLITE_GATHER_MLA_FUSED_WALK_EQUIV_910B4_MIXED 200

// Sentinel for "use the auto tiling policy"; m0/n0/k0 passed as this value
// (or left 0) make PickMatmulTiling derive the tiling itself.
#define MATMUL_M0_N0_K0_DEFAULT_VALUE ((uint64_t)(-1))

uint32_t GetTileSizeOfCachedKV(std::vector<uint32_t> &cachedLens, std::vector<uint32_t> &queryLens,
                               uint32_t headNumInGroup, uint32_t nKVHeads, uint32_t blockSize,
                               uint32_t aicNum);

// Pick the indexer_topk query-tile length, tiered by the largest sparse prefill qlen
// (decode-only batches are tile-invariant): <= 2048 -> 22, <= 4096 -> 17, else
// MAX_INDEXER_Q_TILE_LEN. Measured optima; called once per forward from PrepareAttn.
uint32_t PickIndexerQTile(const std::vector<uint32_t> &cachedLens,
                          const std::vector<uint32_t> &queryLens, uint32_t topK,
                          uint32_t compressRatio);

// Pick the indexer_topk partitioning mode: kvSplit=0 schedules one (batch, query tile)
// task per block (serial KV-chunk walk), so it wins once the sparse tiles (last-token
// causal boundary p0End >= topK, token space for compressRatio<=1, completed-block space
// otherwise) reach blockNum/2 — counting chunks instead would wrongly keep
// few-tile/many-chunk decode in the serial mode (the half-fill bound is measured; see
// doc/developer_guide/kernels/indexer_topk.md). Otherwise 1: (tile, chunk) tasks with the
// cross-core topK relay. queryTileSize should match the kernel's tile (PickIndexerQTile)
// to count the real task granularity; 0 or values above MAX_INDEXER_Q_TILE_LEN fall back
// to the macro default (mirroring the kernel's Init clamp).
uint8_t PickIndexerKvSplit(const std::vector<uint32_t> &cachedLens,
                           const std::vector<uint32_t> &queryLens, uint32_t blockNum, uint32_t topK,
                           uint32_t compressRatio, uint32_t queryTileSize);

// Pick the AIC matmul tiling (m0, n0, k0) and AIC block count, shared by XliteOpMatmul
// and the fused matmul+dequant pipeline so both use the same tiling policy.
// m0/n0/k0 = MATMUL_M0_N0_K0_DEFAULT_VALUE (or 0) picks the auto policy. The capacity
// args are the caller's runtime-resolved hwCap fields (runtime.h): aicNum is the block
// budget, l0cBytes fixes the base n0 (the L0C-full fractal column count at m0=128), and
// biasBufBytes/deqBufBytes clamp the bias/deq staging windows. launchAicNum receives
// the block count to launch. mxScales adds the MXFP8 e8m0 scale tiles to the L1
// footprint and shrinks k0 until it fits the dav_c310 L1.
void PickMatmulTiling(uint32_t aicNum, uint64_t l0cBytes, uint64_t biasBufBytes,
                      uint64_t deqBufBytes, uint64_t m, uint64_t n, uint64_t k,
                      uint64_t weightDtypeBits, bool hasBias, bool hasDeqScale, uint64_t &m0,
                      uint64_t &n0, uint64_t &k0, uint32_t &launchAicNum, bool mxScales = false);

// Per-core overhead grows with the number of cores used, so for microsecond-scale ops
// with small single-core compute, fewer cores with more work each performs better.
uint32_t PickMinBlockNum(uint32_t coreNum, uint64_t totalRows);

// Fused-vs-serial dispatch for the dense W8A8 matmul+dequant remainder
// (XliteOpMatmulDeQuant): fused iff m >= 8192, or m >= 6144 with k > 2048
// (dynamic per-token quant) / k >= 1024 (static per-channel quant).
bool FusedMatmulDeQuantBeneficial(uint64_t m, uint64_t k, bool dynQuant);

// Fused-vs-serial dispatch for the routed-expert W8A8 group_matmul+dequant remainder
// (XliteOpGroupMatmulDeQuant): fused iff m >= 4096 && k >= 1024 && n >= 2048. m is the
// host-side expectation of sum(counts[start:end)); the calibration audit (g in {1..32}
// does not move the boundary) lives in the kernel doc (fused_group_matmul_dequant.md).
bool FusedGroupMatmulDequantBeneficial(uint64_t m, uint64_t n, uint64_t k);

// Large-prefill route dispatch for the DSA fused gather_mla_v2 kernel: whether the
// fused gather pays over the flash (online-softmax) MLA family once the cached KV
// exceeds the tile (past the paged route). The verdict is computed per step in
// XRuntime::PrepareAttn and consumed by ForwardAttnMLAV2's family gate. Single cost-model
// comparison (derivation and calibration at the WALK_EQUIV macros above): chunked prefill ramps c
// past L* by its second chunk; an un-chunked single step needs q > 2*(L* - c). nLocalHeads is the
// per-card head count; walkCached/walkQuery are the PER-ENTRY walk inputs (the large-prefill entry
// with the max walk -- GatherMlaLargePrefillWalkMax; batch maxima would pair a decoder's cached
// with a chunker's query in mixed steps); socName selects the part-specific WALK_EQUIV,
// mixedStep selects that part's mixed-step ratio (decode co-batched with the chunk changes
// the fused-route economics).
bool GatherMlaLargePrefillFusedPays(const std::string &socName, uint32_t walkQuery,
                                    uint32_t walkCached, uint32_t topkWidth, uint32_t nLocalHeads,
                                    bool mixedStep);

// The walk-equivalence ratio for the part socName identifies. socName comes
// from XRuntime's socName member (aclrtGetSocName(), read once in
// XRuntime::Init -- no per-op queries). Only 910B4 ("Ascend910B4", the
// ~0.8T part) has its own reduced-bandwidth ratio; everything else --
// including the full-bandwidth 93xx generation, 910B3 (same 20 cores as
// B4 but 1.6T), and 1.8T 910Bx-class parts, or an empty/unknown name --
// keeps the default ratio (fail safe on the listed low-bandwidth part
// only: the observed regression mode was fused losing on 910B4).
uint32_t GatherMlaFusedWalkEquiv(const std::string &socName, bool mixedStep);

// Per-entry walk inputs for the large-prefill cost model. _maxCachedLen/_maxQueryLen
// are BATCH maxima, and in mixed decode+chunk steps (the norm under chunked prefill)
// they come from DIFFERENT sequences -- a decoder's cached plus a chunker's query
// forms a fictional walk above L* that over-fused chunks whose real walk is tiny,
// where the fused kernel loses to flash by ~500ms/step (26.12.18 box A/B; the cost
// model itself was calibrated on pure prefill steps and never saw mixed steps).
// Returns the (queryLen, cachedLen) of the large-prefill entry (queryLen >
// smallPrefillThreshold) with the max walk cached + q/2; (0, 0) when the step has no
// large-prefill entry. SINGLE-entry pure prefill steps are unchanged (their geometry
// IS the batch max, so the verdict matches the pre-fix one); multi-entry pure steps
// decide on the max-walk entry, which can differ from the old cross-entry batch-maxima
// pairing wherever that pairing was itself inflated -- the per-entry walk is the
// more faithful metric.
std::pair<uint32_t, uint32_t> GatherMlaLargePrefillWalkMax(const std::vector<uint32_t> &lens,
                                                           const std::vector<uint32_t> &cachedLens,
                                                           uint32_t batch,
                                                           uint32_t smallPrefillThreshold);

// Contiguous query-row boundaries for a replicated GLM indexer. Empty means
// the saved scoring work cannot amortize an extra TP index exchange.
std::vector<uint32_t> PlanIndexerQueryRows(const std::vector<uint32_t> &lens,
                                           const std::vector<uint32_t> &cached, uint32_t ranks,
                                           uint32_t pool);
#endif
