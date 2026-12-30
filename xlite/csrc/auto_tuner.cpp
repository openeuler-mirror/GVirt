/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 */
#include "base.h"
#include "auto_tuner.h"
#include "debug.h"
#include "kernels/kernel_param.h"
#include <algorithm>

// same logic with flash attention/mla kernels
static uint32_t CalcTaskNum(uint32_t cachedLen, uint32_t queryLen, uint32_t headNumInGroup,
                            uint32_t nKVHeads, uint32_t tileSize)
{
    uint32_t queryTileSize = XLITE_MAX_M0 / headNumInGroup;
    if (queryTileSize == 0) {
        queryTileSize = XLITE_MAX_M0;
    }

    uint32_t queryNum = DIV_ROUND_UP(queryLen, queryTileSize);
    uint32_t totalLen = cachedLen + queryLen;
    uint32_t kvNum = DIV_ROUND_UP(totalLen, tileSize);

    uint32_t taskNum = queryNum * nKVHeads * kvNum;
    uint32_t validTaskNum = 0;

    for (uint32_t idx = 0; idx < taskNum; idx++) {
        uint32_t kvIdx = idx % kvNum;
        uint32_t queryIdx = idx / (kvNum * nKVHeads);

        uint32_t queryTaskStart = queryIdx * queryTileSize;
        uint32_t queryTaskLen = queryTileSize;
        if (queryTaskStart + queryTaskLen > queryLen) {
            queryTaskLen = queryLen - queryTaskStart;
        }

        uint32_t calcLen = cachedLen + queryTaskStart + queryTaskLen;
        uint32_t kvOffset = kvIdx * tileSize;

        if (calcLen <= kvOffset) {
            continue;
        }
        validTaskNum++;
    }
    return validTaskNum;
}

static float CalcTotalTaskNumRemainderScore(std::vector<uint32_t> &cachedLens,
                                            std::vector<uint32_t> &queryLens,
                                            uint32_t headNumInGroup, uint32_t nKVHeads,
                                            uint32_t aicNum, uint32_t tileSize)
{
    uint32_t totalTaskNum = 0;
    for (size_t i = 0; i < cachedLens.size(); i++) {
        uint32_t kvLen = cachedLens[i] + queryLens[i];
        // ignore vllm pad seq
        if (kvLen == 1) {
            continue;
        }
        totalTaskNum +=
            CalcTaskNum(cachedLens[i], queryLens[i], headNumInGroup, nKVHeads, tileSize);
    }

    uint32_t remainder = totalTaskNum % aicNum;
    if (remainder == 0) {
        return 1.0f;
    }
    return static_cast<float>(remainder) / static_cast<float>(aicNum);
}

static float CalcKvRemainderScore(std::vector<uint32_t> &cachedLens,
                                  std::vector<uint32_t> &queryLens, uint32_t tileSize)
{
    float totalScore = 0.0f;
    int batch = 0;
    for (size_t i = 0; i < cachedLens.size(); i++) {
        uint32_t kvLen = cachedLens[i] + queryLens[i];
        // ignore vllm pad seq
        if (kvLen == 1) {
            continue;
        }
        uint32_t remainder = kvLen % tileSize;
        float score;
        if (remainder == 0) {
            score = 1.0f;
        } else {
            score = static_cast<float>(remainder) / static_cast<float>(tileSize);
        }
        totalScore += score;
        batch++;
    }
    return batch == 0 ? 0.0f : totalScore / static_cast<float>(batch);
}

static float CalcTileScore(std::vector<uint32_t> &cachedLens, std::vector<uint32_t> &queryLens,
                           uint32_t headNumInGroup, uint32_t nKVHeads, uint32_t aicNum,
                           uint32_t tileSize)
{
    // Decode-only heuristic; the scoring weights below are fixed.
    float kvScore = CalcKvRemainderScore(cachedLens, queryLens, tileSize);
    float taskScore = CalcTotalTaskNumRemainderScore(cachedLens, queryLens, headNumInGroup,
                                                     nKVHeads, aicNum, tileSize);
    float tileSizeScore = static_cast<float>(tileSize) / static_cast<float>(MAX_KV_TILE_SIZE);

    return kvScore * 0.7f + taskScore * 0.2f + tileSizeScore * 0.1f;
}

uint32_t GetBestTileSizeByFitting(const std::vector<uint32_t> &cachedLens, size_t batch,
                                  uint32_t aicNum, uint32_t blockSize)
{
    // Single batch: the optimal task count scales with sqrt(cachedLen); use the fitted
    // formula below.
    if (cachedLens.size() != batch || batch != 1) {
        throw std::runtime_error(std::string(__func__) + ":" + std::to_string(__LINE__) +
                                 ": invalid batch: " + std::to_string(batch) +
                                 ", cachedLens: " + std::to_string(cachedLens.size()));
    }
    double cachedLen = static_cast<double>(cachedLens[0]);

    // Fitted optimal task count: latency = scalar_time + cube_time * kvTile + (cachedLen /
    // kvTile) * vector_time — scalar cost is fixed per launch, cube (QK/SM/SV) scales with
    // the tile, vector cost is cross-core waiting ~ taskNum — measured via msprof on the
    // standalone mla op (8..128K: single-round dispatch beats multi-round), so the optimal
    // taskNum and tile grow with cachedLen.
    double bestTasks = std::round(1.5 * std::sqrt(cachedLen / 1024.0) + 3);

    // Keep tasks <= aicNum to avoid multi-round dispatch overhead.
    uint32_t bestTasksInt = static_cast<uint32_t>(bestTasks);
    bestTasksInt = bestTasksInt > aicNum ? aicNum : bestTasksInt;
    bestTasksInt = bestTasksInt < 1 ? 1 : bestTasksInt;

    // A small tile avoids intra-tile waste; round up to blockSize and clamp in range.
    uint32_t cachedLenInt = static_cast<uint32_t>(std::ceil(cachedLen));
    uint32_t tile = DIV_ROUND_UP(cachedLenInt, bestTasksInt);
    tile = ROUND_UP(tile, blockSize);
    tile = tile > MAX_KV_TILE_SIZE ? MAX_KV_TILE_SIZE : tile;
    tile = tile < SINGLE_BATCH_MIN_KV_TILE_SIZE ? SINGLE_BATCH_MIN_KV_TILE_SIZE : tile;
    return tile;
}

uint32_t GetBestTileSizeByScores(std::vector<uint32_t> &cachedLens,
                                 std::vector<uint32_t> &queryLens, uint32_t headNumInGroup,
                                 uint32_t nKVHeads, uint32_t blockSize, uint32_t aicNum)
{
    float maxScore = -1.0f;
    uint32_t bestTileSize = MAX_KV_TILE_SIZE;

    for (uint32_t tileSize = MAX_KV_TILE_SIZE; tileSize >= MIN_KV_TILE_SIZE;
         tileSize -= blockSize) {
        float score =
            CalcTileScore(cachedLens, queryLens, headNumInGroup, nKVHeads, aicNum, tileSize);
        if (score > maxScore) {
            maxScore = score;
            bestTileSize = tileSize;
        }
    }
    return bestTileSize;
}

uint32_t GetTileSizeOfCachedKV(std::vector<uint32_t> &cachedLens, std::vector<uint32_t> &queryLens,
                               uint32_t headNumInGroup, uint32_t nKVHeads, uint32_t blockSize,
                               uint32_t aicNum)
{
    bool isDecode = true;
    uint32_t bestTileSize = MAX_KV_TILE_SIZE;
    size_t batch = queryLens.size();
    for (size_t i = 0; i < queryLens.size(); i++) {
        if (queryLens[i] != 1) {
            isDecode = false;
            break;
        }
    }

    // TODO prefill case
    if (!isDecode) {
        if (aicNum == 20) {
            return 8192;
        } else if (aicNum == 24) {
            return 6016;
        }
        return 8192;
    }

    if (batch == 1) {
        bestTileSize = GetBestTileSizeByFitting(cachedLens, batch, aicNum, blockSize);
    } else {
        bestTileSize = GetBestTileSizeByScores(cachedLens, queryLens, headNumInGroup, nKVHeads,
                                               blockSize, aicNum);
    }
#ifdef XLITE_DEBUG_ON_TUNER
    {  // enabled at build time via XLITE_DEBUG_ON=tuner (or =all)
        XDebugStream s(__func__);
        s << "cachedLens[" << batch << "]: [";
        for (uint32_t i = 0; i < batch; i++) {
            s << cachedLens[i] << ((i == batch - 1) ? "" : ", ");
        }
        s << "]" << std::endl;
        s << "queryLens[" << batch << "]: [";
        for (uint32_t i = 0; i < batch; i++) {
            s << queryLens[i] << ((i == batch - 1) ? "" : ", ");
        }
        s << "]" << std::endl;
        s << "selected kvTileSize: " << bestTileSize << std::endl;
    }
#endif
    return bestTileSize;
}

void PickMatmulTiling(uint32_t aicNum, uint64_t l0cBytes, uint64_t biasBufBytes,
                      uint64_t deqBufBytes, uint64_t m, uint64_t n, uint64_t k,
                      uint64_t weightDtypeBits, bool hasBias, bool hasDeqScale, uint64_t &m0,
                      uint64_t &n0, uint64_t &k0, uint32_t &launchAicNum, bool mxScales)
{
    if (m0 == MATMUL_M0_N0_K0_DEFAULT_VALUE || n0 == MATMUL_M0_N0_K0_DEFAULT_VALUE ||
        k0 == MATMUL_M0_N0_K0_DEFAULT_VALUE) {
        m0 = ROUND_UP(m, 32);
        if (m0 > 128) {
            m0 = 128;
        }
        // Arch-specific base tile: the L0C-full fractal column count at m0=128 —
        // 256 on 2201 (the historical default), 512 on 3510 (the A5-swept
        // optimum), capped at 512.
        n0 = l0cBytes / (128 * sizeof(uint32_t));
        if (n0 > 512) {
            n0 = 512;
        }
        k0 = 1024 / weightDtypeBits;

        uint64_t mLoop = DIV_ROUND_UP(m, m0);
        uint64_t nLoop = DIV_ROUND_UP(n, n0);
        uint64_t totalLoops = mLoop * nLoop;
        uint64_t lastLoops = totalLoops % aicNum;

        // If the data size is small, we should make a data tiling mode
        // to ensure even loads on each AICore. The tier logic itself is
        // generation-neutral: each generation runs it from its own base
        // tile above, adjusting for its own aicNum.
        if (totalLoops < static_cast<uint64_t>(3) * aicNum &&
            (lastLoops != 0 && lastLoops < aicNum / 2)) {
            if (n <= static_cast<uint64_t>(32) * aicNum) {
                m0 = m0 > 64 ? 64 : m0;
                n0 = 64;
            } else if (n <= static_cast<uint64_t>(64) * aicNum) {
                n0 = 64;
            } else if (n <= static_cast<uint64_t>(128) * aicNum) {
                n0 = 128;
            } else if (n <= static_cast<uint64_t>(256) * aicNum) {
                n0 = 256;
            } else {
                m0 = m0 > 64 ? 64 : m0;
                n0 = 384;
            }
        }
        // Single-Mmad K depth follows the final n0 tier: the budget is
        // dtype-invariant (k0 * dtypeSize halves with k0), so L0B = 2 * n0 *
        // k0 * dtypeSize stays within 64KB at every tier (256/1024 and
        // 512/512-bits are both exactly 64KB; 384 is 48KB).
        k0 = n0 > 256 ? 512 / weightDtypeBits : 1024 / weightDtypeBits;

        // Clamp n0 to the smaller staging window's column count: the C2
        // BiasTable stages n0 4-byte entries, the fixpipe FB deqTensor n0
        // 8-byte ones (2201: 256 columns; 3510: 512). Explicit m0/n0/k0
        // callers skip the whole resolver (all-or-nothing); kernel-side
        // MATMUL_N0_MAX is the defensive bound for them.
        uint64_t n0Clamp = std::min(biasBufBytes / sizeof(uint32_t), deqBufBytes / 8);
        if ((hasBias || hasDeqScale) && n0 > n0Clamp) {
            n0 = n0Clamp;
        }
    }
    if (mxScales) {
        // Mirror of the Mx L1 layout in Matmul::Init (2 data + 2 e8m0 scale slots per
        // side); shrink k0 until the footprint fits dav_c310's 512KB L1. Data tiles
        // scale with the operand bit width (fp8=8b, packed fp4x2=4b); the e8m0 scale
        // windows (k/64 pairs x 2B) are dtype-independent.
        constexpr uint64_t mxL1Budget = 512ULL * 1024;
        auto mxL1Bytes = [](uint64_t m0_, uint64_t n0_, uint64_t k0_, uint64_t bits) {
            return 2ULL * (m0_ * k0_ * bits + n0_ * k0_ * bits / 2 + m0_ * k0_ / 4 + n0_ * k0_ / 8);
        };
        uint64_t l1Bytes = mxL1Bytes(m0, n0, k0, weightDtypeBits);
        while (l1Bytes > mxL1Budget && k0 > 64) {
            k0 /= 2;
            l1Bytes = mxL1Bytes(m0, n0, k0, weightDtypeBits);
        }
        if (l1Bytes > mxL1Budget) {
            throw std::runtime_error("PickMatmulTiling: mx L1 footprint exceeds 512KB!");
        }
    }
    uint64_t totalLoops = DIV_ROUND_UP(m, m0) * DIV_ROUND_UP(n, n0);
    launchAicNum = totalLoops > aicNum ? aicNum : totalLoops;
    if (launchAicNum == 0) {
        launchAicNum = 1;
    }
}

uint32_t PickMinBlockNum(uint32_t coreNum, uint64_t totalRows)
{
    if (totalRows == 0 || coreNum <= 1) {
        return 1;
    }
    return totalRows >= coreNum ? coreNum : static_cast<uint32_t>(totalRows);
}

// Mirror of the kernel's MapPosToKv causal-boundary mapping (indexer_topk.h): token pos
// for compressRatio<=1 (inclusive of own position), last completed-block index otherwise.
// Int32 math on purpose — the kernel compares the same values.
static int32_t MapPosToKv(int32_t pos, uint32_t compressRatio)
{
    return compressRatio <= 1 ? pos : (pos + 1) / static_cast<int32_t>(compressRatio) - 1;
}

uint32_t PickIndexerQTile(const std::vector<uint32_t> &cachedLens,
                          const std::vector<uint32_t> &queryLens, uint32_t topK,
                          uint32_t compressRatio)
{
    // Largest prefill with real sparse work (crosses the dense boundary); decode
    // rows and fully-dense prefills do not depend on the tile.
    uint32_t maxSparseQueryLen = 0;
    for (size_t b = 0; b < queryLens.size(); b++) {
        uint32_t queryLen = queryLens[b];
        if (queryLen <= 1) {
            continue;
        }
        int32_t p0Start = MapPosToKv(static_cast<int32_t>(cachedLens[b]), compressRatio);
        int32_t p0End =
            MapPosToKv(static_cast<int32_t>(cachedLens[b] + queryLen - 1), compressRatio);
        if (p0End >= static_cast<int32_t>(topK) && p0Start < p0End) {
            maxSparseQueryLen = std::max(maxSparseQueryLen, queryLen);
        }
    }
    // Measured on 910B (interleaved same-window A/B, medians, vs macro default 24): tile
    // 17 gains 6.9% on mixed batches and 3.2% on chunked prefill, while 2048-row prefill
    // is flat at 22 (-0.6%, noise); >4096-row prefill prefers a large tile (17 is 2.95%
    // slower than tile 25). Tile-flat tiers (decode-only, >4096) keep the macro default:
    // tile 25 regressed 1.6-2.8% there.
    if (maxSparseQueryLen == 0 || maxSparseQueryLen > 4096) {
        return MAX_INDEXER_Q_TILE_LEN;
    }
    return maxSparseQueryLen <= 2048 ? 22 : 17;
}

uint8_t PickIndexerKvSplit(const std::vector<uint32_t> &cachedLens,
                           const std::vector<uint32_t> &queryLens, uint32_t blockNum, uint32_t topK,
                           uint32_t compressRatio, uint32_t queryTileSize)
{
    // The tile is caller input: 0 would stall the walk loop below (qOffset += 0) and wrap
    // p0End, so clamp it to the macro default like the kernel's Init, keeping the
    // sparse-tile count at the real task granularity.
    if (queryTileSize == 0 || queryTileSize > MAX_INDEXER_Q_TILE_LEN) {
        queryTileSize = MAX_INDEXER_Q_TILE_LEN;
    }
    uint64_t sparseTiles = 0;
    for (size_t b = 0; b < queryLens.size(); b++) {
        uint32_t queryLen = queryLens[b];
        uint32_t cachedLen = cachedLens[b];
        for (uint32_t qOffset = 0; qOffset < queryLen; qOffset += queryTileSize) {
            uint32_t taskLen = std::min(queryTileSize, queryLen - qOffset);
            int32_t p0End =
                MapPosToKv(static_cast<int32_t>(cachedLen + qOffset + taskLen - 1), compressRatio);
            if (p0End >= static_cast<int32_t>(topK)) {
                sparseTiles++;
            }
        }
    }
    return sparseTiles < blockNum / 2 ? 1 : 0;
}

bool FusedMatmulDeQuantBeneficial(uint64_t m, uint64_t k, bool dynQuant)
{
    if (m >= 8192) {
        return true;
    }
    if (dynQuant) {
        return m >= 6144 && k > 2048;
    }
    return m >= 6144 && k >= 1024;
}

bool FusedGroupMatmulDequantBeneficial(uint64_t m, uint64_t n, uint64_t k)
{
    return m >= 4096 && k >= 1024 && n >= 2048;
}

uint32_t GatherMlaFusedWalkEquiv(const std::string &socName, bool mixedStep)
{
    // Classifier input is XRuntime's socName member (aclrtGetSocName() read
    // once in XRuntime::Init -- no per-op query). A single reduced-bandwidth
    // part, not a generation: 910B4 reports "Ascend910B4" (~0.8T HBM; the
    // measured daily-regression host). Everything else -- the full-bandwidth
    // 93xx generation, 910B3 (same 20 cores but 1.6T), 1.8T 910Bx-class
    // parts, an empty or unknown name -- keeps the default ratio.
    // 910B4 splits by step composition: pure large-prefill steps keep the
    // offline anchor (78, fused chunk-3 won 1.57x in the offline 32k prefill);
    // mixed decode+chunk steps use the mixed ratio (200) -- at the same walk
    // the fused route also serves the co-batched decode entries and measured
    // slower than flash across the chunk-3/4 band (26.12.18 box A/B). Rationale
    // and anchors at the WALK_EQUIV macros in auto_tuner.h.
    if (socName == "Ascend910B4") {
        return mixedStep ? XLITE_GATHER_MLA_FUSED_WALK_EQUIV_910B4_MIXED
                         : XLITE_GATHER_MLA_FUSED_WALK_EQUIV_910B4;
    }
    return XLITE_GATHER_MLA_FUSED_WALK_EQUIV;
}

std::pair<uint32_t, uint32_t> GatherMlaLargePrefillWalkMax(const std::vector<uint32_t> &lens,
                                                           const std::vector<uint32_t> &cachedLens,
                                                           uint32_t batch,
                                                           uint32_t smallPrefillThreshold)
{
    // The walk the fused-vs-flash economics actually hinge on is each large-prefill
    // entry's own cached + q/2 (see the rationale at the auto_tuner.h declaration).
    // The batch maxima cannot stand in for it: in a mixed step a decoder's cached
    // (largest in the batch) pairs with a chunker's query (also largest, different
    // sequence) and the fictional walk over-fuses. Walks are compared in uint64:
    // cached + q/2 fits uint32 on the supported maxModelLen range, but the sum is
    // compared against L* arithmetic done in the same width there.
    uint32_t walkQuery = 0;
    uint32_t walkCached = 0;
    uint64_t maxWalk = 0;
    for (uint32_t i = 0; i < batch; i++) {
        if (i >= lens.size() || i >= cachedLens.size()) {
            break;
        }
        const uint32_t q = lens[i];
        if (q <= smallPrefillThreshold) {
            continue;
        }
        const uint64_t walk = static_cast<uint64_t>(cachedLens[i]) + static_cast<uint64_t>(q) / 2;
        if (walk > maxWalk) {
            maxWalk = walk;
            walkQuery = q;
            walkCached = cachedLens[i];
        }
    }
    return {walkQuery, walkCached};
}

bool GatherMlaLargePrefillFusedPays(const std::string &socName, uint32_t walkQuery,
                                    uint32_t walkCached, uint32_t topkWidth, uint32_t nLocalHeads,
                                    bool mixedStep)
{
    // Fused pays iff the effective walk c+q/2 clears L* = WALK_EQUIV*topk/nHeads
    // (derivation and per-part calibration at the WALK_EQUIV macros in auto_tuner.h;
    // the walk inputs are per-entry -- see GatherMlaLargePrefillWalkMax).
    // At the GLM calibration point (T=2048/H=8): default L*=10240 — 8k/16k single-step
    // stays flash, 32k+ single-step and chunk-2+ go fused. 910B4 splits by step
    // composition: pure large-prefill steps L*=19968 — 8k/16k/32k single-step
    // flash (the offline -29% shape stays excluded), chunk-3+ fused (the offline
    // 32k prefill anchor: fused chunk-3 won 1.57x); mixed decode+chunk steps
    // L*=51200 — 8k/16k/32k flash
    // throughout (the fused route also serves the co-batched decode entries and
    // measured slower than flash across the chunk-3/4 band), chunk-7 (walk ≥ 53248)
    // and beyond fused.
    // nLocalHeads == 0 (nHeads == 0 with defTpSize > 0) would SIGFPE the host below; fail
    // safe to the flash baseline — ForwardAttnMLACommonV2's divisibility check passes
    // 0 % defTpSize == 0, so a 0-head config can reach this predicate.
    if (nLocalHeads == 0) {
        return false;
    }
    uint32_t walkEquiv = GatherMlaFusedWalkEquiv(socName, mixedStep);
    return static_cast<uint64_t>(walkCached) + static_cast<uint64_t>(walkQuery) / 2 >
           static_cast<uint64_t>(walkEquiv) * topkWidth / nLocalHeads;
}

std::vector<uint32_t> PlanIndexerQueryRows(const std::vector<uint32_t> &lens,
                                           const std::vector<uint32_t> &cached, uint32_t ranks,
                                           uint32_t pool)
{
    if (ranks < 2 || ranks > 8 || pool == 0 || lens.size() != cached.size()) {
        return {};
    }
    uint64_t rows = 0;
    for (auto n : lens) {
        rows += n;
    }
    if (rows < 1024ull * ranks || rows > UINT32_MAX) {
        return {};
    }
    // Host metadata only, once per PrepareAttn; no D2H or per-layer H2D table.
    std::vector<uint64_t> costs;
    costs.reserve(rows);
    uint64_t total = 0;
    for (size_t b = 0; b < lens.size(); ++b) {
        for (uint32_t t = 0; t < lens[b]; ++t) {
            total += (static_cast<uint64_t>(cached[b]) + t + 1) / pool;
            costs.push_back(total);
        }
    }
    if (total < 16ull * 1024 * 1024) {
        return {};
    }
    std::vector<uint32_t> bounds(ranks + 1);
    bounds.back() = rows;
    for (uint32_t r = 1; r < ranks; ++r) {
        bounds[r] = std::lower_bound(costs.begin(), costs.end(), total * r / ranks) - costs.begin();
        bounds[r] = std::max(bounds[r], bounds[r - 1] + 1);
    }
    for (uint32_t r = ranks - 1; r > 0; --r) {
        bounds[r] = std::min(bounds[r], bounds[r + 1] - 1);
    }
    // Bound transient exchange storage to twice an equal-row split. Highly
    // unequal histories retain a bounded uniform split instead of allocating
    // up to TP times the full index table on every rank.
    const uint32_t cap = 2 * ((rows + ranks - 1) / ranks);
    for (uint32_t r = 0; r < ranks; ++r) {
        if (bounds[r + 1] - bounds[r] > cap) {
            for (uint32_t i = 0; i <= ranks; ++i) {
                bounds[i] = rows * i / ranks;
            }
            break;
        }
    }
    return bounds;
}
