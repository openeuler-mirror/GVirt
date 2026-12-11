/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 */
#include "base.h"
#include "auto_tuner.h"
#include "debug.h"
#include "kernels/kernel_param.h"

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
    // 仅用于全decode场景，评分权重固定
    float kvScore = CalcKvRemainderScore(cachedLens, queryLens, tileSize);
    float taskScore = CalcTotalTaskNumRemainderScore(cachedLens, queryLens, headNumInGroup,
                                                     nKVHeads, aicNum, tileSize);
    float tileSizeScore = static_cast<float>(tileSize) / static_cast<float>(MAX_KV_TILE_SIZE);

    // decode场景：KvScore权重0.7，taskScore权重0.2，TileSizeScore权重0.1
    return kvScore * 0.7f + taskScore * 0.2f + tileSizeScore * 0.1f;
}

uint32_t GetBestTileSizeByFitting(const std::vector<uint32_t> &cachedLens, size_t batch,
                                  uint32_t aicNum, uint32_t blockSize)
{
    // 单 batch 下，最优 tasks 与 cachedLen 开根号为正相关，用拟合的公式计算
    if (cachedLens.size() != batch || batch != 1) {
        throw std::runtime_error(std::string(__func__) + ":" + std::to_string(__LINE__) +
                                 ": invalid batch: " + std::to_string(batch) +
                                 ", cachedLens: " + std::to_string(cachedLens.size()));
    }
    double cachedLen = static_cast<double>(cachedLens[0]);

    /*
     * 拟合单 batch 最优 tasks 数量
     * 拟合方式：单独运行 mla 算子，并用 msprof 采集算子耗时拆解，其中 8~128K 单轮下发均优于多轮任务
     * 算子耗时大致以下内容：
     * 1. scalar 每次执行均会有耗时，假设为固定值
     * 2. cube 计算耗时在单轮内包括 QK、SM、SV 三个阶段，并行后计算、通信量均与 tile 正相关
     * 3. vector 耗时主要在核间等待，假设与 taskNum 正相关
     * 综上，latency = scalar_time + cube_time * kvTile + cachedLen / kvTile * vector_time
     * 根据表达式可知，最优 taskNum 及最优 tile 与 cachedLen 呈正相关
     */
    double bestTasks = std::round(1.5 * std::sqrt(cachedLen / 1024.0) + 3);

    // tasks 尽量小于 aicNum 避免多轮开销
    uint32_t bestTasksInt = static_cast<uint32_t>(bestTasks);
    bestTasksInt = bestTasksInt > aicNum ? aicNum : bestTasksInt;
    bestTasksInt = bestTasksInt < 1 ? 1 : bestTasksInt;

    // 选取小 tile 有利于避免 tile 内的浪费，并保证在界内 blockSize 对齐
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

void PickMatmulTiling(uint32_t aicNum, uint64_t m, uint64_t n, uint64_t k, uint64_t weightDtypeBits,
                      bool hasBias, bool hasDeqScale, uint64_t &m0, uint64_t &n0, uint64_t &k0,
                      uint32_t &launchAicNum)
{
    if (m0 == MATMUL_M0_N0_K0_DEFAULT_VALUE || n0 == MATMUL_M0_N0_K0_DEFAULT_VALUE ||
        k0 == MATMUL_M0_N0_K0_DEFAULT_VALUE) {
        m0 = ROUND_UP(m, 32);
        if (m0 > 128) {
            m0 = 128;
        }
        n0 = 256;
        k0 = 1024 / weightDtypeBits;

        uint64_t mLoop = DIV_ROUND_UP(m, m0);
        uint64_t nLoop = DIV_ROUND_UP(n, n0);
        uint64_t totalLoops = mLoop * nLoop;
        uint64_t lastLoops = totalLoops % aicNum;

        // If the data size is small, we should make a data tiling mode
        // to ensure even loads on each AICore.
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
                k0 /= 2;
            }
        }
        if (hasDeqScale && n0 > 256) {
            n0 = 256;  // A2/A3: fixpipe buffer 2k (256 * 8B)
        }
        if (hasBias && n0 > 256) {
            n0 = 256;  // A2/A3: bias buffer 1k (256 * sizeof(MatDtype))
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

// Mirror of the kernel's MapPosToKv causal-boundary mapping (indexer_topk.h):
// token pos for compressRatio<=1 (inclusive of own position), last
// completed-block index otherwise. Int32 math on purpose - the kernel
// compares the same values.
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
    // Measured on 910B (interleaved same-window A/B, medians, vs the macro
    // default 24): tile 17 gains 6.9% on mixed batches and 3.2% on chunked
    // prefill (non-overlapping distributions), while 2048-row prefill is
    // flat at tile 22 (-0.6%, within noise). >4096-row prefill prefers a
    // large tile: 17 is 2.95% slower than even tile 25. The tile-flat tiers
    // (decode-only, >4096) keep the macro default 24: tile 25 regressed
    // 1.6-2.8% there (default work set, non-overlapping distributions), so
    // the ceiling tier stays at the legacy default.
    if (maxSparseQueryLen == 0 || maxSparseQueryLen > 4096) {
        return MAX_INDEXER_Q_TILE_LEN;
    }
    return maxSparseQueryLen <= 2048 ? 22 : 17;
}

uint8_t PickIndexerKvSplit(const std::vector<uint32_t> &cachedLens,
                           const std::vector<uint32_t> &queryLens, uint32_t blockNum, uint32_t topK,
                           uint32_t compressRatio, uint32_t queryTileSize)
{
    // The tile is caller input, so guard it here: 0 would stall the walk loop
    // below (qOffset += 0) and wrap p0End; treat 0 as the compile-time default
    // and clamp above the macro like the kernel's Init does, so the sparse-tile
    // count always reflects the real task granularity.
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

uint32_t GatherMlaFusedWalkEquiv(const std::string &socName)
{
    // Classifier input is XRuntime's socName member (aclrtGetSocName() read
    // once in XRuntime::Init -- no per-op query). A single reduced-bandwidth
    // part, not a generation: 910B4 reports "Ascend910B4" (~0.8T HBM; the
    // measured daily-regression host). Everything else -- the full-bandwidth
    // 93xx generation, 910B3 (same 20 cores but 1.6T), 1.8T 910Bx-class
    // parts, an empty or unknown name -- keeps the default ratio.
    if (socName == "Ascend910B4") {
        return XLITE_GATHER_MLA_FUSED_WALK_EQUIV_910B4;
    }
    return XLITE_GATHER_MLA_FUSED_WALK_EQUIV;
}

bool GatherMlaLargePrefillFusedPays(const std::string &socName, uint32_t maxQueryLen,
                                    uint32_t maxCachedLen, uint32_t topkWidth, uint32_t nLocalHeads)
{
    // Fused pays iff the effective walk c+q/2 clears L* = WALK_EQUIV*topk/nHeads
    // (the walk length whose flash cost equals one topk materialization). See
    // the cost-model derivation at the WALK_EQUIV macros in auto_tuner.h.
    // Part-specific ratio (default/910B4 calibration anchors in
    // auto_tuner.h). At the GLM calibration point (T=2048/H=8): the default
    // L*=10240 -- 8k/16k single-step stays flash, 32k+ single-step and
    // chunk-2+ go fused; 910B4 L*=19968 -- 8k/16k/32k single-step stays
    // flash, 49k+ single-step and chunk-3+ go fused.
    // nLocalHeads == 0 (nHeads == 0 with defTpSize > 0) would SIGFPE the host
    // below; fail safe to the flash baseline instead. ForwardAttnMLAV2DsaCp
    // rejects the config, but ForwardAttnMLACommonV2's divisibility check
    // passes 0 % defTpSize == 0, so it can reach this predicate.
    if (nLocalHeads == 0) {
        return false;
    }
    uint32_t walkEquiv = GatherMlaFusedWalkEquiv(socName);
    return static_cast<uint64_t>(maxCachedLen) + static_cast<uint64_t>(maxQueryLen) / 2 >
           static_cast<uint64_t>(walkEquiv) * topkWidth / nLocalHeads;
}
