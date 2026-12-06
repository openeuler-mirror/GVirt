/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 */
#pragma once
#include "kernel_macro.h"
#include "kernel_param.h"
#include "kernel_operator.h"
// #define XLITE_KERNEL_DEBUG
#include "debug.h"
#include "softmax_attn_aiv.h"
#include "mla_aic_helper.h"

// kernel_macro.h's GmView lives in its vec-only section, while this kernel's
// Init and RunAic also compile on the cube side; raw GM members bind to
// GlobalTensor views through this file-local twin instead.
template <typename T>
__aicore__ inline GlobalTensor<T> GmTensor(__gm__ T *gmPtr)
{
    GlobalTensor<T> t;
    t.SetGlobalBuffer(gmPtr);
    return t;
}

// Unified MLA decode kernel covering both KV cache layouts (dense flag):
//   - sparse : paged KV cache walked via
//     blockTables, with optional top-k token selection (DSA) driven by
//     topkIndices.
//   - dense : contiguous KV cache per query token (gathered) or per batch (expanded).
//     blockTable is unused; densePerQuery selects the cache row layout.
// Top-k selection is independent of the cache layout.
template <typename Dtype>
class MLAV2
{
public:
    __aicore__ inline MLAV2()
    {
    }

    __aicore__ inline void Init(GM_ADDR qAbsorb, GM_ADDR qr, GM_ADDR kCache, GM_ADDR peCache,
                                GM_ADDR topkIndices, GM_ADDR qk, GM_ADDR oAbsorb,
                                GM_ADDR queryStartLoc, GM_ADDR queryLens, GM_ADDR cachedLens,
                                GM_ADDR blockTables, uint32_t nHeads, uint32_t ropeHeadDim,
                                uint32_t kvLoraRank, uint32_t blockSize, uint32_t batch,
                                uint32_t blockTableStride, uint32_t maxSeqLen, float scale,
                                uint32_t topK, uint32_t kCacheStride, uint32_t peCacheStride,
                                uint32_t dense, uint32_t densePerQuery, GM_ADDR zeroGm)
    {
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
        this->qAbsorb = (__gm__ Dtype *)qAbsorb;
        this->qr = (__gm__ Dtype *)qr;
        this->kCache = (__gm__ Dtype *)kCache;
        this->peCache = (__gm__ Dtype *)peCache;
        this->topkIndices = (__gm__ int32_t *)topkIndices;
        this->oAbsorb = (__gm__ Dtype *)oAbsorb;
        this->zeroGm = (__gm__ Dtype *)zeroGm;

        this->queryStartLoc = (__gm__ int32_t *)queryStartLoc;
        this->queryLens = (__gm__ int32_t *)queryLens;
        this->cachedLens = (__gm__ int32_t *)cachedLens;
        this->blockTables = (__gm__ int32_t *)blockTables;

        this->nHeads = nHeads;
        this->ropeHeadDim = ropeHeadDim;
        this->kvLoraRank = kvLoraRank;
        this->batch = batch;
        this->maxSeqLen = maxSeqLen;
        this->kCacheStride = MAX(kCacheStride, maxSeqLen * kvLoraRank);
        this->peCacheStride = MAX(peCacheStride, maxSeqLen * ropeHeadDim);
        this->qkStride = maxSeqLen;
        this->scale = scale;
        this->dense = dense != 0;
        this->densePerQuery = this->dense && densePerQuery != 0;
        this->blockTableStride = this->dense ? 0 : blockTableStride;
        this->topK = topkIndices != nullptr ? topK : 0;

        // MIX_AIC_1_2 kernel: keep raw block_idx/block_num builtins here.
        // The AscendC block-id API returns a subblock-flattened id on the AIV
        // but the raw block id on the AIC, and the qk ping-pong workspace below
        // must be addressed identically by the AIC writer and the AIV reader.
        this->qk[0] = (__gm__ Dtype *)qk + block_idx * XLITE_MAX_M0 * qkStride;
        this->qk[1] = (__gm__ Dtype *)qk + block_idx * XLITE_MAX_M0 * qkStride +
                      block_num * XLITE_MAX_M0 * qkStride;

        svk0 = aicHelper.Init(nHeads, ropeHeadDim, kvLoraRank, this->dense ? 0 : blockSize,
                              kCacheStride, peCacheStride, qkStride, this->dense,
                              GmTensor(this->zeroGm));
    }

    __aicore__ inline void RunAic()
    {
        // set_padding/set_nd_para are cube-side matmul config primitives with no
        // AscendC counterpart in CANN 9.1.0.
        set_padding(0);
        SetAtomicNone();
        set_nd_para((uint64_t)1);

        // Cross-core handshake (AIC side), mode 2 = inner-group aic/aiv sync:
        // flag 0 = QK scores done (AIC->AIV), flag 1 = softmax done (AIV->AIC,
        // waited below).

        int lastBatchIdx, lastQueryTaskOffset, lastQueryTaskLen, last, lastAbsorbOffset,
            lastCalcLen;
        GlobalTensor<Dtype> lastKCache;
        __gm__ uint32_t *lastBlockTable;

        int needDoSV = 0;
        int curr = 0;
        int queryStart = -1;
        int cachedLen = -1;
        int coreOffset = 0;
        for (int batchIdx = 0; batchIdx < batch; batchIdx++) {
            int queryLen = queryLens[batchIdx];

            if (cachedLen < 0) {
                cachedLen = cachedLens[batchIdx];
            }

            __gm__ uint32_t *blockTable = nullptr;
            if (!dense) {
                blockTable = (__gm__ uint32_t *)((uint64_t)blockTables +
                                                 batchIdx * blockTableStride * sizeof(uint32_t));
            }

            // Gathered dense mode: each query token has its own cache row, so tile one
            // query token at a time (queryTileSize = m0 / nHeads = 1 -> m0 = nHeads).
            // Other modes fit m0 to the head count so queryTileSize stays >= 1
            // (and clamp to XLITE_MAX_M0) even when nHeads exceeds XLITE_MAX_M0.
            uint32_t m0 = densePerQuery
                              ? nHeads
                              : XliteFitM0ToHeads(GetOptimalM0(queryLen, cachedLen), nHeads);
            int queryTileSize = m0 / nHeads;
            if (queryTileSize == 0) {
                // nHeads > XLITE_MAX_M0: one query token per tile (mirrors
                // indexer_scores.h:110). Rejected host-side in XliteOpMLAV2.
                queryTileSize = 1;
            }
            int queryNum = DIV_ROUND_UP(queryLen, queryTileSize);
            int taskNum = queryNum;
            int firstCore = (block_idx + block_num - coreOffset) % block_num;
            for (int idx = firstCore; idx < taskNum; idx += block_num) {
                int queryIdx = idx;
                int queryTaskLen = queryTileSize;
                int queryTaskStart = queryIdx * queryTileSize;
                if (queryTaskStart + queryTaskLen > queryLen) {
                    queryTaskLen = queryLen - queryTaskStart;
                }
                uint32_t calcLen = cachedLen + queryTaskStart + queryTaskLen;
                if (dense && calcLen > maxSeqLen) {
                    // The contiguous cache holds at most maxSeqLen tokens.
                    calcLen = maxSeqLen;
                }
                if (queryStart < 0) {
                    queryStart = queryStartLoc[batchIdx];
                }
                int queryTaskOffset = queryStart + queryTaskStart;

                uint32_t cacheRow = densePerQuery ? queryTaskOffset : batchIdx;
                GlobalTensor<Dtype> batchKCache =
                    dense ? GmTensor(kCache + (uint64_t)cacheRow * kCacheStride) : GmTensor(kCache);
                GlobalTensor<Dtype> batchPeCache =
                    dense ? GmTensor(peCache + (uint64_t)cacheRow * peCacheStride)
                          : GmTensor(peCache);

                // QK for queryIdx across heads [0, nHeads).
                uint32_t mhOffset = queryTaskOffset * nHeads;
                uint32_t absorbOffset = mhOffset * kvLoraRank;
                uint32_t qrOffset = mhOffset * ropeHeadDim;

                dbg_printf("block%d: {batch %d, query [%u - %u), headIdx [0 - %u), calcLen %d}"
                           " use %d temp buf: QK\n",
                           block_idx, batchIdx, queryTaskOffset, queryTaskOffset + queryTaskLen,
                           nHeads, calcLen, curr);
                aicHelper.RunAicQK(GmTensor(qAbsorb + (uint64_t)absorbOffset),
                                   GmTensor(qr + (uint64_t)qrOffset), batchKCache, batchPeCache,
                                   queryTaskLen, blockTable, 0, calcLen, GmTensor(qk[curr]));
                CrossCoreSetFlag<2, PIPE_FIX>(0);

                if (needDoSV != 0) {
                    // wait vector softmax done
                    CrossCoreWaitFlag(1);
                    // do softmax * V
                    dbg_printf("block%d: {batch %d, query [%u - %u), headIdx [0 - %u), calcLen %d}"
                               " use %d temp buf: SV\n",
                               block_idx, lastBatchIdx, lastQueryTaskOffset,
                               lastQueryTaskOffset + lastQueryTaskLen, nHeads, lastCalcLen, last);
                    aicHelper.RunAicSV(GmTensor(qk[last]), lastKCache, lastQueryTaskLen,
                                       lastBlockTable, 0, lastCalcLen,
                                       GmTensor(oAbsorb + (uint64_t)lastAbsorbOffset));
                }

                lastBatchIdx = batchIdx;
                lastQueryTaskOffset = queryTaskOffset;
                lastAbsorbOffset = absorbOffset;
                lastQueryTaskLen = queryTaskLen;
                lastCalcLen = calcLen;
                lastKCache = batchKCache;
                lastBlockTable = blockTable;
                last = curr;
                needDoSV = 1;

                curr = 1 - curr;
            }
            coreOffset = (coreOffset + taskNum) % block_num;
            queryStart = -1;
            cachedLen = -1;
        }

        // do last softmax * V
        if (needDoSV != 0) {
            CrossCoreWaitFlag(1);
            dbg_printf("block%d: {batch %d, query [%u - %u), headIdx [0 - %u), calcLen %d}"
                       " use %d temp buf: SV\n",
                       block_idx, lastBatchIdx, lastQueryTaskOffset,
                       lastQueryTaskOffset + lastQueryTaskLen, nHeads, lastCalcLen, last);
            aicHelper.RunAicSV(GmTensor(qk[last]), lastKCache, lastQueryTaskLen, lastBlockTable, 0,
                               lastCalcLen, GmTensor(oAbsorb + (uint64_t)lastAbsorbOffset));
        }
    }

    __aicore__ inline void RunAiv()
    {
        SetAtomicNone();
        // Conservative mask-mode init: RunAivSoftmax/RunAivSoftmaxPingPong mix
        // Level-0 masked calls with the ReduceMaxV2/ReduceSumV2
        // helpers, which read the mask register with the mode pinned at norm /
        // full mask.
        set_mask_norm();
        set_vector_mask((uint64_t)-1, (uint64_t)-1);
        // Cross-core handshake (AIV side), mode 2 = inner-group aic/aiv sync:
        // flag 1 = softmax done (AIV->AIC), set below; flag 0 = QK done
        // (AIC->AIV), waited below.

        int curr = 0;
        int queryStart = -1;
        int cachedLen = -1;
        int coreOffset = 0;
        uint32_t topkStride = topK != 0 ? ROUND_UP(topK, TOPK_RUN_ALIGN) : 0;
        for (int batchIdx = 0; batchIdx < batch; batchIdx++) {
            int queryLen = queryLens[batchIdx];

            if (cachedLen < 0) {
                cachedLen = cachedLens[batchIdx];
            }

            // Gathered dense mode: each query token has its own cache row, so tile one
            // query token at a time (queryTileSize = m0 / nHeads = 1 -> m0 = nHeads).
            // Other modes fit m0 to the head count so queryTileSize stays >= 1
            // (and clamp to XLITE_MAX_M0) even when nHeads exceeds XLITE_MAX_M0.
            uint32_t m0 = densePerQuery
                              ? nHeads
                              : XliteFitM0ToHeads(GetOptimalM0(queryLen, cachedLen), nHeads);
            int queryTileSize = m0 / nHeads;
            if (queryTileSize == 0) {
                // nHeads > XLITE_MAX_M0: one query token per tile (mirrors
                // indexer_scores.h:110). Rejected host-side in XliteOpMLAV2.
                queryTileSize = 1;
            }
            int queryNum = DIV_ROUND_UP(queryLen, queryTileSize);
            int taskNum = queryNum;
            // Raw block_idx/block_num (MIX exception, see Init): the AIC side of
            // this same partition also uses the raw builtins, so both sides
            // agree on the task assignment.
            int firstCore = (block_idx + block_num - coreOffset) % block_num;
            for (int idx = firstCore; idx < taskNum; idx += block_num) {
                int queryIdx = idx;
                int queryTaskLen = queryTileSize;
                int queryTaskStart = queryIdx * queryTileSize;
                if (queryTaskStart + queryTaskLen > queryLen) {
                    queryTaskLen = queryLen - queryTaskStart;
                }
                uint32_t calcLen = cachedLen + queryTaskStart + queryTaskLen;
                if (dense && calcLen > maxSeqLen) {
                    // The contiguous cache holds at most maxSeqLen tokens.
                    calcLen = maxSeqLen;
                }
                if (queryStart < 0) {
                    queryStart = queryStartLoc[batchIdx];
                }
                int queryTaskOffset = queryStart + queryTaskStart;

                int nWork = queryTaskLen * nHeads;
                int nWorkPerCore = DIV_ROUND_UP(nWork, 2);
                int nWorkCurCore = nWorkPerCore;
                uint32_t subIdx = GetSubBlockIdx();
                int nWorkStart = subIdx * nWorkPerCore;
                if (nWorkStart + nWorkCurCore > nWork) {
                    nWorkCurCore = nWork - nWorkStart;
                }
                uint32_t qkOffset = nWorkStart * qkStride;
                uint32_t calcSoftmaxLen = cachedLen + queryTaskStart + 1;
                // Since RunAicSVAbsorb reads (queryTokens, nHeads, 4 * svk0) from QK
                // each time, softmax must be padded to 4 * svk0 to prevent residual values in
                // QK from being included in SV computation along the cached token dimension and
                // degrading accuracy.
                uint32_t outN = ROUND_UP(calcLen, 4 * svk0);
                if (outN > maxSeqLen) {
                    outN = maxSeqLen;
                }

                // wait aic qk done
                CrossCoreWaitFlag(0);

                // do softmax
                int dbgBlockIdx = block_idx;
                dbg_printf("block%d subblock%u: {batch %d, query [%u - %u) "
                           "query x head group [%u - "
                           "%u)} calcSoftmaxLen %u, off %u, stride %u, outN %u, use %d temp buf: "
                           "SOFTMAX\n",
                           dbgBlockIdx, subIdx, batchIdx, queryTaskOffset,
                           queryTaskOffset + queryTaskLen, nWorkStart, nWorkStart + nWorkCurCore,
                           calcSoftmaxLen, nWorkStart, nHeads, outN, curr);
                if (topK == 0) {
                    // expBuf aliases the Dtype qk buffer as fp32.
                    GlobalTensor<float> expBufGm = NullGmTensor<float>();
                    if (m0 <= (XLITE_MAX_M0 - 4)) {
                        expBufGm.SetGlobalBuffer(
                            (__gm__ float *)(qk[curr] + (uint64_t)(m0 + subIdx * 2) * qkStride));
                    }
                    RunAivSoftmax(GmTensor(qk[curr] + qkOffset), expBufGm, nWorkCurCore, qkStride,
                                  calcSoftmaxLen, outN, true, nWorkStart, nHeads, true, scale);
                } else {
                    GlobalTensor<int32_t> topkIndicesGm = NullGmTensor<int32_t>();
                    if (calcLen > topK && topK > 0) {
                        topkIndicesGm.SetGlobalBuffer(topkIndices + topkStride * queryTaskOffset);
                    }
                    RunAivSoftmaxPingPong(GmTensor(qk[curr] + qkOffset), nWorkCurCore, qkStride,
                                          calcSoftmaxLen, outN, true, nWorkStart, nHeads,
                                          NullGmTensor<float>(), NullGmTensor<float>(), true, scale,
                                          0, calcLen > topK ? topkStride : 0, topkIndicesGm);
                }

                CrossCoreSetFlag<2, PIPE_MTE3>(1);
                curr = 1 - curr;
            }
            coreOffset = (coreOffset + taskNum) % block_num;
            queryStart = -1;
            cachedLen = -1;
        }
    }

    __aicore__ inline void Run()
    {
#if defined(__DAV_C220_CUBE__) || defined(__DAV_C310_CUBE__)
        RunAic();
#elif defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
        RunAiv();
#endif
    }

private:
    // GM bindings stay raw pointers; views are bound at each use site via the
    // file-local GmTensor helper above so the tensor positions stay compile-time.
    __gm__ Dtype *qAbsorb;
    __gm__ Dtype *qr;
    __gm__ Dtype *kCache;
    __gm__ Dtype *peCache;
    __gm__ int32_t *topkIndices;
    __gm__ Dtype *oAbsorb;
    __gm__ Dtype *qk[PINGPONG_BUF_NUM];
    __gm__ Dtype *zeroGm;

    MlaAicHelper<Dtype> aicHelper;

    __gm__ int32_t *queryStartLoc;
    __gm__ int32_t *queryLens;
    __gm__ int32_t *cachedLens;
    __gm__ int32_t *blockTables;

    uint32_t nHeads;
    uint32_t ropeHeadDim;
    uint32_t kvLoraRank;
    uint32_t batch;
    uint32_t blockTableStride;
    uint32_t maxSeqLen;
    float scale;
    uint32_t topK;
    uint32_t kCacheStride;
    uint32_t peCacheStride;
    uint32_t qkStride;
    int svk0;
    bool dense;
    bool densePerQuery;
};

#define MLA_V2_FUNC_DEFINE(dtype)                                                                  \
    extern "C" __global__ __aicore__ void mla_v2_##dtype(                                          \
        GM_ADDR qAbsorb, GM_ADDR qr, GM_ADDR kCache, GM_ADDR peCache, GM_ADDR topkIndices,         \
        GM_ADDR qk, GM_ADDR oAbsorb, GM_ADDR queryStartLoc, GM_ADDR queryLens, GM_ADDR cachedLens, \
        GM_ADDR blockTables, uint32_t nHeads, uint32_t ropeHeadDim, uint32_t kvLoraRank,           \
        uint32_t blockSize, uint32_t batch, uint32_t blockTableStride, uint32_t maxSeqLen,         \
        float scale, uint32_t topK, uint32_t kCacheStride, uint32_t peCacheStride, uint32_t dense, \
        uint32_t densePerQuery, GM_ADDR zeroGm)                                                    \
    {                                                                                              \
        MLAV2<dtype> op;                                                                           \
        op.Init(qAbsorb, qr, kCache, peCache, topkIndices, qk, oAbsorb, queryStartLoc, queryLens,  \
                cachedLens, blockTables, nHeads, ropeHeadDim, kvLoraRank, blockSize, batch,        \
                blockTableStride, maxSeqLen, scale, topK, kCacheStride, peCacheStride, dense,      \
                densePerQuery, zeroGm);                                                            \
        op.Run();                                                                                  \
    }
