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
#include "ring_sync.h"
#include "mla_aic_helper.h"

template <typename Dtype>
class FLASHMLAV2
{
public:
    __aicore__ inline FLASHMLAV2()
    {
    }

    __aicore__ inline void Init(GM_ADDR qAbsorb, GM_ADDR qr, GM_ADDR kCache, GM_ADDR peCache,
                                GM_ADDR topkIndices, GM_ADDR qk, GM_ADDR sv, GM_ADDR max,
                                GM_ADDR sum, GM_ADDR lastMax, GM_ADDR lastSum, GM_ADDR sync,
                                GM_ADDR oAbsorb, GM_ADDR queryStartLoc, GM_ADDR queryLens,
                                GM_ADDR cachedLens, GM_ADDR blockTables, uint32_t nHeads,
                                uint32_t ropeHeadDim, uint32_t kvLoraRank, uint32_t blockSize,
                                uint32_t batch, uint32_t blockTableStride, float scale,
                                uint32_t tileSizeOfCachedKV, uint32_t topK,
                                uint32_t kCacheStride = 0, uint32_t peCacheStride = 0,
                                uint32_t dense = 0, GM_ADDR zeroGm = 0)
    {
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
        this->qAbsorb.SetGlobalBuffer((__gm__ Dtype *)qAbsorb);
        this->qr.SetGlobalBuffer((__gm__ Dtype *)qr);
        this->kCache.SetGlobalBuffer((__gm__ Dtype *)kCache);
        this->peCache.SetGlobalBuffer((__gm__ Dtype *)peCache);
        this->topkIndices = (__gm__ int32_t *)topkIndices;
        this->oAbsorb.SetGlobalBuffer((__gm__ Dtype *)oAbsorb);
        this->zeroGm.SetGlobalBuffer((__gm__ Dtype *)zeroGm);

        this->queryStartLoc = (__gm__ int32_t *)queryStartLoc;
        this->queryLens = (__gm__ int32_t *)queryLens;
        this->cachedLens = (__gm__ int32_t *)cachedLens;
        this->blockTables = (__gm__ int32_t *)blockTables;

        this->nHeads = nHeads;
        this->ropeHeadDim = ropeHeadDim;
        this->kvLoraRank = kvLoraRank;
        this->batch = batch;
        this->dense = dense != 0;
        this->blockTableStride = blockTableStride;
        this->kCacheStride = MAX(kCacheStride, blockSize * kvLoraRank);
        this->peCacheStride = MAX(peCacheStride, blockSize * ropeHeadDim);
        this->scale = scale;
        this->topK = (topkIndices == nullptr) ? 0 : topK;
        this->tileSizeOfCachedKV = tileSizeOfCachedKV;
        this->qkStride = tileSizeOfCachedKV;
        ringSync.Init(sync);

        // MIX_AIC_1_2 kernel: block_idx/block_num stay raw CCE builtins (here
        // and in the RunAic/RunAiv task splits). AscendC GetBlockIdx() flattens
        // subblocks on the AIV (get_block_idx() * get_subblockdim() +
        // get_subblockid()) while the AIC sees the raw value, so swapping them
        // breaks the task split and the qk/sv ping-pong workspace addressing
        // between the AIC writer and the AIV reader.
        // get_subblockid -> GetSubBlockIdx is 1:1 (both return the raw
        // subblock id) and is safe to migrate.
        this->qk[0].SetGlobalBuffer((__gm__ Dtype *)qk + block_idx * XLITE_MAX_M0 * qkStride);
        this->qk[1].SetGlobalBuffer((__gm__ Dtype *)qk + block_idx * XLITE_MAX_M0 * qkStride +
                                    block_num * XLITE_MAX_M0 * qkStride);
        this->sv[0].SetGlobalBuffer(((__gm__ Dtype *)sv) + block_idx * XLITE_MAX_M0 * kvLoraRank);
        this->sv[1].SetGlobalBuffer(((__gm__ Dtype *)sv) + block_idx * XLITE_MAX_M0 * kvLoraRank +
                                    block_num * XLITE_MAX_M0 * kvLoraRank);
        this->max[0].SetGlobalBuffer(((__gm__ float *)max) + block_idx * XLITE_MAX_M0 * 2 +
                                     GetSubBlockIdx() * XLITE_MAX_M0);
        this->max[1].SetGlobalBuffer(((__gm__ float *)max) + block_idx * XLITE_MAX_M0 * 2 +
                                     GetSubBlockIdx() * XLITE_MAX_M0 +
                                     block_num * XLITE_MAX_M0 * 2);
        this->sum[0].SetGlobalBuffer(((__gm__ float *)sum) + block_idx * XLITE_MAX_M0 * 2 +
                                     GetSubBlockIdx() * XLITE_MAX_M0);
        this->sum[1].SetGlobalBuffer(((__gm__ float *)sum) + block_idx * XLITE_MAX_M0 * 2 +
                                     GetSubBlockIdx() * XLITE_MAX_M0 +
                                     block_num * XLITE_MAX_M0 * 2);
        this->lastMax.SetGlobalBuffer((__gm__ float *)lastMax);
        this->lastSum.SetGlobalBuffer((__gm__ float *)lastSum);

        svk0 = aicHelper.Init(nHeads, ropeHeadDim, kvLoraRank, this->dense ? 0 : blockSize,
                              kCacheStride, peCacheStride, qkStride, this->dense, this->zeroGm);
    }

    __aicore__ inline void RunAic()
    {
        // set_padding/set_nd_para are cube-side matmul config intrinsics with no
        // AscendC equivalent in CANN 9.1 (same retained surface as the other
        // flash-family cube entries); kept as-is.
        set_padding(0);
        SetAtomicNone();
        set_nd_para((uint64_t)1);

        // Cross-core handshake (AIC side): CrossCoreSetFlag<2, PIPE_FIX> /
        // CrossCoreWaitFlag replace ffts_cross_core_sync / wait_flag_dev (the dav_c220
        // impl encodes the same config word 1 | mode<<4 | flag<<8 internally; mode 2 =
        // inner-group aic/aiv sync). Flag 0 = QK scores done, 1 = SV update done
        // (both AIC->AIV), flag 2 = softmax done (AIV->AIC, waited below).

        int lastBatchIdx, lastQueryTaskOffset, lastQueryTaskLen, last, lastKvOffset, lastKvLen;
        GlobalTensor<Dtype> lastKCache;
        __gm__ uint32_t *lastBlockTable;

        int queryTileSize = XLITE_MAX_M0 / nHeads;
        if (queryTileSize == 0) {
            // nHeads > XLITE_MAX_M0: one query token per tile, matching mla_v2.h.
            // Rejected host-side in XliteOpFlashMLAV2 (mSize = nHeads would overrun
            // the XLITE_MAX_M0-row qk workspace).
            queryTileSize = 1;
        }
        int needDoSV = 0;
        int totalIdx = 0;
        int curr = 0;
        int queryStart = -1;
        for (int batchIdx = 0; batchIdx < batch; batchIdx++) {
            int queryLen = queryLens[batchIdx];
            int cachedLen = cachedLens[batchIdx];
            GlobalTensor<Dtype> batchKCache = kCache;
            GlobalTensor<Dtype> batchPeCache = peCache;
            __gm__ uint32_t *blockTable = nullptr;
            if (dense) {
                batchKCache = kCache[(uint64_t)batchIdx * kCacheStride];
                batchPeCache = peCache[(uint64_t)batchIdx * peCacheStride];
            } else {
                blockTable = (__gm__ uint32_t *)((uint64_t)blockTables +
                                                 batchIdx * blockTableStride * sizeof(uint32_t));
            }

            int queryNum = DIV_ROUND_UP(queryLen, queryTileSize);
            int kvNum = DIV_ROUND_UP(cachedLen + queryLen, tileSizeOfCachedKV);
            int taskNum = queryNum * kvNum;
            for (int idx = 0; idx < taskNum; idx++) {
                int kvIdx = idx % kvNum;
                int queryIdx = idx / kvNum;
                int queryTaskLen = queryTileSize;
                int queryTaskStart = queryIdx * queryTileSize;
                if (queryTaskStart + queryTaskLen > queryLen) {
                    queryTaskLen = queryLen - queryTaskStart;
                }
                uint32_t calcLen = cachedLen + queryTaskStart + queryTaskLen;
                int kvOffset = kvIdx * tileSizeOfCachedKV;
                if (calcLen <= kvOffset) {
                    continue;
                }
                if (totalIdx % block_num != block_idx) {
                    totalIdx++;
                    continue;
                }
                totalIdx++;

                int kvLen = tileSizeOfCachedKV;
                if (kvOffset + kvLen > calcLen) {
                    kvLen = calcLen - kvOffset;
                }

                if (queryStart < 0) {
                    queryStart = queryStartLoc[batchIdx];
                }
                int queryTaskOffset = queryStart + queryTaskStart;

                // do queryIdx & (0，nHeads)'s QK
                uint32_t mhOffset = queryTaskOffset * nHeads;
                uint32_t absorbOffset = mhOffset * kvLoraRank;
                uint32_t qrOffset = mhOffset * ropeHeadDim;

                dbg_printf("block%d: {batch %d, query [%u - %u), headIdx [0 - %u), "
                           "kv [%u - %u)} use %d temp buf: QK\n",
                           GetBlockIdx(), batchIdx, queryTaskOffset, queryTaskOffset + queryTaskLen,
                           nHeads, kvOffset, kvOffset + kvLen, curr);
                aicHelper.RunAicQK(qAbsorb[absorbOffset], qr[qrOffset], batchKCache, batchPeCache,
                                   queryTaskLen, blockTable, kvOffset, kvLen, qk[curr]);
                CrossCoreSetFlag<2, PIPE_FIX>(0);

                if (needDoSV != 0) {
                    // wait vector softmax done
                    CrossCoreWaitFlag(2);
                    // do softmax * V
                    dbg_printf("block%d: {batch %d, query [%u - %u), headIdx [0 - %u), "
                               "kv [%u - %u)} use %d temp buf: SV\n",
                               GetBlockIdx(), lastBatchIdx, lastQueryTaskOffset,
                               lastQueryTaskOffset + lastQueryTaskLen, nHeads, kvOffset,
                               kvOffset + kvLen, last);
                    aicHelper.RunAicSV(qk[last], lastKCache, lastQueryTaskLen, lastBlockTable,
                                       lastKvOffset, lastKvLen, sv[last]);
                    CrossCoreSetFlag<2, PIPE_FIX>(1);
                }

                lastBatchIdx = batchIdx;
                lastQueryTaskOffset = queryTaskOffset;
                lastQueryTaskLen = queryTaskLen;
                lastKCache = batchKCache;
                lastBlockTable = blockTable;
                lastKvOffset = kvOffset;
                lastKvLen = kvLen;
                last = curr;
                needDoSV = 1;

                curr = 1 - curr;
            }
            queryStart = -1;
        }

        // do last softmax * V
        if (needDoSV != 0) {
            CrossCoreWaitFlag(2);
            dbg_printf("block%d: {batch %d, query [%u - %u), headIdx [0 - %u), "
                       "kv [%u - %u)} use %d temp buf: SV\n",
                       GetBlockIdx(), lastBatchIdx, lastQueryTaskOffset,
                       lastQueryTaskOffset + lastQueryTaskLen, nHeads, lastKvOffset,
                       lastKvOffset + lastKvLen, last);
            aicHelper.RunAicSV(qk[last], lastKCache, lastQueryTaskLen, lastBlockTable, lastKvOffset,
                               lastKvLen, sv[last]);
            CrossCoreSetFlag<2, PIPE_FIX>(1);
        }
    }

    __aicore__ inline void RunAiv()
    {
        SetAtomicNone();
        // Conservative mask-mode init kept from the legacy entry: RunAiv itself
        // issues no vector instructions and RunAivSoftmaxPingPong/Update re-init
        // at their own entry (softmax_attn_aiv.h), but those functions mix
        // Level-0 masked calls with the raw-pointer tree-reduction helpers that read the mask
        // register, so keep the full-mask norm state here too.
        set_mask_norm();
        set_vector_mask((uint64_t)-1, (uint64_t)-1);
        // Cross-core handshake (AIV side): flag 2 = softmax done (AIV->AIC), set
        // below; flags 0/1 = QK/SV done (AIC->AIV), waited below. Same CrossCore*
        // encoding as RunAic (mode 2 = inner-group aic/aiv sync).

        int dbgBlockIdx = block_idx;

        int lastBatchIdx, lastQueryTaskLen, last, lastKvOffset, lastKvLen, lastQueryTaskOffset,
            lastWorkStart, lastWorkCurCore, lastActualCalcSoftmaxLen;
        int lastIsLastKvTile;
        uint32_t lastOutOffset;

        int queryTileSize = XLITE_MAX_M0 / nHeads;
        if (queryTileSize == 0) {
            // nHeads > XLITE_MAX_M0: one query token per tile, matching mla_v2.h.
            // Rejected host-side in XliteOpFlashMLAV2 (mSize = nHeads would overrun
            // the XLITE_MAX_M0-row qk workspace).
            queryTileSize = 1;
        }
        int needDoUpdate = 0;
        int totalIdx = 0;
        int curr = 0;
        int queryStart = -1;
        int resetPrevCore = 0;
        uint32_t topkStride = topK != 0 ? ROUND_UP(topK, TOPK_RUN_ALIGN) : 0;
        for (int batchIdx = 0; batchIdx < batch; batchIdx++) {
            int queryLen = queryLens[batchIdx];
            int cachedLen = cachedLens[batchIdx];

            int queryNum = DIV_ROUND_UP(queryLen, queryTileSize);
            int kvNum = DIV_ROUND_UP(cachedLen + queryLen, tileSizeOfCachedKV);
            int taskNum = queryNum * kvNum;
            for (int idx = 0; idx < taskNum; idx++) {
                int kvIdx = idx % kvNum;
                int queryIdx = idx / kvNum;
                int queryTaskLen = queryTileSize;
                int queryTaskStart = queryIdx * queryTileSize;
                if (queryTaskStart + queryTaskLen > queryLen) {
                    queryTaskLen = queryLen - queryTaskStart;
                }
                uint32_t calcLen = cachedLen + queryTaskStart + queryTaskLen;
                int kvOffset = kvIdx * tileSizeOfCachedKV;
                if (calcLen <= kvOffset) {
                    continue;
                }
                if (totalIdx % block_num != block_idx) {
                    totalIdx++;
                    continue;
                }
                totalIdx++;

                int kvLen = tileSizeOfCachedKV;
                if (kvOffset + kvLen > calcLen) {
                    kvLen = calcLen - kvOffset;
                }

                if (queryStart < 0) {
                    queryStart = queryStartLoc[batchIdx];
                }
                int queryTaskOffset = queryStart + queryTaskStart;

                uint32_t outOffset = queryTaskOffset * nHeads;

                int isLastKvTile = (kvOffset + kvLen == calcLen) ? 1 : 0;

                int nWork = queryTaskLen * nHeads;
                int nWorkPerCore = DIV_ROUND_UP(nWork, 2);
                int nWorkCurCore = nWorkPerCore;
                int nWorkStart = GetSubBlockIdx() * nWorkPerCore;
                if (nWorkStart + nWorkCurCore > nWork) {
                    nWorkCurCore = nWork - nWorkStart;
                }
                uint32_t qkOffset = nWorkStart * qkStride;
                uint32_t calcSoftmaxLen = cachedLen + queryTaskStart + 1;
                int actualCalcSoftmaxLen = calcSoftmaxLen - kvOffset;
                if (actualCalcSoftmaxLen > kvLen) {
                    actualCalcSoftmaxLen = kvLen;
                }
                // Since RunAicSVAbsorb reads (queryTokens, nHeads, 4 * svk0) from QK
                // each time, softmax must be padded to 4 * svk0 to prevent residual values in
                // QK from being included in SV computation along the cached token dimension and
                // degrading accuracy.
                uint32_t outN = ROUND_UP(kvLen, 4 * svk0);
                if (outN > tileSizeOfCachedKV) {
                    outN = tileSizeOfCachedKV;
                }

                // wait aic qk done
                CrossCoreWaitFlag(0);

                // do softmax
                dbg_printf(
                    "block%d subblock%u: {batch %d, query [%u - %u) "
                    "query x head group [%u - "
                    "%u) "
                    "kv [%u - %u)} calcSoftmaxLen %u, off %u, stride %u, outN %u, use %d temp buf: "
                    "SOFTMAX\n",
                    dbgBlockIdx, GetSubBlockIdx(), batchIdx, queryTaskOffset,
                    queryTaskOffset + queryTaskLen, nWorkStart, nWorkStart + nWorkCurCore, kvOffset,
                    kvOffset + kvLen, actualCalcSoftmaxLen, nWorkStart, nHeads, outN, curr);
                GlobalTensor<int32_t> topkIndicesGm = NullGmTensor<int32_t>();
                if (calcLen > topK && topK > 0) {
                    topkIndicesGm.SetGlobalBuffer(topkIndices + topkStride * queryTaskOffset);
                }
                RunAivSoftmaxPingPong(qk[curr][qkOffset], nWorkCurCore, qkStride,
                                      actualCalcSoftmaxLen, outN, true, nWorkStart, nHeads,
                                      max[curr][nWorkStart], sum[curr][nWorkStart], true, scale,
                                      kvOffset, calcLen > topK ? topkStride : 0, topkIndicesGm);
                CrossCoreSetFlag<2, PIPE_MTE3>(2);

                if (needDoUpdate != 0) {
                    // wait aic sv done
                    CrossCoreWaitFlag(1);
                    if (lastKvOffset != 0) {
                        ringSync.WaitPrevCore();
                        resetPrevCore = 1;
                    }
                    dbg_printf("block%d subblock%u: {batch %d, query [%u - %u)"
                               "query x head group [%u "
                               "- %u) "
                               "kv [%u - %u)} use %d temp buf: UPDATE\n",
                               dbgBlockIdx, GetSubBlockIdx(), lastBatchIdx, lastQueryTaskOffset,
                               lastQueryTaskOffset + lastQueryTaskLen, lastWorkStart,
                               lastWorkStart + lastWorkCurCore, lastKvOffset,
                               lastKvOffset + lastKvLen, last);
                    // do update with sv[last] & sum[last] & max[last] & prevcore's sum[last] &
                    // max[last]
                    RunAivSoftmaxUpdate(sv[last][lastWorkStart * kvLoraRank],
                                        max[last][lastWorkStart], sum[last][lastWorkStart],
                                        oAbsorb[lastOutOffset * kvLoraRank], lastMax[lastOutOffset],
                                        lastSum[lastOutOffset], lastWorkCurCore, nHeads, kvLoraRank,
                                        lastKvOffset == 0, lastActualCalcSoftmaxLen, true,
                                        lastWorkStart, nHeads);
                    if (!lastIsLastKvTile) {
                        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
                        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
                        ringSync.SetNextCore();
                    }
                }

                lastBatchIdx = batchIdx;
                lastQueryTaskOffset = queryTaskOffset;
                lastQueryTaskLen = queryTaskLen;
                lastWorkStart = nWorkStart;
                lastWorkCurCore = nWorkCurCore;
                lastOutOffset = outOffset;
                lastKvOffset = kvOffset;
                lastKvLen = kvLen;
                lastIsLastKvTile = isLastKvTile;
                lastActualCalcSoftmaxLen = actualCalcSoftmaxLen;
                last = curr;
                needDoUpdate = 1;
                curr = 1 - curr;
            }
            queryStart = -1;
        }

        // do last update
        if (needDoUpdate != 0) {
            // wait aic sv done
            CrossCoreWaitFlag(1);
            if (lastKvOffset != 0) {
                ringSync.WaitPrevCore();
                resetPrevCore = 1;
            }
            dbg_printf("block%d subblock%u: {batch %d, query [%u - %u)"
                       "query x head group [%u "
                       "- %u) "
                       "kv [%u - %u)} use %d temp buf: UPDATE\n",
                       dbgBlockIdx, GetSubBlockIdx(), lastBatchIdx, lastQueryTaskOffset,
                       lastQueryTaskOffset + lastQueryTaskLen, lastWorkStart,
                       lastWorkStart + lastWorkCurCore, lastKvOffset, lastKvOffset + lastKvLen,
                       last);
            // do update with sv[last] & sum[last] & max[last] & prevcore's sum[last] &
            // max[last]
            RunAivSoftmaxUpdate(sv[last][lastWorkStart * kvLoraRank], max[last][lastWorkStart],
                                sum[last][lastWorkStart], oAbsorb[lastOutOffset * kvLoraRank],
                                lastMax[lastOutOffset], lastSum[lastOutOffset], lastWorkCurCore,
                                nHeads, kvLoraRank, lastKvOffset == 0, lastActualCalcSoftmaxLen,
                                true, lastWorkStart, nHeads);
            if (!lastIsLastKvTile) {
                SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
                ringSync.SetNextCore();
            }
        }
        PipeBarrier<PIPE_ALL>();
        if (resetPrevCore) {
            ringSync.ResetPrevCore();
        }
    }

    __aicore__ inline void Run()
    {
#ifdef __DAV_C220_CUBE__
        RunAic();
#elif __DAV_C220_VEC__
        RunAiv();
#endif
    }

private:
    RingSync<Dtype> ringSync;
    GlobalTensor<Dtype> qAbsorb;
    GlobalTensor<Dtype> qr;
    GlobalTensor<Dtype> kCache;
    GlobalTensor<Dtype> peCache;
    __gm__ int32_t *topkIndices;
    GlobalTensor<Dtype> oAbsorb;
    GlobalTensor<Dtype> qk[PINGPONG_BUF_NUM];
    GlobalTensor<Dtype> sv[PINGPONG_BUF_NUM];
    GlobalTensor<float> max[PINGPONG_BUF_NUM];
    GlobalTensor<float> sum[PINGPONG_BUF_NUM];
    GlobalTensor<float> lastMax;
    GlobalTensor<float> lastSum;
    GlobalTensor<Dtype> zeroGm;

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
    float scale;
    uint32_t topK;
    uint32_t kCacheStride;
    uint32_t peCacheStride;
    uint32_t qkStride;
    uint32_t tileSizeOfCachedKV;
    bool dense;
    int svk0;
};

#define FLASH_MLA_V2_FUNC_DEFINE(dtype)                                                        \
    extern "C" __global__ __aicore__ void flash_mla_v2_##dtype(                                \
        GM_ADDR qAbsorb, GM_ADDR qr, GM_ADDR kCache, GM_ADDR peCache, GM_ADDR topkIndices,     \
        GM_ADDR qk, GM_ADDR sv, GM_ADDR max, GM_ADDR sum, GM_ADDR lastMax, GM_ADDR lastSum,    \
        GM_ADDR sync, GM_ADDR oAbsorb, GM_ADDR queryStartLoc, GM_ADDR queryLens,               \
        GM_ADDR cachedLens, GM_ADDR blockTables, uint32_t nHeads, uint32_t ropeHeadDim,        \
        uint32_t kvLoraRank, uint32_t blockSize, uint32_t batch, uint32_t blockTableStride,    \
        float scale, uint32_t tileSizeOfCachedKV, uint32_t topK, uint32_t kCacheStride,        \
        uint32_t peCacheStride, uint32_t dense, GM_ADDR zeroGm)                                \
    {                                                                                          \
        FLASHMLAV2<dtype> op;                                                                  \
        op.Init(qAbsorb, qr, kCache, peCache, topkIndices, qk, sv, max, sum, lastMax, lastSum, \
                sync, oAbsorb, queryStartLoc, queryLens, cachedLens, blockTables, nHeads,      \
                ropeHeadDim, kvLoraRank, blockSize, batch, blockTableStride, scale,            \
                tileSizeOfCachedKV, topK, kCacheStride, peCacheStride, dense, zeroGm);         \
        op.Run();                                                                              \
    }
