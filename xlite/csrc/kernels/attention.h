/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
 */
#pragma once
#include "kernel_macro.h"
#include "kernel_param.h"
#include "kernel_operator.h"
// #define XLITE_KERNEL_DEBUG
#include "debug.h"
#include "softmax_attn_aiv.h"
#include "attention_aic_helper.h"

template <typename Dtype>
class Attention
{
public:
    __aicore__ inline Attention()
    {
    }

    __aicore__ inline void Init(GM_ADDR input, GM_ADDR kCache, GM_ADDR vCache, GM_ADDR qk,
                                GM_ADDR output, GM_ADDR queryStartLoc, GM_ADDR queryLens,
                                GM_ADDR cachedLens, GM_ADDR blockTables, uint32_t kCacheStride,
                                uint32_t vCacheStride, uint32_t nHeads, uint32_t nKVHeads,
                                uint32_t headSize, uint32_t blockSize, uint32_t batch,
                                uint32_t blockTableStride, uint32_t maxSeqLen, GM_ADDR zeroGm)
    {
        this->input.SetGlobalBuffer((__gm__ Dtype *)input);
        this->kCache.SetGlobalBuffer((__gm__ Dtype *)kCache);
        this->vCache.SetGlobalBuffer((__gm__ Dtype *)vCache);
        this->output.SetGlobalBuffer((__gm__ Dtype *)output);
        this->zeroGm.SetGlobalBuffer((__gm__ Dtype *)zeroGm);

        this->queryStartLoc = (__gm__ int32_t *)queryStartLoc;
        this->queryLens = (__gm__ int32_t *)queryLens;
        this->cachedLens = (__gm__ int32_t *)cachedLens;
        this->blockTables = (__gm__ int32_t *)blockTables;

        this->nHeads = nHeads;
        this->nKVHeads = nKVHeads;
        this->nQKVHeads = nHeads + 2 * nKVHeads;
        this->headNumInGroup = nHeads / nKVHeads;
        this->headSize = headSize;
        this->blockSize = blockSize;
        this->batch = batch;
        this->blockTableStride = blockTableStride;
        this->maxSeqLen = maxSeqLen;
        this->groupMemSize = headNumInGroup * headSize;

        // block_idx/block_num stay raw CCE builtins: this is a MIX kernel (the task
        // type has no explicit KERNEL_TASK_TYPE_DEFAULT and is auto-inferred by the
        // CANN build as attention_<dtype>_0_mix_{aic,aiv}) and Init runs on both the
        // AIC and the AIV. AscendC GetBlockIdx() returns a subblock-flattened index
        // on the AIV (get_block_idx() * get_subblockdim() + get_subblockid()) while
        // the AIC sees the raw block id, so the two sides would disagree on this qk
        // ping-pong split (AIC writes the QK/SV scores, AIV reads them for softmax)
        // and on the per-task rotation, desynchronizing the CrossCoreWaitFlag /
        // CrossCoreSetFlag (ffts) handshake. They
        // are only interchangeable when subblockdim == 1 (pure AIV kernels). On the
        // AIC, GetBlockIdx()/GetBlockNum() return the raw values (the RunAic
        // dbg_printf uses are pre-existing and equivalent there).
        // get_subblockid -> GetSubBlockIdx is 1:1 (raw subblock id).
        this->qk[0].SetGlobalBuffer(((__gm__ Dtype *)qk) + block_idx * XLITE_MAX_M0 * maxSeqLen);
        this->qk[1].SetGlobalBuffer(((__gm__ Dtype *)qk) +
                                    (block_idx + block_num) * XLITE_MAX_M0 * maxSeqLen);

        aicHelper.Init(nHeads, nKVHeads, headNumInGroup, headSize, blockSize, kCacheStride,
                       vCacheStride, maxSeqLen, this->zeroGm);
    }

    __aicore__ inline void RunAic()
    {
        // set_padding/set_nd_para are cube-side matmul/fixpipe config primitives
        // with no AscendC equivalent in CANN 9.1 (same
        // retained surface as indexer_topk/cxa/flash_attention), kept as-is.
        set_padding(0);
        SetAtomicNone();
        set_nd_para((uint64_t)1);

        // Cross-core handshake (AIC side): CrossCoreSetFlag<2, PIPE_FIX> /
        // CrossCoreWaitFlag replace ffts_cross_core_sync / wait_flag_dev (the dav_c220
        // impl encodes the same config word 1 | mode<<4 | flag<<8 internally; mode 2 =
        // inner-group aic/aiv sync). Flag 0 = QK scores done (AIC->AIV), 1 = softmax
        // done (AIV->AIC, waited below).
        uint32_t lastOutOffset, lastCalcLen;
        int lastQueryTaskLen, lastkvHeadIdx, lastQkIdx;
        __gm__ uint32_t *lastBlockTable;

        int needDoSV = 0;
        int totalIdx = 0;
        int curr = 0;
        int queryStart = -1;
        int cachedLen = -1;
        for (int batchIdx = 0; batchIdx < batch; batchIdx++) {
            int queryLen = queryLens[batchIdx];
            __gm__ uint32_t *blockTable =
                (__gm__ uint32_t *)((uint64_t)blockTables +
                                    batchIdx * blockTableStride * sizeof(uint32_t));

            if (cachedLen < 0) {
                cachedLen = cachedLens[batchIdx];
            }

            uint32_t m0 = XliteFitM0ToHeads(GetOptimalM0(queryLen, cachedLen), headNumInGroup);
            int queryTileSize = m0 / headNumInGroup;
            if (queryTileSize == 0) {
                // headNumInGroup > XLITE_MAX_M0: one query token per tile (mirrors
                // indexer_scores.h:110). The old `queryTileSize = m0` fallback packed
                // m0 * headNumInGroup rows into one tile, overrunning the XLITE_MAX_M0-row L1 A
                // buffers and the qk workspace, and colliding with the softmax
                // scratch parked at rows [m0, m0 + 4). See XliteFitM0ToHeads.
                queryTileSize = 1;
            }

            int queryNum = DIV_ROUND_UP(queryLen, queryTileSize);
            int taskNum = queryNum * nKVHeads;
            for (int idx = 0; idx < taskNum; idx++, totalIdx++) {
                // raw block_idx/block_num: the task rotation must stay identical on
                // the AIC and the AIV - see the MIX note in Init.
                if (totalIdx % block_num !=
                    ((totalIdx / block_num) % 2 == 0 ? block_idx : block_num - 1 - block_idx)) {
                    continue;
                }
                int kvHeadIdx = idx % nKVHeads;
                int queryIdx = idx / nKVHeads;
                int queryTaskLen = queryTileSize;
                int queryTaskStart = queryIdx * queryTileSize;
                if (queryTaskStart + queryTaskLen > queryLen) {
                    queryTaskLen = queryLen - queryTaskStart;
                }
                if (queryStart < 0) {
                    queryStart = queryStartLoc[batchIdx];
                }
                int queryTaskOffset = queryStart + queryTaskStart;
                int kvHeadOffset = kvHeadIdx * groupMemSize;

                // do queryIdx & kvHeadIdx's QK
                uint32_t qOffset = queryTaskOffset * headSize * nQKVHeads + kvHeadOffset;
                if (cachedLen < 0) {
                    cachedLen = cachedLens[batchIdx];
                }
                uint32_t calcLen = cachedLen + queryTaskStart + queryTaskLen;
                dbg_printf("block%d: batch %d query start %u query [%u - %u) do QK kvHeadIdx %u "
                           "calcLen %u, use %d qk buf\n",
                           GetBlockIdx(), batchIdx, queryStart, queryTaskOffset,
                           queryTaskOffset + queryTaskLen, kvHeadIdx, calcLen, curr);
                aicHelper.RunAicQK(input[qOffset], this->kCache, queryTaskLen, kvHeadIdx,
                                   blockTable, 0, calcLen, qk[curr]);
                CrossCoreSetFlag<2, PIPE_FIX>(0);

                if (needDoSV != 0) {
                    // wait vector softmax done
                    CrossCoreWaitFlag(1);
                    // do softmax * V
                    dbg_printf("block%d: do SV kvHeadIdx %u calcLen %u, use %d qk buf\n",
                               GetBlockIdx(), lastkvHeadIdx, lastCalcLen, lastQkIdx);
                    aicHelper.RunAicSV(qk[lastQkIdx], this->vCache, lastQueryTaskLen, lastkvHeadIdx,
                                       lastBlockTable, 0, lastCalcLen, output[lastOutOffset], true,
                                       this->zeroGm);
                }

                lastOutOffset = queryTaskOffset * headSize * nHeads + kvHeadOffset;
                lastQueryTaskLen = queryTaskLen;
                lastkvHeadIdx = kvHeadIdx;
                lastBlockTable = blockTable;
                lastCalcLen = calcLen;
                lastQkIdx = curr;
                needDoSV = 1;

                curr = 1 - curr;
            }
            queryStart = -1;
            cachedLen = -1;
        }

        // do last softmax * V
        if (needDoSV != 0) {
            CrossCoreWaitFlag(1);
            dbg_printf("block%d: do SV kvHeadIdx %u calcLen %u, use %d qk buf\n", GetBlockIdx(),
                       lastkvHeadIdx, lastCalcLen, lastQkIdx);
            aicHelper.RunAicSV(qk[lastQkIdx], this->vCache, lastQueryTaskLen, lastkvHeadIdx,
                               lastBlockTable, 0, lastCalcLen, output[lastOutOffset], true,
                               this->zeroGm);
        }
    }

    __aicore__ inline void RunAiv()
    {
        SetAtomicNone();
        // The raw mask init stays (conservative keep):
        // the softmax callees (softmax_attn_aiv.h) still mix retained
        // CCE-surface tree-reduction helpers (ReduceMaxV2/ReduceSumV2) with
        // Level-0 masked calls that only write the mask register without
        // restoring the mode, so the entry state stays pinned at norm + full
        // mask. The callees re-init identically at their own entries.
        set_mask_norm();
        set_vector_mask((uint64_t)-1, (uint64_t)-1);

        // Cross-core handshake (AIV side): flag 1 = softmax done (AIV->AIC), set
        // below; flag 0 = QK done (AIC->AIV), waited below. Same CrossCore* encoding
        // as RunAic (mode 2 = inner-group aic/aiv sync).
        int totalIdx = 0;
        int curr = 0;
        int cachedLen = -1;
        for (int batchIdx = 0; batchIdx < batch; batchIdx++) {
            int queryLen = queryLens[batchIdx];
            __gm__ uint32_t *blockTable =
                (__gm__ uint32_t *)((uint64_t)blockTables +
                                    batchIdx * blockTableStride * sizeof(uint32_t));

            if (cachedLen < 0) {
                cachedLen = cachedLens[batchIdx];
            }

            uint32_t m0 = XliteFitM0ToHeads(GetOptimalM0(queryLen, cachedLen), headNumInGroup);
            int queryTileSize = m0 / headNumInGroup;
            if (queryTileSize == 0) {
                // headNumInGroup > XLITE_MAX_M0: one query token per tile (mirrors
                // indexer_scores.h:110). The old `queryTileSize = m0` fallback packed
                // m0 * headNumInGroup rows into one tile, overrunning the XLITE_MAX_M0-row L1 A
                // buffers and the qk workspace, and colliding with the softmax
                // scratch parked at rows [m0, m0 + 4). See XliteFitM0ToHeads.
                queryTileSize = 1;
            }

            int queryNum = DIV_ROUND_UP(queryLen, queryTileSize);
            int taskNum = queryNum * nKVHeads;
            for (int idx = 0; idx < taskNum; idx++, totalIdx++) {
                // raw block_idx/block_num: the task rotation must stay identical on
                // the AIC and the AIV - see the MIX note in Init.
                if (totalIdx % block_num !=
                    ((totalIdx / block_num) % 2 == 0 ? block_idx : block_num - 1 - block_idx)) {
                    continue;
                }
                int kvHeadIdx = idx % nKVHeads;
                int queryIdx = idx / nKVHeads;
                int queryTaskLen = queryTileSize;
                int queryTaskStart = queryIdx * queryTileSize;
                if (queryTaskStart + queryTaskLen > queryLen) {
                    queryTaskLen = queryLen - queryTaskStart;
                }

                int nWork = queryTaskLen * headNumInGroup;
                int nWorkPerCore = DIV_ROUND_UP(nWork, 2);
                int nWorkCurCore = nWorkPerCore;
                uint32_t subIdx = GetSubBlockIdx();
                int nWorkStart = subIdx * nWorkPerCore;
                if (nWorkStart + nWorkCurCore > nWork) {
                    nWorkCurCore = nWork - nWorkStart;
                }
                uint32_t qkOffset = nWorkStart * maxSeqLen;
                if (cachedLen < 0) {
                    cachedLen = cachedLens[batchIdx];
                }
                uint32_t calcLen = cachedLen + queryTaskStart + 1;
                uint32_t outN = ROUND_UP(cachedLen + queryTaskStart + queryTaskLen, blockSize);

                // wait aic qk done
                CrossCoreWaitFlag(0);

                // do softmax
                int dbgBlockIdx = block_idx;
                dbg_printf(
                    "block%d subblock%u: batch %d do softmax kvHeadIdx %u m %d calcLen %u outN "
                    "%u mask off %u, use %d qk buf\n",
                    dbgBlockIdx, subIdx, batchIdx, kvHeadIdx, nWorkCurCore, calcLen, outN,
                    nWorkStart, curr);
                // expBuf aliases the Dtype qk buffer as fp32.
                GlobalTensor<float> expBufGm = NullGmTensor<float>();
                if (m0 <= (XLITE_MAX_M0 - 4)) {
                    expBufGm.SetGlobalBuffer(
                        (__gm__ float *)qk[curr][(m0 + subIdx * 2) * maxSeqLen].GetPhyAddr());
                }
                RunAivSoftmax(qk[curr][qkOffset], expBufGm, nWorkCurCore, maxSeqLen, calcLen, outN,
                              true, nWorkStart, headNumInGroup);

                CrossCoreSetFlag<2, PIPE_MTE3>(1);
                curr = 1 - curr;
            }
            cachedLen = -1;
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
    GlobalTensor<Dtype> input;
    GlobalTensor<Dtype> kCache;
    GlobalTensor<Dtype> vCache;
    GlobalTensor<Dtype> qk[PINGPONG_BUF_NUM];
    GlobalTensor<Dtype> output;
    GlobalTensor<Dtype> zeroGm;

    __gm__ int32_t *queryStartLoc;
    __gm__ int32_t *queryLens;
    __gm__ int32_t *cachedLens;
    __gm__ int32_t *blockTables;

    uint32_t nHeads;
    uint32_t nKVHeads;
    uint32_t nQKVHeads;
    uint32_t headNumInGroup;
    uint32_t headSize;
    uint32_t blockSize;
    uint32_t batch;
    uint32_t blockTableStride;
    uint32_t maxSeqLen;
    uint32_t groupMemSize;

    AicHelper<Dtype> aicHelper;
};

#define ATTN_FUNC_DEFINE(dtype)                                                                 \
    extern "C" __global__ __aicore__ void attention_##dtype(                                    \
        GM_ADDR input, GM_ADDR kCache, GM_ADDR vCache, GM_ADDR qk, GM_ADDR output,              \
        GM_ADDR queryStartLoc, GM_ADDR queryLens, GM_ADDR cachedLens, GM_ADDR blockTables,      \
        uint32_t kCacheStride, uint32_t vCacheStride, uint32_t nHeads, uint32_t nKVHeads,       \
        uint32_t headSize, uint32_t blockSize, uint32_t batch, uint32_t blockTableStride,       \
        uint32_t maxSeqLen, GM_ADDR zeroGm)                                                     \
    {                                                                                           \
        Attention<dtype> op;                                                                    \
        op.Init(input, kCache, vCache, qk, output, queryStartLoc, queryLens, cachedLens,        \
                blockTables, kCacheStride, vCacheStride, nHeads, nKVHeads, headSize, blockSize, \
                batch, blockTableStride, maxSeqLen, zeroGm);                                    \
        op.Run();                                                                               \
    }
