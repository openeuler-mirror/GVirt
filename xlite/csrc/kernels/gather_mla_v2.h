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
#include "gather_sparse_kv_cache.h"

// XLITE_GATHER_MLA_ROW_TILE / XLITE_GATHER_MLA_TILE_WS_PHASES come from op.h;
// redefined here so the header compiles standalone (keep in sync). The tile
// workspace is triple-buffered, one phase per pipeline stage: gather writes
// tile N into phase N%3, QK reads it one step behind, deferred SV two steps
// behind -- 2 phases would collide (tile N-2's SV would read the phase tile
// N's gather writes). Each phase holds ROW_TILE*block_num rows, one per
// (group, tile-row) pair; within a phase, row r of group g lands at
// r*block_num + block_idx -- groups never alias.
#ifndef XLITE_GATHER_MLA_ROW_TILE
#define XLITE_GATHER_MLA_ROW_TILE 1
#endif
#ifndef XLITE_GATHER_MLA_TILE_WS_PHASES
#define XLITE_GATHER_MLA_TILE_WS_PHASES 3
#endif

// Cross-core flag ids of the fused pipeline; all inner-group mode=2
// (AIC:AIV=1:2), owned here:
#define MLA_DENSE_FLAG_QK_DONE 0  // AIC->AIV: one QK done (per row)
#define MLA_DENSE_FLAG_SM_DONE 1  // AIV->AIC: one softmax done (per row tile)
// AIV->AIC: gather of one row tile done (set once the tile's gather MTE3
// retires; the CUBE half waits it before the tile's QK, so the AIC never
// reads an ungathered workspace row).
#define MLA_DENSE_FLAG_GATHER 2

// Row base (the global row mapping to workspace row 0) of the tile whose
// first row is batch-local token firstIdx, on the triple-buffered dense
// workspace: -block_idx disambiguates MIX groups (row r of group g lands at
// r*block_num + block_idx), wsPhase selects the phase. Shared by the AIC
// read side and the AIV gather side so they cannot drift.
__aicore__ inline int32_t MlaTileWsRowBase(int32_t queryStart, uint32_t firstIdx, uint32_t wsPhase)
{
    uint32_t tileWsRows = XLITE_GATHER_MLA_ROW_TILE * block_num;
    return queryStart + (int32_t)firstIdx - (int32_t)block_idx - (int32_t)(wsPhase * tileWsRows);
}

// ============================================================================
// FusionGatherMLAV2: the fused gather_mla_v2 operator
// ============================================================================
//
// One MIX_AIC_1_2 launch fuses the whole DSA dense-attention sequence --
// per-row gather (MTE2/MTE3), QK (cube), softmax (vector), SV (cube) -- over
// a per-query-row dense layout. Routing lives in one caller (model.cpp's
// ForwardAttnMLAV2); the canonical host contract is XliteOpGatherMLAV2
// (op.h/op.cpp).
//
// Structured like FusionMatmulDequantPipeline (AIC/AIV boundary inside #if
// branches, single-stage helpers per half): RunTileByIdx walks one
// ROW_TILE-row tile through the four stages -- gather, QK, softmax, SV --
// with two one-tile-lag deferrals: the SV of tile N runs on tile N+1's entry
// (behind flag1), the softmax of tile N on tile N+1's entry (behind
// flag0*N). Row r covers batch-local token firstIdx + r*rowStride. Flag
// set/wait counts pair 1:1 (flag0 with a wait, flag1 with an SV), keeping
// both halves balanced.
//
// Gather is group-aligned (groupIdx % block_num == block_idx, matching the
// AIC's firstCore): no cross-group workspace sharing, no all-core sync. The
// gather subOp is the standalone kernel's GatherSparseKVCache class on its
// fused path; the AIV-half UB (softmax region + gather slots) is laid out by
// LayoutAivFusedUb, derived from PlanSoftmaxLongUb + the subOp's slot
// helpers.
template <typename Dtype>
class FusionGatherMLAV2
{
public:
    // Row-tile batching: gather ROW_TILE query rows per tile, then one
    // softmax + SV round trip. Held at 1: decode-shaped callers have <= 1
    // group row (nGroupRows <= 1 whenever queryLen <= block_num) and small
    // batches route to the serial two-op path (model.cpp), while the
    // large-prefill route already runs flat per-chunk time at 1 (measured
    // 22ms/chunk, query=8192/topk=2048); a wider tile only inflates the
    // ROW_TILE*block_num rows-per-phase workspace (at topK=2048/kvLoraRank=
    // 512/aicNum=20: ~503MB+63MB at 4 vs ~126MB+16MB at 1). The multi-row
    // machinery below (curRows>1 per-row loops, r*nHeads row offsets,
    // r*rowStride causal lens) stays dormant. Re-enabling ROW_TILE > 1
    // requires:
    //   1. the host geometry check in op.cpp stays the only enforcement of
    //      ROW_TILE*nHeads + 4 <= XLITE_MAX_M0: the softmax's expBuf parks
    //      at qk rows [nHeads, nHeads+4), so wider tiles overwrite it;
    //   2. scaling that parking offset with curRows (AivBuildSoftmaxCtx);
    //   3. re-profiling the flag2-per-tile handshake count.
    static constexpr uint32_t ROW_TILE = XLITE_GATHER_MLA_ROW_TILE;

    // Cap on the row-tile width the AIC deferred-SV ring (aicSaved/
    // aicPrevSaved) can hold.
    static constexpr uint32_t MAX_ROW_TILE = 16;
    // XLITE_GATHER_MLA_ROW_TILE is a plain -D-overridable macro; a value
    // above the ring capacity would write past aicSaved/aicPrevSaved.
    static_assert(ROW_TILE <= MAX_ROW_TILE,
                  "XLITE_GATHER_MLA_ROW_TILE exceeds the deferred-SV ring");

    __aicore__ inline FusionGatherMLAV2()
    {
    }

    __aicore__ inline void Init(GM_ADDR qAbsorb, GM_ADDR qr, GM_ADDR kDense, GM_ADDR peDense,
                                GM_ADDR pagedKCache, GM_ADDR pagedPeCache, GM_ADDR topkIndices,
                                GM_ADDR qk, GM_ADDR oAbsorb, GM_ADDR queryStartLoc,
                                GM_ADDR queryLens, GM_ADDR cachedLens, GM_ADDR blockTables,
                                uint32_t nHeads, uint32_t ropeHeadDim, uint32_t kvLoraRank,
                                uint32_t blockSize, uint32_t batch, uint32_t blockTableStride,
                                uint32_t maxSeqLen, float scale, uint32_t topK,
                                uint32_t pagedKCacheStride, uint32_t pagedPeCacheStride,
                                uint32_t compressRatio, uint32_t burstCopySize, GM_ADDR zeroGm)
    {
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
        // QK/softmax/SV side: kDense/peDense are the tile-local ring (pitch =
        // maxSeqLen * channel width); topK stays 0 here -- gather already
        // selected the tokens, so the softmax runs full-row.
        this->qAbsorb.SetGlobalBuffer((__gm__ Dtype *)qAbsorb);
        this->qr.SetGlobalBuffer((__gm__ Dtype *)qr);
        this->kCache.SetGlobalBuffer((__gm__ Dtype *)kDense);
        this->peCache.SetGlobalBuffer((__gm__ Dtype *)peDense);
        this->oAbsorb.SetGlobalBuffer((__gm__ Dtype *)oAbsorb);
        this->zeroGm.SetGlobalBuffer((__gm__ Dtype *)zeroGm);
        this->queryStartLoc = (__gm__ int32_t *)queryStartLoc;
        this->queryLens = (__gm__ int32_t *)queryLens;
        this->cachedLens = (__gm__ int32_t *)cachedLens;
        this->nHeads = nHeads;
        this->ropeHeadDim = ropeHeadDim;
        this->kvLoraRank = kvLoraRank;
        this->batch = batch;
        this->maxSeqLen = maxSeqLen;
        this->kCacheStride = maxSeqLen * kvLoraRank;
        this->peCacheStride = maxSeqLen * ropeHeadDim;
        this->scale = scale;
        this->compressRatio = compressRatio;
        this->qk[0].SetGlobalBuffer((__gm__ Dtype *)qk + block_idx * XLITE_MAX_M0 * maxSeqLen);
        this->qk[1].SetGlobalBuffer((__gm__ Dtype *)qk + block_idx * XLITE_MAX_M0 * maxSeqLen +
                                    block_num * XLITE_MAX_M0 * maxSeqLen);
        // blockSize passes through (the helper never consumes it under dense).
        svk0 = aicHelper.Init(nHeads, ropeHeadDim, kvLoraRank, blockSize, kCacheStride,
                              peCacheStride, maxSeqLen, /*dense=*/1, this->zeroGm);

        // Gather stage: the standalone kernel's GatherSparseKVCache subOp on
        // its fused path; one GM set per launch binds here.
#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
        gatherOp.Init(topK, blockSize, blockTableStride, kvLoraRank, ropeHeadDim, pagedKCacheStride,
                      pagedPeCacheStride, compressRatio, burstCopySize,
                      /*isFused=*/true);
        gatherOp.TaskTilesInit(pagedKCache, pagedPeCache, blockTables, topkIndices, queryStartLoc,
                               queryLens, cachedLens, kDense, peDense, batch);
        LayoutAivFusedUb();
#endif

        // Core-mode setup (mirrors Dequant::Init / Matmul::Init: capability
        // configuration belongs to Init, not Run). The VEC arm is already
        // pinned by gatherOp.Init just above (atomic/mask state, idempotent).
        // set_padding/set_nd_para are cube-side matmul config primitives with
        // no AscendC equivalent (kept CCE surface, same as mla_v2.h).
#if defined(__DAV_C220_CUBE__) || defined(__DAV_C310_CUBE__)
        set_padding(0);
        SetAtomicNone();
        set_nd_para((uint64_t)1);
#endif
    }

    // Reset per-launch chain state (mirrors Dequant::SetFlags). flag0/1 need
    // no intra-core pre-arm (the stage helpers manage the helper's pipe
    // flags); the gather slots pre-arm inside gatherOp.SetFlags (EVENT_ID6/7,
    // 2 slots -- the standalone EVENT_ID0 channels stay unused).
    __aicore__ inline void SetFlags()
    {
#if defined(__DAV_C220_CUBE__) || defined(__DAV_C310_CUBE__)
        aicNeedDoSV = 0;
        aicPrevRows = 0;
        aicLast = 0;
        aicCurr = 0;
        aicWsPhase = 0;
#elif defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
        gatherOp.SetFlags();
        aivCurr = 0;
        aivHasStaged = false;
        // aivWsPhase re-asserts the NSDMI in lock-step with the CUBE-side
        // aicWsPhase above: both must start 0 so MlaTileWsRowBase agrees
        // across the core pair.
        aivWsPhase = 0;
        gatherSlot = 0;
#endif
    }

    // One row tile of the fused pipeline, the four stages in document order:
    //   CUBE: wait flag2 -> SV of the previous tile (deferred, behind flag1)
    //         -> QK of this tile's rows (flag0 per row -> AIV softmax).
    //   VEC : gather this tile's rows (MTE2/MTE3, overlapping the previous
    //         tile's deferred softmax on the V pipe) -> set flag2 -> run the
    //         previous tile's deferred softmax -> stage this tile's ctx.
    // firstIdx must be the REAL batch-local token index (firstCore +
    // bs*block_num), NOT the tile ordinal bs -- the group-aligned sequence's
    // k-th element is firstCore + k*block_num, so the ordinal misaddresses
    // rows as soon as queryLen > 1; rowStride = block_num.
    __aicore__ inline void RunTileByIdx(uint32_t batchIdx, int firstIdx, int rowStride,
                                        uint32_t curRows, int32_t queryStart, int32_t cachedLen)
    {
#if defined(__DAV_C220_CUBE__) || defined(__DAV_C310_CUBE__)
        CrossCoreWaitFlag<0x2>(MLA_DENSE_FLAG_GATHER);
        AicRunDeferredSV();
        AicQkRows(batchIdx, queryStart, cachedLen, firstIdx, rowStride, curRows);
        aicWsPhase = (aicWsPhase + 1) % XLITE_GATHER_MLA_TILE_WS_PHASES;
#elif defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
        // gather: dispatch curRows rows, slot alternating (row i+1's MTE2
        // overlaps row i's MTE3); aivWsPhase ticks once per tile in
        // lock-step with the CUBE-side aicWsPhase.
        int32_t rowBase = MlaTileWsRowBase(queryStart, firstIdx, aivWsPhase);
        for (uint32_t r = 0; r < curRows; r++) {
            int32_t offsetInQuery = firstIdx + (int32_t)r * rowStride;
            gatherOp.RunRow(batchIdx, offsetInQuery, queryStart, cachedLen, rowBase,
                            kBufs[gatherSlot], peBufs[gatherSlot], topkBufs[gatherSlot],
                            gatherSlot);
            gatherSlot = 1 - gatherSlot;
        }

        // flag2 rides PIPE_MTE3 so it fires only after the gather stores
        // retired (FusedQuantMatmulDequant's V2C form).
        CrossCoreSetFlag<0x2, PIPE_MTE3>(MLA_DENSE_FLAG_GATHER);

        // softmax: run the previous tile's deferred softmax, then stage this
        // tile's ctx; aivCurr tracks the QK slot sequence (0,1,0,...).
        AivRunStagedSoftmax();
        aivStaged = AivBuildSoftmaxCtx(queryStart, cachedLen, firstIdx, rowStride, curRows);
        aivHasStaged = true;
        aivCurr = 1 - aivCurr;
        aivWsPhase = (aivWsPhase + 1) % XLITE_GATHER_MLA_TILE_WS_PHASES;
#endif
    }

    // Flush the trailing deferred work (the last tile's SV/softmax was never
    // triggered, since both run off the *next* tile's entry); VEC also drains
    // the gather pipe flags.
    __aicore__ inline void WaitFlags()
    {
#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
        gatherOp.WaitFlags();
        AivRunStagedSoftmax();
#elif defined(__DAV_C220_CUBE__) || defined(__DAV_C310_CUBE__)
        AicRunDeferredSV();
#endif
    }

    __aicore__ inline void Run()
    {
        SetFlags();
        int32_t aicCoreOffset = 0;
        for (uint32_t batchIdx = 0; batchIdx < batch; batchIdx++) {
            int queryStart = queryStartLoc[batchIdx];
            int queryLen = queryLens[batchIdx];
            int cachedLen = cachedLens[batchIdx];

            int firstCore = (block_idx + block_num - aicCoreOffset) % block_num;

            // This group's rows for the batch are the arithmetic sequence
            // firstCore + k*block_num (group-aligned: groupIdx % block_num ==
            // block_idx, matching the AIC's firstCore). Computed, not
            // collected -- no row-count cap and no scalar-local array.
            int nGroupRows = firstCore < queryLen
                                 ? (queryLen - firstCore + (int)block_num - 1) / (int)block_num
                                 : 0;

            for (int bs = 0; bs < nGroupRows; bs += ROW_TILE) {
                uint32_t curRows = MIN(ROW_TILE, (uint32_t)(nGroupRows - bs));
                RunTileByIdx(batchIdx, firstCore + bs * (int)block_num, (int)block_num, curRows,
                             queryStart, cachedLen);
            }
            aicCoreOffset = (aicCoreOffset + queryLen) % block_num;
        }
        WaitFlags();
    }

private:
    // Per-task geometry for the dense loops, single source for the AIC (QK
    // column count / SV) and AIV (softmax outN) sides: dense tiles one query
    // token per task (m0 = nHeads, queryTaskSize = 1), so task idx ==
    // batch-local token idx.
    struct DenseTaskGeo {
        int queryTaskStart;   // batch-local token index (== task idx)
        int queryTaskLen;     // dense tile: always 1
        int queryTaskOffset;  // global query row (queryStart + queryTaskStart)
        uint32_t calcLen;     // cachedLen + start + len, clipped to the dense width
    };

    __aicore__ inline DenseTaskGeo DenseTaskGeoAt(int queryStart, int cachedLen, int idx)
    {
        DenseTaskGeo geo;
        geo.queryTaskStart = idx;
        geo.queryTaskLen = 1;
        uint32_t calcLen = cachedLen + geo.queryTaskStart + geo.queryTaskLen;
        if (calcLen > maxSeqLen) {
            // dense cache only holds maxSeqLen (= indexTopK) tokens
            calcLen = maxSeqLen;
        }
        geo.calcLen = calcLen;
        geo.queryTaskOffset = queryStart + geo.queryTaskStart;
        return geo;
    }

    // ---- CUBE half: single-stage helpers ----------------------------------

    // GM row offsets of the mh block (one query row's nHeads heads): qAbsorb/
    // oAbsorb row (kvLoraRank cols) and qr row (ropeHeadDim cols).
    __aicore__ inline void AicMhOffsets(uint32_t mhOffset, uint32_t &absorbOffset,
                                        uint32_t &qrOffset) const
    {
        absorbOffset = mhOffset * kvLoraRank;
        qrOffset = mhOffset * ropeHeadDim;
    }

    // Deferred SV of the previous tile: wait this group's AIV softmax done
    // (flag1), then run one SV per row QK wrote last time. Also the WaitFlags
    // flush body.
    __aicore__ inline void AicRunDeferredSV()
    {
#if defined(__DAV_C220_CUBE__) || defined(__DAV_C310_CUBE__)
        if (aicNeedDoSV != 0) {
            CrossCoreWaitFlag(MLA_DENSE_FLAG_SM_DONE);
            for (uint32_t r = 0; r < aicPrevRows; r++) {
                uint32_t qkRowOff = r * nHeads * maxSeqLen;
                dbg_printf("block%d: SV row %u, use %d buf\n", GetBlockIdx(), r, aicLast);
                aicHelper.RunAicSV(qk[aicLast][qkRowOff], aicPrevSaved[r].kCache,
                                   aicPrevSaved[r].queryTaskLen, aicPrevSaved[r].blockTable, 0,
                                   aicPrevSaved[r].calcLen, oAbsorb[aicPrevSaved[r].absorbOffset]);
            }
        }
#endif
    }

    // QK of this tile's curRows rows into qk[aicCurr] (flag0 per row ->
    // AIV softmax), then promote the rows to the deferred-SV batch.
    __aicore__ inline void AicQkRows(uint32_t batchIdx, int queryStart, int cachedLen, int firstIdx,
                                     int rowStride, uint32_t curRows)
    {
#if defined(__DAV_C220_CUBE__) || defined(__DAV_C310_CUBE__)
        int rowBase = MlaTileWsRowBase(queryStart, firstIdx, aicWsPhase);
        for (uint32_t r = 0; r < curRows; r++) {
            int idx = firstIdx + (int)r * rowStride;
            DenseTaskGeo geo = DenseTaskGeoAt(queryStart, cachedLen, idx);
            int cacheRow = geo.queryTaskOffset - rowBase;

            aicSaved[r].kCache = kCache[(uint64_t)cacheRow * kCacheStride];
            aicSaved[r].queryTaskLen = geo.queryTaskLen;
            aicSaved[r].calcLen = geo.calcLen;
            aicSaved[r].blockTable = nullptr;  // dense rows are flat subviews

            uint32_t mhOffset = geo.queryTaskOffset * nHeads;
            uint32_t absorbOffset, qrOffset;
            AicMhOffsets(mhOffset, absorbOffset, qrOffset);
            aicSaved[r].absorbOffset = absorbOffset;

            uint32_t qkRowOff = r * nHeads * maxSeqLen;
            dbg_printf("block%d: {batch %d, query [%u - %u), calcLen %d}"
                       " use %d buf row %u: QK\n",
                       GetBlockIdx(), batchIdx, geo.queryTaskOffset,
                       geo.queryTaskOffset + geo.queryTaskLen, geo.calcLen, aicCurr, r);
            aicHelper.RunAicQK(qAbsorb[absorbOffset], qr[qrOffset], aicSaved[r].kCache,
                               peCache[(uint64_t)cacheRow * peCacheStride], geo.queryTaskLen,
                               nullptr, 0, geo.calcLen, qk[aicCurr][qkRowOff]);
            // flag0 rides PIPE_FIX so it fires only after the QK's CopyToGm
            // retired (FusionMatmulDequantPipeline's C2V form).
            CrossCoreSetFlag<0x2, PIPE_FIX>(MLA_DENSE_FLAG_QK_DONE);
        }

        // Promote to the deferred-SV batch (consumed by the next tile).
        for (uint32_t r = 0; r < curRows; r++) {
            aicPrevSaved[r] = aicSaved[r];
        }
        aicPrevRows = curRows;
        aicLast = aicCurr;
        aicNeedDoSV = 1;
        aicCurr = 1 - aicCurr;
#endif
    }

    // ---- VEC half: single-stage helpers -----------------------------------

    // Split this task's queryTaskLen*nHeads softmax rows over the 2 AIV
    // subcores; qkOffset = this subcore's first row in the qk workspace.
    __aicore__ inline void AivSubcoreSplit(int queryTaskLen, uint32_t subIdx, uint32_t &nWorkStart,
                                           uint32_t &nWorkCurCore, uint32_t &qkOffset) const
    {
        int nWork = queryTaskLen * nHeads;
        int nWorkPerCore = DIV_ROUND_UP(nWork, 2);
        int curCore = nWorkPerCore;
        nWorkStart = subIdx * nWorkPerCore;
        if (nWorkStart + curCore > nWork) {
            curCore = nWork - nWorkStart;
        }
        nWorkCurCore = (uint32_t)curCore;
        qkOffset = nWorkStart * maxSeqLen;
    }

    // Softmax output width: len padded to 4*svk0 so RunAicSV's 4*svk0-column
    // QK reads skip residual dirty data, clamped to the dense cache width.
    __aicore__ inline uint32_t AivSoftmaxOutN(uint32_t len) const
    {
        uint32_t outN = ROUND_UP(len, 4 * svk0);
        if (outN > maxSeqLen) {
            outN = maxSeqLen;
        }
        return outN;
    }

    // AIV-half fused UB layout: softmax region + gather pingpong slots (the
    // consumers are concurrent -- gather MTE overlaps the softmax V pipe).
    // Sizes are DERIVED, not hand-kept: the softmax region is the worst-case
    // PlanSoftmaxLongUb total (single source in softmax_attn_aiv.h), slot
    // sizes come from the subOp's static helpers.
    __aicore__ inline void LayoutAivFusedUb()
    {
#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
        // MUST mirror AivBuildSoftmaxCtx's ctx.softmaxMaxCtx exactly (no
        // clamp): under-reserving lets the softmax walk over kBufs[0].
        uint32_t dtypePad = VECTOR_MAX_BYTESIZE / (uint32_t)sizeof(Dtype);
        uint32_t softmaxMaxSubCtx = ROUND_UP(maxSeqLen, dtypePad);
        uint32_t subNumMax = MAX(DIV_ROUND_UP(maxSeqLen, softmaxMaxSubCtx), 1u);
        SoftmaxLongUbPlan sm =
            PlanSoftmaxLongUb<Dtype>(softmaxMaxSubCtx, subNumMax, /*hasSink=*/false);
        uint64_t off = sm.total;

        uint32_t kSlotBytes =
            GatherSparseKVCache<Dtype>::KSlotBytes(kvLoraRank, GATHER_SPARSE_KV_CACHE_CNT_ONE_LOOP);
        uint32_t peSlotBytes = GatherSparseKVCache<Dtype>::PeSlotBytes(
            ropeHeadDim, GATHER_SPARSE_KV_CACHE_CNT_ONE_LOOP);
        uint32_t topkSlotBytes =
            GatherSparseKVCache<Dtype>::TopkSlotBytes(GATHER_SPARSE_KV_CACHE_CNT_ONE_LOOP);

        // 2 slots for cross-row pingpong: gather row i+1 into slot 1 while
        // gather row i's MTE3 drains (disjoint pipes, disjoint regions).
        for (uint32_t b = 0; b < 2; b++) {
            kBufs[b] = reinterpret_cast<__ubuf__ Dtype *>((uintptr_t)off);
            off += kSlotBytes;
            peBufs[b] = reinterpret_cast<__ubuf__ Dtype *>((uintptr_t)off);
            off += peSlotBytes;
            topkBufs[b] = reinterpret_cast<__ubuf__ uint32_t *>((uintptr_t)off);
            off += topkSlotBytes;
        }
        assert(off <= UB_SIZE);
#endif
    }

    // Softmax staging ctx of one row tile: the softmax runs one tile later
    // than the staging, so the qk/expBuf pointers are captured at staging.
    struct AivSoftmaxCtx {
        __gm__ Dtype *qkBuf = nullptr;
        __gm__ float *expBuf = nullptr;
        uint32_t m = 0;        // rows this subcore processes
        uint32_t curRows = 0;  // rows in this row tile
        uint32_t calcSoftmaxLen = 0;
        uint32_t outN = 0;
        uint32_t nWorkStart = 0;
        // RunAivSoftmax maxSubContextSize tail arg (single sub-block,
        // expBuf never written).
        uint32_t softmaxMaxCtx = 0;
        // Multi-row addressing (dormant, ROW_TILE=1): row r's causal len is
        // calcSoftmaxLen + r*rowStride and its QK block sits r*nHeads rows
        // into the slot; a single batched RunAivSoftmax cannot express
        // rowStride > 1 (its per-row len assumes consecutive tokens) -- rows
        // r>=1 would skip softmax and feed raw QK logits to SV (observed
        // qlen>=24 output diff ~1e9). curRows<=1 keeps the single-call path
        // bit-identical.
        uint32_t rowStride = 1;
    };

    // Deferred softmax of the previous tile: wait the AIC's curRows QK-done
    // signals (flag0), run one batched softmax, set flag1 for the AIC's
    // deferred SV. Also the WaitFlags flush body.
    __aicore__ inline void AivRunStagedSoftmax()
    {
#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
        if (aivHasStaged) {
            AivSoftmaxBatch(aivStaged);
        }
#endif
    }

    // Build the softmax ctx for a row tile WITHOUT running softmax (the
    // softmax itself is deferred to the next tile's entry).
    __aicore__ inline AivSoftmaxCtx AivBuildSoftmaxCtx(int queryStart, int cachedLen, int firstIdx,
                                                       int rowStride, uint32_t curRows)
    {
#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
        uint32_t subIdx = GetSubBlockIdx();

        // per-query tiles: one query token per task (m0 = nHeads,
        // queryTaskSize = 1)
        DenseTaskGeo geo = DenseTaskGeoAt(queryStart, cachedLen, firstIdx);
        uint32_t m0 = nHeads;

        uint32_t nWorkStart, nWorkCurCore, qkOffset;
        AivSubcoreSplit(geo.queryTaskLen, subIdx, nWorkStart, nWorkCurCore, qkOffset);

        // calcSoftmaxLen = first row's causal len; outN covers the widest
        // row, padded to 4*svk0 for RunAicSV's block-aligned QK reads.
        uint32_t calcSoftmaxLen = (uint32_t)(cachedLen + geo.queryTaskStart + 1);
        uint32_t lastCalcLen =
            (uint32_t)(cachedLen + firstIdx + (curRows - 1) * (uint32_t)rowStride + 1);
        if (lastCalcLen > maxSeqLen) {
            lastCalcLen = maxSeqLen;
        }
        uint32_t outN = AivSoftmaxOutN(lastCalcLen);

        dbg_printf("block%d sub%u: stage batch softmax m %u, outN %u, use %d buf\n", block_idx,
                   subIdx, nWorkCurCore, outN, aivCurr);

        AivSoftmaxCtx ctx;
        ctx.qkBuf = (__gm__ Dtype *)qk[aivCurr][qkOffset].GetPhyAddr();
        ctx.expBuf = m0 > (XLITE_MAX_M0 - 4)
                         ? nullptr
                         : (__gm__ float *)qk[aivCurr][(m0 + subIdx * 2) * maxSeqLen].GetPhyAddr();
        ctx.m = nWorkCurCore;
        ctx.curRows = curRows;
        ctx.calcSoftmaxLen = calcSoftmaxLen;
        ctx.outN = outN;
        ctx.nWorkStart = nWorkStart;
        ctx.rowStride = (uint32_t)rowStride;
        // Gather already selected the tokens: the softmax is always full-row
        // over the gathered dense row. Single-sub-block bound keeps expBuf
        // (parked just past m0 rows) unused, as before.
        constexpr uint32_t dtypePad = VECTOR_MAX_BYTESIZE / sizeof(Dtype);
        ctx.softmaxMaxCtx = ROUND_UP(maxSeqLen, dtypePad);
        return ctx;
#else
        (void)queryStart;
        (void)cachedLen;
        (void)firstIdx;
        (void)rowStride;
        (void)curRows;
        return AivSoftmaxCtx{};
#endif
    }

    // One batched softmax + its flag0/flag1 handshake over a staged ctx.
    // Full-row softmax over the gathered dense row (gather already selected
    // the tokens); curRows > 1 runs one softmax per row -- row r's QK block
    // sits r*nHeads rows into the staged slot (AicQkRows wrote one
    // nHeads-row block per tile row), and its causal len is the first row's
    // plus r*rowStride.
    __aicore__ inline void AivSoftmaxBatch(const AivSoftmaxCtx &ctx)
    {
#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
        // wait the AIC's curRows QK-done signals (flag0 per row)
        for (uint32_t r = 0; r < ctx.curRows; r++) {
            CrossCoreWaitFlag(MLA_DENSE_FLAG_QK_DONE);
        }

        uint32_t subIdx = GetSubBlockIdx();
        dbg_printf("block%d sub%u: batch softmax m %u, outN %u\n", block_idx, subIdx, ctx.m,
                   ctx.outN);
        // RunAivSoftmax takes GlobalTensor views: wrap the staged raw
        // pointers (SetGlobalBuffer is a scalar-pipe pointer store; null
        // stays null, matching NullGmTensor defaults).
        GlobalTensor<Dtype> qkT;
        qkT.SetGlobalBuffer(ctx.qkBuf);
        GlobalTensor<float> expT;
        expT.SetGlobalBuffer(ctx.expBuf);
        if (ctx.curRows <= 1) {
            RunAivSoftmax<Dtype>(qkT, expT, ctx.m, maxSeqLen, ctx.calcSoftmaxLen, ctx.outN, true,
                                 ctx.nWorkStart, nHeads, true, scale, 0, 0, NullGmTensor<int32_t>(),
                                 0, 0, compressRatio, NullGmTensor<float>(), 0, ctx.softmaxMaxCtx);
        } else {
            GlobalTensor<Dtype> rowT;
            for (uint32_t r = 0; r < ctx.curRows; r++) {
                rowT.SetGlobalBuffer(ctx.qkBuf + (uint64_t)r * nHeads * maxSeqLen);
                RunAivSoftmax<Dtype>(
                    rowT, expT, ctx.m, maxSeqLen, ctx.calcSoftmaxLen + r * ctx.rowStride, ctx.outN,
                    true, ctx.nWorkStart, nHeads, true, scale, 0, 0, NullGmTensor<int32_t>(), 0, 0,
                    compressRatio, NullGmTensor<float>(), 0, ctx.softmaxMaxCtx);
            }
        }

        // flag1 rides PIPE_MTE3 so it fires only after the softmax stores
        // retired (FusedQuantMatmulDequant's V2C form).
        CrossCoreSetFlag<0x2, PIPE_MTE3>(MLA_DENSE_FLAG_SM_DONE);
#endif
    }

    // ---- members ---------------------------------------------------------
    // QK/softmax/SV side. kCache/peCache are the tile-ring dense workspace;
    // qk is the per-core pingpong staging (2 XLITE_MAX_M0-row slots).
    GlobalTensor<Dtype> qAbsorb;
    GlobalTensor<Dtype> qr;
    GlobalTensor<Dtype> kCache;
    GlobalTensor<Dtype> peCache;
    GlobalTensor<Dtype> oAbsorb;
    GlobalTensor<Dtype> qk[PINGPONG_BUF_NUM];
    GlobalTensor<Dtype> zeroGm;

    MlaAicHelper<Dtype> aicHelper;

    // Batch scan state for the Run driver (both halves read these).
    __gm__ int32_t *queryStartLoc;
    __gm__ int32_t *queryLens;
    __gm__ int32_t *cachedLens;

    uint32_t nHeads;
    uint32_t ropeHeadDim;
    uint32_t kvLoraRank;
    uint32_t batch;
    uint32_t maxSeqLen;
    float scale;
    uint32_t kCacheStride;
    uint32_t peCacheStride;
    int svk0;
    // consumed by the AIV softmax half (RunAivSoftmax divides by it
    // unguarded; host-side op.cpp enforces 1 on the fused path)
    uint32_t compressRatio = 1;

    // ---- AIC deferred-SV chain: per-row geometry of the tile whose QK is
    // done but whose SV is deferred to the next tile's entry (sized by
    // MAX_ROW_TILE). ----
    struct SavedRow {
        int queryTaskLen;
        uint32_t calcLen;
        uint32_t absorbOffset;
        GlobalTensor<Dtype> kCache;
        // Dense rows are flat subviews and pass nullptr.
        __gm__ uint32_t *blockTable = nullptr;
    };
    SavedRow aicSaved[MAX_ROW_TILE];
    SavedRow aicPrevSaved[MAX_ROW_TILE];
    uint32_t aicPrevRows = 0;
    int aicLast = 0;
    int aicNeedDoSV = 0;
    uint32_t aicWsPhase = 0;
    int aicCurr = 0;

    // ---- AIV deferred-softmax staging: the ctx of the tile whose softmax is
    // deferred to the next tile's entry. ----
    AivSoftmaxCtx aivStaged;
    bool aivHasStaged = false;
    int aivCurr = 0;

    // ---- gather stage: the shared GatherSparseKVCache subOp on its fused
    // path (the class template lives in gather_sparse_kv_cache.h's VEC build
    // branch, hence the #if around every gatherOp reference). ----
#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
    GatherSparseKVCache<Dtype> gatherOp;

    // Gather pingpong slots, laid out by LayoutAivFusedUb.
    __ubuf__ Dtype *kBufs[2] = {nullptr, nullptr};
    __ubuf__ Dtype *peBufs[2] = {nullptr, nullptr};
    __ubuf__ uint32_t *topkBufs[2] = {nullptr, nullptr};
#endif

    // ---- VEC-half gather state (declared on both halves so the VEC branch
    // of the protocol methods can reference them under #if; CUBE never reads
    // them): aivWsPhase is the VEC twin of the CUBE-side aicWsPhase (both
    // must start 0 so MlaTileWsRowBase agrees across the core pair);
    // gatherSlot alternates per row across the whole launch, never reset per
    // tile. ----
    uint32_t aivWsPhase = 0;
    uint32_t gatherSlot = 0;
};

// Kernel entry export macro for the fused gather_mla_v2 operator: instantiates
// the gather_mla_v2_<dtype> __global__ entry over FusionGatherMLAV2 (with its
// embedded GatherSparseKVCache subOp), so compilation units such as
// gather_mla_v2_bfloat16_t.cpp can emit the launchable kernel
// (GATHER_SPARSE_KV_CACHE_FUNC_DEFINE in gather_sparse_kv_cache.h is the
// standalone gather counterpart of this macro).
#define GATHER_MLA_V2_FUNC_DEFINE(dtype)                                                           \
    extern "C" __global__ __aicore__ void gather_mla_v2_##dtype(                                   \
        GM_ADDR qAbsorb, GM_ADDR qr, GM_ADDR kDense, GM_ADDR peDense, GM_ADDR pagedKCache,         \
        GM_ADDR pagedPeCache, GM_ADDR topkIndices, GM_ADDR qk, GM_ADDR oAbsorb,                    \
        GM_ADDR queryStartLoc, GM_ADDR queryLens, GM_ADDR cachedLens, GM_ADDR blockTables,         \
        uint32_t nHeads, uint32_t ropeHeadDim, uint32_t kvLoraRank, uint32_t blockSize,            \
        uint32_t batch, uint32_t blockTableStride, uint32_t maxSeqLen, float scale, uint32_t topK, \
        uint32_t pagedKCacheStride, uint32_t pagedPeCacheStride, uint32_t compressRatio,           \
        uint32_t burstCopySize, GM_ADDR zeroGm)                                                    \
    {                                                                                              \
        FusionGatherMLAV2<dtype> op;                                                               \
        op.Init(qAbsorb, qr, kDense, peDense, pagedKCache, pagedPeCache, topkIndices, qk, oAbsorb, \
                queryStartLoc, queryLens, cachedLens, blockTables, nHeads, ropeHeadDim,            \
                kvLoraRank, blockSize, batch, blockTableStride, maxSeqLen, scale, topK,            \
                pagedKCacheStride, pagedPeCacheStride, compressRatio, burstCopySize, zeroGm);      \
        op.Run();                                                                                  \
    }
