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
#include "gather_sparse_kv_cache.h"  // fused: LayoutAivFusedUb derives slot sizes from it

// XLITE_GATHER_MLA_TILE_K comes from op.h (host side); define here too so
// mla_v2.h compiles standalone. Keep in sync with op.h's value.
#ifndef XLITE_GATHER_MLA_TILE_K
#define XLITE_GATHER_MLA_TILE_K 1
#endif
#ifndef XLITE_GATHER_MLA_TILE_WS_PHASES
#define XLITE_GATHER_MLA_TILE_WS_PHASES 3
#endif

// Sentinel row window covering every global query row: queryStartLoc holds
// non-negative int32 prefix sums, so any real global row is < 0xFFFFFFFFu and
// DenseBatchWindow's predicates degenerate to a full scan (qLo = 0, qHi =
// queryLen). Used by the legacy single-window dense entry points.
static constexpr uint32_t MLA_DENSE_ALL_ROWS = 0xFFFFFFFFu;

// Cross-core flag ids of the dense QK->softmax->SV pipeline, internal to this
// class. (The fused gather shell's flag2 gather-done interface lives in
// gather_mla_v2.h, next to its only users.) All use inner-group mode=2
// (AIC:AIV=1:2).
#define MLA_DENSE_FLAG_QK_DONE 0  // AIC->AIV: one QK done (per row)
#define MLA_DENSE_FLAG_SM_DONE 1  // AIV->AIC: one softmax done (per tile-batch)

// Row base of the tile-local triple-buffered dense workspace for tile-batch
// `bs` of the query rows starting at global row `queryStart`: the global row
// that maps to workspace row 0. The -block_idx term disambiguates MIX groups
// (within a phase, row r of group g lands at r*block_num + block_idx), and
// wsPhase * tileWsRows selects one of the XLITE_GATHER_MLA_TILE_WS_PHASES
// phases. tileRows == 0 (legacy dense, whole-launch workspace) has no phase
// tiling: base 0 = global rows. Shared with the fused gather shell so the
// AIC read side and AIV gather side cannot drift.
__aicore__ inline int32_t MlaTileWsRowBase(int32_t queryStart, uint32_t bs, uint32_t tileRows,
                                           uint32_t wsPhase)
{
    if (tileRows == 0) {
        return 0;
    }
    uint32_t tileWsRows = XLITE_GATHER_MLA_TILE_K * block_num;
    return queryStart + (int32_t)bs - (int32_t)block_idx - (int32_t)(wsPhase * tileWsRows);
}

// Unified MLA decode kernel covering both KV cache layouts (dense flag):
//   - sparse : paged KV cache walked via blockTables, with optional top-k
//     token selection (DSA) driven by topkIndices.
//   - dense : contiguous KV cache per query token (gathered) or per batch
//     (expanded); blockTable is unused. Both dense layouts run the subOp
//     protocol below (densePerQuery selects the task granularity and cache
//     row addressing): per-query tiles one token per task and assumes
//     topK == 0 (gather already selected the tokens); per-batch tiles
//     queryTileSize tokens per task over the batch's shared expanded row,
//     with top-k selection live (C8 whole-cache expansion).
//
// Structured like FusionMatmulDequantPipeline: the AIC/AIV boundary lives only
// inside each protocol method's #if branches, and each half decomposes into
// single-stage helpers --
//
//   Init(...)                            -- bind GM + aicHelper + core mode
//   SetFlags()                           -- reset per-launch chain state
//   TaskTilesInit(rowLo,rowHi,tileRows)  -- bind scan window + tile width
//   RunTileByIdx(batchIdx,firstIdx,rowStride,curK)
//       CUBE: AicRunDeferredSV(prev) -> AicQkRows(this)   [flag0/row out]
//       VEC : AivRunStagedSoftmax(prev) -> stage(this)    [flag1 out]
//   WaitFlags()                          -- flush trailing deferred work
//
// Row r of a tile-batch covers batch-local token firstIdx + r*rowStride. Both
// deferred links are one-tile-lag pipelines private to this class: the AIC's
// SV of tile N runs on tile N+1's entry (after flag1), the AIV's softmax of
// tile N on tile N+1's entry (after flag0*N) -- so the fused shell
// interleaves its gather with mla.RunTileByIdx() without owning any softmax
// state. Both halves share one task-enumeration source (DenseBatchWindow +
// DenseTaskGeoAt / DenseBatchTaskGeoAt); every flag0 pairs with one
// CrossCoreWaitFlag(flag0), every flag1 with one SV. The sparse path runs
// the same machinery via RunSparseDriver (in-task softmax, deferred SV).
//
// ---- fused gather_mla_v2 shell contract ----
// The shell drives this class through the standard protocol, with:
//   - Init(..., compressRatio, isInFused=true): lays out the fused AIV-half
//     UB (LayoutAivFusedUb); the public slot pointers kBufs/peBufs/topkBufs
//     are the shell's gather staging -- owned here, rotated by the shell.
//   - TaskTilesInit(0, MLA_DENSE_ALL_ROWS, TILE_K): tileRows >= 1 switches the
//     dense workspace to the tile-local triple-buffered layout. Row bases
//     come from MlaTileWsRowBase(queryStart, firstIdx, TILE_K, aicWsPhase);
//     aicWsPhase ticks exactly once per RunTileByIdx, in lock-step with the
//     shell's gather phase counter.
//   - flag2 (gather done) belongs to the SHELL: its CUBE half waits it before
//     each mla.RunTileByIdx; flag0/flag1 are internal and self-balancing.
//   - the shell's VEC half parameterizes each row's queryStart/cachedLen
//     (the lens-window members serve the standalone path only).
//   - the staged softmax ctx sequence tracks the AIC's aicCurr slot sequence
//     (0,1,0,...): aivCurr flips once per RunTileByIdx, after staging.
template <typename Dtype>
class MLAV2
{
public:
    // Cross-core ffts flag ids this class drives (0 = QK done, 1 = softmax
    // done) and the intra-core EVENT_IDs its AIV softmax occupies
    // (RunAivSoftmax/PingPong, ID0-5; the AIC half runs on a separate
    // physical core with its own ID space). Bitmask form for the fused
    // shell's no-overlap asserts.
    static constexpr uint32_t CrossCoreFlagMask()
    {
        return (1u << MLA_DENSE_FLAG_QK_DONE) | (1u << MLA_DENSE_FLAG_SM_DONE);
    }
#ifdef __DAV_C220_VEC__
    // VEC-half intra-core channels (EVENT_ID4/5 only exist on 2201-class
    // targets; the CUBE half never resolves this mask).
    static constexpr uint32_t AivEventMask()
    {
        return (1u << EVENT_ID0) | (1u << EVENT_ID1) | (1u << EVENT_ID2) | (1u << EVENT_ID3) |
               (1u << EVENT_ID4) | (1u << EVENT_ID5);
    }
#endif

    // Cap on the K-row tile-batch width the AIC deferred-SV ring can hold:
    // aicSaved/aicPrevSaved are sized by it, so TILE_K <= MAX_TILE_ROWS is a
    // hard build-time bound (the fused shell static_asserts it).
    static constexpr uint32_t MAX_TILE_ROWS = 16;

    // isInFused (default false): the fused gather_mla_v2 shell -- Init lays
    // out the fused AIV-half UB (LayoutAivFusedUb). compressRatio defaults to
    // 1 (not 0): RunAivSoftmax divides by it unguarded.
    __aicore__ inline void Init(GM_ADDR qAbsorb, GM_ADDR qr, GM_ADDR kCache, GM_ADDR peCache,
                                GM_ADDR topkIndices, GM_ADDR qk, GM_ADDR oAbsorb,
                                GM_ADDR queryStartLoc, GM_ADDR queryLens, GM_ADDR cachedLens,
                                GM_ADDR blockTables, uint32_t nHeads, uint32_t ropeHeadDim,
                                uint32_t kvLoraRank, uint32_t blockSize, uint32_t batch,
                                uint32_t blockTableStride, uint32_t maxSeqLen, float scale,
                                uint32_t topK, uint32_t kCacheStride, uint32_t peCacheStride,
                                uint32_t dense, uint32_t densePerQuery, GM_ADDR zeroGm,
                                uint32_t compressRatio = 1, bool isInFused = false)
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
        this->maxSeqLen = maxSeqLen;
        this->kCacheStride = MAX(kCacheStride, maxSeqLen * kvLoraRank);
        this->peCacheStride = MAX(peCacheStride, maxSeqLen * ropeHeadDim);
        this->scale = scale;
        this->dense = dense != 0;
        this->densePerQuery = this->dense && densePerQuery != 0;
        this->blockTableStride = this->dense ? 0 : blockTableStride;
        this->topK = topkIndices != nullptr ? topK : 0;
        this->topkStride = this->topK != 0 ? ROUND_UP(this->topK, TOPK_RUN_ALIGN) : 0;
        this->compressRatio = compressRatio;

        this->qk[0].SetGlobalBuffer((__gm__ Dtype *)qk + block_idx * XLITE_MAX_M0 * maxSeqLen);
        this->qk[1].SetGlobalBuffer((__gm__ Dtype *)qk + block_idx * XLITE_MAX_M0 * maxSeqLen +
                                    block_num * XLITE_MAX_M0 * maxSeqLen);

        // blockSize passes through unconditionally: under dense the helper never
        // consumes it (every use sits behind a !dense guard), and the fused
        // gather_mla_v2 shell always hands the real value to its own helper Init,
        // so a 0 here would fork the helper's dead state between entry points.
        svk0 = aicHelper.Init(nHeads, ropeHeadDim, kvLoraRank, blockSize, kCacheStride,
                              peCacheStride, maxSeqLen, this->dense, this->zeroGm);

#if defined(__DAV_C220_VEC__)
        if (isInFused) {
            LayoutAivFusedUb();
        }
#endif

        // Core-mode setup (mirrors Dequant::Init / Matmul::Init: capability
        // configuration belongs to Init, not Run).
#if defined(__DAV_C220_CUBE__)
        set_padding(0);
        set_atomic_none();
        set_nd_para((uint64_t)1);
#elif defined(__DAV_C220_VEC__)
        set_atomic_none();
        set_mask_norm();
        set_vector_mask((uint64_t)-1, (uint64_t)-1);
#endif
    }

    // ---- SubOp protocol ---------------------------------------------------

    // Reset per-launch deferred-chain state. Mirrors Dequant::SetFlags /
    // Matmul::SetFlags. Called once before the tile loop. The dense pipeline's
    // cross-core handshakes (flag0/1) need no intra-core pipe flag to pre-arm
    // (the helper's own MTE1/MTE2/FIX flags are managed inside the stage
    // helpers).
    __aicore__ inline void SetFlags()
    {
#if defined(__DAV_C220_CUBE__)
        aicNeedDoSV = 0;
        aicPrevK = 0;
        aicLast = 0;
        aicCurr = 0;
        aicWsPhase = 0;
#elif defined(__DAV_C220_VEC__)
        aivCurr = 0;
        aivHasStaged = false;
#endif
    }

    // Bind the dense scan window [rowLo, rowHi) (MLA_DENSE_ALL_ROWS = whole
    // launch) and the K-row batching width (tileRows: 0 = legacy whole-launch
    // one-token-per-tile workspace, >= 1 = tile-phased K-row tiles). The AIC
    // and AIV halves enumerate the same window, so the flag counts stay
    // balanced.
    __aicore__ inline void TaskTilesInit(uint32_t rowLo, uint32_t rowHi, uint32_t tileRows = 0)
    {
        this->rowLo = rowLo;
        this->rowHi = rowHi;
        this->tileRows = tileRows;
    }

    // One tile-batch (curK rows), row addressing per the class comment. The
    // flag1 set by the AIV's softmax(N) pairs with the AIC's wait at tile
    // N+1 -> SV of tile N.
    __aicore__ inline void RunTileByIdx(uint32_t batchIdx, int firstIdx, int rowStride,
                                        uint32_t curK)
    {
#if defined(__DAV_C220_CUBE__)
        int queryStart, queryLen, qLo, qHi;
        DenseBatchWindow(rowLo, rowHi, batchIdx, queryStart, queryLen, qLo, qHi);
        int cachedLen = cachedLens[batchIdx];
        int rowBase = MlaTileWsRowBase(queryStart, firstIdx, tileRows, aicWsPhase);
        AicRunDeferredSV();
        AicQkRows(batchIdx, queryStart, queryLen, cachedLen, firstIdx, rowStride, curK, rowBase);
        aicWsPhase = (aicWsPhase + 1) % XLITE_GATHER_MLA_TILE_WS_PHASES;
#elif defined(__DAV_C220_VEC__)
        AivRunStagedSoftmax();
        aivStaged = AivBuildSoftmaxCtx(batchIdx, firstIdx, rowStride, curK);
        aivHasStaged = true;
        aivCurr = 1 - aivCurr;
#endif
    }

    // CUBE: flush the trailing deferred SV (the last tile-batch's SV was never
    // triggered, since deferred SV runs off the *next* tile-batch's entry).
    // VEC: flush the trailing staged softmax, symmetric with the CUBE side.
    __aicore__ inline void WaitFlags()
    {
#if defined(__DAV_C220_CUBE__)
        AicRunDeferredSV();
#elif defined(__DAV_C220_VEC__)
        AivRunStagedSoftmax();
#endif
    }

    // ---- Whole-launch entry (sparse inline / dense drivers) ---------------
    //
    // dense: the subOp protocol driver over the whole launch, covering both
    // row layouts (densePerQuery selects token- vs task-granular enumeration;
    // the fused gather_mla_v2 shell replaces the per-query driver with its own
    // gather-interleaved loop). !dense: the sparse driver, same protocol state
    // machinery over the paged cache.
    __aicore__ inline void Run()
    {
        if (dense) {
            RunDenseDriver();
            return;
        }
        RunSparseDriver();
    }

private:
    // ---- dense whole-launch driver (preserve verified rotation) ----
    // Task enumeration per the class comment, shared by both dense layouts:
    //   - per-query: one task per query token (firstIdx = token index), the
    //     window-clipped [qLo, qHi) range;
    //   - per-batch: one task per queryTileSize-token tile (firstIdx = TASK
    //     index over the whole batch), top-k selection live.
    // Both derive the task count from the same geometry helpers the protocol
    // uses, which is what keeps the flag0/flag1 set-wait counts balanced
    // (each task pairs one flag0 with one softmax->flag1). block_idx/block_num
    // on purpose: on the AIV half of Mix(1,2) GetBlockIdx() returns the
    // subblock-linearized id (block_idx*2+sub), which would skew the rotation.
    __aicore__ inline void RunDenseDriver()
    {
        SetFlags();
        TaskTilesInit(0, MLA_DENSE_ALL_ROWS, 0);
        uint32_t coreOffset = 0;
        for (uint32_t batchIdx = 0; batchIdx < batch; batchIdx++) {
            int queryStart, queryLen, qLo, qHi;
            DenseWinPos win =
                DenseBatchWindow(0, MLA_DENSE_ALL_ROWS, batchIdx, queryStart, queryLen, qLo, qHi);
            if (win == DENSE_WIN_BEFORE) {
                continue;
            }
            if (win == DENSE_WIN_AFTER) {
                break;
            }
            int taskNum;
            if (densePerQuery) {
                taskNum = qHi - qLo;
            } else {
                taskNum = (int)DIV_ROUND_UP(
                    queryLen, (int)PerBatchQueryTileSize(queryLen, cachedLens[batchIdx]));
            }
            int firstCore = (block_idx + block_num - coreOffset) % block_num;
            for (int bs = firstCore; bs < taskNum; bs += block_num) {
                RunTileByIdx(batchIdx, densePerQuery ? (qLo + bs) : bs, 1, 1);
            }
            coreOffset = (coreOffset + taskNum) % block_num;
        }
        WaitFlags();
    }

    // ---- windowed dense scan helpers (single task-enumeration source for
    // both halves) ----
    enum DenseWinPos {
        DENSE_WIN_BEFORE,     // batch ends before rowLo: skip it
        DENSE_WIN_INTERSECT,  // batch overlaps [rowLo, rowHi): clip to the window
        DENSE_WIN_AFTER       // batch starts at/after rowHi: end the scan
    };

    // Batch-window scan for the dense task loops: batch b covers global query
    // rows [queryStart, queryStart + queryLen) on the ascending prefix-sum
    // layout, so batches fully before the window are skipped and the first
    // batch fully after it ends the scan. On INTERSECT the batch's tokens are
    // clipped to the window -- [qLo, qHi) in batch-local tokens, either end
    // may fall mid-batch -- and qLo <= qHi holds.
    __aicore__ inline DenseWinPos DenseBatchWindow(uint32_t rowLo, uint32_t rowHi,
                                                   uint32_t batchIdx, int &queryStart,
                                                   int &queryLen, int &qLo, int &qHi)
    {
        queryStart = queryStartLoc[batchIdx];
        queryLen = queryLens[batchIdx];
        if ((int64_t)queryStart + queryLen <= (int64_t)rowLo) {
            return DENSE_WIN_BEFORE;
        }
        if (queryStart >= (int64_t)rowHi) {
            return DENSE_WIN_AFTER;
        }
        qLo = (int)MAX((int64_t)rowLo - queryStart, 0);
        qHi = (int)MIN((int64_t)rowHi - queryStart, (int64_t)queryLen);
        return DENSE_WIN_INTERSECT;
    }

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

    // ---- per-batch dense geometry (densePerQuery=0) ----
    // The single formula source for the per-batch task width: the driver's
    // task count, the AIC's geo and the AIV's softmax split must all derive
    // from this one function, or the flag0/flag1 set-wait counts unbalance
    // (deadlock). Both GM lens are read-only for the launch duration.
    __aicore__ inline uint32_t PerBatchQueryTileSize(int queryLen, int cachedLen) const
    {
        uint32_t m0 = XliteFitM0ToHeads(GetOptimalM0(queryLen, cachedLen), nHeads);
        uint32_t tile = m0 / nHeads;
        // nHeads > XLITE_MAX_M0 is rejected host-side (XliteOpMLAV2); clamp to
        // one token per task as the legacy loop did (mirrors indexer_scores).
        return tile == 0 ? 1 : tile;
    }

    // Per-batch task geo: taskIdx is a TASK index (each task spans
    // queryTileSize batch-local tokens), unlike DenseTaskGeoAt's token index.
    __aicore__ inline DenseTaskGeo DenseBatchTaskGeoAt(int queryStart, int queryLen, int cachedLen,
                                                       int taskIdx) const
    {
        DenseTaskGeo geo;
        int tile = (int)PerBatchQueryTileSize(queryLen, cachedLen);
        geo.queryTaskStart = taskIdx * tile;
        geo.queryTaskLen = MIN(tile, queryLen - geo.queryTaskStart);
        uint32_t calcLen = (uint32_t)(cachedLen + geo.queryTaskStart + geo.queryTaskLen);
        geo.calcLen = MIN(calcLen, maxSeqLen);  // contiguous cache per-request capacity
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

    // Deferred SV of the previous tile-batch: wait this group's AIV softmax
    // done (flag1), then run one SV per row QK wrote last time. Also the
    // WaitFlags flush body. Sparse rows carry their batch's block table;
    // dense rows carry nullptr.
    __aicore__ inline void AicRunDeferredSV()
    {
#if defined(__DAV_C220_CUBE__)
        if (aicNeedDoSV != 0) {
            CrossCoreWaitFlag(MLA_DENSE_FLAG_SM_DONE);
            for (uint32_t r = 0; r < aicPrevK; r++) {
                uint32_t qkRowOff = r * nHeads * maxSeqLen;
                dbg_printf("block%d: SV row %u, use %d buf\n", GetBlockIdx(), r, aicLast);
                aicHelper.RunAicSV(qk[aicLast][qkRowOff], aicPrevSaved[r].kCache,
                                   aicPrevSaved[r].queryTaskLen, aicPrevSaved[r].blockTable, 0,
                                   aicPrevSaved[r].calcLen, oAbsorb[aicPrevSaved[r].absorbOffset]);
            }
        }
#endif
    }

    // QK of this tile-batch's curK rows into qk[aicCurr] (flag0 per row ->
    // AIV softmax), then promote the rows to the deferred-SV batch. Row r
    // covers batch-local token firstIdx + r*rowStride in per-query mode; in
    // per-batch mode a task is one "row" spanning queryTileSize tokens
    // (curK==1, firstIdx is a TASK index), the whole batch reading the same
    // batch-expanded cache row.
    __aicore__ inline void AicQkRows(uint32_t batchIdx, int queryStart, int queryLen, int cachedLen,
                                     int firstIdx, int rowStride, uint32_t curK, int rowBase)
    {
#if defined(__DAV_C220_CUBE__)
        // per-batch keeps one flag0 per task (curK==1); the r*nHeads row
        // layout below is per-query only.
        assert(densePerQuery || curK == 1);
        for (uint32_t r = 0; r < curK; r++) {
            int idx = firstIdx + (int)r * rowStride;
            DenseTaskGeo geo = densePerQuery
                                   ? DenseTaskGeoAt(queryStart, cachedLen, idx)
                                   : DenseBatchTaskGeoAt(queryStart, queryLen, cachedLen, idx);
            int cacheRow = densePerQuery ? (geo.queryTaskOffset - rowBase) : (int)batchIdx;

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
            // flag0 per row (per task in per-batch mode) -> AIV softmax; rides
            // the FIX pipe so it fires only after the QK's CopyToGm retired
            // (same form as FusionMatmulDequantPipeline's C2V notification).
            CrossCoreSetFlag<0x2, PIPE_FIX>(MLA_DENSE_FLAG_QK_DONE);
        }

        // Promote to the deferred-SV batch: consumed by the NEXT tile-batch's
        // AicRunDeferredSV (or the WaitFlags flush).
        for (uint32_t r = 0; r < curK; r++) {
            aicPrevSaved[r] = aicSaved[r];
        }
        aicPrevK = curK;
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

    // AIV-half fused UB layout: softmax region + the gather pingpong slots.
    // The two consumers are CONCURRENT (gather MTE overlaps the softmax V
    // pipe), so the partition is laid out up front here -- the shell only
    // reads the public slot pointers. Region sizes are DERIVED, not hand-kept:
    // 1. softmax region = worst-case PlanSoftmaxLongUb total (maxSubCtx as
    //    AivSoftmaxBatch's per-query tail arg, outN at its max = maxSeqLen,
    //    no sink on this path) -- single source in softmax_attn_aiv.h;
    // 2. slot sizes = GatherSparseKVCache's static helpers (its standalone
    //    Init uses the same formulas).
    __aicore__ inline void LayoutAivFusedUb()
    {
#if defined(__DAV_C220_VEC__)
        // MUST mirror AivBuildSoftmaxCtx's per-query ctx.softmaxMaxCtx exactly
        // (ROUND_UP(maxSeqLen, dtypePad), no extra clamp): the softmax region
        // is sized for the maxSubContextSize the runtime actually passes, so
        // any clamp here under-reserves and the softmax walks over kBufs[0].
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

    // Softmax staging ctx of one tile-batch: qk/expBuf GM pointers at the
    // staging pingpong slot + batched-softmax geometry. The softmax runs one
    // tile-batch later than the staging, so the pointers are captured at
    // staging time.
    struct AivSoftmaxCtx {
        __gm__ Dtype *qkBuf = nullptr;
        __gm__ float *expBuf = nullptr;
        uint32_t m = 0;     // rows this subcore processes (nWorkCurCore)
        uint32_t curK = 0;  // rows in this tile-batch
        uint32_t calcSoftmaxLen = 0;
        uint32_t outN = 0;
        uint32_t nWorkStart = 0;
        uint32_t nWorkCurCore = 0;
        // Top-k selection stays live in per-batch dense mode (C8 whole-cache
        // expansion selects within the expanded row). Gated at build time:
        // nonzero only when calcLen > topK (else the full row IS the top-k).
        uint32_t topK = 0;
        __gm__ int32_t *topkIndices = nullptr;  // based at this task's first token
        // RunAivSoftmax maxSubContextSize tail arg: per-query forces a single
        // sub-block (expBuf never written); per-batch passes 0 to mirror the
        // legacy inline behavior exactly.
        uint32_t softmaxMaxCtx = 0;
        // Fused-tile row addressing (densePerQuery, tileRows >= 1): row r of the
        // tile-batch covers batch-local token firstIdx + r*rowStride, so its
        // causal softmax len is calcSoftmaxLen + r*rowStride and its QK block
        // sits r*nHeads rows into the staging slot. A single batched
        // RunAivSoftmax cannot express this: its per-row causal len derives
        // from seqIdx=(idx+maskOff)/maskStride, i.e. consecutive rows are
        // consecutive tokens (rowStride=1) -- with rowStride=block_num rows
        // r>=1 either get the wrong causal len or, worse, fall outside the
        // subcore split's m coverage entirely and skip softmax (raw QK logits
        // straight into SV, observed qlen>=24 output diff ~1e9). curK<=1 keeps
        // the single-call path bit-identical.
        uint32_t rowStride = 1;
    };

    // Deferred softmax of the previous tile-batch: wait the AIC's curK QK-done
    // signals (flag0), run one batched softmax, set flag1 for the AIC's
    // deferred SV. Also the WaitFlags flush body.
    __aicore__ inline void AivRunStagedSoftmax()
    {
#if defined(__DAV_C220_VEC__)
        if (aivHasStaged) {
            AivSoftmaxBatch(aivStaged);
        }
#endif
    }

    // Build the softmax ctx for a tile-batch WITHOUT running softmax (the
    // softmax itself is deferred to the next tile-batch's entry).
    __aicore__ inline AivSoftmaxCtx AivBuildSoftmaxCtx(uint32_t batchIdx, int firstIdx,
                                                       int rowStride, uint32_t curK)
    {
#if defined(__DAV_C220_VEC__)
        int queryStart, queryLen, qLo, qHi;
        DenseBatchWindow(rowLo, rowHi, batchIdx, queryStart, queryLen, qLo, qHi);
        int cachedLen = cachedLens[batchIdx];

        uint32_t subIdx = get_subblockid();

        // Geometry split: per-query tiles one query token per task (m0 =
        // nHeads, queryTileSize = 1); per-batch tiles span queryTileSize
        // tokens sharing the batch's expanded cache row (firstIdx is a TASK
        // index, m0 fitted so queryTaskLen*nHeads <= XLITE_MAX_M0).
        DenseTaskGeo geo;
        uint32_t m0;
        if (densePerQuery) {
            geo = DenseTaskGeoAt(queryStart, cachedLen, firstIdx);
            m0 = nHeads;
        } else {
            geo = DenseBatchTaskGeoAt(queryStart, queryLen, cachedLen, firstIdx);
            m0 = XliteFitM0ToHeads(GetOptimalM0(queryLen, cachedLen), nHeads);
        }

        uint32_t nWorkStart, nWorkCurCore, qkOffset;
        AivSubcoreSplit(geo.queryTaskLen, subIdx, nWorkStart, nWorkCurCore, qkOffset);

        // Geometry: calcSoftmaxLen takes the first row's causal len; outN covers
        // the widest (last) row, padded to 4*svk0 so RunAicSV's 4*svk0-column QK
        // reads don't pick up residual dirty data. In per-batch mode geo.calcLen
        // already carries the clipped widest-row len.
        uint32_t calcSoftmaxLen = (uint32_t)(cachedLen + geo.queryTaskStart + 1);
        uint32_t lastCalcLen =
            densePerQuery ? (uint32_t)(cachedLen + firstIdx + (curK - 1) * (uint32_t)rowStride + 1)
                          : geo.calcLen;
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
        ctx.curK = curK;
        ctx.calcSoftmaxLen = calcSoftmaxLen;
        ctx.outN = outN;
        ctx.nWorkStart = nWorkStart;
        ctx.nWorkCurCore = nWorkCurCore;
        ctx.rowStride = densePerQuery ? (uint32_t)rowStride : 1;
        if (densePerQuery) {
            // Gather already selected the tokens; per-query softmax is always
            // full-row over the gathered dense row. Single-sub-block bound
            // keeps expBuf (parked just past m0 rows) unused, as before.
            constexpr uint32_t dtypePad = VECTOR_MAX_BYTESIZE / sizeof(Dtype);
            ctx.topK = 0;
            ctx.topkIndices = nullptr;
            ctx.softmaxMaxCtx = ROUND_UP(maxSeqLen, dtypePad);
        } else {
            // Top-k selection stays live on the expanded row: gate exactly as
            // the legacy loop did (full row when calcLen <= topK). The indices
            // pointer is based at this task's first token; RunAivSoftmaxPingPong
            // adds seqIdx*topK per in-task token row.
            ctx.topK = (geo.calcLen > topK && topK > 0) ? topkStride : 0;
            ctx.topkIndices =
                ctx.topK != 0 ? topkIndices + (uint64_t)topkStride * geo.queryTaskOffset : nullptr;
            ctx.softmaxMaxCtx = 0;  // legacy inline behavior (expBuf live past m0)
        }
        return ctx;
#else
        (void)batchIdx;
        (void)firstIdx;
        (void)rowStride;
        (void)curK;
        return AivSoftmaxCtx{};
#endif
    }

    // One batched softmax + its flag0/flag1 handshake over a staged ctx.
    // topK==0 runs the full-row softmax (per-query/fused always; per-batch
    // when the whole causal row fits topK slots); topK>0 runs the pingpong
    // gather/scatter variant selecting within the expanded row.
    __aicore__ inline void AivSoftmaxBatch(const AivSoftmaxCtx &ctx)
    {
#if defined(__DAV_C220_VEC__)
        // wait the AIC's curK QK-done signals (flag0 per row / per task)
        for (uint32_t r = 0; r < ctx.curK; r++) {
            CrossCoreWaitFlag(MLA_DENSE_FLAG_QK_DONE);
        }

        uint32_t subIdx = get_subblockid();
        dbg_printf("block%d sub%u: batch softmax m %u, outN %u\n", block_idx, subIdx, ctx.m,
                   ctx.outN);
        if (ctx.topK == 0) {
            if (ctx.curK <= 1) {
                RunAivSoftmax<Dtype>(ctx.qkBuf, ctx.expBuf, ctx.m, maxSeqLen, ctx.calcSoftmaxLen,
                                     ctx.outN, true, ctx.nWorkStart, nHeads, true, scale, 0, 0,
                                     nullptr, 0, 0, compressRatio, nullptr, 0, ctx.softmaxMaxCtx);
            } else {
                // fused tile (densePerQuery, rowStride > 1): per-row softmax.
                // Row r's QK block sits r*nHeads rows into the staged slot
                // (AicQkRows wrote one nHeads-row block per tile row), and its
                // causal len is the first row's plus r*rowStride.
                for (uint32_t r = 0; r < ctx.curK; r++) {
                    RunAivSoftmax<Dtype>(ctx.qkBuf + (uint64_t)r * nHeads * maxSeqLen, ctx.expBuf,
                                         ctx.m, maxSeqLen, ctx.calcSoftmaxLen + r * ctx.rowStride,
                                         ctx.outN, true, ctx.nWorkStart, nHeads, true, scale, 0, 0,
                                         nullptr, 0, 0, compressRatio, nullptr, 0,
                                         ctx.softmaxMaxCtx);
                }
            }
        } else {
            RunAivSoftmaxPingPong<Dtype>(ctx.qkBuf, ctx.m, maxSeqLen, (int)ctx.calcSoftmaxLen,
                                         ctx.outN, true, ctx.nWorkStart, nHeads, nullptr, nullptr,
                                         true, scale, 0, ctx.topK, ctx.topkIndices, 0, 0,
                                         compressRatio, nullptr, 0);
        }

        // signal softmax done (flag1) -- one signal per tile-batch -> AIC SV;
        // rides the MTE3 pipe so it fires only after the softmax stores
        // retired (same form as FusedQuantMatmulDequant's V2C notification).
        CrossCoreSetFlag<0x2, PIPE_MTE3>(MLA_DENSE_FLAG_SM_DONE);
#endif
    }

    // ---- sparse whole-launch path (paged cache, subOp state machinery) ----
    // One sparse task = one queryTileSize-token tile of one batch. Both halves
    // enumerate via RunSparseDriver so the flag0/flag1 set-wait counts stay
    // balanced; the tile body reuses the deferred-SV/batched-softmax helpers:
    // 1. AIC: SV of the previous task (one-tile lag, as dense), then QK of
    //    this tile into qk[aicCurr] with the batch's block table (flag0).
    // 2. AIV: softmax of this tile in task (no staging -- the standalone
    //    launch has no interleave partner), via the shared ctx + handshake.
    // Flag pairing is identical to the legacy inline loops; only the SV/QK
    // order inside a task is swapped to the protocol's (SV first), a strictly
    // sequential form of the old concurrent one.
    __aicore__ inline void RunTileByIdxSparse(uint32_t batchIdx, int firstIdx, int queryStart,
                                              int queryLen, int cachedLen, int queryTileSize,
                                              __gm__ uint32_t *blockTable)
    {
        int queryTaskStart = firstIdx * queryTileSize;
        int queryTaskLen = MIN(queryTileSize, queryLen - queryTaskStart);
        int queryTaskOffset = queryStart + queryTaskStart;
        uint32_t calcLen = cachedLen + queryTaskStart + queryTaskLen;
#if defined(__DAV_C220_CUBE__)
        AicRunDeferredSV();
        uint32_t mhOffset = queryTaskOffset * nHeads;
        uint32_t absorbOffset, qrOffset;
        AicMhOffsets(mhOffset, absorbOffset, qrOffset);
        aicSaved[0].queryTaskLen = queryTaskLen;
        aicSaved[0].calcLen = calcLen;
        aicSaved[0].absorbOffset = absorbOffset;
        aicSaved[0].kCache = kCache;
        aicSaved[0].blockTable = blockTable;
        dbg_printf("block%d: {batch %d, query [%u - %u), headIdx [0 - %u), calcLen %d}"
                   " use %d temp buf: QK\n",
                   GetBlockIdx(), batchIdx, queryTaskOffset, queryTaskOffset + queryTaskLen, nHeads,
                   calcLen, aicCurr);
        aicHelper.RunAicQK(qAbsorb[absorbOffset], qr[qrOffset], kCache, peCache, queryTaskLen,
                           blockTable, 0, calcLen, qk[aicCurr]);
        CrossCoreSetFlag<0x2, PIPE_FIX>(MLA_DENSE_FLAG_QK_DONE);
        aicPrevSaved[0] = aicSaved[0];
        aicPrevK = 1;
        aicLast = aicCurr;
        aicNeedDoSV = 1;
        aicCurr = 1 - aicCurr;
#elif defined(__DAV_C220_VEC__)
        uint32_t m0 = XliteFitM0ToHeads(GetOptimalM0(queryLen, cachedLen), nHeads);
        uint32_t subIdx = get_subblockid();
        uint32_t nWorkStart, nWorkCurCore, qkOffset;
        AivSubcoreSplit(queryTaskLen, subIdx, nWorkStart, nWorkCurCore, qkOffset);
        AivSoftmaxCtx ctx;
        ctx.qkBuf = (__gm__ Dtype *)qk[aivCurr][qkOffset].GetPhyAddr();
        ctx.expBuf = m0 > (XLITE_MAX_M0 - 4)
                         ? nullptr
                         : (__gm__ float *)qk[aivCurr][(m0 + subIdx * 2) * maxSeqLen].GetPhyAddr();
        ctx.m = nWorkCurCore;
        ctx.curK = 1;
        ctx.calcSoftmaxLen = (uint32_t)(cachedLen + queryTaskStart + 1);
        ctx.outN = AivSoftmaxOutN(calcLen);
        ctx.nWorkStart = nWorkStart;
        ctx.nWorkCurCore = nWorkCurCore;
        // Top-k selection gates exactly as the legacy inline loops did (full
        // row when the causal row fits topK).
        ctx.topK = (calcLen > topK && topK > 0) ? topkStride : 0;
        ctx.topkIndices =
            ctx.topK != 0 ? topkIndices + (uint64_t)topkStride * queryTaskOffset : nullptr;
        ctx.softmaxMaxCtx = 0;  // legacy inline behavior (expBuf live past m0)
        dbg_printf("block%d subblock%u: {batch %d, query [%u - %u)} calcSoftmaxLen %u, outN %u, "
                   "use %d temp buf: SOFTMAX\n",
                   block_idx, subIdx, batchIdx, queryTaskOffset, queryTaskOffset + queryTaskLen,
                   ctx.calcSoftmaxLen, ctx.outN, aivCurr);
        AivSoftmaxBatch(ctx);
        aivCurr = 1 - aivCurr;
#endif
    }

    // Whole-launch sparse driver, shared by both halves (block_idx spelling on
    // purpose -- same rotation-safety note as RunDenseDriver). The AIC's
    // trailing deferred SV is the post-loop flush the legacy loop carried.
    __aicore__ inline void RunSparseDriver()
    {
        SetFlags();
        int coreOffset = 0;
        for (int batchIdx = 0; batchIdx < batch; batchIdx++) {
            int queryLen = queryLens[batchIdx];
            int cachedLen = cachedLens[batchIdx];
            int queryStart = queryStartLoc[batchIdx];
            __gm__ uint32_t *blockTable =
                (__gm__ uint32_t *)((uint64_t)blockTables +
                                    batchIdx * blockTableStride * sizeof(uint32_t));
            int queryTileSize = (int)PerBatchQueryTileSize(queryLen, cachedLen);
            int taskNum = DIV_ROUND_UP(queryLen, queryTileSize);
            int firstCore = (block_idx + block_num - coreOffset) % block_num;
            for (int idx = firstCore; idx < taskNum; idx += block_num) {
                RunTileByIdxSparse((uint32_t)batchIdx, idx, queryStart, queryLen, cachedLen,
                                   queryTileSize, blockTable);
            }
            coreOffset = (coreOffset + taskNum) % block_num;
        }
#if defined(__DAV_C220_CUBE__)
        AicRunDeferredSV();  // trailing flush, symmetric with WaitFlags
#endif
    }

    // ---- members ---------------------------------------------------------
    GlobalTensor<Dtype> qAbsorb;
    GlobalTensor<Dtype> qr;
    GlobalTensor<Dtype> kCache;
    GlobalTensor<Dtype> peCache;
    __gm__ int32_t *topkIndices;
    GlobalTensor<Dtype> oAbsorb;
    GlobalTensor<Dtype> qk[PINGPONG_BUF_NUM];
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
    uint32_t maxSeqLen;
    float scale;
    uint32_t topK;
    uint32_t topkStride;
    uint32_t kCacheStride;
    uint32_t peCacheStride;
    int svk0;
    bool dense;
    bool densePerQuery;
    // consumed by the AIV softmax half; the trailing Init parameter binds it
    // (default 1 -- see Init)
    uint32_t compressRatio = 1;

public:
    // Gather pingpong slots, laid out by LayoutAivFusedUb when the shell Inits
    // with isInFused. Public read-only surface for the shell: the shell owns
    // the gather stage (gatherOp.RunRow calls, slot rotation) while this class
    // owns the AIV-half UB the slots live in.
#if defined(__DAV_C220_VEC__)
    __ubuf__ Dtype *kBufs[2] = {nullptr, nullptr};
    __ubuf__ Dtype *peBufs[2] = {nullptr, nullptr};
    __ubuf__ uint32_t *topkBufs[2] = {nullptr, nullptr};
#endif

private:
    // ---- subOp protocol dense-scan state ----
    uint32_t rowLo = 0;
    uint32_t rowHi = MLA_DENSE_ALL_ROWS;
    // 0 = legacy whole-launch workspace, matching TaskTilesInit's semantics
    // and its own parameter default; every live path binds it explicitly.
    uint32_t tileRows = 0;

    // ---- AIC deferred-SV chain: per-row geometry of the tile-batch whose QK
    // is done but whose SV is deferred to the next tile-batch (sized by the
    // public MAX_TILE_ROWS). ----
    struct SavedRow {
        int queryTaskLen;
        uint32_t calcLen;
        uint32_t absorbOffset;
        GlobalTensor<Dtype> kCache;
        // Sparse SV walks the paged cache through this batch's block table;
        // dense rows are flat subviews and pass nullptr.
        __gm__ uint32_t *blockTable = nullptr;
    };
    SavedRow aicSaved[MAX_TILE_ROWS];
    SavedRow aicPrevSaved[MAX_TILE_ROWS];
    uint32_t aicPrevK = 0;
    int aicLast = 0;
    int aicNeedDoSV = 0;
    uint32_t aicWsPhase = 0;
    int aicCurr = 0;

    // ---- AIV deferred-softmax staging: the ctx of the tile-batch whose
    // softmax is deferred to the next tile-batch's entry. Private loop-carried
    // state -- the fused gather shell never sees it. ----
    AivSoftmaxCtx aivStaged;
    bool aivHasStaged = false;
    int aivCurr = 0;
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
