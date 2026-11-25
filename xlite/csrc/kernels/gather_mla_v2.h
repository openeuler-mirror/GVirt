/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 */
#pragma once
#include "kernel_macro.h"
#include "kernel_param.h"
#include "kernel_operator.h"
// #define XLITE_KERNEL_DEBUG
#include "debug.h"
#include "mla_v2.h"
#include "gather_sparse_kv_cache.h"

// Tile-workspace tiling constants (XLITE_GATHER_MLA_TILE_K /
// XLITE_GATHER_MLA_TILE_WS_PHASES) live in mla_v2.h (device) and op.h (host).
// The tile workspace is triple-buffered, one phase per pipeline stage:
//   AIV gather tile N (writes phase N%3)
//   AIC QK   tile N (reads phase N%3, 1 step behind gather)
//   AIC SV   tile N (reads phase N%3, 2 steps behind gather — deferred SV)
// 2 phases would collide: tile N-2's SV reads phase (N-2)%2 = N%2, the phase
// tile N's gather is writing. Each phase holds TILE_K*block_num rows (one per
// (group, tile-row) pair); within a phase, row r of group g lands at
// r*block_num + block_idx — groups never alias.

// This shell's gather-done handshake with the embedded MLAV2 subOp's AIC
// half: the VEC half sets it after each tile-batch's gather MTE3 retires,
// the CUBE half waits it before each tile's QK, so the AIC never reads a
// workspace row the AIV has not gathered. Inner-group mode=2 (AIC:AIV=1:2).
#define MLA_DENSE_FLAG_GATHER 2

// Fused gather + MLA decode kernel, tile-pipelined over query rows.
//
// Host-side batch dispatch: small batch (< XLITE_GATHER_MLA_FUSED_BATCH_THRESHOLD)
// or head counts failing the TILE_K*nHeads + 4 <= XLITE_MAX_M0 scratch-parking
// geometry take the serial two-op path XliteOpGatherSparseKVCache ->
// XliteOpMLAV2(dense). BOTH call sites route identically -- the GatherMLAV2
// test binding (_C.cpp) and the model call site (ForwardAttnMLAV2 in
// model.cpp); large batch runs this fused kernel, where the per-row gather ∥
// softmax overlap pays off.
//
// Thin shell over two subOps, each with its own fused contract (see the
// class comments in mla_v2.h / gather_sparse_kv_cache.h): the shell owns the
// gather stage and the flag2 handshake; the subOps own the QK/softmax/SV
// pipeline (flag0/flag1) and the whole AIV-half UB. Gather is group-aligned
// (groupIdx % block_num == block_idx, matching the AIC's firstCore rotation),
// so no cross-group workspace sharing and no all-core sync -- only the three
// inner-group flags:
//   flag2  AIV->AIC  gather(batch) done   (shell)
//   flag0  AIC->AIV  QK(row) done         (MLAV2 internal)
//   flag1  AIV->AIC  softmax(batch) done  (MLAV2 internal)
template <typename Dtype>
class FusionGatherMLAV2
{
public:
    // K-row tile batching: gather K rows per tile-batch, then run one softmax
    // + SV round trip per batch. Held at 1: every reachable caller today is
    // decode-shaped (maxQueryLen <= XLITE_SMALL_PREFILL_THRESHOLD=6), and the
    // group-aligned row count nGroupRows = ceil((queryLen-firstCore)/block_num)
    // is <= 1 whenever queryLen <= block_num (block_num = full-core aicNum,
    // >= 20) -- so K > 1 batches nothing while its TILE_K*block_num
    // rows-per-phase tile workspace inflates kDense/peDense K-fold (at topK=
    // 2048/kvLoraRank=512/aicNum=20: ~503MB+63MB at K=4 vs ~126MB+16MB at K=1).
    // The multi-row machinery below (AivSoftmaxBatch's curK>1 per-row loop,
    // r*nHeads row offsets, r*rowStride causal lens) stays dormant until
    // large-qlen decode is actually enabled (q64 probes still showed the
    // fused path behind serial). Re-enabling K > 1 requires ALL of:
    //   1. the host geometry check in XliteOpGatherMLAV2 (op.cpp) -- the ONLY
    //      authoritative enforcement of K*nHeads + 4 <= XLITE_MAX_M0 (128):
    //      the AIV softmax's sub-block scratch (expBuf) parks at rows
    //      [nHeads, nHeads+4) of each XLITE_MAX_M0-row qk slot, so a K*nHeads
    //      beyond that would let later rows' QK output overwrite the parked
    //      scratch (silent wrong results, no device-side assert);
    //   2. moving that parking offset for multi-row tiles: it is m0-based
    //      (m0 = nHeads), so row r >= 1's QK block [r*nHeads, (r+1)*nHeads)
    //      would overlap the [nHeads, nHeads+4) parking even when check 1
    //      passes -- the AivBuildSoftmaxCtx expBuf derivation must scale with
    //      curK first;
    //   3. re-profiling the flag2-per-batch handshake count: K=1 pays one
    //      handshake per row, K>1 amortizes them (the original motivation).
    static constexpr uint32_t TILE_K = XLITE_GATHER_MLA_TILE_K;

    // aicSaved/aicPrevSaved (the AIC deferred-SV ring) hold MAX_TILE_ROWS
    // rows; a TILE_K beyond that would overflow them mid-batch.
    static_assert(TILE_K <= MLAV2<Dtype>::MAX_TILE_ROWS,
                  "gather_mla_v2: TILE_K exceeds MLAV2's deferred-SV row ring");

    // The shell's cross-core flag channel in bitmask form; the no-overlap
    // asserts below fail the build on a channel collision instead of hanging
    // the device on a mismatched flag handshake.
    static constexpr uint32_t ShellCrossCoreFlagMask()
    {
        return (1u << MLA_DENSE_FLAG_GATHER);
    }
    static_assert((ShellCrossCoreFlagMask() & MLAV2<Dtype>::CrossCoreFlagMask()) == 0,
                  "gather_mla_v2: shell flag2 collides with MLAV2's cross-core flag0/1");
#ifdef __DAV_C220_VEC__
    // AIV intra-core channels: the softmax's EVENT_ID0-5 and the embedded
    // gather's fused slots (ID6/7) must stay disjoint. VEC-only: the gather
    // class template exists only in gather_sparse_kv_cache.h's VEC build
    // branch.
    static_assert((MLAV2<Dtype>::AivEventMask() & GatherSparseKVCache<Dtype>::FusedEventMask()) ==
                      0,
                  "gather_mla_v2: MLA softmax and fused gather slots share EVENT_ID space");
#endif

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
        // topK=0 under dense (gather already selected the tokens);
        // kCacheStride/peCacheStride = dense workspace pitch. isInFused=true
        // up front: the AIV half lays out its fused UB (softmax watermark +
        // gather slots) in Init -- the shell reads the slot pointers from the
        // subOp instead of hand-placing them.
        mla.Init(qAbsorb, qr, kDense, peDense, topkIndices, qk, oAbsorb, queryStartLoc, queryLens,
                 cachedLens, blockTables, nHeads, ropeHeadDim, kvLoraRank, blockSize, batch,
                 blockTableStride, maxSeqLen, scale, /*topK=*/0, maxSeqLen * kvLoraRank,
                 maxSeqLen * ropeHeadDim, 1, /*densePerQuery=*/1, zeroGm, compressRatio,
                 /*isInFused=*/true);

        // Gather stage: the SAME GatherSparseKVCache subOp as the standalone
        // kernel, driven per-row on its fused path (see both subOp contracts).
        // One GM set per launch, so its fused TaskTilesInit (pointers only)
        // binds right here -- core mode for both halves is already set by
        // mla.Init above.
#if defined(__DAV_C220_VEC__)
        gatherOp.Init(topK, blockSize, blockTableStride, kvLoraRank, ropeHeadDim, pagedKCacheStride,
                      pagedPeCacheStride, compressRatio, burstCopySize,
                      /*isFused=*/true);
        gatherOp.TaskTilesInit(pagedKCache, pagedPeCache, blockTables, topkIndices, queryStartLoc,
                               queryLens, cachedLens, kDense, peDense, batch);
#endif

        this->queryStartLoc = (__gm__ int32_t *)queryStartLoc;
        this->queryLens = (__gm__ int32_t *)queryLens;
        this->cachedLens = (__gm__ int32_t *)cachedLens;

        this->batch = batch;
    }

    __aicore__ inline void SetFlags()
    {
        mla.SetFlags();
#if defined(__DAV_C220_VEC__)
        // Gather pipe flag pre-arm: fused mode runs on EVENT_ID6/7 with 2
        // slots (the standalone kernel's EVENT_ID0 channels stay unused).
        gatherOp.SetFlags();
        // Per-launch gather-stage state (re-asserts the NSDMIs): shellWsPhase
        // is the VEC twin of MLAV2's CUBE-side aicWsPhase (reset in
        // mla.SetFlags just above) -- both must start 0 so MlaTileWsRowBase
        // agrees across the core pair; gatherSlot alternates per row across
        // the whole launch, never reset per tile-batch.
        shellWsPhase = 0;
        gatherSlot = 0;
#endif
    }

    // Bind the task: the dense window + K-row tile width go to MLAV2 (the
    // gather stage's GM pointers were bound once at Init).
    __aicore__ inline void TaskTilesInit()
    {
        mla.TaskTilesInit(0, MLA_DENSE_ALL_ROWS, TILE_K);
    }

    // One tile-batch of K rows (mirrors FusionMatmulDequantPipeline::
    // RunTileByIdx): CUBE half waits flag2 then runs MLAV2's AIC pipeline;
    // VEC half gathers inline, signals flag2, then runs MLAV2's AIV pipeline
    // -- the gather MTE and the deferred softmax V run on disjoint pipes.
    //
    // firstIdx must be the REAL batch-local token index (firstCore +
    // bs*block_num), NOT the tile ordinal bs -- the group-aligned sequence's
    // k-th element is firstCore + k*block_num != k, so the ordinal
    // misaddresses rows as soon as queryLen > 1; rowStride = block_num.
    __aicore__ inline void RunTileByIdx(uint32_t batchIdx, int firstIdx, int rowStride,
                                        uint32_t curK, int32_t queryStart, int32_t cachedLen)
    {
#if defined(__DAV_C220_CUBE__)
        (void)queryStart;
        (void)cachedLen;
        CrossCoreWaitFlag<0x2>(MLA_DENSE_FLAG_GATHER);
        mla.RunTileByIdx(batchIdx, firstIdx, rowStride, curK);
#elif defined(__DAV_C220_VEC__)
        // Gather phase: dispatch curK rows, slot alternating (2-slot pingpong
        // lets row i+1's MTE2 overlap with row i's MTE3). rowBase comes from
        // the shared MlaTileWsRowBase; shellWsPhase ticks once per tile-batch
        // in lock-step with MLAV2's aicWsPhase.
        int32_t rowBase = MlaTileWsRowBase(queryStart, firstIdx, TILE_K, shellWsPhase);
        for (uint32_t r = 0; r < curK; r++) {
            int32_t offsetInQuery = firstIdx + (int32_t)r * rowStride;
            gatherOp.RunRow(batchIdx, offsetInQuery, queryStart, cachedLen, rowBase,
                            mla.kBufs[gatherSlot], mla.peBufs[gatherSlot], mla.topkBufs[gatherSlot],
                            gatherSlot);
            gatherSlot = 1 - gatherSlot;
        }

        // Signal gather done (flag2) — one signal per K-row batch -> AIC QK;
        // rides the MTE3 pipe so it fires only after the gather stores
        // retired (same form as FusedQuantMatmulDequant's V2C notification).
        CrossCoreSetFlag<0x2, PIPE_MTE3>(MLA_DENSE_FLAG_GATHER);

        // MLAV2's deferred softmax of the PREVIOUS tile-batch (V pipe,
        // overlaps with the gather above) + staging of this tile-batch. The
        // staged ctx sequence tracks the AIC's aivCurr slot sequence
        // (0,1,0,...): MLAV2 flips aivCurr once per tile after staging.
        mla.RunTileByIdx(batchIdx, firstIdx, rowStride, curK);
        shellWsPhase = (shellWsPhase + 1) % XLITE_GATHER_MLA_TILE_WS_PHASES;
#endif
    }

    __aicore__ inline void WaitFlags()
    {
#if defined(__DAV_C220_VEC__)
        // Drain the gather pipe flags (the whole fused flag protocol lives
        // in GatherSparseKVCache).
        gatherOp.WaitFlags();
#endif
        // VEC: flush MLAV2's trailing staged softmax; CUBE: flush MLAV2's
        // trailing deferred SV.
        mla.WaitFlags();
    }

    __aicore__ inline void Run()
    {
        SetFlags();
        TaskTilesInit();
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

            for (int bs = 0; bs < nGroupRows; bs += TILE_K) {
                uint32_t curK = MIN(TILE_K, (uint32_t)(nGroupRows - bs));
                RunTileByIdx(batchIdx, firstCore + bs * (int)block_num, (int)block_num, curK,
                             queryStart, cachedLen);
            }
            aicCoreOffset = (aicCoreOffset + queryLen) % block_num;
        }
        WaitFlags();
    }

private:
    MLAV2<Dtype> mla;
#if defined(__DAV_C220_VEC__)
    // VEC-only: the class template lives in gather_sparse_kv_cache.h's VEC
    // build branch (hence the #if around every gatherOp reference below).
    GatherSparseKVCache<Dtype> gatherOp;
#endif

    // Batch-window scan state for the Run driver (both halves read these).
    __gm__ int32_t *queryStartLoc;
    __gm__ int32_t *queryLens;
    __gm__ int32_t *cachedLens;

    uint32_t batch;

    // ---- VEC-half shell state (declared on both halves so Run can reference
    // them under #if without a separate #if guard; CUBE never reads them) ----
    uint32_t shellWsPhase = 0;
    uint32_t gatherSlot = 0;
};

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
