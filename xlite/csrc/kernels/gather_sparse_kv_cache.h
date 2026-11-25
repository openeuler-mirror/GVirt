/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 */
#pragma once
#include "kernel_macro.h"
#include "kernel_param.h"
#include "kernel_operator.h"
#include "debug.h"

#define CNT_ONE_LOOP GATHER_SPARSE_KV_CACHE_CNT_ONE_LOOP
#define C8_CNT_ONE_LOOP GATHER_SPARSE_KV_CACHE_C8_CNT_ONE_LOOP
// Optimal GM->UB burst size (bytes): small enough to interleave with the
// copy-outs in flight on the other chunk buffers; runtime can only lower it.
#define GM_UB_BURST_SIZE_TILING 8192
#define DSA_GROUP_SIZE 128

#ifdef __DAV_C220_VEC__
// Sparse (top-k) KV cache gather, structured like dequant.h: one tile = one
// (query row, topK chunk of CNT_ONE_LOOP) subtask on a grid-stride loop.
// 1. tiles are write-disjoint (distinct (query token, topk offset) ranges of
//    the dense cache) -- any core partition is output-equivalent
// 2. exhausted candidate windows (cnt <= 0) = empty tiles, return immediately
// 3. per-core RunTileByIdx idx ascends -- batch localization walks a
//    monotone cursor, never rescans
//
// Dtype = paged-cache element type: bfloat16_t passthrough, or int8_t for
// SFA-C8 (FP32 kScaleCache dequant, output bfloat16_t via OutDtype). C8
// specifics all live in `if constexpr (kC8)` branches:
// 1. chunk-slot dequant staging + per-burst scale DMA
// 2. V-pipe dequant between copy-in and copy-out
// 3. null-indices sequential mode (whole-cache expansion, one output row
//    per batch, feeding mla_v2 densePerQuery=0)
//
// ---- fused gather_mla_v2 shell contract ----
// The fused shell embeds this class with Init(..., isFused=true) and drives
// it per query row instead of walking the tile index space:
//   - isFused selects the flag channel set: EVENT_ID6/7 with 2 slots, kept
//     clear of the standalone kernel's EVENT_ID0-3 and the MLA softmax's
//     EVENT_ID0-5 on the shared MTE2/MTE3 pipes. SetFlags/WaitFlags arm and
//     drain exactly those channels; standalone mode uses EVENT_ID0 with all
//     BUF_NUM chunk buffers.
//   - TaskTilesInit, one signature for both modes: standalone mode also
//     binds the lens pointers and counts tiles; the fused branch (isFused)
//     binds the gather pointers ONLY (one GM set per launch, called once by
//     the shell's Init; lens/batch args pass through unused). The standalone
//     UB (chunk buffers + lens window at offset 0) is MLAV2 softmax-region
//     memory on a fused core -- the fused path never touches it; RunRow works
//     off shell-supplied slots and parameterized lens.
//   - RunRow gathers exactly one query row: the row's chunks split across
//     the two AIV subcores (sub % 2 == get_subblockid()); the slot buffers
//     come from MLAV2's fused UB layout (the shell rotates them); rowBase is
//     the shared MlaTileWsRowBase formula. Dispatches MTE2/MTE3 and returns
//     without blocking the scalar core -- the in-flight DMA overlaps the
//     caller's softmax on the V pipe. The shell owns the flag2 (gather
//     done) signal.
template <typename Dtype, typename OutDtype = Dtype>
class GatherSparseKVCache
{
public:
    static constexpr bool kC8 = std::is_same<Dtype, int8_t>::value;
    static constexpr uint32_t kTokensPerTask = kC8 ? C8_CNT_ONE_LOOP : CNT_ONE_LOOP;

    // Intra-core EVENT_ID channels per mode, bitmask form for the fused
    // shell's no-overlap assert (see gather_mla_v2.h): a colliding subOp
    // fails the build instead of hanging the device.
    static constexpr uint32_t StandaloneEventMask()
    {
        return (1u << EVENT_ID0) | (1u << EVENT_ID1) | (1u << EVENT_ID4);
    }
    static constexpr uint32_t FusedEventMask()
    {
        return (1u << EVENT_ID6) | (1u << EVENT_ID7);
    }

    // One fused pingpong slot's size per channel, single-sourced for the
    // shell's LayoutAivFusedUb (same formula as the standalone Init's chunk
    // heads): kSlot/peSlot = ROUND_UP(cnt * dim * sizeof(OutDtype), 32B),
    // topkSlot = ROUND_UP(cnt * 4B, 32B).
    static constexpr uint32_t KSlotBytes(uint32_t kvLoraRank, uint32_t cnt)
    {
        return ROUND_UP(cnt * kvLoraRank * (uint32_t)sizeof(OutDtype), BLOCK_SIZE);
    }
    static constexpr uint32_t PeSlotBytes(uint32_t ropeHeadDim, uint32_t cnt)
    {
        return ROUND_UP(cnt * ropeHeadDim * (uint32_t)sizeof(OutDtype), BLOCK_SIZE);
    }
    static constexpr uint32_t TopkSlotBytes(uint32_t cnt)
    {
        return ROUND_UP(cnt * (uint32_t)sizeof(uint32_t), BLOCK_SIZE);
    }

    __aicore__ inline GatherSparseKVCache()
    {
    }

    // Shape-dependent setup only (no GM data); isFused: see the fused shell contract.
    __aicore__ inline void Init(uint32_t topK, uint32_t blockSize, uint32_t blockTableStride,
                                uint32_t kvLoraRank, uint32_t ropeHeadDim, uint32_t kCacheStride,
                                uint32_t peCacheStride, uint32_t compressRatio,
                                uint32_t burstCopySize, bool isFused = false)
    {
        set_atomic_none();
        set_mask_norm();
        set_vector_mask((uint64_t)-1, (uint64_t)-1);

        this->topK = topK;
        this->blockSize = blockSize;
        this->blockTableStride = blockTableStride;
        this->kCacheStride = kCacheStride;
        this->peCacheStride = peCacheStride;
        this->kvLoraRank = kvLoraRank;
        this->ropeHeadDim = ropeHeadDim;
        this->compressRatio = compressRatio;
        this->isFused = isFused;
        this->indexCnt = DIV_ROUND_UP(topK, kTokensPerTask);

        uint32_t perKBytes = kvLoraRank * sizeof(Dtype);
        uint32_t kHeadBytes = kvLoraRank * sizeof(OutDtype) * kTokensPerTask;
        uint32_t kHeadBytesPad = ROUND_UP(kHeadBytes, BLOCK_SIZE);
        uint32_t topkBytesPad = ROUND_UP(kTokensPerTask * sizeof(uint32_t), BLOCK_SIZE);
#ifndef XLITE_GATHER_SPARSE_KV_CACHE_NOPE
        uint32_t perPeBytes = ropeHeadDim * sizeof(OutDtype);
        uint32_t peHeadBytes = perPeBytes * kTokensPerTask;
        uint32_t peHeadBytesPad = ROUND_UP(peHeadBytes, BLOCK_SIZE);
#endif
        // C8 dequant staging per chunk slot: inputBuf = int8 K rows +
        // per-token f32 scale rows -> halfBuf f16 -> xBuf f32 -> kBuf;
        // bank-group aligned so the dequant vector reads stay conflict-free.
        uint32_t groupNum = kvLoraRank / DSA_GROUP_SIZE;
        uint32_t scaleStride = 0;
        uint32_t inputBufBytes = 0;
        if constexpr (kC8) {
            uint32_t splitScaleOffset = kTokensPerTask * kvLoraRank;
            scaleStride = ROUND_UP(groupNum * sizeof(float), BLOCK_SIZE);
            inputBufBytes =
                ROUND_UP(splitScaleOffset + kTokensPerTask * scaleStride, VECTOR_REPEAT_BYTESIZE);
        }

        // burstCopySize only confines the per-burst size (compile-time optimum
        // GM_UB_BURST_SIZE_TILING); the count derives from the K channel so K and PE
        // bursts cover the same run; a burst never crosses a chunk loop nor a cache
        // block; burstCopyCnt == 1 degrades to token-by-token copy, even for dense rows.
        uint32_t burstSize = MIN(MIN(burstCopySize, GM_UB_BURST_SIZE), GM_UB_BURST_SIZE_TILING);
        this->burstCopyCnt = CLAMP(burstSize / perKBytes, 1u, MIN(kTokensPerTask, blockSize));

        uint64_t off = 0;
        for (uint32_t b = 0; b < GATHER_SPARSE_KV_CACHE_BUF_NUM; b++) {
            if constexpr (kC8) {
                off = ROUND_UP(off, UB_BANKGROUP_ROW_SIZE);
                this->inputBufs[b] = reinterpret_cast<__ubuf__ int8_t *>((uintptr_t)off);
                off += inputBufBytes;
                this->halfBufs[b] = reinterpret_cast<__ubuf__ half *>((uintptr_t)off);
                off += kTokensPerTask * kvLoraRank * sizeof(half);
                this->xBufs[b] = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
                off += kTokensPerTask * kvLoraRank * sizeof(float);
            }
            this->kBufs[b] = reinterpret_cast<__ubuf__ OutDtype *>((uintptr_t)off);
            off += kHeadBytesPad;
#ifndef XLITE_GATHER_SPARSE_KV_CACHE_NOPE
            this->peBufs[b] = reinterpret_cast<__ubuf__ OutDtype *>((uintptr_t)off);
            off += peHeadBytesPad;
#endif
            this->topks[b] = reinterpret_cast<__ubuf__ uint32_t *>((uintptr_t)off);
            off += topkBytesPad;
        }
        uint32_t windowBytes = ROUND_DOWN((UB_SIZE - off) / 3u, BLOCK_SIZE);
        this->maxBatchSize = windowBytes / sizeof(int32_t);
        this->queryStartLocUb = reinterpret_cast<__ubuf__ int32_t *>((uintptr_t)off);
        off += windowBytes;
        this->queryLensUb = reinterpret_cast<__ubuf__ int32_t *>((uintptr_t)off);
        off += windowBytes;
        this->cachedLensUb = reinterpret_cast<__ubuf__ int32_t *>((uintptr_t)off);
        off += windowBytes;
        if constexpr (kC8) {
            assert(off + 3 * BLOCK_SIZE <= UB_SIZE && kvLoraRank % DSA_GROUP_SIZE == 0 &&
                   ropeHeadDim * sizeof(OutDtype) % BLOCK_SIZE == 0 && topK > 0 &&
                   compressRatio > 0);
        } else {
#ifndef XLITE_GATHER_SPARSE_KV_CACHE_NOPE
            assert(off + BLOCK_SIZE <= UB_SIZE && perKBytes % BLOCK_SIZE == 0 && topK > 0 &&
                   compressRatio > 0 && blockSize % CNT_ONE_LOOP == 0 &&
                   kvLoraRank >= ropeHeadDim && perPeBytes % BLOCK_SIZE == 0);
#else
            assert(off + BLOCK_SIZE <= UB_SIZE && perKBytes % BLOCK_SIZE == 0 && topK > 0 &&
                   compressRatio > 0 && blockSize % CNT_ONE_LOOP == 0);
#endif
        }
    }

    // Pre-arm the pipe flags; channel set per the fused shell contract.
    __aicore__ inline void SetFlags()
    {
        uint32_t eid = this->isFused ? EVENT_ID6 : EVENT_ID0;
        uint32_t n = this->isFused ? 2u : GATHER_SPARSE_KV_CACHE_BUF_NUM;
        for (uint32_t b = 0; b < n; b++) {
            set_flag(PIPE_S, PIPE_MTE2, eid + b);     // topk staging
            set_flag(PIPE_MTE3, PIPE_MTE2, eid + b);  // chunk buffers
        }
    }

    // Bind the gather sources; standalone mode also binds lens and counts tiles
    // (sum of queryLen * indexCnt per batch, identical on every core). The lens
    // window is left where the count scan ended (see EnsureLensWindow).
    __aicore__ inline int64_t TaskTilesInit(GM_ADDR kCache, GM_ADDR peCache, GM_ADDR blockTables,
                                            GM_ADDR topkIndices, GM_ADDR queryStartLoc,
                                            GM_ADDR queryLens, GM_ADDR cachedLens,
                                            GM_ADDR kDenseCache, GM_ADDR peDenseCache,
                                            uint32_t batch, GM_ADDR scaleCache = nullptr)
    {
        this->kCacheGm = (__gm__ Dtype *)kCache;
        this->blockTablesGm = (__gm__ int32_t *)blockTables;
        this->topkIndicesGm = (__gm__ int32_t *)topkIndices;
        this->kDenseGm = (__gm__ OutDtype *)kDenseCache;
        this->scaleCacheGm = (__gm__ float *)scaleCache;
#ifndef XLITE_GATHER_SPARSE_KV_CACHE_NOPE  // NOPE: no position embedding, i.e., only gather K
        this->peCacheGm = (__gm__ OutDtype *)peCache;
        this->peDenseGm = (__gm__ OutDtype *)peDenseCache;
#endif
        if (this->isFused) {
            // No lens window here: its UB + EVENT_ID4 sit in MLAV2's softmax
            // region on the fused core, and the shell schedules rows itself.
            return 0;
        }
        this->queryStartLocGm = (__gm__ int32_t *)queryStartLoc;
        this->queryLensGm = (__gm__ int32_t *)queryLens;
        this->cachedLensGm = (__gm__ int32_t *)cachedLens;
        this->batch = batch;
        // Sequential mode (C8 whole-cache expansion, null indices): one
        // output row per batch -- indexCnt tiles regardless of query length.
        this->sequential = kC8 && topkIndices == nullptr;

        int64_t tiles = 0;
        for (uint32_t curBatch = 0; curBatch < batch; curBatch++) {
            this->EnsureLensWindow(curBatch);
            uint32_t rows =
                this->sequential ? 1u : (uint32_t)this->queryLensUb[curBatch - this->batchStart];
            tiles += (int64_t)rows * this->indexCnt;
        }
        this->curBatchLoc = 0;
        this->tileCursor = 0;
        return tiles;
    }

    // Linear tile idx -> (curBatch, offsetInQuery, offsetInTopk chunk).
    __aicore__ inline void RunTileByIdx(int64_t idx)
    {
        // Fused guard: standalone tile indexing + the lens window (EVENT_ID4)
        // belong to the standalone kernel; on a fused core both sit inside
        // MLAV2's softmax UB region.
        assert(!isFused);
        if (idx < this->tileCursor) {
            return;
        }
        while (this->curBatchLoc < this->batch) {
            // Must match TaskTilesInit's counting (sequential = one row per batch).
            uint32_t rows =
                this->sequential ? 1u : (uint32_t)LensAt(this->curBatchLoc, this->queryLensUb);
            int64_t rowTiles = (int64_t)rows * this->indexCnt;
            if (idx < this->tileCursor + rowTiles) {
                break;
            }
            this->tileCursor += rowTiles;
            this->curBatchLoc++;
        }
        if (this->curBatchLoc >= this->batch) {
            return;
        }
        uint32_t curBatch = this->curBatchLoc;
        int64_t local = idx - this->tileCursor;
        uint32_t offsetInQuery = (uint32_t)(local / (int64_t)this->indexCnt);
        uint32_t offsetInTopk = (uint32_t)(local % (int64_t)this->indexCnt) * kTokensPerTask;
        // Fetch this batch's lens once and pass them down (RunRow's per-batch
        // pattern): the reads stay in the loaded window -- one load per batch.
        int32_t cachedLen = LensAt(curBatch, this->cachedLensUb);
        int32_t queryStart = LensAt(curBatch, this->queryStartLocUb);
        // +1: the query token's own KV is a candidate (causal), matching the
        // indexer's per-query range MapPosToKv(cachedLen+offsetInQuery)+1.
        // Sequential mode: candidates span the full prefill length, every
        // row is an identity row.
        int32_t numCandidates;
        if (this->sequential) {
            int32_t queryLen = LensAt(curBatch, this->queryLensUb);
            numCandidates = (cachedLen + queryLen) / compressRatio;
        } else {
            numCandidates = (cachedLen + offsetInQuery + 1) / compressRatio;
        }
        bool denseRow = this->sequential || numCandidates <= topK;
        int32_t cnt =
            MIN((int32_t)kTokensPerTask, MIN(numCandidates, (int32_t)topK) - (int32_t)offsetInTopk);
        if (cnt <= 0) {
            return;
        }
        RunTile(curBatch, offsetInQuery, offsetInTopk, cnt, denseRow, queryStart);
    }

    // Standalone path: one chunk via RunChunk, BUF_NUM rotation on EVENT_ID0.
    // Fused guard: the standalone chunk buffers + lens window live at UB
    // offset 0, which on a fused core belongs to MLAV2's softmax region --
    // this entry must never run there (the shell drives RunRow instead).
    __aicore__ inline void RunTile(uint32_t curBatch, uint32_t offsetInQuery, uint32_t offsetInTopk,
                                   int32_t cnt, bool denseRow, int32_t queryStart)
    {
        assert(!isFused);
#ifndef XLITE_GATHER_SPARSE_KV_CACHE_NOPE
        if constexpr (kC8) {
            RunChunk(curBatch, offsetInQuery, offsetInTopk, cnt, denseRow, queryStart,
                     /*rowBase=*/0, kBufs[curr], peBufs[curr], topks[curr], EVENT_ID0 + curr,
                     inputBufs[curr], halfBufs[curr], xBufs[curr]);
        } else {
            RunChunk(curBatch, offsetInQuery, offsetInTopk, cnt, denseRow, queryStart,
                     /*rowBase=*/0, kBufs[curr], peBufs[curr], topks[curr], EVENT_ID0 + curr,
                     nullptr, nullptr, nullptr);
        }
#else  // NOPE: K-only; C8 always carries a PE channel, so only the non-C8
       // shape reaches a NOPE instantiation.
        RunChunk(curBatch, offsetInQuery, offsetInTopk, cnt, denseRow, queryStart, /*rowBase=*/0,
                 kBufs[curr], nullptr, topks[curr], EVENT_ID0 + curr, nullptr, nullptr, nullptr);
#endif
        curr = (curr + 1) % GATHER_SPARSE_KV_CACHE_BUF_NUM;
    }

    // ---- fused gather_mla_v2 path (per-row, shell-driven) ----

    // Gather exactly one query row: one RunChunk per owned sub-core chunk.
    __aicore__ inline void RunRow(uint32_t curBatch, uint32_t offsetInQuery, int32_t queryStart,
                                  int32_t cachedLen, int32_t rowBase, __ubuf__ OutDtype *kBuf,
                                  __ubuf__ OutDtype *peBuf, __ubuf__ uint32_t *topkBuf,
                                  uint32_t slot)
    {
        uint32_t subIdx = get_subblockid();

        for (uint32_t sub = 0; sub < indexCnt; sub++) {
            if (sub % 2 != subIdx) {
                continue;
            }
            uint32_t offsetInTopk = sub * kTokensPerTask;
            int32_t numCandidates = (cachedLen + offsetInQuery + 1) / compressRatio;
            bool denseRow = numCandidates <= (int32_t)topK;
            int32_t cnt = MIN((int32_t)kTokensPerTask,
                              MIN(numCandidates, (int32_t)topK) - (int32_t)offsetInTopk);
            if (cnt <= 0) {
                continue;
            }
            // C8 is not wired into the fused shell (gather_mla_v2 is BF16
            // today); null staging buffers keep the RunChunk signature uniform.
            RunChunk(curBatch, offsetInQuery, offsetInTopk, cnt, denseRow, queryStart, rowBase,
                     kBuf, peBuf, topkBuf, EVENT_ID6 + slot, nullptr, nullptr, nullptr);
        }
    }

    // Drain the flags armed by SetFlags -- keeps per-core set/wait counts balanced.
    __aicore__ inline void WaitFlags()
    {
        uint32_t eid = this->isFused ? EVENT_ID6 : EVENT_ID0;
        uint32_t n = this->isFused ? 2u : GATHER_SPARSE_KV_CACHE_BUF_NUM;
        for (uint32_t b = 0; b < n; b++) {
            wait_flag(PIPE_S, PIPE_MTE2, eid + b);
            wait_flag(PIPE_MTE3, PIPE_MTE2, eid + b);
        }
    }

    __aicore__ inline void Run(GM_ADDR kCache, GM_ADDR peCache, GM_ADDR blockTables,
                               GM_ADDR topkIndices, GM_ADDR queryStartLoc, GM_ADDR queryLens,
                               GM_ADDR cachedLens, GM_ADDR kDenseCache, GM_ADDR peDenseCache,
                               uint32_t batch, GM_ADDR scaleCache = nullptr)
    {
        SetFlags();
        int64_t tiles =
            TaskTilesInit(kCache, peCache, blockTables, topkIndices, queryStartLoc, queryLens,
                          cachedLens, kDenseCache, peDenseCache, batch, scaleCache);
        uint32_t workerNum = (uint32_t)GetBlockNum();
        uint32_t workerIdx = (uint32_t)GetBlockIdx();
        for (int64_t idx = workerIdx; idx < tiles; idx += workerNum) {
            RunTileByIdx(idx);
        }
        WaitFlags();
    }

private:
    // The chunk atomic shared by both paths: resolve source tokens (dense
    // rows map identity, sparse rows read topkIndices via `topkBuf`),
    // burst-merge in-block runs, copy the chunk out. Path differences are
    // parameters: `eid` + slot buffers, `rowBase` (standalone 0 = full
    // [m, topK, dim]; fused = tile-workspace phase offset). C8 stages int8
    // K + scale rows into inputBuf and dequantizes on the V pipe in between.
    __aicore__ inline void RunChunk(uint32_t curBatch, uint32_t offsetInQuery,
                                    uint32_t offsetInTopk, int32_t cnt, bool denseRow,
                                    int32_t queryStart, int32_t rowBase, __ubuf__ OutDtype *kBuf,
                                    __ubuf__ OutDtype *peBuf, __ubuf__ uint32_t *topkBuf,
                                    uint32_t eid, __ubuf__ int8_t *inputBuf, __ubuf__ half *halfBuf,
                                    __ubuf__ float *xBuf)
    {
        uint32_t physBlock[kTokensPerTask];
        uint32_t physInBlockOffset[kTokensPerTask];
        uint32_t inOffset = sequential ? curBatch : queryStart + offsetInQuery;

        // Channel widths: on C8 the K source rows are int8 (Dtype) while the
        // K output is OutDtype -- hence perKBytes vs outKBytes.
        const uint32_t perKBytes = kvLoraRank * sizeof(Dtype);
        const uint32_t outKBytes = kvLoraRank * sizeof(OutDtype);
#ifndef XLITE_GATHER_SPARSE_KV_CACHE_NOPE
        const uint32_t perPeBytes = ropeHeadDim * sizeof(OutDtype);
#endif
        [[maybe_unused]] const uint32_t scaleGroupNum = kvLoraRank / DSA_GROUP_SIZE;
        [[maybe_unused]] const uint32_t scaleStride =
            ROUND_UP(scaleGroupNum * sizeof(float), BLOCK_SIZE);

        __gm__ int32_t *blkTbGm = blockTablesGm + blockTableStride * curBatch;
        if (denseRow) {
            // Identity template: a dense row's topk result is [0, pos] + dummies, so
            // slot i maps to token offsetInTopk + i; topkIndices is not read, and
            // blockSize % kTokensPerTask keeps the whole chunk in one physical block.
            uint32_t blk = blkTbGm[offsetInTopk / blockSize];
            uint32_t base = offsetInTopk % blockSize;
            for (int i = 0; i < cnt; i++) {
                physBlock[i] = blk;
                physInBlockOffset[i] = base + i;
            }
        } else {
            wait_flag(PIPE_S, PIPE_MTE2, eid);  // acquire `topkBuf`
            // the GM source is only 4B-aligned in general (topK * inOffset + offsetInTopk
            // is an int32 element offset); CopyGmToUbufAligned would pick the 32B-block
            // variant by size alone
            copy_gm_to_ubuf_align_b16(topkBuf, topkIndicesGm + topK * inOffset + offsetInTopk, 0, 1,
                                      cnt * sizeof(int32_t), 0, 0, 0, 0);
            set_flag(PIPE_MTE2, PIPE_S, eid);
            wait_flag(PIPE_MTE2, PIPE_S, eid);
            for (int i = 0; i < cnt; i++) {
                uint32_t tokPos = topkBuf[i];
                physBlock[i] = blkTbGm[tokPos / blockSize];  // DCache reduces duplicate reads
                physInBlockOffset[i] = tokPos % blockSize;
            }
            set_flag(PIPE_S, PIPE_MTE2, eid);
        }

        // Burst copy-in: consecutive ascending/descending indices in the same block
        // are fetched as one run in ascending order; a descending run lands reversed,
        // which is fine — consumers treat the gathered cache as a set. No UB -> UB copies.
        wait_flag(PIPE_MTE3, PIPE_MTE2, eid);  // acquire chunk buffers
        for (int i = 0, iBurst; i < cnt; i += iBurst) {
            uint32_t blk = physBlock[i], blkOffset = physInBlockOffset[i];
            int dir = 0;  // +1: ascending run, -1: descending run, 0: single index
            if (i + 1 < cnt && physBlock[i + 1] == blk) {
                if (physInBlockOffset[i + 1] == blkOffset + 1) {
                    dir = 1;
                } else if (physInBlockOffset[i + 1] + 1 == blkOffset) {
                    dir = -1;
                }
            }
            iBurst = 1;
            while (dir != 0 && i + iBurst < cnt && iBurst < burstCopyCnt &&
                   physBlock[i + iBurst] == blk &&
                   (int32_t)physInBlockOffset[i + iBurst] == (int32_t)blkOffset + dir * iBurst) {
                iBurst++;
            }
            // Source token range: [srcTok, srcTok + iBurst) of `blk`, ascending;
            // `blk` is a physical block id, so its GM pitch is the cache's dim-0 stride
            uint32_t srcTok = dir >= 0 ? blkOffset : blkOffset + 1 - iBurst;
            // C8 stages int8 K into inputBuf for the dequant below; other
            // dtypes stage straight into kBuf (+ i * kvLoraRank is an ELEMENT offset).
            if constexpr (kC8) {
                CopyGmToUbufAligned(reinterpret_cast<__ubuf__ uint8_t *>(inputBuf) + i * kvLoraRank,
                                    reinterpret_cast<__gm__ uint8_t *>(kCacheGm) +
                                        (uint64_t)blk * MAX(kCacheStride, blockSize * kvLoraRank) +
                                        (uint64_t)srcTok * kvLoraRank,
                                    iBurst * perKBytes);
                // Per-token scale rows: multi-line DMA of scaleGroupNum FP32,
                // from the physical cache slot the host quantizer wrote.
                uint64_t slot = (uint64_t)blk * blockSize + srcTok;
                copy_gm_to_ubuf_align_b32(inputBuf + kTokensPerTask * kvLoraRank + i * scaleStride,
                                          scaleCacheGm + slot * scaleGroupNum, 0, iBurst,
                                          scaleGroupNum * sizeof(float), 0, 0, 0, 0);
            } else {
                CopyGmToUbufAligned(kBuf + i * kvLoraRank,
                                    kCacheGm +
                                        (uint64_t)blk * MAX(kCacheStride, blockSize * kvLoraRank) +
                                        (uint64_t)srcTok * kvLoraRank,
                                    iBurst * perKBytes);
            }
#ifndef XLITE_GATHER_SPARSE_KV_CACHE_NOPE
            CopyGmToUbufAligned(peBuf + i * ropeHeadDim,
                                peCacheGm +
                                    (uint64_t)blk * MAX(peCacheStride, blockSize * ropeHeadDim) +
                                    (uint64_t)srcTok * ropeHeadDim,
                                iBurst * perPeBytes);
#endif
        }
        if constexpr (kC8) {
            // ---- C8 dequant: y = bf16(f32(int8(k)) * s) ----
            // 1. k: GM -> inputBuf [cnt, kvLoraRank] int8, rows contiguous
            // 2. s: GM -> inputBuf [cnt, scaleGroupNum] f32, appended after
            //    the k rows; s = group absmax / 127 per (token, 128-dim
            //    group), from the host quantizer
            // 3. inputBuf -> halfBuf [cnt, kvLoraRank] f16 -- exact lift
            //    (all s8 are f16-precise)
            // 4. halfBuf -> xBuf [cnt, kvLoraRank] f32; x *= s per (token,
            //    group) -- fp32 keeps s unrounded
            // 5. xBuf -> kBuf [cnt, kvLoraRank] bf16 -- the only lossy step
            // 6. the flag waits below fence inputBuf before the V-pipe
            //    reads and the scalar s loads
            set_flag(PIPE_MTE2, PIPE_V, eid);
            wait_flag(PIPE_MTE2, PIPE_V, eid);
            set_flag(PIPE_MTE2, PIPE_S, eid);
            wait_flag(PIPE_MTE2, PIPE_S, eid);

            // One call tiles the whole block (groups never straddle rows);
            // the repeat field is 8-bit (the assert bound).
            assert(cnt * scaleGroupNum <= VECTOR_MAX_REPEAT);
            vconv_s82f16(halfBuf, inputBuf, cnt * scaleGroupNum, 1, 1,
                         DSA_GROUP_SIZE * sizeof(half) / BLOCK_SIZE, DSA_GROUP_SIZE / BLOCK_SIZE);
            // Same-pipe RAW hazard: the V pipe overlaps a consumer's operand
            // reads with the producer's in-flight writes (microbench.h's
            // measured hazard), so each hand-off below needs pipe_barrier.
            pipe_barrier(PIPE_V);

            uint32_t repeats = cnt * kvLoraRank / VECTOR_MAX_NUM_OF_FP32;
            convert_input(xBuf, halfBuf, repeats);
            pipe_barrier(PIPE_V);

            // x[i][group] *= s: `scales` re-views token i's DMA'd scale row as
            // FP32; one vmuls spans the contiguous 128-element group segment.
            for (int i = 0; i < cnt; ++i) {
                auto scales = reinterpret_cast<__ubuf__ float *>(
                    inputBuf + kTokensPerTask * kvLoraRank + i * scaleStride);
                for (uint32_t group = 0; group < scaleGroupNum; ++group) {
                    float s = scales[group];
                    uint32_t valueOffset = i * kvLoraRank + group * DSA_GROUP_SIZE;
                    vmuls(xBuf + valueOffset, xBuf + valueOffset, s, 2, 1, 1, 8, 8);
                }
            }
            pipe_barrier(PIPE_V);

            convert_output(kBuf, xBuf, repeats);
            pipe_barrier(PIPE_V);

            // kBuf ready: hand the V writes over to the MTE3 copy-out below.
            set_flag(PIPE_V, PIPE_MTE3, eid);
            wait_flag(PIPE_V, PIPE_MTE3, eid);
        } else {
            set_flag(PIPE_MTE2, PIPE_MTE3, eid);
            wait_flag(PIPE_MTE2, PIPE_MTE3, eid);
        }

        // Burst copy-out (UB -> GM): the whole chunk as one contiguous burst.
        // wsRow stays int32: fused rowBase can be negative (tile-workspace
        // phase offset) -- uint32_t subtraction would overflow.
        int32_t wsRow = (int32_t)inOffset - rowBase;
        CopyUbufToGmAligned(kDenseGm + (uint64_t)(wsRow * topK + offsetInTopk) * kvLoraRank, kBuf,
                            cnt * outKBytes);
#ifndef XLITE_GATHER_SPARSE_KV_CACHE_NOPE
        CopyUbufToGmAligned(peDenseGm + (uint64_t)(wsRow * topK + offsetInTopk) * ropeHeadDim,
                            peBuf, cnt * perPeBytes);
#endif
        set_flag(PIPE_MTE3, PIPE_MTE2, eid);
    }

    // Rolling lens-window guard:
    // 1. reload the window from GM (GM -> UB, [batchStart, batchEnd)) when
    //    it does not cover b
    // 2. the `b < batchStart` arm must stay: TaskTilesInit leaves the
    //    window on the LAST segment while RunTileByIdx restarts at 0, so a
    //    multi-window LensAt(0) arrives with batchStart > 0; without the
    //    arm it reads windowUb[0 - batchStart] -- uint32 underflow,
    //    silent OOB UB read (`b >= batchEnd` never fires a reload)
    __aicore__ inline void EnsureLensWindow(uint32_t b)
    {
        // Fused guard: the lens window UB slots are softmax-region memory on
        // a fused core (the shell parameterizes lens per row instead).
        assert(!isFused);
        if (b >= batchEnd || b < batchStart) {
            batchStart = b;
            batchEnd = MIN(batchStart + maxBatchSize, batch);
            set_flag(PIPE_S, PIPE_MTE2, EVENT_ID4);
            wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID4);
            CopyGmToUbufAligned(queryStartLocUb, queryStartLocGm + batchStart,
                                (batchEnd - batchStart) * sizeof(int32_t));
            CopyGmToUbufAligned(queryLensUb, queryLensGm + batchStart,
                                (batchEnd - batchStart) * sizeof(int32_t));
            CopyGmToUbufAligned(cachedLensUb, cachedLensGm + batchStart,
                                (batchEnd - batchStart) * sizeof(int32_t));
            set_flag(PIPE_MTE2, PIPE_S, EVENT_ID4);
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID4);
        }
    }

    // The single lens accessor: the caller names the channel via its window
    // UB pointer; reloads the rolling window on a miss, then reads slot b.
    __aicore__ inline int32_t LensAt(uint32_t b, __ubuf__ int32_t *windowUb)
    {
        EnsureLensWindow(b);
        return windowUb[b - batchStart];
    }

    uint32_t topK = 0;
    uint32_t indexCnt = 0;
    uint32_t blockSize = 0;
    uint32_t blockTableStride = 0;
    uint32_t kCacheStride = 0;
    uint32_t peCacheStride = 0;
    uint32_t kvLoraRank = 0;
    uint32_t ropeHeadDim = 0;
    uint32_t compressRatio = 1;
    uint32_t batch = 0;
    // C8 sequential mode: null indices expand each batch's whole causal cache
    // into one output row (batch-expanded layout for mla_v2 densePerQuery=0).
    bool sequential = false;
    uint32_t burstCopyCnt = 1;
    __ubuf__ int32_t *queryStartLocUb = nullptr;
    __ubuf__ int32_t *queryLensUb = nullptr;
    __ubuf__ int32_t *cachedLensUb = nullptr;
    uint32_t maxBatchSize = 0;
    uint32_t batchStart = 0;
    uint32_t batchEnd = 0;  // end is exclusive
    // tile localization cursor (per-core ascending idx)
    uint32_t curBatchLoc = 0;
    int64_t tileCursor = 0;
    // drive mode: fused = EVENT_ID6/7 (2 slots); standalone = EVENT_ID0 (BUF_NUM)
    bool isFused = false;
    uint32_t curr = 0;
    __gm__ Dtype *kCacheGm = nullptr;
    __gm__ float *scaleCacheGm = nullptr;  // C8: per-token scale groups
#ifndef XLITE_GATHER_SPARSE_KV_CACHE_NOPE
    __gm__ OutDtype *peCacheGm = nullptr;
    __gm__ OutDtype *peDenseGm = nullptr;
#endif
    __gm__ int32_t *blockTablesGm = nullptr;
    __gm__ int32_t *topkIndicesGm = nullptr;
    __gm__ OutDtype *kDenseGm = nullptr;
    __gm__ int32_t *queryStartLocGm = nullptr;
    __gm__ int32_t *queryLensGm = nullptr;
    __gm__ int32_t *cachedLensGm = nullptr;
    __ubuf__ OutDtype *kBufs[GATHER_SPARSE_KV_CACHE_BUF_NUM] = {nullptr};
    __ubuf__ uint32_t *topks[GATHER_SPARSE_KV_CACHE_BUF_NUM] = {nullptr};
    __ubuf__ int8_t *inputBufs[GATHER_SPARSE_KV_CACHE_BUF_NUM] = {nullptr};
    __ubuf__ half *halfBufs[GATHER_SPARSE_KV_CACHE_BUF_NUM] = {nullptr};
    __ubuf__ float *xBufs[GATHER_SPARSE_KV_CACHE_BUF_NUM] = {nullptr};
#ifndef XLITE_GATHER_SPARSE_KV_CACHE_NOPE
    __ubuf__ OutDtype *peBufs[GATHER_SPARSE_KV_CACHE_BUF_NUM] = {nullptr};
#endif
};

// Thin template entry: the FUNC_DEFINE symbols below (whole-batch launch, hardware grid).
template <typename Dtype, typename OutDtype = Dtype>
__aicore__ __inline__ void gather_sparse_kv_cache(
    GM_ADDR kCache, GM_ADDR peCache, GM_ADDR blockTables, GM_ADDR topkIndices,
    GM_ADDR queryStartLoc, GM_ADDR queryLens, GM_ADDR cachedLens, GM_ADDR kDenseCache,
    GM_ADDR peDenseCache, uint32_t batch, uint32_t topK, uint32_t blockSize,
    uint32_t blockTableStride, uint32_t kvLoraRank, uint32_t ropeHeadDim, uint32_t kCacheStride = 0,
    uint32_t peCacheStride = 0, uint32_t compressRatio = 1,
    uint32_t burstCopySize = GM_UB_BURST_SIZE, GM_ADDR scaleCache = nullptr)
{
    GatherSparseKVCache<Dtype, OutDtype> op;
    op.Init(topK, blockSize, blockTableStride, kvLoraRank, ropeHeadDim, kCacheStride, peCacheStride,
            compressRatio, burstCopySize);
    op.Run(kCache, peCache, blockTables, topkIndices, queryStartLoc, queryLens, cachedLens,
           kDenseCache, peDenseCache, batch, scaleCache);
}

#define GATHER_SPARSE_KV_CACHE_FUNC_DEFINE(dtype)                                                 \
    extern "C" __global__ __aicore__ void gather_sparse_kv_cache_##dtype(                         \
        GM_ADDR kCache, GM_ADDR peCache, GM_ADDR blockTables, GM_ADDR topkIndices,                \
        GM_ADDR queryStartLoc, GM_ADDR queryLens, GM_ADDR cachedLens, GM_ADDR kDenseCache,        \
        GM_ADDR peDenseCache, uint32_t batch, uint32_t topK, uint32_t blockSize,                  \
        uint32_t blockTableStride, uint32_t kvLoraRank, uint32_t ropeHeadDim,                     \
        uint32_t kCacheStride, uint32_t peCacheStride, uint32_t compressRatio,                    \
        uint32_t burstCopySize)                                                                   \
    {                                                                                             \
        gather_sparse_kv_cache<dtype>(kCache, peCache, blockTables, topkIndices, queryStartLoc,   \
                                      queryLens, cachedLens, kDenseCache, peDenseCache, batch,    \
                                      topK, blockSize, blockTableStride, kvLoraRank, ropeHeadDim, \
                                      kCacheStride, peCacheStride, compressRatio, burstCopySize); \
    }
#define GATHER_SPARSE_KV_CACHE_NOPE_FUNC_DEFINE(dtype)                                            \
    extern "C" __global__ __aicore__ void gather_sparse_kv_cache_nope_##dtype(                    \
        GM_ADDR kCache, GM_ADDR peCache, GM_ADDR blockTables, GM_ADDR topkIndices,                \
        GM_ADDR queryStartLoc, GM_ADDR queryLens, GM_ADDR cachedLens, GM_ADDR kDenseCache,        \
        GM_ADDR peDenseCache, uint32_t batch, uint32_t topK, uint32_t blockSize,                  \
        uint32_t blockTableStride, uint32_t kvLoraRank, uint32_t ropeHeadDim,                     \
        uint32_t kCacheStride, uint32_t peCacheStride, uint32_t compressRatio,                    \
        uint32_t burstCopySize)                                                                   \
    {                                                                                             \
        gather_sparse_kv_cache<dtype>(kCache, peCache, blockTables, topkIndices, queryStartLoc,   \
                                      queryLens, cachedLens, kDenseCache, peDenseCache, batch,    \
                                      topK, blockSize, blockTableStride, kvLoraRank, ropeHeadDim, \
                                      kCacheStride, peCacheStride, compressRatio, burstCopySize); \
    }
#define GATHER_SPARSE_KV_AND_DEQUANT_FUNC_DEFINE(dtype)                                           \
    extern "C" __global__ __aicore__ void gather_sparse_kv_and_dequant_##dtype(                   \
        GM_ADDR cache, GM_ADDR peCache, GM_ADDR scaleCache, GM_ADDR blockTables, GM_ADDR indices, \
        GM_ADDR queryStartLoc, GM_ADDR queryLens, GM_ADDR cachedLens, GM_ADDR latent, GM_ADDR pe, \
        uint32_t batch, uint32_t outputLen, uint32_t blockSize, uint32_t blockTableStride,        \
        uint32_t latentDim, uint32_t ropeDim, uint32_t burstCopySize)                             \
    {                                                                                             \
        gather_sparse_kv_cache<dtype, bfloat16_t>(                                                \
            cache, peCache, blockTables, indices, queryStartLoc, queryLens, cachedLens, latent,   \
            pe, batch, outputLen, blockSize, blockTableStride, latentDim, ropeDim, 0, 0, 1,       \
            burstCopySize, scaleCache);                                                           \
    }
#else
#define GATHER_SPARSE_KV_CACHE_FUNC_DEFINE(dtype)                                          \
    extern "C" __global__ __aicore__ void gather_sparse_kv_cache_##dtype(                  \
        GM_ADDR kCache, GM_ADDR peCache, GM_ADDR blockTables, GM_ADDR topkIndices,         \
        GM_ADDR queryStartLoc, GM_ADDR queryLens, GM_ADDR cachedLens, GM_ADDR kDenseCache, \
        GM_ADDR peDenseCache, uint32_t batch, uint32_t topK, uint32_t blockSize,           \
        uint32_t blockTableStride, uint32_t kvLoraRank, uint32_t ropeHeadDim,              \
        uint32_t kCacheStride, uint32_t peCacheStride, uint32_t compressRatio,             \
        uint32_t burstCopySize)                                                            \
    {                                                                                      \
    }
#define GATHER_SPARSE_KV_CACHE_NOPE_FUNC_DEFINE(dtype)                                     \
    extern "C" __global__ __aicore__ void gather_sparse_kv_cache_nope_##dtype(             \
        GM_ADDR kCache, GM_ADDR peCache, GM_ADDR blockTables, GM_ADDR topkIndices,         \
        GM_ADDR queryStartLoc, GM_ADDR queryLens, GM_ADDR cachedLens, GM_ADDR kDenseCache, \
        GM_ADDR peDenseCache, uint32_t batch, uint32_t topK, uint32_t blockSize,           \
        uint32_t blockTableStride, uint32_t kvLoraRank, uint32_t ropeHeadDim,              \
        uint32_t kCacheStride, uint32_t peCacheStride, uint32_t compressRatio,             \
        uint32_t burstCopySize)                                                            \
    {                                                                                      \
    }
#define GATHER_SPARSE_KV_AND_DEQUANT_FUNC_DEFINE(dtype)                                           \
    extern "C" __global__ __aicore__ void gather_sparse_kv_and_dequant_##dtype(                   \
        GM_ADDR cache, GM_ADDR peCache, GM_ADDR scaleCache, GM_ADDR blockTables, GM_ADDR indices, \
        GM_ADDR queryStartLoc, GM_ADDR queryLens, GM_ADDR cachedLens, GM_ADDR latent, GM_ADDR pe, \
        uint32_t batch, uint32_t outputLen, uint32_t blockSize, uint32_t blockTableStride,        \
        uint32_t latentDim, uint32_t ropeDim, uint32_t burstCopySize)                             \
    {                                                                                             \
    }
#endif
