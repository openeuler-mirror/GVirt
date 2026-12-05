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
// C8 dequant group: every 128 int8 values share one FP32 scale group.
#define DSA_GROUP_SIZE 128

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
// Sparse (top-k) KV cache gather, split by setup stage: Init (shape-dependent UB
// layout, no GM data) / SetFlags / TaskTilesInit (GM binding + tile counting) /
// RunTileByIdx (one (query row, topK chunk) tile) / WaitFlags, with Run as the
// grid-stride standalone driver. Tiles are write-disjoint (distinct (query
// token, topk offset) ranges of the dense cache), so any core partition is
// output-equivalent; a tile with an exhausted candidate window (cnt <= 0) is
// empty and returns immediately.
//
// Dtype = paged-cache element type: bfloat16_t passthrough, or int8_t for
// SFA-C8 (FP32 kScaleCache dequant to bfloat16_t via OutDtype). The
// chunk-buffer handshake runs on EVENT_ID0+curr for every dtype (C8's shared
// in/out bank and the other dtypes' chunk buffers play the same role).
// Sequential mode (null topkIndices; the host rejects it for non-C8 dtypes)
// expands each batch's whole causal cache into one output row.
//
// ---- fused gather_mla_v2 shell contract ----
// The fused shell (gather_mla_v2.h) embeds this class with
// Init(..., isFused=true) and drives it per query row instead of walking the
// tile index space:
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
    // Intra-core EVENT_ID channels per mode, bitmask form for the fused
    // shell's no-overlap assert (gather_mla_v2.h): a colliding subOp fails
    // the build instead of hanging the device.
    static constexpr uint32_t StandaloneEventMask()
    {
        return (1u << EVENT_ID0) | (1u << EVENT_ID1) | (1u << EVENT_ID4);
    }
    static constexpr uint32_t FusedEventMask()
    {
        return (1u << EVENT_ID6) | (1u << EVENT_ID7);
    }

    // One fused pingpong slot's size per channel, single-sourced for the
    // shell's fused-UB layout (gather_mla_v2.h; same ROUND_UP the standalone
    // Init lays out per chunk buffer): kSlot/peSlot = ROUND_UP(cnt * dim *
    // sizeof(OutDtype), 32B), topkSlot = ROUND_UP(cnt * 4B, 32B).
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

    // Shape-dependent setup only: parameter binding, burst clamping and the UB
    // buffer layout. burstCopySize only confines the per-burst size (compile-time
    // optimum GM_UB_BURST_SIZE_TILING); the count derives from the input K bytes
    // per token. K and PE cover the same run; a burst never crosses a chunk loop
    // nor a cache block; burstCopyCnt == 1 degrades to token-by-token copy, even
    // for dense rows. isFused: see the fused shell contract above.
    __aicore__ inline void Init(uint32_t topK, uint32_t blockSize, uint32_t blockTableStride,
                                uint32_t kvLoraRank, uint32_t ropeHeadDim, uint32_t kCacheStride,
                                uint32_t peCacheStride, uint32_t compressRatio,
                                uint32_t burstCopySize, bool isFused = false)
    {
        SetAtomicNone();
        // Pin norm mode + full mask at entry: ConvertInput/ConvertOutput (called
        // by KCacheDequant) are shared kernel_macro.h helpers that emit bare
        // vector conversions reading the caller's mask state; a previous kernel
        // on this core may leave a count-mode/partial mask residue (mask state
        // never self-restores).
        set_mask_norm();
        set_vector_mask((uint64_t)-1, (uint64_t)-1);

        this->isInt8Cache = std::is_same<Dtype, int8_t>::value;
        this->tokensPerTask = isInt8Cache ? C8_CNT_ONE_LOOP : CNT_ONE_LOOP;
        this->isFused = isFused;
        this->topK = topK;
        this->blockSize = blockSize;
        this->blockTableStride = blockTableStride;
        this->kCacheStride = kCacheStride;
        this->peCacheStride = peCacheStride;
        this->kvLoraRank = kvLoraRank;
        this->ropeHeadDim = ropeHeadDim;
        this->compressRatio = compressRatio;
        this->indexCnt = DIV_ROUND_UP(topK, this->tokensPerTask);

        uint32_t perKBytes = kvLoraRank * sizeof(OutDtype);
        uint32_t kHeadBytes = perKBytes * this->tokensPerTask;
        uint32_t kHeadBytesPad = ROUND_UP(kHeadBytes, BLOCK_SIZE);
        [[maybe_unused]] uint32_t perPeBytes = ropeHeadDim * sizeof(OutDtype);
        [[maybe_unused]] uint32_t peHeadBytes = perPeBytes * this->tokensPerTask;
        [[maybe_unused]] uint32_t peHeadBytesPad = ROUND_UP(peHeadBytes, BLOCK_SIZE);

        uint32_t groupNum = kvLoraRank / DSA_GROUP_SIZE;
        this->splitScaleOffset = this->tokensPerTask * kvLoraRank;
        this->scaleStride = ROUND_UP(groupNum * sizeof(float), BLOCK_SIZE);
        uint32_t inputBufBytes =
            ROUND_UP(splitScaleOffset + this->tokensPerTask * scaleStride, VECTOR_REPEAT_BYTESIZE);

        uint32_t burstSize = MIN(MIN(burstCopySize, GM_UB_BURST_SIZE), GM_UB_BURST_SIZE_TILING);
        this->burstCopyCnt = CLAMP(burstSize / (kvLoraRank * sizeof(Dtype)), 1u,
                                   MIN(this->tokensPerTask, blockSize));

        // UB layout: `off` offsets accumulate from 0 (C8 groups 512B-aligned
        // first); the rotating buffers bind LocalTensor views via the 3-arg ctor.
        uint64_t off = 0;
        for (uint32_t b = 0; b < GATHER_SPARSE_KV_CACHE_BUF_NUM; b++) {
            if (isInt8Cache) {
                off = ROUND_UP(off, UB_BANKGROUP_ROW_SIZE);
                kInt8Bufs[b] =
                    LocalTensor<int8_t>(TPosition::VECCALC, (uint32_t)off, inputBufBytes);
                off += inputBufBytes;
                halfBufs[b] = LocalTensor<half>(TPosition::VECCALC, (uint32_t)off,
                                                this->tokensPerTask * kvLoraRank);
                off += this->tokensPerTask * kvLoraRank * sizeof(half);
                xBufs[b] = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off,
                                              this->tokensPerTask * kvLoraRank);
                off += this->tokensPerTask * kvLoraRank * sizeof(float);
            }
            kBufs[b] = LocalTensor<OutDtype>(TPosition::VECCALC, (uint32_t)off,
                                             kHeadBytesPad / sizeof(OutDtype));
            off += kHeadBytesPad;
#ifndef XLITE_GATHER_SPARSE_KV_CACHE_NOPE
            peBufs[b] = LocalTensor<OutDtype>(TPosition::VECCALC, (uint32_t)off,
                                              peHeadBytesPad / sizeof(OutDtype));
            off += peHeadBytesPad;
#endif
        }
        // Reserve one 32B block up front: the plain three-way split fills UB
        // exactly (off == UB_SIZE) for the glm5 double-channel layout, which
        // trips the debug assert below. Window sizes stay 32B-aligned, so an
        // unaligned-length window DMA still rounds up inside its own window --
        // the block is the margin that keeps the assert true for every shape.
        uint32_t windowBytes = ROUND_DOWN((UB_SIZE - off - BLOCK_SIZE) / 3u, BLOCK_SIZE);
        this->maxBatchSize = windowBytes / sizeof(int32_t);
        this->queryStartLocUb =
            LocalTensor<int32_t>(TPosition::VECCALC, (uint32_t)off, windowBytes / sizeof(int32_t));
        off += windowBytes;
        this->queryLensUb =
            LocalTensor<int32_t>(TPosition::VECCALC, (uint32_t)off, windowBytes / sizeof(int32_t));
        off += windowBytes;
        this->cachedLensUb =
            LocalTensor<int32_t>(TPosition::VECCALC, (uint32_t)off, windowBytes / sizeof(int32_t));
        off += windowBytes;
        // The reserve above guarantees headroom, so this is a pure invariant
        // (it also catches a (UB_SIZE - off) underflow blow-up). Pure
        // parameter checks run host-side (op.cpp).
        assert(off + BLOCK_SIZE <= UB_SIZE);
        if (isInt8Cache) {
            // C8: one KCacheDequant Cast call converts a whole chunk's int8
            // rows, but repeatTimes is a hardware uint8_t field (instruction
            // encoding) -- more than 255 repeats would silently truncate. The
            // full chunk is the worst case, so assert it here and issue a
            // single call.
            assert(this->tokensPerTask * (kvLoraRank / DSA_GROUP_SIZE) <= VECTOR_MAX_REPEAT);
        }
    }

    // Pre-arm the pipe flags; the final WaitFlags keeps the per-core set/wait
    // counts balanced. Channel set per the fused shell contract.
    __aicore__ inline void SetFlags()
    {
        if (this->isFused) {
            // EVENT_ID6/7 with 2 slots: topk staging (S sets, MTE2 waits) and
            // the chunk buffers (MTE3 sets, MTE2 waits). The standalone
            // EVENT_ID0 channels stay unused on a fused core -- its UB offset
            // 0 is MLAV2 softmax-region memory.
            for (uint32_t b = 0; b < 2u; b++) {
                SetFlag<HardEvent::S_MTE2>(EVENT_ID6 + b);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID6 + b);
            }
            return;
        }
        for (uint32_t b = 0; b < GATHER_SPARSE_KV_CACHE_BUF_NUM; b++) {
            // Both paths share this channel: C8 reuses the output bank until its
            // DMA completes, the other dtypes guard the chunk buffers.
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0 + b);
        }
    }

    // Bind the gather sources and count tiles (sum of queryLen * indexCnt per
    // batch, identical on every core). Sequential mode (null indices,
    // whole-cache expansion) counts one row per batch.
    __aicore__ inline int64_t TaskTilesInit(GM_ADDR kCache, GM_ADDR peCache, GM_ADDR blockTables,
                                            GM_ADDR topkIndices, GM_ADDR queryStartLoc,
                                            GM_ADDR queryLens, GM_ADDR cachedLens,
                                            GM_ADDR kDenseCache, GM_ADDR peDenseCache,
                                            uint32_t batch, GM_ADDR scaleCache = nullptr)
    {
        // Fused shell contract: bind the gather pointers ONLY (one GM set per
        // launch, called once by the shell's Init); no lens window here -- its
        // UB + EVENT_ID4 sit in MLAV2's softmax region on the fused core, and
        // the shell schedules rows itself (lens/batch args pass through
        // unused). Tile counting is the standalone driver's business.
        if (this->isFused) {
            kCacheGm.SetGlobalBuffer(reinterpret_cast<__gm__ Dtype *>(kCache));
            blockTablesGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(blockTables));
            topkIndicesGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(topkIndices));
            kDenseGm.SetGlobalBuffer(reinterpret_cast<__gm__ OutDtype *>(kDenseCache));
            scaleCacheGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(scaleCache));
#ifndef XLITE_GATHER_SPARSE_KV_CACHE_NOPE
            peCacheGm.SetGlobalBuffer(reinterpret_cast<__gm__ OutDtype *>(peCache));
            peDenseGm.SetGlobalBuffer(reinterpret_cast<__gm__ OutDtype *>(peDenseCache));
#endif
            return 0;
        }
        kCacheGm.SetGlobalBuffer(reinterpret_cast<__gm__ Dtype *>(kCache));
        blockTablesGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(blockTables));
        // topkIndices holds the kernel's uint32_t token positions; the uint32
        // binding pairs with the uint32 reads below (int32 at GM level, same
        // bytes). Null base for sequential (C8-only): bound but never
        // dereferenced.
        topkIndicesGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(topkIndices));
        kDenseGm.SetGlobalBuffer(reinterpret_cast<__gm__ OutDtype *>(kDenseCache));
        // null base for the non-C8 instantiations: bound but never dereferenced
        // (every use sits under the int8_t branch).
        scaleCacheGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(scaleCache));
        queryStartLocGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(queryStartLoc));
        queryLensGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(queryLens));
        cachedLensGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(cachedLens));
#ifndef XLITE_GATHER_SPARSE_KV_CACHE_NOPE
        peCacheGm.SetGlobalBuffer(reinterpret_cast<__gm__ OutDtype *>(peCache));
        peDenseGm.SetGlobalBuffer(reinterpret_cast<__gm__ OutDtype *>(peDenseCache));
#endif
        this->batch = batch;
        this->sequential = topkIndices == nullptr;

        // Sequential: one row per batch, so the per-batch sum is an arithmetic
        // progression -- skip the lens-window walk entirely.
        int64_t tiles = 0;
        if (sequential) {
            tiles = (int64_t)batch * indexCnt;
        } else {
            for (uint32_t curBatch = 0; curBatch < batch; curBatch++) {
                PrefetchLensWindow(curBatch);
                // R3 experiment: this UB read stays on GetValue -- msprof
                // showed gather avg +26% with only the GM side reverted, so
                // the UB raw-deref form is held back here.
                uint32_t rows = (uint32_t)queryLensUb.GetValue(curBatch - batchStart);
                tiles += (int64_t)rows * indexCnt;
            }
        }
        curBatchLoc = 0;
        tileCursor = 0;
        return tiles;
    }

    // Run one (query row, topK chunk) tile: prepare, gather. Empty tiles
    // (exhausted candidate window) return immediately.
    // Fused guard: standalone tile indexing + the lens window (EVENT_ID4)
    // belong to the standalone kernel; on a fused core both sit inside MLAV2's
    // softmax UB region -- the shell drives RunRow instead.
    // TODO: Recheck C8 scheduling performance and token grouping after tail skipping.
    __aicore__ inline void RunTileByIdx(int64_t idx)
    {
        assert(!isFused);
        uint32_t curBatch;
        uint32_t offsetInQuery;
        uint32_t offsetInTopk;
        int32_t queryStart;
        bool denseRow;
        int32_t cnt;
        if (!PrepareTile(idx, curBatch, offsetInQuery, offsetInTopk, queryStart, denseRow, cnt)) {
            return;
        }
        RunChunk(curBatch, offsetInQuery, offsetInTopk, cnt, denseRow, queryStart);
        curr = (curr + 1) % GATHER_SPARSE_KV_CACHE_BUF_NUM;
    }

    // Drain the flags armed by SetFlags.
    __aicore__ inline void WaitFlags()
    {
        if (this->isFused) {
            for (uint32_t b = 0; b < 2u; b++) {
                WaitFlag<HardEvent::S_MTE2>(EVENT_ID6 + b);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID6 + b);
            }
            return;
        }
        for (uint32_t b = 0; b < GATHER_SPARSE_KV_CACHE_BUF_NUM; b++) {
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0 + b);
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
        for (int64_t idx = GetBlockIdx(); idx < tiles; idx += GetBlockNum()) {
            RunTileByIdx(idx);
        }
        WaitFlags();
    }

    // ---- fused gather_mla_v2 path (per-row, shell-driven) ----

    // Gather exactly one query row for the fused shell (gather_mla_v2.h): the
    // row's topK chunks split across the two AIV sub-cores by chunk parity,
    // the slot buffers (k/pe/topk) come from MLAV2's fused UB layout and the
    // event channels run on EVENT_ID6+slot (2 rotating slots). Differs from
    // the standalone tile path: topk indices stage through the shell's UB
    // slot (4B-aligned GM source; see RunChunkRow) and the output row lands
    // at the tile-workspace phase offset `rowBase` (MlaTileWsRowBase, can be
    // negative relative to the dense row index -- kept int32 downstream).
    // C8 is not wired into the fused shell (gather_mla_v2 is BF16 today).
    __aicore__ inline void RunRow(uint32_t curBatch, uint32_t offsetInQuery, int32_t queryStart,
                                  int32_t cachedLen, int32_t rowBase, __ubuf__ OutDtype *kBuf,
                                  __ubuf__ OutDtype *peBuf, __ubuf__ uint32_t *topkBuf,
                                  uint32_t slot)
    {
        assert(!isInt8Cache);  // fused shell is BF16-only today
        uint32_t subIdx = get_subblockid();
        for (uint32_t sub = 0; sub < indexCnt; sub++) {
            if (sub % 2 != subIdx) {
                continue;
            }
            uint32_t offsetInTopk = sub * this->tokensPerTask;
            int32_t numCandidates =
                (cachedLen + (int32_t)offsetInQuery + 1) / (int32_t)compressRatio;
            bool denseRow = numCandidates <= (int32_t)topK;
            int32_t cnt = MIN((int32_t)this->tokensPerTask,
                              MIN(numCandidates, (int32_t)topK) - (int32_t)offsetInTopk);
            if (cnt <= 0) {
                continue;
            }
            RunChunkRow(curBatch, offsetInQuery, offsetInTopk, cnt, denseRow, queryStart, rowBase,
                        kBuf, peBuf, topkBuf, EVENT_ID6 + slot);
        }
    }

private:
    // Prepare one tile for RunChunk: localize linear idx to (batch, chunk
    // offsets) then size the chunk from the prefetched lens window. Sequential
    // rows expand the whole causal cache; otherwise the candidate window is
    // [0, cachedLen + offsetInQuery] and dense rows (window <= topK) map
    // identity without reading topkIndices. The per-core idx ascends, so the
    // non-sequential walk advances a monotone cursor and never rescans
    // (sequential is one row per batch by direct division); the counting in
    // TaskTilesInit must match this walk. Returns false for tiles the walk
    // passes over or with an exhausted candidate window (cnt <= 0) -- nothing
    // to gather.
    __aicore__ inline bool PrepareTile(int64_t idx, uint32_t &curBatch, uint32_t &offsetInQuery,
                                       uint32_t &offsetInTopk, int32_t &queryStart, bool &denseRow,
                                       int32_t &cnt)
    {
        if (sequential) {
            curBatchLoc = (uint32_t)((uint64_t)idx / indexCnt);
            tileCursor = (int64_t)curBatchLoc * indexCnt;
        } else {
            while (curBatchLoc < batch) {
                PrefetchLensWindow(curBatchLoc);
                // R3 experiment: this UB read stays on GetValue (the MTE2_S
                // pair inside PrefetchLensWindow keeps the ordering) -- msprof
                // showed gather avg +26% with only the GM side reverted.
                int64_t rowTiles =
                    (int64_t)queryLensUb.GetValue(curBatchLoc - batchStart) * indexCnt;
                if (idx < tileCursor + rowTiles) {
                    break;
                }
                tileCursor += rowTiles;
                curBatchLoc++;
            }
            if (curBatchLoc >= batch) {
                return false;
            }
        }
        curBatch = curBatchLoc;
        offsetInQuery = (uint64_t)(idx - tileCursor) / indexCnt;
        offsetInTopk = (uint64_t)((idx - tileCursor) % indexCnt) * this->tokensPerTask;
        PrefetchLensWindow(curBatch);
        // R3 experiment: the batch-window UB reads stay on GetValue (the
        // MTE2_S pair inside PrefetchLensWindow keeps the ordering) -- msprof
        // showed gather avg +26% with only the GM side reverted, so the UB
        // raw-deref form is held back here.
        int32_t qStart = queryStartLocUb.GetValue(curBatch - batchStart);
        int32_t cachedLen = cachedLensUb.GetValue(curBatch - batchStart);
        // +1: the current query token's own KV is a candidate (causal
        // self-attention), matching the indexer's per-query range
        // MapPosToKv(cachedLen + offsetInQuery) + 1.
        int32_t candidates =
            sequential
                ? (cachedLen + queryLensUb.GetValue(curBatch - batchStart)) / (int32_t)compressRatio
                : (cachedLen + (int32_t)offsetInQuery + 1) / (int32_t)compressRatio;
        queryStart = qStart;
        denseRow = sequential || candidates <= (int32_t)topK;
        cnt = MIN((int32_t)this->tokensPerTask,
                  MIN(candidates, (int32_t)topK) - (int32_t)offsetInTopk);
        return cnt > 0;
    }

    // C8 dequant on the V pipe: int8 rows (+ trailing FP32 scale rows) ->
    // OutDtype, group-wise by DSA_GROUP_SIZE with one scale per group.
    __aicore__ inline void KCacheDequant(const LocalTensor<OutDtype> &dst,
                                         const LocalTensor<int8_t> &input,
                                         const LocalTensor<half> &halfValues,
                                         const LocalTensor<float> &x, int32_t count,
                                         uint32_t kvLoraRank, uint32_t scaleOffset)
    {
        constexpr uint32_t groupSize = DSA_GROUP_SIZE;
        uint32_t groupNum = kvLoraRank / groupSize;

        // One contiguous pass over the whole count x kvLoraRank region: each
        // repeat step converts one DSA_GROUP_SIZE (128) slice with uniform
        // repeat strides (no row pitch), so a single Level-0 Cast under a full
        // mask covers the chunk -- Init asserts count * groupNum fits one
        // call's uint8_t repeatTimes. isSetMask=false reads the Init-pinned full
        // window: this Cast is the kernel's only mask-register reader after the
        // entry pin (isSetMask=false never writes the register; the Muls group
        // below and all copies are false/non-vector).
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        Cast<half, int8_t, false>(
            halfValues, input, RoundMode::CAST_NONE, fullMask, (uint8_t)(count * groupNum),
            UnaryRepeatParams{1, 1, (uint8_t)(groupSize * sizeof(half) / BLOCK_SIZE),
                              (uint8_t)(groupSize / (BLOCK_SIZE / sizeof(int8_t)))});
        PipeBarrier<PIPE_V>();
        uint32_t repeats = count * kvLoraRank / VECTOR_MAX_NUM_OF_FP32;
        ConvertInput(x, halfValues, repeats);
        PipeBarrier<PIPE_V>();
        for (int i = 0; i < count; ++i) {
            // Scale rows live at byte offset scaleOffset + i * scaleStride inside
            // the int8 input buffer; rebind the row as float.
            LocalTensor<float> scalesUb =
                input[(uint32_t)(i * ROUND_UP(groupNum * sizeof(float), BLOCK_SIZE)) + scaleOffset]
                    .ReinterpretCast<float>();
            for (uint32_t group = 0; group < groupNum; ++group) {
                // R3 experiment: this scale read stays on GetValue -- same
                // gather-family holdback (msprof showed gather avg +26% with
                // only the GM side reverted).
                float s = scalesUb.GetValue(group);
                uint32_t valueOffset = i * kvLoraRank + group * groupSize;
                // One group is 128 contiguous fp32 lanes (2 full repeats); the
                // legacy vmuls ran repeat=2 with strides 1/1/8/8, and
                // isSetMask=false reads the Init-pinned full mask instead of
                // re-emitting the count-mode mask dance per group.
                Muls<float, false>(x[valueOffset], x[valueOffset], s, fullMask,
                                   (uint8_t)(groupSize / VECTOR_MAX_NUM_OF_FP32),
                                   UnaryRepeatParams(1, 1, 8, 8));
            }
        }
        PipeBarrier<PIPE_V>();
        ConvertOutput(dst, x, repeats);
    }

    // One burst's three MTE2 copy-ins: K rows, PE rows and (C8) the token's
    // scale rows. `blk`/`srcTok` locate the run in GM; `i` indexes the chunk
    // slot the run lands in.
    __aicore__ inline void BurstCopyIn(const LocalTensor<Dtype> &kInput, uint32_t i,
                                       uint32_t iBurst, uint32_t blk, uint32_t srcTok,
                                       uint32_t perKBytes, uint32_t perPeBytes, uint32_t groupNum)
    {
        CopyGmToUbufAligned(
            kInput[i * kvLoraRank],
            kCacheGm[(uint64_t)blk * MAX(kCacheStride, (uint64_t)blockSize * kvLoraRank) +
                     (uint64_t)srcTok * kvLoraRank],
            iBurst * perKBytes);
#ifndef XLITE_GATHER_SPARSE_KV_CACHE_NOPE
        CopyGmToUbufAligned(
            peBufs[curr][i * ropeHeadDim],
            peCacheGm[(uint64_t)blk * MAX(peCacheStride, (uint64_t)blockSize * ropeHeadDim) +
                      (uint64_t)srcTok * ropeHeadDim],
            iBurst * perPeBytes);
#endif
        if (isInt8Cache) {
            uint64_t slot = (uint64_t)blk * blockSize + srcTok;
            // Per-token scale rows as one multi-burst copy: blockCount = iBurst
            // bursts of groupNum * 4B each, strides 0 -- every burst lands in
            // its own 32B UB slot at i * scaleStride, the pitch KCacheDequant
            // reads back (GM rows are groupNum-float packed; the shared helper
            // cannot express a multi-burst copy).
            DataCopyPad(kInt8Bufs[curr][(uint32_t)(splitScaleOffset + i * scaleStride)]
                            .ReinterpretCast<float>(),
                        scaleCacheGm[slot * groupNum],
                        DataCopyExtParams((uint16_t)iBurst, groupNum * sizeof(float), 0, 0, 0),
                        DataCopyPadExtParams<float>());
        }
    }

    // Gather one topK chunk of one query row: resolve source tokens (dense rows
    // map identity, sparse rows read topkIndices), burst-merge in-block runs,
    // dequantize on the V pipe in between (C8), copy the chunk out.
    __aicore__ inline void RunChunk(uint32_t curBatch, uint32_t offsetInQuery,
                                    uint32_t offsetInTopk, int32_t cnt, bool denseRow,
                                    int32_t queryStart)
    {
        uint32_t inOffset = sequential ? curBatch : queryStart + offsetInQuery;
        uint64_t outputOffset = (uint64_t)inOffset * topK + offsetInTopk;
        // Channel widths: on C8 the K source rows are int8 (Dtype) while the K
        // output is OutDtype.
        const uint32_t perKBytes = kvLoraRank * sizeof(Dtype);
        const uint32_t outKBytes = kvLoraRank * sizeof(OutDtype);
        const uint32_t perPeBytes = ropeHeadDim * sizeof(OutDtype);
        uint32_t groupNum = kvLoraRank / DSA_GROUP_SIZE;

        ResolveSourceTokens(curBatch, offsetInTopk, outputOffset, cnt, denseRow);

        // Unified slot acquire: C8's shared in/out bank and the other dtypes'
        // chunk buffers play the same role here.
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0 + curr);

        LocalTensor<Dtype> kInput;
        // Compile-time per-Dtype selection: the dead arm's tensor type would
        // not otherwise instantiate (int8 staging vs OutDtype chunk buffer).
        if constexpr (std::is_same<Dtype, int8_t>::value) {
            kInput = kInt8Bufs[curr];
        } else {
            kInput = kBufs[curr];
        }

        // Burst copy-in: runs are fetched in ascending order; a descending run
        // lands reversed, which is fine — consumers treat the gathered cache as
        // a set. No UB -> UB copies.
        for (int i = 0, iBurst; i < cnt; i += iBurst) {
            uint32_t srcTok;
            iBurst = DetectSequantialBurst(i, cnt, srcTok);
            BurstCopyIn(kInput, (uint32_t)i, iBurst, physBlock[i], srcTok, perKBytes, perPeBytes,
                        groupNum);
        }
        if (isInt8Cache) {
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);
            // This scalar wait orders KCacheDequant's scalar scale-row reads
            // (rebound from the int8 input buffer) after the MTE2 copy-ins;
            // the vector side is fenced by MTE2_V above.
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0 + curr);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0 + curr);
            KCacheDequant(kBufs[curr], kInt8Bufs[curr], halfBufs[curr], xBufs[curr], cnt,
                          kvLoraRank, splitScaleOffset);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0 + curr);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0 + curr);
        } else {
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0 + curr);
            WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0 + curr);
        }

        // Burst copy-out (UB -> GM): the whole chunk as one contiguous burst
        CopyUbufToGmAligned(kDenseGm[outputOffset * kvLoraRank], kBufs[curr], cnt * outKBytes);
#ifndef XLITE_GATHER_SPARSE_KV_CACHE_NOPE
        CopyUbufToGmAligned(peDenseGm[outputOffset * ropeHeadDim], peBufs[curr], cnt * perPeBytes);
#endif

        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0 + curr);
    }

    // Resolve the chunk's source tokens into the per-chunk maps (dense rows
    // take the identity-template arm; sparse rows read topkIndices from GM).
    __aicore__ inline void ResolveSourceTokens(uint32_t curBatch, uint32_t offsetInTopk,
                                               uint64_t outputOffset, int32_t cnt, bool denseRow)
    {
        // Address computation (scalar core)
        GlobalTensor<int32_t> blkTbGm = blockTablesGm[(uint64_t)(blockTableStride * curBatch)];
        if (denseRow) {
            // Identity template: a dense row's topk result is [0, pos] + dummies, so
            // slot i maps to token offsetInTopk + i and topkIndices is not read.
            // blockSize % tokensPerTask is host-checked per dtype (C8 uses
            // C8_CNT_ONE_LOOP, the rest CNT_ONE_LOOP), which keeps a whole dense
            // chunk inside one physical block.
            for (int i = 0; i < cnt; i++) {
                physBlock[i] = blkTbGm.GetValue(offsetInTopk / blockSize);
                physInBlockOffset[i] = offsetInTopk % blockSize + i;
            }
        } else {
            // GM direct scalar reads of the topk indices, same access pattern as
            // blkTbGm below (DCache absorbs the reuse); no UB staging.
            for (int i = 0; i < cnt; i++) {
                uint32_t tokPos = topkIndicesGm.GetValue(outputOffset + i);
                physBlock[i] =
                    blkTbGm.GetValue(tokPos / blockSize);  // DCache reduces duplicate reads
                physInBlockOffset[i] = tokPos % blockSize;
            }
        }
    }

    // ---- fused per-row chunk (RunRow's worker; see the fused shell contract) ----
    // The standalone RunChunk's row-oriented twin for the fused shell: the
    // slot buffers, event channel and tile-workspace row offset arrive as
    // parameters (the shell owns the rotation), and the row's topk indices
    // stage through the shell's UB slot -- the GM source is only 4B-aligned
    // in general (topK * inOffset + offsetInTopk is an int32 element offset),
    // so the 32B-block primitive the size alone would allow cannot be used
    // (b16 granularity tolerates it). Buffer pointers stay raw __ubuf__/__gm__
    // (they alias MLAV2's fused UB layout, which has no LocalTensor view) and
    // the copies go through the byte-granular primitives directly. C8 is not
    // wired into the fused shell.
    __aicore__ inline void RunChunkRow(uint32_t curBatch, uint32_t offsetInQuery,
                                       uint32_t offsetInTopk, int32_t cnt, bool denseRow,
                                       int32_t queryStart, int32_t rowBase, __ubuf__ OutDtype *kBuf,
                                       __ubuf__ OutDtype *peBuf, __ubuf__ uint32_t *topkBuf,
                                       uint32_t eid)
    {
        uint32_t inOffset = queryStart + offsetInQuery;
        const uint32_t perKBytes = kvLoraRank * sizeof(Dtype);
        const uint32_t outKBytes = kvLoraRank * sizeof(OutDtype);
        const uint32_t perPeBytes = ropeHeadDim * sizeof(OutDtype);

        GlobalTensor<int32_t> blkTbGm = blockTablesGm[(uint64_t)(blockTableStride * curBatch)];
        if (denseRow) {
            // Identity template (ResolveSourceTokens semantics): a dense row's
            // topk result is [0, pos] + dummies, so slot i maps to token
            // offsetInTopk + i; topkIndices is not read, and
            // blockSize % tokensPerTask keeps the whole chunk in one block.
            uint32_t blk = blkTbGm.GetValue(offsetInTopk / blockSize);
            uint32_t base = offsetInTopk % blockSize;
            for (int i = 0; i < cnt; i++) {
                physBlock[i] = blk;
                physInBlockOffset[i] = base + i;
            }
        } else {
            WaitFlag<HardEvent::S_MTE2>(eid);  // acquire `topkBuf`
            copy_gm_to_ubuf_align_b16(topkBuf,
                                      (__gm__ int32_t *)topkIndicesGm.GetPhyAddr() +
                                          (uint64_t)inOffset * topK + offsetInTopk,
                                      0, 1, cnt * sizeof(int32_t), 0, 0, 0, 0);
            SetFlag<HardEvent::MTE2_S>(eid);
            WaitFlag<HardEvent::MTE2_S>(eid);
            for (int i = 0; i < cnt; i++) {
                uint32_t tokPos = topkBuf[i];
                physBlock[i] = blkTbGm.GetValue(tokPos / blockSize);
                physInBlockOffset[i] = tokPos % blockSize;
            }
            SetFlag<HardEvent::S_MTE2>(eid);  // release `topkBuf`
        }

        // Burst copy-in: runs are fetched in ascending order; a descending run
        // lands reversed (set semantics, same as the standalone path).
        WaitFlag<HardEvent::MTE3_MTE2>(eid);  // acquire chunk buffers
        for (int i = 0, iBurst; i < cnt; i += iBurst) {
            iBurst = 1;
            uint32_t blk = physBlock[i], blkOffset = physInBlockOffset[i];
            int dir = 0;  // +1: ascending run, -1: descending run, 0: single index
            if (i + 1 < cnt && physBlock[i + 1] == blk) {
                if (physInBlockOffset[i + 1] == blkOffset + 1) {
                    dir = 1;
                } else if (physInBlockOffset[i + 1] + 1 == blkOffset) {
                    dir = -1;
                }
            }
            while (dir != 0 && i + iBurst < cnt && iBurst < burstCopyCnt &&
                   physBlock[i + iBurst] == blk &&
                   (int32_t)physInBlockOffset[i + iBurst] == (int32_t)blkOffset + dir * iBurst) {
                iBurst++;
            }
            uint32_t srcTok = dir >= 0 ? blkOffset : blkOffset + 1 - iBurst;
            copy_gm_to_ubuf(
                kBuf + i * kvLoraRank,
                (__gm__ Dtype *)kCacheGm.GetPhyAddr() +
                    (uint64_t)blk * MAX(kCacheStride, (uint64_t)blockSize * kvLoraRank) +
                    (uint64_t)srcTok * kvLoraRank,
                0, 1, iBurst * perKBytes / BLOCK_SIZE, 0, 0);
#ifndef XLITE_GATHER_SPARSE_KV_CACHE_NOPE
            copy_gm_to_ubuf(
                peBuf + i * ropeHeadDim,
                (__gm__ OutDtype *)peCacheGm.GetPhyAddr() +
                    (uint64_t)blk * MAX(peCacheStride, (uint64_t)blockSize * ropeHeadDim) +
                    (uint64_t)srcTok * ropeHeadDim,
                0, 1, iBurst * perPeBytes / BLOCK_SIZE, 0, 0);
#endif
        }
        SetFlag<HardEvent::MTE2_MTE3>(eid);
        WaitFlag<HardEvent::MTE2_MTE3>(eid);

        // Burst copy-out (UB -> GM): the whole chunk as one contiguous burst.
        // wsRow stays int32: rowBase can be negative (tile-workspace phase
        // offset) -- uint32_t subtraction would overflow.
        int32_t wsRow = (int32_t)inOffset - rowBase;
        copy_ubuf_to_gm((__gm__ OutDtype *)kDenseGm.GetPhyAddr() +
                            (uint64_t)(wsRow * (int32_t)topK + (int32_t)offsetInTopk) * kvLoraRank,
                        kBuf, 0, 1, cnt * outKBytes / BLOCK_SIZE, 0, 0);
#ifndef XLITE_GATHER_SPARSE_KV_CACHE_NOPE
        copy_ubuf_to_gm((__gm__ OutDtype *)peDenseGm.GetPhyAddr() +
                            (uint64_t)(wsRow * (int32_t)topK + (int32_t)offsetInTopk) * ropeHeadDim,
                        peBuf, 0, 1, cnt * perPeBytes / BLOCK_SIZE, 0, 0);
#endif
        SetFlag<HardEvent::MTE3_MTE2>(eid);
    }

    // One-burst run detection over the per-chunk source-token maps: ±1 adjacency
    // binary-detects an ascending/descending run, capped at burstCopyCnt; a
    // descending run is fetched ascending and lands reversed (set semantics).
    __aicore__ inline uint32_t DetectSequantialBurst(int i, int cnt, uint32_t &srcTok)
    {
        uint32_t iBurst = 1;
        uint32_t blk = physBlock[i], blkOffset = physInBlockOffset[i];
        int dir = 0;  // +1: ascending run, -1: descending run, 0: single index
        if (i + 1 < cnt && physBlock[i + 1] == blk) {
            if (physInBlockOffset[i + 1] == blkOffset + 1) {
                dir = 1;
            } else if (physInBlockOffset[i + 1] + 1 == blkOffset) {
                dir = -1;
            }
        }
        while (dir != 0 && i + iBurst < cnt && iBurst < burstCopyCnt &&
               physBlock[i + iBurst] == blk &&
               (int32_t)physInBlockOffset[i + iBurst] == (int32_t)blkOffset + dir * iBurst) {
            iBurst++;
        }
        // Source token range: [srcTok, srcTok + iBurst) of `blk`, ascending;
        // `blk` is a physical block id, so its GM pitch is the cache's dim-0 stride
        srcTok = dir >= 0 ? blkOffset : blkOffset + 1 - iBurst;
        return iBurst;
    }

    // Prefetch the rolling lens window: reload [batchStart, batchEnd) from GM
    // when it does not cover b. The `b < batchStart` arm must stay:
    // TaskTilesInit leaves the window on the LAST segment while RunTileByIdx
    // restarts at 0, so the first reload of RunTileByIdx can arrive at batch 0
    // with batchStart > 0; without the arm it reads windowUb[0 - batchStart] --
    // uint32 underflow, silent OOB UB read (`b >= batchEnd` never fires a
    // reload).
    __aicore__ inline void PrefetchLensWindow(uint32_t b)
    {
        if (b >= batchEnd || b < batchStart) {
            batchStart = b;
            batchEnd = MIN(batchStart + maxBatchSize, batch);
            uint32_t windowLen = batchEnd - batchStart;
            SetFlag<HardEvent::S_MTE2>(EVENT_ID4);
            WaitFlag<HardEvent::S_MTE2>(EVENT_ID4);
            CopyGmToUbufAligned(queryStartLocUb, queryStartLocGm[batchStart],
                                windowLen * sizeof(int32_t));
            CopyGmToUbufAligned(queryLensUb, queryLensGm[batchStart], windowLen * sizeof(int32_t));
            CopyGmToUbufAligned(cachedLensUb, cachedLensGm[batchStart],
                                windowLen * sizeof(int32_t));
            SetFlag<HardEvent::MTE2_S>(EVENT_ID4);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID4);
        }
    }

    uint32_t topK = 0;
    bool isInt8Cache = false;
    uint32_t tokensPerTask = 0;  // C8_CNT_ONE_LOOP for int8 caches, else CNT_ONE_LOOP
    uint32_t indexCnt = 0;
    uint32_t blockSize = 0;
    uint32_t blockTableStride = 0;
    uint32_t kCacheStride = 0;
    uint32_t peCacheStride = 0;
    uint32_t kvLoraRank = 0;
    uint32_t ropeHeadDim = 0;
    uint32_t compressRatio = 1;
    uint32_t batch = 0;
    // Sequential mode: null indices expand each batch's whole causal cache
    // into one output row (host enforces the C8-only support).
    bool sequential = false;
    uint32_t burstCopyCnt = 1;
    uint32_t splitScaleOffset = 0;  // C8: int8 rows end, scale rows begin
    uint32_t scaleStride = 0;       // C8: per-token scale row pitch
    uint32_t maxBatchSize = 0;
    uint32_t batchStart = 0;
    uint32_t batchEnd = 0;  // end is exclusive
    // tile localization cursor (per-core ascending idx)
    uint32_t curBatchLoc = 0;
    int64_t tileCursor = 0;
    // drive mode: fused = EVENT_ID6/7 (2 shell-rotated slots); standalone =
    // EVENT_ID0 (BUF_NUM chunk buffers). See the fused shell contract above.
    bool isFused = false;
    // chunk buffer rotation (standalone BUF_NUM ping-pong)
    uint32_t curr = 0;
    GlobalTensor<Dtype> kCacheGm;
    GlobalTensor<float> scaleCacheGm;  // C8: per-token scale groups
    GlobalTensor<int32_t> blockTablesGm;
    GlobalTensor<uint32_t> topkIndicesGm;
    GlobalTensor<OutDtype> kDenseGm;
    GlobalTensor<int32_t> queryStartLocGm;
    GlobalTensor<int32_t> queryLensGm;
    GlobalTensor<int32_t> cachedLensGm;
#ifndef XLITE_GATHER_SPARSE_KV_CACHE_NOPE
    GlobalTensor<OutDtype> peCacheGm;
    GlobalTensor<OutDtype> peDenseGm;
#endif
    LocalTensor<int32_t> queryStartLocUb;
    LocalTensor<int32_t> queryLensUb;
    LocalTensor<int32_t> cachedLensUb;
    LocalTensor<OutDtype> kBufs[GATHER_SPARSE_KV_CACHE_BUF_NUM];
    LocalTensor<int8_t> kInt8Bufs[GATHER_SPARSE_KV_CACHE_BUF_NUM];
    LocalTensor<half> halfBufs[GATHER_SPARSE_KV_CACHE_BUF_NUM];
    LocalTensor<float> xBufs[GATHER_SPARSE_KV_CACHE_BUF_NUM];
#ifndef XLITE_GATHER_SPARSE_KV_CACHE_NOPE
    LocalTensor<OutDtype> peBufs[GATHER_SPARSE_KV_CACHE_BUF_NUM];
#endif
    uint32_t physBlock[CNT_ONE_LOOP];  // per-chunk source-token maps, scalar-core scratch
    uint32_t physInBlockOffset[CNT_ONE_LOOP];
};

// Thin template entry for the FUNC_DEFINE symbols below (whole-batch launch,
// hardware grid).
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
