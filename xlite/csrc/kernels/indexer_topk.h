/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 */
#include "kernel_operator.h"
#include "kernel_macro.h"
#include "kernel_param.h"
#include "debug.h"

#pragma once
#define INDEXER_KV_TILE_LEN 4096
#define AIV_TO_AIC 2u  // should be 2 for `KERNEL_TYPE_MIX_AIC_1_2`

static_assert(INDEXER_KV_TILE_LEN <= MAX_INDEXER_KV_TILE_LEN,
              "INDEXER_KV_TILE_LEN must not exceed MAX_INDEXER_KV_TILE_LEN");
static_assert(INDEXER_KV_TILE_LEN > MAX_TOPK_NUM, "KV tile must stay wider than MAX_TOPK_NUM");

// WeightDtype is shared by head weights and converted QK values.
template <typename Dtype, typename MatDtype, typename WeightDtype, typename ScoreDtype>
class IndexerTopK
{
public:
    __aicore__ inline IndexerTopK()
    {
    }

    // Hybrid partitioning: kvSplit=0 = one task per (batch, query tile), the owning block
    // walks all KV chunks, `lastTopk` core-local; kvSplit=1 = (tile, chunk) tasks relay the
    // running topK across cores via the `sync` GM flags.
    __aicore__ inline void Init(GM_ADDR q, GM_ADDR kCache, GM_ADDR weight, GM_ADDR queryStartLoc,
                                GM_ADDR queryLens, GM_ADDR cachedLens, GM_ADDR blockTables,
                                GM_ADDR scores, GM_ADDR lastTopk, GM_ADDR seqPositions,
                                GM_ADDR topkIndices, GM_ADDR sync, uint32_t kCacheStride,
                                uint32_t nHeads, uint32_t headDim, uint32_t blockSize,
                                uint32_t batch, uint32_t blockTableStride, uint32_t maxNumBlock,
                                uint32_t topK, uint8_t skipDenseTopk, GM_ADDR kScaleCache = nullptr,
                                uint32_t kScaleCacheStride = 0, uint32_t compressRatio = 1,
                                uint32_t weightCols = 0, uint8_t kvSplit = 0,
                                uint8_t qTileOverride = 0, uint8_t packTail = 0, uint8_t reluQk = 1,
                                uint32_t outStride = 0, GM_ADDR candidates = nullptr,
                                GM_ADDR candidateRelay = nullptr, uint32_t candidateMode = 0,
                                uint32_t candidateTopkBlocks = 0, uint32_t candidateBlockSize = 0)
    {
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
        this->q.SetGlobalBuffer((__gm__ Dtype *)q);
        this->kCache.SetGlobalBuffer((__gm__ Dtype *)kCache);
        this->weight.SetGlobalBuffer((__gm__ WeightDtype *)weight);
        // Packed pages carry the scale pool's own stride; dense (0) falls back to blockSize.
        this->kScaleCacheStride = MAX(kScaleCacheStride, blockSize);
        // Raw __gm__ pointers, rebound via GmView at each use site.
        this->queryStartLoc = (__gm__ int32_t *)queryStartLoc;
        this->queryLens = (__gm__ int32_t *)queryLens;
        this->cachedLens = (__gm__ int32_t *)cachedLens;
        this->blockTables = (__gm__ uint32_t *)blockTables;
        this->lastTopkGm = (__gm__ uint32_t *)lastTopk;
        this->seqPositions = (__gm__ uint32_t *)seqPositions;
        this->topkIndicesGm = (__gm__ uint32_t *)topkIndices;
        // Null for non-C8 instantiations; the int8-only path never dereferences it.
        this->kScaleCache = (__gm__ half *)kScaleCache;
        this->nHeads = nHeads;
        this->headDim = headDim;
        // Head weights tail-align at (weightCols - nHeads); guard against uint32
        // underflow for callers that bypass host validation.
        assert(weightCols >= nHeads);
        this->weightCols = weightCols;
        this->blockSize = blockSize;
        this->kCacheStride = MAX(kCacheStride, blockSize * headDim);
        this->batch = batch;
        this->blockTableStride = blockTableStride;
        this->maxNumBlock = maxNumBlock;
        this->topK = topK;
        // Clamped to the macro: L1 staging (ql1Buf/wl1Buf) is macro-sized at build time.
        this->queryTileSize =
            qTileOverride > 0 ? MIN(qTileOverride, MAX_INDEXER_Q_TILE_LEN) : MAX_INDEXER_Q_TILE_LEN;
        this->skipDenseTopk = skipDenseTopk > 0;
        this->compressRatio = compressRatio > 0 ? compressRatio : 1;
        // packTail expands each selected pool index into kpool token indices + causal tail.
        this->packTail = packTail > 0;
        this->kpool = this->packTail ? MAX(this->compressRatio, 2u) : 0;
        this->outWidth = this->packTail ? this->topK * this->kpool + this->kpool - 1 : this->topK;
        // outStride (host-owned) pads rows to TOPK_RUN_ALIGN slots so every row base
        // is 512B-aligned and the AIV softmax sees a full number of 128-slot blocks.
        this->outStride = outStride;
        // glm5 indexer scores need no per-head ReLU; upstream fusion applies one.
        this->reluQk = reluQk > 0;
        this->tileSizeOfCachedKV = ROUND_UP(INDEXER_KV_TILE_LEN, SORT_BLOCK_SIZE);
        // Raw CCE block_idx/block_num (MIX_AIC_1_2): the AscendC block-id API flattens
        // subblocks on the AIV while the AIC sees the raw value, so swapping breaks the
        // task split and the ffts relay. GetSubBlockIdx() = raw subblock id.
        this->blockIdx = block_idx;
        this->subBlockIdx = GetSubBlockIdx();
        this->nextBlockIdx = (blockIdx + 1) % block_num;
        this->prevBlockIdx = blockIdx == 0 ? (block_num - 1) : (blockIdx - 1);
        this->setNextGeneration = 1;
        this->waitPrevGeneration = 1;
        this->resetPrevCore = 0;

        // Per-block ping-pong score slots are qTile rows wide (the FIX stage
        // writes one run of scores per query row); match the host allocation.
        this->scores[0].SetGlobalBuffer(((__gm__ ScoreDtype *)scores) +
                                        block_idx * MAX_INDEXER_Q_TILE_LEN * tileSizeOfCachedKV);
        this->scores[1].SetGlobalBuffer(((__gm__ ScoreDtype *)scores) +
                                        block_idx * MAX_INDEXER_Q_TILE_LEN * tileSizeOfCachedKV +
                                        block_num * MAX_INDEXER_Q_TILE_LEN * tileSizeOfCachedKV);
        __gm__ int32_t *syncBase = (__gm__ int32_t *)sync;
        this->setNextSync = syncBase + blockIdx * AIV_TO_AIC + subBlockIdx;
        this->waitPrevSync = syncBase + prevBlockIdx * AIV_TO_AIC + subBlockIdx;
        this->kvSplit = kvSplit > 0;
        // Candidate pre-filter: mode 1 emits a -1-padded ascending group-ID row per
        // query token into `candidates`; mode 2 reads it back to mask non-candidate
        // scores. `candidateRelay` carries mode 1's running topk across chunks.
        this->candidateMode = candidateMode;
        this->candidateTopkBlocks = candidateTopkBlocks;
        this->candidateBlockSize = candidateBlockSize;
        this->candGroupsPerChunk =
            candidateBlockSize > 0 ? MAX_INDEXER_KV_TILE_LEN / candidateBlockSize : 0;
        // candidates is int32 for CandLowerBound's signed -1 compares; candidateRelay's
        // u32 face keeps the pair DataCopyPad same-dtype. Null in mode 0 (never read).
        this->candidates = (__gm__ int32_t *)candidates;
        this->candidateRelay = (__gm__ uint32_t *)candidateRelay;

#if defined(__DAV_C220_CUBE__) || defined(__DAV_C310_CUBE__)
        // Matmul shapes: scores = k*q (m0: blockSize, n0: nHeads, k0: headDim);
        // index_scores = weights*scores (m0: 16, n0: blockSize, k0: nHeads). m0/n0
        // caps come from L0C capacity.
        assert(nHeads <= 64 && blockSize <= 128);
        assert(headDim <= 256 / sizeof(Dtype));
        constexpr uint32_t wsm0 = MBLOCKSIZE;
        // QK staging covers one aggregated chunk of index-KV rows (see
        // INDEXER_KV_CHUNK_ROWS); blockSize-sized layouts are the blockSize == 128 case.
        const uint64_t kvTile = MAX((uint64_t)blockSize, (uint64_t)INDEXER_KV_CHUNK_ROWS);
        uint64_t off = 0;
        uint64_t kl1Size = kvTile * headDim * sizeof(Dtype);
        for (int i = 0; i < PINGPONG_BUF_NUM; i++) {
            kl1Buf[i].address_.logicPos = static_cast<uint8_t>(TPosition::A1);
            kl1Buf[i].address_.bufferAddr = reinterpret_cast<uint64_t>(off);
            off += kl1Size;
        }

        uint64_t kql1Size = kvTile * nHeads * sizeof(WeightDtype);
        for (int i = 0; i < PINGPONG_BUF_NUM; i++) {
            kql1Buf[i].address_.logicPos = static_cast<uint8_t>(TPosition::A1);
            kql1Buf[i].address_.bufferAddr = reinterpret_cast<uint64_t>(off);
            off += kql1Size;
        }

        uint64_t ql1Size = MAX_INDEXER_Q_TILE_LEN * nHeads * headDim * sizeof(Dtype);
        ql1Buf.address_.logicPos = static_cast<uint8_t>(TPosition::A1);
        ql1Buf.address_.bufferAddr = reinterpret_cast<uint64_t>(off);
        off += ql1Size;

        uint64_t wl1Size =
            ROUND_UP(MAX_INDEXER_Q_TILE_LEN, MBLOCKSIZE) * nHeads * sizeof(WeightDtype);
        wl1Buf.address_.logicPos = static_cast<uint8_t>(TPosition::A1);
        wl1Buf.address_.bufferAddr = reinterpret_cast<uint64_t>(off);
        off += wl1Size;

        off = 0;
        // QK and weighted scores reuse the same L0A/L0B storage in sequential phases.
        uint64_t kql0aSize = kvTile * headDim * sizeof(Dtype);
        l0aBuf.address_.logicPos = static_cast<uint8_t>(TPosition::A2);
        l0aBuf.address_.bufferAddr = reinterpret_cast<uint64_t>(off);
        off += kql0aSize;

        uint64_t wsl0aSize = wsm0 * nHeads * sizeof(WeightDtype);
        for (int i = 0; i < PINGPONG_BUF_NUM; i++) {
            wl0aBuf[i].address_.logicPos = static_cast<uint8_t>(TPosition::A2);
            wl0aBuf[i].address_.bufferAddr = reinterpret_cast<uint64_t>(off);
            off += wsl0aSize;
        }

        off = 0;
        uint64_t kql0bSize = nHeads * headDim * sizeof(Dtype);
        for (int i = 0; i < PINGPONG_BUF_NUM; i++) {
            l0bBuf[i].address_.logicPos = static_cast<uint8_t>(TPosition::B2);
            l0bBuf[i].address_.bufferAddr = reinterpret_cast<uint64_t>(off);
            off += kql0bSize;
        }

        uint64_t wsl0bSize = kvTile * nHeads * sizeof(WeightDtype);
        for (int i = 0; i < PINGPONG_BUF_NUM; i++) {
            kql0bBuf[i].address_.logicPos = static_cast<uint8_t>(TPosition::B2);
            kql0bBuf[i].address_.bufferAddr = reinterpret_cast<uint64_t>(off);
            off += wsl0bSize;
        }

        off = 0;
        uint64_t qkl0cSize = kvTile * nHeads * sizeof(MatDtype);
        for (int i = 0; i < PINGPONG_BUF_NUM; i++) {
            qkl0cBuf[i].address_.logicPos = static_cast<uint8_t>(TPosition::CO1);
            qkl0cBuf[i].address_.bufferAddr = reinterpret_cast<uint64_t>(off);
            off += qkl0cSize;
        }
        // Batch score banks (2x4 slots of 16x128 fp32) overlap the ordinary score buffers,
        // unused on this path; the two banks are guarded by FIX_M events 4/5 (QK/legacy keep 0..3).
        batchScoreBuf =
            LocalTensor<float>(TPosition::CO1, off, 8 * MBLOCKSIZE * INDEXER_KV_CHUNK_ROWS);
        uint64_t scoresSize = wsm0 * kvTile * sizeof(float);
        for (int i = 0; i < PINGPONG_BUF_NUM; i++) {
            l0cBuf[i].address_.logicPos = static_cast<uint8_t>(TPosition::CO1);
            l0cBuf[i].address_.bufferAddr = reinterpret_cast<uint64_t>(off);
            off += scoresSize;
        }
#endif
#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
        uint64_t maxSeqLen = MAX((uint64_t)blockSize * maxNumBlock, INIT_MIN_SEQ_POS);
        this->sortIndicesStart = (blockIdx * AIV_TO_AIC + subBlockIdx) %
                                 MAX(1, maxSeqLen / tileSizeOfCachedKV) * tileSizeOfCachedKV;
        this->sortIndicesBytes = MIN(tileSizeOfCachedKV, maxSeqLen) * sizeof(uint32_t);
        this->sortIndicesRepeats = DIV_ROUND_UP(this->sortIndicesBytes, VECTOR_MAX_BYTESIZE);
        uint64_t off = 0;
        this->totalSort = reinterpret_cast<__ubuf__ float *>(off);
        // MrgSort's dst alternates mrgSortBuf0/1; totalSort only receives
        // isFirst copies, chunk merges and the final vmuls (4*MAX_TOPK_NUM floats).
        off += ROUND_UP(MAX_TOPK_NUM * 4 * sizeof(float) + UB_BANK_CONFLICT_OFFSET,
                        UB_BANKGROUP_ROW_SIZE) -
               UB_BANK_CONFLICT_OFFSET;
        // see `mrgSortBuf0`; separating the two mrgSort buffers to avoid bank conflict in A2/A3
        this->mrgSortBuf1 = reinterpret_cast<__ubuf__ float *>(off);
        off += ROUND_UP(MAX_INDEXER_KV_TILE_LEN * 2 * sizeof(float), VECTOR_MAX_BYTESIZE);
        this->sortIndices = reinterpret_cast<__ubuf__ uint32_t *>(off);
        off += ROUND_UP(MAX_INDEXER_KV_TILE_LEN * sizeof(uint32_t), VECTOR_MAX_BYTESIZE);
        // packTail rows (topK*kpool+kpool-1 wide) copy at the 128-slot-aligned
        // outStride, so the template covers the full stride, not just outWidth.
        this->defaultTopkIndices = reinterpret_cast<__ubuf__ uint32_t *>(off);
        off += ROUND_UP(outStride * sizeof(uint32_t), VECTOR_MAX_BYTESIZE);

        // in
        this->in[0] = reinterpret_cast<__ubuf__ WeightDtype *>(off);
        off += ROUND_UP(MAX_INDEXER_KV_TILE_LEN * sizeof(WeightDtype), VECTOR_MAX_BYTESIZE);
        this->in[1] = reinterpret_cast<__ubuf__ WeightDtype *>(off);
        off += ROUND_UP(MAX_INDEXER_KV_TILE_LEN * sizeof(WeightDtype), VECTOR_MAX_BYTESIZE);
        this->lastSort[0] = reinterpret_cast<__ubuf__ float *>(off);
        off += ROUND_UP(MAX_TOPK_NUM * 2 * sizeof(float), VECTOR_MAX_BYTESIZE);
        this->lastSort[1] = reinterpret_cast<__ubuf__ float *>(off);
        off += ROUND_UP(MAX_TOPK_NUM * 2 * sizeof(float), VECTOR_MAX_BYTESIZE);

        // out
        // Non-packTail rows stay MAX_TOPK_NUM-wide (the legacy output buffer contract).
        uint64_t outElems = MAX((uint64_t)outStride, (uint64_t)MAX_TOPK_NUM);
        this->outElems = (uint32_t)outElems;
        this->out[0] = reinterpret_cast<__ubuf__ uint32_t *>(off);
        off += ROUND_UP(outElems * sizeof(uint32_t), VECTOR_MAX_BYTESIZE);
        this->out[1] = reinterpret_cast<__ubuf__ uint32_t *>(off);
        off += ROUND_UP(outElems * sizeof(uint32_t), VECTOR_MAX_BYTESIZE);

        // calc
        // Top-down: mrgSortBuf0 may host a GatherMask src0 (MrgSort output can land
        // there).
        uint64_t invoff =
            UB_SIZE - ROUND_UP(MAX_INDEXER_KV_TILE_LEN * 2 * sizeof(float), UB_BANKGROUP_ROW_SIZE);
        // Raw pointer (float face); the uint32 face (vbitsort payload / scalar
        // insertion-sort) is derived at call sites via ReinterpretCast.
        this->mrgSortBuf0 = reinterpret_cast<__ubuf__ float *>(invoff);
        assert(off <= invoff);
#endif
    }

    // ---- cross-core relay (kvSplit=1): software ring over the `sync` GM flags ----
    // The 4B sync scratch reuses the dead totalSort[0] window at UB address 0: callers
    // drain totalSort to GM (MTE3->S fence) before SetNextCore/ResetPrevCore, and the
    // next task rewrites totalSort before reading it — same address, same 4B width as
    // the legacy pointer.
    __aicore__ inline void SetNextCore()
    {
        LocalTensor<int32_t> val(TPosition::VECCALC, 0, 1);
        dbg_printf("block%d subblock%u set block%d subblock%u %u\n", blockIdx, subBlockIdx,
                   nextBlockIdx, subBlockIdx, setNextGeneration);
        val.SetValue(0, (int32_t)setNextGeneration);
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        // align_b16 form: lands the b32 primitive for a 4-byte element (same bytes);
        // GmView is unguarded, so the cube pass sees it too.
        DataCopyPad(GmView(setNextSync), val, DataCopyExtParams(1, sizeof(int32_t), 0, 0, 0));
        PipeBarrier<PIPE_ALL>();
        setNextGeneration++;
    }

    __aicore__ inline void WaitPrevCore()
    {
        LocalTensor<int32_t> val(TPosition::VECCALC, 0, 1);
        dbg_printf("block%d subblock%u wait block%d subblock%u %u\n", blockIdx, subBlockIdx,
                   prevBlockIdx, subBlockIdx, waitPrevGeneration);
        // Spin/poll read: raw deref (cross-core generation poll, same shape as
        // ring_sync); the in-loop MTE2_S pair orders each reload.
        do {
            // align_b16 form (GM->UB): lands the b32 primitive (same bytes).
            DataCopyPad(val, GmView(waitPrevSync), DataCopyExtParams(1, sizeof(int32_t), 0, 0, 0),
                        DataCopyPadExtParams<int32_t>());
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        } while (*(reinterpret_cast<__ubuf__ int32_t *>(val.GetPhyAddr())) < waitPrevGeneration);
        waitPrevGeneration++;
    }

    __aicore__ inline void ResetPrevCore()
    {
        LocalTensor<int32_t> val(TPosition::VECCALC, 0, 1);
        dbg_printf("block%d subblock%u reset block%d subblock%u\n", blockIdx, subBlockIdx,
                   prevBlockIdx, subBlockIdx);
        val.SetValue(0, 0);
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        // align_b16 form: lands the b32 primitive (same bytes).
        DataCopyPad(GmView(waitPrevSync), val, DataCopyExtParams(1, sizeof(int32_t), 0, 0, 0));
    }

#if defined(__DAV_C220_CUBE__) || defined(__DAV_C310_CUBE__)
    // Each query retains its original 16xN score GEMM in an 8 KiB L0C slot.
    // Only row 0 is valid. A2's matrix source stride is in 1024-byte FP32 units;
    // the destination stride is in BF16 elements. Preserve the caller's GM layout.
    __aicore__ inline void CopyScoreBatchToGm(GlobalTensor<ScoreDtype> dst, LocalTensor<float> src,
                                              int rows, int columns, int rowStride)
    {
        DataCopyCO12DstParams params(columns, 1, rowStride, MBLOCKSIZE, F322BF16, 0, 0, 1);
        // srcNdStride unit differs per arch: c220 counts in fractal_size
        // (16*16*sizeof(float) = 1 KiB -> 8 slots = the 8 KiB bank pitch), while
        // 3510 counts in one C0 row (16 * sizeof(float) = 64 B -> 8 KiB / 64 B).
        // The L0C batchScoreBuf slots sit 8 KiB apart on both sides.
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
        SetFixpipeNz2ndFlag(rows, 128, rowStride);
#else
        SetFixpipeNz2ndFlag(rows, 8, rowStride);
#endif
        DataCopy(dst, src, params);
        // The setting is shared state also consumed by ordinary score copies.
        SetFixpipeNz2ndFlag(1, 1, 1);
    }

    __aicore__ inline void RunAicIndexerScores(int queryLen,
                                               const GlobalTensor<uint32_t> &blockTable,
                                               int kvOffset, int kvLen,
                                               GlobalTensor<ScoreDtype> scores)
    {
        constexpr int kBlockSize = 32 / sizeof(Dtype);
        // Aggregate whole index pages into one QK mmad: the score write below is
        // an L0C->GM fixpipe that drains PIPE_FIX per call, so amortising it over
        // pagesPerChunk pages is the dominant saving at long KV.
        int pagesPerChunk = MAX(1, (int)(INDEXER_KV_CHUNK_ROWS / blockSize));
        int chunkRows = pagesPerChunk * (int)blockSize;
        int mIdxStart = kvOffset / blockSize;
        int mLoop = DIV_ROUND_UP(kvLen, chunkRows);
        int mSize = chunkRows;
        int mBlockPad = ROUND_UP(mSize, MBLOCKSIZE);
        int mBlockNum = mBlockPad / MBLOCKSIZE;
        int nSize = queryLen * nHeads;
        int nTotalBlockPad = ROUND_UP(nSize, NBLOCKSIZE);
        int nBlockPad = ROUND_UP(nHeads, NBLOCKSIZE);
        int nBlockNum = nBlockPad / NBLOCKSIZE;
        int kBlockNum = headDim / kBlockSize;

        int wmSize = queryLen;
        int wmBlockPad = ROUND_UP(wmSize, MBLOCKSIZE);
        int wnSize = chunkRows;
        int wnBlockPad = ROUND_UP(wnSize, NBLOCKSIZE);
        int wnBlockNum = wnBlockPad / NBLOCKSIZE;
        constexpr int weightBlockSize = 32 / sizeof(WeightDtype);
        int wkBlockNum = nHeads / weightBlockSize;

        constexpr int ScoreGroup = 4;
        // Pure shape gate: the batched fixpipe (F322BF16, per-query 16xN fp32 L0C slot) ignores
        // packTail/topK/reluQk/compressRatio/candidate; shape caps (heads/headDim) are
        // host-validated.
        bool batchScores = std::is_same<Dtype, bfloat16_t>::value && queryLen > 1;
        if (batchScores) {
            SetFlag<HardEvent::FIX_M>(EVENT_ID4);
            SetFlag<HardEvent::FIX_M>(EVENT_ID5);
        }
        int kPingpong = 0;
        int curr = 0;
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID2);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID3);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
        SetFlag<HardEvent::FIX_M>(EVENT_ID0);
        SetFlag<HardEvent::FIX_M>(EVENT_ID1);
        SetFlag<HardEvent::FIX_M>(EVENT_ID2);
        SetFlag<HardEvent::FIX_M>(EVENT_ID3);
        SetFlag<HardEvent::MTE1_FIX>(EVENT_ID2);
        SetFlag<HardEvent::MTE1_FIX>(EVENT_ID3);
        for (int mIdx = 0; mIdx < mLoop; mIdx++) {  // kvLen
            int mOffset = mIdx * chunkRows;
            if (mOffset + mSize > kvLen) {
                mSize = kvLen - mOffset;
                mBlockPad = ROUND_UP(mSize, MBLOCKSIZE);
                mBlockNum = mBlockPad / MBLOCKSIZE;
                wnSize = mSize;
                wnBlockPad = ROUND_UP(wnSize, NBLOCKSIZE);
                wnBlockNum = wnBlockPad / NBLOCKSIZE;
            }

            // Copy the chunk's index pages (blockSize rows each) as one
            // (mSize, headDim) Nz matrix. Each k-fractal group holds
            // kBlockSize = 32/sizeof(Dtype) columns, so page p starts
            // p*blockSize*kBlockSize elements into the group (32 for int8,
            // 16 for bf16/fp16).
            int pageBase = mIdxStart + mIdx * pagesPerChunk;
            int nPages = DIV_ROUND_UP(mSize, (int)blockSize);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0 + kPingpong);
            for (int p = 0; p < nPages; p++) {
                uint32_t block = blockTable.GetValue((uint32_t)(pageBase + p));
                int rows = MIN((int)blockSize, mSize - p * (int)blockSize);
                CopyGmToL1Nd2Nz(kl1Buf[kPingpong][(uint32_t)p * blockSize * kBlockSize],
                                kCache[(uint64_t)block * kCacheStride], rows, headDim, headDim,
                                mBlockPad);
            }

            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0 + kPingpong);
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0 + kPingpong);

            WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
            CopyToL0ACol(l0aBuf, kl1Buf[kPingpong], mBlockNum, 0, kBlockNum);
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0 + kPingpong);
            SetFlag<HardEvent::MTE1_M>(EVENT_ID4);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID4);

            if (queryLen != 0) {
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID0 + curr);
                CopyToL0BCol(l0bBuf[curr], ql1Buf, nBlockNum, 0, kBlockNum, nTotalBlockPad);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID0 + curr);

                WaitFlag<HardEvent::M_MTE1>(EVENT_ID2 + curr);
                CopyToL0ACol(wl0aBuf[curr], wl1Buf, 1, 0, wkBlockNum, wmBlockPad);

                WaitFlag<HardEvent::MTE1_M>(EVENT_ID0 + curr);
                WaitFlag<HardEvent::FIX_M>(EVENT_ID0 + curr);
                CalMmad(qkl0cBuf[curr], l0aBuf, l0bBuf[curr], mBlockPad, nBlockPad, headDim, true);
                if (mBlockNum * nBlockNum < 10) {
                    PipeBarrier<PIPE_M>();
                }
                SetFlag<HardEvent::M_MTE1>(EVENT_ID0 + curr);

                SetFlag<HardEvent::M_FIX>(EVENT_ID0 + curr);
                WaitFlag<HardEvent::M_FIX>(EVENT_ID0 + curr);

                WaitFlag<HardEvent::MTE1_FIX>(EVENT_ID2 + curr);
                if constexpr (std::is_same<Dtype, int8_t>::value) {
                    // LI rounding: FP16(relu(INT32 dot) / 1024).
                    CopyL0CToL1(kql1Buf[curr], qkl0cBuf[curr], mBlockPad, nBlockPad, mBlockPad,
                                mBlockPad, 1.0f / 1024.0f, this->reluQk);
                } else {
                    CopyL0CToL1(kql1Buf[curr], qkl0cBuf[curr], mBlockPad, nBlockPad, mBlockPad,
                                mBlockPad * sizeof(Dtype) * kBlockSize / BLOCK_SIZE,
                                /*reluEn=*/this->reluQk);
                }
                SetFlag<HardEvent::FIX_M>(EVENT_ID0 + curr);

                SetFlag<HardEvent::FIX_MTE1>(EVENT_ID2 + curr);
            }
            for (int q = 0; q < queryLen; q++) {
                if (q + 1 < queryLen) {
                    int next = 1 - curr;
                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID0 + next);
                    CopyToL0BCol(l0bBuf[next], ql1Buf[(q + 1) * nHeads * kBlockSize], nBlockNum, 0,
                                 kBlockNum, nTotalBlockPad);
                    SetFlag<HardEvent::MTE1_M>(EVENT_ID0 + next);

                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID2 + next);
                    CopyToL0ACol(wl0aBuf[next], wl1Buf[(q + 1) * weightBlockSize], 1, 0, wkBlockNum,
                                 wmBlockPad);

                    WaitFlag<HardEvent::MTE1_M>(EVENT_ID0 + next);
                    WaitFlag<HardEvent::FIX_M>(EVENT_ID0 + next);
                    CalMmad(qkl0cBuf[next], l0aBuf, l0bBuf[next], mBlockPad, nBlockPad, headDim,
                            true);
                    if (mBlockNum * nBlockNum < 10) {
                        PipeBarrier<PIPE_M>();
                    }
                    SetFlag<HardEvent::M_MTE1>(EVENT_ID0 + next);

                    SetFlag<HardEvent::M_FIX>(EVENT_ID0 + next);
                    WaitFlag<HardEvent::M_FIX>(EVENT_ID0 + next);

                    WaitFlag<HardEvent::MTE1_FIX>(EVENT_ID2 + next);
                    if constexpr (std::is_same<Dtype, int8_t>::value) {
                        // LI rounding: FP16(relu(INT32 dot) / 1024).
                        CopyL0CToL1(kql1Buf[next], qkl0cBuf[next], mBlockPad, nBlockPad, mBlockPad,
                                    mBlockPad, 1.0f / 1024.0f, this->reluQk);
                    } else {
                        CopyL0CToL1(kql1Buf[next], qkl0cBuf[next], mBlockPad, nBlockPad, mBlockPad,
                                    mBlockPad * sizeof(Dtype) * kBlockSize / BLOCK_SIZE,
                                    /*reluEn=*/this->reluQk);
                    }
                    SetFlag<HardEvent::FIX_M>(EVENT_ID0 + next);

                    SetFlag<HardEvent::FIX_MTE1>(EVENT_ID2 + next);
                }

                WaitFlag<HardEvent::FIX_MTE1>(EVENT_ID2 + curr);

                CopyToL0BCol(kql0bBuf[curr], kql1Buf[curr], wnBlockNum, 0, wkBlockNum);
                SetFlag<HardEvent::MTE1_FIX>(EVENT_ID2 + curr);

                SetFlag<HardEvent::MTE1_M>(EVENT_ID2 + curr);
                WaitFlag<HardEvent::MTE1_M>(EVENT_ID2 + curr);

                // mmad scores (1, chunkRows)
                int bank = (q / ScoreGroup) % 2;
                int slot = bank * ScoreGroup + q % ScoreGroup;
                if (batchScores) {
                    if (q % ScoreGroup == 0)
                        WaitFlag<HardEvent::FIX_M>(EVENT_ID4 + bank);
                } else {
                    WaitFlag<HardEvent::FIX_M>(EVENT_ID2 + curr);
                }
                LocalTensor<float> scoreDst =
                    batchScores ? batchScoreBuf[slot * MBLOCKSIZE * INDEXER_KV_CHUNK_ROWS]
                                : l0cBuf[curr];
                CalMmad(scoreDst, wl0aBuf[curr], kql0bBuf[curr], MBLOCKSIZE, wnBlockPad, nHeads,
                        true);
                SetFlag<HardEvent::M_MTE1>(EVENT_ID2 + curr);
                if (wnBlockNum < 10) {
                    PipeBarrier<PIPE_M>();
                }

                SetFlag<HardEvent::M_FIX>(EVENT_ID2 + curr);
                WaitFlag<HardEvent::M_FIX>(EVENT_ID2 + curr);

                // copy scores (1, chunkRows) from L0C to GM
                if (batchScores) {
                    if (q % ScoreGroup == ScoreGroup - 1 || q + 1 == queryLen) {
                        int rows = q % ScoreGroup + 1;
                        int firstQ = q + 1 - rows;
                        int firstSlot = slot + 1 - rows;
                        CopyScoreBatchToGm(
                            scores[firstQ * tileSizeOfCachedKV + mOffset],
                            batchScoreBuf[firstSlot * MBLOCKSIZE * INDEXER_KV_CHUNK_ROWS], rows,
                            mSize, tileSizeOfCachedKV);
                        SetFlag<HardEvent::FIX_M>(EVENT_ID4 + bank);
                    }
                } else {
                    CopyToGm(scores[q * tileSizeOfCachedKV + mOffset], l0cBuf[curr], 1, mSize,
                             MBLOCKSIZE, tileSizeOfCachedKV);
                    SetFlag<HardEvent::FIX_M>(EVENT_ID2 + curr);
                }
                curr = 1 - curr;
            }
            SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
            kPingpong = 1 - kPingpong;
        }
        if (batchScores) {
            WaitFlag<HardEvent::FIX_M>(EVENT_ID4);
            WaitFlag<HardEvent::FIX_M>(EVENT_ID5);
        }
        WaitFlag<HardEvent::MTE1_FIX>(EVENT_ID3);
        WaitFlag<HardEvent::MTE1_FIX>(EVENT_ID2);
        WaitFlag<HardEvent::FIX_M>(EVENT_ID3);
        WaitFlag<HardEvent::FIX_M>(EVENT_ID2);
        WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
        WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID3);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID2);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
    }
#endif

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
    // ---- candidate pre-filter (two-level top-k level 1) ----
    // Mode 1: group-max by candidateBlockSize, pin the causal boundary, keep the top
    // candidateTopkBlocks; mode 2 degrades non-candidates to NEG_HUGE. Constants stay
    // locals (CCE mishandles constexpr float members).

    // First index in [0, n) of the ascending, -1-padded row with value >= key. GM
    // scalar reads: the position sort owns the big UB, none is free to stage a row.
    __aicore__ inline int CandLowerBound(const GlobalTensor<int32_t> &row, uint32_t n,
                                         int key) const
    {
        uint32_t lo = 0, hi = n;
        while (lo < hi) {
            uint32_t mid = (lo + hi) / 2;
            if (row.GetValue(mid) < key) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        return (int)lo;
    }

    // Mode 1, dense rows (p0 < topK): all causal groups fit, so the row is
    // clamp(ramp - (candTopkBlocks-gTotal), -1) — no sort machinery. Full-width ops
    // (partial-width vadds would misalign VEC for gTotal % 8); mrgSortBuf1 is dead here.
    __aicore__ inline void EmitDenseCandidates(int idx, int tokenRowBase, int p0)
    {
        constexpr int calcPad = VECTOR_MAX_BYTESIZE / sizeof(float);
        uint32_t candTopkBlocks = this->candidateTopkBlocks;
        int candBlockSize = (int)this->candidateBlockSize;
        uint32_t gTotal =
            (uint32_t)(p0 + candBlockSize) / candBlockSize;  // ceil((p0+1)/candBlockSize)
        // Same-address s32 views over the mrgSortBuf1 sub-windows [0, W) / [W, 2W) /
        // [2W, 3W); the emit DataCopyPad matches candidates' dtype.
        LocalTensor<int32_t> mrgSortBuf1S32 =
            UbView((__ubuf__ int32_t *)mrgSortBuf1, MAX_INDEXER_KV_TILE_LEN * 2);
        LocalTensor<int32_t> rowUb = mrgSortBuf1S32;
        LocalTensor<int32_t> rampUb = mrgSortBuf1S32[candTopkBlocks];
        LocalTensor<int32_t> negOneUb = mrgSortBuf1S32[2 * candTopkBlocks];
        uint32_t wRep = DIV_ROUND_UP(candTopkBlocks, calcPad);
        // Count forms' wRep x 64-lane full envelopes as Level-0 (isSetMask=false): the
        // mask register is pinned full at the Run entry and nothing between re-programs it.
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        Adds<int32_t, false>(
            rampUb, UbView((__ubuf__ int32_t *)sortIndices, MAX_INDEXER_KV_TILE_LEN),
            -(int32_t)sortIndicesStart, fullMask, (uint8_t)wRep, UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        Duplicate<int32_t, false>(negOneUb, -1, fullMask, (uint8_t)wRep, (uint16_t)1, (uint8_t)8);
        PipeBarrier<PIPE_V>();
        // row[j] = j - (candTopkBlocks-gTotal): [-(candTopkBlocks-gTotal), gTotal); the pad head
        // clamps to -1
        Adds<int32_t, false>(rowUb, rampUb, -(int32_t)(candTopkBlocks - gTotal), fullMask,
                             (uint8_t)wRep, UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        Max<int32_t, false>(rowUb, rowUb, negOneUb, fullMask, (uint8_t)wRep,
                            BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE3>(EVENT_ID7);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID7);
        DataCopyPad(GmView(candidates + (uint64_t)(tokenRowBase + idx) * candTopkBlocks), rowUb,
                    DataCopyExtParams(1, (uint32_t)(candTopkBlocks * sizeof(uint32_t)), 0, 0, 0));
        SetFlag<HardEvent::MTE3_V>(EVENT_ID7);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID7);
    }

    // Mode 1, sparse rows. The relay lives in GM: the position path reuses mrgSortBuf1
    // right after, so no UB accumulator survives. Pooled/id writes are pure vector
    // arithmetic — scalar UB stores are not ordered against V-pipe reads.
    __aicore__ inline void RunCandidateSource(int idx, int tokenRowBase, int kvOffset,
                                              int validKvLen, int p0, bool isFirst, bool isFinal,
                                              int curr, bool *candFenceWaited, bool *candMte3Hold,
                                              bool *candRelayWritten)
    {
        constexpr float min = FLOAT_MIN;
        constexpr float pinScore = FLOAT_MAX;  // the pinned group's groupMax
        constexpr int calcPad = VECTOR_MAX_BYTESIZE / sizeof(float);
        uint32_t groupsPerChunk = this->candGroupsPerChunk;
        uint32_t candTopkBlocks = this->candidateTopkBlocks;
        int candBlockSize = (int)this->candidateBlockSize;
        int gRep = DIV_ROUND_UP(groupsPerChunk, calcPad);
        int groups = DIV_ROUND_UP(validKvLen, candBlockSize);
        int paddedRows = ROUND_UP(validKvLen, calcPad);
        int groupMaxRepeat = paddedRows / calcPad;
        int paddedGroups = paddedRows / candBlockSize;
        int pairRepeat = ROUND_UP(paddedGroups, SORT_BLOCK_SIZE) / SORT_BLOCK_SIZE;
        if (pairRepeat == 1) {
            // vbitsort drops the index payload at repeat 1 (same quirk as the position
            // path's sortRepeat guard); the gap pad fills the widened tail.
            pairRepeat = 2;
        }

        // mrgSortBuf1 (32KB) is free between this row's score staging and position vbitsort.
        // Layout (floats): [0, 10*groupsPerChunk) work vectors, sort pairs + MrgSort
        // scratch at 10*groupsPerChunk; mergeOut overwrites the head once the work vectors
        // die ((candTopkBlocks+groupsPerChunk)*2 = 10*groupsPerChunk at candBlockSize 8 /
        // candTopkBlocks 2048 — the op-level gates pin this layout).
        __ubuf__ float *groupMax = mrgSortBuf1;
        __ubuf__ int32_t *idxVec = (__ubuf__ int32_t *)(mrgSortBuf1 + groupsPerChunk);
        __ubuf__ int32_t *rampI = (__ubuf__ int32_t *)(mrgSortBuf1 + 2 * groupsPerChunk);
        __ubuf__ float *rampF = mrgSortBuf1 + 3 * groupsPerChunk;
        __ubuf__ float *onesF = mrgSortBuf1 + 4 * groupsPerChunk;
        __ubuf__ float *scratch = mrgSortBuf1 + 5 * groupsPerChunk;  // f32/s32 dual use
        __ubuf__ int32_t *zeroS = (__ubuf__ int32_t *)(mrgSortBuf1 + 6 * groupsPerChunk);
        __ubuf__ int32_t *onesS = (__ubuf__ int32_t *)(mrgSortBuf1 + 7 * groupsPerChunk);
        __ubuf__ int32_t *isPadS = (__ubuf__ int32_t *)(mrgSortBuf1 + 8 * groupsPerChunk);
        __ubuf__ float *localPairs = mrgSortBuf1 + 10 * groupsPerChunk;
        __ubuf__ float *mrgScratch = mrgSortBuf1 + 12 * groupsPerChunk;
        __ubuf__ float *mergeOut = mrgSortBuf1;

        // Same-address views over the sub-buffer family; scratch serves both dtype faces.
        LocalTensor<float> groupMaxUb = UbView(groupMax, groupsPerChunk);
        LocalTensor<int32_t> idxVecUb = UbView(idxVec, groupsPerChunk);
        LocalTensor<uint32_t> idxVecU32 = UbView((__ubuf__ uint32_t *)idxVec, groupsPerChunk);
        LocalTensor<int32_t> rampIUb = UbView(rampI, groupsPerChunk);
        LocalTensor<float> rampFUb = UbView(rampF, groupsPerChunk);
        LocalTensor<float> onesFUb = UbView(onesF, groupsPerChunk);
        LocalTensor<float> scratchUb = UbView(scratch, groupsPerChunk);
        LocalTensor<int32_t> scratchS32Ub = UbView((__ubuf__ int32_t *)scratch, groupsPerChunk);
        LocalTensor<int32_t> zeroSUb = UbView(zeroS, groupsPerChunk);
        LocalTensor<int32_t> onesSUb = UbView(onesS, groupsPerChunk);
        LocalTensor<int32_t> isPadSUb = UbView(isPadS, groupsPerChunk);
        LocalTensor<float> localPairsUb = UbView(localPairs, groupsPerChunk * 2);
        LocalTensor<float> mrgScratchUb = UbView(mrgScratch, groupsPerChunk * 2);
        LocalTensor<float> mergeOutUb = UbView(mergeOut, (candTopkBlocks + groupsPerChunk) * 2);

        if (*candMte3Hold) {
            // the previous row's emit deferred its trailing MTE3 read; drain before
            // this entry's V work rewrites the borrowed regions
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID7);
            *candMte3Hold = false;
        }

        // 0) per-row constants: group ramp [0..groupsPerChunk) + f32 form from the identity
        //    sortIndices head. Level-0 envelopes: gRep x 64 full lanes, contiguous strides,
        //    entry-pinned full mask (isSetMask=false).
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        Adds<int32_t, false>(
            rampIUb, UbView((__ubuf__ int32_t *)sortIndices, MAX_INDEXER_KV_TILE_LEN),
            -(int32_t)sortIndicesStart, fullMask, (uint8_t)gRep, UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        Cast<float, int32_t, false>(rampFUb, rampIUb, RoundMode::CAST_NONE, fullMask, (uint8_t)gRep,
                                    UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        Duplicate<float, false>(onesFUb, 1.0f, fullMask, (uint8_t)gRep, (uint16_t)1, (uint8_t)8);
        Duplicate<int32_t, false>(zeroSUb, 0, fullMask, (uint8_t)gRep, (uint16_t)1, (uint8_t)8);
        Duplicate<int32_t, false>(onesSUb, 1, fullMask, (uint8_t)gRep, (uint16_t)1, (uint8_t)8);
        PipeBarrier<PIPE_V>();

        // 1) groupMax: per-group maxima in [0, paddedGroups); FLOAT_MIN pads make pooling
        //    pad-immune. isSetMask=false keeps the caller's SetMask(calcPad) window pinned
        //    (BlockReduceMax's mask arg is unused; repeatTime precedes it).
        set_mask_norm();
        SetMask(calcPad);
        BlockReduceMax<float, false>(groupMaxUb, UbView(mrgSortBuf0, MAX_INDEXER_KV_TILE_LEN * 2),
                                     groupMaxRepeat, calcPad, 1, 1, 8);
        set_vector_mask((uint64_t)-1, (uint64_t)-1);
        PipeBarrier<PIPE_V>();

        // 2) pin the group holding the causal boundary to FLT_MAX: notPin =
        //    min(|ramp - pinLocal|, 1); groupMax = groupMax*notPin + isPin*FLT_MAX.
        int pinLocal = p0 / candBlockSize - kvOffset / candBlockSize;
        Adds<float, false>(scratchUb, rampFUb, -(float)pinLocal, fullMask, (uint8_t)gRep,
                           UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        Abs<float, false>(scratchUb, scratchUb, fullMask, (uint8_t)gRep,
                          UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        Min<float, false>(scratchUb, scratchUb, onesFUb, fullMask, (uint8_t)gRep,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();
        Mul<float, false>(groupMaxUb, groupMaxUb, scratchUb, fullMask, (uint8_t)gRep,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();
        Sub<float, false>(scratchUb, onesFUb, scratchUb, fullMask, (uint8_t)gRep,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();
        Muls<float, false>(scratchUb, scratchUb, pinScore, fullMask, (uint8_t)gRep,
                           UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        Add<float, false>(groupMaxUb, groupMaxUb, scratchUb, fullMask, (uint8_t)gRep,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();

        // 3) group ids: gStart + j for real groups, -1 beyond (pooled pads).
        //    id' = id - (id+1)*isPad, isPad in {0,1}.
        int gStart = kvOffset / candBlockSize;
        Adds<int32_t, false>(idxVecUb, rampIUb, gStart, fullMask, (uint8_t)gRep,
                             UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        Adds<int32_t, false>(isPadSUb, rampIUb, -(groups - 1), fullMask, (uint8_t)gRep,
                             UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        Max<int32_t, false>(isPadSUb, isPadSUb, zeroSUb, fullMask, (uint8_t)gRep,
                            BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();
        Min<int32_t, false>(isPadSUb, isPadSUb, onesSUb, fullMask, (uint8_t)gRep,
                            BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();
        Adds<int32_t, false>(scratchS32Ub, idxVecUb, 1, fullMask, (uint8_t)gRep,
                             UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        Mul<int32_t, false>(scratchS32Ub, scratchS32Ub, isPadSUb, fullMask, (uint8_t)gRep,
                            BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();
        Sub<int32_t, false>(idxVecUb, idxVecUb, scratchS32Ub, fullMask, (uint8_t)gRep,
                            BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();

        // 4) vbitsort reads full SORT_BLOCK_SIZE pairs; pad the groupMax tail so no
        //    stale score enters the local sort (ids there are already -1).
        int pairLen = pairRepeat * SORT_BLOCK_SIZE;
        int gap = pairLen - paddedGroups;
        if (gap > 0) {
            // Bit-mask form: the element-granular base is not 32B-aligned, so a count
            // form would trip 507035; restore the full mask for the retained surfaces.
            uint64_t gapMask[2] = {((uint64_t)1 << (uint64_t)gap) - 1, 0};
            Duplicate(groupMaxUb[(uint32_t)paddedGroups], min, gapMask, 1, 1, 8);
            set_vector_mask((uint64_t)-1, (uint64_t)-1);
            PipeBarrier<PIPE_V>();
        }

        // 5) chunk-local group top-k (top candTopkBlocks groups).
        // Sort32; src1 uses idxVec's u32 view.
        Sort32(localPairsUb, groupMaxUb, idxVecU32, (int32_t)pairRepeat);
        PipeBarrier<PIPE_V>();
        // MrgSort helper: candLocal receives whichever buffer holds the merged run.
        __ubuf__ float *candLocal;
        MrgSort(localPairs, mrgScratch, pairRepeat, &candLocal, candTopkBlocks);
        PipeBarrier<PIPE_V>();
        uint32_t localLen = MIN(candTopkBlocks, (uint32_t)pairLen);

        uint32_t totalLen = localLen;
        if (isFirst) {
            // MrgSort cannot target mergeOut directly, so copy the chunk-local top-k to the
            // head. Raw byte copy, not float add: pad id -1 is NaN and NaN+0.0f canonicalizes
            // to 0x7FFFFFFF, re-writing every pad id.
            DataCopy(
                mergeOutUb, UbView(candLocal, groupsPerChunk * 2),
                DataCopyParams(1, (uint16_t)DIV_ROUND_UP(localLen * 2 * sizeof(float), BLOCK_SIZE),
                               0, 0));
            PipeBarrier<PIPE_V>();
        } else {
            // 6) merge with the previous chunks' relay. lastSort[1-curr] is dead (the
            //    position merge loads lastSort[curr]): stage there under its EVENT_ID2
            //    protocol; EVENT_ID4 keeps the position relay's E5 1:1.
            if (!*candFenceWaited) {
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
                *candFenceWaited = true;
            }
            uint32_t lastLen = MIN(candTopkBlocks, (uint32_t)(kvOffset / candBlockSize));
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID2 + (1 - curr));  // acquire `lastSort[1-curr]`
            // b32 primitive; dst's u32 view matches candidateRelay's dtype.
            LocalTensor<float> lastSortUb = UbView(lastSort[1 - curr], MAX_TOPK_NUM * 2);
            DataCopyPad(
                lastSortUb.ReinterpretCast<uint32_t>(),
                GmView(candidateRelay + (uint64_t)(tokenRowBase + idx) * 2 * candTopkBlocks),
                DataCopyExtParams(1, (uint32_t)(lastLen * 2 * sizeof(uint32_t)), 0, 0, 0),
                DataCopyPadExtParams<uint32_t>());
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2 + (1 - curr));
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID2 + (1 - curr));
            // Two-way MrgSort (validBits=0b11): unused ways bind src0 same-address views
            // (the validBit mask keeps the hardware from reading them); high lengths
            // stay 0, sortedNum not written (no S-pipe side effect).
            MrgSortSrcList<float> srcList(UbView(candLocal, groupsPerChunk * 2), lastSortUb,
                                          UbView(candLocal, groupsPerChunk * 2), lastSortUb);
            const uint16_t elementLengths[4] = {static_cast<uint16_t>(localLen),
                                                static_cast<uint16_t>(lastLen), 0, 0};
            uint32_t sortedNum[4];
            MrgSort(mergeOutUb, srcList, elementLengths, sortedNum, 0b11, 1);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID2 + (1 - curr));  // release `lastSort[1-curr]`
            PipeBarrier<PIPE_V>();
            totalLen = MIN(candTopkBlocks, localLen + lastLen);
        }

        if (isFinal) {
            // Pad to candTopkBlocks pairs with -1 so the emit's full-width restage reads
            // a self-describing row; pad scores are never read (the sort key is the id
            // half alone).
            if (totalLen < candTopkBlocks) {
                Duplicate<int32_t, false>(
                    UbView((__ubuf__ int32_t *)(mergeOut + totalLen * 2),
                           (candTopkBlocks - totalLen) * 2),
                    -1, fullMask, (uint8_t)DIV_ROUND_UP((candTopkBlocks - totalLen) * 2, calcPad),
                    (uint16_t)1, (uint8_t)8);
                PipeBarrier<PIPE_V>();
            }
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID7);  // V done writing mergeOut, MTE3 may read
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID7);
        // b32 primitive; mergeOut's u32 view matches candidateRelay's dtype.
        DataCopyPad(GmView(candidateRelay + (uint64_t)(tokenRowBase + idx) * 2 * candTopkBlocks),
                    UbView((__ubuf__ uint32_t *)mergeOut, (candTopkBlocks + groupsPerChunk) * 2),
                    DataCopyExtParams(
                        1,
                        (uint32_t)(((isFinal ? (uint64_t)candTopkBlocks : (uint64_t)totalLen) * 2 *
                                    sizeof(uint32_t))),
                        0, 0, 0));
        SetFlag<HardEvent::MTE3_V>(EVENT_ID7);
        // Drain immediately: the position vbitsort reuses mrgSortBuf1 (= mergeOut) the
        // moment this returns, and a held MTE3 read races it (observed: position-sort pairs
        // leaking into the relay row). The next emit drains at entry.
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID7);
        if (isFinal) {
            // the emit's MTE2 restage (after the position path) must see this write
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
        } else {
            *candRelayWritten = true;  // frame end releases the next chunk's merge
        }
    }

    // Mode 1 final: sort accumulated group ids ascending with -1 pads first (the mode-2
    // row contract), reusing the position final's dead buffers. totalSort (floats): pairs
    // [0,2W), keys [2W,3W), row out [3W,4W), W = candTopkBlocks. Sort key -f32(id): pads
    // (-1 -> +1.0) sort ahead of every real id; u32 reinterpret would read -1 as NaN.
    __aicore__ inline void CandidateEmit(int idx, int tokenRowBase, bool *candMte3Hold)
    {
        constexpr int calcPad = VECTOR_MAX_BYTESIZE / sizeof(float);
        uint32_t candTopkBlocks = this->candidateTopkBlocks;
        int wRep = DIV_ROUND_UP(candTopkBlocks, calcPad);
        int wRepX2 = wRep * 2;
        int wSortRep = DIV_ROUND_UP(candTopkBlocks, SORT_BLOCK_SIZE);
        // Same-address dtype views over the raw members: index0S32 (mrgSortBuf0's s32
        // face) feeds the s32->f32 Cast of the gathered ids; rowU32/rowS32 address the
        // totalSort tail [3W, 4W) row-out window.
        LocalTensor<float> totalSortUb = UbView(this->totalSort, MAX_TOPK_NUM * 4);
        LocalTensor<float> mrgSortBuf0Ub = UbView(this->mrgSortBuf0, MAX_INDEXER_KV_TILE_LEN * 2);
        LocalTensor<float> mrgSortBuf1Ub = UbView(this->mrgSortBuf1, MAX_INDEXER_KV_TILE_LEN * 2);
        LocalTensor<uint32_t> mrgSortBuf0U32 = mrgSortBuf0Ub.ReinterpretCast<uint32_t>();
        LocalTensor<int32_t> index0S32 =
            UbView((__ubuf__ int32_t *)mrgSortBuf0, MAX_INDEXER_KV_TILE_LEN * 2);
        LocalTensor<uint32_t> rowU32 =
            UbView((__ubuf__ uint32_t *)totalSort + 3 * candTopkBlocks, MAX_TOPK_NUM);
        LocalTensor<int32_t> rowS32 =
            UbView((__ubuf__ int32_t *)totalSort + 3 * candTopkBlocks, MAX_TOPK_NUM);
        if (*candMte3Hold) {
            // the previous emit deferred its trailing read of totalSort[3W, 4W); this
            // emit reuses the slot — drain before overwriting
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID7);
            *candMte3Hold = false;
        }
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);  // the final relay write is visible
        SetFlag<HardEvent::V_MTE2>(EVENT_ID7);      // position-final V reads of totalSort done
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID7);
        // b32 primitive; totalSort's u32 view matches candidateRelay's dtype.
        DataCopyPad(
            totalSortUb.ReinterpretCast<uint32_t>(),
            GmView(candidateRelay + (uint64_t)(tokenRowBase + idx) * 2 * candTopkBlocks),
            DataCopyExtParams(1, (uint32_t)(candTopkBlocks * 2 * sizeof(uint32_t)), 0, 0, 0),
            DataCopyPadExtParams<uint32_t>());
        SetFlag<HardEvent::MTE2_V>(EVENT_ID7);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID7);
        PipeBarrier<PIPE_V>();
        // Pattern 2 (odd lanes) extracts the (score, index) pairs' index payload into
        // mrgSortBuf0, dense dst under the pinned full-mask ambient; envelope (32 *
        // wRepX2) unchanged on both fork paths (arch rationale in kernel_macro.h).
#if defined(__DAV_C220_VEC__)
        GatherMask(mrgSortBuf0U32, totalSortUb.ReinterpretCast<uint32_t>(), (uint8_t)2,
                   (uint16_t)wRepX2);
#else  // __DAV_C310_VEC__
        GatherMask(UbView((__ubuf__ uint32_t *)mrgSortBuf0, 32 * (uint16_t)wRepX2),
                   UbView((__ubuf__ uint32_t *)totalSort, 64 * (uint16_t)wRepX2), (uint8_t)2,
                   (uint16_t)wRepX2);
#endif
        PipeBarrier<PIPE_V>();
        // Count envelopes as Level-0 (reads the full mask restored after the GatherMask).
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        Cast<float, int32_t, false>(totalSortUb[(uint32_t)(2 * candTopkBlocks)], index0S32,
                                    RoundMode::CAST_NONE, fullMask, (uint8_t)wRep,
                                    UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        Muls<float, false>(totalSortUb[(uint32_t)(2 * candTopkBlocks)],
                           totalSortUb[(uint32_t)(2 * candTopkBlocks)], -1.0f, fullMask,
                           (uint8_t)wRep, UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        // Sort32; src1 uses mrgSortBuf0's u32 view.
        Sort32(mrgSortBuf1Ub, totalSortUb[(uint32_t)(2 * candTopkBlocks)], mrgSortBuf0U32,
               (int32_t)wSortRep);
        PipeBarrier<PIPE_V>();
        // MrgSort helper: indexSorted receives whichever buffer holds the merged run.
        __ubuf__ float *indexSorted;
        MrgSort(this->mrgSortBuf1, this->mrgSortBuf0, wSortRep, &indexSorted, candTopkBlocks);
        PipeBarrier<PIPE_V>();
        // Same pattern-2 extraction into rowU32 (the totalSort tail [3W, 4W) row-out
        // window).
#if defined(__DAV_C220_VEC__)
        GatherMask(rowU32, UbView((__ubuf__ uint32_t *)indexSorted, MAX_INDEXER_KV_TILE_LEN * 2),
                   (uint8_t)2, (uint16_t)wRepX2);
#else  // __DAV_C310_VEC__
        GatherMask(UbView((__ubuf__ uint32_t *)rowU32.GetPhyAddr(), 32 * (uint16_t)wRepX2),
                   UbView((__ubuf__ uint32_t *)indexSorted, 64 * (uint16_t)wRepX2), (uint8_t)2,
                   (uint16_t)wRepX2);
#endif
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE3>(EVENT_ID7);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID7);
        // b32 primitive for the row emit; rowS32 matches candidates' dtype (signed -1
        // pads keep their semantics).
        DataCopyPad(GmView(candidates + (uint64_t)(tokenRowBase + idx) * candTopkBlocks), rowS32,
                    DataCopyExtParams(1, (uint32_t)(candTopkBlocks * sizeof(uint32_t)), 0, 0, 0));
        SetFlag<HardEvent::MTE3_V>(EVENT_ID7);
        *candMte3Hold = true;
    }

    // Mode 2: degrade non-candidate scores in mrgSortBuf0 to NEG_HUGE ahead of the position
    // sort (still above the FLOAT_MIN pads, so they may leak into the top-k as fillers);
    // no-op when every causal group fits. mrgSortBuf1 (free until the position vbitsort)
    // carries ramps+accumulators in [0, 5*groupsPerChunk), the isOut broadcast at 4096, and
    // the degrade temp reuses [0, 4096) once phase-A is dead.
    __aicore__ inline void RunCandidateMask(int idx, int tokenRowBase, int kvOffset, int validKvLen,
                                            int p0)
    {
        constexpr int calcPad = VECTOR_MAX_BYTESIZE / sizeof(float);
        constexpr float negHuge = -1e30f;  // native NEG_HUGE_F32
        constexpr float accInit = 1e30f;   // > any possible |group - candidate| distance
        uint32_t groupsPerChunk = this->candGroupsPerChunk;
        uint32_t candTopkBlocks = this->candidateTopkBlocks;
        int candBlockSize = (int)this->candidateBlockSize;
        int gRep = DIV_ROUND_UP(groupsPerChunk, calcPad);
        // Level-0 count-envelope conversions below read the entry-pinned full mask
        // (isSetMask=false).
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};

        // Use-site constant-position view over the raw mrgSortBuf0 member (the degrade
        // writes below target it); the mrgSortBuf1 family further down stays raw.
        LocalTensor<float> mrgSortBuf0Ub = UbView(this->mrgSortBuf0, MAX_INDEXER_KV_TILE_LEN * 2);

        int gTotal = (p0 + candBlockSize) /
                     candBlockSize;  // ceil((p0+1)/candBlockSize): groups in the row's causal span
        if (gTotal <= (int)candTopkBlocks) {
            return;  // source kept every group: no-op
        }
        GlobalTensor<int32_t> row =
            GmView(candidates + (uint64_t)(tokenRowBase + idx) * candTopkBlocks);

        int gStart = kvOffset / candBlockSize;
        int gEnd = (kvOffset + validKvLen + candBlockSize - 1) / candBlockSize;
        int lo = CandLowerBound(row, candTopkBlocks, gStart);
        int hi = CandLowerBound(row, candTopkBlocks, gEnd);
        int fullRepeat = validKvLen / calcPad;
        int remain = validKvLen % calcPad;
        if (hi <= lo) {
            // no candidate group intersects this chunk: every valid lane degrades
            if (fullRepeat > 0) {
                Duplicate<float, false>(mrgSortBuf0Ub, negHuge, fullMask, (uint8_t)fullRepeat,
                                        (uint16_t)1, (uint8_t)8);
                PipeBarrier<PIPE_V>();
            }
            if (remain > 0) {
                PipeBarrier<PIPE_V>();
                // Bit-mask form: the element-granular base is not 32B-aligned, so a
                // count form would trip 507035.
                uint64_t remainMask[2] = {((uint64_t)1 << (uint64_t)remain) - 1, 0};
                Duplicate(mrgSortBuf0Ub[(uint32_t)(fullRepeat * calcPad)], negHuge, remainMask, 1,
                          1, 8);
                set_vector_mask((uint64_t)-1, (uint64_t)-1);
                PipeBarrier<PIPE_V>();
            }
            return;
        }
        // The mrgSortBuf1 sub-buffer family below stays on raw-pointer arithmetic.
        __ubuf__ int32_t *rampI = (__ubuf__ int32_t *)mrgSortBuf1;
        __ubuf__ float *rampF = mrgSortBuf1 + groupsPerChunk;
        __ubuf__ float *dist = mrgSortBuf1 + 2 * groupsPerChunk;
        __ubuf__ float *acc = mrgSortBuf1 + 3 * groupsPerChunk;
        __ubuf__ float *onesF = mrgSortBuf1 + 4 * groupsPerChunk;
        __ubuf__ float *isOut = mrgSortBuf1 + 4096;
        __ubuf__ float *d = mrgSortBuf1;
        // Same-address views over the mrgSortBuf1 sub-buffer family.
        LocalTensor<int32_t> rampIUb = UbView(rampI, groupsPerChunk);
        LocalTensor<float> rampFUb = UbView(rampF, groupsPerChunk);
        LocalTensor<float> distUb = UbView(dist, groupsPerChunk);
        LocalTensor<float> accUb = UbView(acc, groupsPerChunk);
        LocalTensor<float> onesFUb = UbView(onesF, groupsPerChunk);
        LocalTensor<float> isOutUb = UbView(isOut, 4096);
        LocalTensor<float> dUb = UbView(d, 4096);
        Adds<int32_t, false>(
            rampIUb, UbView((__ubuf__ int32_t *)sortIndices, MAX_INDEXER_KV_TILE_LEN),
            -(int32_t)sortIndicesStart, fullMask, (uint8_t)gRep, UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        Cast<float, int32_t, false>(rampFUb, rampIUb, RoundMode::CAST_NONE, fullMask, (uint8_t)gRep,
                                    UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        Duplicate<float, false>(onesFUb, 1.0f, fullMask, (uint8_t)gRep, (uint16_t)1, (uint8_t)8);
        PipeBarrier<PIPE_V>();
        // per-group membership via min-distance over the in-range candidates in local
        // group space; acc[j] = 0 iff group j is a candidate, else 1 after the clamp.
        Duplicate<float, false>(accUb, accInit, fullMask, (uint8_t)gRep, (uint16_t)1, (uint8_t)8);
        PipeBarrier<PIPE_V>();
        for (int i = lo; i < hi; i++) {
            int cLocal = row.GetValue((uint32_t)i) - gStart;
            Duplicate<float, false>(distUb, (float)cLocal, fullMask, (uint8_t)gRep, (uint16_t)1,
                                    (uint8_t)8);
            PipeBarrier<PIPE_V>();
            Sub<float, false>(distUb, rampFUb, distUb, fullMask, (uint8_t)gRep,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            PipeBarrier<PIPE_V>();
            Abs<float, false>(distUb, distUb, fullMask, (uint8_t)gRep,
                              UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();
            Min<float, false>(accUb, accUb, distUb, fullMask, (uint8_t)gRep,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            PipeBarrier<PIPE_V>();
        }
        Min<float, false>(accUb, accUb, onesFUb, fullMask, (uint8_t)gRep,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();
        // broadcast to positions: posDist[8j+i] = acc[j] (isOut per position).
        // Brcb's entry ResetMask is a no-op under the full mask.
        Brcb(UbView((__ubuf__ uint32_t *)isOut, 4096),
             UbView((__ubuf__ uint32_t *)acc, groupsPerChunk), (uint8_t)(groupsPerChunk / 8),
             BrcbRepeatParams(1, 8));
        PipeBarrier<PIPE_V>();
        // degrade valid lanes: score += (NEG_HUGE - score) * isOut (== NEG_HUGE exactly).
        // Pad lanes keep FLOAT_MIN — they rank below degraded non-candidates.
        if (fullRepeat > 0) {
            Duplicate<float, false>(dUb, negHuge, fullMask, (uint8_t)fullRepeat, (uint16_t)1,
                                    (uint8_t)8);
            PipeBarrier<PIPE_V>();
            Sub<float, false>(dUb, dUb, mrgSortBuf0Ub, fullMask, (uint8_t)fullRepeat,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            PipeBarrier<PIPE_V>();
            Mul<float, false>(dUb, dUb, isOutUb, fullMask, (uint8_t)fullRepeat,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            PipeBarrier<PIPE_V>();
            Add<float, false>(mrgSortBuf0Ub, mrgSortBuf0Ub, dUb, fullMask, (uint8_t)fullRepeat,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            PipeBarrier<PIPE_V>();
        }
        if (remain > 0) {
            LocalTensor<float> scoresTail = mrgSortBuf0Ub[(uint32_t)(fullRepeat * calcPad)];
            LocalTensor<float> dTail = dUb[(uint32_t)(fullRepeat * calcPad)];
            LocalTensor<float> isOutTail = isOutUb[(uint32_t)(fullRepeat * calcPad)];
            // Bit-mask form (mask[0] = the low remain lanes). The four calls share the
            // window, so pin it once (set_vector_mask takes (high, low), the reverse of
            // the mask array order); the trailing full-mask restore line stays.
            uint64_t remainMask[2] = {((uint64_t)1 << (uint64_t)remain) - 1, 0};
            set_vector_mask(remainMask[1], remainMask[0]);
            Duplicate<float, false>(dTail, negHuge, remainMask, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            Sub<float, false>(dTail, dTail, scoresTail, remainMask, 1,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            PipeBarrier<PIPE_V>();
            Mul<float, false>(dTail, dTail, isOutTail, remainMask, 1,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            PipeBarrier<PIPE_V>();
            Add<float, false>(scoresTail, scoresTail, dTail, remainMask, 1,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            set_vector_mask((uint64_t)-1, (uint64_t)-1);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void RunAivTopk(const GlobalTensor<ScoreDtype> &scores,
                                      const GlobalTensor<uint32_t> &lastTopk, int queryLen,
                                      int kvOffset, int kvLen, uint32_t topK,
                                      const GlobalTensor<uint32_t> &topkIndices, int queryPosBase,
                                      int tokenRowBase, const GlobalTensor<uint32_t> &blockTable)
    {
        assert(kvLen <= MAX_INDEXER_KV_TILE_LEN && topK <= MAX_TOPK_NUM);
        constexpr float min = FLOAT_MIN;

        constexpr int calcPad = VECTOR_MAX_BYTESIZE / sizeof(float);
        int topKSortRepeat = DIV_ROUND_UP(topK, SORT_BLOCK_SIZE);
        uint32_t topKCalcRepeat = DIV_ROUND_UP(topK, calcPad);
        uint32_t topKCalcRepeatX2 = topKCalcRepeat * 2;
        // Count envelopes below convert to Level-0 isSetMask=false forms reading the
        // Run entry's pinned full mask; partial-window sites carry their own restore.
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};

        // Use-site constant-position views over the raw sort members (the ping-pong
        // windows and GM rows rebind per use).
        LocalTensor<float> mrgSortBuf0Ub = UbView(this->mrgSortBuf0, MAX_INDEXER_KV_TILE_LEN * 2);
        LocalTensor<float> mrgSortBuf1Ub = UbView(this->mrgSortBuf1, MAX_INDEXER_KV_TILE_LEN * 2);
        LocalTensor<float> totalSortUb = UbView(this->totalSort, MAX_TOPK_NUM * 4);
        LocalTensor<uint32_t> sortIndicesUb = UbView(this->sortIndices, MAX_INDEXER_KV_TILE_LEN);

        // The GM params arrive as GlobalTensor sub-views; alias the names the body uses.
        const GlobalTensor<ScoreDtype> &scoresGm = scores;

        int curr = 0;
        bool totalSortOnHold = false;
        bool lastChunkFenceWaited = false;
        bool candFenceWaited = false;  // candidate relay's cross-chunk flag drained once
        bool candMte3Hold = false;     // a candidate region has an outstanding MTE3 read
        bool candRelayWritten = false;
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);  // release `in[curr]`
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID2);  // release `lastSort[curr]`
        SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);  // release `out[curr]`
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        for (int idx = 0; idx < queryLen; idx++) {
            // Per-iteration constant-position views of the ping-pong windows; `curr`
            // flips at the loop tail.
            LocalTensor<WeightDtype> inUb = UbView(in[curr], MAX_INDEXER_KV_TILE_LEN);
            LocalTensor<float> lastSortUb = UbView(lastSort[curr], MAX_TOPK_NUM * 2);
            LocalTensor<uint32_t> outUb = UbView(out[curr], outElems);
            // p0 = KV-space causal boundary (token when ratio==1, compressed block when >1).
            int p0 = MapPosToKv(queryPosBase + idx);
            int validKvLen = MIN(p0 - kvOffset + 1, kvLen);  // per position valid kvLen
            if (p0 < (int32_t)topK || validKvLen <= 0) {     // dense, or the last chunk was final
                continue;
            }
            bool isFirst = kvOffset <= 0;
            bool isFinal = kvOffset + validKvLen > p0;
            int repeat = DIV_ROUND_UP(validKvLen, calcPad);
            int fullRepeat = validKvLen / calcPad;
            // vbitsort drops the index payload at repeat 1; keep repeat >= 2.
            int sortRepeat = DIV_ROUND_UP(validKvLen, SORT_BLOCK_SIZE);
            if (sortRepeat == 1) {
                sortRepeat = 2;
            }
            PipeBarrier<PIPE_V>();

            // prepare sortIndices for the current query position
            int32_t idxDiff = kvOffset - sortIndicesStart;
            if (idxDiff != 0) {
                sortIndicesStart = kvOffset;
                // s32 view feeds the running-offset Adds; count envelope as Level-0.
                LocalTensor<int32_t> sortIndicesS32 = sortIndicesUb.ReinterpretCast<int32_t>();
                Adds<int32_t, false>(sortIndicesS32, sortIndicesS32, idxDiff, fullMask,
                                     (uint8_t)sortIndicesRepeats, UnaryRepeatParams(1, 1, 8, 8));
            }

            // pad the tail of `mrgSortBuf0` (incoming scores) with `FLOAT_MIN`
            int sortLen = sortRepeat * SORT_BLOCK_SIZE;
            if (fullRepeat < repeat || sortLen > repeat * calcPad) {
                uint16_t repeatNum = sortLen / calcPad - fullRepeat + 1;
                // 256B-aligned base; count envelope as Level-0.
                Duplicate<float, false>(mrgSortBuf0Ub[(uint32_t)(fullRepeat * calcPad)], min,
                                        fullMask, (uint8_t)repeatNum, (uint16_t)1, (uint8_t)8);
                PipeBarrier<PIPE_V>();
            }

            // copy scores to in
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);  // acquire `in[curr]`
            if constexpr (std::is_same<Dtype, int8_t>::value) {
                for (int start = 0; start < validKvLen; start += blockSize) {
                    int count = MIN(int(blockSize), validKvLen - start);
                    uint32_t block =
                        blockTable.GetValue((uint32_t)((kvOffset + start) / blockSize));
                    // b16 primitive (same bytes); sub-window via operator[] offsets.
                    DataCopyPad(inUb[(uint32_t)start],
                                GmView(kScaleCache + (uint64_t)block * kScaleCacheStride),
                                DataCopyExtParams(1, (uint32_t)(count * sizeof(half)), 0, 0, 0),
                                DataCopyPadExtParams<half>());
                }
                // in[curr] is released before sorting; mrgSortBuf0 needs its own fence.
                SetFlag<HardEvent::V_MTE2>(EVENT_ID6);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID6);
                // b32 primitive (same bytes).
                DataCopyPad(mrgSortBuf0Ub, scoresGm[(uint32_t)(idx * tileSizeOfCachedKV)],
                            DataCopyExtParams(1, (uint32_t)(validKvLen * sizeof(float)), 0, 0, 0),
                            DataCopyPadExtParams<float>());
            } else {
                // DataCopyPad picks the align primitive by sizeof(Dtype).
                DataCopyPad(inUb, scoresGm[(uint32_t)(idx * tileSizeOfCachedKV)],
                            DataCopyExtParams(1, (uint32_t)(validKvLen * sizeof(Dtype)), 0, 0, 0),
                            DataCopyPadExtParams<Dtype>());
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);
            // Prepare FP32 scores.
            if constexpr (std::is_same<Dtype, int8_t>::value) {
                // f16->f32 up-cast: CAST_NONE is the only loss-free mode; Level-0 keeps
                // the count form's dst/src repeat strides (8 fp32 dst / 4 half src).
                Cast<float, WeightDtype, false>(mrgSortBuf1Ub, inUb, RoundMode::CAST_NONE, fullMask,
                                                (uint8_t)repeat, UnaryRepeatParams(1, 1, 8, 4));
                PipeBarrier<PIPE_V>();
                Mul<float, false>(mrgSortBuf0Ub, mrgSortBuf0Ub, mrgSortBuf1Ub, fullMask,
                                  (uint8_t)repeat, BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                // Restore the sort padding after DMA and rescaling.
                int remain = validKvLen % calcPad;
                if (remain != 0) {
                    PipeBarrier<PIPE_V>();
                    // Bit-mask form: mask[0] = bits[remain, 64) of the low 64 lanes
                    // (fp32 masks act on the low 64 only). Cannot fold to a count form:
                    // the element-granular base is not 32B-aligned and would trip 507035.
                    uint64_t tailMask[2] = {~(((uint64_t)1 << (uint64_t)remain) - 1), 0};
                    Duplicate(mrgSortBuf0Ub[(uint32_t)(fullRepeat * calcPad)], min, tailMask, 1, 1,
                              8);
                    // Level-0 Duplicate does not restore the mask; the retained
                    // surfaces (GatherMask/MrgSort) need it full, so restore here.
                    set_vector_mask((uint64_t)-1, (uint64_t)-1);
                }
            } else {
                ConvertInput(mrgSortBuf0Ub, inUb, fullRepeat, validKvLen % calcPad);
            }
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);  // release `in[curr]`

            // candidate pre-filter, between score staging and the position sort: mode 1
            // emits the top candidate groups, mode 2 degrades the rest to NEG_HUGE
            if (candidateMode == 1) {
                RunCandidateSource(idx, tokenRowBase, kvOffset, validKvLen, p0, isFirst, isFinal,
                                   curr, &candFenceWaited, &candMte3Hold, &candRelayWritten);
            } else if (candidateMode == 2) {
                RunCandidateMask(idx, tokenRowBase, kvOffset, validKvLen, p0);
            }

            PipeBarrier<PIPE_V>();
            Sort32(mrgSortBuf1Ub, mrgSortBuf0Ub, sortIndicesUb, (int32_t)sortRepeat);
            PipeBarrier<PIPE_V>();

            // sort local & last
            uint64_t totalSortLen = MIN(topK, validKvLen);
            // MrgSort helper: localSort receives whichever buffer holds the merged run.
            __ubuf__ float *localSort;
            if (isFirst) {
                if (totalSortOnHold) {
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);  // acquire `totalSort`
                    totalSortOnHold = false;
                }
                MrgSort(this->mrgSortBuf1, this->mrgSortBuf0, sortRepeat, &localSort, topK,
                        this->totalSort);
                // MrgSort can still return sort0 for a single repeat; downstream
                // unconditionally reads totalSort, so keep the fallback copy.
                if (localSort != this->totalSort) {
                    DataCopy(
                        totalSortUb, UbView(localSort, MAX_INDEXER_KV_TILE_LEN * 2),
                        DataCopyParams(
                            1, (uint16_t)DIV_ROUND_UP(topK * 2 * sizeof(float), BLOCK_SIZE), 0, 0));
                    PipeBarrier<PIPE_V>();
                }
            } else {
                MrgSort(this->mrgSortBuf1, this->mrgSortBuf0, sortRepeat, &localSort, topK);
                PipeBarrier<PIPE_V>();
                if (!lastChunkFenceWaited) {
                    if (kvSplit) {
                        WaitPrevCore();
                        resetPrevCore = 1;
                    } else {
                        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID5);
                    }
                    lastChunkFenceWaited = true;
                }
                // copy last intermediate sort results (score + index) to `lastSort[curr]`
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID2 + curr);  // acquire `lastSort[curr]`
                uint64_t lastSortLen = MIN(topK, kvOffset);
                // Mixed-dtype window: lastSort's u32 view keeps the DataCopyPad
                // same-dtype; b32 primitive (same bytes).
                DataCopyPad(
                    lastSortUb.ReinterpretCast<uint32_t>(), lastTopk[(uint32_t)(idx * 2 * topK)],
                    DataCopyExtParams(1, (uint32_t)(lastSortLen * 2 * sizeof(uint32_t)), 0, 0, 0),
                    DataCopyPadExtParams<uint32_t>());
                SetFlag<HardEvent::MTE2_V>(EVENT_ID2 + curr);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID2 + curr);
                if (totalSortOnHold) {
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);  // acquire `totalSort`
                    totalSortOnHold = false;
                }
                // Two-way MrgSort (validBits=0b11): unused ways bind src0 same-address
                // views (validBits keeps the hardware from reading them), high lengths 0,
                // sortedNum not written (no S-pipe side effect).
                MrgSortSrcList<float> srcList(
                    UbView(localSort, MAX_INDEXER_KV_TILE_LEN * 2), lastSortUb,
                    UbView(localSort, MAX_INDEXER_KV_TILE_LEN * 2), lastSortUb);
                const uint16_t elementLengths[4] = {static_cast<uint16_t>(totalSortLen),
                                                    static_cast<uint16_t>(lastSortLen), 0, 0};
                uint32_t sortedNum[4];
                MrgSort(totalSortUb, srcList, elementLengths, sortedNum, 0b11, 1);
                SetFlag<HardEvent::V_MTE2>(EVENT_ID2 + curr);  // release `lastSort[curr]`
                totalSortLen = MIN(topK, totalSortLen + lastSortLen);
            }
            PipeBarrier<PIPE_V>();

            // `totalSort`: merged topK results (score + index) for the current query position
            if (!isFinal) {
                // copy `totalSort` (intermediate score+index results) to GM; the next
                // chunk call of the same tile merges it back via `lastSort[curr]`
                SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
                totalSortOnHold = true;
                // Mixed-dtype window: totalSort's u32 view keeps the DataCopyPad
                // same-dtype; b32 primitive (same bytes).
                DataCopyPad(
                    lastTopk[(uint32_t)(idx * topK * 2)], totalSortUb.ReinterpretCast<uint32_t>(),
                    DataCopyExtParams(1, (uint32_t)(MIN(topK, totalSortLen) * 2 * sizeof(uint32_t)),
                                      0, 0, 0));
                SetFlag<HardEvent::MTE3_V>(EVENT_ID2);  // release `totalSort`
                if (idx == queryLen - 1) {
                    if (kvSplit) {
                        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
                        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
                        SetNextCore();
                    } else {
                        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID5);
                    }
                }
            } else {
                // Aggregate topK indices from totalSort, sort ascending. Pattern 2 (odd
                // lanes) extracts the pairs' index payload into mrgSortBuf0 (u32 view, the
                // same view the insertion sort below reads), dense dst.
                LocalTensor<uint32_t> mrgSortBuf0U32 = mrgSortBuf0Ub.ReinterpretCast<uint32_t>();
#if defined(__DAV_C220_VEC__)
                GatherMask(mrgSortBuf0U32, totalSortUb.ReinterpretCast<uint32_t>(), (uint8_t)2,
                           (uint16_t)topKCalcRepeatX2);
#else  // __DAV_C310_VEC__
                GatherMask(UbView((__ubuf__ uint32_t *)mrgSortBuf0Ub.GetPhyAddr(),
                                  32 * (uint16_t)topKCalcRepeatX2),
                           UbView((__ubuf__ uint32_t *)totalSortUb.GetPhyAddr(),
                                  64 * (uint16_t)topKCalcRepeatX2),
                           (uint8_t)2, (uint16_t)topKCalcRepeatX2);
#endif
                PipeBarrier<PIPE_V>();
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0 + curr);  // acquire `out[curr]`
                if (topKSortRepeat <= 1) {
                    // topK <= 32: vbitsort's tag lane is unreliable at repeat 1;
                    // MrgSort just aliases through, so use insertion sort.
                    SetFlag<HardEvent::V_S>(EVENT_ID0);
                    WaitFlag<HardEvent::V_S>(EVENT_ID0);
                    // GetPhyAddr derefs instead of GetValue: plain S-pipe UB loads
                    // without the __inout_pipe__(S) per-read handling; the V_S pair
                    // above orders the GatherMask data, the S_V pair below the stores.
                    for (uint32_t a = 1; a < topK; a++) {
                        uint32_t v = *(__ubuf__ uint32_t *)mrgSortBuf0U32.GetPhyAddr(a);
                        int32_t b = a - 1;
                        while (b >= 0 &&
                               *(__ubuf__ uint32_t *)mrgSortBuf0U32.GetPhyAddr((uint32_t)b) > v) {
                            mrgSortBuf0U32.SetValue(
                                (uint32_t)(b + 1),
                                *(__ubuf__ uint32_t *)mrgSortBuf0U32.GetPhyAddr((uint32_t)b));
                            b--;
                        }
                        mrgSortBuf0U32.SetValue((uint32_t)(b + 1), v);
                    }
                    SetFlag<HardEvent::S_V>(EVENT_ID0);
                    WaitFlag<HardEvent::S_V>(EVENT_ID0);
                    // Local->Local DataCopy (lenBurst in 32B blocks); the topK*128B copy
                    // overcopies 32x — out holds >= 2048 slots, so the garbage stays
                    // in-buffer (harmless).
                    DataCopy(outUb, mrgSortBuf0U32,
                             DataCopyParams(1, (uint16_t)(topK * sizeof(uint32_t)), 0, 0));
                } else {
                    // mrgSortBuf0: top k indices; totalSort: negated index scores
                    // (count envelope as Level-0).
                    Muls<float, false>(totalSortUb, mrgSortBuf0Ub, -1.0f, fullMask,
                                       (uint8_t)topKCalcRepeat, UnaryRepeatParams(1, 1, 8, 8));
                    // Score MrgSort returns ROUND_UP(topK, 32) entries; sink the
                    // extras so the index sort keeps the score-selected topK.
                    uint32_t topKAligned = topKSortRepeat * SORT_BLOCK_SIZE;
                    if (topK < topKAligned) {
                        SetFlag<HardEvent::V_S>(EVENT_ID0);
                        WaitFlag<HardEvent::V_S>(EVENT_ID0);
                        // `min` is a float local (no double template-instantiation trap).
                        for (uint32_t j = topK; j < topKAligned; j++) {
                            totalSortUb.SetValue(j, min);
                        }
                        SetFlag<HardEvent::S_V>(EVENT_ID0);
                        WaitFlag<HardEvent::S_V>(EVENT_ID0);
                    }
                    PipeBarrier<PIPE_V>();
                    // Sort32; src1 uses mrgSortBuf0's u32 view.
                    Sort32(mrgSortBuf1Ub, totalSortUb, mrgSortBuf0U32, (int32_t)topKSortRepeat);
                    PipeBarrier<PIPE_V>();
                    // MrgSort helper: indexSorted receives whichever buffer holds the
                    // merged run.
                    __ubuf__ float *indexSorted;
                    MrgSort(this->mrgSortBuf1, this->mrgSortBuf0, topKSortRepeat, &indexSorted,
                            topK);
                    PipeBarrier<PIPE_V>();
                    // Same pattern-2 extraction into out[curr]: dav_c220 form has zero
                    // mask side effects (src1 = same-address view); the dav_c310 squeeze
                    // exits with the full mask restored.
#if defined(__DAV_C220_VEC__)
                    GatherMask(
                        outUb,
                        UbView((__ubuf__ uint32_t *)indexSorted, MAX_INDEXER_KV_TILE_LEN * 2),
                        (uint8_t)2, (uint16_t)topKCalcRepeatX2);
#else  // __DAV_C310_VEC__
                    GatherMask(
                        UbView((__ubuf__ uint32_t *)out[curr], 32 * (uint16_t)topKCalcRepeatX2),
                        UbView((__ubuf__ uint32_t *)indexSorted, 64 * (uint16_t)topKCalcRepeatX2),
                        (uint8_t)2, (uint16_t)topKCalcRepeatX2);
#endif
                }
                PipeBarrier<PIPE_V>();
                if (packTail) {
                    if (kpool == 4 && topK == 512) {
                        // GLM's 512 pool ids become 2048 token ids. The sort buffers
                        // are dead here, so expand through them before overwriting out.
                        constexpr int32_t packedCount = 2048;
                        LocalTensor<int32_t> ramp = mrgSortBuf0Ub.ReinterpretCast<int32_t>();
                        LocalTensor<uint32_t> offsets = mrgSortBuf1Ub.ReinterpretCast<uint32_t>();
                        LocalTensor<int32_t> expanded = totalSortUb.ReinterpretCast<int32_t>();
                        Adds(ramp, sortIndicesUb.ReinterpretCast<int32_t>(),
                             -(int32_t)sortIndicesStart, packedCount);
                        PipeBarrier<PIPE_V>();
                        ShiftRight(offsets, ramp.ReinterpretCast<uint32_t>(), uint32_t(2),
                                   uint64_t(64), uint8_t(32), UnaryRepeatParams(1, 1, 8, 8));
                        PipeBarrier<PIPE_V>();
                        Muls(offsets.ReinterpretCast<int32_t>(), offsets.ReinterpretCast<int32_t>(),
                             int32_t(4), packedCount);
                        PipeBarrier<PIPE_V>();
                        Gather(expanded.ReinterpretCast<uint32_t>(), outUb, offsets, 0,
                               packedCount);
                        PipeBarrier<PIPE_V>();
                        Sub(ramp, ramp, offsets.ReinterpretCast<int32_t>(), packedCount);
                        PipeBarrier<PIPE_V>();
                        Muls(expanded, expanded, int32_t(4), packedCount);
                        PipeBarrier<PIPE_V>();
                        Add(expanded, expanded, ramp, packedCount);
                        PipeBarrier<PIPE_V>();
                        DataCopy(outUb, expanded.ReinterpretCast<uint32_t>(),
                                 DataCopyParams(1, packedCount * sizeof(uint32_t) / 32, 0, 0));
                    } else {
                        // Keep other pool widths on the existing scalar path. Raw UB
                        // derefs for the slot reads/writes (the tensor API's implicit
                        // S-pipe handling is redundant under the V_S pair above; the
                        // S_V pair below covers the stores).
                        SetFlag<HardEvent::V_S>(EVENT_ID0);
                        WaitFlag<HardEvent::V_S>(EVENT_ID0);
                        for (int32_t c = (int32_t)topK * (int32_t)kpool - 1; c >= 0; c--) {
                            uint32_t slot = out[curr][(uint32_t)c / kpool];
                            out[curr][(uint32_t)c] = slot * kpool + (uint32_t)(c % (int32_t)kpool);
                        }
                    }
                    SetFlag<HardEvent::V_S>(EVENT_ID0);
                    WaitFlag<HardEvent::V_S>(EVENT_ID0);
                    for (int32_t toff = 0; toff < (int32_t)kpool - 1; toff++) {
                        out[curr][topK * kpool + (uint32_t)toff] = 0xFFFFFFFFu;
                    }
                    BuildTail(outUb, queryPosBase + idx);
                    // Re-fill the 128-slot row padding per row; one-time init is
                    // overwritten by later aligned vector writes.
                    for (uint32_t c = outWidth; c < outStride; c++) {
                        out[curr][c] = 0xFFFFFFFFu;
                    }
                    SetFlag<HardEvent::S_V>(EVENT_ID0);
                    WaitFlag<HardEvent::S_V>(EVENT_ID0);
                }
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0 + curr);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0 + curr);
                // b32 primitive (same bytes).
                DataCopyPad(topkIndices[(uint32_t)(idx * outStride)], outUb,
                            DataCopyExtParams(1, outStride * sizeof(uint32_t), 0, 0, 0));
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0 + curr);  // release `out[curr]`
                if (candidateMode == 1) {
                    // final chunk: emit the candidate row from the accumulated top-k
                    CandidateEmit(idx, tokenRowBase, &candMte3Hold);
                }
            }
            curr = 1 - curr;
        }
        if (candRelayWritten) {
            // all relay rows of this chunk are complete; release the next chunk's wait
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
        }
        if (candMte3Hold) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID7);
        }
        if (totalSortOnHold) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
        }
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    }
#endif

    // Map token pos P to the KV-space causal boundary p0 (inclusive): ratio==1 gives
    // p0 = P; ratio>1 excludes the incomplete own block (p0 = (P+1)/ratio - 1, -1 = none).
    // Compare SIGNED: -1 promoted via uint32_t(topK) reads as "not dense", skipping the
    // row write.
    __aicore__ inline int32_t MapPosToKv(int32_t pos) const
    {
        if (compressRatio <= 1) {
            return pos;
        }
        return (pos + 1) / static_cast<int32_t>(compressRatio) - 1;
    }

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
    // packTail row epilogue: patch tail lanes into the template UB so each row
    // goes out in one MTE3 copy; scalar S-pipe GM stores race the next row copy
    // even across set/wait fences.
    __aicore__ inline int32_t BuildTail(LocalTensor<uint32_t> tmpl, int32_t pos)
    {
        int32_t tailStart = ((pos + 1) / (int32_t)kpool) * (int32_t)kpool;
        int32_t tailCol = MIN(tailStart, (int32_t)(topK * kpool));
        int32_t tailCount = pos + 1 - tailStart;
        for (int32_t toff = 0; toff < (int32_t)kpool - 1; toff++) {
            tmpl.SetValue((uint32_t)(tailCol + toff),
                          toff < tailCount ? (uint32_t)(tailStart + toff) : 0xFFFFFFFFu);
        }
        return tailCol;
    }

    // Restore the template lanes clobbered by the previous BuildTail.
    __aicore__ inline void RestorePrevTail(LocalTensor<uint32_t> tmpl)
    {
        if (lastTailCol < 0) {
            return;
        }
        for (int32_t toff = 0; toff < (int32_t)kpool - 1; toff++) {
            uint32_t col = (uint32_t)(lastTailCol + toff);
            tmpl.SetValue(col, col < topK * kpool ? col : 0xFFFFFFFFu);
        }
        lastTailCol = -1;
    }

    // Dense default-topk rows from the identity template (in-row fence pairs only).
    __aicore__ inline void StoreDefaultTopkRows(const GlobalTensor<uint32_t> &dst, int queryPosBase,
                                                int queryTaskLen)
    {
        LocalTensor<uint32_t> tmpl = UbView(this->defaultTopkIndices, outStride);
        for (int i = 0; i < queryTaskLen; i++) {
            if (MapPosToKv(queryPosBase + i) >= (int32_t)topK) {
                break;
            }
            if (packTail) {
                RestorePrevTail(tmpl);
                lastTailCol = BuildTail(tmpl, queryPosBase + i);
                SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
            }
            DataCopyPad(dst[(uint32_t)(i * (int32_t)outStride)], tmpl,
                        DataCopyExtParams(1, outStride * sizeof(uint32_t), 0, 0, 0));
            if (packTail) {
                SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
            }
        }
    }
#endif

    // Execute one (query tile, KV chunk) work item: AIC computes the chunk's scores and
    // notifies the block's AIVs via the CrossCoreSetFlag/WaitFlag (ffts) ping-pong; each
    // AIV subblock merges its half of the query rows. Shared by both partitioning modes.
    __aicore__ inline void RunTaskChunk(int batchIdx, int queryStart, int queryOffset,
                                        int queryTaskOffset, int queryTaskLen, int queryPosBase,
                                        const GlobalTensor<uint32_t> &blockTable, int kvOffset,
                                        int kvLen, int curr, const uint64_t *a2vSyncFlag,
                                        const uint64_t *v2aSyncFlag)
    {
#if defined(__DAV_C220_CUBE__) || defined(__DAV_C310_CUBE__)
        (void)queryPosBase;
        CrossCoreWaitFlag((uint16_t)v2aSyncFlag[curr]);
        // kvSplit deals a tile's chunks to different blocks, so every work item reloads
        // q/w into L1; the serial mode loads them once per tile, at its first chunk.
        if (kvSplit || kvOffset == 0) {
            uint32_t qOffset = queryTaskOffset * nHeads * headDim;
            // head weights tail-aligned at (weightCols - nHeads)
            uint32_t wOffset = queryTaskOffset * weightCols + (weightCols - nHeads);
            int nSize = queryTaskLen * nHeads;
            int nTotalBlockPad = ROUND_UP(nSize, NBLOCKSIZE);
            int wmSize = queryTaskLen;
            int wmBlockPad = ROUND_UP(wmSize, MBLOCKSIZE);

            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
            // copy q (queryTaskLen, nHeads, headDim) to L1
            CopyGmToL1Nd2Nz(ql1Buf, q[qOffset], nSize, headDim, headDim, nTotalBlockPad);
            // copy weight [queryTaskLen, nHeads] to L1; weightCols is the GM row pitch
            CopyGmToL1Nd2Nz(wl1Buf, weight[wOffset], wmSize, nHeads, weightCols, wmBlockPad);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
        }
        dbg_printf("block%d: {batch %d, query start loc %u, query [%u - %u), index k "
                   "[%u - %u)} use %d buf\n",
                   blockIdx, batchIdx, queryStart, queryOffset, queryOffset + queryTaskLen,
                   kvOffset, kvOffset + kvLen, curr);
        // Mode-2 route: cube scores ALL KV via the unmodified score-all path
        // (candidate-unaware); the AIV RunCandidateMask degrades non-candidates to
        // NEG_HUGE ahead of the position top-k.
        RunAicIndexerScores(queryTaskLen, blockTable, kvOffset, kvLen, scores[curr]);
        CrossCoreSetFlag<2, PIPE_FIX>((uint16_t)a2vSyncFlag[curr]);
#else
        int nWork = queryTaskLen;
        int nWorkPerCore = DIV_ROUND_UP(nWork, 2);
        int nWorkCurCore = nWorkPerCore;
        int nWorkStart = subBlockIdx * nWorkCurCore;
        if (nWorkStart + nWorkCurCore > nWork) {
            nWorkCurCore = nWork - nWorkStart;
        }
        // lastTopk rows are 2*topK wide, but packed output rows use outStride
        // (ROUND_UP(topK*kpool+kpool-1, 128) with packTail); the two strides differ.
        uint32_t lastTopkRow = queryTaskOffset + nWorkStart;
        CrossCoreWaitFlag((uint16_t)a2vSyncFlag[curr]);
        dbg_printf("block%d subblock%u: {batch %d, query start loc %u, query [%u - "
                   "%u), index k [%u - %u)} use %d buf\n",
                   blockIdx, subBlockIdx, batchIdx, queryStart, queryOffset + nWorkStart,
                   queryOffset + nWorkStart + nWorkCurCore, kvOffset, kvOffset + kvLen, curr);
        RunAivTopk(scores[curr][nWorkStart * tileSizeOfCachedKV],
                   GmView(lastTopkGm + (uint64_t)lastTopkRow * 2 * topK), nWorkCurCore, kvOffset,
                   kvLen, topK, GmView(topkIndicesGm + (uint64_t)lastTopkRow * outStride),
                   queryPosBase + nWorkStart, lastTopkRow, blockTable);
        CrossCoreSetFlag<2, PIPE_MTE2>((uint16_t)v2aSyncFlag[curr]);
#endif
    }

    __aicore__ inline void Run()
    {
        uint64_t flagIdx0 = 0;
        uint64_t flagIdx1 = 1;
        uint64_t flagIdx2 = 2;
        uint64_t flagIdx3 = 3;
        // CrossCoreSetFlag<2, PIPE_*> encodes the ffts config word internally
        // (ffts_cross_core_sync(pipe, 1 | 2<<4 | flag<<8)), so both sides carry plain
        // flag ids: a2v = AIC->AIV (scores done), v2a = AIV->AIC (merge done).
        uint64_t a2vSyncFlag[PINGPONG_BUF_NUM] = {flagIdx0, flagIdx1};
        uint64_t v2aSyncFlag[PINGPONG_BUF_NUM] = {flagIdx2, flagIdx3};
#if defined(__DAV_C220_CUBE__) || defined(__DAV_C310_CUBE__)
        // set_padding/set_nd_para are cube-side matmul builtins with no AscendC
        // equivalent in CANN 9.1 (same surface as attention/cxa/mla_v2); kept as-is.
        set_padding(0);
        SetAtomicNone();
        set_nd_para((uint64_t)1);
#elif defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
        SetAtomicNone();
        // The mask init stays: the surfaces below (MrgSort, Level-0 Cast, GatherMask/
        // DINTLV) do not manage the mask register mode, and Level-0 Duplicate only writes
        // the value — all rely on the entry's normal/full-mask state.
        set_mask_norm();
        set_vector_mask((uint64_t)-1, (uint64_t)-1);

        bool assignedDefaultTopk =
            !skipDenseTopk && blockIdx == block_num - 1 && subBlockIdx == AIV_TO_AIC - 1;
        uint64_t defaultTopkBytes = outStride * sizeof(uint32_t);
        if (assignedDefaultTopk) {
            // b32 primitive (same bytes).
            DataCopyPad(UbView(defaultTopkIndices, outStride), GmView(seqPositions),
                        DataCopyExtParams(1, (uint32_t)defaultTopkBytes, 0, 0, 0),
                        DataCopyPadExtParams<uint32_t>());
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            // The template is patched by PIPE_S scalar writes below and in BuildTail;
            // wait for the MTE2 load to land, else it overwrites the first row's patch.
            if (packTail) {
                SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
                // Cover the causal-tail placeholder and the 128-slot row padding;
                // BuildTail only patches the kpool-1 tail lanes.
                for (uint32_t c = topK * kpool; c < outStride; c++) {
                    defaultTopkIndices[c] = 0xFFFFFFFFu;
                }
            }
        }
        DataCopyPad(UbView(sortIndices, MAX_INDEXER_KV_TILE_LEN),
                    GmView(seqPositions + this->sortIndicesStart),
                    DataCopyExtParams(1, this->sortIndicesBytes, 0, 0, 0),
                    DataCopyPadExtParams<uint32_t>());
        SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID4);
#endif

        int queryTileSize = this->queryTileSize;

        int totalIdx = 0;
        int curr = 0;
#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
        CrossCoreSetFlag<2, PIPE_MTE2>((uint16_t)v2aSyncFlag[0]);
        CrossCoreSetFlag<2, PIPE_MTE2>((uint16_t)v2aSyncFlag[1]);
#endif
        for (int batchIdx = 0; batchIdx < batch; batchIdx++) {  // each loop handles one sequence
            // Raw GM scalar reads (valid on both the vec and cube passes).
            int queryLen = queryLens[batchIdx];
            int cachedLen = cachedLens[batchIdx];
            int queryStart = queryStartLoc[batchIdx];
            GlobalTensor<uint32_t> blockTable;
            blockTable.SetGlobalBuffer(blockTables + (uint64_t)batchIdx * blockTableStride);

            int queryNum = DIV_ROUND_UP(queryLen, queryTileSize);
            if (kvSplit) {
                // Chunk-level tasks: (tile, chunk) pairs dealt round-robin so idle blocks
                // join in; consecutive chunks chain through the cross-core relay. nKv =
                // completed KV blocks visible to the last query token; kCache holds one row
                // per block (compressed-block space when ratio>1, token space at ==1).
                int nKv = MapPosToKv(cachedLen + queryLen - 1) + 1;
                int kvNumMax = DIV_ROUND_UP(nKv, tileSizeOfCachedKV);
                int taskNum = queryNum * kvNumMax;
                for (int idx = 0; idx < taskNum;) {
                    int queryIdx = idx / kvNumMax;
                    int queryTaskLen = queryTileSize;
                    int queryOffset = queryIdx * queryTileSize;
                    if (queryOffset + queryTaskLen > queryLen) {
                        queryTaskLen = queryLen - queryOffset;
                    }
                    int queryTaskOffset = queryStart + queryOffset;
                    int queryPosBase = cachedLen + queryOffset;
                    int queryPosEnd = queryPosBase + queryTaskLen - 1;  // inclusive (token space)
                    int queryPosEndKvBound = MapPosToKv(queryPosEnd);
                    int kvIdx = idx % kvNumMax;
                    int kvOffset = kvIdx * tileSizeOfCachedKV;
#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
                    if (assignedDefaultTopk && kvOffset == 0 &&
                        MapPosToKv(queryPosBase) < (int32_t)topK) {
                        StoreDefaultTopkRows(
                            GmView(topkIndicesGm + (uint32_t)queryTaskOffset * outStride),
                            queryPosBase, queryTaskLen);
                    }
#endif
                    // skip dense tiles entirely or chunks past the tile's causal bound
                    if (queryPosEndKvBound < (int32_t)topK || queryPosEndKvBound < kvOffset) {
                        idx = NEXT_MULTIPLE(idx, kvNumMax);  // jump to the next query tile
                        continue;
                    }
                    int kvLen = MIN(tileSizeOfCachedKV, queryPosEndKvBound - kvOffset + 1);
                    idx++;
                    totalIdx++;  // only increase the global task index when the task is valid
                    if (totalIdx % block_num != block_idx) {
                        continue;
                    }
                    RunTaskChunk(batchIdx, queryStart, queryOffset, queryTaskOffset, queryTaskLen,
                                 queryPosBase, blockTable, kvOffset, kvLen, curr, a2vSyncFlag,
                                 v2aSyncFlag);
                    curr = 1 - curr;
                }
            } else {
                for (int queryIdx = 0; queryIdx < queryNum; queryIdx++) {
                    // each loop handles one (batch, query tile) task
                    int queryTaskLen = queryTileSize;
                    int queryOffset = queryIdx * queryTileSize;
                    if (queryOffset + queryTaskLen > queryLen) {
                        queryTaskLen = queryLen - queryOffset;
                    }
                    int queryTaskOffset = queryStart + queryOffset;
                    int queryPosBase = cachedLen + queryOffset;
                    int queryPosEnd = queryPosBase + queryTaskLen - 1;  // inclusive (token space)
                    // KV-space causal boundary for the tile's last token; gates the dense/skip
                    // check and kvLen so the tile never reads past the valid range. kCache is
                    // one row per block (compressed-block space when ratio>1), so the bound
                    // is in KV rows.
                    int queryPosEndKvBound = MapPosToKv(queryPosEnd);
#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
                    if (assignedDefaultTopk && MapPosToKv(queryPosBase) < (int32_t)topK) {
                        StoreDefaultTopkRows(
                            GmView(topkIndicesGm + (uint32_t)queryTaskOffset * outStride),
                            queryPosBase, queryTaskLen);
                        if (candidateMode == 1) {
                            // every dense candidate row is emitted exactly once here:
                            // all-dense tiles never reach RunAivTopk, and RunAivTopk
                            // skips dense rows up front (no per-chunk re-emit)
                            for (int i = 0; i < queryTaskLen; i++) {
                                int p0Row = MapPosToKv(queryPosBase + i);
                                if (p0Row >= (int32_t)topK) {
                                    break;
                                }
                                EmitDenseCandidates(i, queryTaskOffset, p0Row);
                            }
                        }
                    }
#endif
                    // skip dense tiles entirely (every token's causal boundary < topK)
                    if (queryPosEndKvBound < (int32_t)topK) {
                        continue;
                    }
                    totalIdx++;  // only increase the global task index when the task is valid
                    if (totalIdx % block_num != block_idx) {
                        continue;
                    }
                    // The owning block serially walks every KV chunk of this query tile,
                    // bounded by the causal boundary; AIC produces one chunk's scores and
                    // notifies the AIVs (ffts ping-pong), which merge the running topK
                    // locally — cores fully decoupled.
                    for (int kvOffset = 0; kvOffset <= queryPosEndKvBound;
                         kvOffset += tileSizeOfCachedKV) {
                        int kvLen = MIN(tileSizeOfCachedKV, queryPosEndKvBound - kvOffset + 1);
                        RunTaskChunk(batchIdx, queryStart, queryOffset, queryTaskOffset,
                                     queryTaskLen, queryPosBase, blockTable, kvOffset, kvLen, curr,
                                     a2vSyncFlag, v2aSyncFlag);
                        curr = 1 - curr;
                    }
                }
            }
        }
#if defined(__DAV_C220_CUBE__) || defined(__DAV_C310_CUBE__)
        CrossCoreWaitFlag((uint16_t)v2aSyncFlag[0]);
        CrossCoreWaitFlag((uint16_t)v2aSyncFlag[1]);
#else
        PipeBarrier<PIPE_ALL>();
        if (resetPrevCore) {
            ResetPrevCore();
        }
#endif
        PipeBarrier<PIPE_ALL>();
    }

private:
    // GM members keep the GlobalTensor form (a6d baseline; position is type-level, no
    // auto-sync channel); the scalar-read address book below keeps raw __gm__ pointers
    // rebound via GmView at each use site. candidates stays int32 (CandLowerBound's
    // signed -1 pad compares); candidateRelay uses a u32 face to match lastSort/
    // totalSort for same-dtype DataCopyPad.
    GlobalTensor<Dtype> q;
    GlobalTensor<Dtype> kCache;
    GlobalTensor<WeightDtype> weight;
    GlobalTensor<ScoreDtype> scores[PINGPONG_BUF_NUM];
    __gm__ half *kScaleCache;
    uint32_t kScaleCacheStride;
    __gm__ int32_t *setNextSync;
    __gm__ int32_t *waitPrevSync;
    __gm__ int32_t *queryStartLoc;
    __gm__ int32_t *queryLens;
    __gm__ int32_t *cachedLens;
    __gm__ uint32_t *blockTables;
    __gm__ uint32_t *lastTopkGm;
    __gm__ uint32_t *seqPositions;
    __gm__ uint32_t *topkIndicesGm;
    __gm__ int32_t *candidates;
    __gm__ uint32_t *candidateRelay;
    uint32_t nHeads;
    uint32_t headDim;
    uint32_t weightCols;
    uint32_t blockSize;
    uint32_t kCacheStride;
    uint32_t batch;
    uint32_t blockTableStride;
    uint32_t maxNumBlock;
    uint32_t topK;
    uint32_t tileSizeOfCachedKV;
    bool skipDenseTopk;
    uint32_t compressRatio;  // 1 = token-level KV; >1 = compressed-block-level KV
    int blockIdx;
    int subBlockIdx;
    int nextBlockIdx;
    int prevBlockIdx;
    uint32_t setNextGeneration;
    uint32_t waitPrevGeneration;
    int resetPrevCore;
    bool kvSplit;           // true: split to (tile, chunk) tasks with cross-core relay
    int queryTileSize;      // runtime tile override (Init); see Init's qTileOverride
    bool packTail = false;  // expand block indices to tokens + causal tail (see Init)
    bool reluQk = true;     // per-head ReLU in the AIC score fusion (see Init)
    uint32_t kpool = 0;
    uint32_t outWidth = 0;   // topK, or topK*kpool + kpool-1 when packTail
    uint32_t outStride = 0;  // GM row pitch in words; 128-slot-aligned when packTail
    // Candidate pre-filter state (two-level top-k level 1); see Init's param docs.
    uint32_t candidateMode = 0;
    uint32_t candidateTopkBlocks = 0;
    uint32_t candidateBlockSize = 0;
    uint32_t candGroupsPerChunk =
        0;  // MAX_INDEXER_KV_TILE_LEN / candidateBlockSize (512 @ candBlockSize 8)

#if defined(__DAV_C220_CUBE__) || defined(__DAV_C310_CUBE__)
    LocalTensor<Dtype> ql1Buf;                            // event 4
    LocalTensor<WeightDtype> wl1Buf;                      // event 4
    LocalTensor<Dtype> kl1Buf[PINGPONG_BUF_NUM];          // event 0/1
    LocalTensor<WeightDtype> kql1Buf[PINGPONG_BUF_NUM];   // event 2/3
    LocalTensor<Dtype> l0aBuf;                            // event 4
    LocalTensor<Dtype> l0bBuf[PINGPONG_BUF_NUM];          // event 0/1
    LocalTensor<WeightDtype> wl0aBuf[PINGPONG_BUF_NUM];   // event 2/3
    LocalTensor<WeightDtype> kql0bBuf[PINGPONG_BUF_NUM];  // event 2/3
    LocalTensor<MatDtype> qkl0cBuf[PINGPONG_BUF_NUM];     // event 0/1
    LocalTensor<float> l0cBuf[PINGPONG_BUF_NUM];          // event 2/3
    LocalTensor<float> batchScoreBuf;                     // batch banks, events 4/5
#elif defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
    // Sort/scoring UB slots keep raw __ubuf__ pointers (a6d form): member LocalTensor
    // objects wash the position into a runtime load, keeping the annotated wrappers'
    // position dispatch alive and arming --cce-auto-sync around every call. Use sites
    // rebuild constant-position views (UbView/GmView); dual-dtype faces (mrgSortBuf0
    // float+u32, sortIndices u32+int32, lastSort/totalSort u32) derive the same way;
    // raw-signature surfaces take the pointers directly.
    __ubuf__ WeightDtype *in[PINGPONG_BUF_NUM];
    __ubuf__ float *lastSort[PINGPONG_BUF_NUM];
    __ubuf__ uint32_t *out[PINGPONG_BUF_NUM];
    __ubuf__ float *mrgSortBuf0;
    __ubuf__ float *mrgSortBuf1;
    __ubuf__ float *totalSort;
    __ubuf__ uint32_t *sortIndices;
    __ubuf__ uint32_t *defaultTopkIndices;
    // Element counts for the use-site UbView bindings (out windows cover the
    // legacy MAX_TOPK_NUM-wide contract too).
    uint32_t outElems = 0;
    // Only the dense template persists across rows. Sparse output uses a separate UB.
    int32_t lastTailCol = -1;
    uint32_t sortIndicesStart = 0;
    uint32_t sortIndicesBytes = 32;
    uint32_t sortIndicesRepeats = 1;
#endif
};

#define INDEXER_TOPK_FUNC_DEFINE(dtype)                                                           \
    extern "C" __global__ __aicore__ void indexer_topk_##dtype(                                   \
        GM_ADDR q, GM_ADDR kCache, GM_ADDR weight, GM_ADDR queryStartLoc, GM_ADDR queryLens,      \
        GM_ADDR cachedLens, GM_ADDR blockTables, GM_ADDR scores, GM_ADDR lastTopk,                \
        GM_ADDR seqPositions, GM_ADDR topkIndices, GM_ADDR sync, uint32_t kCacheStride,           \
        uint32_t nHeads, uint32_t headDim, uint32_t blockSize, uint32_t batch,                    \
        uint32_t blockTableStride, uint32_t maxNumBlock, uint32_t topK, uint8_t skipDenseTopk,    \
        uint32_t compressRatio, uint32_t weightCols, uint8_t kvSplit, uint8_t qTileOverride,      \
        uint8_t packTail, uint8_t reluQk, uint32_t outStride, GM_ADDR candidates,                 \
        GM_ADDR candidateRelay, uint32_t candidateMode, uint32_t candidateTopkBlocks,             \
        uint32_t candidateBlockSize)                                                              \
    {                                                                                             \
        IndexerTopK<dtype, float, dtype, dtype> op;                                               \
        op.Init(q, kCache, weight, queryStartLoc, queryLens, cachedLens, blockTables, scores,     \
                lastTopk, seqPositions, topkIndices, sync, kCacheStride, nHeads, headDim,         \
                blockSize, batch, blockTableStride, maxNumBlock, topK, skipDenseTopk, nullptr, 0, \
                compressRatio, weightCols, kvSplit, qTileOverride, packTail, reluQk, outStride,   \
                candidates, candidateRelay, candidateMode, candidateTopkBlocks,                   \
                candidateBlockSize);                                                              \
        op.Run();                                                                                 \
    }

#define INDEXER_TOPK_C8_FUNC_DEFINE(dtype)                                                        \
    extern "C" __global__ __aicore__ void indexer_topk_##dtype(                                   \
        GM_ADDR q, GM_ADDR k_cache, GM_ADDR weight, GM_ADDR query_start_loc, GM_ADDR query_lens,  \
        GM_ADDR cached_lens, GM_ADDR block_tables, GM_ADDR scores, GM_ADDR last_topk,             \
        GM_ADDR seq_positions, GM_ADDR topk_indices, GM_ADDR sync, uint32_t k_cache_stride,       \
        uint32_t heads, uint32_t dim, uint32_t block_size, uint32_t batch,                        \
        uint32_t block_table_stride, uint32_t max_blocks, uint32_t topk, uint8_t skip_dense_topk, \
        GM_ADDR k_scale_cache, uint32_t k_scale_cache_stride, uint32_t compress_ratio,            \
        uint32_t weight_cols, uint8_t kvSplit, uint8_t q_tile_override, uint8_t pack_tail,        \
        uint8_t relu_qk, uint32_t out_stride, GM_ADDR candidates, GM_ADDR candidateRelay,         \
        uint32_t candidate_mode, uint32_t candidate_topk_blocks, uint32_t candidate_block_size)   \
    {                                                                                             \
        IndexerTopK<dtype, int32_t, half, float> op;                                              \
        op.Init(q, k_cache, weight, query_start_loc, query_lens, cached_lens, block_tables,       \
                scores, last_topk, seq_positions, topk_indices, sync, k_cache_stride, heads, dim, \
                block_size, batch, block_table_stride, max_blocks, topk, skip_dense_topk,         \
                k_scale_cache, k_scale_cache_stride, compress_ratio, weight_cols, kvSplit,        \
                q_tile_override, pack_tail, relu_qk, out_stride, candidates, candidateRelay,      \
                candidate_mode, candidate_topk_blocks, candidate_block_size);                     \
        op.Run();                                                                                 \
    }
