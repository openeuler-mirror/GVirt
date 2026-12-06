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

    // Hybrid partitioning, decided before launch by the host (auto_tuner's
    // PickIndexerKvSplit) and passed down through the `kvSplit` launch parameter:
    // `kvSplit=0` - one task = one (batch, query tile); the owning block walks all KV
    // chunks sequentially, `lastTopk` stays core-local (MTE3->MTE2 fence, no sync flags).
    // `kvSplit=1` - the sparse (tile, chunk) tasks cannot fill all blocks, so tasks split
    // to (tile, chunk) granularity again and blocks relay the running topK across cores
    // through the `sync` GM flags (software ring).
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
        // Packed pages: scale pool's own block stride; dense (stride 0/blockSize)
        // → flat addressing via MAX.
        this->kScaleCacheStride = MAX(kScaleCacheStride, blockSize);
        // GM address book: raw __gm__ pointers, rebound via GmView at each use
        // site (the a6d form; scalar reads via GetValue and the DataCopyPad
        // windows below).
        this->queryStartLoc = (__gm__ int32_t *)queryStartLoc;
        this->queryLens = (__gm__ int32_t *)queryLens;
        this->cachedLens = (__gm__ int32_t *)cachedLens;
        this->blockTables = (__gm__ uint32_t *)blockTables;
        this->lastTopk = (__gm__ uint32_t *)lastTopk;
        this->seqPositions = (__gm__ uint32_t *)seqPositions;
        this->topkIndices = (__gm__ uint32_t *)topkIndices;
        // kScaleCache may be null for the non-C8 instantiations; the pointer is
        // never dereferenced there (int8-only path).
        this->kScaleCache = (__gm__ half *)kScaleCache;
        this->nHeads = nHeads;
        this->headDim = headDim;
        // weight row pitch; head weights tail-align at (weightCols - nHeads), so guard
        // against uint32 underflow for callers that bypass host validation.
        assert(weightCols >= nHeads);
        this->weightCols = weightCols;
        this->blockSize = blockSize;
        this->kCacheStride = MAX(kCacheStride, blockSize * headDim);
        this->batch = batch;
        this->blockTableStride = blockTableStride;
        this->maxNumBlock = maxNumBlock;
        this->topK = topK;
        // 0 = compile-time default; clamped to the macro because L1 staging
        // (ql1Buf/wl1Buf) is macro-sized at build time.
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
        // MIX_AIC_1_2 kernel: block_idx/block_num stay raw CCE builtins. The
        // AscendC block-id API flattens subblocks on the AIV (get_block_idx() *
        // get_subblockdim() + get_subblockid()) while the AIC sees the raw value,
        // so swapping them breaks the task split and the ffts cross-core relay.
        // GetSubBlockIdx() returns the raw subblock id (1:1 with get_subblockid).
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
        // Candidate pre-filter (two-level top-k level 1, V4.1): mode 1 emits a -1-padded
        // ascending group-ID row per query token into `candidates`; mode 2 reads it back
        // to mask non-candidate scores. `candidateRelay` carries mode 1's running group
        // topk across KV chunks (the candidates analogue of lastTopk). Mode 0 touches
        // neither pointer.
        this->candidateMode = candidateMode;
        this->candidateTopkBlocks = candidateTopkBlocks;
        this->candidateBlockSize = candidateBlockSize;
        this->candGroupsPerChunk =
            candidateBlockSize > 0 ? MAX_INDEXER_KV_TILE_LEN / candidateBlockSize : 0;
        // candidates keeps int32 (CandLowerBound's signed -1 pad compares);
        // candidateRelay uses a u32 face to match lastSort/totalSort's u32 faces
        // for the score+index pair DataCopyPad (same dtype on both faces). Null
        // pointers follow the kScaleCache precedent (never read in mode 0).
        this->candidates = (__gm__ int32_t *)candidates;
        this->candidateRelay = (__gm__ uint32_t *)candidateRelay;

#if defined(__DAV_C220_CUBE__) || defined(__DAV_C310_CUBE__)
        /*
         * scores = k * q
         *     m: cachedTokens, n: queryLen * nHeads, k: headDim
         *     m0: blockSize, n0: nHeads, k0: headDim
         * index_scores = weights * scores
         *     m: queryLen, n: cachedTokens, k: nHeads
         *     m0: 16, n0: blockSize, k0: nHeads
         */
        // Consider L0C capacity, limit heads and blockSize
        assert(nHeads <= 64 && blockSize <= 128);
        assert(headDim <= 256 / sizeof(Dtype));
        constexpr uint32_t wsm0 = MBLOCKSIZE;
        uint64_t off = 0;
        uint64_t kl1Size = blockSize * headDim * sizeof(Dtype);
        for (int i = 0; i < PINGPONG_BUF_NUM; i++) {
            kl1Buf[i].address_.logicPos = static_cast<uint8_t>(TPosition::A1);
            kl1Buf[i].address_.bufferAddr = reinterpret_cast<uint64_t>(off);
            off += kl1Size;
        }

        uint64_t kql1Size = blockSize * nHeads * sizeof(WeightDtype);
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
        uint64_t kql0aSize = blockSize * headDim * sizeof(Dtype);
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

        uint64_t wsl0bSize = blockSize * nHeads * sizeof(WeightDtype);
        for (int i = 0; i < PINGPONG_BUF_NUM; i++) {
            kql0bBuf[i].address_.logicPos = static_cast<uint8_t>(TPosition::B2);
            kql0bBuf[i].address_.bufferAddr = reinterpret_cast<uint64_t>(off);
            off += wsl0bSize;
        }

        off = 0;
        uint64_t qkl0cSize = blockSize * nHeads * sizeof(MatDtype);
        for (int i = 0; i < PINGPONG_BUF_NUM; i++) {
            qkl0cBuf[i].address_.logicPos = static_cast<uint8_t>(TPosition::CO1);
            qkl0cBuf[i].address_.bufferAddr = reinterpret_cast<uint64_t>(off);
            off += qkl0cSize;
        }
        uint64_t scoresSize = wsm0 * blockSize * sizeof(float);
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
        // totalSort use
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
        // packTail rows are wider than MAX_TOPK_NUM (topK*kpool + kpool-1) and are
        // copied at the 128-slot-aligned outStride, so the template must cover the
        // full stride, not just outWidth.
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
        // mrgSortBuf0 hosts a GatherMask src0 (the MrgSort output indexSorted
        // can land here) — grow the top-down region from the
        // UB_GATHERMASK_GUARD line (conservative headroom, kernel_macro.h).
        uint64_t invoff =
            UB_SIZE - UB_GATHERMASK_GUARD -
            ROUND_UP(MAX_INDEXER_KV_TILE_LEN * 2 * sizeof(float), UB_BANKGROUP_ROW_SIZE);
        // Raw pointer (float face = scores / vmuls src); the uint32 view
        // (vbitsort index payload / insertion-sort scalar accesses) is derived at
        // the call sites via ReinterpretCast.
        this->mrgSortBuf0 = reinterpret_cast<__ubuf__ float *>(invoff);
        assert(off <= invoff);
#endif
    }

    // ---- cross-core relay (kvSplit=1 only): software ring over the `sync` GM flags ----
    // The 4B sync scratch deliberately reuses the dead totalSort[0] window at UB
    // address 0: callers drain totalSort to GM (and fence MTE3->S) before
    // SetNextCore/ResetPrevCore, and the next task rewrites totalSort before
    // reading it. Same address, same 4B access width as the legacy pointer.
    __aicore__ inline void SetNextCore()
    {
        LocalTensor<int32_t> val(TPosition::VECCALC, 0, 1);
        dbg_printf("block%d subblock%u set block%d subblock%u %u\n", blockIdx, subBlockIdx,
                   nextBlockIdx, subBlockIdx, setNextGeneration);
        val.SetValue(0, (int32_t)setNextGeneration);
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        // align_b16 form: DataCopyPad lands the b32 primitive for a 4-byte element
        // (same bytes). The view is built here (constant position; GmView lives in
        // the VEC-only kernel_macro.h section, and this relay compiles on cube too).
        GlobalTensor<int32_t> setNextSyncV;
        setNextSyncV.SetGlobalBuffer(setNextSync);
        DataCopyPad(setNextSyncV, val, DataCopyExtParams(1, sizeof(int32_t), 0, 0, 0));
        PipeBarrier<PIPE_ALL>();
        setNextGeneration++;
    }

    __aicore__ inline void WaitPrevCore()
    {
        LocalTensor<int32_t> val(TPosition::VECCALC, 0, 1);
        dbg_printf("block%d subblock%u wait block%d subblock%u %u\n", blockIdx, subBlockIdx,
                   prevBlockIdx, subBlockIdx, waitPrevGeneration);
        // Spin/poll read: raw deref (cross-core generation poll, same shape
        // as ring_sync). The in-loop MTE2_S pair is what orders each
        // reload; the 2-rank A/B retest found the raw form
        // equal-or-faster vs GetValue.
        do {
            // align_b16 form (GM->UB): DataCopyPad lands the b32 primitive (same
            // bytes). The view is built per poll (constant position; GmView lives
            // in the VEC-only kernel_macro.h section).
            GlobalTensor<int32_t> waitPrevSyncV;
            waitPrevSyncV.SetGlobalBuffer(waitPrevSync);
            DataCopyPad(val, waitPrevSyncV, DataCopyExtParams(1, sizeof(int32_t), 0, 0, 0),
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
        // align_b16 form: DataCopyPad lands the b32 primitive (same bytes). The
        // view is built here (constant position; GmView lives in the VEC-only
        // kernel_macro.h section).
        GlobalTensor<int32_t> waitPrevSyncV;
        waitPrevSyncV.SetGlobalBuffer(waitPrevSync);
        DataCopyPad(waitPrevSyncV, val, DataCopyExtParams(1, sizeof(int32_t), 0, 0, 0));
    }

#if defined(__DAV_C220_CUBE__) || defined(__DAV_C310_CUBE__)
    __aicore__ inline void RunAicIndexerScores(int queryLen,
                                               const GlobalTensor<uint32_t> &blockTable,
                                               int kvOffset, int kvLen,
                                               GlobalTensor<ScoreDtype> scores)
    {
        constexpr int kBlockSize = 32 / sizeof(Dtype);
        int mIdxStart = kvOffset / blockSize;
        int mLoop = DIV_ROUND_UP(kvLen, blockSize);
        int mSize = blockSize;
        int mBlockPad = ROUND_UP(mSize, MBLOCKSIZE);
        int mBlockNum = mBlockPad / MBLOCKSIZE;
        int nSize = queryLen * nHeads;
        int nTotalBlockPad = ROUND_UP(nSize, NBLOCKSIZE);
        int nBlockPad = ROUND_UP(nHeads, NBLOCKSIZE);
        int nBlockNum = nBlockPad / NBLOCKSIZE;
        int kBlockNum = headDim / kBlockSize;

        int wmSize = queryLen;
        int wmBlockPad = ROUND_UP(wmSize, MBLOCKSIZE);
        int wnSize = blockSize;
        int wnBlockPad = ROUND_UP(wnSize, NBLOCKSIZE);
        int wnBlockNum = wnBlockPad / NBLOCKSIZE;
        constexpr int weightBlockSize = 32 / sizeof(WeightDtype);
        int wkBlockNum = nHeads / weightBlockSize;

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
        // do queryTileSize's QK^T * weight
        for (int mIdx = 0; mIdx < mLoop; mIdx++) {  // kvLen
            int mOffset = mIdx * blockSize;
            if (mOffset + mSize > kvLen) {
                mSize = kvLen - mOffset;
                mBlockPad = ROUND_UP(mSize, MBLOCKSIZE);
                mBlockNum = mBlockPad / MBLOCKSIZE;
                wnSize = mSize;
                wnBlockPad = ROUND_UP(wnSize, NBLOCKSIZE);
                wnBlockNum = wnBlockPad / NBLOCKSIZE;
            }

            // copy k (blockSize, headDim) to L1
            uint32_t block = blockTable.GetValue((uint32_t)(mIdx + mIdxStart));
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0 + kPingpong);
            CopyGmToL1Nd2Nz(kl1Buf[kPingpong], kCache[(uint64_t)block * kCacheStride], mSize,
                            headDim, headDim, mBlockPad);

            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0 + kPingpong);
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0 + kPingpong);

            // copy k (blockSize, headDim) to L0A
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
            CopyToL0ACol(l0aBuf, kl1Buf[kPingpong], mBlockNum, 0, kBlockNum);
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0 + kPingpong);
            SetFlag<HardEvent::MTE1_M>(EVENT_ID4);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID4);

            if (queryLen != 0) {
                // copy q (heads, headDim) to L0B
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID0 + curr);
                CopyToL0BCol(l0bBuf[curr], ql1Buf, nBlockNum, 0, kBlockNum, nTotalBlockPad);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID0 + curr);

                // copy weight (1, nHeads) to L0A
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID2 + curr);
                CopyToL0ACol(wl0aBuf[curr], wl1Buf, 1, 0, wkBlockNum, wmBlockPad);

                // mmad qk (blockSize, nHeads)
                WaitFlag<HardEvent::MTE1_M>(EVENT_ID0 + curr);
                WaitFlag<HardEvent::FIX_M>(EVENT_ID0 + curr);
                CalMmad(qkl0cBuf[curr], l0aBuf, l0bBuf[curr], mBlockPad, nBlockPad, headDim, true);
                if (mBlockNum * nBlockNum < 10) {
                    PipeBarrier<PIPE_M>();
                }
                SetFlag<HardEvent::M_MTE1>(EVENT_ID0 + curr);

                SetFlag<HardEvent::M_FIX>(EVENT_ID0 + curr);
                WaitFlag<HardEvent::M_FIX>(EVENT_ID0 + curr);

                // copy qk (blockSize, nHeads) from L0C to L1 with ReLU filter.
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
                    // copy q (heads, headDim) to L0B
                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID0 + next);
                    CopyToL0BCol(l0bBuf[next], ql1Buf[(q + 1) * nHeads * kBlockSize], nBlockNum, 0,
                                 kBlockNum, nTotalBlockPad);
                    SetFlag<HardEvent::MTE1_M>(EVENT_ID0 + next);

                    // copy weight (1, nHeads) to L0A
                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID2 + next);
                    CopyToL0ACol(wl0aBuf[next], wl1Buf[(q + 1) * weightBlockSize], 1, 0, wkBlockNum,
                                 wmBlockPad);

                    // mmad qk (blockSize, nHeads)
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

                    // copy qk (blockSize, nHeads) from L0C to L1 with ReLU filter.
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

                // copy qk (blockSize, nHeads) to L0B
                CopyToL0BCol(kql0bBuf[curr], kql1Buf[curr], wnBlockNum, 0, wkBlockNum);
                SetFlag<HardEvent::MTE1_FIX>(EVENT_ID2 + curr);

                SetFlag<HardEvent::MTE1_M>(EVENT_ID2 + curr);
                WaitFlag<HardEvent::MTE1_M>(EVENT_ID2 + curr);

                // mmad scores (1, blockSize)
                WaitFlag<HardEvent::FIX_M>(EVENT_ID2 + curr);
                CalMmad(l0cBuf[curr], wl0aBuf[curr], kql0bBuf[curr], MBLOCKSIZE, wnBlockPad, nHeads,
                        true);
                SetFlag<HardEvent::M_MTE1>(EVENT_ID2 + curr);
                if (wnBlockNum < 10) {
                    PipeBarrier<PIPE_M>();
                }

                SetFlag<HardEvent::M_FIX>(EVENT_ID2 + curr);
                WaitFlag<HardEvent::M_FIX>(EVENT_ID2 + curr);

                // copy scores (1, blockSize) from L0C to GM
                CopyToGm(scores[q * tileSizeOfCachedKV + mOffset], l0cBuf[curr], 1, mSize,
                         MBLOCKSIZE, tileSizeOfCachedKV);
                SetFlag<HardEvent::FIX_M>(EVENT_ID2 + curr);
                curr = 1 - curr;
            }
            SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
            kPingpong = 1 - kPingpong;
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
    // ---- candidate pre-filter (two-level top-k level 1, V4.1) ----
    // Mode 1 follows the reference's select_candidate_blocks: group-max the scores by
    // candidateBlockSize, pin the causal-boundary group, keep the top candidateTopkBlocks.
    // Mode 2 degrades non-candidate scores to NEG_HUGE — above the FLOAT_MIN pads, so they
    // leak into the top-k as fillers (the reference's where(...) behavior).
    // NegHuge/pin/accInit stay locals: the CCE front-end mishandles static constexpr float members.

    // First index in [0, n) of the ascending, -1-padded candidate row with value >= key.
    // Reads GM scalarly: O(log n) + in-range lanes per row; no UB big enough to stage a full
    // row is free (the position sort owns the big buffers).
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

    // Mode 1, dense rows (p0 < topK): every causal group fits the budget, so the row is
    // [-1 x (candTopkBlocks-gTotal), 0..gTotal) built as clamp(ramp - (candTopkBlocks-gTotal),
    // -1) — no sort machinery. Full-width ops from 2048B-aligned bases: a vadds landing at
    // candTopkBlocks-gTotal lanes would misalign VEC for gTotal % 8 != 0. mrgSortBuf1 is
    // dead at both call sites; the write drains its MTE3 read immediately.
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
        // Count forms' wRep x 64-lane full envelopes as Level-0 (isSetMask=false):
        // the mask register is pinned full at the Run entry and nothing in between
        // re-programs it, so the false forms read the same window without the
        // per-call count-mask dance.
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

    // Mode 1, sparse rows: pool the staged FP32 scores (mrgSortBuf0) into group maxima,
    // pin the causal-boundary group to FLT_MAX, mark out-of-range ids -1, run the
    // chunk-local group top-k, and merge with the previous chunks' relay into the GM relay
    // every chunk (the position path reuses mrgSortBuf1 right after, so GM is the only
    // surviving accumulator). Pooled/id writes are pure vector arithmetic: scalar UB
    // stores are not ordered against V-pipe reads.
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
            // path's sortRepeat guard); Step 4's gap pad fills the widened tail.
            pairRepeat = 2;
        }

        // mrgSortBuf1 (32KB) is free between this row's score staging and position vbitsort.
        // Layout (floats): [0, 10*groupsPerChunk) group work vectors, sort pairs + MrgSort
        // scratch at 10*groupsPerChunk; the merge output overwrites the head once the work
        // vectors die ((candTopkBlocks+groupsPerChunk)*2 = 10*groupsPerChunk at candBlockSize
        // 8 / candTopkBlocks 2048 — the op-level gates pin this layout). The sub-buffer
        // family below and the raw-signature MrgSort stay on __ubuf__ pointer arithmetic
        // over the raw member.
        __ubuf__ float *groupMax = mrgSortBuf1;  // pooled group maxima
        __ubuf__ int32_t *idxVec = (__ubuf__ int32_t *)(mrgSortBuf1 + groupsPerChunk);  // group ids
        __ubuf__ int32_t *rampI =
            (__ubuf__ int32_t *)(mrgSortBuf1 + 2 * groupsPerChunk);  // local group ramp
        __ubuf__ float *rampF = mrgSortBuf1 + 3 * groupsPerChunk;    // local ramp, f32
        __ubuf__ float *onesF = mrgSortBuf1 + 4 * groupsPerChunk;    // 1.0f fill
        __ubuf__ float *scratch = mrgSortBuf1 + 5 * groupsPerChunk;  // pin/pad scratch (f32/s32)
        __ubuf__ int32_t *zeroS = (__ubuf__ int32_t *)(mrgSortBuf1 + 6 * groupsPerChunk);  // 0 fill
        __ubuf__ int32_t *onesS = (__ubuf__ int32_t *)(mrgSortBuf1 + 7 * groupsPerChunk);  // 1 fill
        __ubuf__ int32_t *isPadS =
            (__ubuf__ int32_t *)(mrgSortBuf1 + 8 * groupsPerChunk);  // pad flags
        __ubuf__ float *localPairs =
            mrgSortBuf1 + 10 * groupsPerChunk;  // groupsPerChunk*2 vbitsort pairs
        __ubuf__ float *mrgScratch =
            mrgSortBuf1 + 12 * groupsPerChunk;   // groupsPerChunk*2 MrgSort sort1 scratch
        __ubuf__ float *mergeOut = mrgSortBuf1;  // (candTopkBlocks+groupsPerChunk)*2 merge output

        // Same-address views over the mrgSortBuf1 sub-buffer family: the f32/s32
        // dual views bind their own windows; `scratch` serves both dtype families.
        LocalTensor<float> groupMaxUb = KmUbView(groupMax, groupsPerChunk);
        LocalTensor<int32_t> idxVecUb = KmUbView(idxVec, groupsPerChunk);
        LocalTensor<uint32_t> idxVecU32 = KmUbView((__ubuf__ uint32_t *)idxVec, groupsPerChunk);
        LocalTensor<int32_t> rampIUb = KmUbView(rampI, groupsPerChunk);
        LocalTensor<float> rampFUb = KmUbView(rampF, groupsPerChunk);
        LocalTensor<float> onesFUb = KmUbView(onesF, groupsPerChunk);
        LocalTensor<float> scratchUb = KmUbView(scratch, groupsPerChunk);
        LocalTensor<int32_t> scratchS32Ub = KmUbView((__ubuf__ int32_t *)scratch, groupsPerChunk);
        LocalTensor<int32_t> zeroSUb = KmUbView(zeroS, groupsPerChunk);
        LocalTensor<int32_t> onesSUb = KmUbView(onesS, groupsPerChunk);
        LocalTensor<int32_t> isPadSUb = KmUbView(isPadS, groupsPerChunk);
        LocalTensor<float> localPairsUb = KmUbView(localPairs, groupsPerChunk * 2);
        LocalTensor<float> mrgScratchUb = KmUbView(mrgScratch, groupsPerChunk * 2);
        LocalTensor<float> mergeOutUb = KmUbView(mergeOut, (candTopkBlocks + groupsPerChunk) * 2);

        if (*candMte3Hold) {
            // the previous row's emit deferred its trailing MTE3 read; drain before
            // this entry's V work rewrites the candidate-borrowed regions
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID7);
            *candMte3Hold = false;
        }

        // 0) per-row constants: local group ramp [0..groupsPerChunk) and its f32 form, rebuilt from
        //    the identity sortIndices head (relocated to this chunk's kvOffset).
        // Level-0 count-envelope conversions: gRep x 64 full lanes, contiguous
        // strides; reads the entry-pinned full mask (isSetMask=false).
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

        // 1) groupMax: per-group maxima, compact in [0, paddedGroups). The FLOAT_MIN
        //    staging pads make pooling pad-immune (partial groups ignore pads, full-pad
        //    groups pool to FLOAT_MIN). SetMask is per-repeat; one repeat = 64 lanes.
        // BlockReduceMax<float, false>: repeatTime precedes the mask in this API;
        // isSetMask=false keeps the SetMask(calcPad) window pinned by the caller
        // (same criterion as the tree-reduction helpers) — the mask argument is an
        // unused placeholder.
        set_mask_norm();
        SetMask(calcPad);
        BlockReduceMax<float, false>(groupMaxUb, UbView(mrgSortBuf0, MAX_INDEXER_KV_TILE_LEN * 2),
                                     groupMaxRepeat, calcPad, 1, 1, 8);
        set_vector_mask((uint64_t)-1, (uint64_t)-1);
        PipeBarrier<PIPE_V>();

        // 2) pin the group holding the causal boundary (p0/candBlockSize, always a real group) to
        //    FLT_MAX: notPin = min(|ramp - pinLocal|, 1); groupMax = groupMax*notPin +
        //    isPin*FLT_MAX.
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

        // 3) group ids: gStart + j for real groups, -1 beyond (pooled pads); ids for the
        //    sort's tie-break and the emit. id' = id - (id+1)*isPad, isPad in {0,1}.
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

        // 4) vbitsort reads full SORT_BLOCK_SIZE pairs; pad the groupMax tail (up to 24
        //    lanes) so no stale score enters the local sort. Ids there are already -1.
        int pairLen = pairRepeat * SORT_BLOCK_SIZE;
        int gap = pairLen - paddedGroups;
        if (gap > 0) {
            // Level-0 bit-mask form (mask[0] = the low gap lanes): the element-granular
            // base at paddedGroups is not 32B-aligned, so a count form would trip
            // 507035. The restore line stays (the retained surfaces need the full
            // mask).
            uint64_t gapMask[2] = {((uint64_t)1 << (uint64_t)gap) - 1, 0};
            Duplicate(groupMaxUb[(uint32_t)paddedGroups], min, gapMask, 1, 1, 8);
            set_vector_mask((uint64_t)-1, (uint64_t)-1);
            PipeBarrier<PIPE_V>();
        }

        // 5) chunk-local group top-k (top candTopkBlocks groups; every real group survives short
        //    chunks).
        // Sort32; src1 uses idxVec's u32 view.
        Sort32(localPairsUb, groupMaxUb, idxVecU32, (int32_t)pairRepeat);
        PipeBarrier<PIPE_V>();
        // kernel_macro.h's tree-merge MrgSort helper: candLocalUb receives
        // whichever buffer (localPairs or mrgScratch) holds the merged run.
        LocalTensor<float> candLocalUb;
        MrgSort(localPairsUb, mrgScratchUb, pairRepeat, candLocalUb, candTopkBlocks);
        PipeBarrier<PIPE_V>();
        uint32_t localLen = MIN(candTopkBlocks, (uint32_t)pairLen);

        uint32_t totalLen = localLen;
        if (isFirst) {
            // place the chunk-local top-k at the merge-output head; MrgSort cannot
            // target mergeOut directly (a single sort proposal never leaves `sort0`).
            // Raw byte copy, not a float add: pad id -1 (0xFFFFFFFF) is a NaN, and NaN
            // + 0.0f canonicalizes to 0x7FFFFFFF, re-writing every pad id (real ids are
            // small integers = denormals, preserved bit-exact). localLen is 32B-aligned.
            // The Local->Local DataCopy takes the same fields (lenBurst in 32B blocks).
            DataCopy(
                mergeOutUb, candLocalUb,
                DataCopyParams(1, (uint16_t)DIV_ROUND_UP(localLen * 2 * sizeof(float), BLOCK_SIZE),
                               0, 0));
            PipeBarrier<PIPE_V>();
        } else {
            // 6) merge with the previous chunks' relay (serial kvSplit: same-core GM ping;
            //    dedicated EVENT_ID4 pair keeps the position relay's E5 1:1). lastSort[1-curr]
            //    is dead (the position merge loads lastSort[curr]): stage there, mirroring its
            //    EVENT_ID2 protocol.
            if (!*candFenceWaited) {
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
                *candFenceWaited = true;
            }
            uint32_t lastLen = MIN(candTopkBlocks, (uint32_t)(kvOffset / candBlockSize));
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID2 + (1 - curr));  // acquire `lastSort[1-curr]`
            // b32 primitive (same bytes); dst uses lastSort[1-curr]'s u32 view to
            // match candidateRelay's dtype.
            LocalTensor<float> lastSortUb = UbView(lastSort[1 - curr], MAX_TOPK_NUM * 2);
            DataCopyPad(
                lastSortUb.ReinterpretCast<uint32_t>(),
                GmView(candidateRelay + (uint64_t)(tokenRowBase + idx) * 2 * candTopkBlocks),
                DataCopyExtParams(1, (uint32_t)(lastLen * 2 * sizeof(uint32_t)), 0, 0, 0),
                DataCopyPadExtParams<uint32_t>());
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2 + (1 - curr));
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID2 + (1 - curr));
            // Two-way MrgSort (validBits=0b11): the unused ways bind src0 same-address
            // views (the validBit mask keeps the hardware from reading them), the
            // high two lengths stay 0, and sortedNum is not written out (no S-pipe
            // side effect).
            MrgSortSrcList<float> srcList(candLocalUb, lastSortUb, candLocalUb, lastSortUb);
            const uint16_t elementLengths[4] = {static_cast<uint16_t>(localLen),
                                                static_cast<uint16_t>(lastLen), 0, 0};
            uint32_t sortedNum[4];
            MrgSort(mergeOutUb, srcList, elementLengths, sortedNum, 0b11, 1);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID2 + (1 - curr));  // release `lastSort[1-curr]`
            PipeBarrier<PIPE_V>();
            totalLen = MIN(candTopkBlocks, localLen + lastLen);
        }

        if (isFinal) {
            // Pad to candTopkBlocks pairs with -1 so the emit's full-width restage reads a
            // self-describing row (short only when every real group fits — contexts below
            // ~candTopkBlocks*candBlockSize tokens). Pad scores are never read: the sort
            // key is the id half alone.
            if (totalLen < candTopkBlocks) {
                Duplicate<int32_t, false>(
                    KmUbView((__ubuf__ int32_t *)(mergeOut + totalLen * 2),
                             (candTopkBlocks - totalLen) * 2),
                    -1, fullMask, (uint8_t)DIV_ROUND_UP((candTopkBlocks - totalLen) * 2, calcPad),
                    (uint16_t)1, (uint8_t)8);
                PipeBarrier<PIPE_V>();
            }
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID7);  // V done writing mergeOut, MTE3 may read
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID7);
        // b32 primitive (same bytes); mergeOut's u32 view matches candidateRelay's
        // dtype.
        DataCopyPad(GmView(candidateRelay + (uint64_t)(tokenRowBase + idx) * 2 * candTopkBlocks),
                    KmUbView((__ubuf__ uint32_t *)mergeOut, (candTopkBlocks + groupsPerChunk) * 2),
                    DataCopyExtParams(
                        1,
                        (uint32_t)(((isFinal ? (uint64_t)candTopkBlocks : (uint64_t)totalLen) * 2 *
                                    sizeof(uint32_t))),
                        0, 0, 0));
        SetFlag<HardEvent::MTE3_V>(EVENT_ID7);
        // Drain immediately, do not hold: this row's position vbitsort reuses mrgSortBuf1
        // (= mergeOut) the moment RunCandidateSource returns, and a held MTE3 read races it
        // — the DMA snapshots mixed bytes (observed: position-sort pairs leaking into the
        // relay row, varying per run). The emit's trailing read, contested only by the next
        // emit (which drains at entry), is the one that may hold.
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID7);
        if (isFinal) {
            // the emit's MTE2 restage (after the position path) must see this write
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
        } else {
            *candRelayWritten = true;  // frame end releases the next chunk's merge
        }
    }

    // Mode 1 final: sort the accumulated group ids ascending with the -1 pads first (the
    // mode-2 row contract) and write the candidate row. Runs AFTER the position final of
    // the same row, reusing its dead mrgSortBuf0/1 and totalSort slot; padded pairs
    // restaged from the GM relay row (the position path reused mrgSortBuf1 in between).
    // totalSort layout (floats): pairs [0, 2W), keys [2W, 3W), row out [3W, 4W), W =
    // candTopkBlocks (4W <= 4*MAX_TOPK_NUM). Sort key -f32(id): pads (-1 -> +1.0) sort
    // ahead of every real id — a plain u32 reinterpret reads -1 as NaN.
    __aicore__ inline void CandidateEmit(int idx, int tokenRowBase, bool *candMte3Hold)
    {
        constexpr int calcPad = VECTOR_MAX_BYTESIZE / sizeof(float);
        uint32_t candTopkBlocks = this->candidateTopkBlocks;
        int wRep = DIV_ROUND_UP(candTopkBlocks, calcPad);
        int wRepX2 = wRep * 2;
        int wSortRep = DIV_ROUND_UP(candTopkBlocks, SORT_BLOCK_SIZE);
        // Same-address dtype views over the raw member pointers, built once per
        // call: index0S32 (mrgSortBuf0's s32 face) feeds the s32->f32 Cast of the
        // gathered ids, rowU32/rowS32 address the totalSort tail [3W, 4W) (the
        // sorted row out window).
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
        // b32 primitive (same bytes); totalSort's u32 view matches candidateRelay's
        // dtype.
        DataCopyPad(
            totalSortUb.ReinterpretCast<uint32_t>(),
            GmView(candidateRelay + (uint64_t)(tokenRowBase + idx) * 2 * candTopkBlocks),
            DataCopyExtParams(1, (uint32_t)(candTopkBlocks * 2 * sizeof(uint32_t)), 0, 0, 0),
            DataCopyPadExtParams<uint32_t>());
        SetFlag<HardEvent::MTE2_V>(EVENT_ID7);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID7);
        PipeBarrier<PIPE_V>();
        // Pattern 2 (odd lanes) extracts the (score, index) pairs' index payload
        // into mrgSortBuf0, dense dst under the pinned full-mask ambient; the
        // dense output envelope (32 * wRepX2 elements) is unchanged on both
        // fork paths (arch rationale in kernel_macro.h: KmGatherMask /
        // KmGatherMaskDintlv).
#if defined(__DAV_C220_VEC__)
        KmGatherMask(mrgSortBuf0U32, totalSortUb.ReinterpretCast<uint32_t>(), (uint8_t)2,
                     GatherMaskParams(1, (uint16_t)wRepX2, 8, 0));
#else  // __DAV_C310_VEC__
        KmGatherMaskDintlv<false, true>(nullptr, (__ubuf__ uint32_t *)mrgSortBuf0,
                                        (__ubuf__ uint32_t *)totalSort, (uint16_t)wRepX2);
#endif
        PipeBarrier<PIPE_V>();
        // Count envelopes as Level-0 (reads the full mask restored after the
        // GatherMask above; contiguous strides).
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
        // kernel_macro.h's MrgSort helper: indexSortedUb receives whichever
        // buffer (mrgSortBuf1 or mrgSortBuf0) holds the merged run.
        LocalTensor<float> indexSortedUb;
        MrgSort(mrgSortBuf1Ub, mrgSortBuf0Ub, wSortRep, indexSortedUb, candTopkBlocks);
        PipeBarrier<PIPE_V>();
        // Same pattern-2 extraction, same envelope (32 * wRepX2 dense elements)
        // into rowU32 (the totalSort tail [3W, 4W) row-out window).
#if defined(__DAV_C220_VEC__)
        KmGatherMask(rowU32, indexSortedUb.ReinterpretCast<uint32_t>(), (uint8_t)2,
                     GatherMaskParams(1, (uint16_t)wRepX2, 8, 0));
#else  // __DAV_C310_VEC__
        KmGatherMaskDintlv<false, true>(nullptr, (__ubuf__ uint32_t *)rowU32.GetPhyAddr(),
                                        (__ubuf__ uint32_t *)indexSortedUb.GetPhyAddr(),
                                        (uint16_t)wRepX2);
#endif
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE3>(EVENT_ID7);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID7);
        // b32 primitive for the row emit; rowS32 matches candidates' dtype (the
        // signed -1 pads keep their semantics).
        DataCopyPad(GmView(candidates + (uint64_t)(tokenRowBase + idx) * candTopkBlocks), rowS32,
                    DataCopyExtParams(1, (uint32_t)(candTopkBlocks * sizeof(uint32_t)), 0, 0, 0));
        SetFlag<HardEvent::MTE3_V>(EVENT_ID7);
        *candMte3Hold = true;
    }

    // Mode 2: degrade non-candidate scores in mrgSortBuf0 to NEG_HUGE ahead of the position
    // sort (still above the FLOAT_MIN pads, so they may leak into the top-k as fillers).
    // No-op fast path when every causal group fits the budget. The candidate row is read
    // scalarly from GM (O(log candTopkBlocks) + in-range lanes); mrgSortBuf1 (free until
    // the position vbitsort) carries ramps+accumulators in [0, 5*groupsPerChunk), the isOut
    // broadcast at 4096, and the degrade temp reuses [0, 4096) once phase-A is dead.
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
        // Level-0 count-envelope conversions below (gRep/fullRepeat x 64 full
        // lanes) read the entry-pinned full mask (isSetMask=false).
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};

        // Use-site constant-position view over the raw mrgSortBuf0 member (the
        // degrade writes below target it); the mrgSortBuf1 sub-buffer family
        // further down stays on raw-pointer arithmetic.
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
                // Level-0 bit-mask form (mask[0] = the low remain lanes): the
                // element-granular base is not 32B-aligned, so a count form would
                // trip 507035. The restore line stays.
                uint64_t remainMask[2] = {((uint64_t)1 << (uint64_t)remain) - 1, 0};
                Duplicate(mrgSortBuf0Ub[(uint32_t)(fullRepeat * calcPad)], negHuge, remainMask, 1,
                          1, 8);
                set_vector_mask((uint64_t)-1, (uint64_t)-1);
                PipeBarrier<PIPE_V>();
            }
            return;
        }
        // The mrgSortBuf1 sub-buffer family below stays on raw-pointer arithmetic.
        __ubuf__ int32_t *rampI = (__ubuf__ int32_t *)mrgSortBuf1;  // groupsPerChunk local ramp
        __ubuf__ float *rampF = mrgSortBuf1 + groupsPerChunk;
        __ubuf__ float *dist = mrgSortBuf1 + 2 * groupsPerChunk;
        __ubuf__ float *acc = mrgSortBuf1 + 3 * groupsPerChunk;
        __ubuf__ float *onesF = mrgSortBuf1 + 4 * groupsPerChunk;
        __ubuf__ float *isOut = mrgSortBuf1 + 4096;  // 4096 lanes [16KB, 32KB)
        __ubuf__ float *d = mrgSortBuf1;             // degrade temp [0, 16KB), phase-A dead
        // Same-address views over the mrgSortBuf1 sub-buffer family.
        LocalTensor<int32_t> rampIUb = KmUbView(rampI, groupsPerChunk);
        LocalTensor<float> rampFUb = KmUbView(rampF, groupsPerChunk);
        LocalTensor<float> distUb = KmUbView(dist, groupsPerChunk);
        LocalTensor<float> accUb = KmUbView(acc, groupsPerChunk);
        LocalTensor<float> onesFUb = KmUbView(onesF, groupsPerChunk);
        LocalTensor<float> isOutUb = KmUbView(isOut, 4096);
        LocalTensor<float> dUb = KmUbView(d, 4096);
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
        // broadcast to positions: posDist[8j+i] = acc[j] (isOut per position)
        // Brcb scatters acc's per-group values to the positions (dstBlk/dstRep pass
        // through); the impl's entry ResetMask is a no-op under the full mask.
        Brcb(KmUbView((__ubuf__ uint32_t *)isOut, 4096),
             KmUbView((__ubuf__ uint32_t *)acc, groupsPerChunk), (uint8_t)(groupsPerChunk / 8),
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
            // Level-0 bit-mask form (mask[0] = the low remain lanes; the
            // BinaryRepeatParams carry the contiguous strides). The four calls
            // share the window, so pin it once instead of each call re-emitting
            // set_vector_mask (set_vector_mask takes (high, low), the reverse of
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
        // Count envelopes below convert to Level-0 isSetMask=false forms reading
        // the Run entry's pinned full mask; every partial-window site in between
        // carries its own explicit full-mask restore.
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};

        // Use-site constant-position views over the raw sort members (the
        // in/out/lastSort ping-pong windows and the GM rows rebind per use).
        LocalTensor<float> mrgSortBuf0Ub = UbView(this->mrgSortBuf0, MAX_INDEXER_KV_TILE_LEN * 2);
        LocalTensor<float> mrgSortBuf1Ub = UbView(this->mrgSortBuf1, MAX_INDEXER_KV_TILE_LEN * 2);
        LocalTensor<float> totalSortUb = UbView(this->totalSort, MAX_TOPK_NUM * 4);
        LocalTensor<uint32_t> sortIndicesUb = UbView(this->sortIndices, MAX_INDEXER_KV_TILE_LEN);

        // The GM params arrive as GlobalTensor sub-views; alias the names the body
        // already uses (pure address views, no per-call binding).
        const GlobalTensor<ScoreDtype> &scoresGm = scores;
        const GlobalTensor<uint32_t> &lastTopkGm = lastTopk;
        const GlobalTensor<uint32_t> &topkIndicesGm = topkIndices;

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
            // Per-iteration constant-position views of the ping-pong windows (one
            // construction per buffer; `curr` flips at the loop tail).
            LocalTensor<WeightDtype> inUb = UbView(in[curr], MAX_INDEXER_KV_TILE_LEN);
            LocalTensor<float> lastSortUb = UbView(lastSort[curr], MAX_TOPK_NUM * 2);
            LocalTensor<uint32_t> outUb = UbView(out[curr], outElems);
            // p0 = KV-space causal boundary (token when ratio==1, compressed block when >1).
            int p0 = MapPosToKv(queryPosBase + idx);
            int validKvLen = MIN(p0 - kvOffset + 1, kvLen);  // per position valid kvLen
            if (p0 < (int32_t)topK ||
                validKvLen <= 0) {  // either dense, or the last chunk was final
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
                // s32 view (same address, same width) feeds the running-offset Adds;
                // count envelope (sortIndicesRepeats x 64) as Level-0.
                LocalTensor<int32_t> sortIndicesS32 = sortIndicesUb.ReinterpretCast<int32_t>();
                Adds<int32_t, false>(sortIndicesS32, sortIndicesS32, idxDiff, fullMask,
                                     (uint8_t)sortIndicesRepeats, UnaryRepeatParams(1, 1, 8, 8));
            }

            // pad the tail of `mrgSortBuf0` (incoming scores) with `FLOAT_MIN`
            int sortLen = sortRepeat * SORT_BLOCK_SIZE;
            if (fullRepeat < repeat || sortLen > repeat * calcPad) {
                uint16_t repeatNum = sortLen / calcPad - fullRepeat + 1;
                // Contiguous dst stride (the srcRepeatStride slot is unused by the
                // hardware); 256B-aligned base. Count envelope as Level-0.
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
                    // b16 primitive (sizeof(half)==2, same bytes); the sub-window
                    // goes through operator[] element offsets.
                    DataCopyPad(inUb[(uint32_t)start],
                                GmView(kScaleCache + (uint64_t)block * kScaleCacheStride),
                                DataCopyExtParams(1, (uint32_t)(count * sizeof(half)), 0, 0, 0),
                                DataCopyPadExtParams<half>());
                }
                // in[curr] is released before sorting; mrgSortBuf0 needs its own fence.
                SetFlag<HardEvent::V_MTE2>(EVENT_ID6);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID6);
                // b32 primitive (sizeof(float)==4).
                DataCopyPad(mrgSortBuf0Ub, scoresGm[(uint32_t)(idx * tileSizeOfCachedKV)],
                            DataCopyExtParams(1, (uint32_t)(validKvLen * sizeof(float)), 0, 0, 0),
                            DataCopyPadExtParams<float>());
            } else {
                // DataCopyPad picks the align primitive by sizeof(Dtype) (same bytes).
                DataCopyPad(inUb, scoresGm[(uint32_t)(idx * tileSizeOfCachedKV)],
                            DataCopyExtParams(1, (uint32_t)(validKvLen * sizeof(Dtype)), 0, 0, 0),
                            DataCopyPadExtParams<Dtype>());
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);
            // Prepare FP32 scores.
            if constexpr (std::is_same<Dtype, int8_t>::value) {
                // f16->f32 up-cast: CAST_NONE is the only loss-free mode (repeat*
                // lanes count envelope). Level-0 keeps the count form's dst/src
                // repeat strides (8 fp32 dst / 4 half src per 64-lane repeat).
                Cast<float, WeightDtype, false>(mrgSortBuf1Ub, inUb, RoundMode::CAST_NONE, fullMask,
                                                (uint8_t)repeat, UnaryRepeatParams(1, 1, 8, 4));
                PipeBarrier<PIPE_V>();
                Mul<float, false>(mrgSortBuf0Ub, mrgSortBuf0Ub, mrgSortBuf1Ub, fullMask,
                                  (uint8_t)repeat, BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                // Restore the sort padding after DMA and rescaling.
                int remain = validKvLen % calcPad;
                if (remain != 0) {
                    PipeBarrier<PIPE_V>();
                    // Level-0 bit-mask form: mask[0] = bits[remain, 64) of the low
                    // 64 lanes (fp32 masks act on the low 64 lanes only). Cannot fold
                    // to a count form: the element-granular base is not 32B-aligned
                    // and would trip 507035.
                    uint64_t tailMask[2] = {~(((uint64_t)1 << (uint64_t)remain) - 1), 0};
                    Duplicate(mrgSortBuf0Ub[(uint32_t)(fullRepeat * calcPad)], min, tailMask, 1, 1,
                              8);
                    // Level-0 Duplicate does not restore the mask; the retained
                    // surfaces (GatherMask/MrgSort helper) need the full mask, so
                    // restore it here.
                    set_vector_mask((uint64_t)-1, (uint64_t)-1);
                }
            } else {
                ConvertInput(mrgSortBuf0Ub, inUb, fullRepeat, validKvLen % calcPad);
            }
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);  // release `in[curr]`

            // candidate pre-filter, between score staging and the position sort: mode 1
            // emits the top candidate groups, mode 2 degrades the rest to NEG_HUGE (above
            // the FLOAT_MIN pads)
            if (candidateMode == 1) {
                RunCandidateSource(idx, tokenRowBase, kvOffset, validKvLen, p0, isFirst, isFinal,
                                   curr, &candFenceWaited, &candMte3Hold, &candRelayWritten);
            } else if (candidateMode == 2) {
                RunCandidateMask(idx, tokenRowBase, kvOffset, validKvLen, p0);
            }

            // sort local
            PipeBarrier<PIPE_V>();
            Sort32(mrgSortBuf1Ub, mrgSortBuf0Ub, sortIndicesUb, (int32_t)sortRepeat);
            PipeBarrier<PIPE_V>();

            // sort local & last
            uint64_t totalSortLen = MIN(topK, validKvLen);
            // kernel_macro.h's tree-merge MrgSort helper: localSortUb receives
            // whichever buffer (mrgSortBuf1 or mrgSortBuf0) holds the merged run.
            LocalTensor<float> localSortUb;
            if (isFirst) {
                if (totalSortOnHold) {
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);  // acquire `totalSort`
                    totalSortOnHold = false;
                }
                MrgSort(mrgSortBuf1Ub, mrgSortBuf0Ub, sortRepeat, localSortUb, topK, &totalSortUb);
                // MrgSort can still return sort0 for a single repeat; downstream
                // unconditionally reads totalSort, so keep the fallback for that path.
                if (localSortUb.GetPhyAddr() != totalSortUb.GetPhyAddr()) {
                    DataCopy(
                        totalSortUb, localSortUb,
                        DataCopyParams(
                            1, (uint16_t)DIV_ROUND_UP(topK * 2 * sizeof(float), BLOCK_SIZE), 0, 0));
                    PipeBarrier<PIPE_V>();
                }
            } else {
                MrgSort(mrgSortBuf1Ub, mrgSortBuf0Ub, sortRepeat, localSortUb, topK);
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
                // Mixed-dtype window (float* <- uint32_t*): lastSort's u32 view keeps
                // the DataCopyPad same-dtype; b32 primitive (same bytes).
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
                // Two-way MrgSort (validBits=0b11): the unused ways bind src0
                // same-address views (the validBit mask keeps the hardware from
                // reading them — equivalent to the old null addrs[2]/[3] slots),
                // the high two lengths stay 0, and sortedNum is not written out
                // (no S-pipe side effect).
                MrgSortSrcList<float> srcList(localSortUb, lastSortUb, localSortUb, lastSortUb);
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
                // copy `totalSort` (intermediate score+index results) to GM; the next chunk
                // call of the same tile (same core) merges it back via `lastSort[curr]`
                SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
                totalSortOnHold = true;
                // Mixed-dtype window (uint32_t* <- float*): totalSort's u32 view keeps
                // the DataCopyPad same-dtype; b32 primitive (same bytes).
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
                // aggregate topK indices from totalSort, sort them from smallest to
                // largest. Pattern 2 (odd lanes) extracts the (score, index)
                // pairs' index payload into mrgSortBuf0 (u32 view derived here;
                // the scalar insertion sort below reads the same view), dense
                // dst; the ambient stays pinned full for the Level-0 calls
                // below (same fork as above).
                LocalTensor<uint32_t> mrgSortBuf0U32 = mrgSortBuf0Ub.ReinterpretCast<uint32_t>();
#if defined(__DAV_C220_VEC__)
                KmGatherMask(mrgSortBuf0U32, totalSortUb.ReinterpretCast<uint32_t>(), (uint8_t)2,
                             GatherMaskParams(1, (uint16_t)topKCalcRepeatX2, 8, 0));
#else  // __DAV_C310_VEC__
                KmGatherMaskDintlv<false, true>(
                    nullptr, (__ubuf__ uint32_t *)mrgSortBuf0Ub.GetPhyAddr(),
                    (__ubuf__ uint32_t *)totalSortUb.GetPhyAddr(), (uint16_t)topKCalcRepeatX2);
#endif
                PipeBarrier<PIPE_V>();
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0 + curr);  // acquire `out[curr]`
                if (topKSortRepeat <= 1) {
                    // topK <= 32: vbitsort's tag lane is unreliable at repeat 1;
                    // MrgSort just aliases through, so use insertion sort.
                    SetFlag<HardEvent::V_S>(EVENT_ID0);
                    WaitFlag<HardEvent::V_S>(EVENT_ID0);
                    // GetPhyAddr derefs instead of GetValue: plain S-pipe UB loads
                    // without the __inout_pipe__(S) implicit per-read handling; the
                    // V_S pair above orders the GatherMask-produced data, and the
                    // S_V pair below covers the SetValue stores.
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
                    // Local->Local DataCopy (lenBurst in 32B blocks). The topK*4-block
                    // = topK*128B copy is a pre-existing 32x overcopy inside the
                    // topK<=32 branch: the out buffer holds >= 2048 slots, so the
                    // out-of-range garbage stays inside the buffer (harmless) — the
                    // behavior is kept as-is.
                    DataCopy(outUb, mrgSortBuf0U32,
                             DataCopyParams(1, (uint16_t)(topK * sizeof(uint32_t)), 0, 0));
                } else {
                    // mrgSortBuf0: top k indices; totalSort: negative of the index values
                    // as scores (topKCalcRepeat x 64 count envelope as Level-0).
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
                    // kernel_macro.h's MrgSort helper: indexSortedUb receives
                    // whichever buffer (mrgSortBuf1 or mrgSortBuf0) holds the merged run.
                    LocalTensor<float> indexSortedUb;
                    MrgSort(mrgSortBuf1Ub, mrgSortBuf0Ub, topKSortRepeat, indexSortedUb, topK);
                    PipeBarrier<PIPE_V>();
                    // Same pattern-2 extraction: the index payload lands dense in
                    // out[curr] (member view). Deprecated 1:1 form on dav_c220
                    // (zero mask side effects, src1 = same-address view);
                    // KmGatherMaskDintlv on dav_c310.
#if defined(__DAV_C220_VEC__)
                    KmGatherMask(outUb, indexSortedUb.ReinterpretCast<uint32_t>(), (uint8_t)2,
                                 GatherMaskParams(1, (uint16_t)topKCalcRepeatX2, 8, 0));
#else  // __DAV_C310_VEC__
                    KmGatherMaskDintlv<false, true>(nullptr, (__ubuf__ uint32_t *)out[curr],
                                                    (__ubuf__ uint32_t *)indexSortedUb.GetPhyAddr(),
                                                    (uint16_t)topKCalcRepeatX2);
#endif
                }
                PipeBarrier<PIPE_V>();
                if (packTail) {
                    // Expand block indices to token indices in place, back to front so
                    // source slot c/kpool is still untouched when slot c is written.
                    SetFlag<HardEvent::V_S>(EVENT_ID0);
                    WaitFlag<HardEvent::V_S>(EVENT_ID0);
                    // Raw UB derefs for the slot reads/writes (the tensor API's
                    // implicit S-pipe handling is redundant under the V_S pair
                    // above; the S_V pair below covers the stores).
                    for (int32_t c = (int32_t)topK * (int32_t)kpool - 1; c >= 0; c--) {
                        uint32_t slot = out[curr][(uint32_t)c / kpool];
                        out[curr][(uint32_t)c] = slot * kpool + (uint32_t)(c % (int32_t)kpool);
                    }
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

    // Map token pos P to the KV-space causal boundary p0 (inclusive last valid index).
    //   ratio==1: includes own position -> p0 = P.
    //   ratio>1: excludes own incomplete block -> p0 = (P+1)/ratio - 1, so a token whose
    //   block is incomplete (e.g. first block, clen==0) yields -1 ("no valid KV").
    //   Compare against a SIGNED topK: -1 < uint32_t(topK) promotes to a huge value and
    //   wrongly reads as "not dense", skipping the template write and leaving rows unset.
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
    __aicore__ inline void BuildTail(LocalTensor<uint32_t> tmpl, int32_t pos)
    {
        int32_t tailStart = ((pos + 1) / (int32_t)kpool) * (int32_t)kpool;
        int32_t tailCol = MIN(tailStart, (int32_t)(topK * kpool));
        int32_t tailCount = pos + 1 - tailStart;
        for (int32_t toff = 0; toff < (int32_t)kpool - 1; toff++) {
            tmpl.SetValue((uint32_t)(tailCol + toff),
                          toff < tailCount ? (uint32_t)(tailStart + toff) : 0xFFFFFFFFu);
        }
        lastTailCol = tailCol;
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
                BuildTail(tmpl, queryPosBase + i);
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

    // Execute one (query tile, KV chunk) work item on this block: AIC computes one
    // chunk's scores and notifies the block's AIVs via the CrossCoreSetFlag/
    // CrossCoreWaitFlag (ffts) ping-pong; each AIV subblock merges its half of the
    // query rows. Shared by both partitioning modes.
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
            // head weights tail-aligned at (weightCols - nHeads).
            uint32_t wOffset = queryTaskOffset * weightCols + (weightCols - nHeads);
            int nSize = queryTaskLen * nHeads;
            int nTotalBlockPad = ROUND_UP(nSize, NBLOCKSIZE);
            int wmSize = queryTaskLen;
            int wmBlockPad = ROUND_UP(wmSize, MBLOCKSIZE);

            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
            // copy q (queryTaskLen, nHeads, headDim) to L1
            CopyGmToL1Nd2Nz(ql1Buf, q[qOffset], nSize, headDim, headDim, nTotalBlockPad);
            // copy weight [queryTaskLen, nHeads] to L1; weightCols is the GM row pitch.
            CopyGmToL1Nd2Nz(wl1Buf, weight[wOffset], wmSize, nHeads, weightCols, wmBlockPad);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
        }
        dbg_printf("block%d: {batch %d, query start loc %u, query [%u - %u), index k "
                   "[%u - %u)} use %d buf\n",
                   blockIdx, batchIdx, queryStart, queryOffset, queryOffset + queryTaskLen,
                   kvOffset, kvOffset + kvLen, curr);
        // Mask route: mode-2 consumer scores ALL KV on cube via the unmodified
        // score-all path (candidate-unaware, matching vllm-ascend-ds4 QLI v2); the AIV
        // RunCandidateMask degrades every non-candidate score to NEG_HUGE ahead of the
        // position top-k.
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
                   GmView(lastTopk + (uint64_t)lastTopkRow * 2 * topK), nWorkCurCore, kvOffset,
                   kvLen, topK, GmView(topkIndices + (uint64_t)lastTopkRow * outStride),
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
        // (dav_c220 NotifyEventImpl = ffts_cross_core_sync(pipe, 1 | 2<<4 | flag<<8)),
        // so both core sides now carry plain flag ids: a2v = AIC->AIV (scores done),
        // v2a = AIV->AIC (top-K merge done). Mode 2 = inner-group aic/aiv sync.
        uint64_t a2vSyncFlag[PINGPONG_BUF_NUM] = {flagIdx0, flagIdx1};
        uint64_t v2aSyncFlag[PINGPONG_BUF_NUM] = {flagIdx2, flagIdx3};
#if defined(__DAV_C220_CUBE__) || defined(__DAV_C310_CUBE__)
        // set_padding/set_nd_para are cube-side matmul configuration builtins with no
        // AscendC equivalent in CANN 9.1 (same retained surface as attention/cxa/
        // mla_v2); kept as-is.
        set_padding(0);
        SetAtomicNone();
        set_nd_para((uint64_t)1);
#elif defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
        SetAtomicNone();
        // The mask init stays: the retained surfaces below (kernel_macro.h's
        // tree-merge MrgSort helper, ConvertInput's Level-0 Cast, the dav_c220
        // GatherMask window pins / dav_c310 DINTLV path) do not manage the
        // mask register mode themselves, and Level-0 Duplicate only writes the
        // mask register value without restoring the mode — all of them rely on
        // the entry's normal/full-mask state.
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
            // wait for the MTE2 load to land before those writes, otherwise the load
            // can overwrite the first dense row's tail patch.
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
            // Raw GM scalar reads (the a6d form; compiles on the cube arm too,
            // where kernel_macro.h's GmView is not available).
            int queryLen = queryLens[batchIdx];
            int cachedLen = cachedLens[batchIdx];
            int queryStart = queryStartLoc[batchIdx];
            GlobalTensor<uint32_t> blockTable;
            blockTable.SetGlobalBuffer(blockTables + (uint64_t)batchIdx * blockTableStride);

            int queryNum = DIV_ROUND_UP(queryLen, queryTileSize);
            if (kvSplit) {
                // Chunk-level tasks: (query tile, KV chunk) pairs are dealt round-robin so
                // idle blocks join in; consecutive chunks chain through the cross-core
                // relay (WaitPrevCore/SetNextCore in RunAivTopk).
                // nKv = completed KV blocks visible to the last query token; kCache holds
                // one row per block (compressed-block space when ratio>1, token space
                // when ==1).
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
                            GmView(topkIndices + (uint32_t)queryTaskOffset * outStride),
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
                    // check and kvLen so the tile never reads KV past the valid range. kCache
                    // holds one row per block (compressed-block space when ratio>1, token
                    // space when ==1), so the bound is in KV rows.
                    int queryPosEndKvBound = MapPosToKv(queryPosEnd);
#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
                    if (assignedDefaultTopk && MapPosToKv(queryPosBase) < (int32_t)topK) {
                        StoreDefaultTopkRows(
                            GmView(topkIndices + (uint32_t)queryTaskOffset * outStride),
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
                    // the owning block serially walks every KV chunk of this query tile,
                    // bounded by the tile's causal boundary; AIC produces one chunk's
                    // scores and notifies the block's AIVs (ffts ping-pong), AIVs merge
                    // the running topK via `lastTopk` locally — cores are fully decoupled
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
    // GM members: q/kCache/weight/scores keep the GlobalTensor form (a6d baseline;
    // position is type-level so there is no auto-sync channel). The scalar-read
    // address book below keeps raw __gm__ pointers rebound via GmView at each
    // use site (a6d form). candidates keeps int32 (CandLowerBound's signed -1
    // pad compares); candidateRelay uses a u32 face to match lastSort/totalSort's
    // u32 faces for the same-dtype DataCopyPad.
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
    __gm__ uint32_t *lastTopk;
    __gm__ uint32_t *seqPositions;
    __gm__ uint32_t *topkIndices;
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
#elif defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
    // Sort/scoring UB slots keep raw __ubuf__ pointers (the a6d form): member
    // LocalTensor objects wash the position into a runtime load, which keeps
    // the annotated wrappers' (DataCopy(Data)Pad, Cast, GatherMask, MrgSort,
    // ConvertInput/Output) position dispatch alive and arms --cce-auto-sync
    // around every call. Use sites rebuild constant-position views (UbView /
    // GmView); the dual-dtype faces — mrgSortBuf0 float+uint32, sortIndices
    // uint32+int32, the lastSort/totalSort u32 faces — are derived the same
    // way, and the raw-signature surfaces (the candidate functions'
    // mrgSortBuf1 sub-buffer families, the 4B cross-core relay scratch) take
    // the pointers directly.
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
    // template lanes clobbered by BuildTail, restored by RestorePrevTail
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
