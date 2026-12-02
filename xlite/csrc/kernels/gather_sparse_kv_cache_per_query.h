/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 */
#pragma once
#include "kernel_macro.h"
#include "kernel_param.h"
#include "kernel_operator.h"
#include "debug.h"

#define CNT_ONE_LOOP GATHER_SPARSE_KV_CACHE_CNT_ONE_LOOP
// Optimal GM->UB burst size (bytes) for the tiling gather; bursts must stay small
// enough to interleave with the copy-outs in flight on the other chunk buffers.
#define GM_UB_BURST_SIZE_TILING 8192

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
// groupCachedLens gives the causal prefix length before each query; groupRequestIds maps
// that query to a request-level blockTables row. Gather each query's Top-K KV
// into a dense row, shared by all of its attention heads.
template <typename Dtype>
__aicore__ __inline__ void gather_sparse_kv_cache_per_query(
    GM_ADDR kCache, GM_ADDR peCache, GM_ADDR blockTables, GM_ADDR topkIndices,
    GM_ADDR groupCachedLens, GM_ADDR groupRequestIds, GM_ADDR kDenseCache, GM_ADDR peDenseCache,
    uint32_t groupLen, uint32_t topK, uint32_t blockSize, uint32_t blockTableStride,
    uint32_t kvLoraRank, uint32_t ropeHeadDim, uint32_t kCacheStride, uint32_t peCacheStride)
{
    SetAtomicNone();
    // Pin norm mode + full mask at entry: a previous kernel on this core may
    // leave a count-mode/partial mask residue (mask state never self-restores).
    set_mask_norm();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);

    GlobalTensor<Dtype> kCacheGm;
    GlobalTensor<int32_t> blockTablesGm;
    GlobalTensor<uint32_t> topkIndicesGm;
    GlobalTensor<Dtype> kDenseGm;
    GlobalTensor<int32_t> groupCachedLensGm;
    GlobalTensor<int32_t> groupRequestIdsGm;
    GlobalTensor<Dtype> peCacheGm;
    GlobalTensor<Dtype> peDenseGm;
    kCacheGm.SetGlobalBuffer((__gm__ Dtype *)kCache);
    blockTablesGm.SetGlobalBuffer((__gm__ int32_t *)blockTables);
    // topkIndices holds the kernel's uint32_t token positions; the uint32_t
    // binding pairs with the uint32_t LocalTensor below (int32 at GM level,
    // same bytes).
    topkIndicesGm.SetGlobalBuffer((__gm__ uint32_t *)topkIndices);
    kDenseGm.SetGlobalBuffer((__gm__ Dtype *)kDenseCache);
    groupCachedLensGm.SetGlobalBuffer((__gm__ int32_t *)groupCachedLens);
    groupRequestIdsGm.SetGlobalBuffer((__gm__ int32_t *)groupRequestIds);
    // The request map is regenerated into the same workspace for each group.
    for (uint32_t i = 0; i < groupLen; i += BLOCK_SIZE / sizeof(int32_t)) {
        DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE>(groupRequestIdsGm[i]);
    }
    peCacheGm.SetGlobalBuffer((__gm__ Dtype *)peCache);
    peDenseGm.SetGlobalBuffer((__gm__ Dtype *)peDenseCache);

    uint32_t perKBytes = kvLoraRank * sizeof(Dtype);
    uint32_t kHeadBytes = perKBytes * CNT_ONE_LOOP;
    uint32_t kHeadBytesPad = ROUND_UP(kHeadBytes, BLOCK_SIZE);
    uint32_t topkBytesPad = ROUND_UP(CNT_ONE_LOOP * sizeof(uint32_t), BLOCK_SIZE);
    uint32_t perPeBytes = ropeHeadDim * sizeof(Dtype);
    uint32_t peHeadBytes = perPeBytes * CNT_ONE_LOOP;
    uint32_t peHeadBytesPad = ROUND_UP(peHeadBytes, BLOCK_SIZE);

    // Coalesce adjacent indices within one cache block, keeping bursts small
    // enough to overlap with writes from the other chunk buffers.
    uint32_t burstSize = MIN(GM_UB_BURST_SIZE, GM_UB_BURST_SIZE_TILING);
    uint32_t burstCopyCnt = CLAMP(burstSize / perKBytes, 1u, MIN(CNT_ONE_LOOP, blockSize));

    // UB layout: byte offsets accumulate into `off` from 0; buffers bind
    // LocalTensor views via the 3-arg ctor (no TPipe).
    uint64_t off = 0;
    LocalTensor<Dtype> kBufs[GATHER_SPARSE_KV_CACHE_BUF_NUM];
    LocalTensor<uint32_t> topkIndicesUb[GATHER_SPARSE_KV_CACHE_BUF_NUM];
    LocalTensor<Dtype> peBufs[GATHER_SPARSE_KV_CACHE_BUF_NUM];
    for (uint32_t b = 0; b < GATHER_SPARSE_KV_CACHE_BUF_NUM; b++) {
        kBufs[b] =
            LocalTensor<Dtype>(TPosition::VECCALC, (uint32_t)off, kHeadBytesPad / sizeof(Dtype));
        off += kHeadBytesPad;
        peBufs[b] =
            LocalTensor<Dtype>(TPosition::VECCALC, (uint32_t)off, peHeadBytesPad / sizeof(Dtype));
        off += peHeadBytesPad;
        topkIndicesUb[b] = LocalTensor<uint32_t>(TPosition::VECCALC, (uint32_t)off,
                                                 topkBytesPad / sizeof(uint32_t));
        off += topkBytesPad;
    }
    assert(off + BLOCK_SIZE <= UB_SIZE && perKBytes % BLOCK_SIZE == 0 && topK > 0 &&
           blockSize % CNT_ONE_LOOP == 0 && kvLoraRank >= ropeHeadDim &&
           perPeBytes % BLOCK_SIZE == 0);
    uint32_t queryWindowCapacity = (UB_SIZE - off) / sizeof(int32_t);
    LocalTensor<int32_t> groupCachedLensUb(TPosition::VECCALC, (uint32_t)off, queryWindowCapacity);
    uint32_t queryWindowBegin = 0, queryWindowEnd = 0;

    uint32_t topkChunks = DIV_ROUND_UP(topK, CNT_ONE_LOOP);
    uint32_t curr = 0;
    uint32_t physBlock[CNT_ONE_LOOP];
    uint32_t physInBlockOffset[CNT_ONE_LOOP];
    int32_t cachedLen = 0;
    uint32_t lastQuery = groupLen;
    for (uint32_t b = 0; b < GATHER_SPARSE_KV_CACHE_BUF_NUM; b++) {
        SetFlag<HardEvent::S_MTE2>(EVENT_ID0 + b);     // topkIndicesUb[b]
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0 + b);  // kBufs[b]/peBufs[b]
    }
    // Assign query/KV chunks directly to vector cores, including padding chunks.
    for (uint32_t task = GetBlockIdx(); task < groupLen * topkChunks; task += GetBlockNum()) {
        uint32_t query = task / topkChunks;
        uint32_t offsetInTopk = (task % topkChunks) * CNT_ONE_LOOP;
        if (query != lastQuery) {
            if (query >= queryWindowEnd) {
                SetFlag<HardEvent::S_MTE2>(EVENT_ID4);
                WaitFlag<HardEvent::S_MTE2>(EVENT_ID4);
                queryWindowBegin = query;
                queryWindowEnd = MIN(queryWindowBegin + queryWindowCapacity, groupLen);
                uint32_t windowLen = queryWindowEnd - queryWindowBegin;
                CopyGmToUbufAligned(groupCachedLensUb, groupCachedLensGm[queryWindowBegin],
                                    windowLen * sizeof(int32_t));
                SetFlag<HardEvent::MTE2_S>(EVENT_ID4);
                WaitFlag<HardEvent::MTE2_S>(EVENT_ID4);
            }
            // Raw UB deref (GetValue's __inout_pipe__(S) drops out): the
            // MTE2_S pair above orders the window DMA into groupCachedLensUb.
            cachedLen = *(reinterpret_cast<__ubuf__ int32_t *>(groupCachedLensUb.GetPhyAddr()) +
                          (query - queryWindowBegin));
            lastQuery = query;
        }
        // Metadata already includes preceding tokens within this query's request.
        int32_t numCandidates = cachedLen + 1;
        bool denseRow = numCandidates <= topK;
        int32_t chunkLen =
            MAX(0, MIN(CNT_ONE_LOOP, MIN(numCandidates, (int32_t)topK) - (int32_t)offsetInTopk));
        // GM-side reads keep GetValue: the raw-deref form showed a real
        // regression in the round-2 bench (gather_sparse_kv_cache avg +26%).
        uint32_t request = groupRequestIdsGm.GetValue(query);
        GlobalTensor<int32_t> blkTbGm = blockTablesGm[uint64_t(blockTableStride) * request];
        if (denseRow && chunkLen > 0) {
            // Identity template: a dense row's topk result is [0, pos] + dummies, so
            // slot i maps to token offsetInTopk + i; topkIndices is not read, and
            // blockSize % CNT_ONE_LOOP keeps the whole chunk in one physical block.
            uint32_t blk = blkTbGm.GetValue(offsetInTopk / blockSize);
            uint32_t base = offsetInTopk % blockSize;
            for (int i = 0; i < chunkLen; i++) {
                physBlock[i] = blk;
                physInBlockOffset[i] = base + i;
            }
        } else if (chunkLen > 0) {
            WaitFlag<HardEvent::S_MTE2>(EVENT_ID0 + curr);  // acquire `topkIndicesUb[curr]`
            // The GM source is only 4B-aligned in general (an int32 element
            // offset), so keep the byte-granular DataCopyPad: the shared helper
            // would pick the 32B-block DataCopy by size alone, which requires a
            // 32B-aligned source. The uint32 binding lands on the b32 primitive,
            // which accepts that 4B alignment.
            DataCopyPad(topkIndicesUb[curr], topkIndicesGm[topK * query + offsetInTopk],
                        DataCopyExtParams(1, chunkLen * sizeof(int32_t), 0, 0, 0),
                        DataCopyPadExtParams<uint32_t>());
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0 + curr);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0 + curr);
            for (int i = 0; i < chunkLen; i++) {
                // Raw UB deref (GetValue's __inout_pipe__(S) drops out): the
                // MTE2_S pair above orders topkIndicesUb[curr]; the block table
                // stays on GetValue (GM-side reads keep the pipe handling).
                uint32_t tokPos =
                    *(reinterpret_cast<__ubuf__ uint32_t *>(topkIndicesUb[curr].GetPhyAddr()) +
                      (uint32_t)i);
                physBlock[i] =
                    blkTbGm.GetValue(tokPos / blockSize);  // DCache reduces duplicate reads
                physInBlockOffset[i] = tokPos % blockSize;
            }
            SetFlag<HardEvent::S_MTE2>(EVENT_ID0 + curr);  // release `topkIndicesUb[curr]`
        }

        // Burst copy-in: consecutive ascending/descending indices in the same block
        // are fetched as one run in ascending order; a descending run lands reversed,
        // which is fine — consumers treat the gathered cache as a set. No UB -> UB copies.
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0 + curr);  // acquire chunk buffers
        if (chunkLen < CNT_ONE_LOOP) {
            // SV may read aligned padding. Keep it finite without clearing
            // the full expanded KV buffer before every group. The Level-2 count
            // covers the whole padded buffer in elements (perKBytes is a 32B
            // multiple, so the envelope is exact). The clear below runs as
            // Level-0 isSetMask=false full repeats under the entry-pinned
            // mask, chunked to <= VECTOR_MAX_REPEAT per call (the whole span
            // reaches past 255 repeats once kvLoraRank >= 512 in fp32); the
            // 32B-multiple perKBytes/perPeBytes make each element count an
            // exact number of full repeats, so the covered lanes match the
            // old count form bit-for-bit.
            SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID4);
            uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
            constexpr uint32_t lanePad = VECTOR_MAX_BYTESIZE / sizeof(Dtype);
            const uint32_t kElems = kHeadBytesPad / sizeof(Dtype);
            const uint32_t peElems = peHeadBytesPad / sizeof(Dtype);
            for (uint32_t eoff = 0; eoff < kElems; eoff += VECTOR_MAX_REPEAT * lanePad) {
                Duplicate<Dtype, false>(kBufs[curr][eoff], Dtype(0), fullMask,
                                        (uint8_t)MIN(VECTOR_MAX_REPEAT, (kElems - eoff) / lanePad),
                                        (uint16_t)1, (uint8_t)8);
            }
            for (uint32_t eoff = 0; eoff < peElems; eoff += VECTOR_MAX_REPEAT * lanePad) {
                Duplicate<Dtype, false>(peBufs[curr][eoff], Dtype(0), fullMask,
                                        (uint8_t)MIN(VECTOR_MAX_REPEAT, (peElems - eoff) / lanePad),
                                        (uint16_t)1, (uint8_t)8);
            }
            SetFlag<HardEvent::V_MTE2>(EVENT_ID4);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID4);
        }
        for (int i = 0, iBurst; i < chunkLen; i += iBurst) {
            uint32_t blk = physBlock[i], blkOffset = physInBlockOffset[i];
            int dir = 0;  // +1: ascending run, -1: descending run, 0: single index
            if (i + 1 < chunkLen && physBlock[i + 1] == blk) {
                if (physInBlockOffset[i + 1] == blkOffset + 1) {
                    dir = 1;
                } else if (physInBlockOffset[i + 1] + 1 == blkOffset) {
                    dir = -1;
                }
            }
            iBurst = 1;
            while (dir != 0 && i + iBurst < chunkLen && iBurst < burstCopyCnt &&
                   physBlock[i + iBurst] == blk &&
                   (int32_t)physInBlockOffset[i + iBurst] == (int32_t)blkOffset + dir * iBurst) {
                iBurst++;
            }
            // Source token range: [srcTok, srcTok + iBurst) of `blk`, ascending;
            // `blk` is a physical block id, so its GM pitch is the cache's dim-0 stride.
            uint32_t srcTok = dir >= 0 ? blkOffset : blkOffset + 1 - iBurst;
            CopyGmToUbufAligned(kBufs[curr][i * kvLoraRank],
                                kCacheGm[(uint64_t)blk * MAX(kCacheStride, blockSize * kvLoraRank) +
                                         (uint64_t)srcTok * kvLoraRank],
                                iBurst * perKBytes);
            CopyGmToUbufAligned(
                peBufs[curr][i * ropeHeadDim],
                peCacheGm[(uint64_t)blk * MAX(peCacheStride, blockSize * ropeHeadDim) +
                          (uint64_t)srcTok * ropeHeadDim],
                iBurst * perPeBytes);
        }
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0 + curr);
        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0 + curr);

        // Burst copy-out (UB -> GM): the whole chunk as one contiguous burst.
        uint32_t outCnt = MIN(CNT_ONE_LOOP, topK - offsetInTopk);
        CopyUbufToGmAligned(kDenseGm[(uint64_t)(query * topK + offsetInTopk) * kvLoraRank],
                            kBufs[curr], outCnt * perKBytes);
        CopyUbufToGmAligned(peDenseGm[(uint64_t)(query * topK + offsetInTopk) * ropeHeadDim],
                            peBufs[curr], outCnt * perPeBytes);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0 + curr);  // release chunk buffers

        curr = (curr + 1) % GATHER_SPARSE_KV_CACHE_BUF_NUM;
    }

    for (uint32_t b = 0; b < GATHER_SPARSE_KV_CACHE_BUF_NUM; b++) {
        WaitFlag<HardEvent::S_MTE2>(EVENT_ID0 + b);     // topkIndicesUb[b]
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0 + b);  // chunk buffers
    }
}

#endif
