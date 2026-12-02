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
// Optimal GM->UB burst size (bytes) for the tiling gather; bursts must stay small
// enough to interleave with the copy-outs in flight on the other chunk buffers.
// The runtime burstCopySize parameter can only lower this.
#define GM_UB_BURST_SIZE_TILING 8192

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
template <typename OutDtype>
__aicore__ inline void dequant_c8_rows(const LocalTensor<OutDtype> &dst,
                                       const LocalTensor<int8_t> &input,
                                       const LocalTensor<half> &halfValues,
                                       const LocalTensor<float> &x, int32_t count,
                                       uint32_t kvLoraRank, uint32_t inputStride,
                                       uint32_t scaleOffset)
{
    constexpr uint32_t groupSize = 128;
    uint32_t groupNum = kvLoraRank / groupSize;

    PipeBarrier<PIPE_V>();
    // Strided row conversion (dst row pitch = kvLoraRank halves in 32B blocks,
    // src byte pitch = inputStride): Level-2 auto strides cannot express it, so
    // keep the Level-0 Cast with explicit repeat strides under a full mask.
    // isSetMask=false reads the caller's pinned full mask instead of re-emitting
    // set_vector_mask on every group iteration.
    uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
    for (uint32_t group = 0; group < groupNum; ++group) {
        Cast<half, int8_t, false>(
            halfValues[group * groupSize], input[group * groupSize], RoundMode::CAST_NONE, fullMask,
            (uint8_t)count,
            UnaryRepeatParams{1, 1, (uint8_t)(kvLoraRank * sizeof(half) / BLOCK_SIZE),
                              (uint8_t)(inputStride / BLOCK_SIZE)});
    }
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
            // Experiment R3: GetValue restored on this UB read too — the R12
            // msprof run still showed gather avg +26% with only the GM side
            // reverted, so the UB raw derefs are now under test.
            float s = scalesUb.GetValue(group);
            uint32_t valueOffset = i * kvLoraRank + group * groupSize;
            // One group is 128 contiguous fp32 lanes (2 full repeats); the
            // legacy vmuls ran repeat=2 with strides 1/1/8/8, and
            // isSetMask=false reads the pinned full mask instead of re-emitting
            // the count-mode mask dance per group.
            Muls<float, false>(x[valueOffset], x[valueOffset], s, fullMask,
                               (uint8_t)(groupSize / VECTOR_MAX_NUM_OF_FP32),
                               UnaryRepeatParams(1, 1, 8, 8));
        }
    }
    PipeBarrier<PIPE_V>();
    ConvertOutput(dst, x, repeats);
}

template <typename Dtype, typename OutDtype = Dtype>
__aicore__ __inline__ void gather_sparse_kv_cache(
    GM_ADDR kCache, GM_ADDR peCache, GM_ADDR blockTables, GM_ADDR topkIndices,
    GM_ADDR queryStartLoc, GM_ADDR queryLens, GM_ADDR cachedLens, GM_ADDR kDenseCache,
    GM_ADDR peDenseCache, uint32_t batch, uint32_t topK, uint32_t blockSize,
    uint32_t blockTableStride, uint32_t kvLoraRank, uint32_t ropeHeadDim, uint32_t kCacheStride = 0,
    uint32_t peCacheStride = 0, uint32_t compressRatio = 1,
    uint32_t burstCopySize = GM_UB_BURST_SIZE, GM_ADDR scaleCache = nullptr)
{
    SetAtomicNone();
    // Pin norm mode + full mask at entry: ConvertInput/ConvertOutput (called by
    // dequant_c8_rows) are shared kernel_macro.h helpers that emit bare vconv
    // reading the caller's mask state; a previous kernel on this core may leave
    // a count-mode/partial mask residue (mask state never self-restores).
    set_mask_norm();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);

    GlobalTensor<Dtype> kCacheGm;
    GlobalTensor<int32_t> blockTablesGm;
    // topkIndices holds the kernel's uint32_t token positions; the uint32_t
    // binding pairs with the uint32_t LocalTensor below (int32 at GM level,
    // same bytes).
    GlobalTensor<uint32_t> topkIndicesGm;
    GlobalTensor<OutDtype> kDenseGm;
    GlobalTensor<int32_t> queryStartLocGm;
    GlobalTensor<int32_t> queryLensGm;
    GlobalTensor<int32_t> cachedLensGm;
    GlobalTensor<float> scaleCacheGm;
#ifndef XLITE_GATHER_SPARSE_KV_CACHE_NOPE  // NOPE: no position embedding, i.e., only gather K
    GlobalTensor<OutDtype> peCacheGm;
    GlobalTensor<OutDtype> peDenseGm;
#endif
    kCacheGm.SetGlobalBuffer((__gm__ Dtype *)kCache);
    blockTablesGm.SetGlobalBuffer((__gm__ int32_t *)blockTables);
    topkIndicesGm.SetGlobalBuffer((__gm__ uint32_t *)topkIndices);
    kDenseGm.SetGlobalBuffer((__gm__ OutDtype *)kDenseCache);
    queryStartLocGm.SetGlobalBuffer((__gm__ int32_t *)queryStartLoc);
    queryLensGm.SetGlobalBuffer((__gm__ int32_t *)queryLens);
    cachedLensGm.SetGlobalBuffer((__gm__ int32_t *)cachedLens);
    // null base for the non-C8 instantiations: bound but never dereferenced
    // (every use sits under the int8_t branch).
    scaleCacheGm.SetGlobalBuffer((__gm__ float *)scaleCache);
#ifndef XLITE_GATHER_SPARSE_KV_CACHE_NOPE
    peCacheGm.SetGlobalBuffer((__gm__ OutDtype *)peCache);
    peDenseGm.SetGlobalBuffer((__gm__ OutDtype *)peDenseCache);
#endif

    constexpr uint32_t tokensPerTask =
        std::is_same<Dtype, int8_t>::value ? C8_CNT_ONE_LOOP : CNT_ONE_LOOP;
    uint32_t perKBytes = kvLoraRank * sizeof(OutDtype);
    uint32_t kHeadBytes = perKBytes * tokensPerTask;
    uint32_t kHeadBytesPad = ROUND_UP(kHeadBytes, BLOCK_SIZE);
    uint32_t topkBytesPad = ROUND_UP(tokensPerTask * sizeof(uint32_t), BLOCK_SIZE);
#ifndef XLITE_GATHER_SPARSE_KV_CACHE_NOPE
    uint32_t perPeBytes = ropeHeadDim * sizeof(OutDtype);
    uint32_t peHeadBytes = perPeBytes * tokensPerTask;
    uint32_t peHeadBytesPad = ROUND_UP(peHeadBytes, BLOCK_SIZE);
#endif

    constexpr uint32_t groupSize = 128;
    uint32_t groupNum = kvLoraRank / groupSize;
    uint32_t splitScaleOffset = tokensPerTask * kvLoraRank;
    uint32_t scaleStride = ROUND_UP(groupNum * sizeof(float), BLOCK_SIZE);
    uint32_t inputBufBytes =
        ROUND_UP(splitScaleOffset + tokensPerTask * scaleStride, VECTOR_REPEAT_BYTESIZE);

    // burstCopySize only confines the per-burst size (compile-time optimum
    // GM_UB_BURST_SIZE_TILING); the count uses the input K bytes per token.
    // K and PE cover the same run; a burst never crosses a chunk loop nor a cache
    // block; burstCopyCnt == 1 degrades to token-by-token copy, even for dense rows.
    uint32_t burstSize = MIN(MIN(burstCopySize, GM_UB_BURST_SIZE), GM_UB_BURST_SIZE_TILING);
    uint32_t burstCopyCnt =
        CLAMP(burstSize / (kvLoraRank * sizeof(Dtype)), 1u, MIN(tokensPerTask, blockSize));

    // UB layout: `off` offsets accumulate from 0 (C8 groups 512B-aligned first);
    // the rotating buffers bind LocalTensor views via the 3-arg ctor.
    uint64_t off = 0;
    LocalTensor<OutDtype> kBufs[GATHER_SPARSE_KV_CACHE_BUF_NUM];
    LocalTensor<uint32_t> topks[GATHER_SPARSE_KV_CACHE_BUF_NUM];
#ifndef XLITE_GATHER_SPARSE_KV_CACHE_NOPE
    LocalTensor<OutDtype> peBufs[GATHER_SPARSE_KV_CACHE_BUF_NUM];
#endif
    LocalTensor<int8_t> inputBuf[GATHER_SPARSE_KV_CACHE_BUF_NUM];
    LocalTensor<half> halfBufs[GATHER_SPARSE_KV_CACHE_BUF_NUM];
    LocalTensor<float> xBufs[GATHER_SPARSE_KV_CACHE_BUF_NUM];
    for (uint32_t b = 0; b < GATHER_SPARSE_KV_CACHE_BUF_NUM; b++) {
        if constexpr (std::is_same<Dtype, int8_t>::value) {
            off = ROUND_UP(off, UB_BANKGROUP_ROW_SIZE);
            inputBuf[b] = LocalTensor<int8_t>(TPosition::VECCALC, (uint32_t)off, inputBufBytes);
            off += inputBufBytes;
            halfBufs[b] =
                LocalTensor<half>(TPosition::VECCALC, (uint32_t)off, tokensPerTask * kvLoraRank);
            off += tokensPerTask * kvLoraRank * sizeof(half);
            xBufs[b] =
                LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, tokensPerTask * kvLoraRank);
            off += tokensPerTask * kvLoraRank * sizeof(float);
        }
        kBufs[b] = LocalTensor<OutDtype>(TPosition::VECCALC, (uint32_t)off,
                                         kHeadBytesPad / sizeof(OutDtype));
        off += kHeadBytesPad;
#ifndef XLITE_GATHER_SPARSE_KV_CACHE_NOPE
        peBufs[b] = LocalTensor<OutDtype>(TPosition::VECCALC, (uint32_t)off,
                                          peHeadBytesPad / sizeof(OutDtype));
        off += peHeadBytesPad;
#endif
        topks[b] = LocalTensor<uint32_t>(TPosition::VECCALC, (uint32_t)off,
                                         topkBytesPad / sizeof(uint32_t));
        off += topkBytesPad;
    }
    if constexpr (std::is_same<Dtype, int8_t>::value) {
        assert(off + 3 * BLOCK_SIZE <= UB_SIZE);
    }
    uint32_t windowBytes = ROUND_DOWN((UB_SIZE - off) / 3u, BLOCK_SIZE);
    uint32_t maxBatchSize = windowBytes / sizeof(int32_t);
    LocalTensor<int32_t> queryStartLocUb(TPosition::VECCALC, (uint32_t)off,
                                         windowBytes / sizeof(int32_t));
    off += windowBytes;
    LocalTensor<int32_t> queryLensUb(TPosition::VECCALC, (uint32_t)off,
                                     windowBytes / sizeof(int32_t));
    off += windowBytes;
    LocalTensor<int32_t> cachedLensUb(TPosition::VECCALC, (uint32_t)off,
                                      windowBytes / sizeof(int32_t));
    off += windowBytes;
    if constexpr (!std::is_same<Dtype, int8_t>::value) {
#ifndef XLITE_GATHER_SPARSE_KV_CACHE_NOPE
        assert(off + BLOCK_SIZE <= UB_SIZE && perKBytes % BLOCK_SIZE == 0 && topK > 0 &&
               compressRatio > 0 && blockSize % CNT_ONE_LOOP == 0 && kvLoraRank >= ropeHeadDim &&
               perPeBytes % BLOCK_SIZE == 0);
#else
        assert(off + BLOCK_SIZE <= UB_SIZE && perKBytes % BLOCK_SIZE == 0 && topK > 0 &&
               compressRatio > 0 && blockSize % CNT_ONE_LOOP == 0);
#endif
    }
    uint32_t batchStart = 0, batchEnd = 0;  // end is exclusive

    const bool sequential = std::is_same<Dtype, int8_t>::value && topkIndices == nullptr;
    uint32_t indexCnt = DIV_ROUND_UP(topK, tokensPerTask);
    uint32_t curr = 0;
    uint32_t physBlock[tokensPerTask];
    uint32_t physInBlockOffset[tokensPerTask];
    int32_t queryStart, queryLen, cachedLen;
    for (uint32_t b = 0; b < GATHER_SPARSE_KV_CACHE_BUF_NUM; b++) {
        if constexpr (std::is_same<Dtype, int8_t>::value) {
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID4 + b);
        } else {
            SetFlag<HardEvent::S_MTE2>(EVENT_ID0 + b);     // topks[b]
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0 + b);  // kBufs[b]/peBufs[b]
        }
    }
    // TODO: Recheck C8 scheduling performance and token grouping after tail skipping.
    uint32_t validIdx = 0;
    for (uint32_t curBatch = 0; curBatch < batch; curBatch++) {
        if (curBatch >= batchEnd) {
            SetFlag<HardEvent::S_MTE2>(EVENT_ID4);
            WaitFlag<HardEvent::S_MTE2>(EVENT_ID4);
            batchStart = curBatch;
            batchEnd = MIN(batchStart + maxBatchSize, batch);
            uint32_t windowLen = batchEnd - batchStart;
            CopyGmToUbufAligned(queryStartLocUb, queryStartLocGm[batchStart],
                                windowLen * sizeof(int32_t));
            CopyGmToUbufAligned(queryLensUb, queryLensGm[batchStart], windowLen * sizeof(int32_t));
            CopyGmToUbufAligned(cachedLensUb, cachedLensGm[batchStart],
                                windowLen * sizeof(int32_t));
            SetFlag<HardEvent::MTE2_S>(EVENT_ID4);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID4);
        }
        // Experiment R3: GetValue restored on the batch-window UB reads (the
        // MTE2_S pair above keeps the ordering).
        queryStart = queryStartLocUb.GetValue(curBatch - batchStart);
        queryLen = queryLensUb.GetValue(curBatch - batchStart);
        cachedLen = cachedLensUb.GetValue(curBatch - batchStart);
        uint64_t tasks = (uint64_t)(sequential ? 1 : queryLen) * indexCnt;
        for (uint64_t idx = 0; idx < tasks;) {
            uint32_t offsetInQuery = idx / indexCnt;
            uint32_t offsetInTopk = (idx % indexCnt) * tokensPerTask;
            int32_t numCandidates;
            // +1: the current query token's own KV is a candidate (causal self-attention),
            // matching the indexer's per-query range MapPosToKv(cachedLen+offsetInQuery)+1.
            numCandidates =
                (cachedLen + (sequential ? queryLen : offsetInQuery + 1)) / compressRatio;
            bool denseRow = sequential || numCandidates <= topK;
            int32_t cnt = MIN((int32_t)tokensPerTask,
                              MIN(numCandidates, (int32_t)topK) - (int32_t)offsetInTopk);
            if (cnt <= 0) {
                idx = ROUND_UP(idx + 1, indexCnt);
                continue;
            }
            idx++;
            validIdx++;
            if (validIdx % GetBlockNum() != GetBlockIdx()) {  // assign task to vector core
                continue;
            }

            uint32_t inOffset = sequential ? curBatch : queryStart + offsetInQuery;
            uint64_t outputOffset = (uint64_t)inOffset * topK + offsetInTopk;
            if constexpr (std::is_same<Dtype, int8_t>::value) {
                // Inputs and outputs share the bank until its output DMA completes.
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID4 + curr);
            }
            // Address computation (scalar core)
            GlobalTensor<int32_t> blkTbGm = blockTablesGm[(uint64_t)(blockTableStride * curBatch)];
            if (denseRow && !std::is_same<Dtype, int8_t>::value) {
                // Identity template: a dense row's topk result is [0, pos] + dummies, so
                // slot i maps to token offsetInTopk + i; topkIndices is not read, and
                // blockSize % CNT_ONE_LOOP keeps the whole chunk in one physical block.
                // Experiment R2: GetValue restored on the GM block-table read.
                // The raw GM deref saved the __inout_pipe__(S) handling but
                // msprof shows gather avg +26% on the fixed side; the implicit
                // pipe semantics appear to change the GM read path (DCache /
                // visibility) in the per-token loop.
                uint32_t blk = blkTbGm.GetValue(offsetInTopk / blockSize);
                uint32_t base = offsetInTopk % blockSize;
                for (int i = 0; i < cnt; i++) {
                    physBlock[i] = blk;
                    physInBlockOffset[i] = base + i;
                }
            } else {
                if (!denseRow) {
                    if constexpr (!std::is_same<Dtype, int8_t>::value) {
                        WaitFlag<HardEvent::S_MTE2>(EVENT_ID0 + curr);  // acquire `topks[curr]`
                    }
                    // The GM source is only 4B-aligned in general (an int32
                    // element offset), so keep the byte-granular DataCopyPad: the
                    // shared helper would pick the 32B-block DataCopy by size
                    // alone, which requires a 32B-aligned source. The uint32
                    // binding lands on the b32 primitive, which accepts that 4B
                    // alignment.
                    DataCopyPad(topks[curr], topkIndicesGm[outputOffset],
                                DataCopyExtParams(1, cnt * sizeof(int32_t), 0, 0, 0),
                                DataCopyPadExtParams<uint32_t>());
                    SetFlag<HardEvent::MTE2_S>(EVENT_ID0 + curr);
                    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0 + curr);
                }
                for (int i = 0; i < cnt; i++) {
                    // Experiment R3: GetValue restored on the topks UB read as
                    // well (MTE2_S pair above keeps the ordering); GM side was
                    // already reverted in R2.
                    uint32_t tokPos = denseRow ? offsetInTopk + i : topks[curr].GetValue(i);
                    // DCache reduces duplicate reads
                    physBlock[i] = blkTbGm.GetValue(tokPos / blockSize);
                    physInBlockOffset[i] = tokPos % blockSize;
                }
                if constexpr (!std::is_same<Dtype, int8_t>::value) {
                    SetFlag<HardEvent::S_MTE2>(EVENT_ID0 + curr);  // release `topks[curr]`
                }
            }

            LocalTensor<Dtype> kInput;
            if constexpr (std::is_same<Dtype, int8_t>::value) {
                kInput = inputBuf[curr];
            } else {
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0 + curr);  // acquire chunk buffers
                kInput = kBufs[curr];
            }
            // Burst copy-in: consecutive ascending/descending indices in the same block
            // are fetched as one run in ascending order; a descending run lands reversed,
            // which is fine — consumers treat the gathered cache as a set. No UB -> UB copies.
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
                       (int32_t)physInBlockOffset[i + iBurst] ==
                           (int32_t)blkOffset + dir * iBurst) {
                    iBurst++;
                }
                // Source token range: [srcTok, srcTok + iBurst) of `blk`, ascending;
                // `blk` is a physical block id, so its GM pitch is the cache's dim-0 stride
                uint32_t srcTok = dir >= 0 ? blkOffset : blkOffset + 1 - iBurst;
                uint32_t kInBytes = iBurst * kvLoraRank * sizeof(Dtype);
                CopyGmToUbufAligned(
                    kInput[i * kvLoraRank],
                    kCacheGm[(uint64_t)blk * MAX(kCacheStride, (uint64_t)blockSize * kvLoraRank) +
                             (uint64_t)srcTok * kvLoraRank],
                    kInBytes);
#ifndef XLITE_GATHER_SPARSE_KV_CACHE_NOPE
                uint32_t peInBytes = iBurst * perPeBytes;
                CopyGmToUbufAligned(
                    peBufs[curr][i * ropeHeadDim],
                    peCacheGm[(uint64_t)blk *
                                  MAX(peCacheStride, (uint64_t)blockSize * ropeHeadDim) +
                              (uint64_t)srcTok * ropeHeadDim],
                    peInBytes);
#endif
                if constexpr (std::is_same<Dtype, int8_t>::value) {
                    uint64_t slot = (uint64_t)blk * blockSize + srcTok;
                    // Per-token scale rows as one multi-burst b32 copy: blockCount
                    // = iBurst contiguous bursts of groupNum * 4B each, strides 0
                    // (the shared helper cannot express a multi-burst copy).
                    DataCopyPad(
                        inputBuf[curr][(uint32_t)(splitScaleOffset + i * scaleStride)]
                            .ReinterpretCast<float>(),
                        scaleCacheGm[slot * groupNum],
                        DataCopyExtParams((uint16_t)iBurst, groupNum * sizeof(float), 0, 0, 0),
                        DataCopyPadExtParams<float>());
                }
            }
            if constexpr (std::is_same<Dtype, int8_t>::value) {
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                // This scalar wait orders prior topks reads before later chunk loads.
                // Recheck topks reuse if this wait or the index-prefetch schedule changes.
                SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
                dequant_c8_rows(kBufs[curr], inputBuf[curr], halfBufs[curr], xBufs[curr], cnt,
                                kvLoraRank, kvLoraRank, splitScaleOffset);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            } else {
                SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0 + curr);
                WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0 + curr);
            }

            // Burst copy-out (UB -> GM): the whole chunk as one contiguous burst.
            uint32_t kOutBytes = cnt * perKBytes;
            CopyUbufToGmAligned(kDenseGm[outputOffset * kvLoraRank], kBufs[curr], kOutBytes);
#ifndef XLITE_GATHER_SPARSE_KV_CACHE_NOPE
            uint32_t peOutBytes = cnt * perPeBytes;
            CopyUbufToGmAligned(peDenseGm[outputOffset * ropeHeadDim], peBufs[curr], peOutBytes);
#endif
            if constexpr (std::is_same<Dtype, int8_t>::value) {
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID4 + curr);
            } else {
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0 + curr);  // release chunk buffers
            }

            curr = (curr + 1) % GATHER_SPARSE_KV_CACHE_BUF_NUM;
        }
    }

    for (uint32_t b = 0; b < GATHER_SPARSE_KV_CACHE_BUF_NUM; b++) {
        if constexpr (std::is_same<Dtype, int8_t>::value) {
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID4 + b);
        } else {
            WaitFlag<HardEvent::S_MTE2>(EVENT_ID0 + b);     // topks[b]
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0 + b);  // chunk buffers
        }
    }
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
