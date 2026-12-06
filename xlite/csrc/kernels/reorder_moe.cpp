/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
 */

#include "kernel_operator.h"
#include "kernel_macro.h"

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)

__aicore__ inline void reorder_moe_kernel(GM_ADDR input, GM_ADDR output, GM_ADDR counts,
                                          uint32_t moeEpSize, uint32_t nRoutedExperts,
                                          uint32_t hiddenSize, uint32_t localStart,
                                          uint32_t localEnd, uint32_t forward, uint32_t elemBytes)
{
    SetAtomicNone();
    set_mask_norm();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);

    uint32_t nLocalExperts = localEnd - localStart;
    uint32_t numPairs = moeEpSize * nLocalExperts;
    if (numPairs == 0)
        return;

    // distribute pairs across blocks
    uint32_t pairStart, pairEnd;
    uint32_t remain = numPairs % block_num;
    uint32_t avg = numPairs / block_num;
    if (block_idx < remain) {
        pairStart = block_idx * avg + block_idx;
        pairEnd = pairStart + avg + 1;
    } else {
        pairStart = block_idx * avg + remain;
        pairEnd = pairStart + avg;
    }

    if (pairStart >= numPairs)
        return;

    // --- load counts into UB ---
    uint32_t countsBytes = moeEpSize * nRoutedExperts * sizeof(int32_t);

    // GM bases as raw __gm__ pointers; views are pinned at each use site
    // (GmView).
    __gm__ int32_t *countsGm = (__gm__ int32_t *)counts;
    __gm__ int8_t *inputGm = (__gm__ int8_t *)input;
    __gm__ int8_t *outputGm = (__gm__ int8_t *)output;

    // The offset tables keep raw __ubuf__ pointers for the scalar (S-pipe)
    // reads/writes; the counts staging load keeps a LocalTensor at the same
    // address, and the data ping-pong halves stay raw __ubuf__ pointers
    // (a6d49217 form) with the tensor view pinned at each use site (UbView) so
    // the position stays compile-time.
    uint64_t off = 0;
    __ubuf__ int32_t *countsBuf = (__ubuf__ int32_t *)((uintptr_t)off);
    LocalTensor<int32_t> countsLocal(TPosition::VECCALC, (uint32_t)off,
                                     ROUND_UP(countsBytes, VECTOR_MAX_BYTESIZE) / sizeof(int32_t));
    off += ROUND_UP(countsBytes, VECTOR_MAX_BYTESIZE);
    // expertOffsets[0..nLocalExperts): running offset of each expert in expert-grouped layout
    __ubuf__ int32_t *expertOffsets = (__ubuf__ int32_t *)((uintptr_t)off);
    off += ROUND_UP(nLocalExperts * sizeof(int32_t), VECTOR_MAX_BYTESIZE);
    // chunkOffsets[0..moeEpSize): token offset of each source chunk in source-grouped layout
    __ubuf__ int32_t *chunkOffsets = (__ubuf__ int32_t *)((uintptr_t)off);
    off += ROUND_UP(moeEpSize * sizeof(int32_t), VECTOR_MAX_BYTESIZE);
    // The three offset tables above must leave room for the copy staging area;
    // otherwise UB_SIZE - off would underflow uint32 and the staging copy would
    // run past UB.
    assert(off <= UB_SIZE);
    uint32_t dataBufSize = UB_SIZE - (uint32_t)off;
    // Each staging half gets half of the leftover UB (32B-aligned) so the
    // MTE2 load of sub-chunk k+1 can overlap the MTE3 store of sub-chunk k.
    uint32_t chunkBufSize = ROUND_DOWN(dataBufSize / 2, BLOCK_SIZE);
    assert(chunkBufSize >= BLOCK_SIZE);
    __ubuf__ int8_t *dataBuf[2] = {(__ubuf__ int8_t *)((uintptr_t)off),
                                   (__ubuf__ int8_t *)((uintptr_t)(off + chunkBufSize))};

    DataCopy(countsLocal, GmView(countsGm),
             DataCopyParams(1, (uint16_t)DIV_ROUND_UP(countsBytes, BLOCK_SIZE), 0, 0));
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

    // --- compute chunkOffsets and expertOffsets from counts ---
    int32_t chunkAccum = 0;
    for (uint32_t i = 0; i < moeEpSize; i++) {
        chunkOffsets[i] = chunkAccum;
        for (uint32_t e = localStart; e < localEnd; e++) {
            chunkAccum += countsBuf[i * nRoutedExperts + e];
        }
    }
    int32_t running = 0;
    for (uint32_t e = localStart; e < localEnd; e++) {
        expertOffsets[e - localStart] = running;
        for (uint32_t i = 0; i < moeEpSize; i++) {
            running += countsBuf[i * nRoutedExperts + e];
        }
    }
    PipeBarrier<PIPE_V>();

    // --- iterate all pairs, each block copies its assigned pairs ---
    uint32_t tileBytes = hiddenSize * elemBytes;

    // Seed both MTE3->MTE2 flags so the first wait of each buffer can consume.
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);

    // Copy engine, split.cpp protocol: sub-chunk k is loaded into dataBuf[k % 2]
    // and stored one sub-chunk later from dataBuf[(k-1) % 2], so MTE2 (GM->UB)
    // loads overlap MTE3 (UB->GM) stores. The store is deferred across pair
    // boundaries too: input is only read and output only written (disjoint GM
    // tensors), so ordering between a pair's load and an earlier pair's store
    // is not a hazard — the event flags alone guard UB buffer reuse.
    uint32_t curr = 0;
    bool hasPending = false;
    uint64_t pendDstOff = 0;
    uint32_t pendBytes = 0;
    uint32_t p = 0;
    for (uint32_t i = 0; i < moeEpSize; i++) {
        int32_t chunkRun = chunkOffsets[i];
        for (uint32_t e = localStart; e < localEnd; e++, p++) {
            int32_t cnt = countsBuf[i * nRoutedExperts + e];
            if (cnt == 0)
                continue;

            int32_t srcOff, dstOff;
            if (forward) {
                srcOff = chunkRun;
                dstOff = expertOffsets[e - localStart];
            } else {
                srcOff = expertOffsets[e - localStart];
                dstOff = chunkRun;
            }

            if (p >= pairStart && p < pairEnd) {
                uint64_t srcByteOff = (uint64_t)srcOff * tileBytes;
                uint64_t dstByteOff = (uint64_t)dstOff * tileBytes;
                uint64_t totalBytes = (uint64_t)cnt * tileBytes;

                for (uint64_t bo = 0; bo < totalBytes; bo += chunkBufSize) {
                    uint32_t chunk = (bo + chunkBufSize > totalBytes) ? (uint32_t)(totalBytes - bo)
                                                                      : chunkBufSize;

                    // Store the previous sub-chunk from dataBuf[1 - curr].
                    if (hasPending) {
                        uint32_t wbuf = 1 - curr;
                        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0 + wbuf);
                        CopyUbufToGmAligned(GmView(outputGm + pendDstOff),
                                            UbView(dataBuf[wbuf], chunkBufSize), pendBytes);
                        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0 + wbuf);
                    }

                    // Load this sub-chunk into dataBuf[curr].
                    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0 + curr);
                    CopyGmToUbufAligned(UbView(dataBuf[curr], chunkBufSize),
                                        GmView(inputGm + srcByteOff + bo), chunk);
                    SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0 + curr);

                    pendDstOff = dstByteOff + bo;
                    pendBytes = chunk;
                    hasPending = true;
                    curr = 1 - curr;
                }
            }

            // always advance offsets for the next pair
            expertOffsets[e - localStart] += cnt;
            chunkRun += cnt;
        }
    }

    // Flush the last buffered sub-chunk.
    if (hasPending) {
        uint32_t wbuf = 1 - curr;
        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0 + wbuf);
        CopyUbufToGmAligned(GmView(outputGm + pendDstOff), UbView(dataBuf[wbuf], chunkBufSize),
                            pendBytes);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0 + wbuf);
    }

    // Drain both staging halves before kernel exit.
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    PipeBarrier<PIPE_ALL>();
}

extern "C" __global__ __aicore__ void reorder_moe(GM_ADDR input, GM_ADDR output, GM_ADDR counts,
                                                  uint32_t moeEpSize, uint32_t nRoutedExperts,
                                                  uint32_t hiddenSize, uint32_t localStart,
                                                  uint32_t localEnd, uint32_t forward,
                                                  uint32_t elemBytes)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    reorder_moe_kernel(input, output, counts, moeEpSize, nRoutedExperts, hiddenSize, localStart,
                       localEnd, forward, elemBytes);
}
#endif
