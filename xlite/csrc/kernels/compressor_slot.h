/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 */
#pragma once
#include "kernel_operator.h"
#include "kernel_macro.h"

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
// Per-block FLAT slot mapping of a compressed cache, derived on device.
// For request b's compressed rows j
// (compressedPos = cl/r + j):
//   slot = block_table[b][compressedPos / storageBs] * storageBs + compressedPos % storageBs
// with the aclnn op's sentinel semantics (physical block id <= 0 -> -1: block 0
// is the null block).
//
// WORK DECOMPOSITION — one 64B line (16 int32 slots) per program unit: a
// program owns whole cache lines and never shares one with another program.
// Scattered per-row scalar GM stores from concurrent programs LOSE updates
// when the rows of two requests share a line; the lost slots then reach the
// compressor op as garbage addresses. Each program walks the request list to
// locate the request covering its line start (O(batch) scalar reads, batch
// <= 1024) and scalar-writes only inside its own line; the tail line's
// beyond-total slack stays unwritten (buffers carry headroom).
__aicore__ inline void compressor_slot_impl(__gm__ const int32_t *kvBlockTable, uint32_t btStride,
                                            __gm__ const int32_t *cachedLens,
                                            __gm__ const int32_t *qLens, __gm__ int32_t *slots,
                                            uint32_t batch, uint32_t ratio, uint32_t storageBs)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    constexpr uint32_t LINE = 16;  // one 64B line = 16 int32 slots
    // Scalar GM accesses run through the dcache; metadata may have just been
    // DMA-updated, so dcci each line before reads and after writes.
    GlobalTensor<int32_t> kvBlockTableGm;
    kvBlockTableGm.SetGlobalBuffer((__gm__ int32_t *)kvBlockTable);
    GlobalTensor<int32_t> cachedLensGm;
    cachedLensGm.SetGlobalBuffer((__gm__ int32_t *)cachedLens);
    GlobalTensor<int32_t> qLensGm;
    qLensGm.SetGlobalBuffer((__gm__ int32_t *)qLens);
    GlobalTensor<int32_t> slotsGm;
    slotsGm.SetGlobalBuffer(slots);
    for (uint32_t i = 0; i < batch; i += LINE) {
        DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE>(cachedLensGm[i]);
        DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE>(qLensGm[i]);
    }
    uint32_t total = 0;
    for (uint32_t b = 0; b < batch; b++) {
        const uint32_t cl = static_cast<uint32_t>(cachedLens[b]);
        total += ((cl + static_cast<uint32_t>(qLens[b])) / ratio) - (cl / ratio);
    }
    const uint32_t nLines = (total + LINE - 1) / LINE;
    for (uint32_t L = block_idx; L < nLines; L += uint32_t(block_num)) {
        const uint32_t lineStart = L * LINE;
        // Locate the request whose row range covers lineStart.
        uint32_t rowStart = 0;
        uint32_t b = 0;
        uint32_t cl = 0;
        uint32_t nB = 0;
        while (b < batch) {
            cl = static_cast<uint32_t>(cachedLens[b]);
            nB = ((cl + static_cast<uint32_t>(qLens[b])) / ratio) - (cl / ratio);
            if (rowStart + nB > lineStart) {
                break;
            }
            rowStart += nB;
            b++;
        }
        if (b >= batch) {
            break;  // unreachable for L < nLines
        }
        uint32_t clQ = cl / ratio;
        uint32_t j = lineStart - rowStart;
        for (uint32_t k = 0; k < LINE; k++) {
            const uint32_t pos = lineStart + k;
            if (pos >= total) {
                break;  // tail slack: leave unwritten (buffers carry headroom)
            }
            const uint32_t cpos = clQ + j;
            const uint32_t bIdx = cpos / storageBs;
            DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE>(
                kvBlockTableGm[static_cast<uint64_t>(b) * btStride + bIdx]);
            const int32_t blockId = kvBlockTable[static_cast<uint64_t>(b) * btStride + bIdx];
            slots[pos] = (blockId <= 0)
                             ? -1
                             : static_cast<int32_t>(blockId * storageBs + (cpos % storageBs));
            j++;
            if (j == nB) {
                // Advance to the next request that OWNS rows — zero-count
                // requests own none and must be skipped, not entered (entering
                // one would derive slots from the wrong request's block table).
                do {
                    b++;
                    if (b >= batch) {
                        break;
                    }
                    cl = static_cast<uint32_t>(cachedLens[b]);
                    nB = ((cl + static_cast<uint32_t>(qLens[b])) / ratio) - (cl / ratio);
                } while (nB == 0);
                if (b >= batch) {
                    break;
                }
                clQ = cl / ratio;
                j = 0;
            }
        }
        // Stores sit dirty in the dcache; programs own whole lines, so one flush
        // per line publishes them.
        DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE>(slotsGm[lineStart]);
    }
}

#define COMPRESSOR_SLOT_FUNC_DEFINE(dtype)                                                     \
    extern "C" __global__ __aicore__ void compressor_slot_##dtype(                             \
        GM_ADDR kvBlockTable, uint32_t btStride, GM_ADDR cachedLens, GM_ADDR qLens,            \
        GM_ADDR outSlots, uint32_t batch, uint32_t ratio, uint32_t storageBs)                  \
    {                                                                                          \
        compressor_slot_impl(reinterpret_cast<__gm__ const int32_t *>(kvBlockTable), btStride, \
                             reinterpret_cast<__gm__ const int32_t *>(cachedLens),             \
                             reinterpret_cast<__gm__ const int32_t *>(qLens),                  \
                             reinterpret_cast<__gm__ int32_t *>(outSlots), batch, ratio,       \
                             storageBs);                                                       \
    }
#else
// Host-side compilation unit stub (mirrors COMPRESSOR_FUNC_DEFINE's #else branch).
#define COMPRESSOR_SLOT_FUNC_DEFINE(dtype)                                          \
    extern "C" __global__ __aicore__ void compressor_slot_##dtype(                  \
        GM_ADDR kvBlockTable, uint32_t btStride, GM_ADDR cachedLens, GM_ADDR qLens, \
        GM_ADDR outSlots, uint32_t batch, uint32_t ratio, uint32_t storageBs)       \
    {                                                                               \
    }
#endif
