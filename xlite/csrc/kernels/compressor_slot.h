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
// compressor op as garbage addresses. Each program locates the request covering
// its line start with one monotonic cursor carried across lines; the tail line's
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
    // Locating cursor: (locB, locRowStart, locCl, locNB) describes the request
    // covering the next line start; locB == batch means lineStart >= total.
    uint32_t locB = 0;
    uint32_t locRowStart = 0;
    uint32_t locCl = 0;
    uint32_t locNB = 0;
    if (batch > 0) {
        locCl = static_cast<uint32_t>(cachedLens[0]);
        locNB = ((locCl + static_cast<uint32_t>(qLens[0])) / ratio) - (locCl / ratio);
    }
    for (uint32_t L = block_idx;; L += uint32_t(block_num)) {
        const uint32_t lineStart = L * LINE;
        while (locB < batch && locRowStart + locNB <= lineStart) {
            locRowStart += locNB;
            locB++;
            if (locB < batch) {
                locCl = static_cast<uint32_t>(cachedLens[locB]);
                locNB = ((locCl + static_cast<uint32_t>(qLens[locB])) / ratio) - (locCl / ratio);
            }
        }
        if (locB >= batch) {
            break;  // lineStart >= total: no further line exists
        }
        // Per-line slot walk on local copies: advancing b inside the walk must
        // not disturb the locating cursor (the next grid-strided line resumes from it).
        uint32_t b = locB;
        uint32_t cl = locCl;
        uint32_t nB = locNB;
        uint32_t clQ = cl / ratio;
        uint32_t j = lineStart - locRowStart;
        // Cached block-table read: the (request, block index) pair only changes at a
        // storage-block or request boundary; kvBlockTable is never written mid-kernel.
        uint32_t cachedB = UINT32_MAX;
        uint32_t cachedBi = 0;
        int32_t blockId = 0;
        for (uint32_t k = 0; k < LINE; k++) {
            const uint32_t pos = lineStart + k;
            const uint32_t cpos = clQ + j;
            const uint32_t bIdx = cpos / storageBs;
            if (b != cachedB || bIdx != cachedBi) {
                DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE>(
                    kvBlockTableGm[static_cast<uint64_t>(b) * btStride + bIdx]);
                blockId = kvBlockTable[static_cast<uint64_t>(b) * btStride + bIdx];
                cachedB = b;
                cachedBi = bIdx;
            }
            slots[pos] = (blockId <= 0)
                             ? -1
                             : static_cast<int32_t>(blockId * storageBs + (cpos % storageBs));
            j++;
            if (j == nB) {
                // Advance to the next request that OWNS rows — zero-count
                // requests own none and must be skipped, not entered (entering
                // one would derive slots from the wrong request's block table);
                // walking past the last request stops the walk (tail slack).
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
