/*
 * Copyright (C) 2025 - 2026. Huawei Technologies Co., Ltd. All rights reserved.
 *
 * EPLB gate-output remap: scatter ForwardMoEGate outputs from logical [M, nRoutedExperts]
 * columns to physical [M, totalPhysicalExperts] columns via log2phy (logical→physical slot).
 *
 * Two concerns, fused in one AIV kernel, one token-tile per block-iteration:
 *   weights: wOut[t, log2phy[L]] = wIn[t, L]            (BF16/FP32, dtype-agnostic byte copy)
 *   routing: if bit (t, L) set in rIn → set bit (t, log2phy[L]) in rOut   (BIT1, bit-test-set)
 *
 * log2phy is a bijection logical→physical on this rank, so the scatter is collision-free.
 * rOut rows are zeroed in-UB before bit-set (bitmapSet is OR); padding rows [m, M) of rIn are
 * already zero (ForwardMoEGate memsets them), so rOut padding is naturally zero.
 */
#include "kernel_operator.h"
#include "kernel_macro.h"

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)

__aicore__ inline void remap_gate_outputs_kernel(GM_ADDR wIn, GM_ADDR rIn, GM_ADDR wOut,
                                                 GM_ADDR rOut, GM_ADDR log2phy, uint32_t M,
                                                 uint32_t nRoutedExperts,
                                                 uint32_t totalPhysicalExperts, uint32_t elemBytes)
{
    SetAtomicNone();
    set_mask_norm();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);

    if (M == 0 || nRoutedExperts == 0 || totalPhysicalExperts == 0 || elemBytes == 0) {
        return;
    }

    uint32_t log2phyBytes = nRoutedExperts * sizeof(uint32_t);
    uint32_t wInRowBytes = nRoutedExperts * elemBytes;
    uint32_t wOutRowBytes = totalPhysicalExperts * elemBytes;
    uint32_t rInRowBytes = DIV_ROUND_UP(nRoutedExperts, 8);
    uint32_t rOutRowBytes = DIV_ROUND_UP(totalPhysicalExperts, 8);

    GlobalTensor<uint8_t> wInGm;
    wInGm.SetGlobalBuffer((__gm__ uint8_t *)wIn);
    GlobalTensor<uint8_t> rInGm;
    rInGm.SetGlobalBuffer((__gm__ uint8_t *)rIn);
    GlobalTensor<uint8_t> wOutGm;
    wOutGm.SetGlobalBuffer((__gm__ uint8_t *)wOut);
    GlobalTensor<uint8_t> rOutGm;
    rOutGm.SetGlobalBuffer((__gm__ uint8_t *)rOut);
    GlobalTensor<uint8_t> log2phyGm;
    log2phyGm.SetGlobalBuffer((__gm__ uint8_t *)log2phy);

    // UB layout: log2phy | wInRow | wOutRow | rInRow | rOutRow. Each segment is rounded up to
    // VECTOR_MAX_BYTESIZE (256B) so the Duplicate zeroing (one 256B repeat) cannot overrun
    // into the next segment (same pattern as permutation.cpp). The raw __ubuf__ pointers below
    // carry the S-pipe scalar accesses (log2phy reads, per-expert byte scatter, bitmap
    // test/set); the LocalTensors bind the same addresses for the MTE staging copies and the
    // vector zeroing.
    uint32_t log2phyAddr = 0;
    uint32_t wInRowAddr = log2phyAddr + ROUND_UP(log2phyBytes, VECTOR_MAX_BYTESIZE);
    uint32_t wOutRowAddr = wInRowAddr + ROUND_UP(wInRowBytes, VECTOR_MAX_BYTESIZE);
    uint32_t rInRowAddr = wOutRowAddr + ROUND_UP(wOutRowBytes, VECTOR_MAX_BYTESIZE);
    uint32_t rOutRowAddr = rInRowAddr + ROUND_UP(rInRowBytes, VECTOR_MAX_BYTESIZE);

    __ubuf__ uint32_t *log2phyUbuf = (__ubuf__ uint32_t *)((uintptr_t)log2phyAddr);
    __ubuf__ uint8_t *wInRow = (__ubuf__ uint8_t *)((uintptr_t)wInRowAddr);
    __ubuf__ uint8_t *wOutRow = (__ubuf__ uint8_t *)((uintptr_t)wOutRowAddr);
    __ubuf__ uint8_t *rInRow = (__ubuf__ uint8_t *)((uintptr_t)rInRowAddr);
    __ubuf__ uint8_t *rOutRow = (__ubuf__ uint8_t *)((uintptr_t)rOutRowAddr);

    LocalTensor<uint8_t> log2phyUb(TPosition::VECCALC, log2phyAddr,
                                   ROUND_UP(log2phyBytes, VECTOR_MAX_BYTESIZE));
    LocalTensor<uint8_t> wInRowUb(TPosition::VECCALC, wInRowAddr,
                                  ROUND_UP(wInRowBytes, VECTOR_MAX_BYTESIZE));
    LocalTensor<uint8_t> wOutRowUb(TPosition::VECCALC, wOutRowAddr,
                                   ROUND_UP(wOutRowBytes, VECTOR_MAX_BYTESIZE));
    LocalTensor<uint8_t> rInRowUb(TPosition::VECCALC, rInRowAddr,
                                  ROUND_UP(rInRowBytes, VECTOR_MAX_BYTESIZE));
    LocalTensor<uint8_t> rOutRowUb(TPosition::VECCALC, rOutRowAddr,
                                   ROUND_UP(rOutRowBytes, VECTOR_MAX_BYTESIZE));
    // uint32 views over the two zeroed rows: Duplicate needs a typed tensor; the
    // element count covers the same 256B-rounded segment.
    LocalTensor<uint32_t> wOutRowZero(
        TPosition::VECCALC, wOutRowAddr,
        ROUND_UP(wOutRowBytes, VECTOR_MAX_BYTESIZE) / sizeof(uint32_t));
    LocalTensor<uint32_t> rOutRowZero(
        TPosition::VECCALC, rOutRowAddr,
        ROUND_UP(rOutRowBytes, VECTOR_MAX_BYTESIZE) / sizeof(uint32_t));

    // Load log2phy once per block (small: nRoutedExperts * 4B). The S-pipe reads it
    // inside the loop; a full barrier guarantees the MTE2 load completes first.
    CopyGmToUbufAligned(log2phyUb, log2phyGm, log2phyBytes);
    PipeBarrier<PIPE_ALL>();

    // Per-token phases are serialized with PipeBarrier<PIPE_ALL>: the scalar S-pipe scatter
    // reads wInRow/rInRow (loaded by MTE2) and reads/writes wOutRow/rOutRow (zeroed by V), so
    // each phase needs a full drain. Heavier than set_flag/wait_flag pairing but trivially correct.
    for (uint32_t t = GetBlockIdx(); t < M; t += GetBlockNum()) {
        // ===== weights scatter: wOut[t, log2phy[L]] = wIn[t, L] =====
        CopyGmToUbufAligned(wInRowUb, wInGm[(uint64_t)t * wInRowBytes], wInRowBytes);
        // Level-0 isSetMask=false under the entry-pinned full mask: the count
        // is an exact repeat envelope (64 u32 per 256B repeat, segment
        // 256B-rounded), so the covered span is identical.
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        Duplicate<uint32_t, false>(wOutRowZero, (uint32_t)0, fullMask,
                                   (uint8_t)DIV_ROUND_UP(wOutRowBytes, VECTOR_MAX_BYTESIZE),
                                   (uint16_t)1, (uint8_t)8);
        PipeBarrier<PIPE_ALL>();  // wInRow loaded, wOutRow zeroed
        for (uint32_t L = 0; L < nRoutedExperts; L++) {
            uint32_t phy = log2phyUbuf[L];
            __ubuf__ uint8_t *dst = wOutRow + (uint64_t)phy * elemBytes;
            __ubuf__ uint8_t *src = wInRow + (uint64_t)L * elemBytes;
            for (uint32_t k = 0; k < elemBytes; k++) {
                dst[k] = src[k];
            }
        }
        PipeBarrier<PIPE_ALL>();  // scatter done
        CopyUbufToGmAligned(wOutGm[(uint64_t)t * wOutRowBytes], wOutRowUb, wOutRowBytes);
        PipeBarrier<PIPE_ALL>();  // store done, UB reusable next iteration

        // ===== routing bit scatter: if bit(t,L) in rIn → set bit(t, log2phy[L]) in rOut =====
        CopyGmToUbufAligned(rInRowUb, rInGm[(uint64_t)t * rInRowBytes], rInRowBytes);
        Duplicate<uint32_t, false>(rOutRowZero, (uint32_t)0, fullMask,
                                   (uint8_t)DIV_ROUND_UP(rOutRowBytes, VECTOR_MAX_BYTESIZE),
                                   (uint16_t)1, (uint8_t)8);
        PipeBarrier<PIPE_ALL>();  // rInRow loaded, rOutRow zeroed
        __ubuf__ uint64_t *rInRow64 = (__ubuf__ uint64_t *)rInRow;
        __ubuf__ uint64_t *rOutRow64 = (__ubuf__ uint64_t *)rOutRow;
        for (uint32_t L = 0; L < nRoutedExperts; L++) {
            if (bitmapTest(rInRow64, L)) {
                bitmapSet(rOutRow64, log2phyUbuf[L]);
            }
        }
        PipeBarrier<PIPE_ALL>();  // bit-set done
        CopyUbufToGmAligned(rOutGm[(uint64_t)t * rOutRowBytes], rOutRowUb, rOutRowBytes);
        PipeBarrier<PIPE_ALL>();  // store done, UB reusable next iteration
    }
}

extern "C" __global__ __aicore__ void remap_gate_outputs(GM_ADDR wIn, GM_ADDR rIn, GM_ADDR wOut,
                                                         GM_ADDR rOut, GM_ADDR log2phy, uint32_t M,
                                                         uint32_t nRoutedExperts,
                                                         uint32_t totalPhysicalExperts,
                                                         uint32_t elemBytes)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    remap_gate_outputs_kernel(wIn, rIn, wOut, rOut, log2phy, M, nRoutedExperts,
                              totalPhysicalExperts, elemBytes);
}
#endif
