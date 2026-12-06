/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 */
#pragma once
#include "kernel_operator.h"
#include "kernel_macro.h"

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)

#define PINGPONG 2
#define MSD_MERGE_SCALE 16.0f

// MSD result merge, low-nibble bias compensation, and per-token dequantization.
//
// This AIV kernel performs Step 3 of the MSD W4A8 pipeline:
//   1. Merge:    Y = Y_high × 16 + Y_low
//   2. Bias:     Y = Y + scale_bias  (low nibble -8 offset compensation, 8 × Σ_k (W_int4[k] ×
//   w_scale[k]))
//   3. Dequant:  Y = Y × perTokenScale  (per-token activation dequant)
//
// Input:
//   y_merged  [2*m, n] half   — Mid-stage INT4×INT4 matmul results, interleaved by token:
//                              token r occupies rows (2r = Y_low, 2r+1 = Y_high).
//                              Each output row r pairs low row 2r with high row 2r+1.
//   scaleBiasPtrs  INT64[nRoutedExperts] — full GM pointer array (same storage as group_matmul's
//                              weight/deqScale arrays). Entries outside [startIdx,endIdx) may be
//                              null; the kernel indexes the owning slot by GLOBAL expert id.
//   counts    uint32[nRoutedExperts] — per-expert token counts (un-doubled, same row axis as out).
//                              Indexed by global expert id; only [startIdx,endIdx) carry tokens.
//   startIdx, endIdx      — [startIdx, endIdx) is the range of experts this pass processes
//                              (mirrors group_matmul). The kernel prefetches this local slice of
//                              counts to UB (length endIdx-startIdx, ≤8), scans its prefix sums
//                              to find each row's LOCAL expert id, then re-adds startIdx to index
//                              the global pointer/counts arrays. numExperts=endIdx-startIdx.
//   perTokenScale [m]    float  — per-token activation dequant scale
//   pnum_tokens               — optional dynamic token count (clamps m)
//
// Output:
//   y           [m, n]   bfloat16 — final dequantized result (bf16 for downstream use)

__aicore__ inline void msd_merge_dequant(GM_ADDR y_merged, GM_ADDR scaleBiasPtrs,
                                         GM_ADDR perTokenScale, GM_ADDR y, GM_ADDR pnum_tokens,
                                         uint32_t m, uint32_t n, GM_ADDR counts, uint32_t startIdx,
                                         uint32_t endIdx)
{
    SetAtomicNone();
    set_mask_norm();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);
    // Doc value of the entry-pinned full register for the Level-0
    // isSetMask=false calls below.
    uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};

    if (pnum_tokens) {
        GlobalTensor<uint32_t> pnumTokensGm;
        pnumTokensGm.SetGlobalBuffer((__gm__ uint32_t *)pnum_tokens);
        uint32_t pnum_tokens_val = pnumTokensGm.GetValue(0);
        m = pnum_tokens_val < m ? pnum_tokens_val : m;
    }

    // The per-row scale_bias GM address comes from the scaleBiasPtrs pointer
    // table (S-pipe scalar read, rebound into a fresh GlobalTensor inside the
    // row loop below).
    GlobalTensor<half> mergedGm;
    GlobalTensor<float> scaleGm;
    GlobalTensor<bfloat16_t> outGm;
    GlobalTensor<uint64_t> biasPtrsGm;
    GlobalTensor<uint32_t> countsGm;
    mergedGm.SetGlobalBuffer((__gm__ half *)y_merged);
    scaleGm.SetGlobalBuffer((__gm__ float *)perTokenScale);
    outGm.SetGlobalBuffer((__gm__ bfloat16_t *)y);
    biasPtrsGm.SetGlobalBuffer((__gm__ uint64_t *)scaleBiasPtrs);
    countsGm.SetGlobalBuffer((__gm__ uint32_t *)counts);

    uint32_t numExperts = endIdx - startIdx;

    uint32_t n_pad = ROUND_UP(n, VECTOR_MAX_NUM_OF_FP16);
    uint32_t fp32_rep = DIV_ROUND_UP(n_pad, VECTOR_MAX_NUM_OF_FP32);

    // UB layout: raw 0-based byte offsets, counts_buf additionally 32B
    // aligned; the single segments bind their offset through the (TPosition,
    // addr, size) ctor with a constant position, while the ping-pong slots
    // are raw __ubuf__ pointer arrays (a runtime-indexed LocalTensor array
    // washes the tensor position) rebound at each use site via UbView
    // (kernel_macro.h). No TPipe. low0/low1 span [low | high] of their slot
    // and low_fp32_buf spans [low_fp32_buf | merged_fp32], so the one-shot
    // upcast below converts both halves (and fills both fp32 destinations) in
    // a single Cast.
    uint64_t off = 0;
    __ubuf__ half *low_bufs[PINGPONG];
    low_bufs[0] = reinterpret_cast<__ubuf__ half *>(off);
    off += n_pad * sizeof(half);
    __ubuf__ half *high_bufs[PINGPONG];
    high_bufs[0] = reinterpret_cast<__ubuf__ half *>(off);
    off += n_pad * sizeof(half);
    low_bufs[1] = reinterpret_cast<__ubuf__ half *>(off);
    off += n_pad * sizeof(half);
    high_bufs[1] = reinterpret_cast<__ubuf__ half *>(off);
    off += n_pad * sizeof(half);
    LocalTensor<float> low_fp32_buf(TPosition::VECCALC, (uint32_t)off, 2 * n_pad);
    off += n_pad * sizeof(float);
    LocalTensor<float> merged_fp32(TPosition::VECCALC, (uint32_t)off, n_pad);
    off += n_pad * sizeof(float);
    LocalTensor<float> bias_buf(TPosition::VECCALC, (uint32_t)off, n_pad);
    off += n_pad * sizeof(float);
    __ubuf__ bfloat16_t *out_bufs[PINGPONG];
    out_bufs[0] = reinterpret_cast<__ubuf__ bfloat16_t *>(off);
    off += n_pad * sizeof(bfloat16_t);
    out_bufs[1] = reinterpret_cast<__ubuf__ bfloat16_t *>(off);
    off += n_pad * sizeof(bfloat16_t);
    off = ROUND_UP(off, 32);
    uint32_t counts_pad = ROUND_UP(numExperts * sizeof(uint32_t), 32);
    LocalTensor<uint32_t> counts_buf(TPosition::VECCALC, (uint32_t)off,
                                     counts_pad / sizeof(uint32_t));
    off += counts_pad;

    // Single-row layout: 24B/elem on n_pad + the counts slice; the host mirrors
    // this as MSD_MERGE_DEQUANT_MAX_N (XliteOpMSDMergeDequant).
    assert(off <= UB_SIZE);

    int event_id = 0;

    // Rolling expert locator: rows advance monotonically and experts partition
    // the row axis by counts prefix sums, so a block's expert id only ever
    // moves forward.
    uint32_t expert_id = 0;
    uint32_t curr_expert_row = 0;
    // Raw UB view of the prefetched counts slice: the entry MTE2_S pair above
    // fences the load once and the table is never rewritten, so the per-row
    // GetValue pipe handling is pure overhead.
    __ubuf__ uint32_t *countsPtr = reinterpret_cast<__ubuf__ uint32_t *>(counts_buf.GetPhyAddr());

    // counts, GM -> UB; fence to the S pipe, whose scalar expert scan reads
    // counts_buf every row (cross-pipe UB reads need an explicit event flag).
    const uint32_t countsBytes = numExperts * sizeof(uint32_t);
    CopyGmToUbufAligned(counts_buf, countsGm[startIdx], countsBytes);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);

    for (uint32_t row = block_idx; row < m; row += block_num) {
        uint32_t low_row_offset = (2 * row) * n;
        uint32_t high_row_offset = (2 * row + 1) * n;

        // per-token scale of this row
        float tokenScale = scaleGm.GetValue(row);

        // Rolling expert locator: resume from where the previous row's scan
        // stopped and advance to this row's expert. Rows advance monotonically
        // and experts partition the row axis by counts prefix sums, so the
        // scan only ever moves forward — amortized O(1) per row.
        while (expert_id + 1 < numExperts && row >= curr_expert_row + countsPtr[expert_id]) {
            curr_expert_row += countsPtr[expert_id];
            expert_id++;
        }

        // low, high, from GM -> UB. Interleaved layout: token r's low is row
        // 2r, high is row 2r+1. GM rows 2r and 2r+1 are contiguous, and the UB
        // low/high buffers are adjacent (high = low + n_pad), so when n is a
        // multiple of the 128-element vector granularity (no pad between the
        // halves) one 2-row block copy moves both; otherwise the pad forces
        // two row copies.
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0 + event_id);
        if (n % VECTOR_MAX_NUM_OF_FP16 == 0) {  // n_pad(for cast) == n, only need one copy
            CopyGmToUbufAligned(UbView(low_bufs[event_id], 2 * n_pad), mergedGm[low_row_offset],
                                2 * n * sizeof(half));
        } else {
            CopyGmToUbufAligned(UbView(low_bufs[event_id], 2 * n_pad), mergedGm[low_row_offset],
                                n * sizeof(half));
            CopyGmToUbufAligned(UbView(high_bufs[event_id], n_pad), mergedGm[high_row_offset],
                                n * sizeof(half));
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0 + event_id);

        // cast(Y_low, Y_high), fp16 -> fp32: one shot fills [low_fp32_buf | merged]
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0 + event_id);
        ConvertInput(low_fp32_buf, UbView(low_bufs[event_id], 2 * n_pad), fp32_rep * 2);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + event_id);
        PipeBarrier<PIPE_V>();

        // scale_bias, GM -> UB. Single buffer, reloaded every row: the reload
        // waits until the previous row's reader (the bias-consuming Add)
        // releases the buffer, then the copy-done flag hands it to this row's
        // Add. The row's GM address is read from the pointer table (S pipe)
        // and rebound into a fresh GlobalTensor.
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
        GlobalTensor<float> bias_row_gm;
        bias_row_gm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(
            static_cast<uintptr_t>(biasPtrsGm.GetValue(startIdx + expert_id))));
        CopyGmToUbufAligned(bias_buf, bias_row_gm, n * sizeof(float));
        SetFlag<HardEvent::MTE2_V>(EVENT_ID2);

        // merged = Y_high × 16 + Y_low. n_pad is an exact repeat envelope
        // (fp32_rep repeats x 64 lanes); isSetMask=false reads the
        // entry-pinned full mask.
        Muls<float, false>(merged_fp32, merged_fp32, float(MSD_MERGE_SCALE), fullMask,
                           (uint8_t)fp32_rep, UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        Add<float, false>(merged_fp32, merged_fp32, low_fp32_buf, fullMask, (uint8_t)fp32_rep,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();

        // merged = merged + scale_bias
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
        Add<float, false>(merged_fp32, merged_fp32, bias_buf, fullMask, (uint8_t)fp32_rep,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
        PipeBarrier<PIPE_V>();

        // merged = merged * scale
        Muls<float, false>(merged_fp32, merged_fp32, tokenScale, fullMask, (uint8_t)fp32_rep,
                           UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();

        // cast(merged) -> out_bufs (f32 -> bf16, round-to-nearest-even)
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0 + event_id);
        ConvertOutput(UbView(out_bufs[event_id], n_pad), merged_fp32, fp32_rep);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0 + event_id);
        PipeBarrier<PIPE_V>();

        // out_buf UB -> GM (output is [m, n]: write the merged result to row r).
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0 + event_id);
        CopyUbufToGmAligned(outGm[row * n], UbView(out_bufs[event_id], n_pad),
                            n * sizeof(bfloat16_t));
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0 + event_id);

        event_id = 1 - event_id;
    }

    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
}

#define MSD_MERGE_DEQUANT_FUNC_DEFINE(dtype)                                                    \
    extern "C" __global__ __aicore__ void msd_merge_dequant_##dtype(                            \
        GM_ADDR y_merged, GM_ADDR scaleBiasPtrs, GM_ADDR perTokenScale, GM_ADDR y,              \
        GM_ADDR pnum_tokens, uint32_t m, uint32_t n, GM_ADDR counts, uint32_t startIdx,         \
        uint32_t endIdx)                                                                        \
    {                                                                                           \
        msd_merge_dequant(y_merged, scaleBiasPtrs, perTokenScale, y, pnum_tokens, m, n, counts, \
                          startIdx, endIdx);                                                    \
    }
#else
#define MSD_MERGE_DEQUANT_FUNC_DEFINE(dtype)                                            \
    extern "C" __global__ __aicore__ void msd_merge_dequant_##dtype(                    \
        GM_ADDR y_merged, GM_ADDR scaleBiasPtrs, GM_ADDR perTokenScale, GM_ADDR y,      \
        GM_ADDR pnum_tokens, uint32_t m, uint32_t n, GM_ADDR counts, uint32_t startIdx, \
        uint32_t endIdx)                                                                \
    {                                                                                   \
    }
#endif
