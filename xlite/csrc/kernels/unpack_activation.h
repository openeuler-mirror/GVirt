/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 */
#pragma once
#include "kernel_operator.h"
#include "kernel_macro.h"
#include "kernel_param.h"

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)

// Unpack INT8 activations stored as packed INT8 into interleaved low/high INT4
// rows for MSD (Mixed-precision Split-activation Decomposition) computation.
//
// Input:  act_packed [m, k] INT8, where each byte holds two INT4:
//         - Low  4 bits (bits 0-3): even-index INT4 (unsigned nibble 0-15)
//         - High 4 bits (bits 4-7): odd-index  INT4 (signed, via int8/16 floor)
//
// Output: act_out [2m, k/2] packed-INT4 — interleaved low/high rows, 2 per byte, signed [-8,7]
//         For input token at row r, the two output rows are:
//           row 2r     = low  nibbles of token r
//           row 2r + 1 = high nibbles of token r
//
// MSD principle: INT8 = high_nibble × 16 + low_nibble
//   high_nibble = floor(x / 16) (already signed from int8 arithmetic)
//   low_nibble  = float(int8 & 0x0F) - 8 (sign-extend, 8 will be compensate in scale_bias)

// Pack chains (both start from INT8 → FP16): high nibble floor(int8/16) is
// already signed in [-8,7] — Cast with CAST_FLOOR keeps the signed quotient;
// low nibble And(int8, 0x0F) gives [0,15], sign-extended to [-8,7] by the -8.0
// Adds, so the value re-packs exactly — Cast with CAST_NONE.

// Storage discipline: every UB window is a raw __ubuf__ pointer (byte offsets
// from 0) pinned to LocalTensor views via UbView at each use site, keeping
// tensor positions compile-time (--cce-auto-sync would otherwise arm a
// set_flag/wait_flag pair around every annotated call); two-dtype slots rebind
// the same address through the same casts.

// Load one task's packed INT8 rows from GM into a UB input buffer (MTE2 pipe);
// chunk rows are GM-contiguous so the whole chunk moves as one flat burst.
__aicore__ inline void unpack_load(__ubuf__ int8_t **in_bufs, __gm__ int8_t *packed_gm,
                                   uint32_t k_pad, uint64_t gm_base, uint32_t bytes, uint32_t eid)
{
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0 + eid);
    CopyGmToUbufAligned(UbView(in_bufs[eid], k_pad), GmView(packed_gm + gm_base), bytes);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0 + eid);
}

// Compute one task's rows (V pipe): the repeat envelopes and views are
// chunk-scaled, so rows==1 reproduces the legacy per-row sequence bit-exactly.
__aicore__ inline void unpack_compute(__ubuf__ int8_t **in_bufs, __ubuf__ int8_t **out_low_bufs,
                                      __ubuf__ int8_t **out_high_bufs, __ubuf__ int8_t *low_and_buf,
                                      __ubuf__ half *work_fp16, __ubuf__ half *fp16_buf,
                                      __ubuf__ int16_t *vand_mask, uint32_t k_pad, uint32_t kh_pad,
                                      uint32_t fp16_rep, uint32_t int16_rep, uint32_t eid)
{
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0 + eid);
    // Counts are exact repeat envelopes (fp16_rep x 128 f16 lanes,
    // int16_rep x 128 i16 lanes); isSetMask=false reads the entry-pinned full
    // mask instead of the count form's per-call mask dance.
    uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
    And<int16_t, false>(UbView((__ubuf__ int16_t *)low_and_buf, k_pad / 2),
                        UbView((__ubuf__ int16_t *)in_bufs[eid], k_pad / 2),
                        UbView(vand_mask, k_pad), fullMask, (uint8_t)int16_rep,
                        BinaryRepeatParams(1, 1, 1, 8, 8, 8));
    Cast<half, int8_t, false>(UbView(fp16_buf, k_pad), UbView(in_bufs[eid], k_pad),
                              RoundMode::CAST_NONE, fullMask, (uint8_t)fp16_rep,
                              UnaryRepeatParams(1, 1, 8, 4));
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + eid);

    Cast<half, int8_t, false>(UbView(work_fp16, k_pad), UbView(low_and_buf, k_pad),
                              RoundMode::CAST_NONE, fullMask, (uint8_t)fp16_rep,
                              UnaryRepeatParams(1, 1, 8, 4));
    Muls<half, false>(UbView(fp16_buf, k_pad), UbView(fp16_buf, k_pad), (half)0.0625, fullMask,
                      (uint8_t)fp16_rep, UnaryRepeatParams(1, 1, 8, 8));
    PipeBarrier<PIPE_V>();

    Adds<half, false>(UbView(work_fp16, k_pad), UbView(work_fp16, k_pad), (half)-8.0, fullMask,
                      (uint8_t)fp16_rep, UnaryRepeatParams(1, 1, 8, 8));
    PipeBarrier<PIPE_V>();

    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0 + eid);
    Cast<int4b_t, half, false>(UbView((__ubuf__ int4b_t *)(out_low_bufs[eid]), 2 * kh_pad),
                               UbView(work_fp16, k_pad), RoundMode::CAST_NONE, fullMask,
                               (uint8_t)fp16_rep, UnaryRepeatParams(1, 1, 2, 8));
    Cast<int4b_t, half, false>(UbView((__ubuf__ int4b_t *)(out_high_bufs[eid]), 2 * kh_pad),
                               UbView(fp16_buf, k_pad), RoundMode::CAST_FLOOR, fullMask,
                               (uint8_t)fp16_rep, UnaryRepeatParams(1, 1, 2, 8));
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0 + eid);
}

// Store one task's low/high INT4 output rows from UB to GM (MTE3 pipe): a 2D
// block burst per nibble plane for multi-row chunks, CopyUbufToGmAligned for
// single rows.
__aicore__ inline void unpack_store(__gm__ int8_t *low_gm, __ubuf__ int8_t **out_low_bufs,
                                    __ubuf__ int8_t **out_high_bufs, uint32_t kh_pad,
                                    uint64_t gm_row, uint32_t k_half, uint32_t rows, uint32_t eid)
{
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0 + eid);
    // Even GM rows carry the low nibbles, odd rows the high nibbles.
    __gm__ int8_t *low_base = low_gm + 2 * gm_row * k_half;
    __gm__ int8_t *high_base = low_gm + (2 * gm_row + 1) * k_half;
    if (rows > 1) {
        const DataCopyParams burst(rows, k_half / BLOCK_SIZE, 0, k_half / BLOCK_SIZE);
        DataCopy(GmView(low_base), UbView(out_low_bufs[eid], rows * kh_pad), burst);
        DataCopy(GmView(high_base), UbView(out_high_bufs[eid], rows * kh_pad), burst);
    } else {
        CopyUbufToGmAligned(GmView(low_base), UbView(out_low_bufs[eid], kh_pad), k_half);
        CopyUbufToGmAligned(GmView(high_base), UbView(out_high_bufs[eid], kh_pad), k_half);
    }
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0 + eid);
}

__aicore__ inline void unpack_activation(GM_ADDR act_packed, GM_ADDR act_out, uint32_t m,
                                         uint32_t k)
{
    SetAtomicNone();
    set_mask_norm();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);

    // n = original column count (number of packed INT8 bytes per row).
    // Each packed INT8 byte contains 2 INT4 values for 2 adjacent columns.
    uint32_t k_half = k / 2;

    __gm__ int8_t *packed_gm = (__gm__ int8_t *)act_packed;
    __gm__ int8_t *low_gm = (__gm__ int8_t *)act_out;

    // Task packing: eligible widths batch rows into flat R-row chunks (one
    // load/compute/store per chunk); else 1 row per chunk (the legacy path).
    const bool chunked = UNPACK_CHUNK_ELIGIBLE(UNPACK_CHUNK_BYTES, k);
    const uint32_t rowsPerChunk = chunked ? UNPACK_ROWS_PER_CHUNK(UNPACK_CHUNK_BYTES, k) : 1;
    const uint64_t chunks = DIV_ROUND_UP(m, rowsPerChunk);

    // Per-row envelopes; the chunked path scales every view/repeat by the
    // chunk's row count (tail chunks shrink them).
    const uint32_t k_pad = ROUND_UP(k, VECTOR_MAX_NUM_OF_INT8);
    const uint32_t kh_pad = ROUND_UP(k_half, VECTOR_MAX_NUM_OF_INT8);
    const uint32_t fp16_rep = DIV_ROUND_UP(k_pad, VECTOR_MAX_NUM_OF_FP16);
    const uint32_t int16_rep = DIV_ROUND_UP(kh_pad, VECTOR_MAX_NUM_OF_INT16);

    // UB layout: raw 0-based byte offsets, segments sized by the full-chunk
    // envelope (the vand window holds rowsPerChunk*k_pad int16 mask lanes).
    uintptr_t off = 0;
    __ubuf__ int8_t *in_buf_0 = reinterpret_cast<__ubuf__ int8_t *>(off);
    off += rowsPerChunk * k_pad;
    __ubuf__ int8_t *in_buf_1 = reinterpret_cast<__ubuf__ int8_t *>(off);
    off += rowsPerChunk * k_pad;
    __ubuf__ int8_t *low_and_buf = reinterpret_cast<__ubuf__ int8_t *>(off);
    off += rowsPerChunk * k_pad;
    __ubuf__ half *work_fp16 = reinterpret_cast<__ubuf__ half *>(off);
    off += rowsPerChunk * k_pad * sizeof(half);
    __ubuf__ half *vand_mask_buf = reinterpret_cast<__ubuf__ half *>(off);
    off += rowsPerChunk * k_pad * sizeof(half);
    __ubuf__ half *fp16_buf = reinterpret_cast<__ubuf__ half *>(off);
    off += rowsPerChunk * k_pad * sizeof(half);
    __ubuf__ int8_t *out_low_0 = reinterpret_cast<__ubuf__ int8_t *>(off);
    off += rowsPerChunk * kh_pad;
    __ubuf__ int8_t *out_low_1 = reinterpret_cast<__ubuf__ int8_t *>(off);
    off += rowsPerChunk * kh_pad;
    __ubuf__ int8_t *out_high_0 = reinterpret_cast<__ubuf__ int8_t *>(off);
    off += rowsPerChunk * kh_pad;
    __ubuf__ int8_t *out_high_1 = reinterpret_cast<__ubuf__ int8_t *>(off);
    off += rowsPerChunk * kh_pad;
    assert(off <= UB_SIZE);

    __ubuf__ int8_t *in_bufs[PINGPONG_BUF_NUM] = {in_buf_0, in_buf_1};
    __ubuf__ int8_t *out_low_bufs[PINGPONG_BUF_NUM] = {out_low_0, out_low_1};
    __ubuf__ int8_t *out_high_bufs[PINGPONG_BUF_NUM] = {out_high_0, out_high_1};

    // vand mask: 0x0F0F per int16 word, viewed over the int8 data; Level-0
    // under the entry-pinned full window (rowsPerChunk x int16_rep envelope).
    __ubuf__ int16_t *vand_mask = (__ubuf__ int16_t *)vand_mask_buf;
    uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
    Duplicate<int16_t, false>(UbView(vand_mask, rowsPerChunk * k_pad), (int16_t)0x0f0f, fullMask,
                              (uint8_t)(rowsPerChunk * int16_rep), (uint16_t)1, (uint8_t)8);
    PipeBarrier<PIPE_V>();

    // Number of chunks this block processes.
    if (block_idx >= chunks) {
        return;
    }
    uint32_t n = (chunks - block_idx + block_num - 1) / block_num;

    // Three-stage decoupled pipeline — iteration i does store(i-1) ∥ load(i+1) ∥
    // compute(i): the MTE3/MTE2 DMA instructions dispatch before V's WaitFlag,
    // so they proceed even while V is blocked.
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);

    // chunk tracks the GM chunk being computed in the current iteration.
    uint64_t chunk = block_idx;
    uint32_t eid = 0;
    uint32_t other = 1 - eid;
    uint32_t rows = (uint32_t)MIN(rowsPerChunk, m - chunk * rowsPerChunk);

    // ---- Prologue: load chunk 0 (and chunk 1 if n >= 2), compute chunk 0 ----
    unpack_load(in_bufs, packed_gm, rowsPerChunk * k_pad, (uint64_t)chunk * rowsPerChunk * k,
                rows * k, eid);
    if (n >= 2) {
        // Prefetch bytes track the next chunk's actual row count: a tail chunk
        // is shorter, and the flat burst must never read past the tensor.
        const uint32_t nextRows =
            (uint32_t)MIN(rowsPerChunk, m - (chunk + block_num) * rowsPerChunk);
        unpack_load(in_bufs, packed_gm, rowsPerChunk * k_pad,
                    (chunk + block_num) * rowsPerChunk * k, nextRows * k, other);
    }
    unpack_compute(in_bufs, out_low_bufs, out_high_bufs, low_and_buf, work_fp16, fp16_buf,
                   vand_mask, rows * k_pad, rows * kh_pad, rows * fp16_rep, rows * int16_rep, eid);

    // ---- Steady state: i = 1 .. n-1 ----
    for (uint32_t i = 1; i < n; ++i) {
        other = eid;
        eid = 1 - eid;
        chunk += block_num;
        // The stored chunk (i-1) is always full — only the walk's last chunk
        // can shrink, and it is computed here and stored in the epilogue.
        const uint32_t prevRows = rows;
        rows = (uint32_t)MIN(rowsPerChunk, m - chunk * rowsPerChunk);

        // 1. Store chunk (i-1) — dispatch MTE3 before V's wait, so MTE3 works
        //    even while V is blocked.
        unpack_store(low_gm, out_low_bufs, out_high_bufs, kh_pad,
                     (chunk - block_num) * rowsPerChunk, k_half, prevRows, other);

        // 2. Load chunk (i+1) — dispatch MTE2 before V's wait, so MTE2 prefetches
        //    the next input while V computes the current chunk.
        if (i + 1 < n) {
            const uint32_t nextRows =
                (uint32_t)MIN(rowsPerChunk, m - (chunk + block_num) * rowsPerChunk);
            unpack_load(in_bufs, packed_gm, rowsPerChunk * k_pad,
                        (chunk + block_num) * rowsPerChunk * k, nextRows * k, other);
        }

        // 3. Compute chunk (i) — V may block on WaitFlag, but MTE2/MTE3 already
        //    have their DMA instructions dispatched.
        unpack_compute(in_bufs, out_low_bufs, out_high_bufs, low_and_buf, work_fp16, fp16_buf,
                       vand_mask, rows * k_pad, rows * kh_pad, rows * fp16_rep, rows * int16_rep,
                       eid);
    }

    // ---- Epilogue: store chunk (n-1) ----
    unpack_store(low_gm, out_low_bufs, out_high_bufs, kh_pad, chunk * rowsPerChunk, k_half, rows,
                 eid);

    // ---- Drain: consume residual flags ----
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
}

#define UNPACK_ACTIVATION_FUNC_DEFINE(dtype)                         \
    extern "C" __global__ __aicore__ void unpack_activation_##dtype( \
        GM_ADDR act_packed, GM_ADDR act_out, uint32_t m, uint32_t k) \
    {                                                                \
        unpack_activation(act_packed, act_out, m, k);                \
    }
#else
#define UNPACK_ACTIVATION_FUNC_DEFINE(dtype)                         \
    extern "C" __global__ __aicore__ void unpack_activation_##dtype( \
        GM_ADDR act_packed, GM_ADDR act_out, uint32_t m, uint32_t k) \
    {                                                                \
    }

#endif
