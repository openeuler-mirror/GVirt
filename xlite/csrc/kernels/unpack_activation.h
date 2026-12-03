/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 */
#pragma once
#include "kernel_operator.h"
#include "kernel_macro.h"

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

// Pack chains (both start from INT8 → FP16):
//   HIGH NIBBLE: floor(int8/16) is already signed in [-8,7] — Cast with
//     CAST_FLOOR keeps the signed quotient when packing to INT4.
//   LOW NIBBLE: And(int8, 0x0F) gives [0,15], sign-extended to [-8,7] by the
//     -8.0 Adds — the value re-packs exactly, so Cast with CAST_NONE.

// Load one row of packed INT8 from GM into a UB input buffer (MTE2 pipe).
// WaitFlag/SetFlag around the DMA provide ping-pong synchronization:
//   WaitFlag(V→MTE2, eid)  — V must have finished reading this in_buf slot
//   SetFlag(MTE2→V, eid)   — data ready in UB for V compute
__aicore__ inline void unpack_load(LocalTensor<int8_t> *in_bufs, GlobalTensor<int8_t> packed_gm,
                                   uint32_t gm_row, uint32_t k, uint32_t eid)
{
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0 + eid);
    CopyGmToUbufAligned(in_bufs[eid], packed_gm[gm_row * k], k * sizeof(int8_t));
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0 + eid);
}

// Compute one row: split INT8 into low/high INT4 nibbles and pack into output
// UB buffers (V pipe).
//   WaitFlag(MTE2→V, eid)  — input data must be ready
//   SetFlag(V→MTE2, eid)   — input buffer freed for future load
//   WaitFlag(MTE3→V, eid)  — output buffer must be free from previous store
//   SetFlag(V→MTE3, eid)   — output ready for MTE3 store
// Counts stay repeat-envelope-rounded on purpose: the tails beyond k refresh
// the same UB padding lanes the INT4 packing wrote, and the GM stores are
// byte-exact either way.
__aicore__ inline void unpack_compute(LocalTensor<int16_t> *in_i16_bufs,
                                      LocalTensor<int8_t> *in_bufs,
                                      LocalTensor<int4b_t> *out_low_bufs,
                                      LocalTensor<int4b_t> *out_high_bufs,
                                      LocalTensor<int16_t> low_and_i16,
                                      LocalTensor<int8_t> low_and_s8, LocalTensor<half> work_fp16,
                                      LocalTensor<half> fp16_buf, LocalTensor<int16_t> vand_mask,
                                      uint32_t fp16_rep, uint32_t int16_rep, uint32_t eid)
{
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0 + eid);
    // Counts are exact repeat envelopes (fp16_rep x 128 f16 lanes,
    // int16_rep x 128 i16 lanes); isSetMask=false reads the entry-pinned full
    // mask instead of the count form's per-call mask dance.
    uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
    And<int16_t, false>(low_and_i16, in_i16_bufs[eid], vand_mask, fullMask, (uint8_t)int16_rep,
                        BinaryRepeatParams(1, 1, 1, 8, 8, 8));
    Cast<half, int8_t, false>(fp16_buf, in_bufs[eid], RoundMode::CAST_NONE, fullMask,
                              (uint8_t)fp16_rep, UnaryRepeatParams(1, 1, 8, 4));
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + eid);

    Cast<half, int8_t, false>(work_fp16, low_and_s8, RoundMode::CAST_NONE, fullMask,
                              (uint8_t)fp16_rep, UnaryRepeatParams(1, 1, 8, 4));
    Muls<half, false>(fp16_buf, fp16_buf, (half)0.0625, fullMask, (uint8_t)fp16_rep,
                      UnaryRepeatParams(1, 1, 8, 8));
    PipeBarrier<PIPE_V>();

    Adds<half, false>(work_fp16, work_fp16, (half)-8.0, fullMask, (uint8_t)fp16_rep,
                      UnaryRepeatParams(1, 1, 8, 8));
    PipeBarrier<PIPE_V>();

    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0 + eid);
    Cast<int4b_t, half, false>(out_low_bufs[eid], work_fp16, RoundMode::CAST_NONE, fullMask,
                               (uint8_t)fp16_rep, UnaryRepeatParams(1, 1, 2, 8));
    Cast<int4b_t, half, false>(out_high_bufs[eid], fp16_buf, RoundMode::CAST_FLOOR, fullMask,
                               (uint8_t)fp16_rep, UnaryRepeatParams(1, 1, 2, 8));
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0 + eid);
}

// Store one row's low/high INT4 output from UB to GM (MTE3 pipe).
//   WaitFlag(V→MTE3, eid)   — V must have finished writing output
//   SetFlag(MTE3→V, eid)    — output buffer freed for future compute
__aicore__ inline void unpack_store(GlobalTensor<int8_t> low_gm, LocalTensor<int8_t> *out_low_bufs,
                                    LocalTensor<int8_t> *out_high_bufs, uint32_t gm_row,
                                    uint32_t k_half, uint32_t eid)
{
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0 + eid);
    CopyUbufToGmAligned(low_gm[(2 * gm_row) * k_half], out_low_bufs[eid], k_half);
    CopyUbufToGmAligned(low_gm[(2 * gm_row + 1) * k_half], out_high_bufs[eid], k_half);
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

    GlobalTensor<int8_t> packed_gm;
    GlobalTensor<int8_t> low_gm;
    packed_gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(act_packed));
    low_gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(act_out));

    uint32_t k_pad = ROUND_UP(k, VECTOR_MAX_NUM_OF_INT8);
    uint32_t kh_pad = ROUND_UP(k_half, VECTOR_MAX_NUM_OF_INT8);
    uint32_t fp16_rep = DIV_ROUND_UP(k_pad, VECTOR_MAX_NUM_OF_FP16);
    uint32_t int16_rep = DIV_ROUND_UP(kh_pad, VECTOR_MAX_NUM_OF_INT16);

    // UB layout: raw 0-based byte offsets, one LocalTensor per segment via the
    // (TPosition, addr, size) ctor; slots reused under two dtypes (int8/int16
    // input and low_and views, int4b_t/int8 output views) bind two tensors to
    // the same address.
    uintptr_t off = 0;
    const uintptr_t in0Base = off;
    LocalTensor<int8_t> in_buf_0(TPosition::VECCALC, (uint32_t)in0Base, k_pad);
    off += k_pad;
    const uintptr_t in1Base = off;
    LocalTensor<int8_t> in_buf_1(TPosition::VECCALC, (uint32_t)in1Base, k_pad);
    off += k_pad;
    const uintptr_t lowAndBase = off;
    LocalTensor<int8_t> low_and_s8(TPosition::VECCALC, (uint32_t)lowAndBase, k_pad);
    off += k_pad;
    LocalTensor<half> work_fp16(TPosition::VECCALC, (uint32_t)off, k_pad);
    off += k_pad * sizeof(half);
    LocalTensor<int16_t> vand_mask(TPosition::VECCALC, (uint32_t)off, k_pad);
    off += k_pad * sizeof(half);
    LocalTensor<half> fp16_buf(TPosition::VECCALC, (uint32_t)off, k_pad);
    off += k_pad * sizeof(half);
    const uintptr_t outBase = off;
    LocalTensor<int4b_t> out_low_s4_0(TPosition::VECCALC, (uint32_t)outBase, 2 * kh_pad);
    off += kh_pad;
    LocalTensor<int4b_t> out_low_s4_1(TPosition::VECCALC, (uint32_t)off, 2 * kh_pad);
    off += kh_pad;
    LocalTensor<int4b_t> out_high_s4_0(TPosition::VECCALC, (uint32_t)off, 2 * kh_pad);
    off += kh_pad;
    LocalTensor<int4b_t> out_high_s4_1(TPosition::VECCALC, (uint32_t)off, 2 * kh_pad);
    off += kh_pad;
    assert(off <= UB_SIZE);

    // int16 views of the int8 input/low_and slots and int8 views of the
    // int4b_t output slots for the MTE3 stores (same addresses).
    LocalTensor<int16_t> in_i16_0(TPosition::VECCALC, (uint32_t)in0Base, k_pad / 2);
    LocalTensor<int16_t> in_i16_1(TPosition::VECCALC, (uint32_t)in1Base, k_pad / 2);
    LocalTensor<int16_t> low_and_i16(TPosition::VECCALC, (uint32_t)lowAndBase, k_pad / 2);
    LocalTensor<int8_t> out_low_0(TPosition::VECCALC, (uint32_t)outBase, kh_pad);
    LocalTensor<int8_t> out_low_1(TPosition::VECCALC, (uint32_t)(outBase + kh_pad), kh_pad);
    LocalTensor<int8_t> out_high_0(TPosition::VECCALC, (uint32_t)(outBase + 2 * kh_pad), kh_pad);
    LocalTensor<int8_t> out_high_1(TPosition::VECCALC, (uint32_t)(outBase + 3 * kh_pad), kh_pad);

    LocalTensor<int8_t> in_bufs[PINGPONG_BUF_NUM] = {in_buf_0, in_buf_1};
    LocalTensor<int16_t> in_i16_bufs[PINGPONG_BUF_NUM] = {in_i16_0, in_i16_1};
    LocalTensor<int4b_t> out_low_bufs[PINGPONG_BUF_NUM] = {out_low_s4_0, out_low_s4_1};
    LocalTensor<int4b_t> out_high_bufs[PINGPONG_BUF_NUM] = {out_high_s4_0, out_high_s4_1};
    LocalTensor<int8_t> out_low_s8_bufs[PINGPONG_BUF_NUM] = {out_low_0, out_low_1};
    LocalTensor<int8_t> out_high_s8_bufs[PINGPONG_BUF_NUM] = {out_high_0, out_high_1};

    // vand mask: 0x0F0F per int16 word, int8 data is viewed as int16. Level-0
    // under the entry-pinned full window (count = int16_rep x 128-lane envelope);
    // the register stays full for unpack_compute's Level-0 calls below.
    uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
    Duplicate<int16_t, false>(vand_mask, (int16_t)0x0f0f, fullMask, (uint8_t)int16_rep, (uint16_t)1,
                              (uint8_t)8);
    PipeBarrier<PIPE_V>();

    // Number of rows this block processes.
    if (GetBlockIdx() >= m) {
        return;
    }
    uint32_t n = (m - GetBlockIdx() + GetBlockNum() - 1) / GetBlockNum();

    // Three-stage decoupled pipeline: iteration i does
    //   store(i-1) ∥ load(i+1) ∥ compute(i)
    // MTE3/MTE2 DMA instructions are dispatched before V's WaitFlag,
    // so they proceed even while V is blocked.
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);

    // row tracks the GM row being computed in the current iteration.
    uint32_t row = GetBlockIdx();
    uint32_t eid = 0;
    uint32_t other = 1 - eid;

    // ---- Prologue: load row 0 (and row 1 if n >= 2), compute row 0 ----
    unpack_load(in_bufs, packed_gm, row, k, eid);
    if (n >= 2) {
        unpack_load(in_bufs, packed_gm, row + GetBlockNum(), k, other);
    }
    unpack_compute(in_i16_bufs, in_bufs, out_low_bufs, out_high_bufs, low_and_i16, low_and_s8,
                   work_fp16, fp16_buf, vand_mask, fp16_rep, int16_rep, eid);

    // ---- Steady state: i = 1 .. n-1 ----
    for (uint32_t i = 1; i < n; ++i) {
        other = eid;
        eid = 1 - eid;
        row += GetBlockNum();

        // 1. Store row (i-1) — dispatch MTE3 before V's wait, so MTE3 works
        //    even while V is blocked.
        unpack_store(low_gm, out_low_s8_bufs, out_high_s8_bufs, row - GetBlockNum(), k_half, other);

        // 2. Load row (i+1) — dispatch MTE2 before V's wait, so MTE2 prefetches
        //    the next input while V computes the current row.
        if (i + 1 < n) {
            unpack_load(in_bufs, packed_gm, row + GetBlockNum(), k, other);
        }

        // 3. Compute row (i) — V may block on WaitFlag, but MTE2/MTE3 already
        //    have their DMA instructions dispatched.
        unpack_compute(in_i16_bufs, in_bufs, out_low_bufs, out_high_bufs, low_and_i16, low_and_s8,
                       work_fp16, fp16_buf, vand_mask, fp16_rep, int16_rep, eid);
    }

    // ---- Epilogue: store row (n-1) ----
    unpack_store(low_gm, out_low_s8_bufs, out_high_s8_bufs, row, k_half, eid);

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
