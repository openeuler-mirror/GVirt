/*
 * Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
 */
#include "kernel_operator.h"
#include "kernel_macro.h"

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)

// UB capacity contract of the bf16 variant (issue #39): the six staging
// buffers hold 5 fp32 views (x32 double buffer 2x2, tmp 1) plus 5 bf16 views
// (output 1, bf16 double buffer 2x2) per column, and every offset/size in the
// in-function layout is a multiple of padded_dim = ROUND_UP(dim_split,
// SILU_AND_MUL_BF16_CALC_PAD) columns, so the layout is exactly
// SILU_AND_MUL_BF16_BYTES_PER_COL * padded_dim bytes. dim_split must satisfy
// 30 * ROUND_UP(dim_split, 64) <= UB_SIZE; the raw-column budget
// DIV_ROUND_UP(UB_SIZE, 30) = 6554 ignores the ROUND_UP padding and let
// dim_split in (6528, 6554] build a 30 * 6592 = 197760B layout, 1152B past
// the 196608B UB (C220; 3510 overflows the same way). The bound below is the
// tightest dim_split whose padded layout still fits; wider rows just halve
// into more segments, so bf16 keeps its no-host-bound wide-row support.
constexpr int SILU_AND_MUL_BF16_BYTES_PER_COL = 5 * sizeof(float) + 5 * sizeof(bfloat16_t);
constexpr int SILU_AND_MUL_BF16_CALC_PAD = VECTOR_MAX_BYTESIZE / sizeof(float);
constexpr int SILU_AND_MUL_BF16_MAX_SPLIT_DIM =
    ROUND_DOWN(UB_SIZE / SILU_AND_MUL_BF16_BYTES_PER_COL, SILU_AND_MUL_BF16_CALC_PAD);
static_assert(SILU_AND_MUL_BF16_BYTES_PER_COL * SILU_AND_MUL_BF16_MAX_SPLIT_DIM <= UB_SIZE,
              "bf16 silu_and_mul: max split width must keep the 30B/column padded layout in UB");
static_assert(SILU_AND_MUL_BF16_BYTES_PER_COL *
                      ROUND_UP(SILU_AND_MUL_BF16_MAX_SPLIT_DIM + 1, SILU_AND_MUL_BF16_CALC_PAD) >
                  UB_SIZE,
              "bf16 silu_and_mul: max split width must be tight (one column past it overflows UB)");

extern "C" __global__ __aicore__ void silu_and_mul_bfloat16_t(GM_ADDR x, GM_ADDR y, GM_ADDR pm,
                                                              uint32_t n_tokens, uint32_t dim,
                                                              float swiglu_limit)
{
    set_mask_norm();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);
    SetAtomicNone();
    // Doc value of the entry-pinned full register for the Level-0
    // isSetMask=false calls below.
    uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};

    if (pm) {
        uint32_t pm_val = *(reinterpret_cast<__gm__ uint32_t *>(pm));
        n_tokens = pm_val < n_tokens ? pm_val : n_tokens;
    }
    int calc_pad = SILU_AND_MUL_BF16_CALC_PAD;
    int step = dim * 2;
    int dim_split = dim;
    int max_dim = SILU_AND_MUL_BF16_MAX_SPLIT_DIM;
    int split = 1;
    while (dim_split > max_dim) {
        dim_split = dim_split / 2;
        split = split * 2;
    }
    int padded_dim = ROUND_UP(dim_split, calc_pad);

    // UB layout (byte offsets, fp32 element units): x32 double buffer @0 /
    // 8*padded_dim, tmp @16*padded_dim, output_ub (bf16) @20*padded_dim, bf16
    // double buffer @22*padded_dim / 26*padded_dim. The segments stay raw __ubuf__
    // pointers and views are bound at each use site via UbView (kernel_macro.h) so
    // the tensor position stays compile-time; the GM operands keep their raw __gm__
    // pointers with GmView addressing.
    __ubuf__ float *x32_ub0 = reinterpret_cast<__ubuf__ float *>((uintptr_t)0);
    __ubuf__ float *x32_ub1 = reinterpret_cast<__ubuf__ float *>(x32_ub0 + 2 * padded_dim);
    __ubuf__ float *tmp = reinterpret_cast<__ubuf__ float *>(x32_ub0 + 4 * padded_dim);
    __ubuf__ bfloat16_t *output_ub = reinterpret_cast<__ubuf__ bfloat16_t *>(tmp + padded_dim);
    __ubuf__ bfloat16_t *x32_ub0_bf16 =
        reinterpret_cast<__ubuf__ bfloat16_t *>(output_ub + padded_dim);
    __ubuf__ bfloat16_t *x32_ub1_bf16 =
        reinterpret_cast<__ubuf__ bfloat16_t *>(x32_ub0_bf16 + 2 * padded_dim);
    const uint32_t x32Elems = 2 * (uint32_t)padded_dim;
    const uint32_t tmpElems = (uint32_t)padded_dim;

    int burst_copy = DIV_ROUND_UP(dim_split * sizeof(bfloat16_t), BLOCK_SIZE);
    // Exact repeat envelope of padded_dim: every Level-0 vector call below
    // covers padded_dim = repeat_cal * 64 fp32 lanes (full repeats only).
    int repeat_cal = DIV_ROUND_UP(dim_split, calc_pad);

    DataCopyParams burst_copy_config(1, burst_copy, 0, 0);

    int event_id = 0;
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    for (int index = static_cast<int>(block_idx); index < n_tokens * split;
         index += static_cast<int>(block_num)) {
        int row = index / split;
        int line = index % split;
        int x_first_offset = row * step + line * dim_split;
        int y_offset = row * dim + line * dim_split;
        __ubuf__ float *x32_ub = event_id == 0 ? x32_ub0 : x32_ub1;
        __ubuf__ bfloat16_t *x32_ub_bf16 = event_id == 0 ? x32_ub0_bf16 : x32_ub1_bf16;

        WaitFlag<HardEvent::V_MTE2>(event_id);
        DataCopy(UbView(x32_ub_bf16, x32Elems), GmView((__gm__ bfloat16_t *)x + x_first_offset),
                 burst_copy_config);
        DataCopy(UbView(x32_ub_bf16, x32Elems)[padded_dim],
                 GmView((__gm__ bfloat16_t *)x + x_first_offset + dim), burst_copy_config);

        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        // Level-0 isSetMask=false: the count form re-emits set_mask_count +
        // dynamic set_vector_mask + full restore on every call; these read the
        // entry-pinned full mask instead. repeat_cal is the exact repeat
        // envelope of padded_dim (64 fp32 lanes per 256B repeat). The bf16->fp32
        // upcast spans the gate/up halves as two Casts so each stays within
        // VECTOR_MAX_REPEAT on the 248KB-UB archs (2*repeat_cal exceeds it there).
        Cast<float, bfloat16_t, false>(UbView(x32_ub, x32Elems), UbView(x32_ub_bf16, x32Elems),
                                       RoundMode::CAST_NONE, fullMask, (uint8_t)repeat_cal,
                                       UnaryRepeatParams(1, 1, 8, 4));
        Cast<float, bfloat16_t, false>(
            UbView(x32_ub, x32Elems)[padded_dim], UbView(x32_ub_bf16, x32Elems)[padded_dim],
            RoundMode::CAST_NONE, fullMask, (uint8_t)repeat_cal, UnaryRepeatParams(1, 1, 8, 4));
        SetFlag<HardEvent::V_MTE2>(event_id);
        PipeBarrier<PIPE_V>();

        if (dim_split % calc_pad != 0) {
            // Zero the tail lanes [dim_split, padded_dim) so the block-rounded GM
            // writeback does not carry stale data. Loop-invariant partial window
            // (tail < 64 fp32 lanes): pin the bitmap window once for the pair,
            // then restore the full ambient mask for the vector chain below.
            const uint32_t tail = padded_dim - dim_split;
            uint64_t tailMask[2] = {(1ULL << tail) - 1, 0x0};
            SetMask((int32_t)tail);
            Duplicate<float, false>(UbView(x32_ub, x32Elems)[dim_split], float(0), tailMask,
                                    (uint8_t)1, (uint16_t)1, (uint8_t)8);
            Duplicate<float, false>(UbView(x32_ub, x32Elems)[padded_dim + dim_split], float(0),
                                    tailMask, (uint8_t)1, (uint16_t)1, (uint8_t)8);
            PipeBarrier<PIPE_V>();
            set_vector_mask((uint64_t)-1, (uint64_t)-1);
        }

        // SwiGLU clamp: up = clamp(up, -L, L), gate = clamp(gate, max=L).
        if (swiglu_limit > 0.0f) {
            Mins<float, false>(UbView(x32_ub, x32Elems)[padded_dim],
                               UbView(x32_ub, x32Elems)[padded_dim], (float)swiglu_limit, fullMask,
                               (uint8_t)repeat_cal, UnaryRepeatParams(1, 1, 8, 8));
            Mins<float, false>(UbView(x32_ub, x32Elems), UbView(x32_ub, x32Elems),
                               (float)swiglu_limit, fullMask, (uint8_t)repeat_cal,
                               UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();
            Maxs<float, false>(UbView(x32_ub, x32Elems)[padded_dim],
                               UbView(x32_ub, x32Elems)[padded_dim], (float)(-swiglu_limit),
                               fullMask, (uint8_t)repeat_cal, UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();
        }

        // -x
        Muls<float, false>(UbView(tmp, tmpElems), UbView(x32_ub, x32Elems),
                           float(-1.0000000000000000e+00f), fullMask, (uint8_t)repeat_cal,
                           UnaryRepeatParams(1, 1, 8, 8));  // gate half
        PipeBarrier<PIPE_V>();

        // exp(-x)
        Exp<float, false>(UbView(tmp, tmpElems), UbView(tmp, tmpElems), fullMask,
                          (uint8_t)repeat_cal, UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();

        // 1 + exp(-x)
        Adds<float, false>(UbView(tmp, tmpElems), UbView(tmp, tmpElems), float(1.0), fullMask,
                           (uint8_t)repeat_cal, UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();

        // x * sigmoid(x) = x / (1 + exp(-x))
        Div<float, false>(UbView(tmp, tmpElems), UbView(x32_ub, x32Elems), UbView(tmp, tmpElems),
                          fullMask, (uint8_t)repeat_cal, BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();

        // mul
        Mul<float, false>(UbView(tmp, tmpElems), UbView(tmp, tmpElems),
                          UbView(x32_ub, x32Elems)[padded_dim], fullMask, (uint8_t)repeat_cal,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();

        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        Cast<bfloat16_t, float, false>(UbView(output_ub, tmpElems), UbView(tmp, tmpElems),
                                       RoundMode::CAST_RINT, fullMask, (uint8_t)repeat_cal,
                                       UnaryRepeatParams(1, 1, 4, 8));
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(GmView((__gm__ bfloat16_t *)y + y_offset), UbView(output_ub, tmpElems),
                 burst_copy_config);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);

        event_id = 1 - event_id;
    }
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);

    PipeBarrier<PIPE_ALL>();
}

#endif
