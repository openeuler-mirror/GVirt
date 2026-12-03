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

    if (pm) {
        GlobalTensor<uint32_t> pmGm;
        pmGm.SetGlobalBuffer((__gm__ uint32_t *)pm);
        uint32_t pm_val = pmGm.GetValue(0);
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

    GlobalTensor<bfloat16_t> xGm;
    GlobalTensor<bfloat16_t> yGm;
    xGm.SetGlobalBuffer((__gm__ bfloat16_t *)x);
    yGm.SetGlobalBuffer((__gm__ bfloat16_t *)y);

    // UB layout (byte offsets, fp32 element units): x32 double buffer @0 /
    // 8*padded_dim, tmp @16*padded_dim, output_ub (bf16) @20*padded_dim, bf16
    // double buffer @22*padded_dim / 26*padded_dim. The same address carries one
    // fp32 and one bf16 view.
    LocalTensor<float> x32_ub0(TPosition::VECCALC, 0, 2 * padded_dim);
    LocalTensor<float> x32_ub1(TPosition::VECCALC, 8 * padded_dim, 2 * padded_dim);
    LocalTensor<float> tmp(TPosition::VECCALC, 16 * padded_dim, padded_dim);
    LocalTensor<bfloat16_t> output_ub(TPosition::VECCALC, 20 * padded_dim, padded_dim);
    LocalTensor<bfloat16_t> x32_ub0_bf16(TPosition::VECCALC, 22 * padded_dim, 2 * padded_dim);
    LocalTensor<bfloat16_t> x32_ub1_bf16(TPosition::VECCALC, 26 * padded_dim, 2 * padded_dim);

    int burst_copy = DIV_ROUND_UP(dim_split * sizeof(bfloat16_t), BLOCK_SIZE);

    int vec_count = padded_dim;
    DataCopyParams burst_copy_config(1, burst_copy, 0, 0);

    int event_id = 0;
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    for (int index = static_cast<int>(GetBlockIdx()); index < n_tokens * split;
         index += static_cast<int>(GetBlockNum())) {
        int row = index / split;
        int line = index % split;
        int x_first_offset = row * step + line * dim_split;
        int y_offset = row * dim + line * dim_split;
        LocalTensor<float> &x32_ub = event_id == 0 ? x32_ub0 : x32_ub1;
        LocalTensor<bfloat16_t> &x32_ub_bf16 = event_id == 0 ? x32_ub0_bf16 : x32_ub1_bf16;

        WaitFlag<HardEvent::V_MTE2>(event_id);
        DataCopy(x32_ub_bf16, xGm[x_first_offset], burst_copy_config);
        DataCopy(x32_ub_bf16[padded_dim], xGm[x_first_offset + dim], burst_copy_config);

        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Cast(x32_ub, x32_ub_bf16, RoundMode::CAST_NONE, 2 * padded_dim);
        SetFlag<HardEvent::V_MTE2>(event_id);
        PipeBarrier<PIPE_V>();

        if (dim_split % calc_pad != 0) {
            // Zero the tail lanes [dim_split, padded_dim) so the block-rounded GM
            // writeback does not carry stale data.
            Duplicate(x32_ub[dim_split], float(0), padded_dim - dim_split);
            Duplicate(x32_ub[padded_dim + dim_split], float(0), padded_dim - dim_split);
            PipeBarrier<PIPE_V>();
        }

        // SwiGLU clamp: up = clamp(up, -L, L), gate = clamp(gate, max=L).
        if (swiglu_limit > 0.0f) {
            Mins(x32_ub[padded_dim], x32_ub[padded_dim], (float)swiglu_limit, vec_count);
            Mins(x32_ub, x32_ub, (float)swiglu_limit, vec_count);
            PipeBarrier<PIPE_V>();
            Maxs(x32_ub[padded_dim], x32_ub[padded_dim], (float)(-swiglu_limit), vec_count);
            PipeBarrier<PIPE_V>();
        }

        // -x
        Muls(tmp, x32_ub, float(-1.0000000000000000e+00f), vec_count);  // gate half
        PipeBarrier<PIPE_V>();

        // exp(-x)
        Exp(tmp, tmp, vec_count);
        PipeBarrier<PIPE_V>();

        // 1 + exp(-x)
        Adds(tmp, tmp, float(1.0), vec_count);
        PipeBarrier<PIPE_V>();

        // x * sigmoid(x) = x / (1 + exp(-x))
        Div(tmp, x32_ub, tmp, vec_count);
        PipeBarrier<PIPE_V>();

        // mul
        Mul(tmp, tmp, x32_ub[padded_dim], vec_count);
        PipeBarrier<PIPE_V>();

        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        Cast(output_ub, tmp, RoundMode::CAST_RINT, padded_dim);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(yGm[y_offset], output_ub, burst_copy_config);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);

        event_id = 1 - event_id;
    }
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);

    PipeBarrier<PIPE_ALL>();
}

#endif
