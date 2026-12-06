/*
 * Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
 */
#pragma once
#include "kernel_operator.h"
#include "kernel_macro.h"

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)

// ~= UB_SIZE(196608) / buffer_num(5); aliases the host-checked
// SILU_AND_MUL_MAX_HIDDENSIZE_BYTES (kernel_param.h).
#define MAX_HIDDENSIZE_PER_PIECE SILU_AND_MUL_MAX_HIDDENSIZE_BYTES

// Contributed by the Xiaoyi team; see "XY-Serve: End-to-End Versatile Production
// Serving for Dynamic LLM Workloads" [ASPLOS 2026].
template <typename SrcType, typename CalType>
__aicore__ void silu_and_mul(GM_ADDR x, GM_ADDR y, GM_ADDR pnum_tokens, uint32_t num_tokens,
                             uint32_t dim, float swiglu_limit = 0.0f)
{
    SetAtomicNone();
    // Mask-mode pin: the tile-loop vector calls below run as Level-0
    // isSetMask=false forms that read this full mask instead of re-emitting
    // mask state per call.
    set_mask_norm();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);

    if (pnum_tokens) {
        uint32_t pnum_tokens_val = *(reinterpret_cast<__gm__ uint32_t *>(pnum_tokens));
        num_tokens = pnum_tokens_val < num_tokens ? pnum_tokens_val : num_tokens;
    }

    // split the matrix in a row-major manner such that each row (2 * dim elements) is contained in
    // a single block
    int32_t block_dims = static_cast<int32_t>(block_num);
    int32_t tokens_per_block = DIV_ROUND_UP(num_tokens, block_dims);

    // calculate actual batch size == how many tokens (rows) are handled in current block
    int32_t tokens_copied = tokens_per_block * static_cast<int32_t>(block_idx);
    int32_t tokens_to_copy = tokens_per_block;
    if (tokens_copied + tokens_to_copy > num_tokens) {
        tokens_to_copy = num_tokens - tokens_copied;
    }

    if (tokens_to_copy <= 0) {
        return;
    }

    int32_t x_offset = tokens_copied * dim * 2;
    int32_t y_offset = tokens_copied * dim;

    // Double buffer, each needs 2 sub-buffer and needs 5 buffer in total. UB
    // five-segment layout at byte offsets 0/1x/2x/3x/4x MAX_HIDDENSIZE_PER_PIECE;
    // the segments stay raw __ubuf__ pointers and views are bound at each use site
    // via UbView (kernel_macro.h) so the tensor position stays compile-time (the GM
    // operands keep their raw __gm__ pointers with GmView addressing).
    uint32_t slot_elems = MAX_HIDDENSIZE_PER_PIECE / sizeof(CalType);
    __ubuf__ CalType *ubuf0 = reinterpret_cast<__ubuf__ CalType *>((uintptr_t)0);
    __ubuf__ CalType *ubuf1 =
        reinterpret_cast<__ubuf__ CalType *>((uintptr_t)MAX_HIDDENSIZE_PER_PIECE);
    __ubuf__ CalType *ubuf2 =
        reinterpret_cast<__ubuf__ CalType *>((uintptr_t)(MAX_HIDDENSIZE_PER_PIECE * 2));
    __ubuf__ CalType *ubuf3 =
        reinterpret_cast<__ubuf__ CalType *>((uintptr_t)(MAX_HIDDENSIZE_PER_PIECE * 3));
    __ubuf__ CalType *cal_ubuf =
        reinterpret_cast<__ubuf__ CalType *>((uintptr_t)(MAX_HIDDENSIZE_PER_PIECE * 4));

    int32_t token_len = dim * sizeof(CalType);
    int32_t tokens_per_tile = MAX_HIDDENSIZE_PER_PIECE / token_len;

    // The tile-loop vector ops run repeat_dtype full repeats, not the exact tile
    // element count: the block-rounded GM writeback carries the tail lanes out,
    // so they must hold refreshed values.
    uint32_t lanes_per_repeat = VECTOR_MAX_BYTESIZE / sizeof(CalType);
    uint64_t repeat_dtype = DIV_ROUND_UP(tokens_per_tile * dim, lanes_per_repeat);
    // Level-0 isSetMask=false forms (the tile element count is padded up to
    // an exact number of full repeats, so the full mask + repeat is
    // bit-equivalent to the count form): the count forms re-emit
    // set_mask_count + a dynamic set_vector_mask plus a full-mask restore
    // on every call; these read the pinned full mask instead.
    uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};

    // Config for copy operation
    uint16_t token_len_burst = DIV_ROUND_UP(token_len, BLOCK_SIZE);
    DataCopyParams out_copy_config(1, DIV_ROUND_UP(tokens_per_tile * token_len, BLOCK_SIZE), 0, 0);
    DataCopyParams token_copy_config(tokens_per_tile, token_len_burst, token_len_burst, 0);

    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    for (int32_t copied = 0, ping = 1; copied < tokens_to_copy; copied += tokens_per_tile) {
        __ubuf__ CalType *x_ubuf = ping ? ubuf0 : ubuf2;
        __ubuf__ CalType *y_ubuf = ping ? ubuf1 : ubuf3;
        auto event_id = ping ? EVENT_ID0 : EVENT_ID1;

        int32_t to_copy = tokens_per_tile;
        if (copied + to_copy > tokens_to_copy) {
            to_copy = tokens_to_copy - copied;
            out_copy_config.blockLen = DIV_ROUND_UP(to_copy * token_len, BLOCK_SIZE);
            token_copy_config.blockCount = to_copy;
        }

        WaitFlag<HardEvent::MTE3_MTE2>(event_id);

        DataCopy(UbView(x_ubuf, slot_elems), GmView((__gm__ SrcType *)x + x_offset),
                 token_copy_config);
        DataCopy(UbView(y_ubuf, slot_elems), GmView((__gm__ SrcType *)x + x_offset + dim),
                 token_copy_config);

        x_offset += 2 * dim * to_copy;
        SetFlag<HardEvent::MTE2_V>(event_id);
        WaitFlag<HardEvent::MTE2_V>(event_id);

        // SwiGLU clamp: up = clamp(up, -L, L), gate = clamp(gate, max=L).
        // x_ubuf = gate, y_ubuf = up.
        if (swiglu_limit > 0.0f) {
            Mins<CalType, false>(UbView(x_ubuf, slot_elems), UbView(x_ubuf, slot_elems),
                                 (CalType)swiglu_limit, fullMask, (uint8_t)repeat_dtype,
                                 UnaryRepeatParams(1, 1, 8, 8));
            Mins<CalType, false>(UbView(y_ubuf, slot_elems), UbView(y_ubuf, slot_elems),
                                 (CalType)swiglu_limit, fullMask, (uint8_t)repeat_dtype,
                                 UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();
            Maxs<CalType, false>(UbView(y_ubuf, slot_elems), UbView(y_ubuf, slot_elems),
                                 (CalType)(-swiglu_limit), fullMask, (uint8_t)repeat_dtype,
                                 UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();
        }

        // -x
        Muls<CalType, false>(UbView(cal_ubuf, slot_elems), UbView(x_ubuf, slot_elems),
                             (CalType)-1.0, fullMask, (uint8_t)repeat_dtype,
                             UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();

        // e^-x
        Exp<CalType, false>(UbView(cal_ubuf, slot_elems), UbView(cal_ubuf, slot_elems), fullMask,
                            (uint8_t)repeat_dtype, UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();

        // 1 + e^-x
        Adds<CalType, false>(UbView(cal_ubuf, slot_elems), UbView(cal_ubuf, slot_elems),
                             (CalType)1.0, fullMask, (uint8_t)repeat_dtype,
                             UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();

        // silu = x / (1 + e^-x)
        Div<CalType, false>(UbView(cal_ubuf, slot_elems), UbView(x_ubuf, slot_elems),
                            UbView(cal_ubuf, slot_elems), fullMask, (uint8_t)repeat_dtype,
                            BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();

        // x * silu(x) = y * x / (1 + e^-x)
        Mul<CalType, false>(UbView(x_ubuf, slot_elems), UbView(y_ubuf, slot_elems),
                            UbView(cal_ubuf, slot_elems), fullMask, (uint8_t)repeat_dtype,
                            BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();

        SetFlag<HardEvent::V_MTE3>(event_id);
        WaitFlag<HardEvent::V_MTE3>(event_id);

        DataCopy(GmView((__gm__ SrcType *)y + y_offset), UbView(x_ubuf, slot_elems),
                 out_copy_config);
        SetFlag<HardEvent::MTE3_MTE2>(event_id);

        ping = 1 - ping;
        y_offset += to_copy * dim;
    }
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    PipeBarrier<PIPE_ALL>();
}

#define SILU_AND_MUL_FUNC_DEFINE(dtype, cast_type)                                      \
    extern "C" __global__ __aicore__ void silu_and_mul_##dtype(                         \
        GM_ADDR x, GM_ADDR y, GM_ADDR pnum_tokens, uint32_t n_tokens, uint32_t dim,     \
        float swiglu_limit)                                                             \
    {                                                                                   \
        silu_and_mul<dtype, cast_type>(x, y, pnum_tokens, n_tokens, dim, swiglu_limit); \
    }

#else
#define SILU_AND_MUL_FUNC_DEFINE(dtype, cast_type)                                  \
    extern "C" __global__ __aicore__ void silu_and_mul_##dtype(                     \
        GM_ADDR x, GM_ADDR y, GM_ADDR pnum_tokens, uint32_t n_tokens, uint32_t dim, \
        float swiglu_limit)                                                         \
    {                                                                               \
    }
#endif
