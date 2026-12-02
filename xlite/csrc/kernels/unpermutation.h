/*
 * Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
 */
#pragma once
#include "kernel_operator.h"
#include "kernel_macro.h"

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
template <typename Dtype>
__aicore__ void unpermutation(GM_ADDR input, GM_ADDR routing_map, GM_ADDR output, GM_ADDR unp_idx,
                              GM_ADDR weights_map, uint32_t n_tokens, uint32_t dim,
                              uint32_t n_routed_experts, uint32_t experts_start_idx,
                              uint32_t experts_end_idx)
{
    SetAtomicNone();
    set_mask_norm();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);

    // Per-purpose GlobalTensor views of the GM buffers (weights_map carries
    // both a bf16 and an f32 view).
    GlobalTensor<bfloat16_t> inputGm;
    GlobalTensor<uint8_t> routingGm;
    GlobalTensor<bfloat16_t> outputGm;
    GlobalTensor<uint32_t> unpIdxGm;
    GlobalTensor<uint32_t> startsGm;
    GlobalTensor<bfloat16_t> wBf16Gm;
    GlobalTensor<float> wF32Gm;
    inputGm.SetGlobalBuffer((__gm__ bfloat16_t *)input);
    routingGm.SetGlobalBuffer((__gm__ uint8_t *)routing_map);
    outputGm.SetGlobalBuffer((__gm__ bfloat16_t *)output);
    unpIdxGm.SetGlobalBuffer((__gm__ uint32_t *)unp_idx);
    // Per-expert output start offsets live past the [n_routed_experts, n_tokens]
    // index table in unp_idx.
    startsGm.SetGlobalBuffer(
        (__gm__ uint32_t *)(unp_idx + n_routed_experts * n_tokens * sizeof(uint32_t)));
    wBf16Gm.SetGlobalBuffer((__gm__ bfloat16_t *)weights_map);
    wF32Gm.SetGlobalBuffer((__gm__ float *)weights_map);

    uint32_t curr_token;

    DataCopyParams routingParams(1, (uint16_t)DIV_ROUND_UP(n_routed_experts / 8, BLOCK_SIZE), 0, 0);
    DataCopyParams weightsParams(
        1, (uint16_t)DIV_ROUND_UP(n_routed_experts * sizeof(bfloat16_t), BLOCK_SIZE), 0, 0);
    DataCopyParams rowParams(1, (uint16_t)DIV_ROUND_UP(dim * sizeof(bfloat16_t), BLOCK_SIZE), 0, 0);
    uint32_t repeats = DIV_ROUND_UP(dim * sizeof(bfloat16_t), VECTOR_MAX_BYTESIZE);
    uint32_t repeats32 = DIV_ROUND_UP(dim * sizeof(float), VECTOR_MAX_BYTESIZE);
    uint32_t wCastRepeat = DIV_ROUND_UP(n_routed_experts, VECTOR_MAX_NUM_OF_FP32);
    // Level-0 isSetMask=false forms below: they read the entry-pinned norm/full
    // mask env instead of re-emitting a per-call set_mask_count + dynamic
    // set_vector_mask + full-mask restore on the scalar pipe. Every count they
    // replace was exactly a repeat envelope, so the full-mask repeats cover the
    // same lanes; the block-rounded row copies and GM write-back read tail lanes
    // past dim, which stay defined this way.
    uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};

    const uint64_t rowLen = ROUND_UP(dim * sizeof(bfloat16_t), VECTOR_MAX_BYTESIZE);
    const uint64_t rowF32Len = ROUND_UP(dim * sizeof(float), VECTOR_MAX_BYTESIZE);
    const uint64_t routingOff = rowLen + 3 * rowF32Len + rowLen;
    LocalTensor<bfloat16_t> rowUb(TPosition::VECCALC, 0, (uint32_t)(rowLen / sizeof(bfloat16_t)));
    LocalTensor<float> rowF32Ub(TPosition::VECCALC, (uint32_t)rowLen,
                                (uint32_t)(rowF32Len / sizeof(float)));
    LocalTensor<float> row1Ub(TPosition::VECCALC, (uint32_t)(rowLen + rowF32Len),
                              (uint32_t)(rowF32Len / sizeof(float)));
    LocalTensor<float> row2Ub(TPosition::VECCALC, (uint32_t)(rowLen + 2 * rowF32Len),
                              (uint32_t)(rowF32Len / sizeof(float)));
    LocalTensor<bfloat16_t> row3Ub(TPosition::VECCALC, (uint32_t)(rowLen + 3 * rowF32Len),
                                   (uint32_t)(rowLen / sizeof(bfloat16_t)));
    LocalTensor<uint8_t> routingUb(
        TPosition::VECCALC, (uint32_t)routingOff,
        (uint32_t)(DIV_ROUND_UP(n_routed_experts / 8, BLOCK_SIZE) * BLOCK_SIZE));
    // bitmapTest still takes the raw __ubuf__ uint64_t * view of the routing
    // bitmap (same address as routingUb).
    __ubuf__ uint64_t *routingBits = (__ubuf__ uint64_t *)(uintptr_t)routingOff;
    LocalTensor<float> wFloatUb;
    LocalTensor<bfloat16_t> wBf16Ub;
    if constexpr (std::is_same<Dtype, bfloat16_t>::value) {
        const uint64_t wFloatLen = ROUND_UP(n_routed_experts * sizeof(float), VECTOR_MAX_BYTESIZE);
        // Assign a fully-constructed LocalTensor; the address fields cannot be
        // set individually.
        wFloatUb = LocalTensor<float>(
            TPosition::VECCALC,
            (uint32_t)(routingOff + ROUND_UP(n_routed_experts, VECTOR_MAX_BYTESIZE)),
            (uint32_t)(wFloatLen / sizeof(float)));
        wBf16Ub = LocalTensor<bfloat16_t>(
            TPosition::VECCALC,
            (uint32_t)(routingOff + ROUND_UP(n_routed_experts, VECTOR_MAX_BYTESIZE) + wFloatLen),
            (uint32_t)(wFloatLen / sizeof(bfloat16_t)));
    }

    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    for (curr_token = GetBlockIdx(); curr_token < n_tokens; curr_token += GetBlockNum()) {
        DataCopy(routingUb, routingGm[curr_token * n_routed_experts / 8], routingParams);
        if constexpr (std::is_same<Dtype, bfloat16_t>::value) {
            DataCopy(wBf16Ub, wBf16Gm[curr_token * n_routed_experts], weightsParams);
        }
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

        if constexpr (std::is_same<Dtype, bfloat16_t>::value) {
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            Cast<float, bfloat16_t, false>(wFloatUb, wBf16Ub, RoundMode::CAST_NONE, fullMask,
                                           (uint8_t)wCastRepeat, UnaryRepeatParams(1, 1, 8, 4));
            SetFlag<HardEvent::V_S>(EVENT_ID1);
            WaitFlag<HardEvent::V_S>(EVENT_ID1);
        }

        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        Duplicate<float, false>(row2Ub, 0.0f, fullMask, (uint8_t)repeats32, (uint16_t)1,
                                (uint8_t)8);
        Duplicate<bfloat16_t, false>(row3Ub, (bfloat16_t)0, fullMask, (uint8_t)repeats, (uint16_t)1,
                                     (uint8_t)8);
        for (uint32_t i = experts_start_idx; i < experts_end_idx; i++) {
            if (bitmapTest(routingBits, i)) {
                // Raw deref (GetValue's __inout_pipe__(S) drops out): starts/
                // unp_idx/weights f32 map are host-written GM; wFloatUb is
                // ordered by the V_S pair after the Cast above.
                uint32_t start = *(startsGm.GetPhyAddr(i));
                uint32_t off_T = i * n_tokens * sizeof(uint32_t) + curr_token * sizeof(uint32_t);
                // off_T == 0 skips the read: unp_idx[0] holds permutation2's psum,
                // not a token offset.
                uint32_t j = off_T == 0 ? 0 : *(unpIdxGm.GetPhyAddr(off_T / sizeof(uint32_t)));
                float w;
                if constexpr (std::is_same<Dtype, bfloat16_t>::value) {
                    w = *(reinterpret_cast<__ubuf__ float *>(wFloatUb.GetPhyAddr()) + i);
                } else {
                    w = *(wF32Gm.GetPhyAddr((uint64_t)curr_token * n_routed_experts + i));
                }
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                DataCopy(rowUb, inputGm[(start + j) * dim], rowParams);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                // Full-mask repeat forms, strides transcribed from the
                // pre-migration vconv/vmuls/vadd; Add is in-place
                // (dst == src1); the f32->bf16 downcast uses CAST_RINT
                // (round-to-nearest-even, matching torch).
                Cast<float, bfloat16_t, false>(rowF32Ub, rowUb, RoundMode::CAST_NONE, fullMask,
                                               (uint8_t)repeats32, UnaryRepeatParams(1, 1, 8, 4));
                Muls<float, false>(row1Ub, rowF32Ub, w, fullMask, (uint8_t)repeats32,
                                   UnaryRepeatParams(1, 1, 8, 8));
                Add<float, false>(row2Ub, row1Ub, row2Ub, fullMask, (uint8_t)repeats32,
                                  BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                Cast<bfloat16_t, float, false>(row3Ub, row2Ub, RoundMode::CAST_RINT, fullMask,
                                               (uint8_t)repeats32, UnaryRepeatParams(1, 1, 4, 8));
            }
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(outputGm[curr_token * dim], row3Ub, rowParams);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    PipeBarrier<PIPE_ALL>();
}

#define UNPERMUTATION_FUNC_DEFINE(dtype)                                                          \
    extern "C" __global__ __aicore__ void unpermutation_##dtype(                                  \
        GM_ADDR input, GM_ADDR routing_map, GM_ADDR output, GM_ADDR unp_idx, GM_ADDR weights_map, \
        uint32_t n_tokens, uint32_t dim, uint32_t n_routed_experts, uint32_t experts_start_idx,   \
        uint32_t experts_end_idx)                                                                 \
    {                                                                                             \
        unpermutation<dtype>(input, routing_map, output, unp_idx, weights_map, n_tokens, dim,     \
                             n_routed_experts, experts_start_idx, experts_end_idx);               \
    }
#else
#define UNPERMUTATION_FUNC_DEFINE(dtype)                                                          \
    extern "C" __global__ __aicore__ void unpermutation_##dtype(                                  \
        GM_ADDR input, GM_ADDR routing_map, GM_ADDR output, GM_ADDR unp_idx, GM_ADDR weights_map, \
        uint32_t n_tokens, uint32_t dim, uint32_t n_routed_experts, uint32_t experts_start_idx,   \
        uint32_t experts_end_idx)                                                                 \
    {                                                                                             \
    }
#endif
