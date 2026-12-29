/*
 * Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
 */
#pragma once
#include "kernel_operator.h"
#include "kernel_macro.h"

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
// Storage discipline (kernel-scalar-optimization): raw __gm__/__ubuf__ pointer
// members with use-site GmView/UbView views; GM scalar reads are raw derefs.
#if defined(__DAV_C310_VEC__)
// dav_c310 VF companions: keep the widen->scale->accumulate chain and the
// per-token narrow register-resident (c310 charges membase UB round trips ~9x c220).
static constexpr Reg::CastTrait UNPERM_VF_WIDEN = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                   Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
static constexpr Reg::CastTrait UNPERM_VF_NARROW = {
    Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

// acc = w * widen(row) + acc per 64-lane window; kZeroInit starts the token's
// first matched expert from zero in-register, replacing the f32 Duplicate.
template <bool kZeroInit>
__simd_vf__ inline void UnpermAccVF(__ubuf__ float *accAddr, __ubuf__ bfloat16_t *rowAddr, float w,
                                    uint16_t repeatTimes)
{
    constexpr uint32_t fRep = VECTOR_MAX_BYTESIZE / sizeof(float);
    Reg::RegTensor<float> accReg;
    Reg::RegTensor<float> calcReg;
    Reg::RegTensor<bfloat16_t> srcReg;
    Reg::MaskReg maskAll = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        __ubuf__ float *acc = accAddr + i * fRep;
        if constexpr (kZeroInit) {
            Reg::Duplicate(accReg, 0.0f);
        } else {
            Reg::LoadAlign<float>(accReg, acc);
        }
        Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(srcReg, rowAddr + i * fRep);
        Reg::Cast<float, bfloat16_t, UNPERM_VF_WIDEN>(calcReg, srcReg, maskAll);
        Reg::Axpy<float>(accReg, calcReg, w, maskAll);
        Reg::StoreAlign<float>(acc, accReg, maskAll);
    }
}

// One narrow per token (the membase chain re-rounded after every expert);
// kZeroInit covers no-match tokens, whose output row stays all-zero.
template <bool kZeroInit>
__simd_vf__ inline void UnpermNarrowVF(__ubuf__ float *accAddr, __ubuf__ bfloat16_t *dstAddr,
                                       uint16_t repeatTimes)
{
    constexpr uint32_t fRep = VECTOR_MAX_BYTESIZE / sizeof(float);
    Reg::RegTensor<float> accReg;
    Reg::RegTensor<bfloat16_t> dstReg;
    Reg::MaskReg maskAll = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        if constexpr (kZeroInit) {
            Reg::Duplicate(accReg, 0.0f);
        } else {
            Reg::LoadAlign<float>(accReg, accAddr + i * fRep);
        }
        Reg::Cast<bfloat16_t, float, UNPERM_VF_NARROW>(dstReg, accReg, maskAll);
        Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(dstAddr + i * fRep, dstReg,
                                                                   maskAll);
    }
}
#endif  // __DAV_C310_VEC__

template <typename Dtype>
__aicore__ inline void unpermutation(GM_ADDR input, GM_ADDR routing_map, GM_ADDR output,
                                     GM_ADDR unp_idx, GM_ADDR weights_map, uint32_t n_tokens,
                                     uint32_t dim, uint32_t n_routed_experts,
                                     uint32_t experts_start_idx, uint32_t experts_end_idx)
{
    SetAtomicNone();
    set_mask_norm();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);

    // Raw GM pointers (weights_map carries both a bf16 and an f32 view).
    __gm__ bfloat16_t *inputGm = reinterpret_cast<__gm__ bfloat16_t *>(input);
    __gm__ uint8_t *routingMapGm = reinterpret_cast<__gm__ uint8_t *>(routing_map);
    __gm__ bfloat16_t *outputGm = reinterpret_cast<__gm__ bfloat16_t *>(output);
    __gm__ uint32_t *unpIdxGm = reinterpret_cast<__gm__ uint32_t *>(unp_idx);
    // Per-expert output start offsets live past the [n_routed_experts, n_tokens]
    // index table in unp_idx.
    __gm__ uint32_t *startsGm = reinterpret_cast<__gm__ uint32_t *>(
        unp_idx + n_routed_experts * n_tokens * sizeof(uint32_t));
    __gm__ float *wF32Gm = reinterpret_cast<__gm__ float *>(weights_map);

    uint32_t curr_token;

    DataCopyParams routingParams(1, (uint16_t)DIV_ROUND_UP(n_routed_experts / 8, BLOCK_SIZE), 0, 0);
    DataCopyParams weightsParams(
        1, (uint16_t)DIV_ROUND_UP(n_routed_experts * sizeof(bfloat16_t), BLOCK_SIZE), 0, 0);
    DataCopyParams rowParams(1, (uint16_t)DIV_ROUND_UP(dim * sizeof(bfloat16_t), BLOCK_SIZE), 0, 0);
#if defined(__DAV_C220_VEC__)
    uint32_t repeats = DIV_ROUND_UP(dim * sizeof(bfloat16_t), VECTOR_MAX_BYTESIZE);
#endif
    uint32_t repeats32 = DIV_ROUND_UP(dim * sizeof(float), VECTOR_MAX_BYTESIZE);
    uint32_t wCastRepeat = DIV_ROUND_UP(n_routed_experts, VECTOR_MAX_NUM_OF_FP32);
    // Level-0 isSetMask=false forms below: they read the entry-pinned full-mask
    // env instead of re-emitting the per-call count-form mask dance on the
    // scalar pipe. Every count they replace was exactly a repeat envelope, so
    // the full-mask repeats cover the same lanes; the block-rounded row copies
    // and GM write-back read tail lanes past dim, which stay defined this way.
    uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};

    const uint64_t rowLen = ROUND_UP(dim * sizeof(bfloat16_t), VECTOR_MAX_BYTESIZE);
    const uint64_t rowF32Len = ROUND_UP(dim * sizeof(float), VECTOR_MAX_BYTESIZE);
    const uint64_t routingOff = rowLen + 3 * rowF32Len + rowLen;
    // Raw UB segment pointers; element counts for the use-site views.
    __ubuf__ bfloat16_t *row = reinterpret_cast<__ubuf__ bfloat16_t *>((uintptr_t)0);
#if defined(__DAV_C220_VEC__)
    __ubuf__ float *rowf32 = reinterpret_cast<__ubuf__ float *>(rowLen);
    __ubuf__ float *row1 = reinterpret_cast<__ubuf__ float *>(rowLen + rowF32Len);
#endif
    __ubuf__ float *row2 = reinterpret_cast<__ubuf__ float *>(rowLen + 2 * rowF32Len);
    __ubuf__ bfloat16_t *row3 = reinterpret_cast<__ubuf__ bfloat16_t *>(rowLen + 3 * rowF32Len);
    __ubuf__ uint8_t *routing = reinterpret_cast<__ubuf__ uint8_t *>(routingOff);
    const uint32_t rowElems = (uint32_t)(rowLen / sizeof(bfloat16_t));
#if defined(__DAV_C220_VEC__)
    const uint32_t rowF32Elems = (uint32_t)(rowF32Len / sizeof(float));
#endif
    const uint32_t routingElems =
        (uint32_t)(DIV_ROUND_UP(n_routed_experts / 8, BLOCK_SIZE) * BLOCK_SIZE);
    // bitmapTest takes the raw __ubuf__ uint64_t * view of the routing bitmap.
    __ubuf__ uint64_t *routingBits = reinterpret_cast<__ubuf__ uint64_t *>(routingOff);
    __ubuf__ float *wFloat = nullptr;
    __ubuf__ bfloat16_t *wBf16 = nullptr;
    uint32_t wFloatElems = 0;
    uint32_t wBf16Elems = 0;
    if constexpr (std::is_same<Dtype, bfloat16_t>::value) {
        const uint64_t wFloatLen = ROUND_UP(n_routed_experts * sizeof(float), VECTOR_MAX_BYTESIZE);
        wFloat = reinterpret_cast<__ubuf__ float *>(
            routingOff + ROUND_UP(n_routed_experts, VECTOR_MAX_BYTESIZE));
        wBf16 = reinterpret_cast<__ubuf__ bfloat16_t *>(
            routingOff + ROUND_UP(n_routed_experts, VECTOR_MAX_BYTESIZE) + wFloatLen);
        wFloatElems = (uint32_t)(wFloatLen / sizeof(float));
        wBf16Elems = (uint32_t)(wFloatLen / sizeof(bfloat16_t));
    }

    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    for (curr_token = block_idx; curr_token < n_tokens; curr_token += block_num) {
        DataCopy(UbView(routing, routingElems),
                 GmView(routingMapGm + curr_token * n_routed_experts / 8), routingParams);
        if constexpr (std::is_same<Dtype, bfloat16_t>::value) {
            DataCopy(UbView(wBf16, wBf16Elems),
                     GmView((__gm__ bfloat16_t *)weights_map + curr_token * n_routed_experts),
                     weightsParams);
        }
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

        if constexpr (std::is_same<Dtype, bfloat16_t>::value) {
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            Cast<float, bfloat16_t, false>(UbView(wFloat, wFloatElems), UbView(wBf16, wBf16Elems),
                                           RoundMode::CAST_NONE, fullMask, (uint8_t)wCastRepeat,
                                           UnaryRepeatParams(1, 1, 8, 4));
            SetFlag<HardEvent::V_S>(EVENT_ID1);
            WaitFlag<HardEvent::V_S>(EVENT_ID1);
        }

        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
#if defined(__DAV_C220_VEC__)
        Duplicate<float, false>(UbView(row2, rowF32Elems), 0.0f, fullMask, (uint8_t)repeats32,
                                (uint16_t)1, (uint8_t)8);
        Duplicate<bfloat16_t, false>(UbView(row3, rowElems), (bfloat16_t)0, fullMask,
                                     (uint8_t)repeats, (uint16_t)1, (uint8_t)8);
#endif
#if defined(__DAV_C310_VEC__)
        bool accClear = true;
#endif
        for (uint32_t i = experts_start_idx; i < experts_end_idx; i++) {
            if (bitmapTest(routingBits, i)) {
                uint32_t start = startsGm[i];
                uint32_t off_T = i * n_tokens * sizeof(uint32_t) + curr_token * sizeof(uint32_t);
                // off_T == 0 skips the read: unp_idx[0] holds permutation2's psum,
                // not a token offset.
                uint32_t j = off_T == 0 ? 0 : unpIdxGm[off_T / sizeof(uint32_t)];
                float w;
                if constexpr (std::is_same<Dtype, bfloat16_t>::value) {
                    // Raw UB deref: wFloat is ordered by the V_S pair after the Cast above.
                    w = wFloat[i];
                } else {
                    w = wF32Gm[curr_token * n_routed_experts + i];
                }
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                DataCopy(UbView(row, rowElems), GmView(inputGm + (start + j) * dim), rowParams);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
#if defined(__DAV_C220_VEC__)
                // Full-mask repeat forms; the fp32 accumulation is in-place on
                // row2 (Add dst == src1) and the f32->bf16 downcast uses
                // CAST_RINT (round-to-nearest-even, matching torch).
                Cast<float, bfloat16_t, false>(UbView(rowf32, rowF32Elems), UbView(row, rowElems),
                                               RoundMode::CAST_NONE, fullMask, (uint8_t)repeats32,
                                               UnaryRepeatParams(1, 1, 8, 4));
                Muls<float, false>(UbView(row1, rowF32Elems), UbView(rowf32, rowF32Elems), w,
                                   fullMask, (uint8_t)repeats32, UnaryRepeatParams(1, 1, 8, 8));
                Add<float, false>(UbView(row2, rowF32Elems), UbView(row1, rowF32Elems),
                                  UbView(row2, rowF32Elems), fullMask, (uint8_t)repeats32,
                                  BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                Cast<bfloat16_t, float, false>(UbView(row3, rowElems), UbView(row2, rowF32Elems),
                                               RoundMode::CAST_RINT, fullMask, (uint8_t)repeats32,
                                               UnaryRepeatParams(1, 1, 4, 8));
#else
                if (accClear) {
                    asc_vf_call<UnpermAccVF<true>>(row2, row, w, (uint16_t)repeats32);
                    accClear = false;
                } else {
                    asc_vf_call<UnpermAccVF<false>>(row2, row, w, (uint16_t)repeats32);
                }
                PipeBarrier<PIPE_V>();
#endif
            }
        }
#if defined(__DAV_C310_VEC__)
        if (accClear) {
            asc_vf_call<UnpermNarrowVF<true>>(row2, row3, (uint16_t)repeats32);
        } else {
            asc_vf_call<UnpermNarrowVF<false>>(row2, row3, (uint16_t)repeats32);
        }
        // No barrier: the V_MTE3 pair below already orders the copy-out (no V-pipe
        // re-read of row3 in between), matching the beta_decay/silu_and_mul pattern.
#endif
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(GmView(outputGm + curr_token * dim), UbView(row3, rowElems), rowParams);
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
