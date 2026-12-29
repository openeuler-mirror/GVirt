/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 */
#ifndef _XLITE_SOFTMAX_SMX_VF_H_
#define _XLITE_SOFTMAX_SMX_VF_H_

#include "kernel_macro.h"

// VF companions shared by the two RunAivSoftmaxLong routes so both round exactly
// alike (bit-exact A/B gates); the caller pads the row tail with -inf (maskAll).
// VEC-gated: EXP_FAST_MODE lives in kernel_macro.h's C310-VEC block, and cube
// (AIC) passes of mixed TUs must see an empty header.
#if defined(__DAV_C310_VEC__)

static constexpr Reg::CastTrait SMX_VF_WIDEN_TO_F32 = {
    Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
static constexpr Reg::CastTrait SMX_VF_NARROW_TO_DT = {
    Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

// Widen (+scale) and store, maskAll throughout; the row max comes from the post-mask
// membase ReduceMax at the call site (exact, residue-free).
template <typename Dtype, bool kHasScale>
__simd_vf__ inline void SmxWidenVF(__ubuf__ Dtype *srcAddr, __ubuf__ float *calcAddr, float scale,
                                   uint16_t repeatTimes)
{
    constexpr uint32_t fRep = VECTOR_MAX_BYTESIZE / sizeof(float);
    Reg::RegTensor<Dtype> srcReg;
    Reg::RegTensor<float> calcReg;
    Reg::MaskReg maskAll = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        __ubuf__ Dtype *src = srcAddr + i * fRep;
        __ubuf__ float *calc = calcAddr + i * fRep;
        Reg::LoadAlign<Dtype, Reg::LoadDist::DIST_UNPACK_B16>(srcReg, src);
        Reg::Cast<float, Dtype, SMX_VF_WIDEN_TO_F32>(calcReg, srcReg, maskAll);
        if constexpr (kHasScale) {
            Reg::Muls(calcReg, calcReg, scale, maskAll);
        }
        Reg::StoreAlign<float>(calc, calcReg, maskAll);
    }
}

// Widen (+scale) + row max in one pass (replaces ReduceMax + Brcb); under the -inf
// padding the maskAll fold is exact. winSize == 0 callers only (SWA fills later).
template <typename Dtype, bool kHasScale>
__simd_vf__ inline void SmxWidenMaxVF(__ubuf__ Dtype *srcAddr, __ubuf__ float *calcAddr,
                                      __ubuf__ float *maxOutAddr, float scale, uint16_t repeatTimes)
{
    constexpr uint32_t fRep = VECTOR_MAX_BYTESIZE / sizeof(float);
    Reg::RegTensor<Dtype> srcReg;
    Reg::RegTensor<float> calcReg;
    Reg::RegTensor<float> maxAcc;
    Reg::MaskReg maskAll = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    Reg::Duplicate(maxAcc, -3.4028235e+38f);
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        __ubuf__ Dtype *src = srcAddr + i * fRep;
        __ubuf__ float *calc = calcAddr + i * fRep;
        Reg::LoadAlign<Dtype, Reg::LoadDist::DIST_UNPACK_B16>(srcReg, src);
        Reg::Cast<float, Dtype, SMX_VF_WIDEN_TO_F32>(calcReg, srcReg, maskAll);
        if constexpr (kHasScale) {
            Reg::Muls(calcReg, calcReg, scale, maskAll);
        }
        Reg::StoreAlign<float>(calc, calcReg, maskAll);
        Reg::Max(maxAcc, maxAcc, calcReg, maskAll);
    }
    Reg::Reduce<ReduceType::MAX, float>(maxAcc, maxAcc, maskAll);
    Reg::Duplicate(maxAcc, maxAcc, maskAll);
    Reg::StoreAlign<float>(maxOutAddr, maxAcc, maskAll);
}

// exp(x - basis) fused with the running exp-sum, landing broadcast-valid in
// sumOutAddr; the -inf-padded tail lanes contribute exp(-inf - basis) = 0.0f exactly.
template <typename Dtype>
__simd_vf__ inline void SmxSubExpSumVF(__ubuf__ float *calcAddr, __ubuf__ float *maxBcastAddr,
                                       __ubuf__ float *sumOutAddr, uint16_t repeatTimes)
{
    constexpr uint32_t fRep = VECTOR_MAX_BYTESIZE / sizeof(float);
    Reg::RegTensor<float> calcReg;
    Reg::RegTensor<float> maxReg;
    Reg::RegTensor<float> sumAcc;
    Reg::MaskReg maskAll = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(maxReg, maxBcastAddr);
    Reg::Duplicate(sumAcc, 0.0f);
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        __ubuf__ float *calc = calcAddr + i * fRep;
        Reg::LoadAlign<float>(calcReg, calc);
        Reg::Sub(calcReg, calcReg, maxReg, maskAll);
        Reg::Exp<float, &EXP_FAST_MODE>(calcReg, calcReg, maskAll);
        Reg::StoreAlign<float>(calc, calcReg, maskAll);
        Reg::Add(sumAcc, sumAcc, calcReg, maskAll);
    }
    Reg::Reduce<ReduceType::SUM, float>(sumAcc, sumAcc, maskAll);
    Reg::Duplicate(sumAcc, sumAcc, maskAll);
    Reg::StoreAlign<float>(sumOutAddr, sumAcc, maskAll);
}

// exp(x - basis) store only: the sum goes through the membase V2 tree at the call
// site; the -inf-padded tail lanes store back as exp(-inf - basis) = 0.
template <typename Dtype>
__simd_vf__ inline void SmxSubExpVF(__ubuf__ float *calcAddr, __ubuf__ float *maxBcastAddr,
                                    uint16_t repeatTimes)
{
    constexpr uint32_t fRep = VECTOR_MAX_BYTESIZE / sizeof(float);
    Reg::RegTensor<float> calcReg;
    Reg::RegTensor<float> maxReg;
    Reg::MaskReg maskAll = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(maxReg, maxBcastAddr);
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        __ubuf__ float *calc = calcAddr + i * fRep;
        Reg::LoadAlign<float>(calcReg, calc);
        Reg::Sub(calcReg, calcReg, maxReg, maskAll);
        Reg::Exp<float, &EXP_FAST_MODE>(calcReg, calcReg, maskAll);
        Reg::StoreAlign<float>(calc, calcReg, maskAll);
    }
}

// Normalize by 1/sum and narrow-pack in one pass (replaces Muls + ConvertOutput);
// the exp stage already zeroed the -inf-padded tail lanes of calc.
template <typename Dtype>
__simd_vf__ inline void SmxNormPackVF(__ubuf__ float *calcAddr, __ubuf__ Dtype *dstAddr,
                                      float invSum, uint16_t repeatTimes)
{
    constexpr uint32_t fRep = VECTOR_MAX_BYTESIZE / sizeof(float);
    Reg::RegTensor<float> calcReg;
    Reg::RegTensor<Dtype> dstReg;
    Reg::MaskReg maskAll = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        __ubuf__ float *calc = calcAddr + i * fRep;
        __ubuf__ Dtype *dst = dstAddr + i * fRep;
        Reg::LoadAlign<float>(calcReg, calc);
        Reg::Muls(calcReg, calcReg, invSum, maskAll);
        Reg::Cast<Dtype, float, SMX_VF_NARROW_TO_DT>(dstReg, calcReg, maskAll);
        Reg::StoreAlign<Dtype, Reg::StoreDist::DIST_PACK_B32>(dst, dstReg, maskAll);
    }
}

#endif
#endif
