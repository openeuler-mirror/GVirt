/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 */
#pragma once
#include "kernel_operator.h"
#include "kernel_macro.h"
#include "kernel_param.h"

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)

// reduce_sum / duplicate_item keep their raw __ubuf__* signatures:
// indexer_prepare* / mla_prepare_c8 call them with raw pointers. The
// cross-repeat tree reduction stays on ReduceSum (the AscendC high-level
// reduce is not 1:1 with its divide-and-conquer lane order).

__aicore__ inline void reduce_sum(__ubuf__ float *buf, uint32_t cnt_per_token, uint32_t norm_dim)
{
    // 3-arg ctor: direct uint32 reinterpret of the window offset does not compile.
    LocalTensor<float> bufL(TPosition::VECCALC, (uint32_t)reinterpret_cast<uint64_t>(buf),
                            cnt_per_token * norm_dim);
    if (norm_dim == 128) {
        uint64_t fullMask[2] = {0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL};
        // half[i] += half[i+1] per 128-float segment (rep stride 16 = 512B).
        // isSetMask=false reads/keeps the caller's ambient (norm, full) mask --
        // the state duplicate_item below relies on; avoids re-emitting per call.
        Add<float, false>(bufL, bufL, bufL[64], fullMask, (uint8_t)cnt_per_token,
                          BinaryRepeatParams(1, 1, 1, 16, 16, 16));
        PipeBarrier<PIPE_V>();
        for (uint32_t norm_idx = 0; norm_idx < cnt_per_token; norm_idx++) {
            LocalTensor<float> buf_norm = bufL[norm_idx * norm_dim];
            // Single-instruction vcadd under the explicit full mask.
            WholeReduceSum<float, false>(buf_norm, buf_norm, fullMask, 1, 1, 1, 8);
        }
    } else {
        for (uint32_t norm_idx = 0; norm_idx < cnt_per_token; norm_idx++) {
            __ubuf__ float *buf_norm = buf + norm_idx * norm_dim;
            ReduceSum(buf_norm, buf_norm, norm_dim);
        }
    }
}

__aicore__ inline void duplicate_item(__ubuf__ float *buf, uint32_t cnt_per_token, uint64_t repeat,
                                      uint32_t norm_dim)
{
    LocalTensor<float> bufL(TPosition::VECCALC, (uint32_t)reinterpret_cast<uint64_t>(buf),
                            cnt_per_token * norm_dim);
    uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
    for (uint32_t norm_idx = 0; norm_idx < cnt_per_token; norm_idx++) {
        LocalTensor<float> calc_norm = bufL[norm_idx * norm_dim];
        // Raw UB deref: GetValue's __inout_pipe__(S) adds implicit per-read pipe
        // handling; every caller's V_S pair (before duplicate_item) orders the
        // reduce_sum result this reads.
        float dupnum = *(reinterpret_cast<__ubuf__ float *>(calc_norm.GetPhyAddr()));
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        // Duplicate envelope: repeat repeats x 64 fp32 lanes each (the hardware
        // dup ignores the src-side stride). isSetMask=false reads the caller's
        // full ambient mask instead of the Level-2 count dance per segment.
        Duplicate<float, false>(calc_norm, dupnum, fullMask, (uint8_t)repeat, (uint16_t)1,
                                (uint8_t)8);
    }
}

#if defined(__DAV_C310_VEC__)
// dav_c310 VF companions for norm<>'s 128-wide weight-carrying RMS rows (reduce_sum == 128
// pair-add): keep widen->square->scale->pair-add and normalize->narrow register-resident.
static constexpr Reg::CastTrait NORM_VF_WIDEN = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                 Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
static constexpr Reg::CastTrait NORM_VF_NARROW = {
    Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

// One 128-wide RMS row per iteration: sum = widen(row)^2 * invN pairwise over the two
// halves (reduce_sum == 128 lane order, bit-exact), stored as one packed 64-lane fp32 row.
template <typename Dtype>
__simd_vf__ inline void NormSumSqVF(__ubuf__ Dtype *srcAddr, __ubuf__ float *sumAddr, float invN,
                                    uint16_t rowTimes)
{
    constexpr uint32_t fRep = VECTOR_MAX_BYTESIZE / sizeof(float);
    Reg::RegTensor<Dtype> srcReg;
    Reg::RegTensor<float> aReg;
    Reg::RegTensor<float> bReg;
    Reg::RegTensor<float> sumReg;
    Reg::MaskReg maskAll = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    for (uint16_t r = 0; r < rowTimes; ++r) {
        __ubuf__ Dtype *row = srcAddr + r * (2 * fRep);
        Reg::LoadAlign<Dtype, Reg::LoadDist::DIST_UNPACK_B16>(srcReg, row);
        Reg::Cast<float, Dtype, NORM_VF_WIDEN>(aReg, srcReg, maskAll);
        Reg::Mul(sumReg, aReg, aReg, maskAll);
        Reg::Muls(sumReg, sumReg, invN, maskAll);
        Reg::LoadAlign<Dtype, Reg::LoadDist::DIST_UNPACK_B16>(srcReg, row + fRep);
        Reg::Cast<float, Dtype, NORM_VF_WIDEN>(bReg, srcReg, maskAll);
        Reg::Mul(bReg, bReg, bReg, maskAll);
        Reg::Muls(bReg, bReg, invN, maskAll);
        Reg::Add(sumReg, sumReg, bReg, maskAll);
        Reg::StoreAlign<float>(sumAddr + r * fRep, sumReg, maskAll);
    }
}

// Normalize the packed rows (lane-0 sums: +eps, sqrt -- the membase Adds/Sqrt pair's
// INTRINSIC instructions), widen->Div->weight->bias->store, fp32 (kOutFp32)/CAST_RINT.
template <typename Dtype, bool kOutFp32, bool kHasBias>
__simd_vf__ inline void NormRmsPackVF(__ubuf__ Dtype *srcAddr, __ubuf__ float *sumAddr,
                                      __ubuf__ float *outFpAddr, __ubuf__ Dtype *outAddr,
                                      __ubuf__ Dtype *weightAddr, __ubuf__ Dtype *biasAddr,
                                      float eps, uint16_t rowTimes)
{
    constexpr uint32_t fRep = VECTOR_MAX_BYTESIZE / sizeof(float);
    Reg::RegTensor<Dtype> srcReg;
    Reg::RegTensor<Dtype> dstReg;
    Reg::RegTensor<float> xReg;
    Reg::RegTensor<float> yReg;
    Reg::RegTensor<float> denReg;
    Reg::RegTensor<float> w0Reg;
    Reg::RegTensor<float> w1Reg;
    Reg::RegTensor<float> b0Reg;
    Reg::RegTensor<float> b1Reg;
    Reg::MaskReg maskAll = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    Reg::LoadAlign<Dtype, Reg::LoadDist::DIST_UNPACK_B16>(srcReg, weightAddr);
    Reg::Cast<float, Dtype, NORM_VF_WIDEN>(w0Reg, srcReg, maskAll);
    Reg::LoadAlign<Dtype, Reg::LoadDist::DIST_UNPACK_B16>(srcReg, weightAddr + fRep);
    Reg::Cast<float, Dtype, NORM_VF_WIDEN>(w1Reg, srcReg, maskAll);
    if constexpr (kHasBias) {
        Reg::LoadAlign<Dtype, Reg::LoadDist::DIST_UNPACK_B16>(srcReg, biasAddr);
        Reg::Cast<float, Dtype, NORM_VF_WIDEN>(b0Reg, srcReg, maskAll);
        Reg::LoadAlign<Dtype, Reg::LoadDist::DIST_UNPACK_B16>(srcReg, biasAddr + fRep);
        Reg::Cast<float, Dtype, NORM_VF_WIDEN>(b1Reg, srcReg, maskAll);
    }
    for (uint16_t r = 0; r < rowTimes; ++r) {
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(denReg, sumAddr + r * fRep);
        Reg::Adds(denReg, denReg, eps, maskAll);
        Reg::Sqrt(denReg, denReg, maskAll);
        __ubuf__ Dtype *row = srcAddr + r * (2 * fRep);
        Reg::LoadAlign<Dtype, Reg::LoadDist::DIST_UNPACK_B16>(srcReg, row);
        Reg::Cast<float, Dtype, NORM_VF_WIDEN>(xReg, srcReg, maskAll);
        Reg::Div(yReg, xReg, denReg, maskAll);
        Reg::Mul(yReg, w0Reg, yReg, maskAll);
        if constexpr (kHasBias) {
            Reg::Add(yReg, b0Reg, yReg, maskAll);
        }
        if constexpr (kOutFp32) {
            Reg::StoreAlign<float>(outFpAddr + r * (2 * fRep), yReg, maskAll);
        } else {
            Reg::Cast<Dtype, float, NORM_VF_NARROW>(dstReg, yReg, maskAll);
            Reg::StoreAlign<Dtype, Reg::StoreDist::DIST_PACK_B32>(outAddr + r * (2 * fRep), dstReg,
                                                                  maskAll);
        }
        Reg::LoadAlign<Dtype, Reg::LoadDist::DIST_UNPACK_B16>(srcReg, row + fRep);
        Reg::Cast<float, Dtype, NORM_VF_WIDEN>(xReg, srcReg, maskAll);
        Reg::Div(yReg, xReg, denReg, maskAll);
        Reg::Mul(yReg, w1Reg, yReg, maskAll);
        if constexpr (kHasBias) {
            Reg::Add(yReg, b1Reg, yReg, maskAll);
        }
        if constexpr (kOutFp32) {
            Reg::StoreAlign<float>(outFpAddr + r * (2 * fRep) + fRep, yReg, maskAll);
        } else {
            Reg::Cast<Dtype, float, NORM_VF_NARROW>(dstReg, yReg, maskAll);
            Reg::StoreAlign<Dtype, Reg::StoreDist::DIST_PACK_B32>(outAddr + r * (2 * fRep) + fRep,
                                                                  dstReg, maskAll);
        }
    }
}

// Loop-invariant stage-2 arm dispatch (bias/outFp32 are launch constants).
template <typename Dtype>
__aicore__ inline void NormRmsPackCall(__ubuf__ Dtype *srcAddr, __ubuf__ float *sumAddr,
                                       __ubuf__ float *outFpAddr, __ubuf__ Dtype *outAddr,
                                       __ubuf__ Dtype *weightAddr, __ubuf__ Dtype *biasAddr,
                                       float eps, uint16_t rowTimes, bool outFp32, bool hasBias)
{
    if (outFp32) {
        if (hasBias) {
            asc_vf_call<NormRmsPackVF<Dtype, true, true>>(srcAddr, sumAddr, outFpAddr, outAddr,
                                                          weightAddr, biasAddr, eps, rowTimes);
        } else {
            asc_vf_call<NormRmsPackVF<Dtype, true, false>>(srcAddr, sumAddr, outFpAddr, outAddr,
                                                           weightAddr, biasAddr, eps, rowTimes);
        }
    } else {
        if (hasBias) {
            asc_vf_call<NormRmsPackVF<Dtype, false, true>>(srcAddr, sumAddr, outFpAddr, outAddr,
                                                           weightAddr, biasAddr, eps, rowTimes);
        } else {
            asc_vf_call<NormRmsPackVF<Dtype, false, false>>(srcAddr, sumAddr, outFpAddr, outAddr,
                                                            weightAddr, biasAddr, eps, rowTimes);
        }
    }
}
#endif  // __DAV_C310_VEC__

// Tiled no-affine RMSNorm for norm_dim > NORM_TILED_THRESHOLD.
// Two-pass scan in tileDim chunks (re-reads GM in pass 2; row ~32KB so cheap):
//   pass 1: sum(x^2) -> scalar;  pass 2: y = x * rsqrt(sum/norm_dim + eps)
template <typename Dtype>
__aicore__ inline void rmsnorm_noaffine_tiled(__gm__ Dtype *input, __gm__ Dtype *output,
                                              uint32_t token_num, uint32_t norm_dim, float norm_eps,
                                              uint32_t in_step, uint32_t out_step,
                                              bool outFp32 = false)
{
    SetAtomicNone();
    // Mask-mode pin: every call below carries its own mask, but a previous
    // kernel on this core may have left the mask in count mode.
    set_mask_norm();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);

    constexpr int calcPad = VECTOR_MAX_BYTESIZE / sizeof(float);
    uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
    uint64_t laneMask[2] = {0x1, 0x0};
    // Two-pass scan over tileDim chunks (re-reads GM in pass 2; one row ~32KB).
    // IO ping-pong + single compute buffer: x and x^2/rsqrt never coexist across
    // the passes, so one calc suffices (unlike single-pass norm<>(), which needs
    // calc0=x and calc1=rsqrt alive together for vdiv). ~96KB UB. PipeBarrier
    // does not wait GM<->UB DMA, hence the MTE2/MTE3 flag protocol.
    const uint32_t tileDim = 8192;
    const uint32_t nTile = DIV_ROUND_UP(norm_dim, tileDim);

    const uint64_t dtypeLen = ROUND_UP(tileDim * sizeof(Dtype), UB_BUF_ALIGN_SIZE);
    const uint64_t fp32Len = ROUND_UP(tileDim * sizeof(float), UB_BUF_ALIGN_SIZE);

    // Each UB slot binds a raw __ubuf__ pointer at its byte offset; views are
    // pinned at each use site (UbView) so the tensor position stays
    // compile-time.
    uint64_t off = 0;
    __ubuf__ Dtype *in0 = reinterpret_cast<__ubuf__ Dtype *>(off);
    off += dtypeLen;
    __ubuf__ Dtype *in1 = reinterpret_cast<__ubuf__ Dtype *>(off);
    off += dtypeLen;
    __ubuf__ Dtype *inArr[2] = {in0, in1};
    const uint32_t inElems = (uint32_t)(dtypeLen / sizeof(Dtype));
    __ubuf__ float *calc = reinterpret_cast<__ubuf__ float *>(off);
    off += fp32Len;
    const uint32_t calcElems = (uint32_t)(fp32Len / sizeof(float));
    // out buffer: fp32-sized when outFp32 (result staged as fp32 before GM
    // store), else Dtype-sized (cast path). Always ping-pong (ID2/ID3) so the
    // MTE3 GM store is decoupled from V's next-tile load+convert on calc.
    const uint64_t outLen = outFp32 ? fp32Len : dtypeLen;
    __ubuf__ Dtype *outArr[2] = {nullptr, nullptr};
    __ubuf__ float *outFpArr[2] = {nullptr, nullptr};
    uint32_t outElems = 0;
    if (outFp32) {
        outFpArr[0] = reinterpret_cast<__ubuf__ float *>(off);
        off += outLen;
        outFpArr[1] = reinterpret_cast<__ubuf__ float *>(off);
        off += outLen;
        outElems = (uint32_t)(outLen / sizeof(float));
    } else {
        outArr[0] = reinterpret_cast<__ubuf__ Dtype *>(off);
        off += outLen;
        outArr[1] = reinterpret_cast<__ubuf__ Dtype *>(off);
        off += outLen;
        outElems = (uint32_t)(outLen / sizeof(Dtype));
    }
    // vector_dup/vsqrt landing (32B)
    __ubuf__ float *scalar = reinterpret_cast<__ubuf__ float *>(off);
    const uint32_t scalarElems = ROUND_UP(sizeof(float), UB_BUF_ALIGN_SIZE) / sizeof(float);
    off += ROUND_UP(sizeof(float), UB_BUF_ALIGN_SIZE);
    assert(off <= UB_SIZE);

    const float inv_n = (float)1.0 / norm_dim;

    // GM bases: one view per actual element type of the output buffer (the same
    // GM base under two dtypes needs two element types); outFp32 writes fp32
    // (4B) rows, so the float-typed pointer lands on the right row.

    // Prime: ID0/ID1 -> in slots 0/1; ID2/ID3 -> out slots 0/1.
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID3);

    for (uint32_t tok = block_idx; tok < token_num; tok += (uint32_t)block_num) {
        const uint64_t inElemOff = (uint64_t)tok * in_step;
        // out_step is an element count from the host (out.shape[1]); outFp32
        // writes fp32 (4B) to an fp32 GM buffer, so the same element offset via
        // the float-typed tensor lands on the right row.
        const uint64_t outElemOff = (uint64_t)tok * out_step;

        // Pass 1: accumulate sum(x^2) over tiles.
        float sum_sq = 0.f;
        int curr = 0;
        for (uint32_t t = 0; t < nTile; t++) {
            const uint32_t tileOffset = t * tileDim;
            const uint32_t dLeft = norm_dim - tileOffset;
            const uint32_t dCur = dLeft < tileDim ? dLeft : tileDim;
            const int repeat = DIV_ROUND_UP(dCur, calcPad);
            const uint32_t dBytes = dCur * sizeof(Dtype);
            const uint32_t calcCount = (uint32_t)(repeat * calcPad);

            // IN: MTE2 load -> V cast to fp32.
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);
            CopyGmToUbufAligned(UbView(inArr[curr], inElems),
                                GmView(input + inElemOff + tileOffset), dBytes);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);
            ConvertInput(UbView(calc, calcElems), UbView(inArr[curr], inElems), (uint16_t)repeat);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);

            // CALC: x^2 -> in-place reduce to calc[0] -> S-pipe gather.
            Mul<float, false>(UbView(calc, calcElems), UbView(calc, calcElems),
                              UbView(calc, calcElems), fullMask, (uint8_t)repeat,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            PipeBarrier<PIPE_V>();
            ReduceSum(calc, calc, dCur);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            // Raw UB deref: GetValue's __inout_pipe__(S) adds implicit per-read
            // pipe handling; the V_S pair above orders the ReduceSum result.
            sum_sq += *calc;
            curr = 1 - curr;
        }

        // rsqrt(sum_sq/n + eps): sqrtf is unavailable in AIV -- broadcast via
        // Duplicate, Sqrt one element, read back through S pipe; vrec is
        // low-precision, so invert as scalar 1.0f/x (count=1 keeps the write
        // within the 32B scalar slot). Lane-0 window (SetMask(1)) pinned once
        // for the pair; ResetMask restores full for the pass-2 vector calls.
        SetMask(1);
        Duplicate<float, false>(UbView(scalar, scalarElems), sum_sq * inv_n + norm_eps, laneMask,
                                (uint8_t)1, (uint16_t)1, (uint8_t)8);
        PipeBarrier<PIPE_V>();
        Sqrt<float, false>(UbView(scalar, scalarElems), UbView(scalar, scalarElems), laneMask,
                           (uint8_t)1, UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        ResetMask();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        // Raw UB deref: GetValue's __inout_pipe__(S) adds implicit per-read pipe
        // handling; the V_S pair above orders the Sqrt result.
        float sqrt_val = *scalar;
        float rsqrt = 1.0f / sqrt_val;
        PipeBarrier<PIPE_ALL>();

        // Pass 2: y = x * rsqrt. Pass-1 tail left both in slots reusable.
        curr = 0;
        for (uint32_t t = 0; t < nTile; t++) {
            const uint32_t tileOffset = t * tileDim;
            const uint32_t dLeft = norm_dim - tileOffset;
            const uint32_t dCur = dLeft < tileDim ? dLeft : tileDim;
            const int repeat = DIV_ROUND_UP(dCur, calcPad);
            const uint32_t dBytes = dCur * sizeof(Dtype);
            const uint32_t calcCount = (uint32_t)(repeat * calcPad);

            // IN: re-load x.
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);
            CopyGmToUbufAligned(UbView(inArr[curr], inElems),
                                GmView(input + inElemOff + tileOffset), dBytes);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);
            ConvertInput(UbView(calc, calcElems), UbView(inArr[curr], inElems), (uint16_t)repeat);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);

            // CALC + OUT: x*rsqrt -> cast -> store.
            Muls<float, false>(UbView(calc, calcElems), UbView(calc, calcElems), rsqrt, fullMask,
                               (uint8_t)repeat, UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();

            if (outFp32) {
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID2 + curr);
                DataCopy(UbView(outFpArr[curr], outElems), UbView(calc, calcElems),
                         DataCopyParams(1, (uint16_t)DIV_ROUND_UP(dCur * sizeof(float), BLOCK_SIZE),
                                        0, 0));
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE3>(EVENT_ID2 + curr);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID2 + curr);
                CopyUbufToGmAligned(
                    GmView(reinterpret_cast<__gm__ float *>(output) + outElemOff + tileOffset),
                    UbView(outFpArr[curr], outElems), dCur * sizeof(float));
                SetFlag<HardEvent::MTE3_V>(EVENT_ID2 + curr);
            } else {
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID2 + curr);
                ConvertOutput(UbView(outArr[curr], outElems), UbView(calc, calcElems),
                              (uint16_t)repeat);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE3>(EVENT_ID2 + curr);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID2 + curr);
                CopyUbufToGmAligned(GmView(output + outElemOff + tileOffset),
                                    UbView(outArr[curr], outElems), dBytes);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID2 + curr);
            }
            curr = 1 - curr;
        }
    }
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    PipeBarrier<PIPE_ALL>();
}

template <typename Dtype>
__aicore__ inline void norm(GM_ADDR input, GM_ADDR addInOut, GM_ADDR weight, GM_ADDR bias,
                            GM_ADDR output, uint32_t token_num, uint32_t norm_dim, float norm_eps,
                            int kind, uint32_t cnt_per_token, uint32_t in_step, uint32_t out_step,
                            uint32_t in_start_offset, uint32_t out_start_offset, bool useNorm,
                            GM_ADDR variance, uint32_t tpSize, GM_ADDR kcache = nullptr,
                            GM_ADDR slot_mapping = nullptr, uint32_t block_size = 0,
                            uint32_t kcacheStride = 0, int coreOffset = 0,
                            int *nextCoreOffset = nullptr, bool outFp32 = false)
{
    SetAtomicNone();
    // Mask-mode pin: the Level-0 bit-mask calls below only write the mask
    // value, not the mode; a previous kernel on this core may have left count
    // mode.
    set_mask_norm();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);

    auto normKind = static_cast<NormKind>(kind);
#if defined(__DAV_C310_VEC__)
    // dav_c310 VF fast path: 128-wide weight-carrying RMS rows (the reduce_sum
    // == 128 pair-add shape). Layer/addInOut/variance/affine-less stay membase.
    const bool normVFPath = useNorm && normKind == NormKind::Rms && !addInOut && !variance &&
                            weight && norm_dim == 128 && !std::is_same_v<Dtype, float>;
    const uint64_t normBfLen =
        normVFPath ? ROUND_UP(norm_dim * sizeof(Dtype), UB_BUF_ALIGN_SIZE) : 0;
    const uint32_t weightBfElems = (uint32_t)(normBfLen / sizeof(Dtype));
#endif

    if (useNorm && !weight && norm_dim > 6144 && cnt_per_token == 1 && normKind == NormKind::Rms) {
        rmsnorm_noaffine_tiled<Dtype>(reinterpret_cast<__gm__ Dtype *>(input),
                                      reinterpret_cast<__gm__ Dtype *>(output), token_num, norm_dim,
                                      norm_eps, in_step, out_step, outFp32);
        if (nextCoreOffset) {
            *nextCoreOffset = (coreOffset + token_num) % block_num;
        }
        return;
    }

    float inv_n = (float)1.0 / norm_dim;
    float divTpSize = (float)1.0 / tpSize;
    uint32_t total_dim = norm_dim * cnt_per_token;
    uint64_t len_burst = DIV_ROUND_UP(total_dim * sizeof(Dtype), BLOCK_SIZE);
    uint64_t len_burst_per_norm = DIV_ROUND_UP(norm_dim * sizeof(Dtype), BLOCK_SIZE);
    uint32_t inout_blocksize = ROUND_UP(total_dim * sizeof(Dtype), BLOCK_SIZE);
    uint32_t inout_blocksize_float = ROUND_UP(total_dim * sizeof(float), BLOCK_SIZE);
    uint32_t calc_blocksize = ROUND_UP(total_dim * sizeof(float), BLOCK_SIZE);
    int calcPad = VECTOR_MAX_BYTESIZE / sizeof(float);
    uint64_t repeat = DIV_ROUND_UP(total_dim, calcPad);
    uint64_t repeat_per_norm = DIV_ROUND_UP(norm_dim, calcPad);
    uint64_t len_burst_float_per_norm = DIV_ROUND_UP(norm_dim * sizeof(float), BLOCK_SIZE);
    uint64_t len_burst_float = DIV_ROUND_UP(total_dim * sizeof(float), BLOCK_SIZE);
    uint64_t repeat_stride = DIV_ROUND_UP(norm_dim * sizeof(float), BLOCK_SIZE);
    // The Level-0 full-mask repeats below carry the repeat envelopes (repeat x
    // calcPad lanes); envelope tails refresh stale UB lanes on every pass.
    // copy_count is the element form of the len_burst single 32B-block burst.
    uint32_t copy_count = (uint32_t)(len_burst * BLOCK_SIZE / sizeof(Dtype));
    uint32_t copy_count_per_norm = (uint32_t)(len_burst_per_norm * BLOCK_SIZE / sizeof(Dtype));
    // Level-0 forms below read this full ambient mask (entry pin) instead of
    // re-emitting the Level-2 count dance per call.
    uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};

    // Each UB slot binds a raw __ubuf__ pointer at its byte offset; views are
    // pinned at each use site (UbView) so the tensor position stays
    // compile-time. calc1 feeds the raw-pointer reduce_sum/duplicate_item.
    uint64_t off = 0;
    __ubuf__ Dtype *in0 = reinterpret_cast<__ubuf__ Dtype *>(off);
    off += inout_blocksize;
    __ubuf__ Dtype *in1 = reinterpret_cast<__ubuf__ Dtype *>(off);
    off += inout_blocksize;
    __ubuf__ Dtype *in[2] = {in0, in1};
    const uint32_t inElems = (uint32_t)(inout_blocksize / sizeof(Dtype));

    __ubuf__ Dtype *out[2];
    __ubuf__ float *out_float[2];
    __ubuf__ float *in_variance_float[2];
    uint32_t outElems = 0;
    uint32_t outFloatElems = 0;
    uint32_t inVarElems = 0;

    // useNorm=false: only variance is computed, so weight/bias must be null.
    assert(useNorm || (!weight && !bias));
    // addInOut is only passed by AddAndRmsNorm, which launches with outFp32=false (EachXDtype
    // forces in==out dtype there). The addInOut residue path below uses the Dtype out buffer,
    // so outFp32 (which leaves out unallocated) must never combine with a non-null addInOut.
    assert(!(addInOut && outFp32));

    if (useNorm && !outFp32) {
        out[0] = reinterpret_cast<__ubuf__ Dtype *>(off);
        off += inout_blocksize;
        out[1] = reinterpret_cast<__ubuf__ Dtype *>(off);
        off += inout_blocksize;
        outElems = (uint32_t)(inout_blocksize / sizeof(Dtype));
    } else {
        out_float[0] = reinterpret_cast<__ubuf__ float *>(off);
        off += inout_blocksize_float;
        out_float[1] = reinterpret_cast<__ubuf__ float *>(off);
        off += inout_blocksize_float;
        outFloatElems = (uint32_t)(inout_blocksize_float / sizeof(float));
    }
    if (variance) {
        in_variance_float[0] = reinterpret_cast<__ubuf__ float *>(off);
        off += inout_blocksize_float;
        in_variance_float[1] = reinterpret_cast<__ubuf__ float *>(off);
        off += inout_blocksize_float;
        inVarElems = (uint32_t)(inout_blocksize_float / sizeof(float));
    }

    __ubuf__ float *calc0 = reinterpret_cast<__ubuf__ float *>(off);
    off += calc_blocksize;
    __ubuf__ float *calc1 = reinterpret_cast<__ubuf__ float *>(off);
    off += calc_blocksize;
#if defined(__DAV_C310_VEC__)
    // Path-conditional staging: the VF fast path reads raw bf16 weight/bias
    // (2 x 256B) and never touches the widened+replicated f32 copies; the
    // membase path keeps the master envelope exactly (no bf16 slots).
    __ubuf__ float *weight_calc = normVFPath ? nullptr : reinterpret_cast<__ubuf__ float *>(off);
    off += normVFPath ? 0 : calc_blocksize;
    __ubuf__ float *bias_calc = normVFPath ? nullptr : reinterpret_cast<__ubuf__ float *>(off);
    off += normVFPath ? 0 : calc_blocksize;
    const uint32_t calcElems = (uint32_t)(calc_blocksize / sizeof(float));
    __ubuf__ Dtype *weightBf = normVFPath ? reinterpret_cast<__ubuf__ Dtype *>(off) : nullptr;
    off += normBfLen;
    __ubuf__ Dtype *biasBf = normVFPath ? reinterpret_cast<__ubuf__ Dtype *>(off) : nullptr;
    off += normBfLen;
#else
    __ubuf__ float *weight_calc = reinterpret_cast<__ubuf__ float *>(off);
    off += calc_blocksize;
    __ubuf__ float *bias_calc = reinterpret_cast<__ubuf__ float *>(off);
    off += calc_blocksize;
    const uint32_t calcElems = (uint32_t)(calc_blocksize / sizeof(float));
#endif
    assert(off <= UB_SIZE);

    // GM bindings: one raw pointer per actual element type (the fp32-storing
    // views of output are typed separately from the Dtype view); views are
    // pinned at each use site (GmView).
    __gm__ Dtype *inGm = reinterpret_cast<__gm__ Dtype *>(input);
    __gm__ Dtype *addInOutGm = reinterpret_cast<__gm__ Dtype *>(addInOut);
    __gm__ Dtype *weightGm = reinterpret_cast<__gm__ Dtype *>(weight);
    __gm__ Dtype *biasGm = reinterpret_cast<__gm__ Dtype *>(bias);
    __gm__ Dtype *outGm = reinterpret_cast<__gm__ Dtype *>(output);
    __gm__ float *outFpGm = reinterpret_cast<__gm__ float *>(output);
    __gm__ float *varianceGm = reinterpret_cast<__gm__ float *>(variance);
    __gm__ Dtype *kcacheGm = reinterpret_cast<__gm__ Dtype *>(kcache);
    __gm__ uint32_t *slotMappingGm = reinterpret_cast<__gm__ uint32_t *>(slot_mapping);

    int inCurr = 0;
    int outCurr = 0;

    if (token_num >= block_num || (block_idx >= coreOffset && block_idx < coreOffset + token_num) ||
        (block_idx < coreOffset && block_idx < ((coreOffset + token_num) % block_num))) {
#if defined(__DAV_C310_VEC__)
        if (normVFPath) {
            // Stage raw bf16 weight/bias once; the normalize VF widens them
            // in-register per launch (no widened+replicated f32 copies).
            if (weight) {
                DataCopy(UbView(weightBf, weightBfElems), GmView(weightGm), copy_count_per_norm);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
            }
            if (bias) {
                DataCopy(UbView(biasBf, weightBfElems), GmView(biasGm), copy_count_per_norm);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
            }
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        } else
#endif
        {
            if (weight) {
                DataCopy(UbView(in[inCurr], inElems), GmView(weightGm), copy_count_per_norm);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0 + inCurr);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0 + inCurr);
                if constexpr (std::is_same_v<Dtype, float>) {
                    DataCopy(UbView(weight_calc, calcElems), UbView(in[inCurr], inElems),
                             DataCopyParams(1, (uint16_t)len_burst_per_norm, 0, 0));
                } else {
                    ConvertInput(UbView(weight_calc, calcElems), UbView(in[inCurr], inElems),
                                 (uint16_t)repeat_per_norm);
                }
                inCurr = 1 - inCurr;
            }
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);

            if (bias) {
                DataCopy(UbView(in[inCurr], inElems), GmView(biasGm), copy_count_per_norm);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0 + inCurr);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0 + inCurr);
                ConvertInput(UbView(bias_calc, calcElems), UbView(in[inCurr], inElems),
                             (uint16_t)repeat_per_norm);
                inCurr = 1 - inCurr;
            }
            SetFlag<HardEvent::V_MTE2>(EVENT_ID1);

            PipeBarrier<PIPE_V>();

            if (weight || bias) {
                for (uint32_t norm_idx = 1; norm_idx < cnt_per_token; norm_idx++) {
                    if (weight) {
                        DataCopy(UbView(weight_calc, calcElems)[norm_idx * norm_dim],
                                 UbView(weight_calc, calcElems),
                                 DataCopyParams(1, (uint16_t)len_burst_float_per_norm, 0, 0));
                    }
                    if (bias) {
                        DataCopy(UbView(bias_calc, calcElems)[norm_idx * norm_dim],
                                 UbView(bias_calc, calcElems),
                                 DataCopyParams(1, (uint16_t)len_burst_float_per_norm, 0, 0));
                    }
                    if (norm_idx == cnt_per_token - 1) {
                        PipeBarrier<PIPE_V>();
                    }
                }
            }
        }
    } else {
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    }

    bool need_cache = (block_size != 0) && (kcache != nullptr) && (slot_mapping != nullptr);
    if (need_cache) {
        assert(useNorm);
    }

    if (nextCoreOffset) {
        *nextCoreOffset = (coreOffset + token_num) % block_num;
    }
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
    int first = (int)((block_idx + block_num - coreOffset) % block_num);
    for (uint32_t loop = first; loop < token_num; loop += (uint32_t)block_num) {
        uint32_t block = 0, block_offset = 0;
        if (need_cache) {
            uint32_t slot_idx = (uint32_t)slotMappingGm[loop];
            block = slot_idx / block_size;
            block_offset = slot_idx % block_size;
            SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        }

        uint32_t in_offset = in_start_offset + loop * in_step;
        uint32_t out_offset = out_start_offset + loop * out_step;

        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0 + inCurr);
        DataCopy(UbView(in[inCurr], inElems), GmView(inGm + in_offset), copy_count);

        SetFlag<HardEvent::MTE2_V>(EVENT_ID0 + inCurr);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0 + inCurr);

#if defined(__DAV_C310_VEC__)
        if (normVFPath) {
            // Stage 1: widen+square+scale+pair-add -> packed per-row partials in
            // calc1 (one 64-lane fp32 row per 128-wide input row).
            asc_vf_call<NormSumSqVF<Dtype>>(in[inCurr], calc1, inv_n, (uint16_t)cnt_per_token);
            PipeBarrier<PIPE_V>();
            set_vector_mask((uint64_t)-1, (uint64_t)-1);
            // Per-row cross-lane sum stays on membase WholeReduceSum (the
            // bit-order contract with the reduce_sum == 128 branch).
            LocalTensor<float> packedL(TPosition::VECCALC,
                                       (uint32_t)reinterpret_cast<uint64_t>(calc1),
                                       cnt_per_token * 64);
            for (uint32_t norm_idx = 0; norm_idx < cnt_per_token; norm_idx++) {
                LocalTensor<float> rowL = packedL[norm_idx * 64];
                WholeReduceSum<float, false>(rowL, rowL, fullMask, 1, 1, 1, 8);
            }
            PipeBarrier<PIPE_V>();
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0 + outCurr);
            NormRmsPackCall<Dtype>(in[inCurr], calc1, outFp32 ? out_float[outCurr] : nullptr,
                                   outFp32 ? nullptr : out[outCurr], weightBf, biasBf, norm_eps,
                                   (uint16_t)cnt_per_token, outFp32, bias != nullptr);
            set_vector_mask((uint64_t)-1, (uint64_t)-1);
            // The in[] slot frees only after stage 2's last read of x.
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + inCurr);
            inCurr = 1 - inCurr;
        } else
#endif
        {
            // fp32 input is already the calc dtype: stage it with a plain copy
            // (ConvertInput emits nothing for float — calc0 would stay stale); in
            // and calc0 are 32B-rounded to the same length, so one burst suffices.
            if constexpr (std::is_same_v<Dtype, float>) {
                DataCopy(UbView(calc0, calcElems), UbView(in[inCurr], inElems),
                         DataCopyParams(1, (uint16_t)len_burst, 0, 0));
            } else {
                ConvertInput(UbView(calc0, calcElems), UbView(in[inCurr], inElems),
                             (uint16_t)repeat);
            }
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + inCurr);
            inCurr = 1 - inCurr;

            if (addInOut) {
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0 + inCurr);
                DataCopy(UbView(in[inCurr], inElems), GmView(addInOutGm + in_offset), copy_count);

                SetFlag<HardEvent::MTE2_V>(EVENT_ID0 + inCurr);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0 + inCurr);

                ConvertInput(UbView(calc1, calcElems), UbView(in[inCurr], inElems),
                             (uint16_t)repeat);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + inCurr);
                inCurr = 1 - inCurr;
                Add<float, false>(UbView(calc0, calcElems), UbView(calc1, calcElems),
                                  UbView(calc0, calcElems), fullMask, (uint8_t)repeat,
                                  BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                PipeBarrier<PIPE_V>();
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0 + outCurr);
                ConvertOutput(UbView(out[outCurr], outElems), UbView(calc0, calcElems),
                              (uint16_t)repeat);

                PipeBarrier<PIPE_V>();

                SetFlag<HardEvent::V_MTE3>(EVENT_ID0 + outCurr);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0 + outCurr);

                DataCopy(GmView(addInOutGm + in_offset), UbView(out[outCurr], outElems),
                         copy_count);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0 + outCurr);
                outCurr = 1 - outCurr;
            }

            // Compute (x - mean) if LayerNorm
            if (normKind == NormKind::Layer) {
                // x / n
                Muls<float, false>(UbView(calc1, calcElems), UbView(calc0, calcElems), inv_n,
                                   fullMask, (uint8_t)repeat, UnaryRepeatParams(1, 1, 8, 8));
                PipeBarrier<PIPE_V>();

                // mean = sum(x / n)
                reduce_sum(calc1, cnt_per_token, norm_dim);
                PipeBarrier<PIPE_V>();

                SetFlag<HardEvent::V_S>(EVENT_ID0);
                WaitFlag<HardEvent::V_S>(EVENT_ID0);

                // duplicate item
                duplicate_item(calc1, cnt_per_token, repeat_per_norm, norm_dim);
                PipeBarrier<PIPE_V>();

                // x - mean
                Sub<float, false>(UbView(calc0, calcElems), UbView(calc0, calcElems),
                                  UbView(calc1, calcElems), fullMask, (uint8_t)repeat,
                                  BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                PipeBarrier<PIPE_V>();
            }

            if (variance) {
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0 + inCurr);
                // 4-byte scalar load: the float binding selects the b32
                // byte-granular primitive.
                DataCopyPad(UbView(in_variance_float[inCurr], inVarElems),
                            GmView(varianceGm + loop), DataCopyExtParams(1, sizeof(float), 0, 0, 0),
                            DataCopyPadExtParams<float>());
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0 + inCurr);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0 + inCurr);
                // count = one 64-lane fp32 vector.
                Muls<float, false>(UbView(calc1, calcElems),
                                   UbView(in_variance_float[inCurr], inVarElems), divTpSize,
                                   fullMask, (uint8_t)1, UnaryRepeatParams(1, 1, 8, 8));
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + inCurr);
            } else {
                // x ^ 2
                Mul<float, false>(UbView(calc1, calcElems), UbView(calc0, calcElems),
                                  UbView(calc0, calcElems), fullMask, (uint8_t)repeat,
                                  BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                PipeBarrier<PIPE_V>();

                if (normKind != NormKind::L2) {
                    // x ^ 2 / n
                    Muls<float, false>(UbView(calc1, calcElems), UbView(calc1, calcElems), inv_n,
                                       fullMask, (uint8_t)repeat, UnaryRepeatParams(1, 1, 8, 8));
                    PipeBarrier<PIPE_V>();
                }

                // sum(x ^ 2)
                reduce_sum(calc1, cnt_per_token, norm_dim);
                PipeBarrier<PIPE_V>();
            }

            if (useNorm) {
                // Level-0 bit-mask calls (mask[0]=lo=0x1, mask[1]=hi=0): lane 0 of
                // every norm segment only. The lane-0 window is pinned once for the
                // Adds/Sqrt pair; the set_vector_mask below restores the full ambient
                // mask for the isSetMask=false chain that follows, so the kernel
                // exits with the mask in (norm, full) state.
                uint64_t lane0Mask[2] = {0x1, 0x0};
                set_vector_mask(lane0Mask[1], lane0Mask[0]);
                // Cross-repeat rep stride and repeatTimes are uint8 fields: keep the repeat
                // form while both fit, per-row addressing at nd >= 2041 or cnt >= 256 (issue #76).
                if (repeat_stride <= 255 && cnt_per_token <= 255) {
                    // sum(x ^ 2) + eps
                    Adds<float, false>(
                        UbView(calc1, calcElems), UbView(calc1, calcElems), norm_eps, lane0Mask,
                        (uint8_t)cnt_per_token,
                        UnaryRepeatParams(1, 1, (uint8_t)repeat_stride, (uint8_t)repeat_stride));
                    PipeBarrier<PIPE_V>();

                    // sqrt(sum(x ^ 2) + eps)
                    Sqrt<float, false>(
                        UbView(calc1, calcElems), UbView(calc1, calcElems), lane0Mask,
                        (uint8_t)cnt_per_token,
                        UnaryRepeatParams(1, 1, (uint8_t)repeat_stride, (uint8_t)repeat_stride));
                } else {
                    for (uint32_t norm_idx = 0; norm_idx < cnt_per_token; norm_idx++) {
                        // sum(x ^ 2) + eps
                        Adds<float, false>(UbView(calc1, calcElems)[norm_idx * norm_dim],
                                           UbView(calc1, calcElems)[norm_idx * norm_dim], norm_eps,
                                           lane0Mask, 1, UnaryRepeatParams(1, 1, 8, 8));
                    }
                    PipeBarrier<PIPE_V>();

                    for (uint32_t norm_idx = 0; norm_idx < cnt_per_token; norm_idx++) {
                        // sqrt(sum(x ^ 2) + eps)
                        Sqrt<float, false>(UbView(calc1, calcElems)[norm_idx * norm_dim],
                                           UbView(calc1, calcElems)[norm_idx * norm_dim], lane0Mask,
                                           1, UnaryRepeatParams(1, 1, 8, 8));
                    }
                }
                PipeBarrier<PIPE_V>();
                // Restore the full ambient mask for the isSetMask=false chain below;
                // duplicate_item reads the register.
                set_vector_mask((uint64_t)-1, (uint64_t)-1);

                SetFlag<HardEvent::V_S>(EVENT_ID0);
                WaitFlag<HardEvent::V_S>(EVENT_ID0);

                // duplicate item
                duplicate_item(calc1, cnt_per_token, repeat_per_norm, norm_dim);
                PipeBarrier<PIPE_V>();

                // x / sqrt(sum(x ^ 2) + eps)
                Div<float, false>(UbView(calc1, calcElems), UbView(calc0, calcElems),
                                  UbView(calc1, calcElems), fullMask, (uint8_t)repeat,
                                  BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                PipeBarrier<PIPE_V>();

                // x / sqrt(sum(x ^ 2) + eps) * weight
                if (weight) {
                    Mul<float, false>(UbView(calc1, calcElems), UbView(weight_calc, calcElems),
                                      UbView(calc1, calcElems), fullMask, (uint8_t)repeat,
                                      BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                    PipeBarrier<PIPE_V>();
                }

                // x / sqrt(sum(x ^ 2) + eps) * weight + bias
                if (bias) {
                    Add<float, false>(UbView(calc1, calcElems), UbView(bias_calc, calcElems),
                                      UbView(calc1, calcElems), fullMask, (uint8_t)repeat,
                                      BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                    PipeBarrier<PIPE_V>();
                }

                // cast data type
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0 + outCurr);
                if (outFp32) {
                    // FP32 output contains every head/group, not only the first norm segment.
                    DataCopy(UbView(out_float[outCurr], outFloatElems), UbView(calc1, calcElems),
                             DataCopyParams(1, (uint16_t)len_burst_float, 0, 0));
                } else if constexpr (std::is_same_v<Dtype, float>) {
                    // fp32 output needs no downcast: stage calc1 into the out buffer
                    // (ConvertOutput emits nothing for float — out would stay stale and
                    // the GM store would write UB residue); both are 32B-rounded alike.
                    DataCopy(UbView(out[outCurr], outElems), UbView(calc1, calcElems),
                             DataCopyParams(1, (uint16_t)len_burst, 0, 0));
                } else {
                    ConvertOutput(UbView(out[outCurr], outElems), UbView(calc1, calcElems),
                                  (uint16_t)repeat);
                }
                PipeBarrier<PIPE_V>();
            } else {
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0 + outCurr);
                DataCopy(UbView(out_float[outCurr], outFloatElems), UbView(calc1, calcElems),
                         DataCopyParams(1, (uint16_t)len_burst_float_per_norm, 0, 0));
                PipeBarrier<PIPE_V>();
            }
        }

        SetFlag<HardEvent::V_MTE3>(EVENT_ID0 + outCurr);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0 + outCurr);

        if (useNorm && !outFp32) {
            if (output) {
                DataCopy(GmView(outGm + out_offset), UbView(out[outCurr], outElems), copy_count);
            }
            if (need_cache) {
                const uint64_t kcacheOff =
                    (uint64_t)block * MAX(kcacheStride, block_size * total_dim) +
                    (uint64_t)block_offset * total_dim;
                DataCopy(GmView(kcacheGm + kcacheOff), UbView(out[outCurr], outElems), copy_count);
            }
        } else if (useNorm && outFp32) {
            if (output) {
                // byte-granular store (b32 primitive)
                DataCopyPad(GmView(outFpGm + out_offset), UbView(out_float[outCurr], outFloatElems),
                            DataCopyExtParams(1, total_dim * sizeof(float), 0, 0, 0));
            }
        } else {
            if (output) {
                DataCopyPad(GmView(outFpGm + out_offset), UbView(out_float[outCurr], outFloatElems),
                            DataCopyExtParams(1, sizeof(float), 0, 0, 0));
            }
        }
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0 + outCurr);
        outCurr = 1 - outCurr;
    }
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    PipeBarrier<PIPE_ALL>();
}

#define NORM_FUNC_DEFINE(dtype)                                                                   \
    extern "C" __global__ __aicore__ void norm_##dtype(                                           \
        GM_ADDR input, GM_ADDR addInOut, GM_ADDR weight, GM_ADDR bias, GM_ADDR out,               \
        uint32_t token_num, uint32_t norm_dim, float norm_eps, int kind, uint32_t cnt_per_token,  \
        uint32_t in_step, uint32_t out_step, uint32_t in_start_offset, uint32_t out_start_offset, \
        bool useNorm, GM_ADDR variance, uint32_t tpSize, bool outFp32)                            \
    {                                                                                             \
        norm<dtype>(input, addInOut, weight, bias, out, token_num, norm_dim, norm_eps, kind,      \
                    cnt_per_token, in_step, out_step, in_start_offset, out_start_offset, useNorm, \
                    variance, tpSize, nullptr, nullptr, 0, 0, 0, nullptr, outFp32);               \
    }
#else
#define NORM_FUNC_DEFINE(dtype)                                                                   \
    extern "C" __global__ __aicore__ void norm_##dtype(                                           \
        GM_ADDR input, GM_ADDR addInOut, GM_ADDR weight, GM_ADDR bias, GM_ADDR out,               \
        uint32_t token_num, uint32_t norm_dim, float norm_eps, int kind, uint32_t cnt_per_token,  \
        uint32_t in_step, uint32_t out_step, uint32_t in_start_offset, uint32_t out_start_offset, \
        bool useNorm, GM_ADDR variance, uint32_t tpSize, bool outFp32)                            \
    {                                                                                             \
    }
#endif
