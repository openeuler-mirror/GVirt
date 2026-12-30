/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 *
 * GLM-5.3-Flash head mean-collapse (weight-free): the MHC stream leaves a
 * [m, hcMult*hidden] residual (hcMult blocks of `hidden` concatenated by
 * ConcatCol/ForwardHcPre); GLM-5.3 has no hc_head parameter, so the head is a
 * plain mean over the hcMult streams, y[m, j] = (1/hcMult) * Σ_h x[m, h*hidden
 * + j] — the unweighted counterpart of hc_pre. Accumulation is fp32 (matching
 * PyTorch's bf16 .mean() upcast); 1/hcMult folds into the Axpy accumulator
 * (dst = dst + src*scalar) so no separate Muls pass. invHcMult is host-computed
 * (CCE forbids uint->float cast inside aicore).
 *
 * Synchronization: single (non-ping-pong) in/out UB buffers with self-contained
 * per-iteration set/wait pairs — hang-free for any m >= 1 (ping-pong tail
 * drains would deadlock on small warmup batches). Each set is consumed by a
 * wait in the same iteration, so no flag carries over and no tail drain.
 *
 * Layouts: xResid [m, hcMult*hidden] (Dtype, stream h at offset h*hidden);
 * yOut [m, hidden] (Dtype). Registered dtypes: bfloat16_t, float16_t (fp32
 * hidden state unsupported — ConvertInput/ConvertOutput have no float
 * specialization).
 */
#pragma once
#include "kernel_macro.h"
#include "kernel_operator.h"

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)

#if defined(__DAV_C310_VEC__)
// dav_c310 VF companion: widen -> Axpy accumulate -> narrow, one register-resident pass per
// 64-lane window, bit-identical to membase (h = 0..hcMult-1; hidden % 64 == 0 host-checked).
static constexpr Reg::CastTrait HCM_VF_WIDEN = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
static constexpr Reg::CastTrait HCM_VF_NARROW = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                                 Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
template <typename Dtype>
__simd_vf__ inline void HcMeanCollapseVF(__ubuf__ Dtype *srcAddr, __ubuf__ Dtype *dstAddr,
                                         float invHcMult, uint32_t hcMult, uint16_t repeatTimes)
{
    constexpr uint32_t fRep = VECTOR_MAX_BYTESIZE / sizeof(float);
    Reg::RegTensor<float> accReg;
    Reg::RegTensor<float> calcReg;
    Reg::RegTensor<Dtype> srcReg;
    Reg::RegTensor<Dtype> dstReg;
    Reg::MaskReg maskAll = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    for (uint16_t j = 0; j < repeatTimes; ++j) {
        __ubuf__ Dtype *dst = dstAddr + j * fRep;
        Reg::Duplicate(accReg, 0.0f);
        for (uint32_t h = 0; h < hcMult; ++h) {
            __ubuf__ Dtype *src = srcAddr + (h * (uint32_t)repeatTimes + j) * fRep;
            Reg::LoadAlign<Dtype, Reg::LoadDist::DIST_UNPACK_B16>(srcReg, src);
            Reg::Cast<float, Dtype, HCM_VF_WIDEN>(calcReg, srcReg, maskAll);
            Reg::Axpy<float>(accReg, calcReg, invHcMult, maskAll);
        }
        Reg::Cast<Dtype, float, HCM_VF_NARROW>(dstReg, accReg, maskAll);
        Reg::StoreAlign<Dtype, Reg::StoreDist::DIST_PACK_B32>(dst, dstReg, maskAll);
    }
}
#endif  // __DAV_C310_VEC__

template <typename Dtype>
__aicore__ inline void hc_mean_collapse(__gm__ Dtype *xResid, __gm__ Dtype *yOut, uint32_t m,
                                        uint32_t hcMult, uint32_t hidden, float invHcMult)
{
    SetAtomicNone();
    set_mask_norm();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);

    constexpr int calcPad = VECTOR_MAX_BYTESIZE / sizeof(float);  // fp32 elems per full vector

    const uint64_t residDtypeLen = ROUND_UP(hcMult * hidden * sizeof(Dtype), UB_BUF_ALIGN_SIZE);
    const uint64_t yDtypeLen = ROUND_UP(hidden * sizeof(Dtype), UB_BUF_ALIGN_SIZE);
#if defined(__DAV_C220_VEC__)
    const uint64_t residFp32Len = ROUND_UP(hcMult * hidden * sizeof(float), UB_BUF_ALIGN_SIZE);
    const uint64_t mergeFp32Len = ROUND_UP(hidden * sizeof(float), UB_BUF_ALIGN_SIZE);
#endif

    // UB layout: 0-based byte offsets, segment sizes rounded to 32B; segments
    // stay raw __ubuf__ pointers with UbView bindings at each use site so the
    // tensor position stays compile-time (GM operands keep their __gm__
    // parameter pointers with GmView addressing); sub-windows use operator[].
    const uint32_t residElems = (uint32_t)(residDtypeLen / sizeof(Dtype));
    const uint32_t yElems = (uint32_t)(yDtypeLen / sizeof(Dtype));
#if defined(__DAV_C220_VEC__)
    const uint32_t residF32Elems = (uint32_t)(residFp32Len / sizeof(float));
    const uint32_t mergeF32Elems = (uint32_t)(mergeFp32Len / sizeof(float));
#endif
    uint64_t off = 0;
    __ubuf__ Dtype *inDtype = reinterpret_cast<__ubuf__ Dtype *>(off);
    off += residDtypeLen;
    __ubuf__ Dtype *outDtype = reinterpret_cast<__ubuf__ Dtype *>(off);
    off += yDtypeLen;
#if defined(__DAV_C220_VEC__)
    __ubuf__ float *xFp32 = reinterpret_cast<__ubuf__ float *>(off);  // [hcMult, hidden] as fp32
    off += residFp32Len;
    __ubuf__ float *yCalc = reinterpret_cast<__ubuf__ float *>(off);  // accumulator Σ_h x[h]
    off += mergeFp32Len;
#endif
    assert(off <= UB_SIZE);

    const int vecRep = DIV_ROUND_UP(hidden, calcPad);  // vector repeats over hidden (fp32)
#if defined(__DAV_C220_VEC__)
    const int totalRep = hcMult * vecRep;  // fp32 repeats over [hcMult, hidden]
#endif
    const uint32_t dBytes = hidden * sizeof(Dtype);

    for (uint32_t process = block_idx; process < m; process += block_num) {
        const uint64_t xBase = (uint64_t)process * hcMult * hidden;  // row's stream 0 offset
        const uint64_t yRow = (uint64_t)process * hidden;

        // MTE2: load all hcMult input rows into inDtype.
        for (uint32_t h = 0; h < hcMult; h++) {
            CopyGmToUbufAligned(UbView(inDtype, residElems)[h * hidden],
                                GmView(xResid + xBase + h * hidden), dBytes);
        }
        PipeBarrier<PIPE_MTE2>();
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

#if defined(__DAV_C220_VEC__)
        // V: convert Dtype -> fp32 (hcMult*hidden elements, chunked over vector repeats:
        // the conversion repeat count is 8-bit). Host guarantees hidden % 64 == 0, so the
        // repeat envelope equals the exact count.
        for (int chunk = 0; chunk < totalRep; chunk += VECTOR_MAX_REPEAT) {
            const int rep =
                (totalRep - chunk) < VECTOR_MAX_REPEAT ? (totalRep - chunk) : VECTOR_MAX_REPEAT;
            ConvertInput(UbView(xFp32, residF32Elems)[chunk * calcPad],
                         UbView(inDtype, residElems)[chunk * calcPad], (uint16_t)rep);
        }
        PipeBarrier<PIPE_V>();

        // V: yCalc = Σ_h invHcMult * xFp32[h] == mean over hcMult streams.
        // Level-0 under the ambient full window: count = vecRep x 64-lane
        // envelope (hidden % 64 == 0, so it is exact).
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        Duplicate<float, false>(UbView(yCalc, mergeF32Elems), 0.0f, fullMask, (uint8_t)vecRep,
                                (uint16_t)1, (uint8_t)8);
        PipeBarrier<PIPE_V>();
        for (uint32_t h = 0; h < hcMult; h++) {
            Axpy<float, float, false>(UbView(yCalc, mergeF32Elems),
                                      UbView(xFp32, residF32Elems)[h * hidden], invHcMult, fullMask,
                                      (uint8_t)vecRep, UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();
        }

        // V: fp32 -> Dtype. ConvertOutput dispatches the round mode per dtype
        // (fp16: CAST_NONE, bf16: CAST_RINT) — both round-to-nearest-even;
        // dav_c220 implements CAST_NONE only for f32->f16.
        ConvertOutput(UbView(outDtype, yElems), UbView(yCalc, mergeF32Elems), (uint16_t)vecRep);
        PipeBarrier<PIPE_V>();
#endif  // __DAV_C220_VEC__
#if defined(__DAV_C310_VEC__)
        // Single-pass register-resident mean (see HcMeanCollapseVF); the V_MTE3
        // pair below orders the copy-out, so no extra barrier is needed here.
        asc_vf_call<HcMeanCollapseVF<Dtype>>(inDtype, outDtype, invHcMult, hcMult,
                                             (uint16_t)vecRep);
#endif
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

        // MTE3: store output row.
        CopyUbufToGmAligned(GmView(yOut + yRow), UbView(outDtype, yElems), dBytes);
        PipeBarrier<PIPE_MTE3>();

        // Inter-iter handoffs: the next iteration's inDtype load (MTE2) and
        // outDtype write (V) both wait for this iteration's MTE3 store; the
        // set+wait is in the same iteration (self-draining).
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }
}

#define HC_MEAN_COLLAPSE_FUNC_DEFINE(dtype)                                               \
    extern "C" __global__ __aicore__ void hc_mean_collapse_##dtype(                       \
        GM_ADDR xResid, GM_ADDR yOut, uint32_t m, uint32_t hcMult, uint32_t hidden,       \
        float invHcMult)                                                                  \
    {                                                                                     \
        hc_mean_collapse((__gm__ dtype *)xResid, (__gm__ dtype *)yOut, m, hcMult, hidden, \
                         invHcMult);                                                      \
    }
#else
#define HC_MEAN_COLLAPSE_FUNC_DEFINE(dtype)                                         \
    extern "C" __global__ __aicore__ void hc_mean_collapse_##dtype(                 \
        GM_ADDR xResid, GM_ADDR yOut, uint32_t m, uint32_t hcMult, uint32_t hidden, \
        float invHcMult)                                                            \
    {                                                                               \
        (void)xResid;                                                               \
        (void)yOut;                                                                 \
        (void)m;                                                                    \
        (void)hcMult;                                                               \
        (void)hidden;                                                               \
        (void)invHcMult;                                                            \
    }
#endif
