/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 */
#pragma once
#include "kernel_operator.h"
#include "kernel_macro.h"

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
// hc_post: post-attn/FFN merge (restores the H axis hc_pre collapsed).
//   x [m, D] bf16, residual [m, H, D] bf16, y [m, H, D] bf16
//   post [m, H] fp32, comb [m, H*H] fp32 (comb[h*H+k]: h=source, k=output)
//   y[k,d] = post[k]*x[d] + sum_h comb[h,k]*residual[h,d]
// term2 (K=H GEMM) runs as pure-Vector Axpy accumulation. One kernel fuses term1 (Muls)
// + term2 + bf16<->fp32 cast (fp32 compute). in-place (residual==y): read all H source
// streams before writing any output. Tiling: m across cores, D in dTile chunks, ping-pong.
template <typename Dtype>
__aicore__ void hc_post(__gm__ Dtype *x, __gm__ float *post, __gm__ float *comb,
                        __gm__ Dtype *residual, __gm__ Dtype *y, uint32_t m, uint32_t hcMult,
                        uint32_t hidden)
{
    SetAtomicNone();
    set_mask_norm();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);

    // dTile<=2048: dual slot + residualFp32[H*dTile] (the big one) fits 192KB UB.
    const uint32_t dTile = hidden < 2048 ? hidden : 2048;

    const uint32_t postBytes = hcMult * sizeof(float);
    const uint32_t combBytes = hcMult * hcMult * sizeof(float);
    const uint64_t postLen = ROUND_UP(postBytes, UB_BUF_ALIGN_SIZE);
    const uint64_t combLen = ROUND_UP(combBytes, UB_BUF_ALIGN_SIZE);
    const uint64_t fp32Len = ROUND_UP(dTile * sizeof(float), UB_BUF_ALIGN_SIZE);
    const uint64_t dtypeLen = ROUND_UP(dTile * sizeof(Dtype), UB_BUF_ALIGN_SIZE);
    const uint64_t residualFp32Len = ROUND_UP(hcMult * dTile * sizeof(float), UB_BUF_ALIGN_SIZE);
    const uint64_t residualDtypeLen = ROUND_UP(hcMult * dTile * sizeof(Dtype), UB_BUF_ALIGN_SIZE);

    // GM operands stay raw __gm__ pointers (the function parameters); row addressing
    // goes through GmView(ptr + offset) at each use site. The UB layout keeps the legacy
    // 0-based byte-offset plan with raw __ubuf__ pointers; the ping-pong pairs aggregate
    // into two-element pointer arrays and views are bound at each use site via UbView
    // (kernel_macro.h) so the tensor position stays compile-time.
    const uint32_t postElems = (uint32_t)(postLen / sizeof(float));
    const uint32_t combElems = (uint32_t)(combLen / sizeof(float));
    const uint32_t fp32Elems = (uint32_t)(fp32Len / sizeof(float));
    const uint32_t dtypeElems = (uint32_t)(dtypeLen / sizeof(Dtype));
    const uint32_t residFp32Elems = (uint32_t)(residualFp32Len / sizeof(float));
    const uint32_t residDtypeElems = (uint32_t)(residualDtypeLen / sizeof(Dtype));
    uint64_t off = 0;
    __ubuf__ float *postU = reinterpret_cast<__ubuf__ float *>(off);
    off += postLen;
    __ubuf__ float *combU = reinterpret_cast<__ubuf__ float *>(off);
    off += combLen;

    __ubuf__ float *residualFp32 = reinterpret_cast<__ubuf__ float *>(off);
    off += residualFp32Len;
    __ubuf__ float *xFp32 = reinterpret_cast<__ubuf__ float *>(off);
    off += fp32Len;
    __ubuf__ float *outFp32 = reinterpret_cast<__ubuf__ float *>(off);
    off += fp32Len;

    // IO slot 0
    __ubuf__ Dtype *inXDtype_0 = reinterpret_cast<__ubuf__ Dtype *>(off);
    off += dtypeLen;
    __ubuf__ Dtype *inResidDtype_0 = reinterpret_cast<__ubuf__ Dtype *>(off);
    off += residualDtypeLen;
    __ubuf__ Dtype *outDtype_0 = reinterpret_cast<__ubuf__ Dtype *>(off);
    off += dtypeLen;
    // IO slot 1
    __ubuf__ Dtype *inXDtype_1 = reinterpret_cast<__ubuf__ Dtype *>(off);
    off += dtypeLen;
    __ubuf__ Dtype *inResidDtype_1 = reinterpret_cast<__ubuf__ Dtype *>(off);
    off += residualDtypeLen;
    __ubuf__ Dtype *outDtype_1 = reinterpret_cast<__ubuf__ Dtype *>(off);
    off += dtypeLen;

    __ubuf__ Dtype *inXDtypeArr[2] = {inXDtype_0, inXDtype_1};
    __ubuf__ Dtype *inResidDtypeArr[2] = {inResidDtype_0, inResidDtype_1};
    __ubuf__ Dtype *outDtypeArr[2] = {outDtype_0, outDtype_1};
    assert(off <= UB_SIZE);

    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
    int curr = 0;
    for (uint32_t tok = block_idx; tok < m; tok += uint32_t(block_num)) {
        // Load per-token scalar tables post[H]/comb[H*H].
        CopyGmToUbufAligned(UbView(postU, postElems), GmView(post + (uint64_t)tok * hcMult),
                            postBytes);
        CopyGmToUbufAligned(UbView(combU, combElems),
                            GmView(comb + (uint64_t)tok * hcMult * hcMult), combBytes);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID5);

        // D-tile loop: split hidden, pipeline one dTile per tile.
        for (uint32_t d = 0; d < hidden; d += dTile) {
            const uint32_t dLeft = hidden - d;
            const uint32_t dCur = dLeft < dTile ? dLeft : dTile;
            const uint32_t dBytes = dCur * sizeof(Dtype);

            // IN: MTE2 loads x + H residual -> V casts to fp32. (cross-tile guard: wait V read
            // done)
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);
            CopyGmToUbufAligned(UbView(inXDtypeArr[curr], dtypeElems),
                                GmView(x + (uint64_t)tok * hidden + d), dBytes);
            for (uint32_t h = 0; h < hcMult; h++) {
                CopyGmToUbufAligned(
                    UbView(inResidDtypeArr[curr], residDtypeElems)[h * dTile],
                    GmView(residual + (uint64_t)tok * hcMult * hidden + h * hidden + d), dBytes);
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);
            // One unconditional up-cast (upcasts are lossless, CAST_NONE means no rounding;
            // the dtype pair is carried by the tensor types). Counts stay exact dCur —
            // narrower than ConvertInput's repeat envelope; GM stores below are byte-exact,
            // so tail lanes never leave UB. The exact count is a layout constraint, not a
            // style choice: the UB plan rounds each buffer to 32B only, so a 64-lane repeat
            // envelope would run past the residualFp32 tail row into xFp32's head (Muls
            // then reads the polluted lanes) for hidden < 2048 with hidden % 64 != 0;
            // the Muls/Axpy envelopes would likewise spill into the ping-pong neighbor
            // slots. Do not convert this file to Level-0 false forms (device-verified).
            Cast(UbView(xFp32, fp32Elems), UbView(inXDtypeArr[curr], dtypeElems),
                 RoundMode::CAST_NONE, dCur);
            for (uint32_t h = 0; h < hcMult; h++) {
                Cast(UbView(residualFp32, residFp32Elems)[h * dTile],
                     UbView(inResidDtypeArr[curr], residDtypeElems)[h * dTile],
                     RoundMode::CAST_NONE, dCur);
            }
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);

            // CALC: per output stream k: term1 (Muls) + term2 (H x Axpy) -> V writes outDtype
            // -> MTE3 stores GM
            if (d == 0) {
                WaitFlag<HardEvent::MTE2_S>(EVENT_ID5);
            }
            for (uint32_t k = 0; k < hcMult; k++) {
                // Raw UB deref: GetValue's __inout_pipe__(S) adds implicit per-read
                // pipe handling; the MTE2_S fence above (d == 0 tile) orders the
                // table loads, and the tables stay resident for the token.
                float postK = postU[k];
                Muls(UbView(outFp32, fp32Elems), UbView(xFp32, fp32Elems), postK, (int32_t)dCur);
                PipeBarrier<PIPE_V>();
                for (uint32_t h = 0; h < hcMult; h++) {
                    // Raw UB deref: same GetValue holdback as postK above.
                    float combHK = combU[h * hcMult + k];
                    Axpy(UbView(outFp32, fp32Elems),
                         UbView(residualFp32, residFp32Elems)[h * dTile], combHK, (int32_t)dCur);
                    PipeBarrier<PIPE_V>();
                }

                WaitFlag<HardEvent::MTE3_V>(EVENT_ID2 + curr);
                // Down-cast round mode dispatched per dtype (fp16: CAST_NONE, bf16: CAST_RINT)
                // — numerically the same round-to-nearest-even, split only because dav_c220
                // implements CAST_NONE for f32->f16 but not f32->bf16. Counts stay exact dCur,
                // narrower than ConvertOutput's repeat envelope (byte-exact GM stores; the
                // 32B-only UB layout cannot absorb a 64-lane envelope here).
                constexpr RoundMode kRound =
                    std::is_same_v<Dtype, float16_t> ? RoundMode::CAST_NONE : RoundMode::CAST_RINT;
                Cast(UbView(outDtypeArr[curr], dtypeElems), UbView(outFp32, fp32Elems), kRound,
                     dCur);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE3>(EVENT_ID2 + curr);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID2 + curr);
                CopyUbufToGmAligned(GmView(y + (uint64_t)tok * hcMult * hidden + k * hidden + d),
                                    UbView(outDtypeArr[curr], dtypeElems), dBytes);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID2 + curr);
            }
            curr = 1 - curr;
        }
    }
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
}

#define HC_POST_FUNC_DEFINE(dtype)                                                                 \
    extern "C" __global__ __aicore__ void hc_post_##dtype(GM_ADDR x, GM_ADDR post, GM_ADDR comb,   \
                                                          GM_ADDR residual, GM_ADDR y, uint32_t m, \
                                                          uint32_t hcMult, uint32_t hidden)        \
    {                                                                                              \
        hc_post((__gm__ dtype *)x, (__gm__ float *)post, (__gm__ float *)comb,                     \
                (__gm__ dtype *)residual, (__gm__ dtype *)y, m, hcMult, hidden);                   \
    }
#else
#define HC_POST_FUNC_DEFINE(dtype)                                                                 \
    extern "C" __global__ __aicore__ void hc_post_##dtype(GM_ADDR x, GM_ADDR post, GM_ADDR comb,   \
                                                          GM_ADDR residual, GM_ADDR y, uint32_t m, \
                                                          uint32_t hcMult, uint32_t hidden)        \
    {                                                                                              \
    }
#endif
