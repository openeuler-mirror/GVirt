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

    // GM tensors: one SetGlobalBuffer per operand, row addressing via gm[elemOffset] views.
    GlobalTensor<Dtype> xGm;
    GlobalTensor<float> postGm;
    GlobalTensor<float> combGm;
    GlobalTensor<Dtype> residualGm;
    GlobalTensor<Dtype> yGm;
    xGm.SetGlobalBuffer(x);
    postGm.SetGlobalBuffer(post);
    combGm.SetGlobalBuffer(comb);
    residualGm.SetGlobalBuffer(residual);
    yGm.SetGlobalBuffer(y);

    // UB layout byte-identical to the legacy __ubuf__ pointer plan (raw 0-based offsets).
    // LocalTensors bind those offsets via the official (TPosition, addr, size) ctor, which
    // fills address_.bufferAddr/logicPos/dataLen without a TPipe; the ping-pong arrays carry
    // release-copy-constructed elements (same slot addresses as the legacy pointer arrays).
    uint64_t off = 0;
    LocalTensor<float> postU(TPosition::VECCALC, (uint32_t)off,
                             (uint32_t)(postLen / sizeof(float)));
    off += postLen;
    LocalTensor<float> combU(TPosition::VECCALC, (uint32_t)off,
                             (uint32_t)(combLen / sizeof(float)));
    off += combLen;

    LocalTensor<float> residualFp32(TPosition::VECCALC, (uint32_t)off,
                                    (uint32_t)(residualFp32Len / sizeof(float)));
    off += residualFp32Len;
    LocalTensor<float> xFp32(TPosition::VECCALC, (uint32_t)off,
                             (uint32_t)(fp32Len / sizeof(float)));
    off += fp32Len;
    LocalTensor<float> outFp32(TPosition::VECCALC, (uint32_t)off,
                               (uint32_t)(fp32Len / sizeof(float)));
    off += fp32Len;

    // IO slot 0
    LocalTensor<Dtype> inXDtype_0(TPosition::VECCALC, (uint32_t)off,
                                  (uint32_t)(dtypeLen / sizeof(Dtype)));
    off += dtypeLen;
    LocalTensor<Dtype> inResidDtype_0(TPosition::VECCALC, (uint32_t)off,
                                      (uint32_t)(residualDtypeLen / sizeof(Dtype)));
    off += residualDtypeLen;
    LocalTensor<Dtype> outDtype_0(TPosition::VECCALC, (uint32_t)off,
                                  (uint32_t)(dtypeLen / sizeof(Dtype)));
    off += dtypeLen;
    // IO slot 1
    LocalTensor<Dtype> inXDtype_1(TPosition::VECCALC, (uint32_t)off,
                                  (uint32_t)(dtypeLen / sizeof(Dtype)));
    off += dtypeLen;
    LocalTensor<Dtype> inResidDtype_1(TPosition::VECCALC, (uint32_t)off,
                                      (uint32_t)(residualDtypeLen / sizeof(Dtype)));
    off += residualDtypeLen;
    LocalTensor<Dtype> outDtype_1(TPosition::VECCALC, (uint32_t)off,
                                  (uint32_t)(dtypeLen / sizeof(Dtype)));
    off += dtypeLen;

    LocalTensor<Dtype> inXDtypeArr[2] = {inXDtype_0, inXDtype_1};
    LocalTensor<Dtype> inResidDtypeArr[2] = {inResidDtype_0, inResidDtype_1};
    LocalTensor<Dtype> outDtypeArr[2] = {outDtype_0, outDtype_1};
    assert(off <= UB_SIZE);

    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
    int curr = 0;
    for (uint32_t tok = GetBlockIdx(); tok < m; tok += uint32_t(GetBlockNum())) {
        // Load per-token scalar tables post[H]/comb[H*H].
        CopyGmToUbufAligned(postU, postGm[tok * hcMult], postBytes);
        CopyGmToUbufAligned(combU, combGm[tok * hcMult * hcMult], combBytes);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID5);

        // D-tile loop: split hidden, pipeline one dTile per tile.
        for (uint32_t d = 0; d < hidden; d += dTile) {
            const uint32_t dLeft = hidden - d;
            const uint32_t dCur = dLeft < dTile ? dLeft : dTile;
            const uint32_t dBytes = dCur * sizeof(Dtype);

            // IN: MTE2 loads x + H residual -> V casts to fp32. (cross-tile guard: wait V read
            // done)
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);
            CopyGmToUbufAligned(inXDtypeArr[curr], xGm[tok * hidden + d], dBytes);
            for (uint32_t h = 0; h < hcMult; h++) {
                CopyGmToUbufAligned(inResidDtypeArr[curr][h * dTile],
                                    residualGm[tok * hcMult * hidden + h * hidden + d], dBytes);
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);
            // One unconditional up-cast (upcasts are lossless, CAST_NONE means no rounding;
            // the dtype pair is carried by the tensor types). Level-0 under the ambient
            // full window (Init pins it; no vector op re-programs the register): the
            // repeat is the dCur envelope (rounded up to 64 lanes; the previous exact-dCur
            // count forms left the tail lanes stale — the envelope form computes them, but
            // GM stores below stay byte-exact so the tail never leaves UB).
            const uint8_t rep = (uint8_t)DIV_ROUND_UP(dCur, VECTOR_MAX_NUM_OF_FP32);
            uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
            Cast<float, Dtype, false>(xFp32, inXDtypeArr[curr], RoundMode::CAST_NONE, fullMask, rep,
                                      UnaryRepeatParams(1, 1, 8, 4));
            for (uint32_t h = 0; h < hcMult; h++) {
                Cast<float, Dtype, false>(residualFp32[h * dTile], inResidDtypeArr[curr][h * dTile],
                                          RoundMode::CAST_NONE, fullMask, rep,
                                          UnaryRepeatParams(1, 1, 8, 4));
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
                float postK = *(reinterpret_cast<__ubuf__ float *>(postU.GetPhyAddr()) + k);
                Muls<float, false>(outFp32, xFp32, postK, fullMask, rep,
                                   UnaryRepeatParams(1, 1, 8, 8));
                PipeBarrier<PIPE_V>();
                for (uint32_t h = 0; h < hcMult; h++) {
                    float combHK =
                        *(reinterpret_cast<__ubuf__ float *>(combU.GetPhyAddr()) + h * hcMult + k);
                    Axpy<float, float, false>(outFp32, residualFp32[h * dTile], combHK, fullMask,
                                              rep, UnaryRepeatParams(1, 1, 8, 8));
                    PipeBarrier<PIPE_V>();
                }

                WaitFlag<HardEvent::MTE3_V>(EVENT_ID2 + curr);
                // Down-cast round mode dispatched per dtype (fp16: CAST_NONE, bf16: CAST_RINT)
                // — numerically the same round-to-nearest-even, split only because dav_c220
                // implements CAST_NONE for f32->f16 but not f32->bf16. Level-0 under the
                // ambient full window; the dCur envelope tail stays in UB (byte-exact GM
                // stores below).
                constexpr RoundMode kRound =
                    std::is_same_v<Dtype, float16_t> ? RoundMode::CAST_NONE : RoundMode::CAST_RINT;
                Cast<Dtype, float, false>(outDtypeArr[curr], outFp32, kRound, fullMask, rep,
                                          UnaryRepeatParams(1, 1, 4, 8));
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE3>(EVENT_ID2 + curr);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID2 + curr);
                CopyUbufToGmAligned(yGm[tok * hcMult * hidden + k * hidden + d], outDtypeArr[curr],
                                    dBytes);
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
