/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 */
#pragma once
#include "kernel_macro.h"
#include "kernel_operator.h"

// hc_pre: y[m,hidden] = Σ_h pre[h] * x[m,h,hidden]  (non-fused counterpart of hc_act's
// merge).  x bf16, pre fp32 (from GM, the hc_split_sinkhorn output), y bf16 out.
// pre is MTE2-loaded into preStage (ping-pong), ub2ub-relayed into preCalc, scalar-read
// as the Axpy coefficient.

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
template <typename Dtype>
__aicore__ inline void hc_pre(__gm__ float *pre, __gm__ Dtype *xResid, __gm__ Dtype *yOut,
                              uint32_t m, uint32_t hcMult, uint32_t hidden)
{
    SetAtomicNone();
    set_mask_norm();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);

    constexpr int calcPad = VECTOR_MAX_BYTESIZE / sizeof(float);  // fp32 elems per full vector

    const uint32_t preBytes = hcMult * sizeof(float);
    const uint64_t lenPre = ROUND_UP(preBytes, VECTOR_MAX_BYTESIZE);

    const uint64_t residDtypeLen = ROUND_UP(hcMult * hidden * sizeof(Dtype), UB_BUF_ALIGN_SIZE);
    const uint64_t yDtypeLen = ROUND_UP(hidden * sizeof(Dtype), UB_BUF_ALIGN_SIZE);
    const uint64_t rowFp32Len =
        ROUND_UP(hidden * sizeof(float), UB_BUF_ALIGN_SIZE);  // one hc row of fp32
    const uint64_t mergeFp32Len = ROUND_UP(hidden * sizeof(float), UB_BUF_ALIGN_SIZE);

    // UB layout keeps the legacy 0-based byte-offset plan (segments are 32B-aligned after
    // ROUND_UP); one LocalTensor per segment via the (TPosition, addr, size) ctor, no TPipe.
    // Ping-pong pairs (in/out, preStage, xFp32) aggregate into two-element arrays.
    uint64_t off = 0;
    LocalTensor<Dtype> inDtype0(TPosition::VECCALC, (uint32_t)off,
                                (uint32_t)(residDtypeLen / sizeof(Dtype)));
    off += residDtypeLen;
    LocalTensor<Dtype> outDtype0(TPosition::VECCALC, (uint32_t)off,
                                 (uint32_t)(yDtypeLen / sizeof(Dtype)));
    off += yDtypeLen;
    LocalTensor<Dtype> inDtype1(TPosition::VECCALC, (uint32_t)off,
                                (uint32_t)(residDtypeLen / sizeof(Dtype)));
    off += residDtypeLen;
    LocalTensor<Dtype> outDtype1(TPosition::VECCALC, (uint32_t)off,
                                 (uint32_t)(yDtypeLen / sizeof(Dtype)));
    off += yDtypeLen;
    LocalTensor<float> preStage0(TPosition::VECCALC, (uint32_t)off,
                                 (uint32_t)(lenPre / sizeof(float)));
    off += lenPre;
    LocalTensor<float> preStage1(TPosition::VECCALC, (uint32_t)off,
                                 (uint32_t)(lenPre / sizeof(float)));
    off += lenPre;
    LocalTensor<float> preStage[2] = {preStage0, preStage1};
    LocalTensor<float> preCalc(
        TPosition::VECCALC, (uint32_t)off,
        (uint32_t)(lenPre / sizeof(float)));  // ub2ub target; scalar-read by Axpy
    off += lenPre;
    // xFp32 ping-pong: two single-row [hidden] fp32 slots.
    LocalTensor<float> xFp32_0(TPosition::VECCALC, (uint32_t)off,
                               (uint32_t)(rowFp32Len / sizeof(float)));
    off += rowFp32Len;
    LocalTensor<float> xFp32_1(TPosition::VECCALC, (uint32_t)off,
                               (uint32_t)(rowFp32Len / sizeof(float)));
    off += rowFp32Len;
    LocalTensor<float> xFp32[2] = {xFp32_0, xFp32_1};
    LocalTensor<float> yCalc(
        TPosition::VECCALC, (uint32_t)off,
        (uint32_t)(mergeFp32Len / sizeof(float)));  // accumulator: Σ_h pre[h]*x
    off += mergeFp32Len;
    LocalTensor<Dtype> inDtypeArr[2] = {inDtype0, inDtype1};
    LocalTensor<Dtype> outDtypeArr[2] = {outDtype0, outDtype1};
    assert(off <= UB_SIZE);

    const int vecRep = DIV_ROUND_UP(hidden, calcPad);  // vector repeats over one hidden row
    // vecCount is the repeat envelope (vecRep full-mask repeats of 64 fp32 lanes): tail
    // lanes keep the legacy stale-UB bytes and never reach GM (stores are byte-exact).
    const uint32_t vecCount = (uint32_t)(vecRep * calcPad);
    const uint32_t dBytes = hidden * sizeof(Dtype);
    const uint32_t preBlocks = lenPre / BLOCK_SIZE;  // ub2ub burst count (b32)

    GlobalTensor<float> preGm;
    GlobalTensor<Dtype> xGm;
    GlobalTensor<Dtype> yGm;
    preGm.SetGlobalBuffer(pre);
    xGm.SetGlobalBuffer(xResid);
    yGm.SetGlobalBuffer(yOut);

    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID3);

    int curr = 0;
    for (uint32_t process = GetBlockIdx(); process < m; process += uint32_t(GetBlockNum())) {
        GlobalTensor<Dtype> xBase = xGm[(uint64_t)process * hcMult * hidden];
        GlobalTensor<Dtype> yRow = yGm[(uint64_t)process * hidden];

        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);
        CopyGmToUbufAligned(preStage[curr], preGm[process * hcMult], preBytes);
        for (uint32_t h = 0; h < hcMult; h++) {
            CopyGmToUbufAligned(inDtypeArr[curr][h * hidden], xBase[h * hidden], dBytes);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);

        DataCopy(preCalc, preStage[curr], DataCopyParams(1, (uint16_t)preBlocks, 0, 0));
        // Level-0 under the ambient full window (Init pins it; ConvertInput
        // below also reads it): count = vecRep x 64-lane envelope.
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        Duplicate<float, false>(yCalc, 0.0f, fullMask, (uint8_t)vecRep, (uint16_t)1, (uint8_t)8);
        PipeBarrier<PIPE_V>();

        // Ping-pong xFp32 so convert of row h+1 overlaps Axpy of row h within V.
        // inDtype[curr] is read every row, so it is released only after the loop.
        SetFlag<HardEvent::V_S>(EVENT_ID4);
        WaitFlag<HardEvent::V_S>(EVENT_ID4);
        int xfp = 0;
        for (uint32_t h = 0; h < hcMult; h++) {
            ConvertInput(xFp32[xfp], inDtypeArr[curr][h * hidden], (uint16_t)vecRep);
            PipeBarrier<PIPE_V>();
            // Raw UB deref: GetValue's __inout_pipe__(S) adds implicit per-read
            // pipe handling; the V_S pair above orders the ub2ub relay into
            // preCalc (V-pipe copy) before this scalar read.
            float preH = *(reinterpret_cast<__ubuf__ float *>(preCalc.GetPhyAddr()) + h);
            Axpy<float, float, false>(yCalc, xFp32[xfp], preH, fullMask, (uint8_t)vecRep,
                                      UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();
            xfp = 1 - xfp;
        }
        // release inDtype[curr] for next work's prefetch.
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);

        // y fp32 -> bf16 -> GM.
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID2 + curr);
        // Down-cast rounds to nearest even for bf16 (ConvertOutput picks CAST_RINT).
        ConvertOutput(outDtypeArr[curr], yCalc, (uint16_t)vecRep);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE3>(EVENT_ID2 + curr);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID2 + curr);
        CopyUbufToGmAligned(yRow, outDtypeArr[curr], dBytes);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID2 + curr);

        curr = 1 - curr;
    }
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
}

#define HC_PRE_FUNC_DEFINE(dtype)                                                                \
    extern "C" __global__ __aicore__ void hc_pre_##dtype(                                        \
        GM_ADDR pre, GM_ADDR xResid, GM_ADDR yOut, uint32_t m, uint32_t hcMult, uint32_t hidden) \
    {                                                                                            \
        hc_pre((__gm__ float *)pre, (__gm__ dtype *)xResid, (__gm__ dtype *)yOut, m, hcMult,     \
               hidden);                                                                          \
    }
#else
#define HC_PRE_FUNC_DEFINE(dtype)                                                                \
    extern "C" __global__ __aicore__ void hc_pre_##dtype(                                        \
        GM_ADDR pre, GM_ADDR xResid, GM_ADDR yOut, uint32_t m, uint32_t hcMult, uint32_t hidden) \
    {                                                                                            \
    }
#endif
