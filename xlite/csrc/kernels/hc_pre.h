/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 */
#pragma once
#include "kernel_macro.h"
#include "kernel_operator.h"

// hc_pre: y[m,hidden] = Σ_h pre[h] * x[m,h,hidden]  (non-fused counterpart of
// hc_act's merge). x bf16, pre fp32 (hc_split_sinkhorn output), y bf16 out; pre
// is staged ping-pong into UB and scalar-read as the Axpy coefficient.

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
    // Every hidden-scale segment must hold the 64-lane envelope (vecRep x calcPad):
    // with only 32B rounding, the fill lanes of a hidden%64 != 0 row spill into the
    // NEXT segment (outDtype ping-pong, xFp32_1, yCalc) and clobber live data.
    const uint64_t yDtypeLen = ROUND_UP(hidden * sizeof(Dtype), calcPad * sizeof(Dtype));
    const uint64_t rowFp32Len =
        ROUND_UP(hidden * sizeof(float), VECTOR_MAX_BYTESIZE);  // one hc row of fp32
    const uint64_t mergeFp32Len = ROUND_UP(hidden * sizeof(float), VECTOR_MAX_BYTESIZE);

    // UB layout: 0-based byte offsets (segments 32B-aligned after ROUND_UP);
    // segments stay raw __ubuf__ pointers, ping-pong pairs aggregate into
    // arrays, views bind via UbView at each use site (GM: GmView addressing).
    const uint32_t preElems = (uint32_t)(lenPre / sizeof(float));
    const uint32_t residElems = (uint32_t)(residDtypeLen / sizeof(Dtype));
    const uint32_t yElems = (uint32_t)(yDtypeLen / sizeof(Dtype));
    const uint32_t rowF32Elems = (uint32_t)(rowFp32Len / sizeof(float));
    const uint32_t mergeF32Elems = (uint32_t)(mergeFp32Len / sizeof(float));
    uint64_t off = 0;
    __ubuf__ Dtype *inDtype0 = reinterpret_cast<__ubuf__ Dtype *>(off);
    off += residDtypeLen;
    __ubuf__ Dtype *outDtype0 = reinterpret_cast<__ubuf__ Dtype *>(off);
    off += yDtypeLen;
    __ubuf__ Dtype *inDtype1 = reinterpret_cast<__ubuf__ Dtype *>(off);
    off += residDtypeLen;
    __ubuf__ Dtype *outDtype1 = reinterpret_cast<__ubuf__ Dtype *>(off);
    off += yDtypeLen;
    __ubuf__ float *preStage0 = reinterpret_cast<__ubuf__ float *>(off);
    off += lenPre;
    __ubuf__ float *preStage1 = reinterpret_cast<__ubuf__ float *>(off);
    off += lenPre;
    __ubuf__ float *preStage[2] = {preStage0, preStage1};
    __ubuf__ float *preCalc = reinterpret_cast<__ubuf__ float *>(off);  // ub2ub target; scalar-read
    off += lenPre;
    // xFp32 ping-pong: two single-row [hidden] fp32 slots.
    __ubuf__ float *xFp32_0 = reinterpret_cast<__ubuf__ float *>(off);
    off += rowFp32Len;
    __ubuf__ float *xFp32_1 = reinterpret_cast<__ubuf__ float *>(off);
    off += rowFp32Len;
    __ubuf__ float *xFp32[2] = {xFp32_0, xFp32_1};
    __ubuf__ float *yCalc = reinterpret_cast<__ubuf__ float *>(off);  // accumulator: Σ_h pre[h]*x
    off += mergeFp32Len;
    __ubuf__ Dtype *inDtypeArr[2] = {inDtype0, inDtype1};
    __ubuf__ Dtype *outDtypeArr[2] = {outDtype0, outDtype1};
    assert(off <= UB_SIZE);

    const int vecRep = DIV_ROUND_UP(hidden, calcPad);  // vector repeats over one hidden row
    // The Duplicate/Axpy repeat envelope is vecRep full-mask repeats of 64 fp32
    // lanes: the final GM stores are byte-exact so tail lanes never reach GM, but
    // inside UB they land on the next segment — every hidden-scale segment above
    // is rounded to hold them (fill lanes of row h+1's convert also overlap row
    // h's Axpy within V).
    const uint32_t dBytes = hidden * sizeof(Dtype);
    const uint32_t preBlocks = lenPre / BLOCK_SIZE;  // ub2ub burst count (b32)

    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID3);

    int curr = 0;
    for (uint32_t process = block_idx; process < m; process += uint32_t(block_num)) {
        const uint64_t xBase = (uint64_t)process * hcMult * hidden;
        const uint64_t yRow = (uint64_t)process * hidden;

        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);
        CopyGmToUbufAligned(UbView(preStage[curr], preElems),
                            GmView(pre + (uint64_t)process * hcMult), preBytes);
        for (uint32_t h = 0; h < hcMult; h++) {
            CopyGmToUbufAligned(UbView(inDtypeArr[curr], residElems)[h * hidden],
                                GmView(xResid + xBase + h * hidden), dBytes);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);

        DataCopy(UbView(preCalc, preElems), UbView(preStage[curr], preElems),
                 DataCopyParams(1, (uint16_t)preBlocks, 0, 0));
        // Level-0 under the ambient full window (Init pins it; ConvertInput
        // below also reads it): count = vecRep x 64-lane envelope.
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        Duplicate<float, false>(UbView(yCalc, mergeF32Elems), 0.0f, fullMask, (uint8_t)vecRep,
                                (uint16_t)1, (uint8_t)8);
        PipeBarrier<PIPE_V>();

        // Ping-pong xFp32 so convert of row h+1 overlaps Axpy of row h within V.
        // inDtype[curr] is read every row, so it is released only after the loop.
        SetFlag<HardEvent::V_S>(EVENT_ID4);
        WaitFlag<HardEvent::V_S>(EVENT_ID4);
        int xfp = 0;
        for (uint32_t h = 0; h < hcMult; h++) {
            ConvertInput(UbView(xFp32[xfp], rowF32Elems),
                         UbView(inDtypeArr[curr], residElems)[h * hidden], (uint16_t)vecRep);
            PipeBarrier<PIPE_V>();
            // Raw UB deref: GetValue's __inout_pipe__(S) adds implicit per-read
            // pipe handling; the V_S pair above orders the ub2ub relay into
            // preCalc (V-pipe copy) before this scalar read.
            float preH = preCalc[h];
            Axpy<float, float, false>(UbView(yCalc, mergeF32Elems), UbView(xFp32[xfp], rowF32Elems),
                                      preH, fullMask, (uint8_t)vecRep,
                                      UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();
            xfp = 1 - xfp;
        }
        // release inDtype[curr] for next work's prefetch.
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);

        // y fp32 -> bf16 -> GM.
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID2 + curr);
        // Down-cast rounds to nearest even for bf16 (ConvertOutput picks CAST_RINT).
        ConvertOutput(UbView(outDtypeArr[curr], yElems), UbView(yCalc, mergeF32Elems),
                      (uint16_t)vecRep);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE3>(EVENT_ID2 + curr);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID2 + curr);
        CopyUbufToGmAligned(GmView(yOut + yRow), UbView(outDtypeArr[curr], yElems), dBytes);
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
