/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 */
#pragma once
#include "kernel_macro.h"
#include "kernel_operator.h"

// hc_act: per-token Hyper-Connection gate (fp32) + optional merge (bf16).
//   pre  = sigmoid(mixes[:, :hcMult]   * scalePre  + basePre)  + eps
//   post = 2*sigmoid(mixes[:, hcMult:2*hcMult] * scalePost + basePost)
//   comb = sinkhorn(softmax(mixes[:, 2*hcMult:] * scaleComb + baseComb) + eps)
// headOnly (preSum=true only): pre-only path, mixes [m,hcMult], base [hcMult], scale [1].
// preSum: true = fused merge y=Σ_h pre[h]*x[h,hidden] + post writeback; false = write pre to
// GM (merge done by hc_pre), always non-head.

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
__aicore__ inline void hc_col_normalize(__ubuf__ float *comb, __ubuf__ float *colBuf,
                                        uint32_t hcMult, uint32_t combRowStride, float eps)
{
    // colSum = Σ_r row_r (cross-row same-column add), +eps, then comb[r][c] /= colSum[c].
    // The legacy SetMask(hcMult) bit-mask rides the Level-0 mask[] operand of each call
    // (mask[0]=lo=(1<<hcMult)-1, mask[1]=0); the mask mode stays norm for the whole kernel
    // (pinned at entry). Every call in this helper shares that one mask value, so it is
    // pinned once at entry and all calls read it (isSetMask=false) instead of each
    // re-emitting set_vector_mask.
    // Views are bound at each use site over the raw __ubuf__ pointers (kernel_macro.h
    // UbView) so the tensor position stays compile-time.
    const uint32_t combElems =
        (uint32_t)(ROUND_UP(hcMult * combRowStride * sizeof(float), VECTOR_MAX_BYTESIZE) /
                   sizeof(float));
    const uint32_t colElems =
        (uint32_t)(ROUND_UP(hcMult * sizeof(float), VECTOR_MAX_BYTESIZE) / sizeof(float));
    uint64_t maskArr[2] = {(1ULL << hcMult) - 1, 0};
    DataCopy(UbView(colBuf, colElems), UbView(comb, combElems),
             DataCopyParams(1, 1, 0, 0));  // colSum = row0
    PipeBarrier<PIPE_V>();
    set_vector_mask(maskArr[1], maskArr[0]);
    for (uint32_t r = 1; r < hcMult; r++) {
        Add<float, false>(UbView(colBuf, colElems), UbView(colBuf, colElems),
                          UbView(comb, combElems)[r * combRowStride], maskArr, (uint8_t)1,
                          BinaryRepeatParams(1, 1, 1, (uint8_t)combRowStride,
                                             (uint8_t)combRowStride, (uint8_t)combRowStride));
        PipeBarrier<PIPE_V>();
    }
    Adds<float, false>(UbView(colBuf, colElems), UbView(colBuf, colElems), eps, maskArr, (uint8_t)1,
                       UnaryRepeatParams(1, 1, (uint8_t)combRowStride, (uint8_t)combRowStride));
    // denom = colSum + eps
    PipeBarrier<PIPE_V>();
    Div<float, false>(UbView(comb, combElems), UbView(comb, combElems), UbView(colBuf, colElems),
                      maskArr, (uint8_t)hcMult, BinaryRepeatParams(1, 1, 0, 1, 1, 0));
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void hc_row_normalize(__ubuf__ float *comb, __ubuf__ float *scalarBuf,
                                        __ubuf__ float *brcbBuf, uint32_t hcMult,
                                        uint32_t combRowStride, int combRep, float eps)
{
    // rowSum = Σ_c comb[r][c], +eps, broadcast per row, then comb /= rowSum.
    // The whole-reduce keeps its own lane mask emission (hcMult-lane window,
    // mutually exclusive with the full-window chain below); the count-form
    // Adds/Div convert to Level-0 under a full window pinned right after it.
    // Views are bound at each use site over the raw __ubuf__ pointers (kernel_macro.h
    // UbView) so the tensor position stays compile-time.
    const uint32_t combElems =
        (uint32_t)(ROUND_UP(hcMult * combRowStride * sizeof(float), VECTOR_MAX_BYTESIZE) /
                   sizeof(float));
    uint64_t maskArr[2] = {(1ULL << hcMult) - 1, 0};
    uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
    WholeReduceSum(UbView(scalarBuf, combElems), UbView(comb, combElems), maskArr, (int32_t)hcMult,
                   1, 1, 1);
    PipeBarrier<PIPE_V>();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);
    Adds<float, false>(UbView(scalarBuf, combElems), UbView(scalarBuf, combElems), eps, fullMask,
                       (uint8_t)combRep, UnaryRepeatParams(1, 1, 8, 8));  // denom = rowSum + eps
    PipeBarrier<PIPE_V>();
    Brcb(UbView(brcbBuf, combElems), UbView(scalarBuf, combElems), (uint8_t)1,
         BrcbRepeatParams(1, 8));
    PipeBarrier<PIPE_V>();
    Div<float, false>(UbView(comb, combElems), UbView(comb, combElems), UbView(brcbBuf, combElems),
                      fullMask, (uint8_t)combRep, BinaryRepeatParams(1, 1, 1, 8, 8, 8));
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void hc_softmax_rows(__ubuf__ float *comb, __ubuf__ float *scalarBuf,
                                       __ubuf__ float *brcbBuf, uint32_t hcMult,
                                       uint32_t combRowStride, int combRep, float eps)
{
    // softmax over rows: rowMax → -= max → exp → rowSum → /= sum, +eps.
    // The whole-reduces keep their own hcMult-lane mask emissions (mutually
    // exclusive with the full windows); the count-form Sub/Exp/Div/Adds
    // convert to Level-0 under full windows pinned after each reduce.
    // Views are bound at each use site over the raw __ubuf__ pointers (kernel_macro.h
    // UbView) so the tensor position stays compile-time.
    const uint32_t combElems =
        (uint32_t)(ROUND_UP(hcMult * combRowStride * sizeof(float), VECTOR_MAX_BYTESIZE) /
                   sizeof(float));
    uint64_t maskArr[2] = {(1ULL << hcMult) - 1, 0};
    uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
    WholeReduceMax(UbView(scalarBuf, combElems), UbView(comb, combElems), maskArr, (int32_t)hcMult,
                   1, 1, 1, ReduceOrder::ORDER_ONLY_VALUE);
    PipeBarrier<PIPE_V>();
    Brcb(UbView(brcbBuf, combElems), UbView(scalarBuf, combElems), (uint8_t)1,
         BrcbRepeatParams(1, 8));
    PipeBarrier<PIPE_V>();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);
    Sub<float, false>(UbView(comb, combElems), UbView(comb, combElems), UbView(brcbBuf, combElems),
                      fullMask, (uint8_t)combRep, BinaryRepeatParams(1, 1, 1, 8, 8, 8));
    PipeBarrier<PIPE_V>();
    Exp<float, false>(UbView(comb, combElems), UbView(comb, combElems), fullMask, (uint8_t)combRep,
                      UnaryRepeatParams(1, 1, 8, 8));
    PipeBarrier<PIPE_V>();
    WholeReduceSum(UbView(scalarBuf, combElems), UbView(comb, combElems), maskArr, (int32_t)hcMult,
                   1, 1, 1);
    PipeBarrier<PIPE_V>();
    Brcb(UbView(brcbBuf, combElems), UbView(scalarBuf, combElems), (uint8_t)1,
         BrcbRepeatParams(1, 8));
    PipeBarrier<PIPE_V>();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);
    Div<float, false>(UbView(comb, combElems), UbView(comb, combElems), UbView(brcbBuf, combElems),
                      fullMask, (uint8_t)combRep, BinaryRepeatParams(1, 1, 1, 8, 8, 8));
    PipeBarrier<PIPE_V>();
    Adds<float, false>(UbView(comb, combElems), UbView(comb, combElems), eps, fullMask,
                       (uint8_t)combRep, UnaryRepeatParams(1, 1, 8, 8));  // softmax + eps
    PipeBarrier<PIPE_V>();
}

template <typename Dtype>
__aicore__ inline void hc_act(__gm__ float *mixes, __gm__ float *hcBase, __gm__ float *post,
                              __gm__ float *comb, __gm__ float *hcScale, uint32_t m,
                              uint32_t hcMult, float eps, uint32_t sinkhornIters, uint32_t headOnly,
                              uint32_t preSum, __gm__ float *pre, __gm__ Dtype *xResid,
                              __gm__ Dtype *yOut, uint32_t hidden)
{
    SetAtomicNone();
    // Pin the mask mode to norm at entry: the Level-0 calls below (Add/Muls/Exp/Adds/Div,
    // WholeReduceSum/WholeReduceMax, Gather) only supply mask values, not the mode, so a
    // count mode left over by a previous kernel on this core would skew the bit-mask
    // semantics.
    set_mask_norm();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);

    constexpr int calcPad = VECTOR_MAX_BYTESIZE / sizeof(float);  // fp32 elems per full vector
    const uint32_t mixHc = headOnly ? hcMult : (2 + hcMult) * hcMult;
    // Bit-masks below assume all segments fit in one fp32 vector (64 lanes): pre/post/comb
    // together occupy at most 2*hcMult + hcMult*hcMult bits, and (1ULL << (hcMult*hcMult)) is
    // UB at hcMult>=8. Enforce hcMult in [1,7].
    assert(hcMult >= 1 && hcMult <= 7);
    const uint32_t combElems = hcMult * hcMult;
    const uint32_t prePostBytes = hcMult * sizeof(float);
    const uint64_t lenPrePost = ROUND_UP(prePostBytes, VECTOR_MAX_BYTESIZE);
    int repeat = DIV_ROUND_UP(hcMult, calcPad);

    const uint64_t maskPre = (hcMult >= 64) ? (uint64_t)-1 : ((1ULL << hcMult) - 1);
    const uint64_t maskPost = maskPre << hcMult;
    const uint64_t maskPrePost = maskPre | (headOnly ? 0 : maskPost);
    const uint64_t maskComb = headOnly ? 0 : (((1ULL << (hcMult * hcMult)) - 1) << (2 * hcMult));
    const uint64_t maskAll = maskPrePost | maskComb;
    // Level-0 bit-mask operands (mask[0]=lo, mask[1]=hi), one per masked call.
    uint64_t maskPreArr[2] = {maskPre, 0};
    uint64_t maskPostArr[2] = {maskPost, 0};
    uint64_t maskCombArr[2] = {maskComb, 0};
    uint64_t maskAllArr[2] = {maskAll, 0};
    uint64_t maskPrePostArr[2] = {maskPrePost, 0};

    const uint64_t baseUbBytes = mixHc * sizeof(float);
    const uint64_t lenBaseUb = ROUND_UP(baseUbBytes, VECTOR_MAX_BYTESIZE);

    // UB layout keeps the legacy 0-based byte-offset plan; segments stay raw __ubuf__
    // pointers and ping-pong pairs aggregate into two-element pointer arrays. Views are
    // bound at each use site via UbView (kernel_macro.h) so the tensor position stays
    // compile-time (a LocalTensor stored in an array element would turn the position into
    // a runtime load and arm --cce-auto-sync around every tensor call).
    // preSum-branch slots are bound inside the branch.
    const uint32_t baseElems = (uint32_t)(lenBaseUb / sizeof(float));
    const uint32_t prePostElems = (uint32_t)(lenPrePost / sizeof(float));
    uint64_t off = 0;
    __ubuf__ float *mixesUb0 = reinterpret_cast<__ubuf__ float *>(off);
    off += lenBaseUb;
    __ubuf__ float *mixesUb1 = reinterpret_cast<__ubuf__ float *>(off);
    off += lenBaseUb;
    __ubuf__ float *mixesUb[2] = {mixesUb0, mixesUb1};

    __ubuf__ float *calcUb = reinterpret_cast<__ubuf__ float *>(off);
    off += lenBaseUb;

    __ubuf__ float *postOut0 = reinterpret_cast<__ubuf__ float *>(off);
    off += lenPrePost;
    __ubuf__ float *postOut1 = reinterpret_cast<__ubuf__ float *>(off);
    off += lenPrePost;
    __ubuf__ float *combOut0 = reinterpret_cast<__ubuf__ float *>(off);
    off += lenBaseUb;
    __ubuf__ float *combOut1 = reinterpret_cast<__ubuf__ float *>(off);
    off += lenBaseUb;
    __ubuf__ float *postOut[2] = {postOut0, postOut1};
    __ubuf__ float *combOut[2] = {combOut0, combOut1};

    const uint32_t hcMultAlign = ROUND_UP(hcMult, BLOCK_SIZE / sizeof(float));    // hcMult=4 → 8
    const uint64_t combAlignBytes = hcMult * hcMultAlign * sizeof(float);         // 4*8*4 = 128B
    const uint64_t lenCombAlign = ROUND_UP(combAlignBytes, VECTOR_MAX_BYTESIZE);  // 256B
    const int combRep =
        DIV_ROUND_UP(hcMult * hcMultAlign, calcPad);  // whole-block vector repeats over combAlign
    const uint32_t combAlignElems = (uint32_t)(lenCombAlign / sizeof(float));
    __ubuf__ float *combAlign = reinterpret_cast<__ubuf__ float *>(off);
    off += lenCombAlign;

    __ubuf__ float *baseUb = reinterpret_cast<__ubuf__ float *>(off);
    off += lenBaseUb;

    __ubuf__ float *colBuf = reinterpret_cast<__ubuf__ float *>(off);  // colSum scratch
    off += lenPrePost;

    __ubuf__ float *scalarBuf = reinterpret_cast<__ubuf__ float *>(off);
    off += lenCombAlign;
    __ubuf__ float *brcbBuf = reinterpret_cast<__ubuf__ float *>(off);
    off += lenCombAlign;

    __ubuf__ float *onesUb = reinterpret_cast<__ubuf__ float *>(off);  // 1.0 for Div-based 1/x
    off += lenPrePost;
    __ubuf__ float *scaleUb = reinterpret_cast<__ubuf__ float *>(off);  // {scalePre[,post,comb]}
    off += lenPrePost;
    __ubuf__ uint32_t *offRamp = reinterpret_cast<__ubuf__ uint32_t *>(off);  // Gather byte ramp
    off += lenPrePost;

    const uint64_t residDtypeLen = ROUND_UP(hcMult * hidden * sizeof(Dtype), UB_BUF_ALIGN_SIZE);
    const uint64_t yDtypeLen = ROUND_UP(hidden * sizeof(Dtype), UB_BUF_ALIGN_SIZE);
    const uint64_t residFp32Len = ROUND_UP(hcMult * hidden * sizeof(float), UB_BUF_ALIGN_SIZE);
    const uint64_t mergeFp32Len = ROUND_UP(hidden * sizeof(float), UB_BUF_ALIGN_SIZE);
    const uint32_t residElems = (uint32_t)(residDtypeLen / sizeof(Dtype));
    const uint32_t yElems = (uint32_t)(yDtypeLen / sizeof(Dtype));
    const uint32_t residF32Elems = (uint32_t)(residFp32Len / sizeof(float));
    const uint32_t mergeF32Elems = (uint32_t)(mergeFp32Len / sizeof(float));
    __ubuf__ float *preOut0 = nullptr;  // bound when !preSum
    __ubuf__ float *preOut1 = nullptr;
    __ubuf__ Dtype *inDtype0 = nullptr;  // bound when preSum
    __ubuf__ Dtype *inDtype1 = nullptr;
    __ubuf__ Dtype *outDtype0 = nullptr;
    __ubuf__ Dtype *outDtype1 = nullptr;
    __ubuf__ float *xFp32 = nullptr;
    __ubuf__ float *yCalc = nullptr;
    if (preSum) {
        // IO slot 0/1: residual [hcMult, hidden] bf16 in, y [hidden] bf16 out.
        inDtype0 = reinterpret_cast<__ubuf__ Dtype *>(off);
        off += residDtypeLen;
        outDtype0 = reinterpret_cast<__ubuf__ Dtype *>(off);
        off += yDtypeLen;
        inDtype1 = reinterpret_cast<__ubuf__ Dtype *>(off);
        off += residDtypeLen;
        outDtype1 = reinterpret_cast<__ubuf__ Dtype *>(off);
        off += yDtypeLen;
        xFp32 = reinterpret_cast<__ubuf__ float *>(off);  // [hcMult, hidden] fp32
        off += residFp32Len;
        yCalc = reinterpret_cast<__ubuf__ float *>(off);  // Σ_h pre[h]*x
        off += mergeFp32Len;
    } else {
        preOut0 = reinterpret_cast<__ubuf__ float *>(off);
        off += lenPrePost;
        preOut1 = reinterpret_cast<__ubuf__ float *>(off);
        off += lenPrePost;
        yCalc = reinterpret_cast<__ubuf__ float *>(off);  // Gather pre staging
        off += lenPrePost;
    }
    __ubuf__ float *preOut[2] = {preOut0, preOut1};
    __ubuf__ Dtype *inDtypeArr[2] = {inDtype0, inDtype1};
    __ubuf__ Dtype *outDtypeArr[2] = {outDtype0, outDtype1};
    const uint32_t yCalcElems = preSum ? mergeF32Elems : prePostElems;
    assert(off <= UB_SIZE);

    // GM operands stay raw __gm__ pointers (the function parameters); row addressing
    // goes through GmView(ptr + offset) at each use site. pre/xResid/yOut may be null
    // on the unused path; they are only dereferenced under the matching preSum branch,
    // so a null base is never read (same as the legacy pointers).
    CopyGmToUbufAligned(UbView(baseUb, baseElems), GmView(hcBase), (uint32_t)baseUbBytes);
    const uint32_t scaleBytes = headOnly ? sizeof(float) : 3 * sizeof(float);
    CopyGmToUbufAligned(UbView(scaleUb, prePostElems), GmView(hcScale), scaleBytes);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    // Raw UB derefs: GetValue's __inout_pipe__(S) adds implicit per-read pipe
    // handling; the MTE2_S pair above orders the GM->UB scale loads this reads.
    float scalePre = scaleUb[0];
    float scalePost = headOnly ? 0.0f : scaleUb[1];
    float scaleComb = headOnly ? 0.0f : scaleUb[2];
    if (!headOnly) {
        for (uint32_t p = 0; p < hcMult; p++) {
            offRamp[p] = (uint32_t)(p * sizeof(float));
        }
    }
    // Level-0 under the entry-pinned full window (count = repeat x 64-lane envelope);
    // nothing between the entry pin and here touches the register.
    uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
    Duplicate<float, false>(UbView(onesUb, prePostElems), 1.0f, fullMask, (uint8_t)repeat,
                            (uint16_t)1, (uint8_t)8);

    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    if (!headOnly) {
        // comb writeback ping-pong uses EVENT_ID2/3; head mode skips it entirely.
        SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
    }
    SetFlag<HardEvent::MTE3_V>(EVENT_ID6);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID7);
    // Merge loop-invariant constants (hidden is the per-row merge dim, fixed across tokens).
    const int vecRep =
        DIV_ROUND_UP(hidden, calcPad);     // vector repeats over hidden (calcPad=64 fp32/repeat)
    const int totalRep = hcMult * vecRep;  // fp32 repeats over the whole [hcMult, hidden] residual
    const uint32_t dBytes = hidden * sizeof(Dtype);
    int curr = 0;
    for (uint32_t process = block_idx; process < m; process += uint32_t(block_num)) {
        const uint64_t mixOff = (uint64_t)process * mixHc;
        const uint64_t xBase = (uint64_t)process * hcMult * hidden;
        const uint64_t yRow = (uint64_t)process * hidden;

        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);
        CopyGmToUbufAligned(UbView(mixesUb[curr], baseElems), GmView(mixes + mixOff),
                            (uint32_t)baseUbBytes);
        if (preSum) {
            for (uint32_t h = 0; h < hcMult; h++) {
                CopyGmToUbufAligned(UbView(inDtypeArr[curr], residElems)[h * hidden],
                                    GmView(xResid + xBase + h * hidden), dBytes);
            }
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);

        Muls(UbView(calcUb, baseElems), UbView(mixesUb[curr], baseElems), scalePre, maskPreArr,
             (uint8_t)repeat, UnaryRepeatParams(1, 1, 8, 8));
        if (!headOnly) {
            Muls(UbView(calcUb, baseElems), UbView(mixesUb[curr], baseElems), scalePost,
                 maskPostArr, (uint8_t)repeat, UnaryRepeatParams(1, 1, 8, 8));
            Muls(UbView(calcUb, baseElems), UbView(mixesUb[curr], baseElems), scaleComb,
                 maskCombArr, (uint8_t)repeat, UnaryRepeatParams(1, 1, 8, 8));
        }
        if (preSum) {
            // Up-cast the [hcMult, hidden] bf16 residual to fp32, chunked because the
            // conversion repeat count is 8-bit. ConvertInput's Cast runs with
            // isSetMask=false and reads the mask register, which still holds the
            // sigmoid chain's Level-0 gate mask; restore the full mask the legacy
            // convert_input ran under before converting.
            set_vector_mask((uint64_t)-1, (uint64_t)-1);
            for (int chunk = 0; chunk < totalRep; chunk += VECTOR_MAX_REPEAT) {
                const int rep =
                    (totalRep - chunk) < VECTOR_MAX_REPEAT ? (totalRep - chunk) : VECTOR_MAX_REPEAT;
                ConvertInput(UbView(xFp32, residF32Elems)[chunk * calcPad],
                             UbView(inDtypeArr[curr], residElems)[chunk * calcPad], (uint16_t)rep);
            }
            // Level-0 under the full window restored above (count = vecRep x
            // 64-lane envelope).
            Duplicate<float, false>(UbView(yCalc, yCalcElems), 0.0f, fullMask, (uint8_t)vecRep,
                                    (uint16_t)1, (uint8_t)8);
        }
        PipeBarrier<PIPE_V>();  // Muls(calcUb<-mixesUb) must drain before MTE2 reuses mixesUb
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);

        // `mixes*scale + base` is shared by pre/post/comb.
        Add(UbView(calcUb, baseElems), UbView(calcUb, baseElems), UbView(baseUb, baseElems),
            maskAllArr, (uint8_t)repeat, BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();
        // sigmoid chain runs only on pre+post lanes (comb is not sigmoided).
        // The 4-call chain shares maskPrePostArr, so it is pinned once instead
        // of every call re-emitting it (maskPrePost doc stays).
        set_vector_mask(maskPrePostArr[1], maskPrePostArr[0]);
        Muls<float, false>(UbView(calcUb, baseElems), UbView(calcUb, baseElems), -1.0f,
                           maskPrePostArr, (uint8_t)repeat, UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        Exp<float, false>(UbView(calcUb, baseElems), UbView(calcUb, baseElems), maskPrePostArr,
                          (uint8_t)repeat, UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        Adds<float, false>(UbView(calcUb, baseElems), UbView(calcUb, baseElems), 1.0f,
                           maskPrePostArr, (uint8_t)repeat, UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        Div<float, false>(UbView(calcUb, baseElems), UbView(onesUb, prePostElems),
                          UbView(calcUb, baseElems), maskPrePostArr, (uint8_t)repeat,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();
        // pre = sigmoid + eps (maskPre, always); post = 2*sigmoid, no eps (maskPost,
        // headOnly skips it). Pin each sub window once and run the calls
        // isSetMask=false reading it.
        set_vector_mask(maskPreArr[1], maskPreArr[0]);
        Adds<float, false>(UbView(calcUb, baseElems), UbView(calcUb, baseElems), eps, maskPreArr,
                           (uint8_t)repeat, UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        if (!headOnly) {
            set_vector_mask(maskPostArr[1], maskPostArr[0]);
            Muls<float, false>(UbView(calcUb, baseElems), UbView(calcUb, baseElems), 2.0f,
                               maskPostArr, (uint8_t)repeat, UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();
            // Gather Level-2 with count=hcMult (<64) lowers to the same bit-masked vgather
            // (dstRepStride=8, repeat=1); the source is addressed as base tensor + byte
            // offset.
            for (uint32_t r = 0; r < hcMult; r++) {
                Gather(UbView(combAlign, combAlignElems)[r * hcMultAlign],
                       UbView(calcUb, baseElems), UbView(offRamp, prePostElems),
                       (uint32_t)((2 * hcMult + r * hcMult) * sizeof(float)), hcMult);
            }
        }
        PipeBarrier<PIPE_V>();

        if (preSum) {
            // y = Σ_h pre[h]*x[h,hidden]
            SetFlag<HardEvent::V_S>(EVENT_ID4);
            WaitFlag<HardEvent::V_S>(EVENT_ID4);
            // The chain above leaves a partial window in the register (the
            // gather count residue in merge mode, the post-sigmoid lane mask
            // in head mode); pin the full window the Level-0 Axpy reads.
            set_vector_mask((uint64_t)-1, (uint64_t)-1);
            for (uint32_t h = 0; h < hcMult; h++) {
                // Raw UB deref: GetValue's __inout_pipe__(S) adds implicit
                // per-read pipe handling; the V_S pair above orders the
                // sigmoid-chain results this reads.
                float preH = calcUb[h];
                Axpy<float, float, false>(UbView(yCalc, yCalcElems),
                                          UbView(xFp32, residF32Elems)[h * hidden], preH, fullMask,
                                          (uint8_t)vecRep, UnaryRepeatParams(1, 1, 8, 8));
                PipeBarrier<PIPE_V>();
            }
        } else {
            Gather(UbView(yCalc, yCalcElems), UbView(calcUb, baseElems),
                   UbView(offRamp, prePostElems), 0, hcMult);
            PipeBarrier<PIPE_V>();
        }

        WaitFlag<HardEvent::MTE3_V>(EVENT_ID6 + curr);
        if (preSum) {
            // ConvertOutput dispatches the round mode per dtype (fp16: CAST_NONE, bf16:
            // CAST_RINT) — numerically the same round-to-nearest-even, split only because
            // dav_c220 implements CAST_NONE for f32->f16 but not f32->bf16. Its Cast reads
            // the mask register (isSetMask=false); the gather/axpy chain above leaves the
            // count-window residue in it, so restore the full mask first.
            set_vector_mask((uint64_t)-1, (uint64_t)-1);
            ConvertOutput(UbView(outDtypeArr[curr], yElems), UbView(yCalc, yCalcElems),
                          (uint16_t)vecRep);
        } else {
            const uint32_t preBlocks = lenPrePost / BLOCK_SIZE;
            DataCopy(UbView(preOut[curr], prePostElems), UbView(yCalc, yCalcElems),
                     DataCopyParams(1, (uint16_t)preBlocks, 0, 0));
        }
        if (!headOnly) {
            Gather(UbView(postOut[curr], prePostElems), UbView(calcUb, baseElems),
                   UbView(offRamp, prePostElems), (uint32_t)(hcMult * sizeof(float)), hcMult);
        }
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE3>(EVENT_ID6 + curr);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID6 + curr);
        if (preSum) {
            CopyUbufToGmAligned(GmView(yOut + yRow), UbView(outDtypeArr[curr], yElems), dBytes);
        } else {
            CopyUbufToGmAligned(GmView(pre + (uint64_t)process * hcMult),
                                UbView(preOut[curr], prePostElems), prePostBytes);
        }
        if (!headOnly) {
            CopyUbufToGmAligned(GmView(post + (uint64_t)process * hcMult),
                                UbView(postOut[curr], prePostElems), prePostBytes);
        }
        SetFlag<HardEvent::MTE3_V>(EVENT_ID6 + curr);

        // for comb
        if (!headOnly) {
            // Softmax over rows of combAlign + eps.
            hc_softmax_rows(combAlign, scalarBuf, brcbBuf, hcMult, hcMultAlign, combRep, eps);

            // Sinkhorn: col-norm once, then (row-norm, col-norm)*(iters-1).
            hc_col_normalize(combAlign, colBuf, hcMult, hcMultAlign, eps);
            for (uint32_t it = 0; it + 1 < sinkhornIters; it++) {
                hc_row_normalize(combAlign, scalarBuf, brcbBuf, hcMult, hcMultAlign, combRep, eps);
                hc_col_normalize(combAlign, colBuf, hcMult, hcMultAlign, eps);
            }

            WaitFlag<HardEvent::MTE3_V>(EVENT_ID2 + curr);
            // Relay hcMult contiguous 32B blocks from combAlign to combOut (no gap).
            DataCopy(UbView(combOut[curr], baseElems), UbView(combAlign, combAlignElems),
                     DataCopyParams(hcMult, 1, 0, 0));
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE3>(EVENT_ID2 + curr);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID2 + curr);
            const uint32_t combBytes = hcMult * sizeof(float);
            for (uint32_t r = 0; r < hcMult; r++) {
                CopyUbufToGmAligned(GmView(comb + (uint64_t)process * combElems + r * hcMult),
                                    UbView(combOut[curr], baseElems)[r * hcMultAlign], combBytes);
            }
            SetFlag<HardEvent::MTE3_V>(EVENT_ID2 + curr);
        }
        curr = 1 - curr;
    }
    // EVENT_ID2/3 are comb-only (head skips them); trailing waits must match what was set.
    if (!headOnly) {
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
    }
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID7);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID6);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
}

#define HC_ACT_FUNC_DEFINE                                                                      \
    extern "C" __global__ __aicore__ void hc_act_float(                                         \
        GM_ADDR mixes, GM_ADDR hcBase, GM_ADDR post, GM_ADDR comb, GM_ADDR hcScale, uint32_t m, \
        uint32_t hcMult, float eps, uint32_t sinkhornIters, uint32_t headOnly, uint32_t preSum, \
        GM_ADDR pre, GM_ADDR xResid, GM_ADDR yOut, uint32_t hidden)                             \
    {                                                                                           \
        hc_act<bfloat16_t>((__gm__ float *)mixes, (__gm__ float *)hcBase, (__gm__ float *)post, \
                           (__gm__ float *)comb, (__gm__ float *)hcScale, m, hcMult, eps,       \
                           sinkhornIters, headOnly, preSum, (__gm__ float *)pre,                \
                           (__gm__ bfloat16_t *)xResid, (__gm__ bfloat16_t *)yOut, hidden);     \
    }
#else
#define HC_ACT_FUNC_DEFINE                                                                      \
    extern "C" __global__ __aicore__ void hc_act_float(                                         \
        GM_ADDR mixes, GM_ADDR hcBase, GM_ADDR post, GM_ADDR comb, GM_ADDR hcScale, uint32_t m, \
        uint32_t hcMult, float eps, uint32_t sinkhornIters, uint32_t headOnly, uint32_t preSum, \
        GM_ADDR pre, GM_ADDR xResid, GM_ADDR yOut, uint32_t hidden)                             \
    {                                                                                           \
    }
#endif
