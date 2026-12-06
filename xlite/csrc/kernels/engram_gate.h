/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 *
 * DeepSeek-V4.1 engram gate: fused post-wkv gate + residual inject on the
 * residual stream (AIV). wkv (a matmul) runs outside; this op consumes its
 * [T, (HC+1)*DIM] output (HC*DIM key rows ++ DIM value row) and writes hidden
 * in place.
 *
 * Per token t, per hc branch b (HC branches):
 *   rstd = rsqrt(Σh²/DIM+eps) * rsqrt(Σkey²/DIM+eps)
 *   dot  = Σ(h · (qw*kw) · key) · rstd · DIM^-0.5
 *   mag  = sqrt(max(|dot|, 1e-6))
 *   gate = sigmoid(copysign(mag, dot))   (dot≥0 -> +mag, dot<0 -> -mag)
 *   gate = mask[t] ? gate : 0
 *   out[t,b] = hResid[t,b] + gate · value[t]
 *
 * Rotated checkpoints have two hidden bases: the gate-math (dot/rstd) runs on
 * the un-rotated hidden (hidden @ R.T), the inject adds onto the rotated
 * residual stream (hiddenResidual). On unrotated checkpoints the caller may
 * omit hiddenResidual (host default, ptr==nullptr) or alias hidden's storage;
 * nullptr aliases hidden (no extra GM load). resIn is always loaded and the
 * FMA always injects onto resIn.
 *
 * Layout:
 *   hidden, hiddenResidual, out  [T, HC, DIM] bf16, stride-1 on DIM
 *                               (hiddenResidual may == hidden)
 *   kv     [T, (HC+1)*DIM] bf16  — [t] = key[t, 0..HC*DIM) ++ value[t, DIM)
 *   qw, kw [HC, DIM] bf16
 *   mask   [T] int32 (nonzero = active)
 *
 * One block strides over (token*HC + branch) pairs by block_num: one branch's
 * hidden[DIM] per work item. DIM (V4.1 = 5120) fits a single UB row, loaded
 * whole and not tiled. Single-pass per work item (load -> reduce -> FMA ->
 * store) with inter-work-item ping-pong.
 *
 * Flag protocol (in/out buffers separated):
 *   V<->MTE2 ID0/ID1   h/key ping-pong
 *   V<->MTE3 ID2/ID3   out ping-pong
 *   V<->MTE2 ID4       qw/kw (shared slot, counting-semaphore)
 *   V<->MTE2 ID5/ID6   val/res ping-pong
 * V-internal ordering is pipe_barrier(PIPE_V) only. Scalar readback
 * (hh/kk/hk/rstd/mag/gate) uses V->S EVENT_ID0; each read is acked S->V
 * EVENT_ID0 before V reuses the landing word (calcH/calcKey/scalarRstdH).
 */
#pragma once
#include "kernel_operator.h"
#include "kernel_macro.h"

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
template <typename Dtype>
__aicore__ void engram_gate(__gm__ Dtype *hidden, __gm__ Dtype *hiddenResidual, __gm__ Dtype *kv,
                            __gm__ Dtype *qw, __gm__ Dtype *kw, __gm__ int32_t *mask,
                            __gm__ Dtype *out, uint32_t numTokens, uint32_t hcMult, uint32_t dim,
                            float eps)
{
    SetAtomicNone();
    set_mask_norm();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);
    // Doc value of the entry-pinned full register for the Level-0
    // isSetMask=false calls below.
    uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
    // Doc value of the lane-0 window the scalar chains pin via SetMask(1).
    uint64_t laneMask[2] = {0x1, 0x0};

    constexpr int calcPad = VECTOR_MAX_NUM_OF_FP32;  // fp32 elems per full vector repeat
    const int repeat = DIV_ROUND_UP(static_cast<int>(dim), calcPad);
    const uint64_t dtypeLen = ROUND_UP(dim * sizeof(Dtype), UB_BUF_ALIGN_SIZE);
    const uint64_t f32Len = ROUND_UP(dim * sizeof(float), UB_BUF_ALIGN_SIZE);
    // The host validates dim % 64 == 0 (XliteOpEngramGate), so the repeat envelope
    // is exact: the Level-0 repeats below touch exactly the row's lanes
    // (repeat x 64 fp32 lanes == dim).
    // Level-0 Cast repeat strides: the fp32 side advances 8 x 32B blocks per
    // repeat, the Dtype side calcPad * sizeof(Dtype) / 32 blocks.
    constexpr uint8_t dtypeRepStride =
        (uint8_t)(VECTOR_MAX_NUM_OF_FP32 * sizeof(Dtype) / BLOCK_SIZE);

    // UB layout (DIM=5120: bf16 row=10KB, fp32=20KB; ~190KB < 196KB A3).
    // Ping-pong in/out buffers separated so MTE2 load and MTE3 store never
    // target the same slot:
    //   hIn{0,1}    bf16 h row (gate-math basis)
    //   keyIn{0,1}  bf16 key row
    //   valIn{0,1}  bf16 value row (read once, in the FMA)
    //   resIn{0,1}  bf16 residual row (FMA inject base — always loaded)
    //   outIn{0,1}  bf16 out staging
    //   qwIn, kwIn  bf16 per-branch constants (ID4, shared slot)
    // Single full-dim buffers:
    //   qwF            fp32 (qw·kw precomputed)
    //   calcH/calcKey  fp32 scratch (reused across gate-math and FMA)
    //   scalar*        scalar landing (rstdH/K/mag/gate)
    // kwF is folded into calcKey (kw converts into calcKey, then qwF=qwF·kw
    // before calcKey is needed for the key convert).
    uint64_t off = 0;
    __ubuf__ Dtype *hIn0 = reinterpret_cast<__ubuf__ Dtype *>(off);
    off += dtypeLen;
    __ubuf__ Dtype *hIn1 = reinterpret_cast<__ubuf__ Dtype *>(off);
    off += dtypeLen;
    __ubuf__ Dtype *keyIn0 = reinterpret_cast<__ubuf__ Dtype *>(off);
    off += dtypeLen;
    __ubuf__ Dtype *keyIn1 = reinterpret_cast<__ubuf__ Dtype *>(off);
    off += dtypeLen;
    __ubuf__ Dtype *valIn0 = reinterpret_cast<__ubuf__ Dtype *>(off);
    off += dtypeLen;
    __ubuf__ Dtype *valIn1 = reinterpret_cast<__ubuf__ Dtype *>(off);
    off += dtypeLen;
    __ubuf__ Dtype *resIn0 = reinterpret_cast<__ubuf__ Dtype *>(off);
    off += dtypeLen;
    __ubuf__ Dtype *resIn1 = reinterpret_cast<__ubuf__ Dtype *>(off);
    off += dtypeLen;
    __ubuf__ Dtype *outIn0 = reinterpret_cast<__ubuf__ Dtype *>(off);
    off += dtypeLen;
    __ubuf__ Dtype *outIn1 = reinterpret_cast<__ubuf__ Dtype *>(off);
    off += dtypeLen;
    __ubuf__ Dtype *qwIn = reinterpret_cast<__ubuf__ Dtype *>(off);
    off += dtypeLen;
    __ubuf__ Dtype *kwIn = reinterpret_cast<__ubuf__ Dtype *>(off);
    off += dtypeLen;
    __ubuf__ float *qwF = reinterpret_cast<__ubuf__ float *>(off);
    off += f32Len;
    __ubuf__ float *calcH = reinterpret_cast<__ubuf__ float *>(off);
    off += f32Len;
    __ubuf__ float *calcKey = reinterpret_cast<__ubuf__ float *>(off);
    off += f32Len;
    // Scalar landing buffers: distinct UB words so V's write to one cannot race
    // S's pending read of another. Slot capacity is the 32B-aligned word.
    constexpr uint32_t scalarSlot = ROUND_UP(sizeof(float), UB_BUF_ALIGN_SIZE) / sizeof(float);
    __ubuf__ float *scalarRstdH = reinterpret_cast<__ubuf__ float *>(off);
    off += ROUND_UP(sizeof(float), UB_BUF_ALIGN_SIZE);
    __ubuf__ float *scalarRstdK = reinterpret_cast<__ubuf__ float *>(off);
    off += ROUND_UP(sizeof(float), UB_BUF_ALIGN_SIZE);
    __ubuf__ float *scalarMag = reinterpret_cast<__ubuf__ float *>(off);
    off += ROUND_UP(sizeof(float), UB_BUF_ALIGN_SIZE);
    __ubuf__ float *scalarGate = reinterpret_cast<__ubuf__ float *>(off);
    off += ROUND_UP(sizeof(float), UB_BUF_ALIGN_SIZE);
    assert(off <= UB_SIZE);

    __ubuf__ Dtype *hIn[2] = {hIn0, hIn1};
    __ubuf__ Dtype *keyIn[2] = {keyIn0, keyIn1};
    __ubuf__ Dtype *valIn[2] = {valIn0, valIn1};
    __ubuf__ Dtype *resIn[2] = {resIn0, resIn1};
    __ubuf__ Dtype *outIn[2] = {outIn0, outIn1};
    // Element envelopes for the UbView bindings (debug-side tensor checks).
    const uint32_t dtypeElems = (uint32_t)(dtypeLen / sizeof(Dtype));
    const uint32_t f32Elems = (uint32_t)(f32Len / sizeof(float));

    PipeBarrier<PIPE_V>();

    // total work = numTokens * hcMult, strided across blocks.
    const uint32_t totalWork = numTokens * hcMult;
    const uint32_t kvStrideT = (hcMult + 1) * dim;  // kv row stride in elements
    const float invDim = (float)1.0 / dim;
    // Precompute dim^-0.5 via Sqrt on the scalar landing word (AIV has no
    // scalar sqrtf); the lane-0 pair runs under one pinned window (the CCE
    // form) instead of the Level-2 count-form mask dance per call.
    SetMask(1);
    Duplicate<float, false>(UbView(scalarRstdH, scalarSlot), 1.0f / dim, laneMask, (uint8_t)1,
                            (uint16_t)1, (uint8_t)8);
    PipeBarrier<PIPE_V>();
    Sqrt<float, false>(UbView(scalarRstdH, scalarSlot), UbView(scalarRstdH, scalarSlot), laneMask,
                       (uint8_t)1, UnaryRepeatParams(1, 1, 8, 8));
    PipeBarrier<PIPE_V>();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    // Raw UB deref: the V_S pair above orders the Sqrt result.
    const float invSqrtDim = *scalarRstdH;
    // Ack the scalar read before V rewrites scalarRstdH (Duplicate in the loop).
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);

    // Prime: ID0/ID1 -> h/key slots; ID2/ID3 -> out slots; ID4 -> qw/kw slot;
    // ID5/ID6 -> val/res slots.
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID4);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID5);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID6);

    int curr = 0;
    for (uint32_t work = block_idx; work < totalWork; work += uint32_t(block_num)) {
        const uint32_t token = work / hcMult;
        const uint32_t branch = work % hcMult;
        const uint32_t branchDimOff = branch * dim;
        const uint64_t rowOff = (uint64_t)token * hcMult * dim + branchDimOff;
        // resid: residual stream (rotated basis). On unrotated checkpoints the
        // caller may pass nullptr (host default) or alias hidden's storage; both
        // mean "inject onto hidden". nullptr aliases hidden (no extra GM load).
        __gm__ Dtype *resid = (hiddenResidual != nullptr) ? hiddenResidual : hidden;
        const uint64_t kvKeyOff = (uint64_t)token * kvStrideT + branchDimOff;
        const uint64_t kvValOff = (uint64_t)token * kvStrideT + hcMult * dim;
        const uint32_t dBytes = dim * sizeof(Dtype);

        // --- Load qw/kw (ID4) and precompute qw·kw into qwF. ---
        // Row copies: host dim % 64 == 0 makes dBytes 32B-aligned, so each row
        // copy is a single full burst.
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID4);
        DataCopy(UbView(qwIn, dtypeElems), GmView(qw + branchDimOff), dim);
        DataCopy(UbView(kwIn, dtypeElems), GmView(kw + branchDimOff), dim);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID4);

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID4);
        Cast<float, Dtype, false>(UbView(qwF, f32Elems), UbView(qwIn, dtypeElems),
                                  RoundMode::CAST_NONE, fullMask, (uint8_t)repeat,
                                  UnaryRepeatParams(1, 1, 8, dtypeRepStride));
        Cast<float, Dtype, false>(UbView(calcKey, f32Elems), UbView(kwIn, dtypeElems),
                                  RoundMode::CAST_NONE, fullMask, (uint8_t)repeat,
                                  UnaryRepeatParams(1, 1, 8, dtypeRepStride));
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(EVENT_ID4);

        Mul<float, false>(UbView(qwF, f32Elems), UbView(qwF, f32Elems), UbView(calcKey, f32Elems),
                          fullMask, (uint8_t)repeat, BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();

        // --- Load h/key (ID0+curr) and val/res (ID5+curr). ---
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);
        DataCopy(UbView(hIn[curr], dtypeElems), GmView(hidden + rowOff), dim);
        DataCopy(UbView(keyIn[curr], dtypeElems), GmView(kv + kvKeyOff), dim);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);

        WaitFlag<HardEvent::V_MTE2>(EVENT_ID5 + curr);
        DataCopy(UbView(valIn[curr], dtypeElems), GmView(kv + kvValOff), dim);
        DataCopy(UbView(resIn[curr], dtypeElems), GmView(resid + rowOff), dim);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID5 + curr);

        // hh = Σ h², kk = Σ key².
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);
        Cast<float, Dtype, false>(UbView(calcH, f32Elems), UbView(hIn[curr], dtypeElems),
                                  RoundMode::CAST_NONE, fullMask, (uint8_t)repeat,
                                  UnaryRepeatParams(1, 1, 8, dtypeRepStride));
        Cast<float, Dtype, false>(UbView(calcKey, f32Elems), UbView(keyIn[curr], dtypeElems),
                                  RoundMode::CAST_NONE, fullMask, (uint8_t)repeat,
                                  UnaryRepeatParams(1, 1, 8, dtypeRepStride));
        PipeBarrier<PIPE_V>();
        Mul<float, false>(UbView(calcH, f32Elems), UbView(calcH, f32Elems), UbView(calcH, f32Elems),
                          fullMask, (uint8_t)repeat, BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        Mul<float, false>(UbView(calcKey, f32Elems), UbView(calcKey, f32Elems),
                          UbView(calcKey, f32Elems), fullMask, (uint8_t)repeat,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();
        // CCE tree-reduction helper.
        ReduceSum(UbView(calcH, f32Elems), UbView(calcH, f32Elems), dim);
        ReduceSum(UbView(calcKey, f32Elems), UbView(calcKey, f32Elems), dim);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        // Raw UB derefs: the V_S pair above orders the ReduceSum results.
        float hh = *calcH;
        float kk = *calcKey;
        // Ack the scalar reads before V reuses calcH/calcKey (Cast below).
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);

        // hk = Σ (h · (qw·kw) · key). Reconvert h/key from UB (overwrite the
        // reduce scalars). h/key slot curr's last V read.
        Cast<float, Dtype, false>(UbView(calcH, f32Elems), UbView(hIn[curr], dtypeElems),
                                  RoundMode::CAST_NONE, fullMask, (uint8_t)repeat,
                                  UnaryRepeatParams(1, 1, 8, dtypeRepStride));
        Cast<float, Dtype, false>(UbView(calcKey, f32Elems), UbView(keyIn[curr], dtypeElems),
                                  RoundMode::CAST_NONE, fullMask, (uint8_t)repeat,
                                  UnaryRepeatParams(1, 1, 8, dtypeRepStride));
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);  // release h/key slot curr
        Mul<float, false>(UbView(calcH, f32Elems), UbView(calcH, f32Elems), UbView(qwF, f32Elems),
                          fullMask, (uint8_t)repeat, BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();
        Mul<float, false>(UbView(calcH, f32Elems), UbView(calcH, f32Elems),
                          UbView(calcKey, f32Elems), fullMask, (uint8_t)repeat,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();
        ReduceSum(UbView(calcH, f32Elems), UbView(calcH, f32Elems), dim);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        // Raw UB deref: the V_S pair above orders the ReduceSum result.
        float hk = *calcH;
        // Ack the scalar read before V reuses calcH/calcKey (Cast below).
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);

        // Convert res/value into calcH/calcKey (reused scratch — holding res/value).
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID5 + curr);
        Cast<float, Dtype, false>(UbView(calcH, f32Elems), UbView(resIn[curr], dtypeElems),
                                  RoundMode::CAST_NONE, fullMask, (uint8_t)repeat,
                                  UnaryRepeatParams(1, 1, 8, dtypeRepStride));
        Cast<float, Dtype, false>(UbView(calcKey, f32Elems), UbView(valIn[curr], dtypeElems),
                                  RoundMode::CAST_NONE, fullMask, (uint8_t)repeat,
                                  UnaryRepeatParams(1, 1, 8, dtypeRepStride));
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(EVENT_ID5 + curr);  // release val/res slot curr

        // --- Derive gate (scalar math). ---
        // The lane-0 chain (count=1 forms): pin the lane-0 window once per work
        // item instead of each call re-running the count-mask dance; the full
        // window is restored before the FMA vector section below.
        SetMask(1);
        Duplicate<float, false>(UbView(scalarRstdH, scalarSlot), hh * invDim + eps, laneMask,
                                (uint8_t)1, (uint16_t)1, (uint8_t)8);
        Duplicate<float, false>(UbView(scalarRstdK, scalarSlot), kk * invDim + eps, laneMask,
                                (uint8_t)1, (uint16_t)1, (uint8_t)8);
        PipeBarrier<PIPE_V>();
        Sqrt<float, false>(UbView(scalarRstdH, scalarSlot), UbView(scalarRstdH, scalarSlot),
                           laneMask, (uint8_t)1, UnaryRepeatParams(1, 1, 8, 8));
        Sqrt<float, false>(UbView(scalarRstdK, scalarSlot), UbView(scalarRstdK, scalarSlot),
                           laneMask, (uint8_t)1, UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        // Raw UB derefs: the V_S pair above orders the Sqrt results.
        float rstdH = 1.0f / *scalarRstdH;
        float rstdK = 1.0f / *scalarRstdK;
        float rstd = rstdH * rstdK;

        // dot = hk * rstd * DIM^-0.5; mag = sqrt(max(|dot|, 1e-6)).
        float dot = hk * rstd * invSqrtDim;
        float absDot = dot < 0.0f ? -dot : dot;
        float magSrc = absDot > 1e-6f ? absDot : 1e-6f;
        Duplicate<float, false>(UbView(scalarMag, scalarSlot), magSrc, laneMask, (uint8_t)1,
                                (uint16_t)1, (uint8_t)8);
        PipeBarrier<PIPE_V>();
        Sqrt<float, false>(UbView(scalarMag, scalarSlot), UbView(scalarMag, scalarSlot), laneMask,
                           (uint8_t)1, UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        // Raw UB deref: the V_S pair above orders the Sqrt result.
        float mag = *scalarMag;

        // copysign(mag, dot): negate mag when dot's sign bit is set.
        union {
            float f;
            int32_t i;
        } u;
        u.f = dot;
        float signedMag = (u.i & 0x80000000) ? -mag : mag;
        // gate = sigmoid(signedMag) = 1/(1+exp(-signedMag)). Reciprocal via
        // scalar divide (not vdiv/vrec).
        Duplicate<float, false>(UbView(scalarGate, scalarSlot), -signedMag, laneMask, (uint8_t)1,
                                (uint16_t)1, (uint8_t)8);
        PipeBarrier<PIPE_V>();
        Exp<float, false>(UbView(scalarGate, scalarSlot), UbView(scalarGate, scalarSlot), laneMask,
                          (uint8_t)1, UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        Adds<float, false>(UbView(scalarGate, scalarSlot), UbView(scalarGate, scalarSlot), 1.0f,
                           laneMask, (uint8_t)1, UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        // Raw UB deref: the V_S pair above orders the Exp/Adds result.
        float gate = 1.0f / *scalarGate;
        ResetMask();

        // mask: gate = mask[t] ? gate : 0
        if (GmView(mask).GetValue(token) == 0) {
            gate = 0.0f;
        }

        // --- FMA + store: out = res + gate·value. ---
        Muls<float, false>(UbView(calcKey, f32Elems), UbView(calcKey, f32Elems), gate, fullMask,
                           (uint8_t)repeat, UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        Add<float, false>(UbView(calcH, f32Elems), UbView(calcH, f32Elems),
                          UbView(calcKey, f32Elems), fullMask, (uint8_t)repeat,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();

        WaitFlag<HardEvent::MTE3_V>(EVENT_ID2 + curr);
        // CAST_NONE and CAST_RINT denote the same round-to-nearest-even for the
        // lossy f32->f16/bf16 conversions; the per-dtype pick exists because
        // dav_c220 implements the CAST_NONE spelling only for f32->f16 (the
        // f32->bf16 CAST_NONE case hits an unsupported-mode assert and emits no
        // instruction). repeat = fullRepeat envelope (dim % 64 == 0).
        constexpr RoundMode kRound =
            std::is_same_v<Dtype, float16_t> ? RoundMode::CAST_NONE : RoundMode::CAST_RINT;
        Cast<Dtype, float, false>(UbView(outIn[curr], dtypeElems), UbView(calcH, f32Elems), kRound,
                                  fullMask, (uint8_t)repeat,
                                  UnaryRepeatParams(1, 1, dtypeRepStride, 8));
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE3>(EVENT_ID2 + curr);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID2 + curr);
        DataCopy(GmView(out + rowOff), UbView(outIn[curr], dtypeElems), dim);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID2 + curr);
        curr = 1 - curr;
    }
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID6);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID4);
}

#define ENGRAM_GATE_FUNC_DEFINE(dtype)                                                            \
    extern "C" __global__ __aicore__ void engram_gate_##dtype(                                    \
        GM_ADDR hidden, GM_ADDR hiddenResidual, GM_ADDR kv, GM_ADDR qw, GM_ADDR kw, GM_ADDR mask, \
        GM_ADDR out, uint32_t numTokens, uint32_t hcMult, uint32_t dim, float eps)                \
    {                                                                                             \
        engram_gate((__gm__ dtype *)hidden, (__gm__ dtype *)hiddenResidual, (__gm__ dtype *)kv,   \
                    (__gm__ dtype *)qw, (__gm__ dtype *)kw, (__gm__ int32_t *)mask,               \
                    (__gm__ dtype *)out, numTokens, hcMult, dim, eps);                            \
    }
#else
#define ENGRAM_GATE_FUNC_DEFINE(dtype)                                                            \
    extern "C" __global__ __aicore__ void engram_gate_##dtype(                                    \
        GM_ADDR hidden, GM_ADDR hiddenResidual, GM_ADDR kv, GM_ADDR qw, GM_ADDR kw, GM_ADDR mask, \
        GM_ADDR out, uint32_t numTokens, uint32_t hcMult, uint32_t dim, float eps)                \
    {                                                                                             \
    }
#endif
