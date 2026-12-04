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
    LocalTensor<Dtype> hIn0(TPosition::VECCALC, (uint32_t)off,
                            (uint32_t)(dtypeLen / sizeof(Dtype)));
    off += dtypeLen;
    LocalTensor<Dtype> hIn1(TPosition::VECCALC, (uint32_t)off,
                            (uint32_t)(dtypeLen / sizeof(Dtype)));
    off += dtypeLen;
    LocalTensor<Dtype> keyIn0(TPosition::VECCALC, (uint32_t)off,
                              (uint32_t)(dtypeLen / sizeof(Dtype)));
    off += dtypeLen;
    LocalTensor<Dtype> keyIn1(TPosition::VECCALC, (uint32_t)off,
                              (uint32_t)(dtypeLen / sizeof(Dtype)));
    off += dtypeLen;
    LocalTensor<Dtype> valIn0(TPosition::VECCALC, (uint32_t)off,
                              (uint32_t)(dtypeLen / sizeof(Dtype)));
    off += dtypeLen;
    LocalTensor<Dtype> valIn1(TPosition::VECCALC, (uint32_t)off,
                              (uint32_t)(dtypeLen / sizeof(Dtype)));
    off += dtypeLen;
    LocalTensor<Dtype> resIn0(TPosition::VECCALC, (uint32_t)off,
                              (uint32_t)(dtypeLen / sizeof(Dtype)));
    off += dtypeLen;
    LocalTensor<Dtype> resIn1(TPosition::VECCALC, (uint32_t)off,
                              (uint32_t)(dtypeLen / sizeof(Dtype)));
    off += dtypeLen;
    LocalTensor<Dtype> outIn0(TPosition::VECCALC, (uint32_t)off,
                              (uint32_t)(dtypeLen / sizeof(Dtype)));
    off += dtypeLen;
    LocalTensor<Dtype> outIn1(TPosition::VECCALC, (uint32_t)off,
                              (uint32_t)(dtypeLen / sizeof(Dtype)));
    off += dtypeLen;
    LocalTensor<Dtype> qwIn(TPosition::VECCALC, (uint32_t)off,
                            (uint32_t)(dtypeLen / sizeof(Dtype)));
    off += dtypeLen;
    LocalTensor<Dtype> kwIn(TPosition::VECCALC, (uint32_t)off,
                            (uint32_t)(dtypeLen / sizeof(Dtype)));
    off += dtypeLen;
    LocalTensor<float> qwF(TPosition::VECCALC, (uint32_t)off, (uint32_t)(f32Len / sizeof(float)));
    off += f32Len;
    LocalTensor<float> calcH(TPosition::VECCALC, (uint32_t)off, (uint32_t)(f32Len / sizeof(float)));
    off += f32Len;
    LocalTensor<float> calcKey(TPosition::VECCALC, (uint32_t)off,
                               (uint32_t)(f32Len / sizeof(float)));
    off += f32Len;
    // Scalar landing buffers: distinct UB words so V's write to one cannot race
    // S's pending read of another. Slot capacity is the 32B-aligned word.
    constexpr uint32_t scalarSlot = ROUND_UP(sizeof(float), UB_BUF_ALIGN_SIZE) / sizeof(float);
    LocalTensor<float> scalarRstdH(TPosition::VECCALC, (uint32_t)off, scalarSlot);
    off += ROUND_UP(sizeof(float), UB_BUF_ALIGN_SIZE);
    LocalTensor<float> scalarRstdK(TPosition::VECCALC, (uint32_t)off, scalarSlot);
    off += ROUND_UP(sizeof(float), UB_BUF_ALIGN_SIZE);
    LocalTensor<float> scalarMag(TPosition::VECCALC, (uint32_t)off, scalarSlot);
    off += ROUND_UP(sizeof(float), UB_BUF_ALIGN_SIZE);
    LocalTensor<float> scalarGate(TPosition::VECCALC, (uint32_t)off, scalarSlot);
    off += ROUND_UP(sizeof(float), UB_BUF_ALIGN_SIZE);
    assert(off <= UB_SIZE);

    LocalTensor<Dtype> hIn[2] = {hIn0, hIn1};
    LocalTensor<Dtype> keyIn[2] = {keyIn0, keyIn1};
    LocalTensor<Dtype> valIn[2] = {valIn0, valIn1};
    LocalTensor<Dtype> resIn[2] = {resIn0, resIn1};
    LocalTensor<Dtype> outIn[2] = {outIn0, outIn1};

    // GM row addressing: one SetGlobalBuffer per input at entry; per-work-item
    // rows are element-offset views. hiddenResidual may be null (unrotated
    // path): the tensor is bound but never dereferenced then — the resid view
    // below aliases hiddenGm instead.
    GlobalTensor<Dtype> hiddenGm;
    GlobalTensor<Dtype> hiddenResidualGm;
    GlobalTensor<Dtype> kvGm;
    GlobalTensor<Dtype> qwGm;
    GlobalTensor<Dtype> kwGm;
    GlobalTensor<int32_t> maskGm;
    GlobalTensor<Dtype> outGm;
    hiddenGm.SetGlobalBuffer(hidden);
    hiddenResidualGm.SetGlobalBuffer(hiddenResidual);
    kvGm.SetGlobalBuffer(kv);
    qwGm.SetGlobalBuffer(qw);
    kwGm.SetGlobalBuffer(kw);
    maskGm.SetGlobalBuffer(mask);
    outGm.SetGlobalBuffer(out);

    PipeBarrier<PIPE_V>();

    // total work = numTokens * hcMult, strided across blocks.
    const uint32_t totalWork = numTokens * hcMult;
    const uint32_t kvStrideT = (hcMult + 1) * dim;  // kv row stride in elements
    const float invDim = (float)1.0 / dim;
    // Precompute dim^-0.5 via Sqrt on the scalar landing word (AIV has no
    // scalar sqrtf); the lane-0 pair runs under one pinned window (the CCE
    // form) instead of the Level-2 count-form mask dance per call.
    SetMask(1);
    Duplicate<float, false>(scalarRstdH, 1.0f / dim, laneMask, (uint8_t)1, (uint16_t)1, (uint8_t)8);
    PipeBarrier<PIPE_V>();
    Sqrt<float, false>(scalarRstdH, scalarRstdH, laneMask, (uint8_t)1,
                       UnaryRepeatParams(1, 1, 8, 8));
    PipeBarrier<PIPE_V>();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    // Raw UB deref: the V_S pair above orders the Sqrt result.
    const float invSqrtDim = *(reinterpret_cast<__ubuf__ float *>(scalarRstdH.GetPhyAddr()));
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
    for (uint32_t work = GetBlockIdx(); work < totalWork; work += uint32_t(GetBlockNum())) {
        const uint32_t token = work / hcMult;
        const uint32_t branch = work % hcMult;
        const uint32_t branchDimOff = branch * dim;
        const uint64_t rowOff = (uint64_t)token * hcMult * dim + branchDimOff;
        // residGm: residual stream (rotated basis). On unrotated checkpoints the
        // caller may pass nullptr (host default) or alias hidden's storage; both
        // mean "inject onto hidden". nullptr aliases hiddenGm (no extra GM load).
        const GlobalTensor<Dtype> residGm =
            (hiddenResidual != nullptr) ? hiddenResidualGm : hiddenGm;
        const uint64_t kvKeyOff = (uint64_t)token * kvStrideT + branchDimOff;
        const uint64_t kvValOff = (uint64_t)token * kvStrideT + hcMult * dim;
        const uint32_t dBytes = dim * sizeof(Dtype);

        // --- Load qw/kw (ID4) and precompute qw·kw into qwF. ---
        // Row copies: host dim % 64 == 0 makes dBytes 32B-aligned, so each row
        // copy is a single full burst.
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID4);
        DataCopy(qwIn, qwGm[branchDimOff], dim);
        DataCopy(kwIn, kwGm[branchDimOff], dim);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID4);

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID4);
        Cast<float, Dtype, false>(qwF, qwIn, RoundMode::CAST_NONE, fullMask, (uint8_t)repeat,
                                  UnaryRepeatParams(1, 1, 8, dtypeRepStride));
        Cast<float, Dtype, false>(calcKey, kwIn, RoundMode::CAST_NONE, fullMask, (uint8_t)repeat,
                                  UnaryRepeatParams(1, 1, 8, dtypeRepStride));
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(EVENT_ID4);

        Mul<float, false>(qwF, qwF, calcKey, fullMask, (uint8_t)repeat,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();

        // --- Load h/key (ID0+curr) and val/res (ID5+curr). ---
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);
        DataCopy(hIn[curr], hiddenGm[rowOff], dim);
        DataCopy(keyIn[curr], kvGm[kvKeyOff], dim);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);

        WaitFlag<HardEvent::V_MTE2>(EVENT_ID5 + curr);
        DataCopy(valIn[curr], kvGm[kvValOff], dim);
        DataCopy(resIn[curr], residGm[rowOff], dim);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID5 + curr);

        // hh = Σ h², kk = Σ key².
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);
        Cast<float, Dtype, false>(calcH, hIn[curr], RoundMode::CAST_NONE, fullMask, (uint8_t)repeat,
                                  UnaryRepeatParams(1, 1, 8, dtypeRepStride));
        Cast<float, Dtype, false>(calcKey, keyIn[curr], RoundMode::CAST_NONE, fullMask,
                                  (uint8_t)repeat, UnaryRepeatParams(1, 1, 8, dtypeRepStride));
        PipeBarrier<PIPE_V>();
        Mul<float, false>(calcH, calcH, calcH, fullMask, (uint8_t)repeat,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        Mul<float, false>(calcKey, calcKey, calcKey, fullMask, (uint8_t)repeat,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();
        // CCE tree-reduction helper.
        ReduceSum(calcH, calcH, dim);
        ReduceSum(calcKey, calcKey, dim);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        // Raw UB derefs: the V_S pair above orders the ReduceSum results.
        float hh = *(reinterpret_cast<__ubuf__ float *>(calcH.GetPhyAddr()));
        float kk = *(reinterpret_cast<__ubuf__ float *>(calcKey.GetPhyAddr()));
        // Ack the scalar reads before V reuses calcH/calcKey (Cast below).
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);

        // hk = Σ (h · (qw·kw) · key). Reconvert h/key from UB (overwrite the
        // reduce scalars). h/key slot curr's last V read.
        Cast<float, Dtype, false>(calcH, hIn[curr], RoundMode::CAST_NONE, fullMask, (uint8_t)repeat,
                                  UnaryRepeatParams(1, 1, 8, dtypeRepStride));
        Cast<float, Dtype, false>(calcKey, keyIn[curr], RoundMode::CAST_NONE, fullMask,
                                  (uint8_t)repeat, UnaryRepeatParams(1, 1, 8, dtypeRepStride));
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);  // release h/key slot curr
        Mul<float, false>(calcH, calcH, qwF, fullMask, (uint8_t)repeat,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();
        Mul<float, false>(calcH, calcH, calcKey, fullMask, (uint8_t)repeat,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();
        ReduceSum(calcH, calcH, dim);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        // Raw UB deref: the V_S pair above orders the ReduceSum result.
        float hk = *(reinterpret_cast<__ubuf__ float *>(calcH.GetPhyAddr()));
        // Ack the scalar read before V reuses calcH/calcKey (Cast below).
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);

        // Convert res/value into calcH/calcKey (reused scratch — holding res/value).
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID5 + curr);
        Cast<float, Dtype, false>(calcH, resIn[curr], RoundMode::CAST_NONE, fullMask,
                                  (uint8_t)repeat, UnaryRepeatParams(1, 1, 8, dtypeRepStride));
        Cast<float, Dtype, false>(calcKey, valIn[curr], RoundMode::CAST_NONE, fullMask,
                                  (uint8_t)repeat, UnaryRepeatParams(1, 1, 8, dtypeRepStride));
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(EVENT_ID5 + curr);  // release val/res slot curr

        // --- Derive gate (scalar math). ---
        // The lane-0 chain (count=1 forms): pin the lane-0 window once per work
        // item instead of each call re-running the count-mask dance; the full
        // window is restored before the FMA vector section below.
        SetMask(1);
        Duplicate<float, false>(scalarRstdH, hh * invDim + eps, laneMask, (uint8_t)1, (uint16_t)1,
                                (uint8_t)8);
        Duplicate<float, false>(scalarRstdK, kk * invDim + eps, laneMask, (uint8_t)1, (uint16_t)1,
                                (uint8_t)8);
        PipeBarrier<PIPE_V>();
        Sqrt<float, false>(scalarRstdH, scalarRstdH, laneMask, (uint8_t)1,
                           UnaryRepeatParams(1, 1, 8, 8));
        Sqrt<float, false>(scalarRstdK, scalarRstdK, laneMask, (uint8_t)1,
                           UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        // Raw UB derefs: the V_S pair above orders the Sqrt results.
        float rstdH = 1.0f / *(reinterpret_cast<__ubuf__ float *>(scalarRstdH.GetPhyAddr()));
        float rstdK = 1.0f / *(reinterpret_cast<__ubuf__ float *>(scalarRstdK.GetPhyAddr()));
        float rstd = rstdH * rstdK;

        // dot = hk * rstd * DIM^-0.5; mag = sqrt(max(|dot|, 1e-6)).
        float dot = hk * rstd * invSqrtDim;
        float absDot = dot < 0.0f ? -dot : dot;
        float magSrc = absDot > 1e-6f ? absDot : 1e-6f;
        Duplicate<float, false>(scalarMag, magSrc, laneMask, (uint8_t)1, (uint16_t)1, (uint8_t)8);
        PipeBarrier<PIPE_V>();
        Sqrt<float, false>(scalarMag, scalarMag, laneMask, (uint8_t)1,
                           UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        // Raw UB deref: the V_S pair above orders the Sqrt result.
        float mag = *(reinterpret_cast<__ubuf__ float *>(scalarMag.GetPhyAddr()));

        // copysign(mag, dot): negate mag when dot's sign bit is set.
        union {
            float f;
            int32_t i;
        } u;
        u.f = dot;
        float signedMag = (u.i & 0x80000000) ? -mag : mag;
        // gate = sigmoid(signedMag) = 1/(1+exp(-signedMag)). Reciprocal via
        // scalar divide (not vdiv/vrec).
        Duplicate<float, false>(scalarGate, -signedMag, laneMask, (uint8_t)1, (uint16_t)1,
                                (uint8_t)8);
        PipeBarrier<PIPE_V>();
        Exp<float, false>(scalarGate, scalarGate, laneMask, (uint8_t)1,
                          UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        Adds<float, false>(scalarGate, scalarGate, 1.0f, laneMask, (uint8_t)1,
                           UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        // Raw UB deref: the V_S pair above orders the Exp/Adds result.
        float gate = 1.0f / *(reinterpret_cast<__ubuf__ float *>(scalarGate.GetPhyAddr()));
        ResetMask();

        // mask: gate = mask[t] ? gate : 0
        if (maskGm.GetValue(token) == 0) {
            gate = 0.0f;
        }

        // --- FMA + store: out = res + gate·value. ---
        Muls<float, false>(calcKey, calcKey, gate, fullMask, (uint8_t)repeat,
                           UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        Add<float, false>(calcH, calcH, calcKey, fullMask, (uint8_t)repeat,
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
        Cast<Dtype, float, false>(outIn[curr], calcH, kRound, fullMask, (uint8_t)repeat,
                                  UnaryRepeatParams(1, 1, dtypeRepStride, 8));
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE3>(EVENT_ID2 + curr);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID2 + curr);
        DataCopy(outGm[rowOff], outIn[curr], dim);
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
