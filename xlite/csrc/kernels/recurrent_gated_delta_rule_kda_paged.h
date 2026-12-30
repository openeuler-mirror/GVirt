/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 *
 * Single-token KDA safe-gate recurrence using vLLM's native [P, Hv, V, K] state
 * (state_v_first, K contiguous). Skeleton shared with
 * recurrent_gated_delta_rule_paged.h (page addressing, MatVec reduction,
 * 64-V-row tiles); differences are the native run_recurrent_kda contract:
 *   - beta is raw: sigmoid(b) in fp32 in-kernel (beta_is_preprocessed=False).
 *   - gate is raw [T, Hk*K]: gate = lowerBound * sigmoid(exp(A_log[h]) *
 *     (g1 + dt_bias)) in fp32 in-kernel (safe_gate); applied as log-decay
 *     per k row: state[k,:] *= exp(gate[k]) -one broadcast vmul per tile.
 *   - A_log [Hk] / dt_bias [Hk*K] are fp32 parameters.
 *   - q/k L2-normalized in-kernel; q additionally scaled by `scale`.
 */
#pragma once
#include "kernel_operator.h"
#include "kernel_macro.h"
#include "../gdn_metadata.h"

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
// Level-0 mask[] element order {low word, high word}: fp32 vector windows take
// the low word, len > 64 spills into the high word.
inline __aicore__ void KdaMask(uint32_t len, uint64_t (&maskArr)[2])
{
    uint64_t temp = len % 64;
    uint64_t mask = ((uint64_t)1 << temp) - 1;

    if (len == 128) {
        maskArr[0] = (uint64_t)-1;
        maskArr[1] = (uint64_t)-1;
    } else if (len >= 64) {
        maskArr[0] = (uint64_t)-1;
        maskArr[1] = mask;
    } else {
        maskArr[0] = mask;
        maskArr[1] = 0;
    }
}

#if __NPU_ARCH__ == 3510
// Per-k decay state[r][k] *= gF[k], register-resident: active lanes match
// the Level-0 form bit-for-bit.
template <typename T>
__simd_vf__ inline void ApplyDecayVF(__ubuf__ T *stateAddr, __ubuf__ T *gateAddr, uint32_t count,
                                     uint32_t rowElems, uint16_t rows)
{
    AscendC::Reg::RegTensor<T> gReg;
    AscendC::Reg::RegTensor<T> sReg;
    AscendC::Reg::MaskReg mask;
    __ubuf__ T *stateRow = stateAddr;
    for (uint16_t r = 0; r < rows; ++r) {
        uint32_t remain = count;
        mask = AscendC::Reg::UpdateMask<T>(remain);
        AscendC::Reg::LoadAlign(gReg, gateAddr);
        AscendC::Reg::LoadAlign(sReg, stateRow);
        AscendC::Reg::Mul(sReg, sReg, gReg, mask);
        AscendC::Reg::StoreAlign(stateRow, sReg, mask);
        stateRow += rowElems;
    }
}
#endif

template <typename Dtype>
class RecurrentGatedDeltaRuleKdaPaged
{
public:
    __aicore__ inline void Init(GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR beta,
                                GM_ADDR gate, GM_ADDR aLog, GM_ADDR dtBias, GM_ADDR state,
                                GM_ADDR out, GM_ADDR indices, uint32_t batch, uint32_t kHeads,
                                uint32_t vHeads, uint32_t kDim, uint32_t vDim, uint64_t pageStride,
                                uint32_t numPages, uint32_t stateFp32, float scale,
                                float lowerBound, float normEps, GM_ADDR cachedLens,
                                uint64_t tableRowStride, uint32_t tableColumns,
                                uint32_t stateBlockSize, uint32_t aligned)
    {
        SetAtomicNone();
        // Pin norm mode + full mask at entry: a previous kernel's mask residue
        // never self-restores.
        SetMaskNorm();
        SetVectorMask<uint8_t>((uint64_t)-1, (uint64_t)-1);
        qGm = (__gm__ Dtype *)query;
        kGm = (__gm__ Dtype *)key;
        vGm = (__gm__ Dtype *)value;
        betaGm = (__gm__ Dtype *)beta;
        gateGm = (__gm__ Dtype *)gate;
        aLogGm = (__gm__ float *)aLog;
        dtBiasGm = (__gm__ float *)dtBias;
        // Native state pages hold fp32 elements when stateFp32, else Dtype;
        // both pointers bind the same GM_ADDR and the call sites select by
        // flag.
        stateF32Gm = (__gm__ float *)state;
        stateDtypeGm = (__gm__ Dtype *)state;
        outGm = (__gm__ Dtype *)out;
        // The page table is read through GmView bindings (GdnStatePage takes
        // one); cachedLens stays a raw __gm__ pointer.
        indicesGm = (__gm__ int32_t *)indices;
        this->batch = batch;
        this->kHeads = kHeads;
        this->vHeads = vHeads;
        this->kDim = kDim;
        this->vDim = vDim;
        this->pageStride = pageStride;
        this->numPages = numPages;
        this->stateFp32 = stateFp32;
        this->scale = scale;
        this->lowerBound = lowerBound;
        this->normEps = normEps;
        this->cachedLens = (__gm__ int32_t *)cachedLens;
        this->tableRowStride = tableRowStride;
        this->tableColumns = tableColumns;
        this->stateBlockSize = stateBlockSize;
        this->aligned = aligned;

        // UB slots are raw __ubuf__ pointers at cumulative byte offsets; use sites
        // pin constant-position views (UbView) so the tensor position stays compile-time.
        uint64_t off = 0;
        ioTmp = reinterpret_cast<__ubuf__ Dtype *>((uintptr_t)off);
        off += 512;
        // Reserve two 64-row staging slots for the 128-row maximum. The second
        // tile's DMA lands while the first tile is still being converted, so the
        // staging area cannot be shared.
        stateTmp = reinterpret_cast<__ubuf__ Dtype *>((uintptr_t)off);
        off += std::is_same<Dtype, float>::value ? 0 : 128 * 128 * sizeof(Dtype);
        qF = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += 512;
        kF = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += 512;
        vF = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += 512;
        gF = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += 512;
        dtBiasF = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += 512;
        onesF = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += 512;
        stateF = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += 128 * 128 * 4;
        product = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += 64 * 128 * 4;
        delta = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        deltaU32 = reinterpret_cast<__ubuf__ uint32_t *>((uintptr_t)off);
        off += 256;
        outF = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += 512;
        reduceTail = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += 256;
        deltaBlocks = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        deltaBlocksU32 = reinterpret_cast<__ubuf__ uint32_t *>((uintptr_t)off);
        off += 64 * 32;
        scalarF = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += 512;
        // Decoupled out staging: the tiny [vDim] store must not be tied to the
        // 32KB state stores, otherwise every head drains all of MTE3.
        outTmp = reinterpret_cast<__ubuf__ Dtype *>((uintptr_t)off);
        off += 128 * sizeof(Dtype);
        assert(off <= UB_SIZE);
        // Prime-per-use: a store flag is raised only by the store that owns it and
        // waited only if it was actually raised in this launch. Nothing is primed
        // here, so a slot that this launch never stores (slot 1 when vDim == 64)
        // cannot block the end-of-launch drain.
        pendingLoad[0] = 0;
        pendingLoad[1] = 0;
        pendingStore[0] = 0;
        pendingStore[1] = 0;
        pendingOut = 0;
        // Full-mask repeat envelope (DIV_ROUND_UP(kDim, 64) x 64 lanes); Level-0
        // reads the entry-pinned full window, avoiding the count-form mask dance.
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        Duplicate<float, false>(UbView(onesF, VEC_ELEMS), 1.0f, fullMask,
                                (uint8_t)DIV_ROUND_UP(kDim, 64), 1, 8);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void LoadVector(const LocalTensor<float> &dst, const GlobalTensor<Dtype> &src,
                                      uint32_t count)
    {
        if constexpr (std::is_same<Dtype, float>::value) {
            CopyGmToUbufAligned(dst, src, count * sizeof(Dtype));
        } else {
            CopyGmToUbufAligned(UbView(ioTmp, IO_ELEMS), src, count * sizeof(Dtype));
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if constexpr (!std::is_same<Dtype, float>::value) {
            // Full-mask repeat envelope: tail lanes beyond count refresh the
            // same stale ioTmp bytes.
            ConvertInput(dst, UbView(ioTmp, IO_ELEMS), (uint16_t)DIV_ROUND_UP(count, 64));
            PipeBarrier<PIPE_V>();
            // The next load reuses ioTmp; a V barrier alone does not prevent
            // its MTE2 write from overtaking this conversion's UB read.
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        }
    }

    __aicore__ inline void StoreVector(const GlobalTensor<Dtype> &dst,
                                       const LocalTensor<float> &src, uint32_t count)
    {
        if constexpr (!std::is_same<Dtype, float>::value) {
            // Inline downcast: the shared ConvertOutput reads the caller's mask
            // register, unsafe after this site's Level-0 partial-mask ops. Both
            // round modes mean round-to-nearest-even; c220 CAST_NONE is f32->f16 only.
            constexpr RoundMode kRound =
                std::is_same<Dtype, float16_t>::value ? RoundMode::CAST_NONE : RoundMode::CAST_RINT;
            uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
            Cast<Dtype, float, false>(UbView(ioTmp, IO_ELEMS), src, kRound, fullMask,
                                      (uint8_t)DIV_ROUND_UP(count, 64),
                                      UnaryRepeatParams(1, 1, 4, 8));
            PipeBarrier<PIPE_V>();
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        if constexpr (std::is_same<Dtype, float>::value) {
            CopyUbufToGmAligned(dst, src, count * sizeof(Dtype));
        } else {
            CopyUbufToGmAligned(dst, UbView(ioTmp, IO_ELEMS), count * sizeof(Dtype));
        }
        FinishStore();
    }

    __aicore__ inline void FinishStore()
    {
        // Reuse of UB staging and subsequent GM reads must wait for DMA writes.
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }

    // FP32 parameter scalar (A_log); `exponent` applies exp in-vector.
    __aicore__ inline float LoadScalarF32(const GlobalTensor<float> &src, bool exponent)
    {
        CopyGmToUbufAligned(UbView(scalarF, ROW_ELEMS), src, sizeof(float));
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if (exponent) {
            // 64-lane envelope; Level-0 false reads the caller-pinned full
            // window (both call sites enter with the entry-pinned full mask).
            uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
            Exp<float, false>(UbView(scalarF, ROW_ELEMS), UbView(scalarF, ROW_ELEMS), fullMask,
                              (uint8_t)1, UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();
        }
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        // Raw UB deref: GetValue's __inout_pipe__(S) adds implicit per-read pipe
        // handling; the V_S pair above orders the Exp result.
        float result = scalarF[0];
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        return result;
    }

    // Sigmoid in fp32 on a contiguous lane buffer: 1 / (1 + exp(-x)).
    __aicore__ inline void SigmoidLane(const LocalTensor<float> &lane, uint32_t repeats)
    {
        // Full-mask repeat envelope: repeats x 64 lanes; Level-0 reads the
        // caller-pinned full window (callers enter right after LoadVector's Cast).
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        Muls<float, false>(lane, lane, (float)-1.0, fullMask, (uint8_t)repeats,
                           UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        Exp<float, false>(lane, lane, fullMask, (uint8_t)repeats, UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        Adds<float, false>(lane, lane, (float)1.0, fullMask, (uint8_t)repeats,
                           UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        Div<float, false>(lane, UbView(onesF, VEC_ELEMS), lane, fullMask, (uint8_t)repeats,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();
    }

    // Both fp32-reduced scalars of this head share one MTE2 wait and one V->S
    // handshake: lane 0 = exp(A_log[kh]), lane 64 = sigmoid(beta_raw).
    // scalarF is 128 floats and both windows are 256B aligned (ReduceSum/Sqrt/Div
    // destinations must be 32B aligned).
    __aicore__ inline void LoadHeadScalars(uint32_t kh, uint64_t betaIdx, float &decayHead,
                                           float &beta)
    {
        CopyGmToUbufAligned(UbView(scalarF, ROW_ELEMS), GmView(aLogGm + kh), sizeof(float));
        if constexpr (std::is_same<Dtype, float>::value) {
            CopyGmToUbufAligned(UbView(scalarF, ROW_ELEMS)[64], GmView(betaGm + betaIdx),
                                sizeof(float));
        } else {
            CopyGmToUbufAligned(UbView(ioTmp, IO_ELEMS), GmView(betaGm + betaIdx), sizeof(Dtype));
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if constexpr (!std::is_same<Dtype, float>::value) {
            ConvertInput(UbView(scalarF, ROW_ELEMS)[64], UbView(ioTmp, IO_ELEMS), 1);
            PipeBarrier<PIPE_V>();
        }
        Exp(UbView(scalarF, ROW_ELEMS), UbView(scalarF, ROW_ELEMS), (int32_t)64);
        SigmoidLane(UbView(scalarF, ROW_ELEMS)[64], 1);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        // Raw UB derefs: the V_S/S_V pair above/below orders the scalar reads
        // (GetValue's S-pipe annotation would arm a sync word per read).
        decayHead = scalarF[0];
        beta = scalarF[64];
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
    }

    // One V->S handshake for both L2 norms (GLM shape only: kDim == 128). Other
    // kDims keep the per-buffer baseline path so the mask envelopes stay exact.
    __aicore__ inline void L2NormPair(float qScaleMul)
    {
        if (kDim != 128) {
            L2Norm(UbView(qF, VEC_ELEMS), qScaleMul);
            L2Norm(UbView(kF, VEC_ELEMS), 1.0f);
            return;
        }
        LocalTensor<float> qUb = UbView(qF, VEC_ELEMS);
        LocalTensor<float> kUb = UbView(kF, VEC_ELEMS);
        LocalTensor<float> productUb = UbView(product, STATE_ELEMS);
        LocalTensor<float> scalarUb = UbView(scalarF, ROW_ELEMS);
        Mul(productUb, qUb, qUb, (int32_t)64);
        Mul(productUb[64], qUb[64], qUb[64], (int32_t)64);
        Mul(productUb[128], kUb, kUb, (int32_t)64);
        Mul(productUb[192], kUb[64], kUb[64], (int32_t)64);
        PipeBarrier<PIPE_V>();
        ReduceSum<float>(scalarF, product, (int32_t)128);
        ReduceSum<float>(scalarF + 64, product + 128, (int32_t)128);
        Adds(scalarUb, scalarUb, normEps, (int32_t)64);
        Adds(scalarUb[64], scalarUb[64], normEps, (int32_t)64);
        PipeBarrier<PIPE_V>();
        Sqrt(scalarUb, scalarUb, (int32_t)64);
        Sqrt(scalarUb[64], scalarUb[64], (int32_t)64);
        PipeBarrier<PIPE_V>();
        Div(scalarUb, UbView(onesF, VEC_ELEMS), scalarUb, (int32_t)64);
        Div(scalarUb[64], UbView(onesF, VEC_ELEMS), scalarUb[64], (int32_t)64);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        // Raw UB derefs: the V_S/S_V pair above/below orders the reads.
        float qs = scalarF[0] * qScaleMul;
        float ks = scalarF[64];
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        Muls(qUb, qUb, qs, (int32_t)128);
        Muls(kUb, kUb, ks, (int32_t)128);
        PipeBarrier<PIPE_V>();
    }

    // beta_raw[t*H + h] -> sigmoid fp32.
    __aicore__ inline float LoadBeta(uint64_t index)
    {
        LoadVector(UbView(scalarF, ROW_ELEMS), GmView(betaGm + index), 1);
        SigmoidLane(UbView(scalarF, ROW_ELEMS), 1);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        // Raw UB deref: GetValue's __inout_pipe__(S) adds implicit per-read pipe
        // handling; the V_S pair above orders the SigmoidLane result.
        float beta = scalarF[0];
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        return beta;
    }

    // Per-head dt_bias slice [kDim], fp32 parameter.
    __aicore__ inline void LoadDtBias(uint32_t kh)
    {
        CopyGmToUbufAligned(UbView(dtBiasF, VEC_ELEMS), GmView(dtBiasGm + (uint64_t)kh * kDim),
                            kDim * sizeof(float));
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }

    // Raw gate row [kDim] -> fp32 log-decay:
    //   log_g = lowerBound * sigmoid(exp(A_log[h]) * (g1 + dt_bias))
    //   gF = exp(log_g)   (decay applied per k row below)
    __aicore__ inline void LoadDecayVec(uint64_t index, float decayHead)
    {
        LocalTensor<float> gUb = UbView(gF, VEC_ELEMS);
        LoadVector(gUb, GmView(gateGm + index), kDim);
        ComputeDecayVec(decayHead);
    }

    __aicore__ inline void ComputeDecayVec(float decayHead)
    {
        LocalTensor<float> gUb = UbView(gF, VEC_ELEMS);
        uint32_t repeats = DIV_ROUND_UP(kDim, 64);
        // Full-mask repeat envelope: repeats x 64 lanes; Level-0 reads the full
        // window (LoadVector's Cast leaves the register untouched, so the entry
        // pin governs).
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        Add<float, false>(gUb, gUb, UbView(dtBiasF, VEC_ELEMS), fullMask, (uint8_t)repeats,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();
        Muls<float, false>(gUb, gUb, decayHead, fullMask, (uint8_t)repeats,
                           UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        SigmoidLane(gUb, repeats);
        Muls<float, false>(gUb, gUb, lowerBound, fullMask, (uint8_t)repeats,
                           UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        Exp<float, false>(gUb, gUb, fullMask, (uint8_t)repeats, UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
    }

    // Per-k decay on the v-first tile: state[r, k] *= gF[k] for 64 rows.
    __aicore__ inline void ApplyDecayAt(uint32_t rowOff)
    {
#if __NPU_ARCH__ == 3510
        for (uint32_t col = 0; col < kDim; col += 64) {
            asc_vf_call<ApplyDecayVF<float>>(stateF + rowOff + col, gF + col, MIN(64u, kDim - col),
                                             kDim, 64);
            PipeBarrier<PIPE_V>();
        }
#else
        uint32_t rowStride = kDim / 8;
        for (uint32_t col = 0; col < kDim; col += 64) {
            uint64_t maskArr[2];
            KdaMask(MIN(64u, kDim - col), maskArr);
            // Level-0: src1 repeat stride 0 broadcasts the gF[col] chunk
            // across all 64 state rows (mask[] carries the low-word window).
            // Disjoint col windows: no UB bytes shared between iterations, so one
            // barrier after the loop covers the RAW against MatVec.
            Mul(UbView(stateF, STATE_ELEMS)[rowOff + col],
                UbView(stateF, STATE_ELEMS)[rowOff + col], UbView(gF, VEC_ELEMS)[col], maskArr,
                (uint8_t)64,
                BinaryRepeatParams(1, 1, 1, (uint8_t)rowStride, (uint8_t)rowStride, 0));
        }
        PipeBarrier<PIPE_V>();
#endif
    }

    __aicore__ inline void ApplyDecay()
    {
        ApplyDecayAt(0);
    }

    // In-kernel L2 norm: rstd = rsqrt(sum(x^2) + eps); q additionally scaled.
    __aicore__ inline void L2Norm(const LocalTensor<float> &buf, float scaleMul)
    {
        LocalTensor<float> productUb = UbView(product, STATE_ELEMS);
        LocalTensor<float> scalarUb = UbView(scalarF, ROW_ELEMS);
        for (uint32_t col = 0; col < kDim; col += 64) {
            // Only the first MIN(64, kDim - col) lanes compute; Level-0
            // programs the exact window with one set_vector_mask (no count-mode
            // dance).
            uint64_t maskArr[2];
            KdaMask(MIN(64u, kDim - col), maskArr);
            Mul(productUb[col], buf[col], buf[col], maskArr, (uint8_t)1,
                BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            PipeBarrier<PIPE_V>();
        }
        // Shared tree reduction: the helper self-manages its mask windows and
        // exits with ResetMask's full window, which the false calls below read.
        ReduceSum<float>(scalarF, product, kDim);
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        Adds<float, false>(scalarUb, scalarUb, normEps, fullMask, (uint8_t)1,
                           UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        // vrsqrt is a fast approximate instruction (~5e-4 relative error); use the
        // exact sqrt+div pair instead so fp32 state matches the reference bit-closely.
        Sqrt<float, false>(scalarUb, scalarUb, fullMask, (uint8_t)1, UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        Div<float, false>(scalarUb, UbView(onesF, VEC_ELEMS), scalarUb, fullMask, (uint8_t)1,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        // Raw UB deref: GetValue's __inout_pipe__(S) adds implicit per-read pipe
        // handling; the V_S pair above orders the Div result.
        float rstd = scalarF[0] * scaleMul;
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        Muls<float, false>(buf, buf, rstd, fullMask, (uint8_t)DIV_ROUND_UP(kDim, 64),
                           UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void LoadState(uint64_t offset)
    {
        uint32_t count = 64 * kDim;
        if (stateFp32 || std::is_same<Dtype, float>::value) {
            CopyGmToUbufAligned(UbView(stateF, STATE_ELEMS), GmView(stateF32Gm + offset),
                                count * 4);
        } else {
            CopyGmToUbufAligned(UbView(stateTmp, STATE_ELEMS), GmView(stateDtypeGm + offset),
                                count * sizeof(Dtype));
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if (!stateFp32) {
            if constexpr (!std::is_same<Dtype, float>::value) {
                // Full-mask repeat envelope: count is a multiple of 64, so the
                // envelope equals the exact element count.
                ConvertInput(UbView(stateF, STATE_ELEMS), UbView(stateTmp, STATE_ELEMS),
                             (uint16_t)(count / 64));
                PipeBarrier<PIPE_V>();
            }
        }
    }

    __aicore__ inline void StoreState(uint64_t offset)
    {
        uint32_t count = 64 * kDim;
        if (!stateFp32) {
            if constexpr (!std::is_same<Dtype, float>::value) {
                // Same inline downcast fork as StoreVector: runs after Level-0
                // partial-mask ops (MatVec's full-window restore feeds it);
                // count is a multiple of 64, so the envelope equals the count.
                constexpr RoundMode kRound = std::is_same<Dtype, float16_t>::value
                                                 ? RoundMode::CAST_NONE
                                                 : RoundMode::CAST_RINT;
                uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
                Cast<Dtype, float, false>(UbView(stateTmp, STATE_ELEMS),
                                          UbView(stateF, STATE_ELEMS), kRound, fullMask,
                                          (uint8_t)(count / 64), UnaryRepeatParams(1, 1, 4, 8));
                PipeBarrier<PIPE_V>();
            }
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        if (stateFp32 || std::is_same<Dtype, float>::value) {
            CopyUbufToGmAligned(GmView(stateF32Gm + offset), UbView(stateF, STATE_ELEMS),
                                count * 4);
        } else {
            CopyUbufToGmAligned(GmView(stateDtypeGm + offset), UbView(stateTmp, STATE_ELEMS),
                                count * sizeof(Dtype));
        }
        FinishStore();
    }

    __aicore__ inline void MatVecAt(const LocalTensor<float> &vec, const LocalTensor<float> &dst,
                                    uint32_t rowOff)
    {
#if __NPU_ARCH__ == 3510
        // Register-resident broadcast-multiply + row reduction on the tile at
        // stateF + rowOff; see MatVecRowReduceVF. The kDim dispatch selects the
        // template form whose fold/reduce structure mirrors the Level-0 branch
        // below. The VF leaves the mask window at the last row count; the exit
        // restore returns the full window the false-form callers read.
        __ubuf__ float *vecAddr = reinterpret_cast<__ubuf__ float *>(vec.GetPhyAddr());
        __ubuf__ float *dstAddr = reinterpret_cast<__ubuf__ float *>(dst.GetPhyAddr());
        if (kDim == 128) {
            asc_vf_call<MatVecRowReduceVF<float, true, false>>(stateF + rowOff, vecAddr, dstAddr,
                                                               64, 64, kDim, 64);
        } else if (kDim > 64) {
            asc_vf_call<MatVecRowReduceVF<float, false, true>>(stateF + rowOff, vecAddr, dstAddr,
                                                               64, kDim - 64, kDim, 64);
        } else {
            asc_vf_call<MatVecRowReduceVF<float, false, false>>(stateF + rowOff, vecAddr, dstAddr,
                                                                kDim, 0, kDim, 64);
        }
        // Drain the VF scalar stores before the next V-pipe reader of dst;
        // then restore the full mask window for the false-form callers.
        PipeBarrier<PIPE_V>();
        SetVectorMask<uint8_t>((uint64_t)-1, (uint64_t)-1);
#else
        uint32_t rowStride = kDim / 8;
        LocalTensor<float> stateUb = UbView(stateF, STATE_ELEMS);
        LocalTensor<float> productUb = UbView(product, STATE_ELEMS);
        LocalTensor<float> reduceTailUb = UbView(reduceTail, ROW_ELEMS);
        for (uint32_t col = 0; col < kDim; col += 64) {
            uint64_t maskArr[2];
            KdaMask(MIN(64u, kDim - col), maskArr);
            // Level-0: vec[col] broadcasts across the 64 state rows (src1
            // repeat stride 0), rows advance by rowStride blocks per repeat.
            Mul(productUb[col], stateUb[rowOff + col], vec[col], maskArr, (uint8_t)64,
                BinaryRepeatParams(1, 1, 1, (uint8_t)rowStride, (uint8_t)rowStride, 0));
        }
        PipeBarrier<PIPE_V>();
        if (kDim == 128) {
            // Fold into the upper half to avoid multi-repeat src0/dst overlap.
            // mask[] gates the 64 low lanes.
            uint64_t maskArr[2];
            KdaMask(64, maskArr);
            Add(productUb[64], productUb, productUb[64], maskArr, (uint8_t)64,
                BinaryRepeatParams(1, 1, 1, 16, 16, 16));
            PipeBarrier<PIPE_V>();
            WholeReduceSum(dst, productUb[64], maskArr, (int32_t)64, 1, 1, 16);
        } else {
            uint64_t maskArr[2];
            KdaMask(MIN(64u, kDim), maskArr);
            WholeReduceSum(dst, productUb, maskArr, (int32_t)64, 1, 1, (int32_t)rowStride);
            if (kDim > 64) {
                PipeBarrier<PIPE_V>();
                uint64_t tailArr[2];
                KdaMask(kDim - 64, tailArr);
                WholeReduceSum(reduceTailUb, productUb[64], tailArr, (int32_t)64, 1, 1,
                               (int32_t)rowStride);
                PipeBarrier<PIPE_V>();
                // WholeReduceSum(true) leaves the tail window in the register;
                // restore the full window the false Add reads (64 lanes).
                SetVectorMask<uint8_t>((uint64_t)-1, (uint64_t)-1);
                uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
                Add<float, false>(dst, dst, reduceTailUb, fullMask, (uint8_t)1,
                                  BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            }
        }
        PipeBarrier<PIPE_V>();
        // Restore the full window for callers: the partial-window ops above
        // leave the last KdaMask window, while the next consumers (false-form
        // Sub/Muls, downcasts) read the entry-pinned full mask.
        SetVectorMask<uint8_t>((uint64_t)-1, (uint64_t)-1);
#endif
    }

    __aicore__ inline void MatVec(const LocalTensor<float> &vec, const LocalTensor<float> &dst)
    {
        MatVecAt(vec, dst, 0);
    }

    // Per-tile state transfer: page rows are contiguous within each 64-row tile
    // (row stride == kDim), so each issued tile is one dense DMA of 64*kDim
    // elements. Decode uses a two-slot ping-pong buffer: slot 0 lives in
    // stateF[0..64*kDim) and slot 1 in stateF[64*kDim..128*kDim), with matching
    // staging slots in stateTmp for non-float Dtype when state is not FP32.
    // Issue the tile loads (slot 0, plus slot 1 when vDim > 64) up front so the
    // second tile's DMA overlaps the first tile's compute/store; in the early-load
    // shape the loads are also issued before the norm/decay prologue. Flag
    // bookkeeping mirrors the hardware semaphores exactly: each SetFlag is
    // consumed by WaitFlag on the owning slot/action or by DrainSlotFlags before
    // exit, so every launch starts with a clean event state.
    // Event ids as pure register arithmetic: class-scope static arrays are not
    // device-addressable, so keep them out of the device path.
    __aicore__ static inline int SlotLoadEvt(uint32_t s)
    {
        return s == 0 ? EVENT_ID1 : EVENT_ID2;
    }
    __aicore__ static inline int SlotStoreEvt(uint32_t s)
    {
        return s == 0 ? EVENT_ID5 : EVENT_ID6;
    }
    static constexpr int kOutStoreEvt = EVENT_ID7;
    // Plain members are initialized inside Init() so these arrays stay
    // device-addressable; in-class initializers can lower to a host-side init
    // blob that device code cannot address.
    uint32_t pendingLoad[2];
    uint32_t pendingStore[2];
    uint32_t pendingOut;
    bool decoupledMode;

    __aicore__ inline void IssueTileLoad(uint32_t tile, uint64_t offset)
    {
        uint32_t count = 64 * kDim;
        uint32_t slot = tile * 64 * kDim;
        // The slot may only be refilled once its previous store retired; waiting
        // per slot (instead of a whole-pipe FinishStore) keeps MTE3 busy. If this
        // launch has not stored the slot yet there is nothing to wait for.
        if (decoupledMode && pendingStore[tile]) {
            WaitFlag<HardEvent::MTE3_MTE2>(SlotStoreEvt(tile));
            pendingStore[tile] = 0;
        }
        if (stateFp32 || std::is_same<Dtype, float>::value) {
            CopyGmToUbufAligned(UbView(stateF + slot, count), GmView(stateF32Gm + offset),
                                count * 4);
        } else {
            CopyGmToUbufAligned(UbView(stateTmp + slot, count), GmView(stateDtypeGm + offset),
                                count * sizeof(Dtype));
        }
        SetFlag<HardEvent::MTE2_V>(SlotLoadEvt(tile));
        pendingLoad[tile] = 1;
    }

    __aicore__ inline void WaitTileLoad(uint32_t tile)
    {
        WaitFlag<HardEvent::MTE2_V>(SlotLoadEvt(tile));
        pendingLoad[tile] = 0;
        if (!stateFp32) {
            if constexpr (!std::is_same<Dtype, float>::value) {
                uint32_t count = 64 * kDim;
                uint32_t slot = tile * 64 * kDim;
                ConvertInput(UbView(stateF + slot, count), UbView(stateTmp + slot, count),
                             (uint16_t)(count / 64));
                PipeBarrier<PIPE_V>();
            }
        }
    }

    __aicore__ inline void StoreTile(uint32_t tile, uint64_t offset)
    {
        uint32_t count = 64 * kDim;
        uint32_t slot = tile * 64 * kDim;
        if (!stateFp32) {
            if constexpr (!std::is_same<Dtype, float>::value) {
                constexpr RoundMode kRound = std::is_same<Dtype, float16_t>::value
                                                 ? RoundMode::CAST_NONE
                                                 : RoundMode::CAST_RINT;
                Cast(UbView(stateTmp + slot, count), UbView(stateF + slot, count), kRound,
                     (uint32_t)(count / 64 * 64));
                PipeBarrier<PIPE_V>();
            }
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        if (stateFp32 || std::is_same<Dtype, float>::value) {
            CopyUbufToGmAligned(GmView(stateF32Gm + offset), UbView(stateF + slot, count),
                                count * 4);
        } else {
            CopyUbufToGmAligned(GmView(stateDtypeGm + offset), UbView(stateTmp + slot, count),
                                count * sizeof(Dtype));
        }
        // The next owner is MTE2, which overwrites this slot. A MTE3_V wait
        // only stalls V and cannot guard that DMA; synchronize MTE3_MTE2.
        // Publish this slot's store; the next load of the same slot consumes it.
        // Outside decoupled mode no cross-head MTE3_MTE2 flag is armed here;
        // the per-head FinishStore at the end of ProcessHead still drains the
        // stores before this slot is reused.
        if (decoupledMode) {
            SetFlag<HardEvent::MTE3_MTE2>(SlotStoreEvt(tile));
            pendingStore[tile] = 1;
        }
    }

    // Out store with its own MTE3 flag and staging buffer: waits only for the
    // previous head's out store (a full head of slack), never for the state DMA.
    __aicore__ inline void OutStoreWait()
    {
        if (pendingOut) {
            WaitFlag<HardEvent::MTE3_V>(kOutStoreEvt);
            pendingOut = 0;
        }
    }

    // FP32 decoupled stores read outF directly, so the next head must wait for
    // the previous store before its first V-pipe write to outF. Non-float
    // stores read outTmp instead and keep their wait in StoreOutDecoupled().
    __aicore__ inline void WaitOutBufferBeforeWrite()
    {
        if constexpr (std::is_same<Dtype, float>::value) {
            OutStoreWait();
        }
    }

    __aicore__ inline void StoreOutDecoupled(uint64_t vo)
    {
        if constexpr (!std::is_same<Dtype, float>::value) {
            constexpr RoundMode kRound =
                std::is_same<Dtype, float16_t>::value ? RoundMode::CAST_NONE : RoundMode::CAST_RINT;
            OutStoreWait();
            Cast(UbView(outTmp, VEC_ELEMS), UbView(outF, VEC_ELEMS), kRound, (uint32_t)vDim);
            PipeBarrier<PIPE_V>();
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        if constexpr (!std::is_same<Dtype, float>::value) {
            CopyUbufToGmAligned(GmView(outGm + vo), UbView(outTmp, VEC_ELEMS),
                                vDim * sizeof(Dtype));
        } else {
            CopyUbufToGmAligned(GmView(outGm + vo), UbView(outF, VEC_ELEMS), vDim * sizeof(float));
        }
        SetFlag<HardEvent::MTE3_V>(kOutStoreEvt);
        pendingOut = 1;
    }

    __aicore__ inline void ProcessHead(uint32_t b, uint32_t h)
    {
        // Decode state ping-pong overview:
        //   slot 0 = state rows [0,64), slot 1 = rows [64,128) of stateF/stateTmp
        //   (vDim == 64 only uses slot 0).
        //   1) IssueTileLoad(0/1): queue both GM->UB MTE2 loads before the prologue.
        //   2) WaitTileLoad(tile): consume this slot's MTE2_V, then update
        //      stateF[slot] on V in place.
        //   3) StoreTile(tile): queue the UB->GM MTE3 write and arm MTE3_MTE2; the
        //      next head's IssueTileLoad(tile) consumes it before refilling the slot.
        //   4) StoreOutDecoupled: output writeback on its own MTE3_V event,
        //      independent of the two state slots.
        // Full-window value shared by the false-form calls below; the register
        // is only re-programmed by partial-window ops whose consumers re-pin.
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        int32_t page = GdnStatePage(GmView(indicesGm), cachedLens, b, tableRowStride, tableColumns,
                                    stateBlockSize, aligned != 0);
        uint64_t vo = ((uint64_t)b * vHeads + h) * vDim;
        if (page <= 0 || (uint32_t)page >= numPages) {
            // Page zero is vLLM's null block; never dereference or update it.
            assert(page <= 0 || (uint32_t)page < numPages);
            // Output-staging guard: before V overwrites outF, wait for the previous
            // head's output MTE3 read when Dtype is float (no-op for BF16/FP16).
            WaitOutBufferBeforeWrite();
            // vDim is a multiple of 64, so the envelope equals vDim.
            Duplicate<float, false>(UbView(outF, VEC_ELEMS), 0.0f, fullMask, (uint8_t)(vDim / 64),
                                    1, 8);
            PipeBarrier<PIPE_V>();
            StoreVector(GmView(outGm + vo), UbView(outF, VEC_ELEMS), vDim);
            return;
        }
        uint32_t kh = h / (vHeads / kHeads);
        uint64_t qo = ((uint64_t)b * kHeads + kh) * kDim;
        LocalTensor<float> qUb = UbView(qF, VEC_ELEMS);
        LocalTensor<float> kUb = UbView(kF, VEC_ELEMS);
        LocalTensor<float> vUb = UbView(vF, VEC_ELEMS);
        LocalTensor<float> gUb = UbView(gF, VEC_ELEMS);
        LocalTensor<float> deltaUb = UbView(delta, ROW_ELEMS);
        LocalTensor<float> outUb = UbView(outF, VEC_ELEMS);
        LocalTensor<float> productUb = UbView(product, STATE_ELEMS);
        LocalTensor<float> deltaBlocksUb = UbView(deltaBlocks, DBLOCKS_ELEMS);
        LocalTensor<uint32_t> deltaU32Ub = UbView(deltaU32, ROW_ELEMS);
        LocalTensor<uint32_t> deltaBlocksU32Ub = UbView(deltaBlocksU32, DBLOCKS_ELEMS);
        float decayHead = 0.0f;
        float beta = 0.0f;
        LoadHeadScalars(kh, (uint64_t)b * vHeads + h, decayHead, beta);
        LoadDtBias(kh);
        LoadVector(qUb, GmView(qGm + qo), kDim);
        LoadVector(kUb, GmView(kGm + qo), kDim);
        LoadVector(vUb, GmView(vGm + vo), vDim);
        // Load the small gate row first, then overlap the two state DMAs with
        // L2/gate vector computation. Other shapes, precisions and B1 retain
        // the existing order; no extra workspace or cross-core flag is needed.
        const bool earlyLoad = batch >= 16 && kDim == 128 && vDim == 128 && stateFp32 &&
                               std::is_same<Dtype, bfloat16_t>::value;
        if (earlyLoad) {
            LoadVector(gUb, GmView(gateGm + qo), kDim);
        } else {
            L2NormPair(scale);
            LoadDecayVec(qo, decayHead);
        }
        uint64_t headOffset = (uint64_t)page * pageStride + (uint64_t)h * vDim * kDim;
        // Ping-pong step 1 (producer): queue both 32KB tile loads on MTE2 before the
        // prologue. Slot 0 fills while V runs the prologue; slot 1 fills while V
        // computes tile 0. IssueTileLoad only arms MTE2_V(SlotLoadEvt) and returns.
        IssueTileLoad(0, headOffset);
        if (vDim > 64) {
            IssueTileLoad(1, headOffset + 64 * kDim);
        }
        if (earlyLoad) {
            L2NormPair(scale);
            ComputeDecayVec(decayHead);
        }
        // Ping-pong steps 2-3: two iterations (row 0 -> slot 0, row 64 -> slot 1).
        // Each iteration waits its slot, updates it on V, then queues its MTE3 writeback.
        for (uint32_t row = 0; row < vDim; row += 64) {
            uint32_t rowOff = row * kDim;
            // Step 2 (consume): wait this slot's MTE2_V; for BF16/FP16 state,
            // WaitTileLoad also upcasts stateTmp[slot] into stateF[slot].
            WaitTileLoad(row == 0 ? 0 : 1);
            // V updates only this slot: stateF[rowOff .. rowOff + 64*kDim).
            ApplyDecayAt(rowOff);
            MatVecAt(kUb, deltaUb, rowOff);
            Sub<float, false>(deltaUb, vUb[row], deltaUb, fullMask, (uint8_t)1,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            PipeBarrier<PIPE_V>();
            Muls<float, false>(deltaUb, deltaUb, beta, fullMask, (uint8_t)1,
                               UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();
#if __NPU_ARCH__ == 3510
            for (uint32_t col = 0; col < kDim; col += 64) {
                asc_vf_call<OuterProductAccVF<float>>(stateF + rowOff + col, delta, kF + col,
                                                      MIN(64u, kDim - col), kDim, 64);
                PipeBarrier<PIPE_V>();
            }
#else
            // Each delta scalar becomes one 32B block, reused across K blocks;
            // the u32 LocalTensor views bind the same fp32 addresses.
            Brcb(deltaBlocksU32Ub, deltaU32Ub, (uint8_t)8, BrcbRepeatParams(1, 8));
            PipeBarrier<PIPE_V>();
            uint32_t rowStride = kDim / 8;
            for (uint32_t col = 0; col < kDim; col += 64) {
                uint64_t maskArr[2];
                KdaMask(MIN(64u, kDim - col), maskArr);
                // Separate multiply/add avoids the A2 vmadd broadcast hazard.
                // Level-0 keeps the deltaBlocks block broadcast (src0 block
                // stride 0, src1 repeat stride 0) and the row strides.
                Mul(productUb[col], deltaBlocksUb, kUb[col], maskArr, (uint8_t)64,
                    BinaryRepeatParams(1, 0, 1, (uint8_t)rowStride, 1, 0));
                PipeBarrier<PIPE_V>();
                Add(UbView(stateF, STATE_ELEMS)[rowOff + col],
                    UbView(stateF, STATE_ELEMS)[rowOff + col], productUb[col], maskArr, (uint8_t)64,
                    BinaryRepeatParams(1, 1, 1, (uint8_t)rowStride, (uint8_t)rowStride,
                                       (uint8_t)rowStride));
            }
#endif
            PipeBarrier<PIPE_V>();
            if (row == 0) {
                // Output-staging guard for the first out row (float Dtype only).
                WaitOutBufferBeforeWrite();
            }
            MatVecAt(qUb, outUb[row], rowOff);
            // Ping-pong step 3 (drain): queue this slot's MTE3 writeback and arm
            // MTE3_MTE2(SlotStoreEvt); do not wait here. The next IssueTileLoad()
            // of this slot consumes the flag before refilling it.
            StoreTile(row == 0 ? 0 : 1, headOffset + (uint64_t)row * kDim);
        }
        if (decoupledMode) {
            // Step 4 (output): independent outTmp staging + EVENT_ID7; never waits
            // on either state slot's MTE3 store.
            StoreOutDecoupled(vo);
        } else {
            // Non-decoupled path: drain all MTE3 stores of this head, then write output.
            FinishStore();
            StoreVector(GmView(outGm + vo), outUb, vDim);
        }
    }

    // One task owns a sequence/head/V tile; FP32 scratch stays in UB. Token t of
    // span [start, end) snapshots to column 1+(t-start) while within [1, C-4]
    // (0 = skip; C-3 = conv page). The span-final token falls back to col 0 when
    // its target is null/out-of-range, so non-spec rows persist their final state.
    __aicore__ inline void ProcessPrefillTile(const GlobalTensor<int32_t> &boundsGm,
                                              const GlobalTensor<int32_t> &hasInitialGm,
                                              uint32_t tokens, uint32_t b, uint32_t h, uint32_t row)
    {
        // Full-window value shared by the false-form calls below; the register
        // stays entry-pinned except under partial-window ops (MatVec re-pins).
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        int32_t start = boundsGm.GetValue(b), end = boundsGm.GetValue(b + 1);
        assert(start >= 0 && end >= start && (uint32_t)end <= tokens);
        if (start < 0 || end < start || (uint32_t)end > tokens || start == end) {
            return;
        }
        int32_t page = indicesGm[(uint64_t)b * tableRowStride];
        if (page <= 0 || (uint32_t)page >= numPages) {
            assert(page <= 0 || (uint32_t)page < numPages);
            Duplicate<float, false>(UbView(outF, VEC_ELEMS), 0.0f, fullMask, (uint8_t)1, 1, 8);
            PipeBarrier<PIPE_V>();
            for (int32_t t = start; t < end; ++t) {
                StoreVector(GmView(outGm + ((uint64_t)t * vHeads + h) * vDim + row),
                            UbView(outF, VEC_ELEMS), 64);
            }
            return;
        }
        uint32_t kh = h / (vHeads / kHeads);
        float decayHead = LoadScalarF32(GmView(aLogGm + kh), true);
        LoadDtBias(kh);
        uint64_t offset = (uint64_t)page * pageStride + ((uint64_t)h * vDim + row) * kDim;
        if (hasInitialGm.GetValue(b)) {
            LoadState(offset);
        } else {
            // The kDim*64 envelope covers the whole 64-row state tile.
            Duplicate<float, false>(UbView(stateF, STATE_ELEMS), 0.0f, fullMask, (uint8_t)kDim, 1,
                                    8);
            PipeBarrier<PIPE_V>();
        }
        LocalTensor<float> qUb = UbView(qF, VEC_ELEMS);
        LocalTensor<float> kUb = UbView(kF, VEC_ELEMS);
        LocalTensor<float> vUb = UbView(vF, VEC_ELEMS);
        LocalTensor<float> deltaUb = UbView(delta, ROW_ELEMS);
        LocalTensor<float> outUb = UbView(outF, VEC_ELEMS);
        LocalTensor<float> productUb = UbView(product, STATE_ELEMS);
        LocalTensor<float> deltaBlocksUb = UbView(deltaBlocks, DBLOCKS_ELEMS);
        LocalTensor<uint32_t> deltaU32Ub = UbView(deltaU32, ROW_ELEMS);
        LocalTensor<uint32_t> deltaBlocksU32Ub = UbView(deltaBlocksU32, DBLOCKS_ELEMS);
        LocalTensor<float> stateUb = UbView(stateF, STATE_ELEMS);
        for (int32_t t = start; t < end; ++t) {
            uint64_t qo = ((uint64_t)t * kHeads + kh) * kDim;
            uint64_t vo = ((uint64_t)t * vHeads + h) * vDim + row;
            LoadVector(qUb, GmView(qGm + qo), kDim);
            LoadVector(kUb, GmView(kGm + qo), kDim);
            LoadVector(vUb, GmView(vGm + vo), 64);
            L2Norm(qUb, scale);
            L2Norm(kUb, 1.0f);
            float beta = LoadBeta((uint64_t)t * vHeads + h);
            LoadDecayVec(((uint64_t)t * kHeads + kh) * kDim, decayHead);
            ApplyDecay();
            MatVec(kUb, deltaUb);
            Sub<float, false>(deltaUb, vUb, deltaUb, fullMask, (uint8_t)1,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            PipeBarrier<PIPE_V>();
            Muls<float, false>(deltaUb, deltaUb, beta, fullMask, (uint8_t)1,
                               UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();
#if __NPU_ARCH__ == 3510
            for (uint32_t col = 0; col < kDim; col += 64) {
                asc_vf_call<OuterProductAccVF<float>>(stateF + col, delta, kF + col,
                                                      MIN(64u, kDim - col), kDim, 64);
                PipeBarrier<PIPE_V>();
            }
#else
            Brcb(deltaBlocksU32Ub, deltaU32Ub, (uint8_t)8, BrcbRepeatParams(1, 8));
            PipeBarrier<PIPE_V>();
            uint32_t rowStride = kDim / 8;
            for (uint32_t col = 0; col < kDim; col += 64) {
                uint64_t maskArr[2];
                KdaMask(MIN(64u, kDim - col), maskArr);
                Mul(productUb[col], deltaBlocksUb, kUb[col], maskArr, (uint8_t)64,
                    BinaryRepeatParams(1, 0, 1, (uint8_t)rowStride, 1, 0));
                PipeBarrier<PIPE_V>();
                Add(stateUb[col], stateUb[col], productUb[col], maskArr, (uint8_t)64,
                    BinaryRepeatParams(1, 1, 1, (uint8_t)rowStride, (uint8_t)rowStride,
                                       (uint8_t)rowStride));
                PipeBarrier<PIPE_V>();
            }
#endif
            MatVec(qUb, outUb);
            StoreVector(GmView(outGm + vo), outUb, 64);
            uint64_t rowBase = (uint64_t)b * tableRowStride;
            uint32_t col = (uint32_t)(t - start) + 1;
            int32_t writePage = 0;
            if (tableColumns > 3 && col < tableColumns - 3) {
                writePage = indicesGm[rowBase + col];
            }
            if (writePage == 0 && t == end - 1) {
                writePage = indicesGm[rowBase];
            }
            if (writePage > 0 && (uint32_t)writePage < numPages) {
                StoreState((uint64_t)writePage * pageStride + ((uint64_t)h * vDim + row) * kDim);
            } else {
                assert(writePage <= 0 || (uint32_t)writePage < numPages);
            }
        }
    }

    __aicore__ inline void ProcessPrefill(GM_ADDR starts, GM_ADDR initial, uint32_t tokens)
    {
        GlobalTensor<int32_t> boundsGm;
        GlobalTensor<int32_t> hasInitialGm;
        boundsGm.SetGlobalBuffer((__gm__ int32_t *)starts);
        hasInitialGm.SetGlobalBuffer((__gm__ int32_t *)initial);
        uint32_t tiles = vDim / 64;
        for (uint32_t task = block_idx; task < batch * vHeads * tiles; task += block_num) {
            uint32_t row = (task % tiles) * 64;
            uint32_t h = (task / tiles) % vHeads;
            uint32_t b = task / (tiles * vHeads);
            ProcessPrefillTile(boundsGm, hasInitialGm, tokens, b, h, row);
        }
    }

    // Drain any per-use flags still armed at kernel exit so the next launch
    // starts from a clean event state.
    __aicore__ inline void DrainSlotFlags()
    {
        for (uint32_t s = 0; s < 2; ++s) {
            if (pendingLoad[s]) {
                WaitFlag<HardEvent::MTE2_V>(SlotLoadEvt(s));
                pendingLoad[s] = 0;
            }
            if (pendingStore[s]) {
                WaitFlag<HardEvent::MTE3_MTE2>(SlotStoreEvt(s));
                pendingStore[s] = 0;
            }
        }
        if (pendingOut) {
            WaitFlag<HardEvent::MTE3_V>(kOutStoreEvt);
            pendingOut = 0;
        }
    }

    __aicore__ inline void Process()
    {
        // Use decoupled per-slot store handshakes for batch >= 8; below that
        // the per-head drain is cheaper (measured: batch 1 regresses ~10% with
        // the decoupled path). This is an empirical batch threshold and does not
        // assume a fixed number of heads per core.
        decoupledMode = batch >= 8;
        // Contiguous core chunk: strided round-robin steps a core's GM address by
        // blockDim*64KB between tasks, which defeats HBM row reuse. Read the bare
        // block builtins once: the AscendC accessors re-derive per evaluation.
        uint32_t total = batch * vHeads;
        uint32_t bn = block_num;
        uint32_t bi = block_idx;
        uint32_t begin = (uint32_t)(((uint64_t)total * bi) / bn);
        uint32_t end = (uint32_t)(((uint64_t)total * (bi + 1)) / bn);
        for (uint32_t idx = begin; idx < end; ++idx) {
            ProcessHead(idx / vHeads, idx % vHeads);
        }
        DrainSlotFlags();
    }

private:
    // Fixed UB slot element counts for the UbView bindings (compile-time, the
    // slots never depend on runtime shape).
    static constexpr uint32_t IO_ELEMS = 512 / sizeof(Dtype);  // ioTmp staging (512 B)
    static constexpr uint32_t VEC_ELEMS = 128;                 // qF/kF/vF/gF family vector rows
    static constexpr uint32_t ROW_ELEMS = 64;           // 64-lane rows (delta/reduceTail/scalarF)
    static constexpr uint32_t STATE_ELEMS = 64 * 128;   // state tile: 64 V rows x max K 128
    static constexpr uint32_t DBLOCKS_ELEMS = 64 * 32;  // deltaBlocks Brcb spread
    __gm__ Dtype *qGm, *kGm, *vGm, *betaGm, *gateGm, *outGm;
    __gm__ float *aLogGm, *dtBiasGm;
    // Native state pages: fp32 elements when stateFp32, else Dtype; both
    // pointers bind the same GM_ADDR (call sites select by the stateFp32 flag).
    __gm__ float *stateF32Gm;
    __gm__ Dtype *stateDtypeGm;
    // indicesGm is the raw page-table pointer (GdnStatePage / scalar reads take
    // GmView bindings); cachedLens stays a raw __gm__ pointer (GdnStatePage
    // consumes it).
    __gm__ int32_t *indicesGm, *cachedLens;
    uint64_t tableRowStride;
    uint32_t tableColumns, stateBlockSize, aligned;
    // UB slots as raw __ubuf__ pointers; use sites pin constant-position views
    // (UbView) so the tensor position stays compile-time.
    __ubuf__ Dtype *ioTmp, *stateTmp, *outTmp;
    __ubuf__ float *qF, *kF, *vF, *gF, *dtBiasF, *onesF, *stateF, *product, *delta, *outF;
    __ubuf__ float *reduceTail, *deltaBlocks, *scalarF;
    // Same-address u32 pointers of delta/deltaBlocks for the Brcb lane
    // broadcast.
    __ubuf__ uint32_t *deltaU32, *deltaBlocksU32;
    uint32_t batch, kHeads, vHeads, kDim, vDim, numPages, stateFp32;
    uint64_t pageStride;
    float scale, lowerBound, normEps;
};
#define RECURRENT_GATED_DELTA_RULE_KDA_PAGED_BODY(dtype)                                     \
    RecurrentGatedDeltaRuleKdaPaged<dtype> op;                                               \
    op.Init(query, key, value, beta, gate, aLog, dtBias, state, out, indices, batch, kHeads, \
            vHeads, kDim, vDim, pageStride, numPages, stateFp32, scale, lowerBound, normEps, \
            cachedLens, tableRowStride, tableColumns, stateBlockSize, aligned);              \
    op.Process();
#else
#define RECURRENT_GATED_DELTA_RULE_KDA_PAGED_BODY(dtype)
#endif
#define RECURRENT_GATED_DELTA_RULE_KDA_PAGED_FUNC_DEFINE(dtype)                              \
    extern "C" __global__ __aicore__ void recurrent_gated_delta_rule_kda_paged_##dtype(      \
        GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR beta, GM_ADDR gate, GM_ADDR aLog, \
        GM_ADDR dtBias, GM_ADDR state, GM_ADDR out, GM_ADDR indices, uint32_t batch,         \
        uint32_t kHeads, uint32_t vHeads, uint32_t kDim, uint32_t vDim, uint64_t pageStride, \
        uint32_t numPages, uint32_t stateFp32, float scale, float lowerBound, float normEps, \
        GM_ADDR cachedLens, uint64_t tableRowStride, uint32_t tableColumns,                  \
        uint32_t stateBlockSize, uint32_t aligned)                                           \
    {                                                                                        \
        RECURRENT_GATED_DELTA_RULE_KDA_PAGED_BODY(dtype)                                     \
    }

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
#define RECURRENT_GATED_DELTA_RULE_KDA_PREFILL_PAGED_BODY(dtype)                             \
    RecurrentGatedDeltaRuleKdaPaged<dtype> op;                                               \
    op.Init(query, key, value, beta, gate, aLog, dtBias, state, out, indices, batch, kHeads, \
            vHeads, kDim, vDim, pageStride, numPages, stateFp32, scale, lowerBound, normEps, \
            nullptr, tableRowStride, tableColumns, 0, 0);                                    \
    op.ProcessPrefill(starts, initial, tokens);
#else
#define RECURRENT_GATED_DELTA_RULE_KDA_PREFILL_PAGED_BODY(dtype)
#endif
#define RECURRENT_GATED_DELTA_RULE_KDA_PREFILL_PAGED_FUNC_DEFINE(dtype)                         \
    extern "C" __global__ __aicore__ void recurrent_gated_delta_rule_kda_prefill_paged_##dtype( \
        GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR beta, GM_ADDR gate, GM_ADDR aLog,    \
        GM_ADDR dtBias, GM_ADDR state, GM_ADDR out, GM_ADDR indices, uint32_t batch,            \
        uint32_t kHeads, uint32_t vHeads, uint32_t kDim, uint32_t vDim, uint64_t pageStride,    \
        uint32_t numPages, uint32_t stateFp32, float scale, float lowerBound, float normEps,    \
        GM_ADDR starts, GM_ADDR initial, uint64_t tableRowStride, uint32_t tableColumns,        \
        uint32_t tokens)                                                                        \
    {                                                                                           \
        RECURRENT_GATED_DELTA_RULE_KDA_PREFILL_PAGED_BODY(dtype)                                \
    }
