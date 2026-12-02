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
        // Pin norm mode + full mask at entry: a previous kernel on this core
        // may leave a count-mode/partial mask residue (mask state never
        // self-restores).
        set_mask_norm();
        set_vector_mask((uint64_t)-1, (uint64_t)-1);
        qGm.SetGlobalBuffer((__gm__ Dtype *)query);
        kGm.SetGlobalBuffer((__gm__ Dtype *)key);
        vGm.SetGlobalBuffer((__gm__ Dtype *)value);
        betaGm.SetGlobalBuffer((__gm__ Dtype *)beta);
        gateGm.SetGlobalBuffer((__gm__ Dtype *)gate);
        aLogGm.SetGlobalBuffer((__gm__ float *)aLog);
        dtBiasGm.SetGlobalBuffer((__gm__ float *)dtBias);
        // Native state pages hold fp32 elements when stateFp32, else Dtype;
        // both views bind the same GM_ADDR and the call sites select by flag.
        stateF32Gm.SetGlobalBuffer((__gm__ float *)state);
        stateDtypeGm.SetGlobalBuffer((__gm__ Dtype *)state);
        outGm.SetGlobalBuffer((__gm__ Dtype *)out);
        // The page table is read through the indicesTableGm tensor view
        // (GdnStatePage takes it); cachedLens stays a raw __gm__ pointer.
        indicesTableGm.SetGlobalBuffer((__gm__ int32_t *)indices);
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

        // UB slots bind via the (TPosition, addr, size) LocalTensor ctor at
        // cumulative byte offsets.
        uint64_t off = 0;
        ioTmp = LocalTensor<Dtype>(TPosition::VECCALC, (uint32_t)off, 512 / sizeof(Dtype));
        off += 512;
        stateTmp = LocalTensor<Dtype>(TPosition::VECCALC, (uint32_t)off,
                                      std::is_same<Dtype, float>::value ? 0 : 64 * 128);
        off += std::is_same<Dtype, float>::value ? 0 : 64 * 128 * sizeof(Dtype);
        qF = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, 512 / sizeof(float));
        off += 512;
        kF = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, 512 / sizeof(float));
        off += 512;
        vF = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, 512 / sizeof(float));
        off += 512;
        gF = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, 512 / sizeof(float));
        off += 512;
        dtBiasF = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, 512 / sizeof(float));
        off += 512;
        onesF = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, 512 / sizeof(float));
        off += 512;
        stateF = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, 64 * 128);
        off += 64 * 128 * 4;
        product = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, 64 * 128);
        off += 64 * 128 * 4;
        delta = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, 64);
        deltaU32 = LocalTensor<uint32_t>(TPosition::VECCALC, (uint32_t)off, 64);
        off += 256;
        outF = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, 512 / sizeof(float));
        off += 512;
        reduceTail = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, 64);
        off += 256;
        deltaBlocks = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, 64 * 32);
        deltaBlocksU32 = LocalTensor<uint32_t>(TPosition::VECCALC, (uint32_t)off, 64 * 32);
        off += 64 * 32;
        scalarF = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, 64);
        off += 256;
        assert(off <= UB_SIZE);
        // Full-mask repeat envelope: DIV_ROUND_UP(kDim, 64) x 64 lanes.
        Duplicate(onesF, 1.0f, (int32_t)(DIV_ROUND_UP(kDim, 64) * 64));
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void LoadVector(const LocalTensor<float> &dst, const GlobalTensor<Dtype> &src,
                                      uint32_t count)
    {
        if constexpr (std::is_same<Dtype, float>::value) {
            CopyGmToUbufAligned(dst, src, count * sizeof(Dtype));
        } else {
            CopyGmToUbufAligned(ioTmp, src, count * sizeof(Dtype));
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if constexpr (!std::is_same<Dtype, float>::value) {
            // Full-mask repeat envelope: tail lanes beyond count refresh the
            // same stale ioTmp bytes.
            ConvertInput(dst, ioTmp, (uint16_t)DIV_ROUND_UP(count, 64));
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
            // f32->Dtype downcast over the repeat*64-lane envelope, kept inline:
            // the shared ConvertOutput reads the caller's mask register and this
            // site runs right after Level-0 partial-mask ops. CAST_NONE and
            // CAST_RINT both denote round-to-nearest-even (CANN RoundMode doc),
            // but dav_c220 implements the CAST_NONE spelling only for f32->f16;
            // f32->bf16 must take the CAST_RINT spelling.
            constexpr RoundMode kRound =
                std::is_same<Dtype, float16_t>::value ? RoundMode::CAST_NONE : RoundMode::CAST_RINT;
            Cast(ioTmp, src, kRound, (uint32_t)(DIV_ROUND_UP(count, 64) * 64));
            PipeBarrier<PIPE_V>();
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        if constexpr (std::is_same<Dtype, float>::value) {
            CopyUbufToGmAligned(dst, src, count * sizeof(Dtype));
        } else {
            CopyUbufToGmAligned(dst, ioTmp, count * sizeof(Dtype));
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
        CopyGmToUbufAligned(scalarF, src, sizeof(float));
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if (exponent) {
            // 64-lane envelope; Level-0 under the ambient full window instead of
            // the count form's per-call mask dance.
            uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
            Exp<float, false>(scalarF, scalarF, fullMask, (uint8_t)1,
                              UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();
        }
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        // Raw UB deref: GetValue's __inout_pipe__(S) adds implicit per-read pipe
        // handling; the V_S pair above orders the Exp result.
        float result = *(reinterpret_cast<__ubuf__ float *>(scalarF.GetPhyAddr()));
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        return result;
    }

    // Sigmoid in fp32 on a contiguous lane buffer: 1 / (1 + exp(-x)).
    __aicore__ inline void SigmoidLane(const LocalTensor<float> &lane, uint32_t repeats)
    {
        // Level-0 under the ambient full window: the count forms re-emitted the
        // mask dance per call (envelope = repeats * 64 lanes).
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        Muls<float, false>(lane, lane, (float)-1.0, fullMask, (uint8_t)repeats,
                           UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        Exp<float, false>(lane, lane, fullMask, (uint8_t)repeats, UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        Adds<float, false>(lane, lane, (float)1.0, fullMask, (uint8_t)repeats,
                           UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        Div<float, false>(lane, onesF, lane, fullMask, (uint8_t)repeats,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();
    }

    // beta_raw[t*H + h] -> sigmoid fp32.
    __aicore__ inline float LoadBeta(uint64_t index)
    {
        LoadVector(scalarF, betaGm[index], 1);
        SigmoidLane(scalarF, 1);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        // Raw UB deref: GetValue's __inout_pipe__(S) adds implicit per-read pipe
        // handling; the V_S pair above orders the SigmoidLane result.
        float beta = *(reinterpret_cast<__ubuf__ float *>(scalarF.GetPhyAddr()));
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        return beta;
    }

    // Per-head dt_bias slice [kDim], fp32 parameter.
    __aicore__ inline void LoadDtBias(uint32_t kh)
    {
        CopyGmToUbufAligned(dtBiasF, dtBiasGm[(uint64_t)kh * kDim], kDim * sizeof(float));
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }

    // Raw gate row [kDim] -> fp32 log-decay:
    //   log_g = lowerBound * sigmoid(exp(A_log[h]) * (g1 + dt_bias))
    //   gF = exp(log_g)   (decay applied per k row below)
    __aicore__ inline void LoadDecayVec(uint64_t index, float decayHead)
    {
        LoadVector(gF, gateGm[index], kDim);
        uint32_t repeats = DIV_ROUND_UP(kDim, 64);
        // Level-0 under the ambient full window: the count forms re-emitted the
        // mask dance per call (envelope = repeats * 64 lanes).
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        Add<float, false>(gF, gF, dtBiasF, fullMask, (uint8_t)repeats,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();
        Muls<float, false>(gF, gF, decayHead, fullMask, (uint8_t)repeats,
                           UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        SigmoidLane(gF, repeats);
        Muls<float, false>(gF, gF, lowerBound, fullMask, (uint8_t)repeats,
                           UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        Exp<float, false>(gF, gF, fullMask, (uint8_t)repeats, UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
    }

    // Per-k decay on the v-first tile: state[r, k] *= gF[k] for 64 rows.
    __aicore__ inline void ApplyDecay()
    {
        uint32_t rowStride = kDim / 8;
        // One pin covers every full 64-col chunk (KdaMask(64) = {full, 0}); the
        // calls below read it (isSetMask=false) instead of each re-emitting
        // set_vector_mask. An odd-kDim tail chunk pins its own window and
        // restores the full window after (partial low word would clip
        // downstream ambient readers).
        uint64_t maskArr[2] = {(uint64_t)-1, 0};
        uint32_t fullEnd = kDim & ~(64u - 1);
        if (fullEnd > 0) {
            set_vector_mask(maskArr[1], maskArr[0]);
            for (uint32_t col = 0; col < fullEnd; col += 64) {
                // Level-0: src1 repeat stride 0 broadcasts the gF[col] chunk
                // across all 64 state rows (mask[] carries the low-word window).
                Mul<float, false>(
                    stateF[col], stateF[col], gF[col], maskArr, (uint8_t)64,
                    BinaryRepeatParams(1, 1, 1, (uint8_t)rowStride, (uint8_t)rowStride, 0));
                PipeBarrier<PIPE_V>();
            }
        }
        if (fullEnd < kDim) {
            uint64_t tailArr[2];
            KdaMask(kDim - fullEnd, tailArr);
            set_vector_mask(tailArr[1], tailArr[0]);
            Mul<float, false>(
                stateF[fullEnd], stateF[fullEnd], gF[fullEnd], tailArr, (uint8_t)64,
                BinaryRepeatParams(1, 1, 1, (uint8_t)rowStride, (uint8_t)rowStride, 0));
            PipeBarrier<PIPE_V>();
            set_vector_mask((uint64_t)-1, (uint64_t)-1);
        }
    }

    // In-kernel L2 norm: rstd = rsqrt(sum(x^2) + eps); q additionally scaled.
    __aicore__ inline void L2Norm(const LocalTensor<float> &buf, float scaleMul)
    {
        // Level-0 forms under the ambient full window: the count forms re-emitted
        // the mask dance per call. The square loop runs the KdaMask window per
        // 64-lane chunk (full chunks share one {full, 0} pin; an odd-kDim tail
        // chunk pins its own window and restores the full window after).
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        uint32_t fullEnd = kDim & ~(64u - 1);
        if (fullEnd > 0) {
            uint64_t maskArr[2] = {(uint64_t)-1, 0};
            set_vector_mask(maskArr[1], maskArr[0]);
            for (uint32_t col = 0; col < fullEnd; col += 64) {
                // Only the first MIN(64, kDim - col) lanes compute (window-masked).
                Mul<float, false>(product[col], buf[col], buf[col], maskArr, (uint8_t)1,
                                  BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                PipeBarrier<PIPE_V>();
            }
        }
        if (fullEnd < kDim) {
            uint64_t tailArr[2];
            KdaMask(kDim - fullEnd, tailArr);
            set_vector_mask(tailArr[1], tailArr[0]);
            Mul<float, false>(product[fullEnd], buf[fullEnd], buf[fullEnd], tailArr, (uint8_t)1,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            PipeBarrier<PIPE_V>();
            // Partial low word: restore full for the ambient readers below
            // (ReduceSum manages its own masks and leaves the full window).
            set_vector_mask((uint64_t)-1, (uint64_t)-1);
        }
        // Shared tree reduction.
        ReduceSum<float>(scalarF, product, kDim);
        // count=64 single-repeat eps add.
        Adds<float, false>(scalarF, scalarF, normEps, fullMask, (uint8_t)1,
                           UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        // vrsqrt is a fast approximate instruction (~5e-4 relative error); use the
        // exact sqrt+div pair instead so fp32 state matches the reference bit-closely.
        Sqrt<float, false>(scalarF, scalarF, fullMask, (uint8_t)1, UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        Div<float, false>(scalarF, onesF, scalarF, fullMask, (uint8_t)1,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        // Raw UB deref: GetValue's __inout_pipe__(S) adds implicit per-read pipe
        // handling; the V_S pair above orders the Div result.
        float rstd = *(reinterpret_cast<__ubuf__ float *>(scalarF.GetPhyAddr())) * scaleMul;
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        // Full-mask repeat envelope: DIV_ROUND_UP(kDim, 64) x 64 lanes.
        Muls<float, false>(buf, buf, rstd, fullMask, (uint8_t)DIV_ROUND_UP(kDim, 64),
                           UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void LoadState(uint64_t offset)
    {
        uint32_t count = 64 * kDim;
        if (stateFp32 || std::is_same<Dtype, float>::value) {
            CopyGmToUbufAligned(stateF, stateF32Gm[offset], count * 4);
        } else {
            CopyGmToUbufAligned(stateTmp, stateDtypeGm[offset], count * sizeof(Dtype));
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if (!stateFp32) {
            if constexpr (!std::is_same<Dtype, float>::value) {
                // Full-mask repeat envelope: count is a multiple of 64, so the
                // envelope equals the exact element count.
                ConvertInput(stateF, stateTmp, (uint16_t)(count / 64));
                PipeBarrier<PIPE_V>();
            }
        }
    }

    __aicore__ inline void StoreState(uint64_t offset)
    {
        uint32_t count = 64 * kDim;
        if (!stateFp32) {
            if constexpr (!std::is_same<Dtype, float>::value) {
                // Same f32->Dtype downcast fork as StoreVector, kept inline for
                // the same mask-state reason (site runs after Level-0
                // partial-mask ops); count is a multiple of 64, so the envelope
                // equals the exact element count.
                constexpr RoundMode kRound = std::is_same<Dtype, float16_t>::value
                                                 ? RoundMode::CAST_NONE
                                                 : RoundMode::CAST_RINT;
                Cast(stateTmp, stateF, kRound, (uint32_t)(count / 64 * 64));
                PipeBarrier<PIPE_V>();
            }
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        if (stateFp32 || std::is_same<Dtype, float>::value) {
            CopyUbufToGmAligned(stateF32Gm[offset], stateF, count * 4);
        } else {
            CopyUbufToGmAligned(stateDtypeGm[offset], stateTmp, count * sizeof(Dtype));
        }
        FinishStore();
    }

    __aicore__ inline void MatVec(const LocalTensor<float> &vec, const LocalTensor<float> &dst)
    {
        uint32_t rowStride = kDim / 8;
        // One {full, 0} pin covers the col loop and, for kDim == 128, the fold
        // Add and ReduceSum below; the calls read it (isSetMask=false) instead
        // of each re-emitting set_vector_mask. Non-64-multiple shapes pin their
        // own windows and restore the full window after (a partial low word
        // would clip downstream ambient readers).
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        uint64_t maskArr[2] = {(uint64_t)-1, 0};
        uint32_t fullEnd = kDim & ~(64u - 1);
        if (fullEnd > 0) {
            set_vector_mask(maskArr[1], maskArr[0]);
            for (uint32_t col = 0; col < fullEnd; col += 64) {
                // Level-0: vec[col] broadcasts across the 64 state rows (src1
                // repeat stride 0), rows advance by rowStride blocks per repeat.
                Mul<float, false>(
                    product[col], stateF[col], vec[col], maskArr, (uint8_t)64,
                    BinaryRepeatParams(1, 1, 1, (uint8_t)rowStride, (uint8_t)rowStride, 0));
                PipeBarrier<PIPE_V>();
            }
        }
        if (fullEnd < kDim) {
            uint64_t tailArr[2];
            KdaMask(kDim - fullEnd, tailArr);
            set_vector_mask(tailArr[1], tailArr[0]);
            Mul<float, false>(
                product[fullEnd], stateF[fullEnd], vec[fullEnd], tailArr, (uint8_t)64,
                BinaryRepeatParams(1, 1, 1, (uint8_t)rowStride, (uint8_t)rowStride, 0));
            PipeBarrier<PIPE_V>();
            set_vector_mask((uint64_t)-1, (uint64_t)-1);
        }
        if (kDim == 128) {
            // Fold into the upper half to avoid multi-repeat src0/dst overlap.
            // mask[] gates the 64 low lanes.
            Add<float, false>(product[64], product, product[64], maskArr, (uint8_t)64,
                              BinaryRepeatParams(1, 1, 1, 16, 16, 16));
            PipeBarrier<PIPE_V>();
            WholeReduceSum<float, false>(dst, product[64], maskArr, (int32_t)64, 1, 1, 16);
        } else {
            uint64_t headArr[2];
            KdaMask(MIN(64u, kDim), headArr);
            set_vector_mask(headArr[1], headArr[0]);
            WholeReduceSum<float, false>(dst, product, headArr, (int32_t)64, 1, 1,
                                         (int32_t)rowStride);
            if (kDim > 64) {
                PipeBarrier<PIPE_V>();
                uint64_t tailArr[2];
                KdaMask(kDim - 64, tailArr);
                set_vector_mask(tailArr[1], tailArr[0]);
                WholeReduceSum<float, false>(reduceTail, product[64], tailArr, (int32_t)64, 1, 1,
                                             (int32_t)rowStride);
                // Partial-tail window: restore full for the count=64 fold Add.
                set_vector_mask((uint64_t)-1, (uint64_t)-1);
                PipeBarrier<PIPE_V>();
                Add<float, false>(dst, dst, reduceTail, fullMask, (uint8_t)1,
                                  BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            } else if (kDim < 64) {
                // Partial head window: restore full for downstream readers.
                set_vector_mask((uint64_t)-1, (uint64_t)-1);
            }
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ProcessHead(uint32_t b, uint32_t h)
    {
        int32_t page = GdnStatePage(indicesTableGm, cachedLens, b, tableRowStride, tableColumns,
                                    stateBlockSize, aligned != 0);
        uint64_t vo = ((uint64_t)b * vHeads + h) * vDim;
        if (page <= 0 || (uint32_t)page >= numPages) {
            // Page zero is vLLM's null block; never dereference or update it.
            assert(page <= 0 || (uint32_t)page < numPages);
            // vDim is a multiple of 64, so the envelope equals vDim. Level-0
            // under the ambient full window (count form's mask dance dropped).
            uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
            Duplicate<float, false>(outF, 0.0f, fullMask, (uint8_t)(vDim / 64), (uint16_t)1,
                                    (uint8_t)8);
            PipeBarrier<PIPE_V>();
            StoreVector(outGm[vo], outF, vDim);
            return;
        }
        uint32_t kh = h / (vHeads / kHeads);
        uint64_t qo = ((uint64_t)b * kHeads + kh) * kDim;
        float decayHead = LoadScalarF32(aLogGm[kh], true);
        LoadDtBias(kh);
        LoadVector(qF, qGm[qo], kDim);
        LoadVector(kF, kGm[qo], kDim);
        LoadVector(vF, vGm[vo], vDim);
        L2Norm(qF, scale);
        L2Norm(kF, 1.0f);
        float beta = LoadBeta((uint64_t)b * vHeads + h);
        LoadDecayVec(((uint64_t)b * kHeads + kh) * kDim, decayHead);
        uint64_t headOffset = (uint64_t)page * pageStride + (uint64_t)h * vDim * kDim;
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        for (uint32_t row = 0; row < vDim; row += 64) {
            uint64_t offset = headOffset + (uint64_t)row * kDim;
            LoadState(offset);
            ApplyDecay();
            MatVec(kF, delta);
            // count=64 single-repeat ops; Level-0 under the low-word-full
            // window MatVec left ({full, 0} and {full, full} gate a 64-lane
            // fp32 repeat identically).
            Sub<float, false>(delta, vF[row], delta, fullMask, (uint8_t)1,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            PipeBarrier<PIPE_V>();
            Muls<float, false>(delta, delta, beta, fullMask, (uint8_t)1,
                               UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();
            // Each delta scalar becomes one 32B block, reused across K blocks;
            // the u32 LocalTensor views bind the same fp32 addresses.
            Brcb(deltaBlocksU32, deltaU32, (uint8_t)8, BrcbRepeatParams(1, 8));
            PipeBarrier<PIPE_V>();
            uint32_t rowStride = kDim / 8;
            // One {full, 0} pin covers every full 64-col chunk; the calls read
            // it instead of each re-emitting set_vector_mask. An odd-kDim tail
            // chunk pins its own window and restores the full window after.
            uint64_t maskArr[2] = {(uint64_t)-1, 0};
            uint32_t fullEnd = kDim & ~(64u - 1);
            if (fullEnd > 0) {
                set_vector_mask(maskArr[1], maskArr[0]);
                for (uint32_t col = 0; col < fullEnd; col += 64) {
                    // Separate multiply/add avoids the A2 vmadd broadcast hazard.
                    // Level-0 keeps the deltaBlocks block broadcast (src0 block
                    // stride 0, src1 repeat stride 0) and the row strides.
                    Mul<float, false>(product[col], deltaBlocks, kF[col], maskArr, (uint8_t)64,
                                      BinaryRepeatParams(1, 0, 1, (uint8_t)rowStride, 1, 0));
                    PipeBarrier<PIPE_V>();
                    Add<float, false>(stateF[col], stateF[col], product[col], maskArr, (uint8_t)64,
                                      BinaryRepeatParams(1, 1, 1, (uint8_t)rowStride,
                                                         (uint8_t)rowStride, (uint8_t)rowStride));
                    PipeBarrier<PIPE_V>();
                }
            }
            if (fullEnd < kDim) {
                uint64_t tailArr[2];
                KdaMask(kDim - fullEnd, tailArr);
                set_vector_mask(tailArr[1], tailArr[0]);
                Mul<float, false>(product[fullEnd], deltaBlocks, kF[fullEnd], tailArr, (uint8_t)64,
                                  BinaryRepeatParams(1, 0, 1, (uint8_t)rowStride, 1, 0));
                PipeBarrier<PIPE_V>();
                Add<float, false>(stateF[fullEnd], stateF[fullEnd], product[fullEnd], tailArr,
                                  (uint8_t)64,
                                  BinaryRepeatParams(1, 1, 1, (uint8_t)rowStride,
                                                     (uint8_t)rowStride, (uint8_t)rowStride));
                PipeBarrier<PIPE_V>();
                set_vector_mask((uint64_t)-1, (uint64_t)-1);
            }
            MatVec(qF, outF[row]);
            StoreState(offset);
        }
        StoreVector(outGm[vo], outF, vDim);
    }

    // One task owns a sequence/head/V tile throughout the query. FP32 scratch
    // remains in UB; each token's snapshot follows the widened page table:
    // token t of span [start, end) writes column 1+(t-start) while that lies
    // within [1, C-4] (0 = skip). The span-final token falls back to col 0
    // when its snapshot target is null, so non-spec rows always persist their
    // final state; a final token beyond the snapshot columns keeps the legacy
    // col-0 commit. Column C-3 is reserved for the conv page.
    __aicore__ inline void ProcessPrefill(GM_ADDR starts, GM_ADDR initial, uint32_t tokens)
    {
        GlobalTensor<int32_t> boundsGm;
        GlobalTensor<int32_t> hasInitialGm;
        boundsGm.SetGlobalBuffer((__gm__ int32_t *)starts);
        hasInitialGm.SetGlobalBuffer((__gm__ int32_t *)initial);
        uint32_t tiles = vDim / 64;
        for (uint32_t task = GetBlockIdx(); task < batch * vHeads * tiles; task += GetBlockNum()) {
            uint32_t row = (task % tiles) * 64;
            uint32_t h = (task / tiles) % vHeads;
            uint32_t b = task / (tiles * vHeads);
            int32_t start = boundsGm.GetValue(b), end = boundsGm.GetValue(b + 1);
            assert(start >= 0 && end >= start && (uint32_t)end <= tokens);
            if (start < 0 || end < start || (uint32_t)end > tokens || start == end) {
                continue;
            }
            int32_t page = indicesTableGm.GetValue((uint64_t)b * tableRowStride);
            if (page <= 0 || (uint32_t)page >= numPages) {
                assert(page <= 0 || (uint32_t)page < numPages);
                uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
                Duplicate<float, false>(outF, 0.0f, fullMask, (uint8_t)1, (uint16_t)1, (uint8_t)8);
                PipeBarrier<PIPE_V>();
                for (int32_t t = start; t < end; ++t) {
                    StoreVector(outGm[((uint64_t)t * vHeads + h) * vDim + row], outF, 64);
                }
                continue;
            }
            uint32_t kh = h / (vHeads / kHeads);
            float decayHead = LoadScalarF32(aLogGm[kh], true);
            LoadDtBias(kh);
            uint64_t offset = (uint64_t)page * pageStride + ((uint64_t)h * vDim + row) * kDim;
            if (hasInitialGm.GetValue(b)) {
                LoadState(offset);
            } else {
                // The kDim*64 envelope covers the whole 64-row state tile.
                uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
                Duplicate<float, false>(stateF, 0.0f, fullMask, (uint8_t)kDim, (uint16_t)1,
                                        (uint8_t)8);
                PipeBarrier<PIPE_V>();
            }
            uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
            for (int32_t t = start; t < end; ++t) {
                uint64_t qo = ((uint64_t)t * kHeads + kh) * kDim;
                uint64_t vo = ((uint64_t)t * vHeads + h) * vDim + row;
                LoadVector(qF, qGm[qo], kDim);
                LoadVector(kF, kGm[qo], kDim);
                LoadVector(vF, vGm[vo], 64);
                L2Norm(qF, scale);
                L2Norm(kF, 1.0f);
                float beta = LoadBeta((uint64_t)t * vHeads + h);
                LoadDecayVec(((uint64_t)t * kHeads + kh) * kDim, decayHead);
                ApplyDecay();
                MatVec(kF, delta);
                // count=64 single-repeat ops; Level-0 under the low-word-full
                // window MatVec left (identical gating for a 64-lane repeat).
                Sub<float, false>(delta, vF, delta, fullMask, (uint8_t)1,
                                  BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                PipeBarrier<PIPE_V>();
                Muls<float, false>(delta, delta, beta, fullMask, (uint8_t)1,
                                   UnaryRepeatParams(1, 1, 8, 8));
                PipeBarrier<PIPE_V>();
                Brcb(deltaBlocksU32, deltaU32, (uint8_t)8, BrcbRepeatParams(1, 8));
                PipeBarrier<PIPE_V>();
                uint32_t rowStride = kDim / 8;
                // One {full, 0} pin covers every full 64-col chunk; the calls
                // read it instead of each re-emitting set_vector_mask. An
                // odd-kDim tail chunk pins its own window and restores the
                // full window after.
                uint64_t maskArr[2] = {(uint64_t)-1, 0};
                uint32_t fullEnd = kDim & ~(64u - 1);
                if (fullEnd > 0) {
                    set_vector_mask(maskArr[1], maskArr[0]);
                    for (uint32_t col = 0; col < fullEnd; col += 64) {
                        Mul<float, false>(product[col], deltaBlocks, kF[col], maskArr, (uint8_t)64,
                                          BinaryRepeatParams(1, 0, 1, (uint8_t)rowStride, 1, 0));
                        PipeBarrier<PIPE_V>();
                        Add<float, false>(
                            stateF[col], stateF[col], product[col], maskArr, (uint8_t)64,
                            BinaryRepeatParams(1, 1, 1, (uint8_t)rowStride, (uint8_t)rowStride,
                                               (uint8_t)rowStride));
                        PipeBarrier<PIPE_V>();
                    }
                }
                if (fullEnd < kDim) {
                    uint64_t tailArr[2];
                    KdaMask(kDim - fullEnd, tailArr);
                    set_vector_mask(tailArr[1], tailArr[0]);
                    Mul<float, false>(product[fullEnd], deltaBlocks, kF[fullEnd], tailArr,
                                      (uint8_t)64,
                                      BinaryRepeatParams(1, 0, 1, (uint8_t)rowStride, 1, 0));
                    PipeBarrier<PIPE_V>();
                    Add<float, false>(stateF[fullEnd], stateF[fullEnd], product[fullEnd], tailArr,
                                      (uint8_t)64,
                                      BinaryRepeatParams(1, 1, 1, (uint8_t)rowStride,
                                                         (uint8_t)rowStride, (uint8_t)rowStride));
                    PipeBarrier<PIPE_V>();
                    set_vector_mask((uint64_t)-1, (uint64_t)-1);
                }
                MatVec(qF, outF);
                StoreVector(outGm[vo], outF, 64);
                uint64_t rowBase = (uint64_t)b * tableRowStride;
                uint32_t col = (uint32_t)(t - start) + 1;
                int32_t writePage = 0;
                if (tableColumns > 3 && col < tableColumns - 3) {
                    writePage = indicesTableGm.GetValue(rowBase + col);
                }
                if (writePage == 0 && t == end - 1) {
                    writePage = indicesTableGm.GetValue(rowBase);
                }
                if (writePage > 0 && (uint32_t)writePage < numPages) {
                    StoreState((uint64_t)writePage * pageStride +
                               ((uint64_t)h * vDim + row) * kDim);
                } else {
                    assert(writePage <= 0 || (uint32_t)writePage < numPages);
                }
            }
        }
    }

    __aicore__ inline void Process()
    {
        for (uint32_t idx = GetBlockIdx(); idx < batch * vHeads; idx += GetBlockNum()) {
            ProcessHead(idx / vHeads, idx % vHeads);
        }
    }

private:
    GlobalTensor<Dtype> qGm, kGm, vGm, betaGm, gateGm, outGm;
    GlobalTensor<float> aLogGm, dtBiasGm;
    // Native state pages: fp32 elements when stateFp32, else Dtype; both views
    // bind the same GM_ADDR (call sites select by the stateFp32 flag).
    GlobalTensor<float> stateF32Gm;
    GlobalTensor<Dtype> stateDtypeGm;
    // indicesTableGm is the page-table tensor view (GdnStatePage / scalar
    // reads); cachedLens stays a raw __gm__ pointer (GdnStatePage consumes it).
    GlobalTensor<int32_t> indicesTableGm;
    __gm__ int32_t *cachedLens;
    uint64_t tableRowStride;
    uint32_t tableColumns, stateBlockSize, aligned;
    LocalTensor<Dtype> ioTmp, stateTmp;
    LocalTensor<float> qF, kF, vF, gF, dtBiasF, onesF, stateF, product, delta, outF;
    LocalTensor<float> reduceTail, deltaBlocks, scalarF;
    // Same-address uint32 views of delta/deltaBlocks for the Brcb lane
    // broadcast.
    LocalTensor<uint32_t> deltaU32, deltaBlocksU32;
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
