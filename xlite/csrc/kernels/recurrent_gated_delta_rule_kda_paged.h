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
 *
 * Route A AscendC migration: same function skeleton, byte-identical UB layout
 * (cumulative byte offsets), manual flag choreography and kernel entry macros
 * as the legacy CCE version; only the per-call surface is swapped. The legacy
 * convert_input/convert_output and aligned-copy helpers are inlined per dtype
 * (fp16 keeps the truncating vconv_f322f16 = CAST_NONE, bf16 the
 * vconv_f322bf16r = CAST_RINT fork); SetMask bit-mask windows ride the Level-0
 * mask[] argument (the same register value kernel_macro.h's SetMask wrote),
 * full-mask repeat ops become Level-2 counts over the identical repeat*64-lane
 * envelope, and the single vcadd becomes ReduceRepeat.
 */
#pragma once
#include "kernel_operator.h"
#include "kernel_macro.h"
#include "../gdn_metadata.h"

#ifdef __DAV_C220_VEC__
// The fp32 mask-register value kernel_macro.h's SetMask(len) writes, split into
// the AscendC Level-0 mask[] element order {low word, high word}: fp32 vector
// windows take the low word, len > 64 spills into the high word (SetMask's own
// branch structure, bit for bit).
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
        // The mask init stays raw CCE on purpose (conservative retention,
        // migration guide 8.1/8.11): the Level-0 broadcast Mul/Add below only
        // write the mask register value, never the mode, so pinning norm mode at
        // entry protects against a count-mode residue left by a previous kernel
        // on this core. Every Level-2/Level-0 call sets and owns its own mask;
        // the legacy per-point mask management drops out.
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
        // indices/cachedLens keep raw __gm__ pointers: the shared gdn_metadata.h
        // GdnStatePage helper keeps its CCE signature; indicesTableGm mirrors
        // indices for scalar reads (same-address dual binding).
        indicesGm = (__gm__ int32_t *)indices;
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

        // UB slots bind via the (TPosition, addr, size) LocalTensor ctor at the
        // same cumulative byte offsets the legacy __ubuf__ pointer arithmetic
        // produced; copy assignment overwrites the whole address_ triple.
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
        productRaw = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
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
        scalarFRaw = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += 256;
        assert(off <= UB_SIZE);
        // Legacy vector_dup ran repeat=DIV_ROUND_UP(kDim,64) under the full
        // mask; Level-2 keeps the same repeat*64-lane envelope.
        Duplicate(onesF, 1.0f, (int32_t)(DIV_ROUND_UP(kDim, 64) * 64));
        PipeBarrier<PIPE_V>();
    }

    // AscendC inline of the legacy kernel_macro.h CopyGmToUbufAligned /
    // CopyUbufToGmAligned dispatch: a 32B-multiple byte size takes the
    // element-count DataCopy (byte-equal to the block-count copy), anything
    // else the byte-granular DataCopyPad (blockLen in BYTES; the GM->UB
    // direction passes the explicit DataCopyPadExtParams 4th argument).
    // Events/barriers stay at the call sites exactly as the legacy code.
    template <typename T>
    __aicore__ inline void DmaGmIn(const LocalTensor<T> &dst, const GlobalTensor<T> &src,
                                   uint32_t bytes)
    {
        if (bytes % BLOCK_SIZE == 0) {
            DataCopy(dst, src, bytes / sizeof(T));
        } else {
            DataCopyPad(dst, src, DataCopyExtParams(1, bytes, 0, 0, 0), DataCopyPadExtParams<T>());
        }
    }

    template <typename T>
    __aicore__ inline void DmaUbOut(const GlobalTensor<T> &dst, const LocalTensor<T> &src,
                                    uint32_t bytes)
    {
        if (bytes % BLOCK_SIZE == 0) {
            DataCopy(dst, src, bytes / sizeof(T));
        } else {
            DataCopyPad(dst, src, DataCopyExtParams(1, bytes, 0, 0, 0));
        }
    }

    __aicore__ inline void LoadVector(const LocalTensor<float> &dst, const GlobalTensor<Dtype> &src,
                                      uint32_t count)
    {
        if constexpr (std::is_same<Dtype, float>::value) {
            DmaGmIn(dst, src, count * sizeof(Dtype));
        } else {
            DmaGmIn(ioTmp, src, count * sizeof(Dtype));
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if constexpr (!std::is_same<Dtype, float>::value) {
            // Legacy convert_input: full-mask repeats of 64 fp32 lanes; the
            // Cast count keeps that repeat*64-lane envelope (tail lanes beyond
            // count read the same stale ioTmp bytes the legacy vconv did).
            Cast(dst, ioTmp, RoundMode::CAST_NONE, (uint32_t)(DIV_ROUND_UP(count, 64) * 64));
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
            // Legacy convert_output rounding fork: fp16 truncates (no-suffix
            // vconv_f322f16 = CAST_NONE), bf16 rounds to nearest even
            // (vconv_f322bf16r = CAST_RINT); repeat*64-lane envelope as above.
            if constexpr (std::is_same<Dtype, float16_t>::value) {
                Cast(ioTmp, src, RoundMode::CAST_NONE, (uint32_t)(DIV_ROUND_UP(count, 64) * 64));
            } else {
                Cast(ioTmp, src, RoundMode::CAST_RINT, (uint32_t)(DIV_ROUND_UP(count, 64) * 64));
            }
            PipeBarrier<PIPE_V>();
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        if constexpr (std::is_same<Dtype, float>::value) {
            DmaUbOut(dst, src, count * sizeof(Dtype));
        } else {
            DmaUbOut(dst, ioTmp, count * sizeof(Dtype));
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
        DmaGmIn(scalarF, src, sizeof(float));
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if (exponent) {
            // Legacy vexp repeat=1 under the full mask = 64-lane envelope.
            Exp(scalarF, scalarF, (int32_t)64);
            PipeBarrier<PIPE_V>();
        }
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        float result = scalarF.GetValue(0);
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        return result;
    }

    // Sigmoid in fp32 on a contiguous lane buffer: 1 / (1 + exp(-x)).
    __aicore__ inline void SigmoidLane(const LocalTensor<float> &lane, uint32_t repeats)
    {
        // Legacy repeat-form ops ran under the full mask; Level-2 keeps the
        // same 64-lane-per-repeat envelope (repeats * 64).
        int32_t lanes = (int32_t)(repeats * 64);
        Muls(lane, lane, (float)-1.0, lanes);
        PipeBarrier<PIPE_V>();
        Exp(lane, lane, lanes);
        PipeBarrier<PIPE_V>();
        Adds(lane, lane, (float)1.0, lanes);
        PipeBarrier<PIPE_V>();
        Div(lane, onesF, lane, lanes);
        PipeBarrier<PIPE_V>();
    }

    // beta_raw[t*H + h] -> sigmoid fp32.
    __aicore__ inline float LoadBeta(uint64_t index)
    {
        LoadVector(scalarF, betaGm[index], 1);
        SigmoidLane(scalarF, 1);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        float beta = scalarF.GetValue(0);
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        return beta;
    }

    // Per-head dt_bias slice [kDim], fp32 parameter.
    __aicore__ inline void LoadDtBias(uint32_t kh)
    {
        DmaGmIn(dtBiasF, dtBiasGm[(uint64_t)kh * kDim], kDim * sizeof(float));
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
        int32_t lanes = (int32_t)(repeats * 64);
        Add(gF, gF, dtBiasF, lanes);
        PipeBarrier<PIPE_V>();
        Muls(gF, gF, decayHead, lanes);
        PipeBarrier<PIPE_V>();
        SigmoidLane(gF, repeats);
        Muls(gF, gF, lowerBound, lanes);
        PipeBarrier<PIPE_V>();
        Exp(gF, gF, lanes);
        PipeBarrier<PIPE_V>();
    }

    // Per-k decay on the v-first tile: state[r, k] *= gF[k] for 64 rows.
    __aicore__ inline void ApplyDecay()
    {
        uint32_t rowStride = kDim / 8;
        for (uint32_t col = 0; col < kDim; col += 64) {
            uint64_t maskArr[2];
            KdaMask(MIN(64u, kDim - col), maskArr);
            // Level-0: src1 repeat stride 0 broadcasts the gF[col] chunk
            // across all 64 state rows; mask[] carries the legacy SetMask
            // window (low word), so the trailing restore drops out.
            Mul(stateF[col], stateF[col], gF[col], maskArr, (uint8_t)64,
                BinaryRepeatParams(1, 1, 1, (uint8_t)rowStride, (uint8_t)rowStride, 0));
            PipeBarrier<PIPE_V>();
        }
    }

    // In-kernel L2 norm: rstd = rsqrt(sum(x^2) + eps); q additionally scaled.
    __aicore__ inline void L2Norm(const LocalTensor<float> &buf, float scaleMul)
    {
        for (uint32_t col = 0; col < kDim; col += 64) {
            // Count-mask folding of the legacy SetMask window (repeat=1 with
            // contiguous strides): the same MIN(64, kDim-col) lanes compute.
            Mul(product[col], buf[col], buf[col], (int32_t)MIN(64u, kDim - col));
            PipeBarrier<PIPE_V>();
        }
        // Shared tree reduction keeps its CCE __ubuf__ signature; scalarFRaw /
        // productRaw are the raw aliases of the LocalTensor-bound slots.
        ReduceSum<float>(scalarFRaw, productRaw, kDim);
        Adds(scalarF, scalarF, normEps, (int32_t)64);
        PipeBarrier<PIPE_V>();
        // vrsqrt is a fast approximate instruction (~5e-4 relative error); use the
        // exact sqrt+div pair instead so fp32 state matches the reference bit-closely.
        Sqrt(scalarF, scalarF, (int32_t)64);
        PipeBarrier<PIPE_V>();
        Div(scalarF, onesF, scalarF, (int32_t)64);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        float rstd = scalarF.GetValue(0) * scaleMul;
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        Muls(buf, buf, rstd, (int32_t)(DIV_ROUND_UP(kDim, 64) * 64));
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void LoadState(uint64_t offset)
    {
        uint32_t count = 64 * kDim;
        if (stateFp32 || std::is_same<Dtype, float>::value) {
            DmaGmIn(stateF, stateF32Gm[offset], count * 4);
        } else {
            DmaGmIn(stateTmp, stateDtypeGm[offset], count * sizeof(Dtype));
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if (!stateFp32) {
            if constexpr (!std::is_same<Dtype, float>::value) {
                // Legacy convert_input over count/64 repeats; count is a
                // multiple of 64 so the envelope equals the exact element count.
                Cast(stateF, stateTmp, RoundMode::CAST_NONE, (uint32_t)(count / 64 * 64));
                PipeBarrier<PIPE_V>();
            }
        }
    }

    __aicore__ inline void StoreState(uint64_t offset)
    {
        uint32_t count = 64 * kDim;
        if (!stateFp32) {
            if constexpr (!std::is_same<Dtype, float>::value) {
                // Legacy convert_output rounding fork (fp16 truncates, bf16
                // rounds to nearest even), count-multiple-of-64 envelope.
                if constexpr (std::is_same<Dtype, float16_t>::value) {
                    Cast(stateTmp, stateF, RoundMode::CAST_NONE, (uint32_t)(count / 64 * 64));
                } else {
                    Cast(stateTmp, stateF, RoundMode::CAST_RINT, (uint32_t)(count / 64 * 64));
                }
                PipeBarrier<PIPE_V>();
            }
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        if (stateFp32 || std::is_same<Dtype, float>::value) {
            DmaUbOut(stateF32Gm[offset], stateF, count * 4);
        } else {
            DmaUbOut(stateDtypeGm[offset], stateTmp, count * sizeof(Dtype));
        }
        FinishStore();
    }

    __aicore__ inline void MatVec(const LocalTensor<float> &vec, const LocalTensor<float> &dst)
    {
        uint32_t rowStride = kDim / 8;
        for (uint32_t col = 0; col < kDim; col += 64) {
            uint64_t maskArr[2];
            KdaMask(MIN(64u, kDim - col), maskArr);
            // Level-0: vec[col] broadcasts across the 64 state rows (src1
            // repeat stride 0), rows advance by rowStride blocks per repeat.
            Mul(product[col], stateF[col], vec[col], maskArr, (uint8_t)64,
                BinaryRepeatParams(1, 1, 1, (uint8_t)rowStride, (uint8_t)rowStride, 0));
            PipeBarrier<PIPE_V>();
        }
        if (kDim == 128) {
            // Fold into the upper half to avoid multi-repeat src0/dst overlap.
            // Both ops ran under the mask the last column iteration left
            // (SetMask(64): low word full); mask[] carries that value.
            uint64_t maskArr[2];
            KdaMask(64, maskArr);
            Add(product[64], product, product[64], maskArr, (uint8_t)64,
                BinaryRepeatParams(1, 1, 1, 16, 16, 16));
            PipeBarrier<PIPE_V>();
            ReduceRepeat<ReduceType::SUM>(dst, product[64], maskArr, (int32_t)64, 1, 1, 16);
        } else {
            uint64_t maskArr[2];
            KdaMask(MIN(64u, kDim), maskArr);
            ReduceRepeat<ReduceType::SUM>(dst, product, maskArr, (int32_t)64, 1, 1,
                                          (int32_t)rowStride);
            if (kDim > 64) {
                PipeBarrier<PIPE_V>();
                uint64_t tailArr[2];
                KdaMask(kDim - 64, tailArr);
                ReduceRepeat<ReduceType::SUM>(reduceTail, product[64], tailArr, (int32_t)64, 1, 1,
                                              (int32_t)rowStride);
                PipeBarrier<PIPE_V>();
                // Legacy vadd ran repeat=1 under the restored full mask.
                Add(dst, dst, reduceTail, (int32_t)64);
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
            // Legacy vector_dup repeat=vDim/64 under the full mask; vDim is a
            // multiple of 64 so the envelope equals vDim.
            Duplicate(outF, 0.0f, (int32_t)vDim);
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
        for (uint32_t row = 0; row < vDim; row += 64) {
            uint64_t offset = headOffset + (uint64_t)row * kDim;
            LoadState(offset);
            ApplyDecay();
            MatVec(kF, delta);
            Sub(delta, vF[row], delta, (int32_t)64);
            PipeBarrier<PIPE_V>();
            Muls(delta, delta, beta, (int32_t)64);
            PipeBarrier<PIPE_V>();
            // Each delta scalar becomes one 32B block, reused across K blocks.
            // Legacy vbrcb reinterpreted both fp32 buffers as uint32; the u32
            // LocalTensor views bind the same addresses.
            Brcb(deltaBlocksU32, deltaU32, (uint8_t)8, BrcbRepeatParams(1, 8));
            PipeBarrier<PIPE_V>();
            uint32_t rowStride = kDim / 8;
            for (uint32_t col = 0; col < kDim; col += 64) {
                uint64_t maskArr[2];
                KdaMask(MIN(64u, kDim - col), maskArr);
                // Separate multiply/add avoids the A2 vmadd broadcast hazard.
                // Level-0 keeps the deltaBlocks block broadcast (src0 block
                // stride 0, src1 repeat stride 0) and the row strides.
                Mul(product[col], deltaBlocks, kF[col], maskArr, (uint8_t)64,
                    BinaryRepeatParams(1, 0, 1, (uint8_t)rowStride, 1, 0));
                PipeBarrier<PIPE_V>();
                Add(stateF[col], stateF[col], product[col], maskArr, (uint8_t)64,
                    BinaryRepeatParams(1, 1, 1, (uint8_t)rowStride, (uint8_t)rowStride,
                                       (uint8_t)rowStride));
                PipeBarrier<PIPE_V>();
            }
            MatVec(qF, outF[row]);
            StoreState(offset);
        }
        StoreVector(outGm[vo], outF, vDim);
    }

    // One task owns a sequence/head/V tile throughout the query. FP32 scratch
    // remains in UB; only the final state is committed to the native page.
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
            int32_t page = indicesTableGm.GetValue(b);
            if (page <= 0 || (uint32_t)page >= numPages) {
                assert(page <= 0 || (uint32_t)page < numPages);
                // Legacy vector_dup repeat=1 under the full mask = 64 lanes.
                Duplicate(outF, 0.0f, (int32_t)64);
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
                // Legacy vector_dup repeat=kDim under the full mask; the
                // envelope kDim*64 covers the whole 64-row state tile.
                Duplicate(stateF, 0.0f, (int32_t)(kDim * 64));
                PipeBarrier<PIPE_V>();
            }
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
                Sub(delta, vF, delta, (int32_t)64);
                PipeBarrier<PIPE_V>();
                Muls(delta, delta, beta, (int32_t)64);
                PipeBarrier<PIPE_V>();
                Brcb(deltaBlocksU32, deltaU32, (uint8_t)8, BrcbRepeatParams(1, 8));
                PipeBarrier<PIPE_V>();
                uint32_t rowStride = kDim / 8;
                for (uint32_t col = 0; col < kDim; col += 64) {
                    uint64_t maskArr[2];
                    KdaMask(MIN(64u, kDim - col), maskArr);
                    Mul(product[col], deltaBlocks, kF[col], maskArr, (uint8_t)64,
                        BinaryRepeatParams(1, 0, 1, (uint8_t)rowStride, 1, 0));
                    PipeBarrier<PIPE_V>();
                    Add(stateF[col], stateF[col], product[col], maskArr, (uint8_t)64,
                        BinaryRepeatParams(1, 1, 1, (uint8_t)rowStride, (uint8_t)rowStride,
                                           (uint8_t)rowStride));
                    PipeBarrier<PIPE_V>();
                }
                MatVec(qF, outF);
                StoreVector(outGm[vo], outF, 64);
            }
            StoreState(offset);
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
    // indices/cachedLens stay raw __gm__ pointers for the shared gdn_metadata.h
    // GdnStatePage helper (CCE signature); indicesTableGm is the same-address
    // GlobalTensor view for scalar reads.
    __gm__ int32_t *indicesGm, *cachedLens;
    GlobalTensor<int32_t> indicesTableGm;
    uint64_t tableRowStride;
    uint32_t tableColumns, stateBlockSize, aligned;
    LocalTensor<Dtype> ioTmp, stateTmp;
    LocalTensor<float> qF, kF, vF, gF, dtBiasF, onesF, stateF, product, delta, outF;
    LocalTensor<float> reduceTail, deltaBlocks, scalarF;
    // Same-address uint32 views of delta/deltaBlocks for the Brcb lane
    // broadcast (legacy vbrcb reinterpret casts), plus raw aliases of
    // scalarF/product for the shared kernel_macro.h ReduceSum helper
    // (CCE __ubuf__ signature).
    LocalTensor<uint32_t> deltaU32, deltaBlocksU32;
    __ubuf__ float *scalarFRaw, *productRaw;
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

#ifdef __DAV_C220_VEC__
#define RECURRENT_GATED_DELTA_RULE_KDA_PREFILL_PAGED_BODY(dtype)                             \
    RecurrentGatedDeltaRuleKdaPaged<dtype> op;                                               \
    op.Init(query, key, value, beta, gate, aLog, dtBias, state, out, indices, batch, kHeads, \
            vHeads, kDim, vDim, pageStride, numPages, stateFp32, scale, lowerBound, normEps, \
            nullptr, 0, 0, 0, 0);                                                            \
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
        GM_ADDR starts, GM_ADDR initial, uint32_t tokens)                                       \
    {                                                                                           \
        RECURRENT_GATED_DELTA_RULE_KDA_PREFILL_PAGED_BODY(dtype)                                \
    }
