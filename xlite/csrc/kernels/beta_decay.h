/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
 */
#pragma once
#include "kernel_operator.h"
#include "kernel_macro.h"

// #define XLITE_KERNEL_DEBUG
#include "debug.h"

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)

static __aicore__ inline void DumpBufferIndex(__ubuf__ float *buf, const __gm__ char *name,
                                              int size, int step = 1)
{
    DumpBuffer(buf, name, size, step, 1, true);
}

template <typename Dtype>
class BetaDecay
{
public:
    __aicore__ inline BetaDecay()
    {
    }

    __aicore__ inline void Init(GM_ADDR b, GM_ADDR a, GM_ADDR A_log, GM_ADDR dt_bias, GM_ADDR beta,
                                GM_ADDR g, uint32_t bsz, uint32_t seqlen, uint32_t num_v_heads,
                                uint32_t logFp32 = 0, uint32_t biasFp32 = 0, uint32_t gFp32 = 0)
    {
        SetAtomicNone();
        set_mask_norm();
        set_vector_mask((uint64_t)-1, (uint64_t)-1);
        bGm.SetGlobalBuffer((__gm__ Dtype *)b);
        aGm.SetGlobalBuffer((__gm__ Dtype *)a);
        A_logGm.SetGlobalBuffer((__gm__ Dtype *)A_log);
        dt_biasGm.SetGlobalBuffer((__gm__ Dtype *)dt_bias);
        betaGm.SetGlobalBuffer((__gm__ Dtype *)beta);
        gGm.SetGlobalBuffer((__gm__ Dtype *)g);
        // A_log/dt_bias/g additionally carry float views: the fp32-gated paths
        // read/write them as real float.
        A_logF32Gm.SetGlobalBuffer((__gm__ float *)A_log);
        dt_biasF32Gm.SetGlobalBuffer((__gm__ float *)dt_bias);
        gF32Gm.SetGlobalBuffer((__gm__ float *)g);

        this->bsz = bsz;
        this->seqlen = seqlen;
        this->num_v_heads = num_v_heads;
        this->logFp32 = logFp32;
        this->biasFp32 = biasFp32;
        this->gFp32 = gFp32;

        num = DIV_ROUND_UP(num_v_heads * sizeof(Dtype), 32);
        calcRepeat = DIV_ROUND_UP(num, 8);

        // UB layout: zero-based slot offsets, every slot 256B-aligned.
        uint64_t off = 0;
        uint64_t stride = DIV_ROUND_UP(num_v_heads * sizeof(Dtype), 256) * 256;
        if constexpr (!(std::is_same<Dtype, float>::value)) {
            conv_b = LocalTensor<Dtype>(TPosition::VECCALC, (uint32_t)off,
                                        (uint32_t)(stride / sizeof(Dtype)));
            off += stride;
            conv_a = LocalTensor<Dtype>(TPosition::VECCALC, (uint32_t)off,
                                        (uint32_t)(stride / sizeof(Dtype)));
            off += stride;
            conv_A_log = LocalTensor<Dtype>(TPosition::VECCALC, (uint32_t)off,
                                            (uint32_t)(stride / sizeof(Dtype)));
            off += stride;
            conv_dt_bias = LocalTensor<Dtype>(TPosition::VECCALC, (uint32_t)off,
                                              (uint32_t)(stride / sizeof(Dtype)));
            off += stride;
        }
        stride = DIV_ROUND_UP(num_v_heads * sizeof(float), 256) * 256;
        b_buf = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off,
                                   (uint32_t)(stride / sizeof(float)));
        off += stride;
        a_buf = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off,
                                   (uint32_t)(stride / sizeof(float)));
        off += stride;
        A_log_buf = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off,
                                       (uint32_t)(stride / sizeof(float)));
        off += stride;
        dt_bias_buf = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off,
                                         (uint32_t)(stride / sizeof(float)));
        off += stride;
        beta_buf = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off,
                                      (uint32_t)(stride / sizeof(float)));
        off += stride;
        g_buf = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off,
                                   (uint32_t)(stride / sizeof(float)));
        off += stride;
        ones_buf = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off,
                                      (uint32_t)(stride / sizeof(float)));
    }

    __aicore__ inline void Beta()
    {
        // ones covers the full repeat envelope (DIV_ROUND_UP(num_v_heads, 64) x 64
        // lanes).
        int lanesPerRepeat = VECTOR_MAX_BYTESIZE / sizeof(float);
        int onesCount = DIV_ROUND_UP(num_v_heads, lanesPerRepeat) * lanesPerRepeat;
        // The dtype<->fp32 casts use non-canonical symmetric repeat strides (8/8
        // instead of the canonical 8/4): the Level-2 Cast auto-strides would change
        // behavior for repeat>1, so the Casts below stay in the Level-0 form with
        // the strides passed verbatim under a full mask.
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        // Level-0 under the ambient full window (kernel entry pins it; no
        // partial-window op runs in this kernel).
        Duplicate<float, false>(ones_buf, (float)1.0, fullMask,
                                (uint8_t)(onesCount / lanesPerRepeat), (uint16_t)1, (uint8_t)8);
        PipeBarrier<PIPE_V>();
        const uint8_t castRepeat = static_cast<uint8_t>(calcRepeat);
        for (int i = 0; i < bsz * seqlen; i++) {
            if (i % GetBlockNum() != GetBlockIdx())
                continue;
            int bOffset = num_v_heads * i;
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            if constexpr (std::is_same<Dtype, float>::value) {
                DataCopy(b_buf, bGm[bOffset], DataCopyParams(num, 1, 0, 0));
                PipeBarrier<PIPE_MTE2>();
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            } else {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                DataCopy(conv_b, bGm[bOffset], DataCopyParams(num, 1, 0, 0));
                PipeBarrier<PIPE_MTE2>();
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                Cast<float, Dtype, false>(b_buf, conv_b, RoundMode::CAST_NONE, fullMask, castRepeat,
                                          UnaryRepeatParams{1, 1, 8, 8});
                PipeBarrier<PIPE_V>();
            }

            // sigmoid chain in Level-0 under the ambient full window: the count
            // forms re-emitted the mask dance per call (envelope = castRepeat x
            // 64 lanes).
            // -x
            Muls<float, false>(b_buf, b_buf, (float)-1.0, fullMask, castRepeat,
                               UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();

            // e^-x
            Exp<float, false>(b_buf, b_buf, fullMask, castRepeat, UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();

            // 1 + e^-x
            Adds<float, false>(b_buf, b_buf, (float)1.0, fullMask, castRepeat,
                               UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();

            // sigmoid(x) = 1 / (1 + e^-x)
            Div<float, false>(b_buf, ones_buf, b_buf, fullMask, castRepeat,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            PipeBarrier<PIPE_V>();

            if constexpr (std::is_same<Dtype, float>::value) {
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopy(betaGm[bOffset], b_buf, DataCopyParams(num, 1, 0, 0));
                PipeBarrier<PIPE_MTE3>();
            } else {
                // CAST_NONE and CAST_RINT denote the same round-to-nearest-even for
                // the lossy f32->f16/bf16 conversions; the per-dtype pick exists
                // because dav_c220 implements the CAST_NONE spelling only for
                // f32->f16 (no f32->bf16 CAST_NONE instruction).
                constexpr RoundMode kRound = std::is_same<Dtype, float16_t>::value
                                                 ? RoundMode::CAST_NONE
                                                 : RoundMode::CAST_RINT;
                Cast<Dtype, float, false>(conv_b, b_buf, kRound, fullMask, castRepeat,
                                          UnaryRepeatParams{1, 1, 8, 8});
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopy(betaGm[bOffset], conv_b, DataCopyParams(num, 1, 0, 0));
                PipeBarrier<PIPE_MTE3>();
            }
        }
    }

    __aicore__ inline void Decay()
    {
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        const uint8_t castRepeat = static_cast<uint8_t>(calcRepeat);
        const uint32_t gateBytes = num_v_heads * sizeof(float);
        // load A_log
        if (logFp32 || std::is_same<Dtype, float>::value) {
            CopyGmToUbufAligned(A_log_buf, A_logF32Gm, gateBytes);
            PipeBarrier<PIPE_MTE2>();
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        } else {
            DataCopy(conv_A_log, A_logGm, DataCopyParams(num, 1, 0, 0));
            PipeBarrier<PIPE_MTE2>();
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Cast<float, Dtype, false>(A_log_buf, conv_A_log, RoundMode::CAST_NONE, fullMask,
                                      castRepeat, UnaryRepeatParams{1, 1, 8, 8});
            PipeBarrier<PIPE_V>();
        }
        // e^x; Level-0 under the ambient full window.
        Exp<float, false>(A_log_buf, A_log_buf, fullMask, castRepeat,
                          UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();

        // -(e^x); Level-0 under the ambient full window.
        Muls<float, false>(A_log_buf, A_log_buf, (float)-1.0, fullMask, castRepeat,
                           UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();

        // load dt_bias
        if (biasFp32 || std::is_same<Dtype, float>::value) {
            CopyGmToUbufAligned(dt_bias_buf, dt_biasF32Gm, gateBytes);
            PipeBarrier<PIPE_MTE2>();
        } else {
            DataCopy(conv_dt_bias, dt_biasGm, DataCopyParams(num, 1, 0, 0));
            PipeBarrier<PIPE_MTE2>();
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Cast<float, Dtype, false>(dt_bias_buf, conv_dt_bias, RoundMode::CAST_NONE, fullMask,
                                      castRepeat, UnaryRepeatParams{1, 1, 8, 8});
            PipeBarrier<PIPE_V>();
        }
        // load a and calc decay
        for (int i = 0; i < bsz * seqlen; i++) {
            if (i % GetBlockNum() != GetBlockIdx())
                continue;
            int aOffset = num_v_heads * i;
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            if constexpr (std::is_same<Dtype, float>::value) {
                DataCopy(a_buf, aGm[aOffset], DataCopyParams(num, 1, 0, 0));
                PipeBarrier<PIPE_MTE2>();
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            } else {
                DataCopy(conv_a, aGm[aOffset], DataCopyParams(num, 1, 0, 0));
                PipeBarrier<PIPE_MTE2>();
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                Cast<float, Dtype, false>(a_buf, conv_a, RoundMode::CAST_NONE, fullMask, castRepeat,
                                          UnaryRepeatParams{1, 1, 8, 8});
                PipeBarrier<PIPE_V>();
            }

            // softplus chain in Level-0 under the ambient full window: the count
            // forms re-emitted the mask dance per call (envelope = castRepeat x
            // 64 lanes).
            // x = a + dt_bias
            Add<float, false>(a_buf, a_buf, dt_bias_buf, fullMask, castRepeat,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            PipeBarrier<PIPE_V>();

            // e^x
            Exp<float, false>(a_buf, a_buf, fullMask, castRepeat, UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();

            // 1 + e^x
            Adds<float, false>(a_buf, a_buf, (float)1.0, fullMask, castRepeat,
                               UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();

            // softplus(x) = ln(1 + e^x)
            Ln<float, false>(a_buf, a_buf, fullMask, castRepeat, UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();

            // g = -e^A_log * softplus(x)
            Mul<float, false>(a_buf, a_buf, A_log_buf, fullMask, castRepeat,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            PipeBarrier<PIPE_V>();

            if (gFp32 || std::is_same<Dtype, float>::value) {
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                CopyUbufToGmAligned(gF32Gm[aOffset], a_buf, gateBytes);
                PipeBarrier<PIPE_MTE3>();
            } else {
                // Same per-dtype round-mode pick as the Beta() output cast: the two
                // spellings are numerically the same RNE, but dav_c220 implements
                // CAST_NONE only for f32->f16.
                constexpr RoundMode kRound = std::is_same<Dtype, float16_t>::value
                                                 ? RoundMode::CAST_NONE
                                                 : RoundMode::CAST_RINT;
                Cast<Dtype, float, false>(conv_a, a_buf, kRound, fullMask, castRepeat,
                                          UnaryRepeatParams{1, 1, 8, 8});
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopy(gGm[aOffset], conv_a, DataCopyParams(num, 1, 0, 0));
                PipeBarrier<PIPE_MTE3>();
            }
        }
    }

private:
    GlobalTensor<Dtype> bGm;
    GlobalTensor<Dtype> aGm;
    GlobalTensor<Dtype> A_logGm;
    GlobalTensor<Dtype> dt_biasGm;
    GlobalTensor<Dtype> betaGm;
    GlobalTensor<Dtype> gGm;
    GlobalTensor<float> A_logF32Gm;
    GlobalTensor<float> dt_biasF32Gm;
    GlobalTensor<float> gF32Gm;

    LocalTensor<Dtype> conv_b;
    LocalTensor<Dtype> conv_a;
    LocalTensor<Dtype> conv_A_log;
    LocalTensor<Dtype> conv_dt_bias;
    LocalTensor<float> beta_buf;
    LocalTensor<float> g_buf;
    LocalTensor<float> b_buf;
    LocalTensor<float> a_buf;
    LocalTensor<float> A_log_buf;
    LocalTensor<float> dt_bias_buf;
    LocalTensor<float> ones_buf;

    uint32_t bsz;
    uint32_t seqlen;
    uint32_t num_v_heads;
    uint32_t logFp32, biasFp32, gFp32;

    int num;
    int calcRepeat;
};

#define BETA_DECAY_FUNC_DEFINE(dtype)                                                  \
    extern "C" __global__ __aicore__ void beta_decay_##dtype(                          \
        GM_ADDR b, GM_ADDR a, GM_ADDR A_log, GM_ADDR dt_bias, GM_ADDR beta, GM_ADDR g, \
        uint32_t bsz, uint32_t seqlen, uint32_t num_v_heads)                           \
    {                                                                                  \
        BetaDecay<dtype> op;                                                           \
        op.Init(b, a, A_log, dt_bias, beta, g, bsz, seqlen, num_v_heads);              \
        op.Beta();                                                                     \
        op.Decay();                                                                    \
    }
#else
#define BETA_DECAY_FUNC_DEFINE(dtype)                                                  \
    extern "C" __global__ __aicore__ void beta_decay_##dtype(                          \
        GM_ADDR b, GM_ADDR a, GM_ADDR A_log, GM_ADDR dt_bias, GM_ADDR beta, GM_ADDR g, \
        uint32_t bsz, uint32_t seqlen, uint32_t num_v_heads)                           \
    {                                                                                  \
    }
#endif

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
#define BETA_DECAY_NATIVE_BODY(dtype)                                                  \
    BetaDecay<dtype> op;                                                               \
    op.Init(b, a, A_log, dt_bias, beta, g, bsz, seqlen, heads, logFp32, biasFp32, 1u); \
    op.Beta();                                                                         \
    op.Decay();
#else
#define BETA_DECAY_NATIVE_BODY(dtype)
#endif
#define BETA_DECAY_NATIVE_FUNC_DEFINE(dtype)                                                \
    extern "C" __global__ __aicore__ void beta_decay_native_##dtype(                        \
        GM_ADDR b, GM_ADDR a, GM_ADDR A_log, GM_ADDR dt_bias, GM_ADDR beta, GM_ADDR g,      \
        uint32_t bsz, uint32_t seqlen, uint32_t heads, uint32_t logFp32, uint32_t biasFp32) \
    {                                                                                       \
        BETA_DECAY_NATIVE_BODY(dtype)                                                       \
    }
