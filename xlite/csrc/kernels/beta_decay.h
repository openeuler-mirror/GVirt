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
        // The members hold raw __gm__/__ubuf__ pointers; the fp32-gated paths read
        // A_log/dt_bias/g as float through reinterpret casts of the same bases.
        // Views are bound at each use site (UbView/GmView) so positions stay
        // compile-time.
        this->b = reinterpret_cast<__gm__ Dtype *>(b);
        this->a = reinterpret_cast<__gm__ Dtype *>(a);
        this->A_log = reinterpret_cast<__gm__ Dtype *>(A_log);
        this->dt_bias = reinterpret_cast<__gm__ Dtype *>(dt_bias);
        this->beta = reinterpret_cast<__gm__ Dtype *>(beta);
        this->g = reinterpret_cast<__gm__ Dtype *>(g);

        this->bsz = bsz;
        this->seqlen = seqlen;
        this->num_v_heads = num_v_heads;
        this->logFp32 = logFp32;
        this->biasFp32 = biasFp32;
        this->gFp32 = gFp32;

        num = DIV_ROUND_UP(num_v_heads * sizeof(Dtype), 32);
        // Every Level-0 vector instruction runs on the fp32 compute buffers and
        // consumes 64 floats (8 blocks) per repeat, so the repeat envelope is
        // derived from the fp32 width, not the staging dtype's block count
        // (issue #69); for fp32 it coincides with that block-count derivation.
        calcRepeat = DIV_ROUND_UP(num_v_heads * sizeof(float), 32 * 8);

        // UB layout: zero-based slot offsets, every slot 256B-aligned.
        uint64_t off = 0;
        uint64_t stride = DIV_ROUND_UP(num_v_heads * sizeof(Dtype), 256) * 256;
        convElems = (uint32_t)(stride / sizeof(Dtype));
        if constexpr (!(std::is_same<Dtype, float>::value)) {
            conv_b = reinterpret_cast<__ubuf__ Dtype *>(off);
            off += stride;
            conv_a = reinterpret_cast<__ubuf__ Dtype *>(off);
            off += stride;
            conv_A_log = reinterpret_cast<__ubuf__ Dtype *>(off);
            off += stride;
            conv_dt_bias = reinterpret_cast<__ubuf__ Dtype *>(off);
            off += stride;
        }
        stride = DIV_ROUND_UP(num_v_heads * sizeof(float), 256) * 256;
        bufElems = (uint32_t)(stride / sizeof(float));
        b_buf = reinterpret_cast<__ubuf__ float *>(off);
        off += stride;
        a_buf = reinterpret_cast<__ubuf__ float *>(off);
        off += stride;
        A_log_buf = reinterpret_cast<__ubuf__ float *>(off);
        off += stride;
        dt_bias_buf = reinterpret_cast<__ubuf__ float *>(off);
        off += stride;
        beta_buf = reinterpret_cast<__ubuf__ float *>(off);
        off += stride;
        g_buf = reinterpret_cast<__ubuf__ float *>(off);
        off += stride;
        ones_buf = reinterpret_cast<__ubuf__ float *>(off);
    }

    __aicore__ inline void Beta()
    {
        // ones covers the full repeat envelope (DIV_ROUND_UP(num_v_heads, 64) x 64
        // lanes).
        int lanesPerRepeat = VECTOR_MAX_BYTESIZE / sizeof(float);
        int onesCount = DIV_ROUND_UP(num_v_heads, lanesPerRepeat) * lanesPerRepeat;
        // The dtype<->fp32 casts stay Level-0 under the ambient full window (the
        // count forms would re-emit the mask dance per call): strides are the
        // canonical mixed-width Cast values — 8 blocks on the fp32 side, 4 on
        // the fp16/bf16 side, since a repeat counts 64 elements of the wider
        // operand (issue #69).
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        // Level-0 under the ambient full window (kernel entry pins it; no
        // partial-window op runs in this kernel).
        Duplicate<float, false>(UbView(ones_buf, bufElems), (float)1.0, fullMask,
                                (uint8_t)(onesCount / lanesPerRepeat), (uint16_t)1, (uint8_t)8);
        PipeBarrier<PIPE_V>();
        const uint8_t castRepeat = static_cast<uint8_t>(calcRepeat);
        for (int i = 0; i < bsz * seqlen; i++) {
            if (i % block_num != block_idx)
                continue;
            int bOffset = num_v_heads * i;
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            if constexpr (std::is_same<Dtype, float>::value) {
                DataCopy(UbView(b_buf, bufElems), GmView(b + bOffset),
                         DataCopyParams(num, 1, 0, 0));
                PipeBarrier<PIPE_MTE2>();
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            } else {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                DataCopy(UbView(conv_b, convElems), GmView(b + bOffset),
                         DataCopyParams(num, 1, 0, 0));
                PipeBarrier<PIPE_MTE2>();
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                Cast<float, Dtype, false>(UbView(b_buf, bufElems), UbView(conv_b, convElems),
                                          RoundMode::CAST_NONE, fullMask, castRepeat,
                                          UnaryRepeatParams{1, 1, 8, 4});
                PipeBarrier<PIPE_V>();
            }

            // sigmoid chain in Level-0 under the ambient full window: the count
            // forms would re-emit the mask dance per call (envelope = castRepeat
            // x 64 lanes).
            Muls<float, false>(UbView(b_buf, bufElems), UbView(b_buf, bufElems), (float)-1.0,
                               fullMask, castRepeat, UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();

            Exp<float, false>(UbView(b_buf, bufElems), UbView(b_buf, bufElems), fullMask,
                              castRepeat, UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();

            Adds<float, false>(UbView(b_buf, bufElems), UbView(b_buf, bufElems), (float)1.0,
                               fullMask, castRepeat, UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();

            // sigmoid(x) = 1 / (1 + e^-x)
            Div<float, false>(UbView(b_buf, bufElems), UbView(ones_buf, bufElems),
                              UbView(b_buf, bufElems), fullMask, castRepeat,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            PipeBarrier<PIPE_V>();

            if constexpr (std::is_same<Dtype, float>::value) {
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopy(GmView(beta + bOffset), UbView(b_buf, bufElems),
                         DataCopyParams(num, 1, 0, 0));
                PipeBarrier<PIPE_MTE3>();
            } else {
                // CAST_NONE and CAST_RINT denote the same round-to-nearest-even for
                // the lossy f32->f16/bf16 conversions; the per-dtype pick exists
                // because dav_c220 implements CAST_NONE only for f32->f16.
                constexpr RoundMode kRound = std::is_same<Dtype, float16_t>::value
                                                 ? RoundMode::CAST_NONE
                                                 : RoundMode::CAST_RINT;
                Cast<Dtype, float, false>(UbView(conv_b, convElems), UbView(b_buf, bufElems),
                                          kRound, fullMask, castRepeat,
                                          UnaryRepeatParams{1, 1, 4, 8});
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopy(GmView(beta + bOffset), UbView(conv_b, convElems),
                         DataCopyParams(num, 1, 0, 0));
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
            CopyGmToUbufAligned(UbView(A_log_buf, bufElems),
                                GmView(reinterpret_cast<__gm__ float *>(A_log)), gateBytes);
            PipeBarrier<PIPE_MTE2>();
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        } else {
            DataCopy(UbView(conv_A_log, convElems), GmView(A_log), DataCopyParams(num, 1, 0, 0));
            PipeBarrier<PIPE_MTE2>();
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Cast<float, Dtype, false>(UbView(A_log_buf, bufElems), UbView(conv_A_log, convElems),
                                      RoundMode::CAST_NONE, fullMask, castRepeat,
                                      UnaryRepeatParams{1, 1, 8, 4});
            PipeBarrier<PIPE_V>();
        }
        // e^x; Level-0 under the ambient full window.
        Exp<float, false>(UbView(A_log_buf, bufElems), UbView(A_log_buf, bufElems), fullMask,
                          castRepeat, UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();

        // -(e^x); Level-0 under the ambient full window.
        Muls<float, false>(UbView(A_log_buf, bufElems), UbView(A_log_buf, bufElems), (float)-1.0,
                           fullMask, castRepeat, UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();

        // load dt_bias
        if (biasFp32 || std::is_same<Dtype, float>::value) {
            CopyGmToUbufAligned(UbView(dt_bias_buf, bufElems),
                                GmView(reinterpret_cast<__gm__ float *>(dt_bias)), gateBytes);
            PipeBarrier<PIPE_MTE2>();
        } else {
            DataCopy(UbView(conv_dt_bias, convElems), GmView(dt_bias),
                     DataCopyParams(num, 1, 0, 0));
            PipeBarrier<PIPE_MTE2>();
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Cast<float, Dtype, false>(UbView(dt_bias_buf, bufElems),
                                      UbView(conv_dt_bias, convElems), RoundMode::CAST_NONE,
                                      fullMask, castRepeat, UnaryRepeatParams{1, 1, 8, 4});
            PipeBarrier<PIPE_V>();
        }
        // load a and calc decay
        for (int i = 0; i < bsz * seqlen; i++) {
            if (i % block_num != block_idx)
                continue;
            int aOffset = num_v_heads * i;
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            if constexpr (std::is_same<Dtype, float>::value) {
                DataCopy(UbView(a_buf, bufElems), GmView(a + aOffset),
                         DataCopyParams(num, 1, 0, 0));
                PipeBarrier<PIPE_MTE2>();
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            } else {
                DataCopy(UbView(conv_a, convElems), GmView(a + aOffset),
                         DataCopyParams(num, 1, 0, 0));
                PipeBarrier<PIPE_MTE2>();
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                Cast<float, Dtype, false>(UbView(a_buf, bufElems), UbView(conv_a, convElems),
                                          RoundMode::CAST_NONE, fullMask, castRepeat,
                                          UnaryRepeatParams{1, 1, 8, 4});
                PipeBarrier<PIPE_V>();
            }

            // softplus chain in Level-0 under the ambient full window: the count
            // forms would re-emit the mask dance per call (envelope = castRepeat
            // x 64 lanes).
            // x = a + dt_bias
            Add<float, false>(UbView(a_buf, bufElems), UbView(a_buf, bufElems),
                              UbView(dt_bias_buf, bufElems), fullMask, castRepeat,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            PipeBarrier<PIPE_V>();

            Exp<float, false>(UbView(a_buf, bufElems), UbView(a_buf, bufElems), fullMask,
                              castRepeat, UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();

            Adds<float, false>(UbView(a_buf, bufElems), UbView(a_buf, bufElems), (float)1.0,
                               fullMask, castRepeat, UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();

            // softplus(x) = ln(1 + e^x)
            Ln<float, false>(UbView(a_buf, bufElems), UbView(a_buf, bufElems), fullMask, castRepeat,
                             UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();

            // g = -e^A_log * softplus(x)
            Mul<float, false>(UbView(a_buf, bufElems), UbView(a_buf, bufElems),
                              UbView(A_log_buf, bufElems), fullMask, castRepeat,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            PipeBarrier<PIPE_V>();

            if (gFp32 || std::is_same<Dtype, float>::value) {
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                CopyUbufToGmAligned(GmView(reinterpret_cast<__gm__ float *>(g) + aOffset),
                                    UbView(a_buf, bufElems), gateBytes);
                PipeBarrier<PIPE_MTE3>();
            } else {
                // Same per-dtype round-mode pick as the Beta() output cast: the two
                // spellings are numerically the same RNE, but dav_c220 implements
                // CAST_NONE only for f32->f16.
                constexpr RoundMode kRound = std::is_same<Dtype, float16_t>::value
                                                 ? RoundMode::CAST_NONE
                                                 : RoundMode::CAST_RINT;
                Cast<Dtype, float, false>(UbView(conv_a, convElems), UbView(a_buf, bufElems),
                                          kRound, fullMask, castRepeat,
                                          UnaryRepeatParams{1, 1, 4, 8});
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopy(GmView(g + aOffset), UbView(conv_a, convElems),
                         DataCopyParams(num, 1, 0, 0));
                PipeBarrier<PIPE_MTE3>();
            }
        }
    }

private:
    __gm__ Dtype *b;
    __gm__ Dtype *a;
    __gm__ Dtype *A_log;
    __gm__ Dtype *dt_bias;
    __gm__ Dtype *beta;
    __gm__ Dtype *g;

    __ubuf__ Dtype *conv_b;
    __ubuf__ Dtype *conv_a;
    __ubuf__ Dtype *conv_A_log;
    __ubuf__ Dtype *conv_dt_bias;
    __ubuf__ float *beta_buf;
    __ubuf__ float *g_buf;
    __ubuf__ float *b_buf;
    __ubuf__ float *a_buf;
    __ubuf__ float *A_log_buf;
    __ubuf__ float *dt_bias_buf;
    __ubuf__ float *ones_buf;
    // Element counts for the UbView bindings above (256B-aligned slot extents).
    uint32_t convElems;
    uint32_t bufElems;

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
