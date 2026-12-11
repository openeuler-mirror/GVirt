/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 */
#pragma once
#include "kernel_macro.h"
#include "kernel_param.h"
#include "matmul.h"
#include "norm.h"

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)

class IndexerC8Buffers
{
public:
    static constexpr uint32_t dim = 128;
    static constexpr uint32_t rope_dim = 64;
    static constexpr uint32_t rows = INDEXER_C8_TILE_ROWS / 2;
    static constexpr float quant_max = 127.0f;
    // Raw __ubuf__ pointer members (the a6d49217 form): a LocalTensor member
    // washes the position into a runtime load, which keeps the annotated
    // wrappers' (DataCopy/Cast/Gather/CompareScalar) position dispatch alive
    // and arms --cce-auto-sync around every call. Each consumer rebuilds a
    // constant-position view at its use site (UbView, kernel_macro.h); norm.h's
    // reduce_sum keeps its CCE __ubuf__* signature and consumes `tmp` directly.
    // The dtype-twin faces (u32 over the fp32 windows, u8/u64 over `rounded`,
    // u16 over the scale slots) are derived at their call sites.
    __ubuf__ float *ub_weight;
    __ubuf__ float *ub_bias;
    __ubuf__ float *x;
    __ubuf__ float *tmp;
    __ubuf__ float *other;
    __ubuf__ float *trig;
    __ubuf__ float *cos;
    __ubuf__ float *sin;
    __ubuf__ bfloat16_t *bf;
    __ubuf__ bfloat16_t *trig_bf;
    __ubuf__ int32_t *rounded;
    __ubuf__ half *half_values;
    __ubuf__ half *scale_half;
    __ubuf__ half *scale_scatter;
    __ubuf__ half *scaled_weights;
    __ubuf__ int8_t *quant;
    __ubuf__ float *stats;
    __ubuf__ float *scale;
    __ubuf__ float *factor;
    __ubuf__ float *numerator;
    __ubuf__ int64_t *position[PINGPONG_BUF_NUM];
    __ubuf__ int32_t *slot[PINGPONG_BUF_NUM];
    __ubuf__ bfloat16_t *head_weight[PINGPONG_BUF_NUM];
    __ubuf__ uint32_t *cos_indices;
    __ubuf__ uint32_t *sin_indices;
    __ubuf__ uint32_t *swap_indices;
    __ubuf__ uint32_t *row_indices;
    __ubuf__ float *rope_sign;

    __aicore__ inline void Init(GM_ADDR normWeight, GM_ADDR normBias)
    {
        uint64_t off = 0;
        ub_weight = reinterpret_cast<__ubuf__ float *>(off);
        off += dim * sizeof(float);
        ub_bias = reinterpret_cast<__ubuf__ float *>(off);
        off += dim * sizeof(float);
        x = reinterpret_cast<__ubuf__ float *>(off);
        off += rows * dim * sizeof(float);
        tmp = reinterpret_cast<__ubuf__ float *>(off);
        off += rows * dim * sizeof(float);
        other = reinterpret_cast<__ubuf__ float *>(off);
        off += rows * rope_dim * sizeof(float);
        trig = reinterpret_cast<__ubuf__ float *>(off);
        off += rows * rope_dim * sizeof(float);
        cos = reinterpret_cast<__ubuf__ float *>(off);
        off += rows * rope_dim * sizeof(float);
        sin = reinterpret_cast<__ubuf__ float *>(off);
        off += rows * rope_dim * sizeof(float);
        bf = reinterpret_cast<__ubuf__ bfloat16_t *>(off);
        off += rows * dim * sizeof(bfloat16_t);
        trig_bf = reinterpret_cast<__ubuf__ bfloat16_t *>(off);
        off += rows * rope_dim * sizeof(bfloat16_t);
        rounded = reinterpret_cast<__ubuf__ int32_t *>(off);
        off += rows * dim * sizeof(int32_t);
        half_values = reinterpret_cast<__ubuf__ half *>(off);
        off += rows * dim * sizeof(half);
        quant = reinterpret_cast<__ubuf__ int8_t *>(off);
        off += rows * dim * sizeof(int8_t);
        stats = reinterpret_cast<__ubuf__ float *>(off);
        off += VECTOR_MAX_BYTESIZE;
        scale = reinterpret_cast<__ubuf__ float *>(off);
        off += VECTOR_MAX_BYTESIZE;
        factor = reinterpret_cast<__ubuf__ float *>(off);
        off += VECTOR_MAX_BYTESIZE;
        numerator = reinterpret_cast<__ubuf__ float *>(off);
        off += VECTOR_MAX_BYTESIZE;
        scale_half = reinterpret_cast<__ubuf__ half *>(off);
        off += VECTOR_MAX_BYTESIZE;
        scale_scatter = reinterpret_cast<__ubuf__ half *>(off);
        off += rows * UB_BUF_ALIGN_SIZE;
        scaled_weights = reinterpret_cast<__ubuf__ half *>(off);
        off += VECTOR_MAX_BYTESIZE;
        for (uint32_t i = 0; i < PINGPONG_BUF_NUM; ++i) {
            position[i] = reinterpret_cast<__ubuf__ int64_t *>(off);
            off += rows * sizeof(int64_t);
            slot[i] = reinterpret_cast<__ubuf__ int32_t *>(off);
            off += rows * sizeof(int32_t);
            head_weight[i] = reinterpret_cast<__ubuf__ bfloat16_t *>(off);
            off += rows * sizeof(bfloat16_t);
        }
        cos_indices = reinterpret_cast<__ubuf__ uint32_t *>(off);
        off += rows * rope_dim * sizeof(uint32_t);
        sin_indices = reinterpret_cast<__ubuf__ uint32_t *>(off);
        off += rows * rope_dim * sizeof(uint32_t);
        swap_indices = reinterpret_cast<__ubuf__ uint32_t *>(off);
        off += rows * rope_dim * sizeof(uint32_t);
        row_indices = reinterpret_cast<__ubuf__ uint32_t *>(off);
        off += VECTOR_MAX_BYTESIZE;
        rope_sign = reinterpret_cast<__ubuf__ float *>(off);
        off += VECTOR_MAX_BYTESIZE;
        assert(off <= UB_SIZE);

        // Use-site constant-position views over the freshly bound raw members;
        // the dtype twins (s32 over the u32 index tables) bind their own windows.
        LocalTensor<int32_t> roundedUb = UbView(this->rounded, rows * dim);
        LocalTensor<int32_t> rowIdxI32Ub =
            UbView((__ubuf__ int32_t *)this->row_indices, VECTOR_MAX_NUM_OF_FP32);
        LocalTensor<int32_t> cosIdxI32Ub =
            UbView((__ubuf__ int32_t *)this->cos_indices, rows * rope_dim);
        LocalTensor<int32_t> sinIdxI32Ub =
            UbView((__ubuf__ int32_t *)this->sin_indices, rows * rope_dim);
        LocalTensor<int32_t> swapIdxI32Ub =
            UbView((__ubuf__ int32_t *)this->swap_indices, rows * rope_dim);
        LocalTensor<float> ropeSignUb = UbView(this->rope_sign, VECTOR_MAX_NUM_OF_FP32);
        LocalTensor<float> weightUb = UbView(this->ub_weight, dim);
        LocalTensor<float> biasUb = UbView(this->ub_bias, dim);

        constexpr uint64_t sign_masks[] = {0xAAAAAAAAAAAAAAAA, 0xCCCCCCCCCCCCCCCC,
                                           0xF0F0F0F0F0F0F0F0, 0xFF00FF00FF00FF00,
                                           0xFFFF0000FFFF0000, 0xFFFFFFFF00000000};
        // rounded[i] = i * sizeof(float): bit-decomposed masked adds. The
        // set_vector_mask(0, sign_masks[bit]) windows are non-contiguous bit masks, so
        // each Level-0 Adds carries its own mask (the count APIs cannot express them).
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        Duplicate<int32_t, false>(roundedUb, int32_t(0), fullMask, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        for (uint32_t bit = 0; bit < 6; ++bit) {
            uint64_t signMask[2] = {sign_masks[bit], 0};
            Adds(roundedUb, roundedUb, int32_t((1u << bit) * sizeof(float)), signMask, 1,
                 UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();
        }
        // The bit-decomposed Adds leave their sign window in the register; the
        // full-window Level-0 calls below read the register, so restore the full
        // window first (the CCE baseline pinned set_vector_mask(-1, -1) here).
        ResetMask();
        Muls<int32_t, false>(rowIdxI32Ub, roundedUb, int32_t(dim), fullMask, 1,
                             UnaryRepeatParams(1, 1, 8, 8));
        // Each row has a different gather base; fill its 64 offsets together.
        for (uint32_t r = 0; r < rows; ++r) {
            auto cosIdx = cosIdxI32Ub[r * rope_dim];
            auto sinIdx = sinIdxI32Ub[r * rope_dim];
            auto swapIdx = swapIdxI32Ub[r * rope_dim];
            Adds<int32_t, false>(cosIdx, roundedUb, int32_t(r * rope_dim * sizeof(float)), fullMask,
                                 1, UnaryRepeatParams(1, 1, 8, 8));
            Adds<int32_t, false>(sinIdx, roundedUb, int32_t((r * rope_dim + 1) * sizeof(float)),
                                 fullMask, 1, UnaryRepeatParams(1, 1, 8, 8));
            Adds<int32_t, false>(swapIdx, roundedUb, int32_t((r * dim + 1) * sizeof(float)),
                                 fullMask, 1, UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();
            // Odd-lane correction under the 0xAAAA window (legacy
            // set_vector_mask(0, sign_masks[0])) -> Level-0 bit mask, same as above.
            uint64_t oddMask[2] = {sign_masks[0], 0};
            Adds(cosIdx, roundedUb, (int32_t(r * rope_dim) - 1) * int32_t(sizeof(float)), oddMask,
                 1, UnaryRepeatParams(1, 1, 8, 8));
            Adds(sinIdx, roundedUb, int32_t(r * rope_dim * sizeof(float)), oddMask, 1,
                 UnaryRepeatParams(1, 1, 8, 8));
            Adds(swapIdx, roundedUb, (int32_t(r * dim) - 1) * int32_t(sizeof(float)), oddMask, 1,
                 UnaryRepeatParams(1, 1, 8, 8));
            // The odd-lane Adds leave the 0xAAAA window in the register; restore
            // the full window for the next iteration's full-window Adds (CCE
            // loop-end pin).
            ResetMask();
        }
        Duplicate<float, false>(ropeSignUb, 1.0f, fullMask, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        // Sign flip on the odd lanes: the 0x5555... window is a non-contiguous bit
        // mask -> Level-0 Duplicate carries it per call (legacy masked vector_dup).
        uint64_t ropeOddMask[2] = {0x5555555555555555, 0};
        Duplicate(ropeSignUb, -1.0f, ropeOddMask, 1, 1, 8);
        // Restore the full window: the odd-lane residue must not leak into the
        // tile loop's isSetMask=false readers (the first Duplicate in
        // prepare_tile, ConvertInput/ConvertOutput) — the count forms that
        // used to wash it after this point are converted to Level-0.
        ResetMask();
        // align_b32 form: byte-granular pad copy regardless of alignment
        // (blockLen/strides in bytes; the 4th DataCopyPadExtParams defaults to the
        // all-zero padding args).
        __gm__ float *normWeightGm = (__gm__ float *)normWeight;
        __gm__ float *normBiasGm = (__gm__ float *)normBias;
        DataCopyPad(weightUb, GmView(normWeightGm),
                    DataCopyExtParams(1, dim * sizeof(float), 0, 0, 0),
                    DataCopyPadExtParams<float>());
        DataCopyPad(biasUb, GmView(normBiasGm), DataCopyExtParams(1, dim * sizeof(float), 0, 0, 0),
                    DataCopyPadExtParams<float>());
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void LayerNorm(uint32_t count, float norm_eps)
    {
        uint32_t norm_repeat = DIV_ROUND_UP(dim, VECTOR_MAX_NUM_OF_FP32);
        // Use-site constant-position views over the raw members (see the class
        // comment); `tmp` stays raw for reduce_sum's CCE signature.
        LocalTensor<float> xUb = UbView(this->x, rows * dim);
        LocalTensor<float> tmpUb = UbView(this->tmp, rows * dim);
        LocalTensor<float> statsUb = UbView(this->stats, VECTOR_MAX_NUM_OF_FP32);
        LocalTensor<float> factorUb = UbView(this->factor, VECTOR_MAX_NUM_OF_FP32);
        LocalTensor<float> numeratorUb = UbView(this->numerator, VECTOR_MAX_NUM_OF_FP32);
        LocalTensor<float> weightUb = UbView(this->ub_weight, dim);
        LocalTensor<float> biasUb = UbView(this->ub_bias, dim);
        LocalTensor<bfloat16_t> bfUb = UbView(this->bf, rows * dim);
        LocalTensor<uint32_t> statsU32 =
            UbView((__ubuf__ uint32_t *)this->stats, VECTOR_MAX_NUM_OF_FP32);
        LocalTensor<uint32_t> tmpU32 = UbView((__ubuf__ uint32_t *)this->tmp, rows * dim);
        LocalTensor<uint32_t> rowIndicesUb = UbView(this->row_indices, VECTOR_MAX_NUM_OF_FP32);
        // Repeat envelopes: one repeat covers 64 fp32 lanes, so the Level-0
        // repeats take repeat * lanes to keep the same lane coverage. The full
        // envelope calls run isSetMask=false under the caller's pinned full
        // register.
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        Muls<float, false>(tmpUb, xUb, 1.0f / dim, fullMask, (uint8_t)(count * norm_repeat),
                           UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        reduce_sum(tmp, count, dim);
        PipeBarrier<PIPE_V>();
        // Gather Level-2: the count-mask window folds into the element-count mask
        // (the tail path keeps repeat=1 and dstRepStride=8).
        Gather(statsU32, tmpU32, rowIndicesUb, 0, count);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        // Raw UB deref: the V_S pair above orders the Gather result.
        __ubuf__ float *statsPtr = this->stats;
        // The count-form Gather leaves the [0, count) window in the register
        // (its tail call programs the mask and never restores); the Level-2
        // count forms this used to feed re-set their own masks, but the
        // isSetMask=false calls below read the register — restore the full
        // window first.
        ResetMask();
        for (uint32_t r = 0; r < count; ++r) {
            Adds<float, false>(xUb[r * dim], xUb[r * dim], -statsPtr[r], fullMask,
                               (uint8_t)norm_repeat, UnaryRepeatParams(1, 1, 8, 8));
        }
        PipeBarrier<PIPE_V>();
        Mul<float, false>(tmpUb, xUb, xUb, fullMask, (uint8_t)(count * norm_repeat),
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();
        Muls<float, false>(tmpUb, tmpUb, 1.0f / dim, fullMask, (uint8_t)(count * norm_repeat),
                           UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        reduce_sum(tmp, count, dim);
        PipeBarrier<PIPE_V>();
        Gather(statsU32, tmpU32, rowIndicesUb, 0, count);
        PipeBarrier<PIPE_V>();
        // Only [0, count) lanes carry gathered stats (count <= 64: one repeat,
        // low register): pin the window once for the 4-call group instead of
        // the per-call count-mask dance, then restore the full window.
        uint64_t countMask[2] = {((uint64_t)1 << count) - 1, 0};
        SetMask((int32_t)count);
        Adds<float, false>(statsUb, statsUb, norm_eps, countMask, (uint8_t)1,
                           UnaryRepeatParams(1, 1, 8, 8));
        Duplicate<float, false>(numeratorUb, 1.0f, countMask, (uint8_t)1, (uint16_t)1, (uint8_t)8);
        PipeBarrier<PIPE_V>();
        Sqrt<float, false>(statsUb, statsUb, countMask, (uint8_t)1, UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        Div<float, false>(factorUb, numeratorUb, statsUb, countMask, (uint8_t)1,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        ResetMask();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        // Raw UB deref: the V_S pair above orders the Div result.
        __ubuf__ float *factorPtr = this->factor;
        for (uint32_t r = 0; r < count; ++r) {
            float factor = factorPtr[r];
            Muls<float, false>(xUb[r * dim], xUb[r * dim], factor, fullMask, (uint8_t)norm_repeat,
                               UnaryRepeatParams(1, 1, 8, 8));
        }
        PipeBarrier<PIPE_V>();
        // Weight/bias affine: src1 broadcasts across repeats (src1RepStride=0) and
        // the row-gapped strides (16 vs 8) cannot fold to a count -> Level-0 with
        // positional strides under the full bit mask. isSetMask=false: the stats
        // group's trailing ResetMask above re-pinned the full window, and the
        // false Muls in between do not touch the register.
        for (uint32_t half = 0; half < 2; ++half) {
            uint32_t off = half * VECTOR_MAX_NUM_OF_FP32;
            Mul<float, false>(xUb[off], xUb[off], weightUb[off], fullMask, (uint8_t)count,
                              BinaryRepeatParams(1, 1, 1, 16, 16, 0));
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t half = 0; half < 2; ++half) {
            uint32_t off = half * VECTOR_MAX_NUM_OF_FP32;
            Add<float, false>(xUb[off], xUb[off], biasUb[off], fullMask, (uint8_t)count,
                              BinaryRepeatParams(1, 1, 1, 16, 16, 0));
        }
        PipeBarrier<PIPE_V>();
        ConvertOutput(bfUb, xUb, count * norm_repeat);
        PipeBarrier<PIPE_V>();
        ConvertInput(xUb, bfUb, count * norm_repeat);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void RoPE(uint32_t count, bool isKey)
    {
        uint32_t calc_repeat = DIV_ROUND_UP(dim, VECTOR_MAX_NUM_OF_FP32);
        uint32_t trigRows = isKey ? count : 1;
        // Use-site constant-position views over the raw members (see the class
        // comment); the u32 twins bind the fp32-bit-pattern Gather faces.
        LocalTensor<float> xUb = UbView(this->x, rows * dim);
        LocalTensor<float> tmpUb = UbView(this->tmp, rows * dim);
        LocalTensor<float> otherUb = UbView(this->other, rows * rope_dim);
        LocalTensor<float> trigUb = UbView(this->trig, rows * rope_dim);
        LocalTensor<float> cosUb = UbView(this->cos, rows * rope_dim);
        LocalTensor<float> sinUb = UbView(this->sin, rows * rope_dim);
        LocalTensor<float> ropeSignUb = UbView(this->rope_sign, VECTOR_MAX_NUM_OF_FP32);
        LocalTensor<bfloat16_t> bfUb = UbView(this->bf, rows * dim);
        LocalTensor<uint32_t> xU32 = UbView((__ubuf__ uint32_t *)this->x, rows * dim);
        LocalTensor<uint32_t> cosU32 = UbView((__ubuf__ uint32_t *)this->cos, rows * rope_dim);
        LocalTensor<uint32_t> sinU32 = UbView((__ubuf__ uint32_t *)this->sin, rows * rope_dim);
        LocalTensor<uint32_t> otherU32 = UbView((__ubuf__ uint32_t *)this->other, rows * rope_dim);
        LocalTensor<uint32_t> trigU32 = UbView((__ubuf__ uint32_t *)this->trig, rows * rope_dim);
        LocalTensor<uint32_t> cosIndicesUb = UbView(this->cos_indices, rows * rope_dim);
        LocalTensor<uint32_t> sinIndicesUb = UbView(this->sin_indices, rows * rope_dim);
        LocalTensor<uint32_t> swapIndicesUb = UbView(this->swap_indices, rows * rope_dim);
        // Full-mask multi-repeat Gather (Level-0): each repeat writes one 64-lane
        // row at dstRepStride=8.
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        Gather(cosU32, trigU32, cosIndicesUb, 0, fullMask, (uint8_t)trigRows, 8);
        Gather(sinU32, trigU32, sinIndicesUb, 0, fullMask, (uint8_t)trigRows, 8);
        Gather(otherU32, xU32, swapIndicesUb, 0, fullMask, (uint8_t)count, 8);
        PipeBarrier<PIPE_V>();
        // Row-gapped strides (dstRep 8 vs src0Rep 16, half-row vs row) and the query
        // broadcast (src1RepStride=0) cannot fold to a count -> Level-0 with
        // positional strides. isSetMask=false: the full-mask Gathers above left
        // the full window in the register, so no call re-emits it.
        Mul<float, false>(tmpUb, xUb, cosUb, fullMask, (uint8_t)count,
                          BinaryRepeatParams(1, 1, 1, 8, 16, isKey ? 8 : 0));
        Mul<float, false>(otherUb, otherUb, sinUb, fullMask, (uint8_t)count,
                          BinaryRepeatParams(1, 1, 1, 8, 8, isKey ? 8 : 0));
        PipeBarrier<PIPE_V>();
        Mul<float, false>(otherUb, otherUb, ropeSignUb, fullMask, (uint8_t)count,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 0));
        PipeBarrier<PIPE_V>();
        Add<float, false>(xUb, tmpUb, otherUb, fullMask, (uint8_t)count,
                          BinaryRepeatParams(1, 1, 1, 16, 8, 8));
        PipeBarrier<PIPE_V>();
        ConvertOutput(bfUb, xUb, count * calc_repeat);
    }

    __aicore__ inline void Quantize(uint32_t count)
    {
        uint32_t calc_repeat = DIV_ROUND_UP(dim, VECTOR_MAX_NUM_OF_FP32);
        uint32_t quant_repeat = DIV_ROUND_UP(dim, VECTOR_MAX_NUM_OF_FP16);
        // Use-site constant-position views over the raw members (see the class
        // comment); rounded's u8 face feeds the CompareScalar bitmap.
        LocalTensor<float> xUb = UbView(this->x, rows * dim);
        LocalTensor<float> tmpUb = UbView(this->tmp, rows * dim);
        LocalTensor<float> statsUb = UbView(this->stats, VECTOR_MAX_NUM_OF_FP32);
        LocalTensor<float> factorUb = UbView(this->factor, VECTOR_MAX_NUM_OF_FP32);
        LocalTensor<float> numeratorUb = UbView(this->numerator, VECTOR_MAX_NUM_OF_FP32);
        LocalTensor<float> scaleUb = UbView(this->scale, VECTOR_MAX_NUM_OF_FP32);
        LocalTensor<int32_t> roundedUb = UbView(this->rounded, rows * dim);
        LocalTensor<uint8_t> roundedU8Ub = UbView((__ubuf__ uint8_t *)this->rounded, 16);
        LocalTensor<half> halfValuesUb = UbView(this->half_values, rows * dim);
        LocalTensor<half> scaleHalfUb = UbView(this->scale_half, VECTOR_MAX_NUM_OF_FP16);
        LocalTensor<int8_t> quantUb = UbView(this->quant, rows * dim);
        LocalTensor<uint32_t> statsU32 =
            UbView((__ubuf__ uint32_t *)this->stats, VECTOR_MAX_NUM_OF_FP32);
        LocalTensor<uint32_t> tmpU32 = UbView((__ubuf__ uint32_t *)this->tmp, rows * dim);
        LocalTensor<uint32_t> rowIndicesUb = UbView(this->row_indices, VECTOR_MAX_NUM_OF_FP32);
        // Full-mask repeat envelopes: the Level-0 calls run isSetMask=false
        // under the caller's pinned full register.
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        Abs<float, false>(tmpUb, xUb, fullMask, (uint8_t)(count * calc_repeat),
                          UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        for (uint32_t r = 0; r < count; ++r) {
            ReduceMax(this->tmp + r * dim, this->tmp + r * dim, dim);
        }
        PipeBarrier<PIPE_V>();
        // The gather below stays Level-2 (the count-mask window folds into the
        // element-count mask); the dup/muls group runs on the [0, count) lane
        // window (count <= 64: one repeat, low register) pinned once.
        Gather(statsU32, tmpU32, rowIndicesUb, 0, count);
        uint64_t countMask[2] = {((uint64_t)1 << count) - 1, 0};
        SetMask((int32_t)count);
#if __NPU_ARCH__ != 3510
        Duplicate<float, false>(factorUb, 0.0f, countMask, (uint8_t)1, (uint16_t)1, (uint8_t)8);
        Duplicate<float, false>(numeratorUb, static_cast<float>(quant_max), countMask, (uint8_t)1,
                                (uint16_t)1, (uint8_t)8);
#endif
        PipeBarrier<PIPE_V>();
        Muls<float, false>(scaleUb, statsUb, 1.0f / quant_max, countMask, (uint8_t)1,
                           UnaryRepeatParams(1, 1, 8, 8));
#if __NPU_ARCH__ != 3510
        // No ResetMask here: the interim consumers (CompareScalar below is
        // mask-agnostic, then scalar reads) never read the register, and the
        // next window programmer overwrites it.
        // CompareScalar (NE): the API mask argument is discarded by the impl
        // (mask-agnostic bitmap), repeat/strides unchanged.
        CompareScalar(roundedU8Ub, statsUb, 0.0f, CMPMODE::NE, (uint64_t)-1, 1,
                      UnaryRepeatParams(0, 1, 0, 8));
#endif
        // The V_S drain orders both the CompareScalar bitmap (220) and the scale
        // Muls for the scaleHalf cast and the raw scalar reads below.
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
#if __NPU_ARCH__ != 3510
        // Raw UB deref: the V_S pair above orders the CompareScalar bitmap.
        uint64_t nonzero = *(reinterpret_cast<__ubuf__ uint64_t *>(this->rounded));
        nonzero &= (1ull << count) - 1;
        if (nonzero) {
            // Runtime bitmap window -> Level-0 Div with the bit mask (non-contiguous,
            // cannot fold to a count).
            uint64_t nonzeroMask[2] = {nonzero, 0};
            Div(factorUb, numeratorUb, statsUb, nonzeroMask, 1,
                BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        }
#endif
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        // Cast under the [0, count) window: pin it once (count <= 64) for the
        // f32->f16 conversion, then restore the full window for the loop below.
        SetMask((int32_t)count);
        Cast<half, float, false>(scaleHalfUb, scaleUb, RoundMode::CAST_NONE, countMask, (uint8_t)1,
                                 UnaryRepeatParams(1, 1, 4, 8));
        ResetMask();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
#if __NPU_ARCH__ == 3510
        // dav_c310: arch35 npu_dynamic_quant = rint(x/scale) true division; the release
        // multiply rounds .5 quotients the other way. Zero rows broadcast 1.0 (avoids 0/0).
        __ubuf__ float *scalePtr = this->scale;
        for (uint32_t r = 0; r < count; ++r) {
            float scale = scalePtr[r];
            Duplicate<float, false>(tmpUb[r * dim], scale != 0.0f ? scale : 1.0f, fullMask,
                                    (uint8_t)calc_repeat, (uint16_t)1, (uint8_t)8);
        }
        PipeBarrier<PIPE_V>();
        Div<float, false>(xUb, xUb, tmpUb, fullMask, (uint8_t)(count * calc_repeat),
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
#else
        // Raw UB deref: the V_S pair above orders the runtime-mask Div result.
        __ubuf__ float *factorPtr = this->factor;
        for (uint32_t r = 0; r < count; ++r) {
            float factor = factorPtr[r];
            Muls<float, false>(xUb[r * dim], xUb[r * dim], factor, fullMask, (uint8_t)calc_repeat,
                               UnaryRepeatParams(1, 1, 8, 8));
        }
#endif
        PipeBarrier<PIPE_V>();
        // Preserve direct FP32 -> nearest INT32 rounding before INT8 packing.
        Cast<int32_t, float, false>(roundedUb, xUb, RoundMode::CAST_RINT, fullMask,
                                    (uint8_t)(count * calc_repeat), UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        Cast<float, int32_t, false>(xUb, roundedUb, RoundMode::CAST_NONE, fullMask,
                                    (uint8_t)(count * calc_repeat), UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        Cast<half, float, false>(halfValuesUb, xUb, RoundMode::CAST_NONE, fullMask,
                                 (uint8_t)(count * calc_repeat), UnaryRepeatParams(1, 1, 4, 8));
        PipeBarrier<PIPE_V>();
        // f16->s8 envelope: count * quant_repeat repeats x 128 f16 lanes.
        Cast<int8_t, half, false>(quantUb, halfValuesUb, RoundMode::CAST_NONE, fullMask,
                                  (uint8_t)(count * quant_repeat), UnaryRepeatParams(1, 1, 4, 8));
    }
};

__aicore__ inline bool indexer_c8_valid(int64_t pos, int32_t slot, uint32_t maxPosition,
                                        uint32_t capacity)
{
    return pos >= 0 && static_cast<uint64_t>(pos) < maxPosition && slot >= 0 &&
           static_cast<uint32_t>(slot) < capacity;
}

__aicore__ inline void indexer_c8_prepare_tile(GM_ADDR kw, GM_ADDR freqs, GM_ADDR positions,
                                               GM_ADDR slots, GM_ADDR q,
                                               __gm__ bfloat16_t *prepared, uint32_t task,
                                               uint32_t keyTiles, uint32_t tokens,
                                               uint32_t rowStride, uint32_t maxPosition,
                                               uint32_t capacity, bool freqsFp32, float normEps,
                                               uint32_t heads, uint32_t curr, IndexerC8Buffers &ub)
{
    bool isKey = task < keyTiles;
    // block_idx/block_num stay raw CCE builtins (see the MIX_AIC_1_2 note in
    // indexer_prepare_c8); GetSubBlockIdx returns the raw subblock id.
    uint32_t rowOffset = (uint32_t)(GetSubBlockIdx() * ub.rows);
    // Key tiles walk whole tokens (INDEXER_C8_TILE_ROWS rows per tile, split across the two
    // vector subblocks). Query tiles walk one token's head rows: heads beyond a single tile
    // span additional chunk tasks per token, so first is a head row inside the token.
    uint32_t token;
    uint32_t first;
    uint32_t count;
    if (isKey) {
        token = task * INDEXER_C8_TILE_ROWS + rowOffset;
        first = token;
        count = token < tokens ? MIN(ub.rows, tokens - token) : 0;
    } else {
        uint32_t qChunks = DIV_ROUND_UP(heads, INDEXER_C8_TILE_ROWS);
        token = (task - keyTiles) / qChunks;
        first = (task - keyTiles) % qChunks * INDEXER_C8_TILE_ROWS + rowOffset;
        count = first < heads ? MIN(ub.rows, heads - first) : 0;
    }
    if (count == 0) {
        return;
    }
    // Raw __gm__ pointer address book, rebound via GmView at each use site (the
    // a6d form; `prepared` already arrives as a raw pointer).
    __gm__ bfloat16_t *kwGm = (__gm__ bfloat16_t *)kw;
    __gm__ bfloat16_t *qGm = (__gm__ bfloat16_t *)q;
    __gm__ float *freqsFp32Gm = (__gm__ float *)freqs;
    __gm__ bfloat16_t *freqsBf16Gm = (__gm__ bfloat16_t *)freqs;
    __gm__ int64_t *positionsGm = (__gm__ int64_t *)positions;
    __gm__ int32_t *slotsGm = (__gm__ int32_t *)slots;
    // TODO: Use ping-pong UB input buffers to overlap loading and vector computation.
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    uint32_t posBytes = (isKey ? count : 1) * sizeof(int64_t);
    CopyGmToUbufAligned(UbView(ub.position[curr], ub.rows), GmView(positionsGm + token), posBytes);
    if (isKey) {
        CopyGmToUbufAligned(UbView(ub.slot[curr], ub.rows), GmView(slotsGm + first),
                            count * sizeof(int32_t));
        // Multi-burst row gather (align_b16 with a src row gap): nBurst,
        // lenBurst (bytes) and srcGap map 1:1 onto DataCopyExtParams.
        DataCopyPad(UbView(ub.bf, ub.rows * ub.dim), GmView(kwGm + (uint64_t)first * rowStride),
                    DataCopyExtParams(count, ub.dim * sizeof(bfloat16_t),
                                      (rowStride - ub.dim) * sizeof(bfloat16_t), 0, 0),
                    DataCopyPadExtParams<bfloat16_t>());
    } else {
        CopyGmToUbufAligned(UbView(ub.bf, ub.rows * ub.dim),
                            GmView(qGm + ((uint64_t)token * heads + first) * ub.dim),
                            count * ub.dim * sizeof(bfloat16_t));
        DataCopyPad(UbView(ub.head_weight[curr], ub.rows),
                    GmView(kwGm + (uint64_t)token * rowStride + ub.dim + first),
                    DataCopyExtParams(1, count * sizeof(bfloat16_t), 0, 0, 0),
                    DataCopyPadExtParams<bfloat16_t>());
    }
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    uint32_t trigRows = isKey ? count : 1;
    // Full-envelope zero fill (trigRows x 64 lanes); isSetMask=false reads the
    // caller's pinned full register (Init restores it after the odd-lane sign
    // fill).
    uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
    Duplicate<float, false>(UbView(ub.trig, ub.rows * ub.rope_dim), 0.0f, fullMask,
                            (uint8_t)trigRows, (uint16_t)1, (uint8_t)8);
    if (!freqsFp32) {
        PipeBarrier<PIPE_V>();
        ConvertOutput(UbView(ub.trig_bf, ub.rows * ub.rope_dim),
                      UbView(ub.trig, ub.rows * ub.rope_dim), trigRows);
    }
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    // Raw UB derefs: the MTE2_S pair above orders the position/slot loads
    // (CopyGmToUbufAligned earlier in this tile).
    __ubuf__ int64_t *posPtr = ub.position[curr];
    __ubuf__ int32_t *slotPtr = ub.slot[curr];
    for (uint32_t r = 0; r < trigRows; ++r) {
        int64_t pos = posPtr[r];
        bool valid = isKey ? indexer_c8_valid(pos, slotPtr[r], maxPosition, capacity)
                           : pos >= 0 && static_cast<uint64_t>(pos) < maxPosition;
        if (!valid) {
            continue;
        }
        if (freqsFp32) {
            CopyGmToUbufAligned(UbView(ub.trig, ub.rows * ub.rope_dim)[r * ub.rope_dim],
                                GmView(freqsFp32Gm + (uint64_t)pos * ub.rope_dim),
                                ub.rope_dim * sizeof(float));
        } else {
            CopyGmToUbufAligned(UbView(ub.trig_bf, ub.rows * ub.rope_dim)[r * ub.rope_dim],
                                GmView(freqsBf16Gm + (uint64_t)pos * ub.rope_dim),
                                ub.rope_dim * sizeof(bfloat16_t));
        }
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    ConvertInput(UbView(ub.x, ub.rows * ub.dim), UbView(ub.bf, ub.rows * ub.dim), count * 2);
    if (freqsFp32) {
        ConvertOutput(UbView(ub.trig_bf, ub.rows * ub.rope_dim),
                      UbView(ub.trig, ub.rows * ub.rope_dim), trigRows);
        PipeBarrier<PIPE_V>();
    }
    ConvertInput(UbView(ub.trig, ub.rows * ub.rope_dim), UbView(ub.trig_bf, ub.rows * ub.rope_dim),
                 trigRows);
    PipeBarrier<PIPE_V>();
    if (isKey) {
        ub.LayerNorm(count, normEps);
    }
    PipeBarrier<PIPE_V>();
    ub.RoPE(count, isKey);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    CopyUbufToGmAligned(GmView(prepared + rowOffset * ub.dim), UbView(ub.bf, ub.rows * ub.dim),
                        count * ub.dim * sizeof(bfloat16_t));
    // The next tile loads into bf through MTE2, not V.
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
}

__aicore__ inline void indexer_c8_store_tile(
    __gm__ bfloat16_t *rotated, GM_ADDR kCache, GM_ADDR kScaleCache, GM_ADDR q8, GM_ADDR qScale,
    GM_ADDR scaledWeights, uint32_t task, uint32_t keyTiles, uint32_t tokens, uint32_t maxPosition,
    uint32_t capacity, uint32_t kCacheStride, uint32_t kScaleCacheStride, uint32_t blockSize,
    uint32_t heads, uint32_t curr, IndexerC8Buffers &ub)
{
    bool isKey = task < keyTiles;
    uint32_t rowOffset = (uint32_t)(GetSubBlockIdx() * ub.rows);
    // Same task decomposition as indexer_c8_prepare_tile.
    uint32_t token;
    uint32_t first;
    uint32_t count;
    if (isKey) {
        token = task * INDEXER_C8_TILE_ROWS + rowOffset;
        first = token;
        count = token < tokens ? MIN(ub.rows, tokens - token) : 0;
    } else {
        uint32_t qChunks = DIV_ROUND_UP(heads, INDEXER_C8_TILE_ROWS);
        token = (task - keyTiles) / qChunks;
        first = (task - keyTiles) % qChunks * INDEXER_C8_TILE_ROWS + rowOffset;
        count = first < heads ? MIN(ub.rows, heads - first) : 0;
    }
    // Raw UB deref of the query path's position guard: the position row was
    // loaded (MTE2) and fenced to S by prepare_tile's MTE2_S pair, and nothing
    // has rewritten it since (the next prepare_tile for this slot runs after
    // store_tile returns).
    __ubuf__ int64_t *posPtr = ub.position[curr];
    if (count == 0 ||
        (!isKey && (posPtr[0] < 0 || static_cast<uint64_t>(posPtr[0]) >= maxPosition))) {
        return;
    }
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    CopyGmToUbufAligned(UbView(ub.bf, ub.rows * ub.dim), GmView(rotated + rowOffset * ub.dim),
                        count * ub.dim * sizeof(bfloat16_t));
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    ConvertInput(UbView(ub.x, ub.rows * ub.dim), UbView(ub.bf, ub.rows * ub.dim), count * 2);
    PipeBarrier<PIPE_V>();
    ub.Quantize(count);
    if (!isKey) {
        // ConvertInput's Cast runs with isSetMask=false and reads the mask register:
        // keep the raw SetMask(count) window for the conversion below. The three
        // calls after it stay under the same [0, count) window (count <= 64: one
        // repeat, low register) instead of re-running the count-mask dance; the
        // trailing ResetMask restores the full window the next tile's
        // ConvertInput reads.
        SetMask(count);
        ConvertInput(UbView(ub.tmp, ub.rows * ub.dim), UbView(ub.head_weight[curr], ub.rows), 1);
        uint64_t countMask[2] = {((uint64_t)1 << count) - 1, 0};
        Cast<float, half, false>(
            UbView(ub.other, ub.rows * ub.rope_dim), UbView(ub.scale_half, VECTOR_MAX_NUM_OF_FP16),
            RoundMode::CAST_NONE, countMask, (uint8_t)1, UnaryRepeatParams(1, 1, 8, 4));
        PipeBarrier<PIPE_V>();
        Mul<float, false>(UbView(ub.tmp, ub.rows * ub.dim), UbView(ub.tmp, ub.rows * ub.dim),
                          UbView(ub.other, ub.rows * ub.rope_dim), countMask, (uint8_t)1,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();
        Cast<half, float, false>(UbView(ub.scaled_weights, VECTOR_MAX_NUM_OF_FP16),
                                 UbView(ub.tmp, ub.rows * ub.dim), RoundMode::CAST_NONE, countMask,
                                 (uint8_t)1, UnaryRepeatParams(1, 1, 4, 8));
        ResetMask();
    } else {
        // Each scattered 2-byte scale needs a 32-byte-aligned UB source: Brcb
        // scatters on the u16 views of the same slots.
        Brcb(UbView((__ubuf__ uint16_t *)ub.scale_scatter,
                    ub.rows * UB_BUF_ALIGN_SIZE / sizeof(uint16_t)),
             UbView((__ubuf__ uint16_t *)ub.scale_half, VECTOR_MAX_NUM_OF_FP16),
             (uint8_t)DIV_ROUND_UP(count, 8), BrcbRepeatParams(1, 8));
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    if (isKey) {
        __gm__ int8_t *kCacheGm = (__gm__ int8_t *)kCache;
        __gm__ half *kScaleCacheGm = (__gm__ half *)kScaleCache;
        // dest is a flat slot (block * blockSize + offsetInBlock).
        // Raw UB derefs: prepare_tile's MTE2_S pair fenced the position/slot
        // loads; nothing has rewritten the rows since.
        __ubuf__ int32_t *slotPtr = ub.slot[curr];
        __ubuf__ int64_t *posPtr2 = ub.position[curr];
        for (uint32_t r = 0; r < count; ++r) {
            int32_t dest = slotPtr[r];
            if (!indexer_c8_valid(posPtr2[r], dest, maxPosition, capacity)) {
                continue;
            }
            uint32_t block = static_cast<uint32_t>(dest) / blockSize;
            uint32_t offset = static_cast<uint32_t>(dest) % blockSize;
            // align_b8 form: byte-granular pad copy (blockLen in bytes).
            DataCopyPad(GmView(kCacheGm + (uint64_t)block * MAX(kCacheStride, blockSize * ub.dim) +
                               offset * ub.dim),
                        UbView(ub.quant, ub.rows * ub.dim)[r * ub.dim],
                        DataCopyExtParams(1, ub.dim, 0, 0, 0));
            CopyUbufToGmAligned(
                GmView(kScaleCacheGm + (uint64_t)block * MAX(kScaleCacheStride, blockSize) +
                       offset),
                UbView(ub.scale_scatter, ub.rows * UB_BUF_ALIGN_SIZE / sizeof(half))[r * 16],
                sizeof(half));
        }
    } else {
        uint64_t row = (uint64_t)token * heads + first;
        __gm__ int8_t *q8Gm = (__gm__ int8_t *)q8;
        __gm__ half *qScaleGm = (__gm__ half *)qScale;
        __gm__ half *scaledWeightsGm = (__gm__ half *)scaledWeights;
        CopyUbufToGmAligned(GmView(q8Gm + row * ub.dim), UbView(ub.quant, ub.rows * ub.dim),
                            count * ub.dim);
        uint32_t scaleBytes = count * sizeof(half);
        CopyUbufToGmAligned(GmView(qScaleGm + row), UbView(ub.scale_half, VECTOR_MAX_NUM_OF_FP16),
                            scaleBytes);
        CopyUbufToGmAligned(GmView(scaledWeightsGm + row),
                            UbView(ub.scaled_weights, VECTOR_MAX_NUM_OF_FP16), scaleBytes);
    }
    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
}
#endif

__aicore__ inline void indexer_prepare_c8(GM_ADDR kw, GM_ADDR weight, GM_ADDR bias, GM_ADDR freqs,
                                          GM_ADDR positions, GM_ADDR slots, GM_ADDR kCache,
                                          GM_ADDR kScaleCache, GM_ADDR q, GM_ADDR q8,
                                          GM_ADDR qScale, GM_ADDR scaledWeights, GM_ADDR hadamard,
                                          GM_ADDR workspace, uint32_t kCacheStride,
                                          uint32_t kScaleCacheStride, uint32_t blockSize,
                                          uint32_t tokens, uint32_t rowStride, uint32_t heads,
                                          uint32_t maxPosition, uint32_t capacity, bool freqsFp32,
                                          bool isLong, float normEps)
{
    // block_idx/block_num stay raw CCE builtins: this is a MIX_AIC_1_2 kernel and
    // the AscendC block-id API returns a subblock-flattened index on the AIV
    // (get_block_idx() * get_subblockdim() + get_subblockid()) while the AIC sees the
    // raw block id - the two sides disagree, the task/workspace/CrossCore* (ffts)
    // choreography desynchronizes and the cross-core barrier deadlocks. They are only
    // interchangeable when subblockdim == 1 (pure AIV kernels).
    uint32_t keyTiles = DIV_ROUND_UP(tokens, INDEXER_C8_TILE_ROWS);
    uint32_t qChunks = DIV_ROUND_UP(heads, INDEXER_C8_TILE_ROWS);
    uint32_t tasks = keyTiles + (isLong ? tokens * qChunks : 0);
    uint32_t perCore = block_idx < tasks ? DIV_ROUND_UP(tasks - block_idx, block_num) : 0;
    if (perCore == 0) {
        return;
    }
    constexpr uint32_t tileElems = INDEXER_C8_TILE_ROWS * 128;
    __gm__ bfloat16_t *prepared[PINGPONG_BUF_NUM];
    __gm__ bfloat16_t *rotated[PINGPONG_BUF_NUM];
    for (uint32_t i = 0; i < PINGPONG_BUF_NUM; ++i) {
        prepared[i] = (__gm__ bfloat16_t *)workspace + (i * block_num + block_idx) * tileElems;
        rotated[i] = (__gm__ bfloat16_t *)workspace +
                     ((i + PINGPONG_BUF_NUM) * block_num + block_idx) * tileElems;
    }
#if defined(__DAV_C220_CUBE__) || defined(__DAV_C310_CUBE__)
    Matmul<bfloat16_t, float, bfloat16_t> mm;
    mm.Init(INDEXER_C8_TILE_ROWS, 128, 32, false, false, false, false, 0);
    mm.SetFlags();
    for (uint32_t i = 0; i < perCore; ++i) {
        uint32_t curr = i % PINGPONG_BUF_NUM;
        uint32_t task = block_idx + i * block_num;
        uint32_t rows = task < keyTiles
                            ? MIN(INDEXER_C8_TILE_ROWS, tokens - task * INDEXER_C8_TILE_ROWS)
                            : MIN(INDEXER_C8_TILE_ROWS,
                                  heads - (task - keyTiles) % qChunks * INDEXER_C8_TILE_ROWS);
        CrossCoreWaitFlag((uint16_t)(curr + 2));
        mm.TaskTilesInit((GM_ADDR)prepared[curr], hadamard, (GM_ADDR)rotated[curr], nullptr,
                         nullptr, rows, 128, 128);
        mm.RunTileByIdx(0);
        CrossCoreSetFlag<2, PIPE_FIX>((uint16_t)curr);
    }
    mm.WaitFlags();
#elif defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
    SetAtomicNone();
    // The raw mask init stays: the retained CCE-surface consumers below
    // (ConvertInput/ConvertOutput, norm.h reduce_sum, kernel_macro.h SetMask) read the
    // mask-register state.
    set_mask_norm();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);
    IndexerC8Buffers ub;
    ub.Init(weight, bias);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
    // Prime both slots; reuse a slot only after its consumer finishes.
    for (uint32_t i = 0; i < MIN(PINGPONG_BUF_NUM, perCore); ++i) {
        indexer_c8_prepare_tile(kw, freqs, positions, slots, q, prepared[i],
                                block_idx + i * block_num, keyTiles, tokens, rowStride, maxPosition,
                                capacity, freqsFp32, normEps, heads, i, ub);
        CrossCoreSetFlag<2, PIPE_MTE3>((uint16_t)(i + 2));
    }
    for (uint32_t i = 0; i < perCore; ++i) {
        uint32_t curr = i % PINGPONG_BUF_NUM;
        CrossCoreWaitFlag((uint16_t)curr);
        indexer_c8_store_tile(rotated[curr], kCache, kScaleCache, q8, qScale, scaledWeights,
                              block_idx + i * block_num, keyTiles, tokens, maxPosition, capacity,
                              kCacheStride, kScaleCacheStride, blockSize, heads, curr, ub);
        if (i + PINGPONG_BUF_NUM < perCore) {
            indexer_c8_prepare_tile(kw, freqs, positions, slots, q, prepared[curr],
                                    block_idx + (i + PINGPONG_BUF_NUM) * block_num, keyTiles,
                                    tokens, rowStride, maxPosition, capacity, freqsFp32, normEps,
                                    heads, curr, ub);
            CrossCoreSetFlag<2, PIPE_MTE3>((uint16_t)(curr + 2));
        }
    }
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    PipeBarrier<PIPE_ALL>();
#endif
}

#define INDEXER_PREPARE_C8_FUNC_DEFINE(dtype)                                                      \
    extern "C" __global__ __aicore__ void indexer_prepare_c8_##dtype(                              \
        GM_ADDR kw, GM_ADDR weight, GM_ADDR bias, GM_ADDR freqs, GM_ADDR positions, GM_ADDR slots, \
        GM_ADDR k_cache, GM_ADDR k_scale_cache, GM_ADDR q, GM_ADDR q8, GM_ADDR q_scale,            \
        GM_ADDR scaled_weights, GM_ADDR hadamard, GM_ADDR workspace, uint32_t k_cache_stride,      \
        uint32_t k_scale_cache_stride, uint32_t block_size, uint32_t tokens, uint32_t row_stride,  \
        uint32_t heads, uint32_t max_position, uint32_t capacity, bool freqs_fp32, bool is_long,   \
        float norm_eps)                                                                            \
    {                                                                                              \
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);                                         \
        indexer_prepare_c8(kw, weight, bias, freqs, positions, slots, k_cache, k_scale_cache, q,   \
                           q8, q_scale, scaled_weights, hadamard, workspace, k_cache_stride,       \
                           k_scale_cache_stride, block_size, tokens, row_stride, heads,            \
                           max_position, capacity, freqs_fp32, is_long, norm_eps);                 \
    }
