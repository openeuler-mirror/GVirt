/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 */
#pragma once
#include "kernel_operator.h"
#include "kernel_macro.h"
#include "kernel_param.h"

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)

// C8 query quantizer for the V4 indexer path: quantize the rope'd (but NOT
// rotate_activation'd) BF16 indexer Q rows into the dense int8 q8 buffer that
// indexer_topk's C8 reader consumes, fusing the per-row de-scale with the
// per-(token, head) projection weight into fp16 scaledWeights. Row r is
// (token, head) = (r / heads, r % heads); all four buffers use that flat row
// order, so no slot mapping is needed. Per row (rotate NOT applied; chain
// identical to indexer_prepare_c8 / quant_cache_c8; zero row -> zeros):
//   q8_row           = round_nearest(q_row * 127/absmax)
//   scaledWeights[r] = fp16(headWeight[r] * absmax * rotateScale / 127)
// rotateScale (the rotate_activation factor, 1/sqrt(head_dim) for V4) is
// uniform per row, so it changes no int8 value and folds into the de-scale
// instead: the caller ropes with doRotate=false and skips the nope Muls;
// topk scores differ from the float path only by a per-query constant.

template <typename dtype>
__aicore__ inline void quant_q_c8(GM_ADDR q, GM_ADDR headWeight, GM_ADDR q8, GM_ADDR scaledWeights,
                                  uint32_t rows, uint32_t dim, float rotateScale)
{
    SetAtomicNone();
    // The mask pair is required: ConvertInput (isSetMask=false) and the
    // ReduceMax tree helper issue bare vconv/vcmax that read the caller's
    // global mask state; the other vector ops are Level-0 isSetMask=false
    // calls reading the same register. Without these two lines the first
    // ConvertInput would inherit an undefined mask.
    set_mask_norm();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);
    uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};

    uint32_t calcRepeat = dim / VECTOR_MAX_NUM_OF_FP32;
    uint32_t quantRepeat = DIV_ROUND_UP(dim, VECTOR_MAX_NUM_OF_FP16);
    float descale = rotateScale / float(127);

    // UB layout: byte offsets from 0, each segment advanced by its
    // VECTOR_MAX_BYTESIZE-rounded size. The ping-pong slots are raw __ubuf__
    // pointer arrays (a runtime-indexed LocalTensor array washes the tensor
    // position) rebound at each use site via UbView (kernel_macro.h); the
    // single segments bind constant positions through the (TPosition, addr,
    // size) ctor.
    uintptr_t off = 0;
    __ubuf__ dtype *qRowUb[2];
    qRowUb[0] = reinterpret_cast<__ubuf__ dtype *>(off);
    off += ROUND_UP(dim * sizeof(dtype), VECTOR_MAX_BYTESIZE);
    qRowUb[1] = reinterpret_cast<__ubuf__ dtype *>(off);
    off += ROUND_UP(dim * sizeof(dtype), VECTOR_MAX_BYTESIZE);
    __ubuf__ dtype *headWeightHalfUb[2];
    headWeightHalfUb[0] = reinterpret_cast<__ubuf__ dtype *>(off);
    off += VECTOR_MAX_BYTESIZE;
    headWeightHalfUb[1] = reinterpret_cast<__ubuf__ dtype *>(off);
    off += VECTOR_MAX_BYTESIZE;
    uintptr_t qRowF32Off = off;
    off += ROUND_UP(dim * sizeof(float), VECTOR_MAX_BYTESIZE);
    uintptr_t absValuesOff = off;
    off += ROUND_UP(dim * sizeof(float), VECTOR_MAX_BYTESIZE);
    uintptr_t roundedOff = off;
    off += ROUND_UP(dim * sizeof(int32_t), VECTOR_MAX_BYTESIZE);
    uintptr_t halfValuesOff = off;
    off += ROUND_UP(dim * sizeof(half), VECTOR_MAX_BYTESIZE);
    __ubuf__ int8_t *quantUb[2];
    quantUb[0] = reinterpret_cast<__ubuf__ int8_t *>(off);
    off += ROUND_UP(dim, VECTOR_MAX_BYTESIZE);
    quantUb[1] = reinterpret_cast<__ubuf__ int8_t *>(off);
    off += ROUND_UP(dim, VECTOR_MAX_BYTESIZE);
    uintptr_t headWeightF32Off = off;
    off += VECTOR_MAX_BYTESIZE;
    uintptr_t scaleF32Off = off;
    off += VECTOR_MAX_BYTESIZE;
    uintptr_t scaledWeightsF32Off = off;
    off += VECTOR_MAX_BYTESIZE;
    __ubuf__ half *scaledWeightsF16Ub[2];
    scaledWeightsF16Ub[0] = reinterpret_cast<__ubuf__ half *>(off);
    off += VECTOR_MAX_BYTESIZE;
    scaledWeightsF16Ub[1] = reinterpret_cast<__ubuf__ half *>(off);
    off += VECTOR_MAX_BYTESIZE;
    assert(off <= UB_SIZE);

    // Segment capacities = slot bytes / sizeof(T) (dim-sized slots count the
    // ROUND_UP-ed bytes).
    uint32_t dimDtypeSlots =
        (uint32_t)(ROUND_UP(dim * sizeof(dtype), VECTOR_MAX_BYTESIZE) / sizeof(dtype));
    uint32_t dimF32Slots =
        (uint32_t)(ROUND_UP(dim * sizeof(float), VECTOR_MAX_BYTESIZE) / sizeof(float));
    uint32_t dimS32Slots =
        (uint32_t)(ROUND_UP(dim * sizeof(int32_t), VECTOR_MAX_BYTESIZE) / sizeof(int32_t));
    uint32_t dimHalfSlots =
        (uint32_t)(ROUND_UP(dim * sizeof(half), VECTOR_MAX_BYTESIZE) / sizeof(half));
    uint32_t dimS8Slots = (uint32_t)ROUND_UP(dim, VECTOR_MAX_BYTESIZE);
    uint32_t stageDtypeSlots = VECTOR_MAX_BYTESIZE / sizeof(dtype);
    uint32_t stageF32Slots = VECTOR_MAX_BYTESIZE / sizeof(float);
    uint32_t stageHalfSlots = VECTOR_MAX_BYTESIZE / sizeof(half);
    LocalTensor<float> qRowF32Ub(TPosition::VECCALC, (uint32_t)qRowF32Off, dimF32Slots);
    LocalTensor<float> absValuesUb(TPosition::VECCALC, (uint32_t)absValuesOff, dimF32Slots);
    LocalTensor<int32_t> roundedUb(TPosition::VECCALC, (uint32_t)roundedOff, dimS32Slots);
    LocalTensor<half> halfValuesUb(TPosition::VECCALC, (uint32_t)halfValuesOff, dimHalfSlots);
    LocalTensor<float> headWeightF32Ub(TPosition::VECCALC, (uint32_t)headWeightF32Off,
                                       stageF32Slots);
    LocalTensor<float> scaleF32Ub(TPosition::VECCALC, (uint32_t)scaleF32Off, stageF32Slots);
    LocalTensor<float> scaledWeightsF32Ub(TPosition::VECCALC, (uint32_t)scaledWeightsF32Off,
                                          stageF32Slots);

    GlobalTensor<dtype> qGm;
    GlobalTensor<dtype> headWeightGm;
    GlobalTensor<int8_t> q8Gm;
    GlobalTensor<half> scaledWeightsGm;
    qGm.SetGlobalBuffer(reinterpret_cast<__gm__ dtype *>(q));
    headWeightGm.SetGlobalBuffer(reinterpret_cast<__gm__ dtype *>(headWeight));
    q8Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(q8));
    scaledWeightsGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(scaledWeights));

    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
    uint32_t curr = 0;
    for (uint32_t row = (uint32_t)block_idx; row < rows; row += (uint32_t)block_num) {
        // row + headWeight GM -> UB (slot curr returned two rows back)
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);
        CopyGmToUbufAligned(UbView(qRowUb[curr], dimDtypeSlots), qGm[(uint64_t)row * dim],
                            dim * sizeof(dtype));
        CopyGmToUbufAligned(UbView(headWeightHalfUb[curr], stageDtypeSlots), headWeightGm[row],
                            sizeof(dtype));
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        ConvertInput(qRowF32Ub, UbView(qRowUb[curr], dimDtypeSlots), calcRepeat);
        ConvertInput(headWeightF32Ub, UbView(headWeightHalfUb[curr], stageDtypeSlots), 1);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);  // load slot free two rows ahead

        // absmax of the un-rotated row. dim % 64 == 0 (host-checked) keeps the
        // count an exact repeat envelope; isSetMask=false reads the
        // entry-pinned full mask.
        Abs<float, false>(absValuesUb, qRowF32Ub, fullMask, (uint8_t)calcRepeat,
                          UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        ReduceMax(reinterpret_cast<__ubuf__ float *>(absValuesUb.GetPhyAddr()),
                  reinterpret_cast<__ubuf__ float *>(absValuesUb.GetPhyAddr()), dim);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        // Raw UB deref: the V_S pair above orders the ReduceMax result.
        float absmax = *(reinterpret_cast<__ubuf__ float *>(absValuesUb.GetPhyAddr()));
        // zero row -> factor 0: int8 zeros, scaledWeights 0
        float factor = absmax != 0.0f ? float(127) / absmax : 0.0f;
        // round_nearest via the int32r round-trip (see indexer_prepare_c8)
        Muls<float, false>(scaleF32Ub, absValuesUb, descale, fullMask, (uint8_t)1,
                           UnaryRepeatParams(1, 1, 8, 8));
        Muls<float, false>(qRowF32Ub, qRowF32Ub, factor, fullMask, (uint8_t)calcRepeat,
                           UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        Mul<float, false>(scaledWeightsF32Ub, scaleF32Ub, headWeightF32Ub, fullMask, (uint8_t)1,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        Cast<int32_t, float, false>(roundedUb, qRowF32Ub, RoundMode::CAST_RINT, fullMask,
                                    (uint8_t)calcRepeat, UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        Cast<float, int32_t, false>(qRowF32Ub, roundedUb, RoundMode::CAST_NONE, fullMask,
                                    (uint8_t)calcRepeat, UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        ConvertOutput(halfValuesUb, qRowF32Ub, calcRepeat);
        PipeBarrier<PIPE_V>();

        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0 + curr);
        ConvertOutput(UbView(scaledWeightsF16Ub[curr], stageHalfSlots), scaledWeightsF32Ub, 1);
        // Envelope quantRepeat * 128: tail lanes in [dim, ROUND_UP(dim, 128))
        // read halfValues residue and write quant residue but never leave UB
        // (the store writes only dim bytes).
        Cast<int8_t, half, false>(UbView(quantUb[curr], dimS8Slots), halfValuesUb,
                                  RoundMode::CAST_NONE, fullMask, (uint8_t)quantRepeat,
                                  UnaryRepeatParams(1, 1, 4, 8));
        PipeBarrier<PIPE_V>();

        // dense stores: the q8 row is 32B-aligned (dim % 64 == 0); the fp16
        // scaledWeights at row goes through the helper's b16 path.
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        CopyUbufToGmAligned(q8Gm[(uint64_t)row * dim], UbView(quantUb[curr], dimS8Slots),
                            dim * sizeof(int8_t));
        CopyUbufToGmAligned(scaledWeightsGm[row], UbView(scaledWeightsF16Ub[curr], stageHalfSlots),
                            sizeof(half));
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0 + curr);  // store slots free two rows ahead

        curr = 1 - curr;
    }
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    PipeBarrier<PIPE_ALL>();
}

#define QUANT_Q_C8_FUNC_DEFINE(dtype)                                                    \
    extern "C" __global__ __aicore__ void quant_q_c8_##dtype(                            \
        GM_ADDR q, GM_ADDR headWeight, GM_ADDR q8, GM_ADDR scaledWeights, uint32_t rows, \
        uint32_t dim, float rotateScale)                                                 \
    {                                                                                    \
        quant_q_c8<dtype>(q, headWeight, q8, scaledWeights, rows, dim, rotateScale);     \
    }
#else
#define QUANT_Q_C8_FUNC_DEFINE(dtype)                                                    \
    extern "C" __global__ __aicore__ void quant_q_c8_##dtype(                            \
        GM_ADDR q, GM_ADDR headWeight, GM_ADDR q8, GM_ADDR scaledWeights, uint32_t rows, \
        uint32_t dim, float rotateScale)                                                 \
    {                                                                                    \
    }
#endif
