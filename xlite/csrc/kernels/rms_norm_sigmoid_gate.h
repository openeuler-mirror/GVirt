/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 */
#pragma once
#include "kernel_operator.h"
#include "kernel_macro.h"

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
template <typename Dtype, uint32_t HeadDim>
__aicore__ void rms_norm_sigmoid_gate(GM_ADDR input, GM_ADDR gate, GM_ADDR weight, GM_ADDR output,
                                      uint64_t rows, float eps)
{
    SetAtomicNone();
    SetMaskNorm();
    SetVectorMask<uint8_t>((uint64_t)-1, (uint64_t)-1);

    // A row is one (token, head), so tiles may cross token boundaries without
    // introducing any dependency between heads. Keep all norm/gate math in FP32.
    static_assert(HeadDim <= RMS_NORM_SIGMOID_GATE_MAX_HEAD_DIM, "unsupported head dimension");
    constexpr uint32_t tileRows = MIN(RMS_NORM_SIGMOID_GATE_TILE_ROWS, 4096 / HeadDim);
    constexpr uint32_t elements = tileRows * HeadDim;
    constexpr uint32_t dtypeBytes = elements * sizeof(Dtype);
    constexpr uint32_t floatBytes = elements * sizeof(float);
    constexpr uint32_t phase = UB_BANK_CONFLICT_OFFSET;
    constexpr uint32_t xOffset = 6 * dtypeBytes;
    constexpr uint32_t gOffset = xOffset + floatBytes + phase;
    constexpr uint32_t tmpOffset = gOffset + floatBytes + phase;
    constexpr uint32_t weightOffset = tmpOffset + floatBytes;
    constexpr uint32_t statsOffset = weightOffset + HeadDim * sizeof(float);
    constexpr uint32_t broadcastOffset = statsOffset + VECTOR_REPEAT_BYTESIZE;
    constexpr uint32_t weightInOffset = broadcastOffset + tileRows * BLOCK_SIZE;
    static_assert(weightInOffset + HeadDim * sizeof(Dtype) <= UB_SIZE,
                  "rms norm sigmoid gate exceeds UB capacity");

    LocalTensor<Dtype> xIn[2] = {LocalTensor<Dtype>(TPosition::VECCALC, 0, elements),
                                 LocalTensor<Dtype>(TPosition::VECCALC, 3 * dtypeBytes, elements)};
    LocalTensor<Dtype> gIn[2] = {LocalTensor<Dtype>(TPosition::VECCALC, dtypeBytes, elements),
                                 LocalTensor<Dtype>(TPosition::VECCALC, 4 * dtypeBytes, elements)};
    LocalTensor<Dtype> out[2] = {LocalTensor<Dtype>(TPosition::VECCALC, 2 * dtypeBytes, elements),
                                 LocalTensor<Dtype>(TPosition::VECCALC, 5 * dtypeBytes, elements)};
    LocalTensor<float> x(TPosition::VECCALC, xOffset, elements);
    LocalTensor<float> g(TPosition::VECCALC, gOffset, elements);
    LocalTensor<float> tmp(TPosition::VECCALC, tmpOffset, elements);
    LocalTensor<float> w(TPosition::VECCALC, weightOffset, HeadDim);
    LocalTensor<float> stats(TPosition::VECCALC, statsOffset, VECTOR_MAX_NUM_OF_FP32);
    LocalTensor<float> broadcast(TPosition::VECCALC, broadcastOffset, tileRows * 8);
    LocalTensor<Dtype> wIn(TPosition::VECCALC, weightInOffset, HeadDim);
    GlobalTensor<Dtype> xGm, gGm, wGm, yGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ Dtype *>(input));
    gGm.SetGlobalBuffer(reinterpret_cast<__gm__ Dtype *>(gate));
    wGm.SetGlobalBuffer(reinterpret_cast<__gm__ Dtype *>(weight));
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ Dtype *>(output));

    DataCopy(wIn, wGm, HeadDim);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Cast(w, wIn, RoundMode::CAST_NONE, HeadDim);
    Duplicate(stats, 0.0f, VECTOR_MAX_NUM_OF_FP32);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);

    // Small decode batches need more programs; long prefill batches use full
    // tiles to amortize DMA and vector instruction setup over multiple heads.
    uint32_t rowsPerTile = tileRows;
    if (rows <= 256) {
        rowsPerTile = 1;
    } else if (rows <= 768) {
        rowsPerTile = 8;
    }
    uint32_t slot = 0;
    uint64_t fullMask[2] = {0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL};
    constexpr uint8_t rowStride = HeadDim / 8;
    for (uint64_t first = uint64_t(block_idx) * rowsPerTile; first < rows;
         first += uint64_t(block_num) * rowsPerTile) {
        const uint32_t countRows = static_cast<uint32_t>(MIN(rows - first, rowsPerTile));
        const uint32_t count = countRows * HeadDim;
        const uint64_t offset = first * HeadDim;
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0 + slot);
        DataCopy(xIn[slot], xGm[offset], count);
        DataCopy(gIn[slot], gGm[offset], count);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Cast(x, xIn[slot], RoundMode::CAST_NONE, count);
        Cast(g, gIn[slot], RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + slot);

        Mul(tmp, x, x, count);
        PipeBarrier<PIPE_V>();
        // Fold each head into 64 lanes, then reduce all tile rows in one
        // instruction. Brcb broadcasts each row's denominator without a
        // vector-to-scalar round trip or a loop of scalar GetValue calls.
        for (uint32_t col = 64; col < HeadDim; col += 64) {
            Add(tmp, tmp, tmp[col], fullMask, countRows,
                BinaryRepeatParams(1, 1, 1, rowStride, rowStride, rowStride));
            PipeBarrier<PIPE_V>();
        }
        WholeReduceSum(stats, tmp, fullMask, countRows, 1, 1, rowStride);
        PipeBarrier<PIPE_V>();
        Muls(stats, stats, 1.0f / HeadDim, VECTOR_MAX_NUM_OF_FP32);
        PipeBarrier<PIPE_V>();
        Adds(stats, stats, eps, VECTOR_MAX_NUM_OF_FP32);
        PipeBarrier<PIPE_V>();
        Sqrt(stats, stats, VECTOR_MAX_NUM_OF_FP32);
        PipeBarrier<PIPE_V>();
        Brcb(broadcast, stats, static_cast<uint8_t>(DIV_ROUND_UP(countRows, 8)),
             BrcbRepeatParams(1, 8));
        PipeBarrier<PIPE_V>();
        for (uint32_t col = 0; col < HeadDim; col += 64) {
            Div(x[col], x[col], broadcast, fullMask, countRows,
                BinaryRepeatParams(1, 1, 0, rowStride, rowStride, 1));
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t col = 0; col < HeadDim; col += 64) {
            Mul(x[col], x[col], w[col], fullMask, countRows,
                BinaryRepeatParams(1, 1, 1, rowStride, rowStride, 0));
        }
        PipeBarrier<PIPE_V>();
        Muls(g, g, -1.0f, count);
        PipeBarrier<PIPE_V>();
        Exp(g, g, count);
        PipeBarrier<PIPE_V>();
        Adds(g, g, 1.0f, count);
        Duplicate(tmp, 1.0f, count);
        PipeBarrier<PIPE_V>();
        Div(g, tmp, g, count);
        PipeBarrier<PIPE_V>();
        Mul(x, x, g, count);
        PipeBarrier<PIPE_V>();

        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0 + slot);
        Cast(out[slot], x, RoundMode::CAST_RINT, count);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(yGm[offset], out[slot], count);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0 + slot);
        slot = 1 - slot;
    }
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
}

#define RMS_NORM_SIGMOID_GATE_FUNC_DEFINE(dtype)                                       \
    extern "C" __global__ __aicore__ void rms_norm_sigmoid_gate_##dtype(               \
        GM_ADDR input, GM_ADDR gate, GM_ADDR weight, GM_ADDR output, uint64_t rows,    \
        uint32_t headDim, float eps)                                                   \
    {                                                                                  \
        if (headDim == 64) {                                                           \
            rms_norm_sigmoid_gate<dtype, 64>(input, gate, weight, output, rows, eps);  \
        } else if (headDim == 128) {                                                   \
            rms_norm_sigmoid_gate<dtype, 128>(input, gate, weight, output, rows, eps); \
        } else if (headDim == 256) {                                                   \
            rms_norm_sigmoid_gate<dtype, 256>(input, gate, weight, output, rows, eps); \
        }                                                                              \
    }
#else
#define RMS_NORM_SIGMOID_GATE_FUNC_DEFINE(dtype)                                    \
    extern "C" __global__ __aicore__ void rms_norm_sigmoid_gate_##dtype(            \
        GM_ADDR input, GM_ADDR gate, GM_ADDR weight, GM_ADDR output, uint64_t rows, \
        uint32_t headDim, float eps)                                                \
    {                                                                               \
    }
#endif
