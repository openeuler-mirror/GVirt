/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 */
#include "kernel_macro.h"

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
static __aicore__ inline void SwiGLUFloat(const LocalTensor<float> &gate,
                                          const LocalTensor<float> &up,
                                          const LocalTensor<float> &out, uint32_t count,
                                          float limit)
{
    if (limit > 0.0f) {
        Mins(up, up, limit, count);
        Mins(gate, gate, limit, count);
        PipeBarrier<PIPE_V>();
        Maxs(up, up, -limit, count);
        PipeBarrier<PIPE_V>();
    }
    Muls(out, gate, -1.0f, count);
    PipeBarrier<PIPE_V>();
    Exp(out, out, count);
    PipeBarrier<PIPE_V>();
    Adds(out, out, 1.0f, count);
    PipeBarrier<PIPE_V>();
    Div(out, gate, out, count);
    PipeBarrier<PIPE_V>();
    Mul(out, out, up, count);
    PipeBarrier<PIPE_V>();
}

extern "C" __global__ __aicore__ void dequant_swiglu_quant_bfloat16_t(GM_ADDR x, GM_ADDR inScale,
                                                                      GM_ADDR out, GM_ADDR outScale,
                                                                      GM_ADDR num, uint32_t m,
                                                                      uint32_t dim,
                                                                      float swigluLimit)
{
    if (num != nullptr) {
        GlobalTensor<int32_t> validRows;
        validRows.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(num));
        const int32_t count = validRows.GetValue(0);
        m = MIN(m, static_cast<uint32_t>(MAX(count, 0)));
    }
    const uint32_t rowsPerBlock = DIV_ROUND_UP(m, static_cast<uint32_t>(block_num));
    const uint32_t start = static_cast<uint32_t>(block_idx) * rowsPerBlock;
    if (start >= m) {
        return;
    }
    const uint32_t end = MIN(m, start + rowsPerBlock);
    const uint32_t paddedDim = ROUND_UP(dim, VECTOR_MAX_NUM_OF_FP16);
    const uint32_t rowRepeats = paddedDim / VECTOR_MAX_NUM_OF_FP32;
    // FP16 gate/up, FP32 gate/up/activation and INT8 output. Reuse the FP16
    // region for both BF16 rounding steps and the FP16 QuantDyn intermediary.
    const uint32_t bytesPerRow =
        paddedDim * (2 * sizeof(half) + 3 * sizeof(float) + sizeof(int8_t));
    const uint32_t rows =
        MIN(end - start, MIN((UB_SIZE - BLOCK_SIZE) / (bytesPerRow + sizeof(float)),
                             VECTOR_MAX_REPEAT / rowRepeats));
    const uint32_t tileElements = rows * paddedDim;
    const uint32_t fp32Offset = 2 * tileElements * sizeof(half);
    const uint32_t quantOffset = fp32Offset + 3 * tileElements * sizeof(float);
    LocalTensor<half> staging(TPosition::VECCALC, 0, 2 * tileElements);
    LocalTensor<float> gate(TPosition::VECCALC, fp32Offset, tileElements);
    LocalTensor<float> up(TPosition::VECCALC, fp32Offset + tileElements * sizeof(float),
                          tileElements);
    LocalTensor<float> activation(TPosition::VECCALC, fp32Offset + 2 * tileElements * sizeof(float),
                                  tileElements);
    LocalTensor<int8_t> quant(TPosition::VECCALC, quantOffset, tileElements);
    LocalTensor<float> scale(TPosition::VECCALC, quantOffset + tileElements * sizeof(int8_t), rows);
    const LocalTensor<bfloat16_t> bf16 = staging.ReinterpretCast<bfloat16_t>();

    GlobalTensor<half> input;
    GlobalTensor<float> inputScales;
    GlobalTensor<int8_t> output;
    GlobalTensor<float> outputScales;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x));
    inputScales.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(inScale));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(out));
    outputScales.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(outScale));
    const uint32_t burst = dim * sizeof(half) / BLOCK_SIZE;
    const uint32_t padding = (paddedDim - dim) * sizeof(half) / BLOCK_SIZE;

    SetAtomicNone();
    set_mask_norm();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);
    for (uint32_t base = start; base < end; base += rows) {
        const uint32_t count = MIN(rows, end - base);
        const uint32_t elements = count * paddedDim;
        const uint64_t offset = static_cast<uint64_t>(base) * dim;
        const DataCopyParams copyConfig(count, burst, burst, padding);
        DataCopy(staging, input[2 * offset], copyConfig);
        DataCopy(staging[tileElements], input[2 * offset + dim], copyConfig);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        Cast(gate, staging, RoundMode::CAST_NONE, elements);
        Cast(up, staging[tileElements], RoundMode::CAST_NONE, elements);
        PipeBarrier<PIPE_V>();
        for (uint32_t row = 0; row < count; ++row) {
            const float value = inputScales.GetValue(base + row);
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
            Muls(gate[row * paddedDim], gate[row * paddedDim], value, paddedDim);
            Muls(up[row * paddedDim], up[row * paddedDim], value, paddedDim);
        }
        PipeBarrier<PIPE_V>();

        Cast(bf16, gate, RoundMode::CAST_RINT, elements);
        Cast(bf16[tileElements], up, RoundMode::CAST_RINT, elements);
        PipeBarrier<PIPE_V>();
        Cast(gate, bf16, RoundMode::CAST_NONE, elements);
        Cast(up, bf16[tileElements], RoundMode::CAST_NONE, elements);
        PipeBarrier<PIPE_V>();
        SwiGLUFloat(gate, up, activation, elements, swigluLimit);
        Cast(bf16, activation, RoundMode::CAST_RINT, elements);
        PipeBarrier<PIPE_V>();
        Cast(activation, bf16, RoundMode::CAST_NONE, elements);
        PipeBarrier<PIPE_V>();

        // Reuse the dead gate buffer as absmax scratch and ignore padded lanes.
        Abs(gate, activation, elements);
        PipeBarrier<PIPE_V>();
        for (uint32_t row = 0; row < count; ++row) {
            auto *scratch = reinterpret_cast<__ubuf__ float *>(gate.GetPhyAddr()) + row * paddedDim;
            ReduceMax(scratch, scratch, dim);
        }
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        for (uint32_t row = 0; row < count; ++row) {
            const float absMax = gate.GetValue(row * paddedDim);
            scale.SetValue(row, absMax / 127.0f);
            const float reciprocal = 127.0f / absMax;
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
            const auto values = activation[row * paddedDim];
            Muls(values, values, reciprocal, paddedDim);
        }
        PipeBarrier<PIPE_V>();
        Cast(staging, activation, RoundMode::CAST_ODD, elements);
        PipeBarrier<PIPE_V>();
        Cast(quant, staging, RoundMode::CAST_RINT, elements);

        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        DataCopyPad(outputScales[base], scale,
                    DataCopyExtParams(1, count * sizeof(float), 0, 0, 0));
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(output[offset], quant,
                 DataCopyParams(count, dim / BLOCK_SIZE, (paddedDim - dim) / BLOCK_SIZE, 0));
        // The next batch may reuse all of UB.
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    }
    PipeBarrier<PIPE_ALL>();
}
#endif
