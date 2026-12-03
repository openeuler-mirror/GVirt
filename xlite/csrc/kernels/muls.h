/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 */
#pragma once
#include "kernel_operator.h"
#include "kernel_macro.h"

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
template <typename Dtype>
__aicore__ void muls(__gm__ Dtype *input, float scale, __gm__ Dtype *output, uint32_t shape0,
                     uint32_t shape1, uint32_t calcOffset, uint32_t calcNum, int coreOffset = 0,
                     int *nextCoreOffset = nullptr)
{
    SetAtomicNone();
    set_mask_norm();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);

    GlobalTensor<Dtype> inputGm;
    GlobalTensor<Dtype> outputGm;
    inputGm.SetGlobalBuffer(input);
    outputGm.SetGlobalBuffer(output);

    // Five 256B-aligned UB segments (in1/in2/calc/out1/out2, each segment length
    // rounded up to 256B); in/out rotate as double buffers across iterations.
    int actualLen = calcNum * sizeof(Dtype);
    uint64_t len = ROUND_UP(actualLen, VECTOR_MAX_BYTESIZE);
    uint64_t off = 0;
    LocalTensor<Dtype> in1(TPosition::VECCALC, (uint32_t)off, (uint32_t)(len / sizeof(Dtype)));
    off += len;
    LocalTensor<Dtype> in2(TPosition::VECCALC, (uint32_t)off, (uint32_t)(len / sizeof(Dtype)));
    off += len;
    LocalTensor<Dtype> in[2] = {in1, in2};

    uint64_t calcSize;
    if constexpr (std::is_same<Dtype, float>::value) {
        calcSize = len;
    } else {
        calcSize = ROUND_UP(calcNum * sizeof(float), VECTOR_MAX_BYTESIZE);
    }
    LocalTensor<float> calc(TPosition::VECCALC, (uint32_t)off,
                            (uint32_t)(calcSize / sizeof(float)));
    off += calcSize;

    LocalTensor<Dtype> out1(TPosition::VECCALC, (uint32_t)off, (uint32_t)(len / sizeof(Dtype)));
    off += len;
    LocalTensor<Dtype> out2(TPosition::VECCALC, (uint32_t)off, (uint32_t)(len / sizeof(Dtype)));
    off += len;
    LocalTensor<Dtype> out[2] = {out1, out2};

    if (nextCoreOffset) {
        *nextCoreOffset = (coreOffset + shape0) % GetBlockNum();
    }

    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
    int curr = 0;
    int first = (GetBlockIdx() + GetBlockNum() - coreOffset) % GetBlockNum();
    for (uint32_t process = first; process < shape0; process += uint32_t(GetBlockNum())) {
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);
        CopyGmToUbufAligned(in[curr], inputGm[process * shape1 + calcOffset], (uint32_t)actualLen);

        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        // Level-0 isSetMask=false forms under the entry-pinned full mask:
        // every segment is 256B-rounded (see the layout above), so the
        // ceil(calcNum/64)-repeat envelope stays inside its own segment and
        // covers the count-form lanes.
        const uint32_t calcRep = DIV_ROUND_UP(calcNum, VECTOR_MAX_NUM_OF_FP32);
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        Cast<float, Dtype, false>(calc, in[curr], RoundMode::CAST_NONE, fullMask, (uint8_t)calcRep,
                                  UnaryRepeatParams(1, 1, 8, 4));
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);

        Muls<float, false>(calc, calc, scale, fullMask, (uint8_t)calcRep,
                           UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();

        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0 + curr);
        Cast<Dtype, float, false>(out[curr], calc, RoundMode::CAST_RINT, fullMask, (uint8_t)calcRep,
                                  UnaryRepeatParams(1, 1, 4, 8));
        PipeBarrier<PIPE_V>();

        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

        CopyUbufToGmAligned(outputGm[process * shape1 + calcOffset], out[curr],
                            (uint32_t)actualLen);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0 + curr);
        curr = 1 - curr;
    }
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
}

#define MULS_FUNC_DEFINE(dtype)                                                                    \
    extern "C" __global__ __aicore__ void muls_##dtype(GM_ADDR input, float scale, GM_ADDR output, \
                                                       uint32_t shape0, uint32_t shape1,           \
                                                       uint32_t calcOffset, uint32_t calcLen)      \
    {                                                                                              \
        muls((__gm__ dtype *)input, scale, (__gm__ dtype *)output, shape0, shape1, calcOffset,     \
             calcLen);                                                                             \
    }
#else
#define MULS_FUNC_DEFINE(dtype)                                                                    \
    extern "C" __global__ __aicore__ void muls_##dtype(GM_ADDR input, float scale, GM_ADDR output, \
                                                       uint32_t shape0, uint32_t shape1,           \
                                                       uint32_t calcOffset, uint32_t calcLen)      \
    {                                                                                              \
    }
#endif
