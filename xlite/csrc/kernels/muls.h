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

    // Five 256B-aligned UB segments (in1/in2/calc/out1/out2, each segment length
    // rounded up to 256B); in/out rotate as double buffers across iterations. The
    // segments stay raw __ubuf__ pointers and the GM operands keep their __gm__
    // parameter pointers; views are bound at each use site via UbView/GmView
    // (kernel_macro.h) so the tensor position stays compile-time.
    int actualLen = calcNum * sizeof(Dtype);
    uint64_t len = ROUND_UP(actualLen, VECTOR_MAX_BYTESIZE);
    uint64_t off = 0;
    __ubuf__ Dtype *in1 = reinterpret_cast<__ubuf__ Dtype *>(off);
    off += len;
    __ubuf__ Dtype *in2 = reinterpret_cast<__ubuf__ Dtype *>(off);
    off += len;
    __ubuf__ Dtype *in[2] = {in1, in2};

    uint64_t calcSize;
    if constexpr (std::is_same<Dtype, float>::value) {
        calcSize = len;
    } else {
        calcSize = ROUND_UP(calcNum * sizeof(float), VECTOR_MAX_BYTESIZE);
    }
    __ubuf__ float *calc = reinterpret_cast<__ubuf__ float *>(off);
    off += calcSize;

    __ubuf__ Dtype *out1 = reinterpret_cast<__ubuf__ Dtype *>(off);
    off += len;
    __ubuf__ Dtype *out2 = reinterpret_cast<__ubuf__ Dtype *>(off);
    off += len;
    __ubuf__ Dtype *out[2] = {out1, out2};
    const uint32_t inElems = (uint32_t)(len / sizeof(Dtype));
    const uint32_t calcElems = (uint32_t)(calcSize / sizeof(float));

    if (nextCoreOffset) {
        *nextCoreOffset = (coreOffset + shape0) % block_num;
    }

    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
    int curr = 0;
    int first = (block_idx + block_num - coreOffset) % block_num;
    for (uint32_t process = first; process < shape0; process += uint32_t(block_num)) {
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);
        CopyGmToUbufAligned(UbView(in[curr], inElems),
                            GmView(input + (uint64_t)process * shape1 + calcOffset),
                            (uint32_t)actualLen);

        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        // Level-0 isSetMask=false forms under the entry-pinned full mask:
        // every segment is 256B-rounded (see the layout above), so the
        // ceil(calcNum/64)-repeat envelope stays inside its own segment and
        // covers the count-form lanes.
        const uint32_t calcRep = DIV_ROUND_UP(calcNum, VECTOR_MAX_NUM_OF_FP32);
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        Cast<float, Dtype, false>(UbView(calc, calcElems), UbView(in[curr], inElems),
                                  RoundMode::CAST_NONE, fullMask, (uint8_t)calcRep,
                                  UnaryRepeatParams(1, 1, 8, 4));
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);

        Muls<float, false>(UbView(calc, calcElems), UbView(calc, calcElems), scale, fullMask,
                           (uint8_t)calcRep, UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();

        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0 + curr);
        Cast<Dtype, float, false>(UbView(out[curr], inElems), UbView(calc, calcElems),
                                  RoundMode::CAST_RINT, fullMask, (uint8_t)calcRep,
                                  UnaryRepeatParams(1, 1, 4, 8));
        PipeBarrier<PIPE_V>();

        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

        CopyUbufToGmAligned(GmView(output + (uint64_t)process * shape1 + calcOffset),
                            UbView(out[curr], inElems), (uint32_t)actualLen);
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
