/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 */
#pragma once
#include "kernel_operator.h"
#include "kernel_macro.h"
#include "kernel_param.h"

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
template <typename Dtype>
__aicore__ void muls(__gm__ Dtype *input, float scale, __gm__ Dtype *output, uint32_t shape0,
                     uint32_t shape1, uint32_t calcOffset, uint32_t calcNum, int coreOffset = 0,
                     int *nextCoreOffset = nullptr)
{
    SetAtomicNone();
    set_mask_norm();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);

    // Task packing: eligible regions batch rows into 2D-burst chunks (one strided
    // burst per chunk amortizes per-row scalar protocol); else 1 row per task.
    const bool chunked = MULS_CHUNK_ELIGIBLE(shape1, calcOffset, calcNum, sizeof(Dtype));
    const uint32_t rowsPerChunk = chunked ? MULS_ROWS_PER_CHUNK(calcNum) : 1;
    const uint64_t chunks = DIV_ROUND_UP(shape0, rowsPerChunk);

    // Phase passed down the kernel chain tracks the task walk (chunks, not rows).
    if (nextCoreOffset) {
        *nextCoreOffset = (int)((coreOffset + chunks) % block_num);
    }

    // Five 256B-aligned UB segments (in1/in2/calc/out1/out2) sized by the chunk
    // envelope — tail chunks and the rowsPerChunk==1 fallback only shrink it;
    // in/out rotate as double buffers. Views bind at use sites (compile-time pos).
    const uint32_t chunkElems = rowsPerChunk * calcNum;
    int actualLen = chunkElems * (int)sizeof(Dtype);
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
        calcSize = ROUND_UP(chunkElems * sizeof(float), VECTOR_MAX_BYTESIZE);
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

    // 2D-burst strides: GM gap (shape1 - calcNum), UB rows packed; fields are
    // 32B blocks counting the gap after each block.
    const uint16_t blockLen = (uint16_t)(calcNum * sizeof(Dtype) / BLOCK_SIZE);
    const uint16_t rowGap = (uint16_t)((shape1 - calcNum) * sizeof(Dtype) / BLOCK_SIZE);

    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
    int curr = 0;
    // Core task phase from the previous kernel in the chain (no-op at coreOffset=0).
    const uint64_t first = (uint64_t)((block_idx + block_num - coreOffset) % block_num);
    for (uint64_t chunk = first; chunk < chunks; chunk += block_num) {
        const uint64_t baseRow = chunk * rowsPerChunk;
        const uint32_t rows = (uint32_t)MIN(rowsPerChunk, shape0 - baseRow);
        const uint32_t elems = rows * calcNum;
        __gm__ Dtype *gmBase = input + baseRow * shape1 + calcOffset;

        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);
        if (chunked) {
            DataCopy(UbView(in[curr], inElems), GmView(gmBase),
                     DataCopyParams(rows, blockLen, rowGap, 0));
        } else {
            CopyGmToUbufAligned(UbView(in[curr], inElems), GmView(gmBase), (uint32_t)actualLen);
        }

        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        // Level-0 forms under the entry-pinned full mask: the repeat envelope
        // stays inside its 256B-rounded segment; the exact 2D-burst writeback
        // never stores tail lanes past elems.
        const uint32_t calcRep = DIV_ROUND_UP(elems, VECTOR_MAX_NUM_OF_FP32);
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
        if (chunked) {
            DataCopy(GmView(output + baseRow * shape1 + calcOffset), UbView(out[curr], inElems),
                     DataCopyParams(rows, blockLen, 0, rowGap));
        } else {
            CopyUbufToGmAligned(GmView(output + baseRow * shape1 + calcOffset),
                                UbView(out[curr], inElems), (uint32_t)actualLen);
        }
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
