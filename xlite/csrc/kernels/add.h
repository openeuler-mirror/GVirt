/*
 * Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
 */
#pragma once
#include "kernel_operator.h"
#include "kernel_macro.h"

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
// 2D matrix add.
template <typename Dtype>
__aicore__ void add(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t x_numel, uint32_t y_numel)
{
    SetAtomicNone();
    set_mask_norm();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);

    // fp32 repeat envelope: one full 64-lane repeat per op covers any row width;
    // UB segments are padded to it so over-processed tail lanes stay in own slack.
    // t2_out aliases t2_float: the cast-back result doubles as the MTE3 staging window.
    const uint32_t envElems =
        DIV_ROUND_UP(y_numel, VECTOR_MAX_NUM_OF_FP32) * VECTOR_MAX_NUM_OF_FP32;
    const uint32_t envRep = envElems / VECTOR_MAX_NUM_OF_FP32;

    __ubuf__ Dtype *t1_dtype = reinterpret_cast<__ubuf__ Dtype *>((uintptr_t)0);
    __ubuf__ Dtype *t2_dtype =
        reinterpret_cast<__ubuf__ Dtype *>((uintptr_t)(envElems * sizeof(Dtype)));
    __ubuf__ float *t1_float =
        reinterpret_cast<__ubuf__ float *>((uintptr_t)(2 * envElems * sizeof(Dtype)));
    __ubuf__ float *t2_float = reinterpret_cast<__ubuf__ float *>(
        (uintptr_t)(2 * envElems * sizeof(Dtype) + envElems * sizeof(float)));

    uint32_t process_num = x_numel;
    // DataCopy bursts must be 32B multiples; over-copied/envelope tail lanes stay
    // below the store boundary, so GM never sees past the row's last 32B block.
    uint32_t copy_len = ROUND_UP(y_numel * sizeof(Dtype), BLOCK_SIZE) / sizeof(Dtype);

    // Initial flags: allow the first iteration to proceed without waiting
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);  // t2_float is free (initial)
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);  // t1_dtype is free (initial)
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);  // t2_dtype is free (initial)

    for (uint32_t process = block_idx; process < process_num; process += uint32_t(block_num)) {
        // --- MTE2 pipeline: load x from GM to UB ---
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);  // wait for V to release t1_dtype
        DataCopy(UbView(t1_dtype, envElems), GmView((__gm__ Dtype *)x + process * y_numel),
                 copy_len);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);  // notify V: t1_dtype is loaded

        // --- MTE2 pipeline: load y from GM to UB ---
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);  // wait for V to release t2_dtype
        DataCopy(UbView(t2_dtype, envElems), GmView((__gm__ Dtype *)y + process * y_numel),
                 copy_len);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);  // notify V: t2_dtype is loaded

        // --- V pipeline: convert x to float32 ---
        // This overlaps with MTE2 loading y (different pipelines, flag-based sync)
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);  // wait for x to be loaded
        Cast<float, Dtype, false>(UbView(t1_float, envElems), UbView(t1_dtype, envElems),
                                  RoundMode::CAST_NONE, (uint64_t)-1, (uint8_t)envRep,
                                  UnaryRepeatParams(1, 1, 8, 4));
        PipeBarrier<PIPE_V>();  // ensure Cast completes before signaling t1_dtype is free
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);  // notify MTE2: t1_dtype is free for next iter

        // --- V pipeline: convert y to float32 ---
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);  // wait for t2_float to be free from previous store
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);  // wait for y to be loaded
        Cast<float, Dtype, false>(UbView(t2_float, envElems), UbView(t2_dtype, envElems),
                                  RoundMode::CAST_NONE, (uint64_t)-1, (uint8_t)envRep,
                                  UnaryRepeatParams(1, 1, 8, 4));
        PipeBarrier<PIPE_V>();  // ensure Cast completes before signaling t2_dtype is free
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);  // notify MTE2: t2_dtype is free for next iter

        // --- V pipeline: add ---
        Add<float, false>(UbView(t1_float, envElems), UbView(t1_float, envElems),
                          UbView(t2_float, envElems), (uint64_t)-1, (uint8_t)envRep,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();  // ensure Add completes before Cast back

        // --- V pipeline: convert result back to dtype ---
        Cast<Dtype, float, false>(UbView(reinterpret_cast<__ubuf__ Dtype *>(t2_float), envElems),
                                  UbView(t1_float, envElems), RoundMode::CAST_RINT, (uint64_t)-1,
                                  (uint8_t)envRep, UnaryRepeatParams(1, 1, 4, 8));
        PipeBarrier<PIPE_V>();  // ensure Cast completes before MTE3 stores

        // --- MTE3 pipeline: store z from UB to GM ---
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);   // notify MTE3: t2_out is ready
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);  // MTE3 waits for V
        DataCopy(GmView((__gm__ Dtype *)z + process * y_numel),
                 UbView(reinterpret_cast<__ubuf__ Dtype *>(t2_float), envElems), copy_len);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);  // notify V: t2_out is free for next iter
    }

    // Cleanup: ensure all pipelines have completed before kernel exit
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    PipeBarrier<PIPE_ALL>();
}

#define ADD_FUNC_DEFINE(dtype)                                                            \
    extern "C" __global__ __aicore__ void add_##dtype(GM_ADDR x, GM_ADDR y, GM_ADDR z,    \
                                                      uint32_t x_numel, uint32_t y_numel) \
    {                                                                                     \
        add<dtype>(x, y, z, x_numel, y_numel);                                            \
    }
#else
#define ADD_FUNC_DEFINE(dtype)                                                            \
    extern "C" __global__ __aicore__ void add_##dtype(GM_ADDR x, GM_ADDR y, GM_ADDR z,    \
                                                      uint32_t x_numel, uint32_t y_numel) \
    {                                                                                     \
    }
#endif
