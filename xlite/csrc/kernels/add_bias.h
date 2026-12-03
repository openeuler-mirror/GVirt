/*
 * Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
 */
#pragma once
#include "kernel_operator.h"
#include "kernel_macro.h"

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;  // tensor num for each queue

template <typename T>
class KernelAddBias
{
public:
    __aicore__ inline KernelAddBias()
    {
    }
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t xNumelIn,
                                uint32_t yNumelIn)
    {
        xGm.SetGlobalBuffer((__gm__ T *)x);
        yGm.SetGlobalBuffer((__gm__ T *)y);
        zGm.SetGlobalBuffer((__gm__ T *)z);
        yNumel = yNumelIn;
        rowNum = xNumelIn / yNumelIn;
        pipe.InitBuffer(queInX, BUFFER_NUM, yNumel * sizeof(T));
        pipe.InitBuffer(queOutZ, BUFFER_NUM, yNumel * sizeof(T));
        pipe.InitBuffer(yBuf, yNumel * sizeof(T));
        if constexpr (!std::is_same<T, float>::value) {
            pipe.InitBuffer(yFp32Buf, yNumel * sizeof(float));
            pipe.InitBuffer(xFp32Buf, yNumel * sizeof(float));
            pipe.InitBuffer(zFp32Buf, yNumel * sizeof(float));
        }
    }
    __aicore__ inline void Process()
    {
        // Pin norm mode + full mask: the Level-0 isSetMask=false forms in
        // Compute() read this window instead of re-emitting mask state per
        // call; the one-time count-form Cast below restores it after its
        // dance. This header compiles on the AIC channel too, so the vector
        // intrinsic goes through the same ASCEND_IS_NOT_AIC guard CANN's own
        // impls use.
        set_mask_norm();
        if ASCEND_IS_NOT_AIC {
            set_vector_mask((uint64_t)-1, (uint64_t)-1);
        }
        LocalTensor<float> yFp32Local;
        LocalTensor<T> yLocal = yBuf.Get<T>();
        DataCopy(yLocal, yGm, ROUND_UP(yNumel * sizeof(T), BLOCK_SIZE) / sizeof(T));
        PipeBarrier<PIPE_ALL>();
        if constexpr (!std::is_same<T, float>::value) {
            yFp32Local = yFp32Buf.Get<float>();
            Cast(yFp32Local, yLocal, RoundMode::CAST_NONE, yNumel);
            PipeBarrier<PIPE_V>();
        } else {
            yFp32Local = yLocal;
        }

        for (uint32_t loop = GetBlockIdx(); loop < rowNum; loop += GetBlockNum()) {
            CopyIn(loop);
            Compute(loop, yFp32Local);
            CopyOut(loop);
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t loop)
    {
        LocalTensor<T> xLocal = queInX.AllocTensor<T>();
        DataCopy(xLocal, xGm[loop * yNumel], ROUND_UP(yNumel * sizeof(T), BLOCK_SIZE) / sizeof(T));
        queInX.EnQue(xLocal);
    }

    __aicore__ inline void Compute(uint32_t loop, LocalTensor<float> yFp32Local)
    {
        LocalTensor<T> xLocal = queInX.DeQue<T>();
        LocalTensor<T> zLocal = queOutZ.AllocTensor<T>();

        // Level-0 isSetMask=false forms under the pinned full mask: yNumel splits
        // into full 64-lane repeats plus an optional sub-64 tail. The full part
        // chunks at VECTOR_MAX_REPEAT (repeatTimes is a uint8_t instruction
        // field, so a single call would silently truncate for yNumel >
        // 255 * 64); the tail keeps the count form (exact tail lanes; its dance
        // restores the full mask), so no lane is written past yNumel into the
        // neighboring queue slots even when yNumel is not 64-aligned.
        const uint32_t fullRep = yNumel / VECTOR_MAX_NUM_OF_FP32;
        const uint32_t tail = yNumel % VECTOR_MAX_NUM_OF_FP32;
        const uint32_t tailOff = fullRep * VECTOR_MAX_NUM_OF_FP32;
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        if constexpr (std::is_same<T, float>::value) {
            for (uint32_t done = 0, remain = fullRep; remain > 0;) {
                uint32_t rep = remain > VECTOR_MAX_REPEAT ? VECTOR_MAX_REPEAT : remain;
                Add<float, false>(zLocal[done], xLocal[done], yFp32Local[done], fullMask,
                                  (uint8_t)rep, BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                done += rep * VECTOR_MAX_NUM_OF_FP32;
                remain -= rep;
            }
            if (tail > 0) {
                Add(zLocal[tailOff], xLocal[tailOff], yFp32Local[tailOff], (int32_t)tail);
            }
        } else {
            LocalTensor<float> xFp32Local = xFp32Buf.Get<float>();
            LocalTensor<float> zFp32Local = zFp32Buf.Get<float>();
            for (uint32_t done = 0, remain = fullRep; remain > 0;) {
                uint32_t rep = remain > VECTOR_MAX_REPEAT ? VECTOR_MAX_REPEAT : remain;
                Cast<float, T, false>(xFp32Local[done], xLocal[done], RoundMode::CAST_NONE,
                                      fullMask, (uint8_t)rep, UnaryRepeatParams(1, 1, 8, 4));
                done += rep * VECTOR_MAX_NUM_OF_FP32;
                remain -= rep;
            }
            if (tail > 0) {
                Cast(xFp32Local[tailOff], xLocal[tailOff], RoundMode::CAST_NONE, (int32_t)tail);
            }
            for (uint32_t done = 0, remain = fullRep; remain > 0;) {
                uint32_t rep = remain > VECTOR_MAX_REPEAT ? VECTOR_MAX_REPEAT : remain;
                Add<float, false>(zFp32Local[done], xFp32Local[done], yFp32Local[done], fullMask,
                                  (uint8_t)rep, BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                done += rep * VECTOR_MAX_NUM_OF_FP32;
                remain -= rep;
            }
            if (tail > 0) {
                Add(zFp32Local[tailOff], xFp32Local[tailOff], yFp32Local[tailOff], (int32_t)tail);
            }
            for (uint32_t done = 0, remain = fullRep; remain > 0;) {
                uint32_t rep = remain > VECTOR_MAX_REPEAT ? VECTOR_MAX_REPEAT : remain;
                Cast<T, float, false>(zLocal[done], zFp32Local[done], RoundMode::CAST_RINT,
                                      fullMask, (uint8_t)rep, UnaryRepeatParams(1, 1, 4, 8));
                done += rep * VECTOR_MAX_NUM_OF_FP32;
                remain -= rep;
            }
            if (tail > 0) {
                Cast(zLocal[tailOff], zFp32Local[tailOff], RoundMode::CAST_RINT, (int32_t)tail);
            }
        }

        queOutZ.EnQue<T>(zLocal);
        queInX.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut(uint32_t loop)
    {
        LocalTensor<T> zLocal = queOutZ.DeQue<T>();

        if (((yNumel * sizeof(T)) & (BLOCK_SIZE - 1)) == 0) {
            DataCopy(zGm[loop * yNumel], zLocal, yNumel);
        } else {
            DataCopyParams copyParams;
            copyParams.blockLen = yNumel * sizeof(T);
            copyParams.blockCount = 1;
            DataCopyPad(zGm[loop * yNumel], zLocal, copyParams);
        }

        queOutZ.FreeTensor(zLocal);
    }

    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> queInX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> queOutZ;
    GlobalTensor<T> xGm;
    GlobalTensor<T> yGm;
    GlobalTensor<T> zGm;
    TBuf<TPosition::VECCALC> yBuf, yFp32Buf, xFp32Buf, zFp32Buf;
    uint32_t rowNum;
    uint32_t yNumel;
};

#define ADDBIAS_FUNC_DEFINE(dtype)                                                           \
    extern "C" __global__ __aicore__ void add_bias_##dtype(GM_ADDR x, GM_ADDR y, GM_ADDR z,  \
                                                           uint32_t xNumel, uint32_t yNumel) \
    {                                                                                        \
        KernelAddBias<dtype> op;                                                             \
        op.Init(x, y, z, xNumel, yNumel);                                                    \
        op.Process();                                                                        \
    }
