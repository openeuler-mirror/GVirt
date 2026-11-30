/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 */
#pragma once
#include "kernel_macro.h"
#include "kernel_operator.h"

#ifdef __DAV_C220_VEC__
// Per-group quantization: abs -> ReduceMax -> scale factor -> multiply. The
// row-level BF16->FP32 and FP32->INT8 casts are hoisted to the caller so they
// run once per row instead of per group. Raw __ubuf__ params: both callers
// still hold raw pointers, and the kernel_macro.h tree-reduction ReduceMax
// below takes raw pointers.
__aicore__ inline void mla_cache_c8_quant(__ubuf__ float *x, __ubuf__ float *tmp,
                                          __ubuf__ float *amaxBuf, __ubuf__ float *factorBuf,
                                          __ubuf__ float *scale, uint32_t groupSize)
{
    LocalTensor<float> xUb(TPosition::VECCALC, (uint32_t)reinterpret_cast<uint64_t>(x), groupSize);
    LocalTensor<float> tmpUb(TPosition::VECCALC, (uint32_t)reinterpret_cast<uint64_t>(tmp),
                             groupSize);
    LocalTensor<float> amaxUb(TPosition::VECCALC, (uint32_t)reinterpret_cast<uint64_t>(amaxBuf), 1);
    LocalTensor<float> factorUb(TPosition::VECCALC, (uint32_t)reinterpret_cast<uint64_t>(factorBuf),
                                1);
    LocalTensor<float> scaleUb(TPosition::VECCALC, (uint32_t)reinterpret_cast<uint64_t>(scale), 1);
    // Counts cover full fp32 repeats (groupSize / 64 repeats x 64 lanes).
    int32_t vecCount = (int32_t)(groupSize / VECTOR_MAX_NUM_OF_FP32) * VECTOR_MAX_NUM_OF_FP32;
    Abs(tmpUb, xUb, vecCount);
    PipeBarrier<PIPE_V>();
    ReduceMax(amaxBuf, tmp, groupSize);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    float amax = amaxUb.GetValue(0);
    scaleUb.SetValue(0, amax * (1.0f / 127.0f));
    float factor = 0.0f;
    if (amax != 0.0f) {
        // Scalar lane-0 chain: count=1 means only lane 0 participates, and each
        // count API restores its own mask.
        Duplicate(factorUb, 1.0f, 1);
        PipeBarrier<PIPE_V>();
        Div(factorUb, factorUb, amaxUb, 1);
        PipeBarrier<PIPE_V>();
        Muls(factorUb, factorUb, 127.0f, 1);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        factor = factorUb.GetValue(0);
    }
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    Muls(xUb, xUb, factor, vecCount);
    PipeBarrier<PIPE_V>();
}

template <typename Dtype>
__aicore__ inline void mla_cache_c8(GM_ADDR latent, GM_ADDR pe, GM_ADDR slots, GM_ADDR cache,
                                    GM_ADDR peCache, GM_ADDR scaleCache, uint32_t tokens,
                                    uint32_t latentDim, uint32_t ropeDim)
{
    constexpr uint32_t groupSize = 128;
    uint32_t groupNum = latentDim / groupSize;
    uint32_t scaleOffset = latentDim * sizeof(int8_t) + ropeDim * sizeof(Dtype);
    uint32_t cacheBytes = scaleOffset + groupNum * sizeof(float);
    SetAtomicNone();
    set_mask_norm();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);

    GlobalTensor<Dtype> latentGm;
    GlobalTensor<Dtype> peGm;
    GlobalTensor<int32_t> slotsGm;
    GlobalTensor<int8_t> cacheGm;
    GlobalTensor<Dtype> peCacheGm;
    GlobalTensor<float> scaleCacheGm;
    latentGm.SetGlobalBuffer((__gm__ Dtype *)latent);
    peGm.SetGlobalBuffer((__gm__ Dtype *)pe);
    slotsGm.SetGlobalBuffer((__gm__ int32_t *)slots);
    cacheGm.SetGlobalBuffer((__gm__ int8_t *)cache);
    peCacheGm.SetGlobalBuffer((__gm__ Dtype *)peCache);
    scaleCacheGm.SetGlobalBuffer((__gm__ float *)scaleCache);

    uint32_t inputSize = ROUND_UP(latentDim * sizeof(Dtype), VECTOR_REPEAT_BYTESIZE);
    uint32_t packedSize = ROUND_UP(cacheBytes, VECTOR_REPEAT_BYTESIZE);
    uint32_t xBufSize = ROUND_UP(latentDim * sizeof(float), UB_BUF_ALIGN_SIZE);
    uint32_t halfBufSize = ROUND_UP(latentDim * sizeof(half), UB_BUF_ALIGN_SIZE);
    constexpr uint32_t calcSize = ROUND_UP(groupSize * sizeof(float), UB_BUF_ALIGN_SIZE);
    // Ping-pong UB windows (byte offsets from the window start). The raw __ubuf__
    // pointer arrays feed mla_cache_c8_quant (raw signature); the LocalTensor
    // views serve the count/DataCopy APIs. packed holds
    // [latent int8 | pe Dtype | scale float]; peUb/scaleUb bind its interior slots.
    LocalTensor<Dtype> inputsUb[PINGPONG_BUF_NUM];
    LocalTensor<int8_t> packedUb[PINGPONG_BUF_NUM];
    LocalTensor<Dtype> peUb[PINGPONG_BUF_NUM];
    LocalTensor<float> xUb[PINGPONG_BUF_NUM];
    LocalTensor<float> tmpUb[PINGPONG_BUF_NUM];
    LocalTensor<float> amaxUb[PINGPONG_BUF_NUM];
    LocalTensor<float> factorUb[PINGPONG_BUF_NUM];
    LocalTensor<half> halfUb[PINGPONG_BUF_NUM];
    LocalTensor<float> scaleUb[PINGPONG_BUF_NUM];
    __ubuf__ int8_t *packed[PINGPONG_BUF_NUM];
    __ubuf__ float *xBuf[PINGPONG_BUF_NUM];
    __ubuf__ float *tmpBuf[PINGPONG_BUF_NUM];
    __ubuf__ float *amaxBufs[PINGPONG_BUF_NUM];
    __ubuf__ float *factorBufs[PINGPONG_BUF_NUM];
    uint64_t off = 0;
    for (uint32_t curr = 0; curr < PINGPONG_BUF_NUM; ++curr) {
        inputsUb[curr] =
            LocalTensor<Dtype>(TPosition::VECCALC, (uint32_t)off, inputSize / sizeof(Dtype));
        off += inputSize;
        packed[curr] = reinterpret_cast<__ubuf__ int8_t *>(off);
        packedUb[curr] = LocalTensor<int8_t>(TPosition::VECCALC, (uint32_t)off, packedSize);
        peUb[curr] = LocalTensor<Dtype>(TPosition::VECCALC,
                                        (uint32_t)off + latentDim * sizeof(int8_t), ropeDim);
        scaleUb[curr] =
            LocalTensor<float>(TPosition::VECCALC, (uint32_t)off + scaleOffset, groupNum);
        off += packedSize;
        xBuf[curr] = reinterpret_cast<__ubuf__ float *>(off);
        xUb[curr] = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, xBufSize / sizeof(float));
        off += xBufSize;
        tmpBuf[curr] = reinterpret_cast<__ubuf__ float *>(off);
        tmpUb[curr] =
            LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, calcSize / sizeof(float));
        off += calcSize;
        amaxBufs[curr] = reinterpret_cast<__ubuf__ float *>(off);
        amaxUb[curr] = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off,
                                          VECTOR_REPEAT_BYTESIZE / sizeof(float));
        off += VECTOR_REPEAT_BYTESIZE;
        factorBufs[curr] = reinterpret_cast<__ubuf__ float *>(off);
        factorUb[curr] = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off,
                                            VECTOR_REPEAT_BYTESIZE / sizeof(float));
        off += VECTOR_REPEAT_BYTESIZE;
        halfUb[curr] =
            LocalTensor<half>(TPosition::VECCALC, (uint32_t)off, halfBufSize / sizeof(half));
        off += halfBufSize;
        off = ROUND_UP(off, UB_BANKGROUP_ROW_SIZE);
    }
    assert(off <= UB_SIZE);

    // Each bank is reusable after all cache writes complete.
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);

    uint32_t eid = 1;
    for (uint32_t row = GetBlockIdx(); row < tokens; row += GetBlockNum()) {
        int32_t slot = slotsGm.GetValue(row);
        if (slot < 0) {
            continue;
        }
        eid = 1 - eid;

        // MTE2: load latent + pe into buffer[eid]. Both byte sizes are 32B multiples
        // (host-checked latentDim % 128 == 0 and ropeDim * sizeof(Dtype) % UB_BLOCK_SIZE
        // == 0).
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0 + eid);
        DataCopy(inputsUb[eid], latentGm[(uint64_t)row * latentDim], latentDim);
        DataCopy(peUb[eid], peGm[(uint64_t)row * ropeDim], ropeDim);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0 + eid);

        // V: convert entire row BF16 -> FP32 once (upcasts only support CAST_NONE).
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0 + eid);
        Cast(xUb[eid], inputsUb[eid], RoundMode::CAST_NONE, latentDim);
        PipeBarrier<PIPE_V>();

        // V: per-group quantization (abs -> ReduceMax -> scale factor -> multiply)
        auto tmp = tmpBuf[eid];
        auto amaxBuf = amaxBufs[eid];
        auto factorBuf = factorBufs[eid];
        for (uint32_t group = 0; group < groupNum; ++group) {
            auto x = xBuf[eid] + group * groupSize;
            auto scale = (__ubuf__ float *)(packed[eid] + scaleOffset) + group;
            mla_cache_c8_quant(x, tmp, amaxBuf, factorBuf, scale, groupSize);
        }

        // V: convert entire row FP32 -> FP16 (ODD) -> INT8 (RINT) once; the
        // two-step path avoids double rounding.
        Cast(halfUb[eid], xUb[eid], RoundMode::CAST_ODD, latentDim);
        PipeBarrier<PIPE_V>();
        Cast(packedUb[eid], halfUb[eid], RoundMode::CAST_RINT, latentDim);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0 + eid);

        // MTE3: write quantized cache + pe + scale back to GM. latentDim (int8) and
        // ropeDim * sizeof(Dtype) are 32B multiples -> plain DataCopy; groupNum *
        // sizeof(float) is byte-granular (< 32B) -> DataCopyPad with blockLen in BYTES.
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0 + eid);
        DataCopy(cacheGm[(uint64_t)slot * latentDim], packedUb[eid], latentDim);
        DataCopy(peCacheGm[(uint64_t)slot * ropeDim], peUb[eid], ropeDim);
        DataCopyPad(scaleCacheGm[(uint64_t)slot * groupNum], scaleUb[eid],
                    DataCopyExtParams(1, groupNum * sizeof(float), 0, 0, 0));
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0 + eid);
    }

    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
}

#define MLA_CACHE_C8_FUNC_DEFINE(dtype)                                                       \
    extern "C" __global__ __aicore__ void mla_cache_c8_##dtype(                               \
        GM_ADDR latent, GM_ADDR pe, GM_ADDR slots, GM_ADDR cache, GM_ADDR peCache,            \
        GM_ADDR scaleCache, uint32_t tokens, uint32_t latentDim, uint32_t ropeDim)            \
    {                                                                                         \
        mla_cache_c8<dtype>(latent, pe, slots, cache, peCache, scaleCache, tokens, latentDim, \
                            ropeDim);                                                         \
    }
#else
#define MLA_CACHE_C8_FUNC_DEFINE(dtype)                                            \
    extern "C" __global__ __aicore__ void mla_cache_c8_##dtype(                    \
        GM_ADDR latent, GM_ADDR pe, GM_ADDR slots, GM_ADDR cache, GM_ADDR peCache, \
        GM_ADDR scaleCache, uint32_t tokens, uint32_t latentDim, uint32_t ropeDim) \
    {                                                                              \
    }
#endif
