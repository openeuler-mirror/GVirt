/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 */
#pragma once
#include "kernel_macro.h"
#include "kernel_operator.h"

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
// Capacity envelope (kernel_param.h MLA_CACHE_C8_MAX_LATENT_DIM /
// MLA_C8_MAX_ROPE_DIM): the corner of the envelope must fit the ping-pong
// layout below, or the host guard would admit a shape the device rejects
// (the layout grows monotonically in both dims, so the corner bounds the
// whole rectangle). The expression mirrors the off accumulation in
// mla_cache_c8 exactly — per set: inputs/packed/x/quant-scratch rows, the
// amax and factor repeats, the half staging row, each set end rounded up to
// UB_BANKGROUP_ROW_SIZE — and is evaluated per arch (the C220 192KB UB is
// the binding side; the entry is BF16-only, so sizeof(bfloat16_t) is the
// dtype size).
static_assert(
    2 * ROUND_UP(
            ROUND_UP(MLA_CACHE_C8_MAX_LATENT_DIM * sizeof(bfloat16_t), VECTOR_REPEAT_BYTESIZE) +
                ROUND_UP(MLA_CACHE_C8_MAX_LATENT_DIM + MLA_C8_MAX_ROPE_DIM * sizeof(bfloat16_t) +
                             MLA_CACHE_C8_MAX_LATENT_DIM / 128 * sizeof(float),
                         VECTOR_REPEAT_BYTESIZE) +
                ROUND_UP(MLA_CACHE_C8_MAX_LATENT_DIM * sizeof(float), UB_BUF_ALIGN_SIZE) +
                ROUND_UP(128 * sizeof(float), UB_BUF_ALIGN_SIZE) + 2 * VECTOR_REPEAT_BYTESIZE +
                ROUND_UP(MLA_CACHE_C8_MAX_LATENT_DIM * sizeof(float16_t), UB_BUF_ALIGN_SIZE),
            UB_BANKGROUP_ROW_SIZE) <=
        UB_SIZE,
    "MLA_CACHE_C8_MAX_LATENT_DIM / MLA_C8_MAX_ROPE_DIM must fit the mla_cache_c8 UB layout");
// Per-group quant; dav_c310: arch35 formula (scale = amax/dstMax, q = x/scale), dav_c220: release
// reciprocal-mul. Row-level BF16->FP32/FP32->INT8 casts are hoisted to the caller (per row).
__aicore__ inline void mla_cache_c8_quant(const LocalTensor<float> &x,
                                          const LocalTensor<float> &tmp,
                                          const LocalTensor<float> &amax,
                                          const LocalTensor<float> &factor,
                                          const LocalTensor<float> &scale, uint32_t groupSize)
{
    // groupSize spans full fp32 repeats (groupSize / 64 repeats x 64 lanes):
    // the full-window calls run isSetMask=false under the caller's pinned full
    // ambient mask instead of the count form's per-call mask dance.
    uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
    uint64_t laneMask[2] = {0x1, 0x0};
    uint32_t vecRepeat = groupSize / VECTOR_MAX_NUM_OF_FP32;
    Abs<float, false>(tmp, x, fullMask, (uint8_t)vecRepeat, UnaryRepeatParams(1, 1, 8, 8));
    PipeBarrier<PIPE_V>();
    ReduceMax(reinterpret_cast<__ubuf__ float *>(amax.GetPhyAddr()),
              reinterpret_cast<__ubuf__ float *>(tmp.GetPhyAddr()), groupSize);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    // Raw UB deref: the V_S pair above orders the ReduceMax result this reads.
    float amaxVal = *(reinterpret_cast<__ubuf__ float *>(amax.GetPhyAddr()));
#if __NPU_ARCH__ == 3510
    // arch35 reference: scale = amax/127, q = x/scale; the reciprocal-mul form differs by 1
    // ULP on ~1/16 of blocks; amax == 0 keeps scale 0 / q 0.
    if (amaxVal != 0.0f) {
        // Scalar lane-0 chain: pin the lane-0 window once (SetMask(1)) and
        // compute scale with the same vector Div the reference uses.
        SetMask(1);
        Duplicate<float, false>(factor, 127.0f, laneMask, (uint8_t)1, (uint16_t)1, (uint8_t)8);
        PipeBarrier<PIPE_V>();
        Div<float, false>(factor, amax, factor, laneMask, (uint8_t)1,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        ResetMask();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        // Raw UB deref: the V_S pair above orders the Div result this reads.
        float scaleVal = *(reinterpret_cast<__ubuf__ float *>(factor.GetPhyAddr()));
        scale.SetValue(0, scaleVal);
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        // Broadcast the stored scale and divide by it (tmp is scratch again:
        // the abs/reduce pass above consumed it).
        Duplicate<float, false>(tmp, scaleVal, fullMask, (uint8_t)vecRepeat, (uint16_t)1,
                                (uint8_t)8);
        PipeBarrier<PIPE_V>();
        Div<float, false>(x, x, tmp, fullMask, (uint8_t)vecRepeat,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();
    } else {
        scale.SetValue(0, 0.0f);
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        Muls<float, false>(x, x, 0.0f, fullMask, (uint8_t)vecRepeat, UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
    }
#else
    scale.SetValue(0, amaxVal * (1.0f / 127.0f));
    float factorVal = 0.0f;
    if (amaxVal != 0.0f) {
        // Scalar lane-0 chain: pin the lane-0 window once (SetMask(1)) instead
        // of the per-call count-mask dance. The vector Div/Muls stay - the
        // npu_dynamic_block_quant reference matches vdiv's rounding bit for
        // bit, a C++ scalar division does not.
        SetMask(1);
        Duplicate<float, false>(factor, 1.0f, laneMask, (uint8_t)1, (uint16_t)1, (uint8_t)8);
        PipeBarrier<PIPE_V>();
        Div<float, false>(factor, factor, amax, laneMask, (uint8_t)1,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();
        Muls<float, false>(factor, factor, 127.0f, laneMask, (uint8_t)1,
                           UnaryRepeatParams(1, 1, 8, 8));
        ResetMask();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        // Raw UB deref: the V_S pair above orders the chain result this reads.
        factorVal = *(reinterpret_cast<__ubuf__ float *>(factor.GetPhyAddr()));
    }
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    Muls<float, false>(x, x, factorVal, fullMask, (uint8_t)vecRepeat,
                       UnaryRepeatParams(1, 1, 8, 8));
    PipeBarrier<PIPE_V>();
#endif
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
    // Level-0 mask for the row casts below: doc value of the entry-pinned full
    // register (isSetMask=false reads the register, not this argument).
    uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};

    __gm__ Dtype *latentGm = (__gm__ Dtype *)latent;
    __gm__ Dtype *peGm = (__gm__ Dtype *)pe;
    __gm__ int32_t *slotsGm = (__gm__ int32_t *)slots;
    __gm__ int8_t *cacheGm = (__gm__ int8_t *)cache;
    __gm__ Dtype *peCacheGm = (__gm__ Dtype *)peCache;
    __gm__ float *scaleCacheGm = (__gm__ float *)scaleCache;

    uint32_t inputSize = ROUND_UP(latentDim * sizeof(Dtype), VECTOR_REPEAT_BYTESIZE);
    uint32_t packedSize = ROUND_UP(cacheBytes, VECTOR_REPEAT_BYTESIZE);
    uint32_t xBufSize = ROUND_UP(latentDim * sizeof(float), UB_BUF_ALIGN_SIZE);
    uint32_t halfBufSize = ROUND_UP(latentDim * sizeof(half), UB_BUF_ALIGN_SIZE);
    constexpr uint32_t calcSize = ROUND_UP(groupSize * sizeof(float), UB_BUF_ALIGN_SIZE);
    // Ping-pong UB windows (byte offsets from the window start) held as raw
    // __ubuf__ pointers; the LocalTensor views over them are pinned at each use
    // site (UbView) so the tensor positions stay compile-time. packed holds
    // [latent int8 | pe Dtype | scale float]; peBuf/scale bind its interior slots.
    // Element envelopes for the UbView bindings (debug-side tensor checks).
    uint32_t inputElems = inputSize / sizeof(Dtype);
    uint32_t packedElems = packedSize;  // int8: elements == bytes
    uint32_t xElems = xBufSize / sizeof(float);
    uint32_t tmpElems = calcSize / sizeof(float);
    uint32_t scalarSlotElems = VECTOR_REPEAT_BYTESIZE / sizeof(float);
    uint32_t halfElems = halfBufSize / sizeof(half);
    __ubuf__ Dtype *inputs[PINGPONG_BUF_NUM];
    __ubuf__ int8_t *packed[PINGPONG_BUF_NUM];
    __ubuf__ Dtype *peBuf[PINGPONG_BUF_NUM];
    __ubuf__ float *xBuf[PINGPONG_BUF_NUM];
    __ubuf__ float *tmpBuf[PINGPONG_BUF_NUM];
    __ubuf__ float *amaxBufs[PINGPONG_BUF_NUM];
    __ubuf__ float *factorBufs[PINGPONG_BUF_NUM];
    __ubuf__ half *halfBuf[PINGPONG_BUF_NUM];
    __ubuf__ float *scale[PINGPONG_BUF_NUM];
    uint64_t off = 0;
    for (uint32_t curr = 0; curr < PINGPONG_BUF_NUM; ++curr) {
        inputs[curr] = reinterpret_cast<__ubuf__ Dtype *>(off);
        off += inputSize;
        packed[curr] = reinterpret_cast<__ubuf__ int8_t *>(off);
        peBuf[curr] = reinterpret_cast<__ubuf__ Dtype *>(off + latentDim * sizeof(int8_t));
        scale[curr] = reinterpret_cast<__ubuf__ float *>(off + scaleOffset);
        off += packedSize;
        xBuf[curr] = reinterpret_cast<__ubuf__ float *>(off);
        off += xBufSize;
        tmpBuf[curr] = reinterpret_cast<__ubuf__ float *>(off);
        off += calcSize;
        amaxBufs[curr] = reinterpret_cast<__ubuf__ float *>(off);
        off += VECTOR_REPEAT_BYTESIZE;
        factorBufs[curr] = reinterpret_cast<__ubuf__ float *>(off);
        off += VECTOR_REPEAT_BYTESIZE;
        halfBuf[curr] = reinterpret_cast<__ubuf__ half *>(off);
        off += halfBufSize;
        off = ROUND_UP(off, UB_BANKGROUP_ROW_SIZE);
    }
    assert(off <= UB_SIZE);

    // Each bank is reusable after all cache writes complete.
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);

    uint32_t eid = 1;
    for (uint32_t row = block_idx; row < tokens; row += block_num) {
        int32_t slot = slotsGm[row];
        if (slot < 0) {
            continue;
        }
        eid = 1 - eid;

        // MTE2: load latent + pe into buffer[eid]. Both byte sizes are 32B multiples
        // (host-checked latentDim % 128 == 0 and ropeDim * sizeof(Dtype) % UB_BLOCK_SIZE
        // == 0).
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0 + eid);
        DataCopy(UbView(inputs[eid], inputElems), GmView(latentGm + (uint64_t)row * latentDim),
                 latentDim);
        DataCopy(UbView(peBuf[eid], ropeDim), GmView(peGm + (uint64_t)row * ropeDim), ropeDim);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0 + eid);

        // V: convert entire row BF16 -> FP32 once (upcasts only support CAST_NONE).
        // latentDim % 128 == 0 (host-checked) keeps the count an exact repeat
        // envelope; isSetMask=false reads the entry-pinned full mask.
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0 + eid);
        Cast<float, Dtype, false>(
            UbView(xBuf[eid], xElems), UbView(inputs[eid], inputElems), RoundMode::CAST_NONE,
            fullMask, (uint8_t)(latentDim / VECTOR_MAX_NUM_OF_FP32),
            UnaryRepeatParams(1, 1, 8,
                              (uint8_t)(VECTOR_MAX_NUM_OF_FP32 * sizeof(Dtype) / BLOCK_SIZE)));
        PipeBarrier<PIPE_V>();

        // V: per-group quantization (abs -> ReduceMax -> scale factor -> multiply)
        for (uint32_t group = 0; group < groupNum; ++group) {
            mla_cache_c8_quant(
                UbView(xBuf[eid], xElems)[group * groupSize], UbView(tmpBuf[eid], tmpElems),
                UbView(amaxBufs[eid], scalarSlotElems), UbView(factorBufs[eid], scalarSlotElems),
                UbView(scale[eid], groupNum)[group], groupSize);
        }

        // V: convert entire row FP32 -> FP16 (ODD) -> INT8 (RINT) once; the
        // two-step path avoids double rounding.
        Cast<half, float, false>(
            UbView(halfBuf[eid], halfElems), UbView(xBuf[eid], xElems), RoundMode::CAST_ODD,
            fullMask, (uint8_t)(latentDim / VECTOR_MAX_NUM_OF_FP32), UnaryRepeatParams(1, 1, 4, 8));
        PipeBarrier<PIPE_V>();
        Cast<int8_t, half, false>(
            UbView(packed[eid], packedElems), UbView(halfBuf[eid], halfElems), RoundMode::CAST_RINT,
            fullMask, (uint8_t)(latentDim / VECTOR_MAX_NUM_OF_FP16), UnaryRepeatParams(1, 1, 4, 8));
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0 + eid);

        // MTE3: write quantized cache + pe + scale back to GM. latentDim (int8) and
        // ropeDim * sizeof(Dtype) are 32B multiples -> plain DataCopy; groupNum *
        // sizeof(float) is byte-granular (< 32B) -> DataCopyPad with blockLen in BYTES.
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0 + eid);
        DataCopy(GmView(cacheGm + (uint64_t)slot * latentDim), UbView(packed[eid], packedElems),
                 latentDim);
        DataCopy(GmView(peCacheGm + (uint64_t)slot * ropeDim), UbView(peBuf[eid], ropeDim),
                 ropeDim);
        DataCopyPad(GmView(scaleCacheGm + (uint64_t)slot * groupNum), UbView(scale[eid], groupNum),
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
