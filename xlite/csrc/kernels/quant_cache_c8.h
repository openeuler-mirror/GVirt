/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 */
#pragma once
#include "kernel_operator.h"
#include "kernel_macro.h"
#include "kernel_param.h"

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)

// C8 cache writer for the V4 compressor path: quantize the post-norm/post-rope
// BF16 weightedSum rows and scatter them into the paged int8 key cache plus
// the fp16 per-slot scale. Byte-identical to indexer_prepare_c8's K path, so
// caches from either op are interchangeable for indexer_topk's C8 reader:
//   scale = absmax(row) / 127 (fp16)   int8 = round_nearest(x * 127/absmax)
// Zero row -> zeros with zero scale; slot < 0 or >= capacity -> row skipped.
// Addressing is block-strided: slot = block * blockSize + offset, int8 row at
// block * kCacheStride + offset * dim, scale at block * kScaleCacheStride +
// offset. DSV4's vllm pool packs K and scales into one page; a dense pool
// passes flat strides and degenerates to flat addressing.

template <typename dtype>
__aicore__ inline void quant_cache_c8(GM_ADDR x, GM_ADDR slots, GM_ADDR kCache, GM_ADDR kScaleCache,
                                      uint32_t rows, uint32_t dim, uint32_t capacity,
                                      uint32_t blockSize, uint32_t kCacheStride,
                                      uint32_t kScaleCacheStride)
{
    SetAtomicNone();
    set_mask_norm();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);
    // Doc value of the entry-pinned full register for the Level-0
    // isSetMask=false calls below.
    uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};

    uint32_t calcRepeat = dim / VECTOR_MAX_NUM_OF_FP32;
    uint32_t quantRepeat = DIV_ROUND_UP(dim, VECTOR_MAX_NUM_OF_FP16);
    // Host validates dim % 64 == 0, so the repeat envelopes below equal the
    // exact element counts (calcCount == dim) and the GM stores stay
    // byte-exact.
    uint32_t calcCount = calcRepeat * VECTOR_MAX_NUM_OF_FP32;
    uint32_t quantCount = quantRepeat * VECTOR_MAX_NUM_OF_FP16;

    // Ping-pong UB layout (sections 256B-aligned): only the cross-pipe buffers
    // double (xRow/slotBuf are MTE2-written, quant/scaleF16 MTE3-read);
    // V-internal buffers stay single — the V pipe serializes rows. Each
    // section binds a LocalTensor via the (TPosition, addr, size) ctor (size =
    // section capacity in elements).
    uintptr_t off = 0;
    const uintptr_t xRow0 = off;
    off += ROUND_UP(dim * sizeof(dtype), VECTOR_MAX_BYTESIZE);
    const uintptr_t xRow1 = off;
    off += ROUND_UP(dim * sizeof(dtype), VECTOR_MAX_BYTESIZE);
    const uintptr_t slotBuf0 = off;
    off += VECTOR_MAX_BYTESIZE;
    const uintptr_t slotBuf1 = off;
    off += VECTOR_MAX_BYTESIZE;
    const uintptr_t xRowF32Off = off;
    off += ROUND_UP(dim * sizeof(float), VECTOR_MAX_BYTESIZE);
    const uintptr_t absValuesOff = off;
    off += ROUND_UP(dim * sizeof(float), VECTOR_MAX_BYTESIZE);
    const uintptr_t roundedOff = off;
    off += ROUND_UP(dim * sizeof(int32_t), VECTOR_MAX_BYTESIZE);
    const uintptr_t halfValuesOff = off;
    off += ROUND_UP(dim * sizeof(half), VECTOR_MAX_BYTESIZE);
    const uintptr_t quant0 = off;
    off += ROUND_UP(dim, VECTOR_MAX_BYTESIZE);
    const uintptr_t quant1 = off;
    off += ROUND_UP(dim, VECTOR_MAX_BYTESIZE);
    const uintptr_t scaleF32Off = off;
    off += VECTOR_MAX_BYTESIZE;
    const uintptr_t scaleF160 = off;
    off += VECTOR_MAX_BYTESIZE;
    const uintptr_t scaleF161 = off;
    off += VECTOR_MAX_BYTESIZE;
    assert(off <= UB_SIZE);

    LocalTensor<dtype> xRow[2] = {
        LocalTensor<dtype>(TPosition::VECCALC, (uint32_t)xRow0,
                           ROUND_UP(dim * sizeof(dtype), VECTOR_MAX_BYTESIZE) / sizeof(dtype)),
        LocalTensor<dtype>(TPosition::VECCALC, (uint32_t)xRow1,
                           ROUND_UP(dim * sizeof(dtype), VECTOR_MAX_BYTESIZE) / sizeof(dtype))};
    LocalTensor<int32_t> slotBuf[2] = {LocalTensor<int32_t>(TPosition::VECCALC, (uint32_t)slotBuf0,
                                                            VECTOR_MAX_BYTESIZE / sizeof(int32_t)),
                                       LocalTensor<int32_t>(TPosition::VECCALC, (uint32_t)slotBuf1,
                                                            VECTOR_MAX_BYTESIZE / sizeof(int32_t))};
    LocalTensor<float> xRowF32(TPosition::VECCALC, (uint32_t)xRowF32Off,
                               ROUND_UP(dim * sizeof(float), VECTOR_MAX_BYTESIZE) / sizeof(float));
    LocalTensor<float> absValues(
        TPosition::VECCALC, (uint32_t)absValuesOff,
        ROUND_UP(dim * sizeof(float), VECTOR_MAX_BYTESIZE) / sizeof(float));
    LocalTensor<int32_t> rounded(
        TPosition::VECCALC, (uint32_t)roundedOff,
        ROUND_UP(dim * sizeof(int32_t), VECTOR_MAX_BYTESIZE) / sizeof(int32_t));
    LocalTensor<half> halfValues(TPosition::VECCALC, (uint32_t)halfValuesOff,
                                 ROUND_UP(dim * sizeof(half), VECTOR_MAX_BYTESIZE) / sizeof(half));
    LocalTensor<int8_t> quant[2] = {LocalTensor<int8_t>(TPosition::VECCALC, (uint32_t)quant0,
                                                        ROUND_UP(dim, VECTOR_MAX_BYTESIZE)),
                                    LocalTensor<int8_t>(TPosition::VECCALC, (uint32_t)quant1,
                                                        ROUND_UP(dim, VECTOR_MAX_BYTESIZE))};
    LocalTensor<float> scaleF32(TPosition::VECCALC, (uint32_t)scaleF32Off,
                                VECTOR_MAX_BYTESIZE / sizeof(float));
    LocalTensor<half> scaleF16[2] = {LocalTensor<half>(TPosition::VECCALC, (uint32_t)scaleF160,
                                                       VECTOR_MAX_BYTESIZE / sizeof(half)),
                                     LocalTensor<half>(TPosition::VECCALC, (uint32_t)scaleF161,
                                                       VECTOR_MAX_BYTESIZE / sizeof(half))};

    GlobalTensor<dtype> xGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ dtype *>(x));
    GlobalTensor<int32_t> slotsGm;
    slotsGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(slots));
    GlobalTensor<int8_t> kCacheGm;
    kCacheGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(kCache));
    GlobalTensor<half> kScaleGm;
    kScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(kScaleCache));

    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
    uint32_t curr = 0;
    for (uint32_t row = GetBlockIdx(); row < rows; row += GetBlockNum()) {
        // row + slot GM -> UB (slot curr returned two rows back)
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);
        CopyGmToUbufAligned(xRow[curr], xGm[static_cast<uint64_t>(row) * dim], dim * sizeof(dtype));
        CopyGmToUbufAligned(slotBuf[curr], slotsGm[row], sizeof(int32_t));
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        // Raw UB deref: the MTE2_S pair above orders the slot load this reads.
        int32_t slot = *(reinterpret_cast<__ubuf__ int32_t *>(slotBuf[curr].GetPhyAddr()));
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        if (slot < 0 || static_cast<uint32_t>(slot) >= capacity) {
            // Relay only: no compute/stores, but both slots are returned to
            // keep every wait paired
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0 + curr);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0 + curr);
        } else {
            uint32_t block = static_cast<uint32_t>(slot) / blockSize;
            uint32_t offset = static_cast<uint32_t>(slot) % blockSize;

            ConvertInput(xRowF32, xRow[curr], calcRepeat);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);  // xRow[curr] free two rows ahead

            Abs<float, false>(absValues, xRowF32, fullMask, (uint8_t)calcRepeat,
                              UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();
            ReduceMax(absValues, absValues, dim);
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            // Raw UB deref: the V_S pair above orders the ReduceMax result.
            float absmax = *(reinterpret_cast<__ubuf__ float *>(absValues.GetPhyAddr()));
            // zero row -> factor 0: int8 zeros, scale 0
            float factor = absmax != 0.0f ? float(127) / absmax : 0.0f;

            // round_nearest via the int32r round-trip (see indexer_prepare_c8);
            // calcCount == dim is an exact repeat envelope (dim % 64 == 0).
            Muls<float, false>(scaleF32, absValues, 1.0f / float(127), fullMask, (uint8_t)1,
                               UnaryRepeatParams(1, 1, 8, 8));
            Muls<float, false>(xRowF32, xRowF32, factor, fullMask, (uint8_t)calcRepeat,
                               UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();
            Cast<int32_t, float, false>(rounded, xRowF32, RoundMode::CAST_RINT, fullMask,
                                        (uint8_t)calcRepeat, UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();
            Cast<float, int32_t, false>(xRowF32, rounded, RoundMode::CAST_NONE, fullMask,
                                        (uint8_t)calcRepeat, UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();
            ConvertOutput(halfValues, xRowF32, calcRepeat);
            PipeBarrier<PIPE_V>();

            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0 + curr);
            ConvertOutput(scaleF16[curr], scaleF32, 1);
            Cast<int8_t, half, false>(quant[curr], halfValues, RoundMode::CAST_NONE, fullMask,
                                      (uint8_t)quantRepeat, UnaryRepeatParams(1, 1, 4, 8));
            PipeBarrier<PIPE_V>();

            // paged stores: the int8 row keeps the byte-granular DataCopyPad
            // (b8 primitive tolerates unaligned cache views, which the aligned
            // Copy* helpers cannot express); the fp16 scale store goes through
            // the helper's b16 path.
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopyPad(kCacheGm[static_cast<uint64_t>(block) * kCacheStride +
                                 static_cast<uint64_t>(offset) * dim],
                        quant[curr], DataCopyExtParams(1, dim, 0, 0, 0));
            CopyUbufToGmAligned(kScaleGm[static_cast<uint64_t>(block) * kScaleCacheStride + offset],
                                scaleF16[curr], sizeof(half));
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0 + curr);  // quant/scaleF16 free two rows ahead
        }

        curr = 1 - curr;
    }
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    PipeBarrier<PIPE_ALL>();
}

#define QUANT_CACHE_C8_FUNC_DEFINE(dtype)                                                    \
    extern "C" __global__ __aicore__ void quant_cache_c8_##dtype(                            \
        GM_ADDR x, GM_ADDR slots, GM_ADDR kCache, GM_ADDR kScaleCache, uint32_t rows,        \
        uint32_t dim, uint32_t capacity, uint32_t blockSize, uint32_t kCacheStride,          \
        uint32_t kScaleCacheStride)                                                          \
    {                                                                                        \
        quant_cache_c8<dtype>(x, slots, kCache, kScaleCache, rows, dim, capacity, blockSize, \
                              kCacheStride, kScaleCacheStride);                              \
    }
#else
#define QUANT_CACHE_C8_FUNC_DEFINE(dtype)                                             \
    extern "C" __global__ __aicore__ void quant_cache_c8_##dtype(                     \
        GM_ADDR x, GM_ADDR slots, GM_ADDR kCache, GM_ADDR kScaleCache, uint32_t rows, \
        uint32_t dim, uint32_t capacity, uint32_t blockSize, uint32_t kCacheStride,   \
        uint32_t kScaleCacheStride)                                                   \
    {                                                                                 \
    }
#endif
