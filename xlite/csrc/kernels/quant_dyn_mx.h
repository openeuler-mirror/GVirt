/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 */
#pragma once
#include "kernel_operator.h"
#include "kernel_macro.h"
#include "kernel_param.h"

// fp8_e4m3fn_t and its vector casts exist only on dav_c310; other SoCs take
// the empty stub below (the host op fail-fasts under XLITE_DISABLE_FP8_MATMUL).
#if defined(__DAV_C310_VEC__)

// out = fp8_e4m3(x / 2^e), scale = e8m0 byte (127+e) per (row, 32-elem k group).
// MXFP8 activation quant (issue #47 T5 Phase B1), CEIL algorithm
// e = ceil(log2(absmax/448)); k % 64 == 0 (pair-packed scales); dtype fp16/bf16.
// v1 runs per-group (vector ReduceMax + S-pipe encode + masked Muls); a
// GatherMask-based vectorized expansion is the prefill-perf follow-up.
template <typename dtype>
class QuantDynMx
{
public:
    __aicore__ inline QuantDynMx()
    {
    }

    __aicore__ inline void Init()
    {
        SetAtomicNone();
        set_mask_norm();
        set_vector_mask((uint64_t)-1, (uint64_t)-1);
    }

    __aicore__ inline void Run(GM_ADDR x, GM_ADDR scale, GM_ADDR out, uint32_t m, uint32_t k)
    {
        TaskTilesInit(x, scale, out, m, k);
        SetFlags();
        for (uint32_t row = block_idx; row < this->m; row += block_num) {
            ProcessRow(row);
        }
        // The last z DMA must land before the AIV exits (pending-MTE3 stores are
        // not drained implicitly).
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }

private:
    // ceil(log2(|x|/448)) from the fp32 bits: exponent field E, +1 unless an exact
    // power of two. FTZ collapses subnormals to byte 0 — the codes are 0 either way.
    __aicore__ inline static uint8_t E8m0CeilByte(float absmax)
    {
        float a = absmax * (1.0f / 448.0f);
        uint32_t bits = *reinterpret_cast<uint32_t *>(&a);
        int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFF) - 127;
        int32_t e = exp + ((bits & 0x7FFFFF) != 0 ? 1 : 0);
        int32_t byte = CLAMP(e + 127, 0, 254);  // 255 is the e8m0 NaN encoding
        return static_cast<uint8_t>(byte);
    }

    __aicore__ inline void TaskTilesInit(GM_ADDR x, GM_ADDR scale, GM_ADDR out, uint32_t m,
                                         uint32_t k)
    {
        this->xGm = reinterpret_cast<__gm__ dtype *>(x);
        this->scaleGm = reinterpret_cast<__gm__ uint8_t *>(scale);
        this->zGm = reinterpret_cast<__gm__ fp8_e4m3fn_t *>(out);
        this->m = m;
        this->k = k;
        this->kGroups = k / 32;
        assert(k % 64 == 0);

        // Per-row UB budget: x (2B) + xf32 (4B) + absBuf (4B) + z (1B) per element,
        // plus group-side stages (~9B per 32 elements) — 12B/element is the bound.
        constexpr uint32_t align = VECTOR_REPEAT_BYTESIZE / sizeof(dtype);
        // kPad/64 feeds 8-bit repeat fields (ConvertInput/Abs/Cast); cap the
        // 256-aligned chunk at 63 * 256 = 16128 elements (252 repeats max).
        constexpr uint32_t kMaxChunkKPad = 63 * 256;
        uint32_t maxOneRowKTile = ROUND_DOWN(MIN((UB_SIZE - 256) / 12, kMaxChunkKPad), align);
        this->kLoop = DIV_ROUND_UP(this->k, maxOneRowKTile);
        // Multi-chunk rows pad to 256 so every chunk's scale pad stays an
        // 8+-byte transfer, matching the A5-tested configuration.
        uint32_t kPadUnit = this->kLoop > 1 ? 256 : 64;
        this->kPad = ROUND_UP(DIV_ROUND_UP(this->k, this->kLoop), kPadUnit);
        uint32_t groups = this->kPad / 32;

        // UB layout: raw __ubuf__ pointers from byte offset 0, re-bound as
        // constant-position views at each use site (UbView; no TPipe).
        // groupAbs is over-allocated by 32 floats: ReduceMax writes dst[0] and
        // needs dst-size scratch, so each [g] view keeps 32 floats behind it.
        uintptr_t off = 0;
        this->xBuf = reinterpret_cast<__ubuf__ dtype *>(off);
        off += this->kPad * sizeof(dtype);
        this->xf32 = reinterpret_cast<__ubuf__ float *>(off);
        off += this->kPad * sizeof(float);
        this->absBuf = reinterpret_cast<__ubuf__ float *>(off);
        off += this->kPad * sizeof(float);
        this->zBuf = reinterpret_cast<__ubuf__ fp8_e4m3fn_t *>(off);
        off += this->kPad * sizeof(fp8_e4m3fn_t);
        off = ROUND_UP(off, 32);
        this->groupAbs = reinterpret_cast<__ubuf__ float *>(off);
        off += (groups + 32) * sizeof(float);
        // The MTE3 pad engine requires a 32B-aligned UB src (QuantDyn's
        // s_scaleUbuf carries the same ROUND_UP); (groups + 32) * 4 lands at
        // 4*groups mod 32, which is misaligned for groups not a multiple of 8.
        off = ROUND_UP(off, 32);
        this->scaleStage = reinterpret_cast<__ubuf__ uint8_t *>(off);
        off += groups * sizeof(uint8_t);
        off = ROUND_UP(off, 32);
        this->recipStage = reinterpret_cast<__ubuf__ float *>(off);
        off += groups * sizeof(float);
        assert(off <= UB_SIZE);
    }

    __aicore__ inline void SetFlags()
    {
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);  // xBuf free for the first MTE2 fill
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);  // zBuf free for the first Cast
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);  // scaleStage free for the first encode
    }

    __aicore__ inline void ProcessRow(uint32_t row)
    {
        const uint32_t k = this->k;
        const uint32_t kPad = this->kPad;
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};

        for (uint32_t loop = 0; loop < this->kLoop; loop++) {
            uint32_t kOffset = loop * kPad;
            uint32_t kSize = MIN(kPad, k - kOffset);
            uint32_t groups = kSize / 32;

            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            DataCopy(UbView(this->xBuf, kPad),
                     GmView(this->xGm + static_cast<uint64_t>(row) * k + kOffset), kSize);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

            // Upcast (signed, feeds the output codes) + Abs into a side buffer for
            // the group absmax (kSize is a multiple of 64).
            ConvertInput(UbView(this->xf32, kPad), UbView(this->xBuf, kPad),
                         kSize / VECTOR_MAX_NUM_OF_FP32);
            PipeBarrier<PIPE_V>();
            Abs<float, false>(UbView(this->absBuf, kPad), UbView(this->xf32, kPad), fullMask,
                              (uint8_t)(kSize / VECTOR_MAX_NUM_OF_FP32),
                              UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();

            // Group absmax: one 32-element ReduceMax per group, result lands at
            // groupAbs[g] (the view behind it is the ReduceMax scratch).
            for (uint32_t g = 0; g < groups; g++) {
                ReduceMax(UbView(this->groupAbs, kPad / 32 + 32)[g],
                          UbView(this->absBuf, kPad)[g * 32], 32);
                PipeBarrier<PIPE_V>();
            }

            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);

            // S pipe: e8m0 encode + reciprocal stage, all groups at once.
            for (uint32_t g = 0; g < groups; g++) {
                float absmax = *(this->groupAbs + g);
                uint8_t byte = E8m0CeilByte(absmax);
                *(this->scaleStage + g) = byte;
                int32_t e = static_cast<int32_t>(byte) - 127;
                uint32_t rbits = static_cast<uint32_t>(127 - e) << 23;
                float recip = *reinterpret_cast<float *>(&rbits);
                *(this->recipStage + g) = recip;
            }

            // Scale bytes out via DataCopyPad (sub-32B rows, like QuantDyn's
            // scale DMA); the completion wait frees scaleStage for the next
            // chunk. The src view stays >= 32B regardless of blockLen.
            SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
            DataCopyPad(
                GmView(this->scaleGm + static_cast<uint64_t>(row) * this->kGroups + kOffset / 32),
                UbView(this->scaleStage, MAX(groups, 32)), DataCopyExtParams(1, groups, 0, 0, 0));
            SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);  // also gates V: recipStage consumed below

            // Per-group rescale (recipStage read stays in-order on the S pipe,
            // QuantDyn's scaleStage pattern), then fp32 -> e4m3.
            for (uint32_t g = 0; g < groups; g++) {
                float recip = *(this->recipStage + g);
                SetMask(32);
                Muls<float, false>(UbView(this->xf32, kPad)[g * 32],
                                   UbView(this->xf32, kPad)[g * 32], recip, fullMask, (uint8_t)1,
                                   UnaryRepeatParams(1, 1, 8, 8));
                ResetMask();
                PipeBarrier<PIPE_V>();
            }
            PipeBarrier<PIPE_V>();
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);  // zBuf free from the previous chunk's DMA
            // Level-2 count form: the fp32->e4m3 pair lowers to the contiguous VF
            // path (calCount-driven), immune to the packed-store repeat-stride quirks.
            Cast<fp8_e4m3fn_t, float>(UbView(this->zBuf, kPad), UbView(this->xf32, kPad),
                                      RoundMode::CAST_RINT, kSize);
            PipeBarrier<PIPE_V>();

            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(GmView(this->zGm + static_cast<uint64_t>(row) * k + kOffset),
                     UbView(this->zBuf, kPad), kSize);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);  // zBuf free for the next chunk
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);  // xBuf free for the next chunk
        }
    }

    uint32_t m = 0;
    uint32_t k = 0;
    uint32_t kGroups = 0;
    uint32_t kLoop = 1;
    uint32_t kPad = 1;
    __gm__ dtype *xGm = nullptr;
    __gm__ uint8_t *scaleGm = nullptr;
    __gm__ fp8_e4m3fn_t *zGm = nullptr;

    __ubuf__ dtype *xBuf = nullptr;
    __ubuf__ float *xf32 = nullptr;
    __ubuf__ float *absBuf = nullptr;
    __ubuf__ fp8_e4m3fn_t *zBuf = nullptr;
    __ubuf__ float *groupAbs = nullptr;
    __ubuf__ uint8_t *scaleStage = nullptr;
    __ubuf__ float *recipStage = nullptr;
};

#define QUANT_DYN_MX_FUNC_DEFINE(dtype)                                 \
    extern "C" __global__ __aicore__ void quant_dynamic_mx_##dtype(     \
        GM_ADDR in, GM_ADDR scale, GM_ADDR out, uint32_t m, uint32_t k) \
    {                                                                   \
        QuantDynMx<dtype> op;                                           \
        op.Init();                                                      \
        op.Run(in, scale, out, m, k);                                   \
    }
#else
#define QUANT_DYN_MX_FUNC_DEFINE(dtype)                                 \
    extern "C" __global__ __aicore__ void quant_dynamic_mx_##dtype(     \
        GM_ADDR in, GM_ADDR scale, GM_ADDR out, uint32_t m, uint32_t k) \
    {                                                                   \
    }

#endif
