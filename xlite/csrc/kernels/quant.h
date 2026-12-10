/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 */
#pragma once
#include "kernel_operator.h"
#include "kernel_macro.h"

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)

// out = int8(in * scale_reciprocal + offset)
// per-channel (static) quantization, scale_reciprocal/offset: [k]
// [m, k] activation; dtype = float16_t / bfloat16_t
template <typename dtype>
class Quant
{
public:
    __aicore__ inline Quant()
    {
    }

    __aicore__ inline void Init()
    {
        SetAtomicNone();
        set_mask_norm();
        set_vector_mask((uint64_t)-1, (uint64_t)-1);
    }

    // Since the quant operator needs to process entire rows and its tiling
    // strategy does not align well with that of matmul, it is preferable to
    // complete the fusion operator in a single submission, with each AIV
    // processing multiple consecutive rows.
    // Notice: In the Mix operator, block_num is determined by the number
    // of AICs. Therefore, taskRatio is required to supplement the actual
    // number of AIVs. This is not required for the AIV operator.
    __aicore__ inline int64_t TaskTilesInit(GM_ADDR in, GM_ADDR scaleReciprocal, GM_ADDR offset,
                                            GM_ADDR out, uint64_t m, uint64_t k,
                                            uint64_t taskRatio = 1)
    {
        this->inGm = reinterpret_cast<__gm__ dtype *>(in);
        this->scaleReciprocalGm = reinterpret_cast<__gm__ dtype *>(scaleReciprocal);
        this->offsetGm = reinterpret_cast<__gm__ dtype *>(offset);
        this->outGm = reinterpret_cast<__gm__ int8_t *>(out);
        // TODO: reduce num to pnumTokens
        this->m = m;
        this->k = k;
        this->tileRows = DIV_ROUND_UP(m, block_num * taskRatio);
        this->isSingleRow = (this->tileRows == 1);

        constexpr uint32_t align = VECTOR_REPEAT_BYTESIZE / sizeof(dtype);
        // rowMax = (UB_SIZE - 12*kPad) / (12*kPad)
        constexpr uint32_t maxOneRowKTile =
            ROUND_DOWN(UB_SIZE / 24, VECTOR_REPEAT_BYTESIZE / sizeof(dtype));
        this->kLoop = DIV_ROUND_UP((uint32_t)k, maxOneRowKTile);
        this->kPad = ROUND_UP(DIV_ROUND_UP((uint32_t)k, this->kLoop), align);

        if (this->isSingleRow) {
            TaskTilesInitSingleRow();
        } else {
            TaskTilesInitMultiRow();
        }
        return static_cast<int64_t>(DIV_ROUND_UP(m, this->tileRows));
    }

    __aicore__ inline void RunTileByIdx(int64_t idx)
    {
        if (this->isSingleRow) {
            RunTileByIdxSingleRow(idx);
        } else {
            RunTileByIdxMultiRow(idx);
        }
    }

    __aicore__ inline void Run(GM_ADDR in, GM_ADDR scaleReciprocal, GM_ADDR offset, GM_ADDR out,
                               uint32_t m, uint32_t k)
    {
        int64_t tiles = TaskTilesInit(in, scaleReciprocal, offset, out, m, k);
        SetFlags();
        for (int64_t idx = block_idx; idx < tiles; idx += block_num) {
            RunTileByIdx(idx);
        }
        WaitFlags();
    }

    __aicore__ inline void SetFlags()
    {
        if (this->isSingleRow) {
            SetFlagsSingleRow();
        } else {
            SetFlagsMultiRow();
        }
    }

    __aicore__ inline void WaitFlags()
    {
        if (this->isSingleRow) {
            WaitFlagsSingleRow();
        } else {
            WaitFlagsMultiRow();
        }
    }

private:
    // ---- multi-row path (existing logic, unchanged) ----

    __aicore__ inline void TaskTilesInitMultiRow()
    {
        uint32_t rMax = MAX(1, (UB_SIZE - 12 * this->kPad) / (12 * this->kPad));
        // The batched vconv repeat count wraps at uint8: clamp rows so
        // rows*kPad/VECTOR_MAX_NUM_OF_FP32 <= VECTOR_MAX_REPEAT (issue #47).
        uint32_t repeatMax = VECTOR_MAX_REPEAT * VECTOR_MAX_NUM_OF_FP32 / this->kPad;
        this->rows = MIN(MIN(rMax, repeatMax), (uint32_t)this->tileRows);

        // ** UB layout **
        // all buffers sized by the *actual* kPad (not a worst-case constant),
        // so small k gets more rows.
        // Per-row items: 12 * Rows * kPad
        //   x1,x2 [rows,kPad] dtype, xf32 [rows,kPad] float,
        //   xf16 [rows,kPad] half, z1,z2 [rows,kPad] int8
        // Fixed (one-shot) items: 12 * kPad
        //   scale,offset [kPad] dtype
        //   scale_f32,offset_f32 [kPad] float
        // Total = 12*(R+1)*kPad, and rMax guarantees this <= UB_SIZE.
        // xf16 is placed before z1 so that vconv hardware overread has
        // padding (z1/z2 and fixed buffers follow it).
        // The running offsets below store raw __ubuf__ pointers (UB addresses
        // start at 0); use sites rebind constant-position views via UbView
        // (kernel_macro.h). No TPipe.
        uintptr_t off = 0;
        this->x1 = reinterpret_cast<__ubuf__ dtype *>(off);
        off += this->rows * this->kPad * sizeof(dtype);
        this->x2 = reinterpret_cast<__ubuf__ dtype *>(off);
        off += this->rows * this->kPad * sizeof(dtype);
        this->xf32 = reinterpret_cast<__ubuf__ float *>(off);
        off += this->rows * this->kPad * sizeof(float);
        this->xf16 = reinterpret_cast<__ubuf__ half *>(off);
        off += this->rows * this->kPad * sizeof(half);
        this->z1 = reinterpret_cast<__ubuf__ int8_t *>(off);
        off += this->rows * this->kPad * sizeof(int8_t);
        this->z2 = reinterpret_cast<__ubuf__ int8_t *>(off);
        off += this->rows * this->kPad * sizeof(int8_t);
        this->scale = reinterpret_cast<__ubuf__ dtype *>(off);
        off += this->kPad * sizeof(dtype);
        this->offset = reinterpret_cast<__ubuf__ dtype *>(off);
        off += this->kPad * sizeof(dtype);
        this->scale_f32 = reinterpret_cast<__ubuf__ float *>(off);
        off += this->kPad * sizeof(float);
        this->offset_f32 = reinterpret_cast<__ubuf__ float *>(off);
        off += this->kPad * sizeof(float);
        assert(off <= UB_SIZE);
        this->rowBufElems = this->rows * this->kPad;
    }

    // After TaskTilesInit initializes a batch of loads, each idx processes one tile.
    // The caller is responsible for calling SetFlags and WaitFlags.
    // Processing method: If k is large, the data is processed in kLoop times.
    // If k is small, multiple rows can be processed at a time.
    // The stride of MTE2/MTE3 requires that k be 32-byte aligned, so that data
    // can be efficiently transferred.
    __aicore__ inline void RunTileByIdxMultiRow(int64_t idx)
    {
        uint64_t rowStart = static_cast<uint64_t>(idx) * this->tileRows;
        if (rowStart >= this->m) {  // skip when tile out of range
            return;
        }
        const uint32_t start = static_cast<uint32_t>(rowStart);
        const uint32_t rowCount = static_cast<uint32_t>(MIN(this->m - rowStart, this->tileRows));

        // Host rejects ragged k. The stride of MTE2/MTE3 requires that k
        // be 32-byte aligned, so that data can be efficiently transferred.
        assert(this->k % 32 == 0);
        const uint32_t k = (uint32_t)this->k;
        const uint32_t rows = this->rows;
        const uint32_t kLoop = this->kLoop;
        const uint32_t kPad = this->kPad;
        const uint32_t rowElems = this->rowBufElems;

        __ubuf__ dtype *xBufs[2] = {this->x1, this->x2};
        __ubuf__ int8_t *zBufs[2] = {this->z1, this->z2};
        __ubuf__ float *xf32 = this->xf32;
        __ubuf__ dtype *scale = this->scale;
        __ubuf__ dtype *offset = this->offset;
        __ubuf__ float *scale_f32 = this->scale_f32;
        __ubuf__ float *offset_f32 = this->offset_f32;
        __ubuf__ half *xf16 = this->xf16;

        const uint32_t end = start + rowCount;
        int eventId = 0;
        int xId = 0;
        // When k is pretty large, k will be divided into kLoop segments
        for (uint32_t loop = 0; loop < kLoop; loop++) {
            uint32_t kOffset = loop * kPad;
            uint32_t kSize = MIN(kPad, k - kOffset);
            uint32_t kRepeats = kPad / VECTOR_MAX_NUM_OF_FP32;

            // All rows share the same scale and offset, so we assume these buffers
            // don't need ping-pong buffer to overlap datacopy and calculation
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
            DataCopy(UbView(scale, kPad), GmView(this->scaleReciprocalGm + kOffset),
                     DataCopyParams(1, kSize * sizeof(dtype) / BLOCK_SIZE, 0, 0));
            // Notice: offset of most models is all zeros, maybe we can skip
            DataCopy(UbView(offset, kPad), GmView(this->offsetGm + kOffset),
                     DataCopyParams(1, kSize * sizeof(dtype) / BLOCK_SIZE, 0, 0));
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
            // Upcast envelope: kRepeats repeats x 64 fp32 lanes = kPad elements
            // (full padded segment).
            ConvertInput(UbView(scale_f32, kPad), UbView(scale, kPad), kRepeats);
            ConvertInput(UbView(offset_f32, kPad), UbView(offset, kPad), kRepeats);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(EVENT_ID2);

            // Due to the limitation of the UB size, only rows of data
            // can be loaded at a time.
            for (uint32_t base = start; base < end; base += rows) {
                uint32_t r = MIN(rows, end - base);
                uint32_t rRepeats = r * kRepeats;

                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0 + xId);
                // 2D burst: r bursts of kSize elements, GM row gap (k - kSize)
                // and UB row pad (kPad - kSize), both in 32B blocks — the
                // contiguous Copy* helpers cannot express the gaps.
                DataCopy(UbView(xBufs[xId], rowElems),
                         GmView(this->inGm + (uint64_t)base * k + kOffset),
                         DataCopyParams(r, kSize * sizeof(dtype) / BLOCK_SIZE,
                                        (k - kSize) * sizeof(dtype) / BLOCK_SIZE,
                                        (kPad - kSize) * sizeof(dtype) / BLOCK_SIZE));
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0 + xId);

                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0 + xId);
                // Envelope: rRepeats repeats x 64 lanes = r * kPad elements
                // (full padded batch).
                ConvertInput(UbView(xf32, rowElems), UbView(xBufs[xId], rowElems), rRepeats);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + xId);  // slot dead, its next load may issue
                xId = 1 - xId;

                for (uint32_t i = 0; i < r; i++) {
                    LocalTensor<float> row = UbView(xf32, rowElems)[i * kPad];
                    // Level-0 isSetMask=false: the Level-2 count form re-emits
                    // set_mask_count + a dynamic set_vector_mask plus a full-mask
                    // restore per call; these read Init's full-mask env instead
                    // (count = kRepeats x 64 lanes is the exact repeat envelope).
                    Mul<float, false>(row, row, UbView(scale_f32, kPad), (uint64_t)-1,
                                      (uint8_t)kRepeats, BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                    PipeBarrier<PIPE_V>();
                    Add<float, false>(row, row, UbView(offset_f32, kPad), (uint64_t)-1,
                                      (uint8_t)kRepeats, BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                    PipeBarrier<PIPE_V>();
                }

                // fp32→fp16(ODD)→int8(RINT) cast chain.
                // ODD rounding keeps the fp16 value on the same side of k.5 as x
                // (k.5 has even mantissa LSB; ODD avoids even LSB), so
                // RINT(ODD(x)) == RINT(x) == RINT(int16(x)) for all int8-range x.
                // This is numerically equivalent to the former three-step chain
                // fp32→int16(RINT)→fp16(ROUND)→int8(RINT) with one fewer vconv.
                // Level-0 isSetMask=false forms (count = exact repeat envelope):
                // rRepeats repeats x 64 lanes = r * kPad elements.
                Cast<half, float, false>(UbView(xf16, rowElems), UbView(xf32, rowElems),
                                         RoundMode::CAST_ODD, (uint64_t)-1, (uint8_t)rRepeats,
                                         UnaryRepeatParams(1, 1, 4, 8));
                PipeBarrier<PIPE_V>();
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0 +
                                            eventId);  // zBufs[eventId] free from prev MTE3
                // (r * kPad / 128) repeats x 128 lanes = r * kPad elements.
                Cast<int8_t, half, false>(UbView(zBufs[eventId], rowElems), UbView(xf16, rowElems),
                                          RoundMode::CAST_RINT, (uint64_t)-1,
                                          (uint8_t)(r * kPad / VECTOR_MAX_NUM_OF_FP16),
                                          UnaryRepeatParams(1, 1, 4, 8));
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0 + eventId);  // zBufs[eventId] ready for MTE3

                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0 + eventId);
                // 2D burst: UB rows padded (srcGap) -> GM rows strided (dstGap);
                // int8 blockLen in 32B blocks.
                DataCopy(GmView(this->outGm + (uint64_t)base * k + kOffset),
                         UbView(zBufs[eventId], rowElems),
                         DataCopyParams(r, kSize / BLOCK_SIZE, (kPad - kSize) / BLOCK_SIZE,
                                        (k - kSize) / BLOCK_SIZE));
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0 + eventId);
                eventId = 1 - eventId;
            }
        }
    }

    __aicore__ inline void SetFlagsMultiRow()
    {
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
    }

    __aicore__ inline void WaitFlagsMultiRow()
    {
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    }

    // ---- single-row path (tileRows == 1: no ping-pong, no batching loop) ----

    __aicore__ inline void TaskTilesInitSingleRow()
    {
        // UB layout (single buffer, no ping-pong, no multi-row arrays):
        //   s_x [kPad] dtype, s_xf32 [kPad] float, s_z [kPad] int8,
        //   s_xf16 [kPad] half, s_scale [kPad] dtype, s_offset [kPad] dtype,
        //   s_scale_f32 [kPad] float, s_offset_f32 [kPad] float
        // Total = (2+4+1+2+2+2+4+4)*kPad = 21*kPad < multi-row minimum 24*kPad
        // Raw __ubuf__ pointers from byte offset 0, rebound at each use site
        // via UbView (kernel_macro.h). No TPipe.
        uintptr_t off = 0;
        this->s_x = reinterpret_cast<__ubuf__ dtype *>(off);
        off += this->kPad * sizeof(dtype);
        this->s_xf32 = reinterpret_cast<__ubuf__ float *>(off);
        off += this->kPad * sizeof(float);
        this->s_z = reinterpret_cast<__ubuf__ int8_t *>(off);
        off += this->kPad * sizeof(int8_t);
        this->s_xf16 = reinterpret_cast<__ubuf__ half *>(off);
        off += this->kPad * sizeof(half);
        this->s_scale = reinterpret_cast<__ubuf__ dtype *>(off);
        off += this->kPad * sizeof(dtype);
        this->s_offset = reinterpret_cast<__ubuf__ dtype *>(off);
        off += this->kPad * sizeof(dtype);
        this->s_scale_f32 = reinterpret_cast<__ubuf__ float *>(off);
        off += this->kPad * sizeof(float);
        this->s_offset_f32 = reinterpret_cast<__ubuf__ float *>(off);
        off += this->kPad * sizeof(float);
        assert(off <= UB_SIZE);
    }

    __aicore__ inline void RunTileByIdxSingleRow(int64_t idx)
    {
        uint64_t rowStart = static_cast<uint64_t>(idx) * this->tileRows;  // == idx
        if (rowStart >= this->m) {
            return;
        }
        const uint32_t row = static_cast<uint32_t>(rowStart);

        assert(this->k % 32 == 0);
        const uint32_t k = (uint32_t)this->k;
        const uint32_t kLoop = this->kLoop;
        const uint32_t kPad = this->kPad;

        // Single row — no ping-pong, no row batching loop.
        // kLoop outer loop remains (k may still exceed one UB chunk).
        for (uint32_t loop = 0; loop < kLoop; loop++) {
            uint32_t kOffset = loop * kPad;
            uint32_t kSize = MIN(kPad, k - kOffset);
            uint32_t kRepeats = kPad / VECTOR_MAX_NUM_OF_FP32;

            // Load scale/offset (shared across all rows, one load per k chunk)
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
            DataCopy(UbView(this->s_scale, kPad), GmView(this->scaleReciprocalGm + kOffset),
                     DataCopyParams(1, kSize * sizeof(dtype) / BLOCK_SIZE, 0, 0));
            DataCopy(UbView(this->s_offset, kPad), GmView(this->offsetGm + kOffset),
                     DataCopyParams(1, kSize * sizeof(dtype) / BLOCK_SIZE, 0, 0));
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
            // Upcast envelope: kRepeats repeats x 64 fp32 lanes = kPad elements.
            ConvertInput(UbView(this->s_scale_f32, kPad), UbView(this->s_scale, kPad), kRepeats);
            ConvertInput(UbView(this->s_offset_f32, kPad), UbView(this->s_offset, kPad), kRepeats);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(EVENT_ID2);

            // Load x (single row, single buffer, 1D DMA)
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            DataCopy(UbView(this->s_x, kPad), GmView(this->inGm + (uint64_t)row * k + kOffset),
                     DataCopyParams(1, kSize * sizeof(dtype) / BLOCK_SIZE, 0, 0));
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            // Envelope: kRepeats repeats x 64 lanes = kPad elements.
            ConvertInput(UbView(this->s_xf32, kPad), UbView(this->s_x, kPad), kRepeats);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);

            // vmul scale, vadd offset (single row, no per-row loop); Level-0
            // isSetMask=false (count = kRepeats x 64 lanes is the exact repeat
            // envelope) reading Init's full-mask env, like the multi-row path.
            Mul<float, false>(UbView(this->s_xf32, kPad), UbView(this->s_xf32, kPad),
                              UbView(this->s_scale_f32, kPad), (uint64_t)-1, (uint8_t)kRepeats,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            PipeBarrier<PIPE_V>();
            Add<float, false>(UbView(this->s_xf32, kPad), UbView(this->s_xf32, kPad),
                              UbView(this->s_offset_f32, kPad), (uint64_t)-1, (uint8_t)kRepeats,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            PipeBarrier<PIPE_V>();

            // fp32→fp16(ODD)→int8(RINT) cast chain (same as multi-row).
            // Level-0 isSetMask=false forms: kRepeats repeats x 64 lanes = kPad
            // elements.
            Cast<half, float, false>(UbView(this->s_xf16, kPad), UbView(this->s_xf32, kPad),
                                     RoundMode::CAST_ODD, (uint64_t)-1, (uint8_t)kRepeats,
                                     UnaryRepeatParams(1, 1, 4, 8));
            PipeBarrier<PIPE_V>();

            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);  // s_z free from prev MTE3
            // (kPad / 128) repeats x 128 lanes = kPad elements.
            Cast<int8_t, half, false>(UbView(this->s_z, kPad), UbView(this->s_xf16, kPad),
                                      RoundMode::CAST_RINT, (uint64_t)-1,
                                      (uint8_t)(kPad / VECTOR_MAX_NUM_OF_FP16),
                                      UnaryRepeatParams(1, 1, 4, 8));
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);

            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(GmView(this->outGm + (uint64_t)row * k + kOffset), UbView(this->s_z, kPad),
                     DataCopyParams(1, kSize * sizeof(int8_t) / BLOCK_SIZE, 0, 0));
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        }
    }

    __aicore__ inline void SetFlagsSingleRow()
    {
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);  // s_x slot ready for first MTE2 load
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);  // s_z slot ready for first V→MTE3 store
        SetFlag<HardEvent::V_MTE2>(EVENT_ID2);  // scale/offset slot ready for first MTE2 load
    }

    __aicore__ inline void WaitFlagsSingleRow()
    {
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }

    // ---- shared members ----
    uint64_t m = 0;
    uint64_t k = 0;
    uint64_t tileRows = 1;
    bool isSingleRow = false;
    // Per-launch group plan + UB layout, derived once in TaskTilesInit.
    uint32_t kLoop = 1;
    uint32_t kPad = 1;
    // GM row addressing goes through GmView views over the raw __gm__ members;
    // the UB members below are raw __ubuf__ pointers bound in TaskTilesInit*Row
    // and rebound at each use site via UbView, so every tensor position stays
    // compile-time (member tensor objects would turn the position into a
    // runtime load and arm --cce-auto-sync around the copy/convert wrappers).
    __gm__ dtype *inGm = nullptr;
    __gm__ dtype *scaleReciprocalGm = nullptr;
    __gm__ dtype *offsetGm = nullptr;
    __gm__ int8_t *outGm = nullptr;

    // ---- multi-row members ----
    uint32_t rows = 1;
    uint32_t rowBufElems = 0;  // rows * kPad, capacity of the [rows, kPad] batch buffers
    __ubuf__ dtype *x1 = nullptr;
    __ubuf__ dtype *x2 = nullptr;
    __ubuf__ float *xf32 = nullptr;
    __ubuf__ int8_t *z1 = nullptr;
    __ubuf__ int8_t *z2 = nullptr;
    __ubuf__ dtype *scale = nullptr;
    __ubuf__ dtype *offset = nullptr;
    __ubuf__ float *scale_f32 = nullptr;
    __ubuf__ float *offset_f32 = nullptr;
    __ubuf__ half *xf16 = nullptr;

    // ---- single-row members ----
    __ubuf__ dtype *s_x = nullptr;
    __ubuf__ float *s_xf32 = nullptr;
    __ubuf__ int8_t *s_z = nullptr;
    __ubuf__ half *s_xf16 = nullptr;
    __ubuf__ dtype *s_scale = nullptr;
    __ubuf__ dtype *s_offset = nullptr;
    __ubuf__ float *s_scale_f32 = nullptr;
    __ubuf__ float *s_offset_f32 = nullptr;
};

#define QUANT_FUNC_DEFINE(dtype)                                                                   \
    extern "C" __global__ __aicore__ void quant_static_##dtype(                                    \
        GM_ADDR in, GM_ADDR scale_reciprocal, GM_ADDR offset, GM_ADDR out, uint32_t m, uint32_t k) \
    {                                                                                              \
        Quant<dtype> op;                                                                           \
        op.Init();                                                                                 \
        op.Run(in, scale_reciprocal, offset, out, m, k);                                           \
    }
#else
#define QUANT_FUNC_DEFINE(dtype)                                                                   \
    extern "C" __global__ __aicore__ void quant_static_##dtype(                                    \
        GM_ADDR in, GM_ADDR scale_reciprocal, GM_ADDR offset, GM_ADDR out, uint32_t m, uint32_t k) \
    {                                                                                              \
    }

#endif
