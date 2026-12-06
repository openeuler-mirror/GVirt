/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 */
#pragma once
#include "kernel_operator.h"
#include "kernel_macro.h"
#include "quant.h"
#include "kernel_param.h"

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)

// out = int8(x * 127 / absmax(x_row)), scale = absmax(x_row) / 127
// dynamic per-token quantization, [m, k] activation; dtype = float16_t / bfloat16_t
template <typename dtype>
class QuantDyn
{
public:
    __aicore__ inline QuantDyn()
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
    __aicore__ inline int64_t TaskTilesInit(GM_ADDR x, GM_ADDR scales, GM_ADDR z,
                                            GM_ADDR pnumTokens, uint64_t m, uint64_t k,
                                            uint64_t taskRatio = 1)
    {
        this->xGm = reinterpret_cast<__gm__ dtype *>(x);
        this->zGm = reinterpret_cast<__gm__ int8_t *>(z);
        this->scalesGm = reinterpret_cast<__gm__ float *>(scales);
        if (pnumTokens != nullptr) {
            // Raw GM deref (baseline form): the scalar read needs no tensor
            // object, so GetValue's __inout_pipe__ handling never fires.
            uint32_t pnumTokensValue = *((__gm__ uint32_t *)pnumTokens);
            this->m = pnumTokensValue < m ? pnumTokensValue : m;
        } else {
            this->m = m;
        }
        this->k = k;
        this->tileRows = DIV_ROUND_UP(this->m, block_num * taskRatio);
        this->isSingleRow = (this->tileRows == 1);

        constexpr uint32_t align = VECTOR_REPEAT_BYTESIZE / sizeof(dtype);
        uint32_t maxOneRowKTile = ROUND_DOWN((UB_SIZE - 32) / 16, align);
        this->kLoop = DIV_ROUND_UP((uint32_t)k, maxOneRowKTile);
        this->kPad = ROUND_UP(DIV_ROUND_UP((uint32_t)k, this->kLoop), align);

        if (this->isSingleRow) {
            TaskTilesInitSingleRow();
        } else {
            TaskTilesInitMultiRow();
        }
        return static_cast<int64_t>(DIV_ROUND_UP(this->m, this->tileRows));
    }

    __aicore__ inline void RunTileByIdx(int64_t idx)
    {
        if (this->isSingleRow) {
            RunTileByIdxSingleRow(idx);
        } else {
            RunTileByIdxMultiRow(idx);
        }
    }

    // Thin dispatcher: bind + derive tile geometry (pnumTokens is read once
    // inside TaskTilesInit), then grid-stride the tiles. The host launches
    // min(m, aivNum) blocks, so each block runs at most one tile.
    __aicore__ inline void Run(GM_ADDR x, GM_ADDR scale, GM_ADDR out, GM_ADDR pnumTokens,
                               uint32_t m, uint32_t k)
    {
        int64_t tiles = TaskTilesInit(x, scale, out, pnumTokens, m, k);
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
        // rowMax must cover rowAbs (rows * 8 floats = 32*R bytes) and
        // scaleStage (2*R floats = 8*R bytes), totalling 40*R bytes.
        uint32_t rowMax = MAX(1, (UB_SIZE - 4 * this->kPad) / (12 * this->kPad + 40));
        // repeatMax means the max rows AIV can process in one repeat
        uint32_t repeatMax = VECTOR_MAX_REPEAT * VECTOR_MAX_NUM_OF_FP32 / this->kPad;
        this->rows = MIN(MIN(rowMax, repeatMax), (uint32_t)this->tileRows);

        // ** UB layout ** (raw __ubuf__ pointers from byte offset 0; use sites
        // rebind constant-position views via UbView, kernel_macro.h — no
        // TPipe).
        // Per-row items: 12 * rows * kPad
        //   x1,x2 [rows,kPad] dtype, xf32 [rows,kPad] float,
        //   z1,z2 [rows,kPad] int8, xf16 [rows,kPad] half
        // Fixed items: 4 * kPad + 40 * rows
        //   xAbs [kPad] float, rowAbs [rows,8] float (32B slot per row),
        //   scaleStage [2*rows] float
        // The Max instruction requires the rowAbs buffer 32B aligned; every
        // segment start is a kPad-multiple (>= 256B for 2-byte dtypes).
        uintptr_t off = 0;
        this->x1 = reinterpret_cast<__ubuf__ dtype *>(off);
        off += this->rows * this->kPad * sizeof(dtype);
        this->x2 = reinterpret_cast<__ubuf__ dtype *>(off);
        off += this->rows * this->kPad * sizeof(dtype);
        this->xf32 = reinterpret_cast<__ubuf__ float *>(off);
        off += this->rows * this->kPad * sizeof(float);
        this->z1 = reinterpret_cast<__ubuf__ int8_t *>(off);
        off += this->rows * this->kPad * sizeof(int8_t);
        this->z2 = reinterpret_cast<__ubuf__ int8_t *>(off);
        off += this->rows * this->kPad * sizeof(int8_t);
        this->xAbs = reinterpret_cast<__ubuf__ float *>(off);
        off += this->kPad * sizeof(float);
        this->xf16 = reinterpret_cast<__ubuf__ half *>(off);
        off += this->rows * this->kPad * sizeof(half);
        this->rowAbs = reinterpret_cast<__ubuf__ float *>(off);
        off += this->rows * 8 * sizeof(float);
        this->scaleStage = reinterpret_cast<__ubuf__ float *>(off);
        off += 2 * this->rows * sizeof(float);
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
        const uint32_t rowAbsElems = this->rows * 8;
        const uint32_t scaleStageElems = 2 * this->rows;

        __ubuf__ dtype *xBufs[2] = {this->x1, this->x2};
        __ubuf__ int8_t *zBufs[2] = {this->z1, this->z2};
        __ubuf__ float *xf32 = this->xf32;
        __ubuf__ float *xAbs = this->xAbs;
        __ubuf__ half *xf16 = this->xf16;
        __ubuf__ float *rowAbs = this->rowAbs;

        const uint32_t end = start + rowCount;
        int eId = 0;
        int xId = 0;
        // Doc value of the entry-pinned full register for the Level-0
        // isSetMask=false calls below; the 1-lane Max windows pin their own.
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};

        for (uint32_t base = start; base < end; base += rows) {
            uint32_t r = MIN(rows, end - base);

            // ---- phase 1: walk the k chunks, merging each row's chunk
            // absmax into its 32B slot
            for (uint32_t loop = 0; loop < kLoop; loop++) {
                uint32_t kOffset = loop * kPad;
                uint32_t kSize = MIN(kPad, k - kOffset);
                // compute width is kPad, not ROUND_UP(kSize): the whole-group
                // converts below fold [r, kPad] into one contiguous run, which
                // only matches the row-strided layout when every chunk uses
                // the same kPad width (a kSizePad != kPad tail chunk shifts
                // row 1+ by the difference and reads stale tails). The stale
                // lanes beyond kSize never reach ReduceMax (real kSize) or
                // the stores (real kSize bytes).
                uint32_t kRepeats = kPad / VECTOR_MAX_NUM_OF_FP32;

                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0 + xId);  // xBufs[xId] free from prev convert
                // 2D burst: r bursts of kSize elements, GM row gap (k - kSize)
                // and UB row pad (kPad - kSize), both in 32B blocks — the
                // contiguous Copy* helpers cannot express the gaps.
                DataCopy(UbView(xBufs[xId], rowElems),
                         GmView(this->xGm + (uint64_t)base * k + kOffset),
                         DataCopyParams(r, kSize * sizeof(dtype) / BLOCK_SIZE,
                                        (k - kSize) * sizeof(dtype) / BLOCK_SIZE,
                                        (kPad - kSize) * sizeof(dtype) / BLOCK_SIZE));
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0 + xId);

                // whole-group FP16/BF16 -> FP32; the slot is dead right after
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0 + xId);
                // Upcast envelope: r * kRepeats repeats x 64 fp32 lanes =
                // r * kPad elements (full padded batch).
                ConvertInput(UbView(xf32, rowElems), UbView(xBufs[xId], rowElems), r * kRepeats);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + xId);
                xId = 1 - xId;

                for (uint32_t i = 0; i < r; i++) {
                    // Level-0 isSetMask=false (count = kRepeats x 64 lanes is the
                    // exact repeat envelope): reads the full-mask env instead of
                    // re-emitting set_mask_count + a dynamic set_vector_mask + a
                    // full-mask restore.
                    Abs<float, false>(UbView(xAbs, kPad), UbView(xf32, rowElems)[i * kPad],
                                      fullMask, (uint8_t)kRepeats, UnaryRepeatParams(1, 1, 8, 8));
                    PipeBarrier<PIPE_V>();
                    ReduceMax(UbView(xAbs, kPad), UbView(xAbs, kPad), kSize);
                    // move the scalar result to rowAbs[i]: ReduceMax's dst needs a k-sized
                    // scratch, so reduce in place; chunk 0 copies lane 0 into the slot
                    // with a lane-0-only Max, later chunks merge into it. Explicit
                    // 1-lane mask window (bit-mask register, normal mode) around a
                    // Level-0 isSetMask=false Max; ResetMask restores the full-mask
                    // env the neighbouring isSetMask=false calls read.
                    SetMask(1);
                    if (loop == 0) {
                        Max<float, false>(UbView(rowAbs, rowAbsElems)[i * 8], UbView(xAbs, kPad),
                                          UbView(xAbs, kPad), fullMask, (uint8_t)1,
                                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                    } else {
                        Max<float, false>(UbView(rowAbs, rowAbsElems)[i * 8],
                                          UbView(rowAbs, rowAbsElems)[i * 8], UbView(xAbs, kPad),
                                          fullMask, (uint8_t)1,
                                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                    }
                    ResetMask();
                    PipeBarrier<PIPE_V>();
                }
            }
            SetFlag<HardEvent::V_S>(EVENT_ID0);  // absmax table visible to S
            WaitFlag<HardEvent::V_S>(EVENT_ID0);

            // S: all scales at once; stage [0,r) = scale (absmax/127),
            // [rows, rows+r) = 127/absmax for phase 2 re-scale
            for (uint32_t i = 0; i < r; i++) {
                // Raw UB deref: GetValue's __inout_pipe__(S) adds implicit
                // per-read pipe handling; the V_S pair above orders the rowAbs
                // Max results.
                float absmax = *(this->rowAbs + i * 8);
                *(this->scaleStage + i) = absmax / float(127);
                *(this->scaleStage + this->rows + i) = float(127) / absmax;
            }
            SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
            // r * sizeof(float) bytes in one b32-granularity burst (Ext params
            // keep the uint32 byte length of the legacy align_b32 call).
            DataCopyPad(GmView(this->scalesGm + base), UbView(this->scaleStage, scaleStageElems),
                        DataCopyExtParams(1, r * sizeof(float), 0, 0, 0));
            SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);  // also gates V issue: scaleStage consumed

            // ---- phase 2: rescale and emit, chunk by chunk. KLoop == 1
            // keeps xf32 resident from phase 1 — no re-read; wider k
            // reloads each chunk.
            for (uint32_t loop = 0; loop < kLoop; loop++) {
                uint32_t kOffset = loop * kPad;
                uint32_t kSize = MIN(kPad, k - kOffset);
                // kPad compute width, like phase 1 (same layout invariant)
                uint32_t kRepeats = kPad / VECTOR_MAX_NUM_OF_FP32;

                if (kLoop > 1) {
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0 + xId);
                    // 2D burst: r bursts of kSize elements, mirrored gaps.
                    DataCopy(UbView(xBufs[xId], rowElems),
                             GmView(this->xGm + (uint64_t)base * k + kOffset),
                             DataCopyParams(r, kSize * sizeof(dtype) / BLOCK_SIZE,
                                            (k - kSize) * sizeof(dtype) / BLOCK_SIZE,
                                            (kPad - kSize) * sizeof(dtype) / BLOCK_SIZE));
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0 + xId);
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0 + xId);
                    // Upcast envelope: r * kPad elements.
                    ConvertInput(UbView(xf32, rowElems), UbView(xBufs[xId], rowElems),
                                 r * kRepeats);
                    PipeBarrier<PIPE_V>();
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + xId);
                    xId = 1 - xId;
                }

                // per-row re-scale from the (resident or reloaded) xf32 chunk, then
                // fp32→fp16(ODD)→int8(RINT) cast chain
                for (uint32_t i = 0; i < r; i++) {
                    // Raw UB deref: scaleStage was written by same-pipe (S)
                    // scalar stores and the MTE3_S wait above, so in-order S
                    // pipe covers this read; GetValue's __inout_pipe__(S)
                    // overhead drops out.
                    float scaleRec = *(this->scaleStage + this->rows + i);
                    // Level-0 isSetMask=false (count = kRepeats x 64 lanes is the
                    // exact repeat envelope): reads the full-mask env instead of
                    // the Level-2 count form's per-call mask dance.
                    Muls<float, false>(UbView(xf32, rowElems)[i * kPad],
                                       UbView(xf32, rowElems)[i * kPad], scaleRec, fullMask,
                                       (uint8_t)kRepeats, UnaryRepeatParams(1, 1, 8, 8));
                    PipeBarrier<PIPE_V>();
                }
                // Level-0 isSetMask=false forms (count = exact repeat envelope):
                // r * kRepeats repeats x 64 lanes = r * kPad elements.
                Cast<half, float, false>(UbView(xf16, rowElems), UbView(xf32, rowElems),
                                         RoundMode::CAST_ODD, fullMask, (uint8_t)(r * kRepeats),
                                         UnaryRepeatParams(1, 1, 4, 8));
                PipeBarrier<PIPE_V>();
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0 + eId);  // zBufs[eId] free from prev MTE3
                // (r * kPad / 128) repeats x 128 lanes = r * kPad elements.
                Cast<int8_t, half, false>(UbView(zBufs[eId], rowElems), UbView(xf16, rowElems),
                                          RoundMode::CAST_RINT, fullMask,
                                          (uint8_t)(r * kPad / VECTOR_MAX_NUM_OF_FP16),
                                          UnaryRepeatParams(1, 1, 4, 8));
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0 + eId);  // zBufs[eId] ready for MTE3

                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0 + eId);
                // z chunk [r, kSize] UB -> GM (2D burst, mirrored gaps);
                // int8 blockLen in 32B blocks.
                DataCopy(GmView(this->zGm + (uint64_t)base * k + kOffset),
                         UbView(zBufs[eId], rowElems),
                         DataCopyParams(r, kSize / BLOCK_SIZE, (kPad - kSize) / BLOCK_SIZE,
                                        (k - kSize) / BLOCK_SIZE));

                SetFlag<HardEvent::MTE3_V>(EVENT_ID0 + eId);
                eId = 1 - eId;
            }
        }
    }

    __aicore__ inline void SetFlagsMultiRow()
    {
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
    }

    __aicore__ inline void WaitFlagsMultiRow()
    {
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    }

    // ---- single-row path (tileRows == 1: no ping-pong, no batching, ----
    // ---- S-pipe scalar optimization: scaleRec as float, not UB array) ----

    __aicore__ inline void TaskTilesInitSingleRow()
    {
        // UB layout (single buffer, no ping-pong, no multi-row arrays):
        //   s_x [kPad] dtype, s_xf32 [kPad] float, s_z [kPad] int8,
        //   s_xf16 [kPad] half, s_xAbs [kPad] float, s_scaleUbuf [8] float (32B aligned)
        // Total = (2+4+1+2+4)*kPad + 32  <  multi-row minimum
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
        this->s_xAbs = reinterpret_cast<__ubuf__ float *>(off);
        off += this->kPad * sizeof(float);
        // 32B-aligned for the b32-granularity scale DMA (DataCopyPad below)
        off = ROUND_UP(off, 32);
        this->s_scaleUbuf = reinterpret_cast<__ubuf__ float *>(off);
        off += 8 * sizeof(float);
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
        // Doc value of the entry-pinned full register for the Level-0
        // isSetMask=false calls below; the 1-lane Max window pins its own.
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};

        // ---- phase 1: walk k chunks, merge absmax into s_scaleUbuf[0] ----
        // s_xAbs is ReduceMax scratch (overwritten each chunk); s_scaleUbuf
        // is the persistent accumulator (unused until phase 1 finishes).
        for (uint32_t loop = 0; loop < kLoop; loop++) {
            uint32_t kOffset = loop * kPad;
            uint32_t kSize = MIN(kPad, k - kOffset);
            uint32_t kRepeats = kPad / VECTOR_MAX_NUM_OF_FP32;

            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            // Single burst, no gaps: kSize elements (kSize * sizeof(dtype)
            // is 32B-aligned since the host rejects ragged k).
            DataCopy(UbView(this->s_x, kPad), GmView(this->xGm + (uint64_t)row * k + kOffset),
                     kSize);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            // Upcast envelope: kRepeats repeats x 64 lanes = kPad elements.
            ConvertInput(UbView(this->s_xf32, kPad), UbView(this->s_x, kPad), kRepeats);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);

            // Abs → ReduceMax (result in s_xAbs[0]) → merge into s_scaleUbuf[0]
            // Level-0 isSetMask=false (count = kRepeats x 64 lanes is the exact
            // repeat envelope): reads the full-mask env instead of re-emitting
            // set_mask_count + a dynamic set_vector_mask + a full-mask restore.
            Abs<float, false>(UbView(this->s_xAbs, kPad), UbView(this->s_xf32, kPad), fullMask,
                              (uint8_t)kRepeats, UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();
            ReduceMax(UbView(this->s_xAbs, kPad), UbView(this->s_xAbs, kPad), kSize);
            // lane-0-only Max (scalar merge into the slot): explicit 1-lane mask
            // window around a Level-0 isSetMask=false Max, then ResetMask
            // restores the full-mask env the neighbouring isSetMask=false
            // calls read.
            SetMask(1);
            if (loop == 0) {
                Max<float, false>(UbView(this->s_scaleUbuf, 8), UbView(this->s_xAbs, kPad),
                                  UbView(this->s_xAbs, kPad), fullMask, (uint8_t)1,
                                  BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            } else {
                Max<float, false>(UbView(this->s_scaleUbuf, 8), UbView(this->s_scaleUbuf, 8),
                                  UbView(this->s_xAbs, kPad), fullMask, (uint8_t)1,
                                  BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            }
            ResetMask();
            PipeBarrier<PIPE_V>();
        }

        // V→S: absmax scalar visible to S pipe
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);

        // ---- S pipe: compute scale and scaleRec as scalars ----
        // scale = absmax / 127 → overwrite s_scaleUbuf[0] for MTE3 DMA to GM
        // (PIPE_S direct GM write is unreliable on 910B for small data).
        // scaleRec = 127 / absmax → kept as S-pipe scalar, passed to Muls.
        // Raw UB deref: GetValue's __inout_pipe__(S) adds implicit per-read pipe
        // handling; the V_S pair above orders the s_scaleUbuf Max result.
        float absmax = *(this->s_scaleUbuf);
        float scale = absmax / float(127);
        this->s_scaleRec = float(127) / absmax;
        *(this->s_scaleUbuf) = scale;

        // S→MTE3: DMA scale to GM (one float in one b32-granularity burst)
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        DataCopyPad(GmView(this->scalesGm + row), UbView(this->s_scaleUbuf, 8),
                    DataCopyExtParams(1, sizeof(float), 0, 0, 0));
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);  // gates V: scale DMA done

        // ---- phase 2: rescale and emit ----
        for (uint32_t loop = 0; loop < kLoop; loop++) {
            uint32_t kOffset = loop * kPad;
            uint32_t kSize = MIN(kPad, k - kOffset);
            uint32_t kRepeats = kPad / VECTOR_MAX_NUM_OF_FP32;

            if (kLoop > 1) {
                // Reload x chunk (kLoop==1: xf32 still resident from phase 1)
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                DataCopy(UbView(this->s_x, kPad), GmView(this->xGm + (uint64_t)row * k + kOffset),
                         kSize);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                // Upcast envelope: kPad elements.
                ConvertInput(UbView(this->s_xf32, kPad), UbView(this->s_x, kPad), kRepeats);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            }

            // Single-row Muls with scalar scaleRec (S→V sync for scalar visibility)
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
            // Level-0 isSetMask=false (count = kRepeats x 64 lanes is the exact
            // repeat envelope): reads the full-mask env, like the multi-row path.
            Muls<float, false>(UbView(this->s_xf32, kPad), UbView(this->s_xf32, kPad),
                               this->s_scaleRec, fullMask, (uint8_t)kRepeats,
                               UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();

            // fp32→fp16(ODD)→int8(RINT) cast chain (same as multi-row)
            // Level-0 isSetMask=false forms: kRepeats repeats x 64 lanes = kPad
            // elements.
            Cast<half, float, false>(UbView(this->s_xf16, kPad), UbView(this->s_xf32, kPad),
                                     RoundMode::CAST_ODD, fullMask, (uint8_t)kRepeats,
                                     UnaryRepeatParams(1, 1, 4, 8));
            PipeBarrier<PIPE_V>();

            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            // (kPad / 128) repeats x 128 lanes = kPad elements.
            Cast<int8_t, half, false>(
                UbView(this->s_z, kPad), UbView(this->s_xf16, kPad), RoundMode::CAST_RINT, fullMask,
                (uint8_t)(kPad / VECTOR_MAX_NUM_OF_FP16), UnaryRepeatParams(1, 1, 4, 8));
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);

            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(GmView(this->zGm + (uint64_t)row * k + kOffset), UbView(this->s_z, kPad),
                     kSize);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        }
    }

    __aicore__ inline void SetFlagsSingleRow()
    {
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }

    __aicore__ inline void WaitFlagsSingleRow()
    {
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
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
    __gm__ dtype *xGm = nullptr;
    __gm__ int8_t *zGm = nullptr;
    __gm__ float *scalesGm = nullptr;

    // ---- multi-row members ----
    uint32_t rows = 1;
    uint32_t rowBufElems = 0;  // rows * kPad, capacity of the [rows, kPad] batch buffers
    __ubuf__ dtype *x1 = nullptr;
    __ubuf__ dtype *x2 = nullptr;
    __ubuf__ float *xf32 = nullptr;
    __ubuf__ int8_t *z1 = nullptr;
    __ubuf__ int8_t *z2 = nullptr;
    __ubuf__ float *xAbs = nullptr;
    __ubuf__ half *xf16 = nullptr;
    __ubuf__ float *rowAbs = nullptr;
    __ubuf__ float *scaleStage = nullptr;

    // ---- single-row members ----
    __ubuf__ dtype *s_x = nullptr;
    __ubuf__ float *s_xf32 = nullptr;
    __ubuf__ int8_t *s_z = nullptr;
    __ubuf__ half *s_xf16 = nullptr;
    __ubuf__ float *s_xAbs = nullptr;
    __ubuf__ float *s_scaleUbuf = nullptr;  // 32B-aligned, 1 float repack for MTE3 DMA
    float s_scaleRec = 0.0f;                // S-pipe scalar, passed directly to Muls
};

#define QUANT_DYN_FUNC_DEFINE(dtype)                                                         \
    extern "C" __global__ __aicore__ void quant_dynamic_##dtype(                             \
        GM_ADDR in, GM_ADDR scale, GM_ADDR out, GM_ADDR pnum_tokens, uint32_t m, uint32_t k) \
    {                                                                                        \
        QuantDyn<dtype> op;                                                                  \
        op.Init();                                                                           \
        op.Run(in, scale, out, pnum_tokens, m, k);                                           \
    }
#else
#define QUANT_DYN_FUNC_DEFINE(dtype)                                                         \
    extern "C" __global__ __aicore__ void quant_dynamic_##dtype(                             \
        GM_ADDR in, GM_ADDR scale, GM_ADDR out, GM_ADDR pnum_tokens, uint32_t m, uint32_t k) \
    {                                                                                        \
    }

#endif
