/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 */
#pragma once
#include "kernel_operator.h"
#include "kernel_macro.h"
#include "group_tile_walker.h"
#define PINGPONG 2
#define AIC_AIV_RATIO 2
// Elements per column tile: the PINGPONG buffer sets (in dtype + f32 tmp + bf16
// out = 8B/elem each) exactly fill the 192KB UB.
#define DEQUANT_N_TILE 12288

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)

template <typename dtype>
class Dequant
{
public:
    // The out side is a fixed bfloat16_t bitstream while the template parameter
    // types only the input side, and the ping-pong UB budget is 2+4+2 B/elem
    // (see DEQUANT_N_TILE above): a non-2-byte dtype mismatches the in/out copy
    // lengths, and one wider than 2 bytes also overflows the 192KB UB.
    static_assert(sizeof(dtype) == 2,
                  "Dequant outputs a fixed bfloat16_t bitstream and budgets its ping-pong UB "
                  "layout at 2+4+2 bytes per element; instantiate only with 2-byte dtypes");

    __aicore__ inline Dequant()
    {
    }

    __aicore__ inline void Init(uint64_t m0 = 1, uint64_t n0 = 0)
    {
        SetAtomicNone();
        set_mask_norm();
        set_vector_mask((uint64_t)-1, (uint64_t)-1);

        this->nTile = DEQUANT_N_TILE;
        this->nPad = ROUND_UP(this->nTile, (VECTOR_MAX_BYTESIZE / sizeof(dtype)));
        this->m0 = m0;
        this->n0 = n0;

        // UB holds six ping-pong segments (in dtype + f32 tmp + bf16 out, two
        // each) laid out from byte offset 0 as raw __ubuf__ pointers (a
        // runtime-indexed LocalTensor array washes the tensor position); use
        // sites rebind nTile-element views via UbView (kernel_macro.h). No
        // TPipe.
        uint32_t inBytes = this->nPad * sizeof(dtype);
        uint32_t tmpBytes = this->nPad * sizeof(float32_t);
        uint32_t outBytes = this->nPad * sizeof(bfloat16_t);
        uint64_t off = 0;
        this->inUbBuf[0] = reinterpret_cast<__ubuf__ dtype *>(off);
        off += inBytes;
        this->inUbBuf[1] = reinterpret_cast<__ubuf__ dtype *>(off);
        off += inBytes;
        this->tmpUbBuf[0] = reinterpret_cast<__ubuf__ float32_t *>(off);
        off += tmpBytes;
        this->tmpUbBuf[1] = reinterpret_cast<__ubuf__ float32_t *>(off);
        off += tmpBytes;
        this->outUbBuf[0] = reinterpret_cast<__ubuf__ bfloat16_t *>(off);
        off += outBytes;
        this->outUbBuf[1] = reinterpret_cast<__ubuf__ bfloat16_t *>(off);
        off += outBytes;
        assert(off <= UB_SIZE);
    }

    __aicore__ inline void SetFlags()
    {
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
    }

    __aicore__ inline int64_t TaskTilesInit(GM_ADDR in, GM_ADDR scale, GM_ADDR out,
                                            GM_ADDR pnumTokens, uint64_t m, uint64_t n,
                                            bool isInFused)
    {
        // out is typed by what the kernel actually stores (bfloat16_t). An
        // absent scale binds the null address and is only read through the
        // view when hasScale is true.
        this->inGmBuf = reinterpret_cast<__gm__ dtype *>(in);
        this->scaleGmBuf = reinterpret_cast<__gm__ float32_t *>(scale);
        this->outGmBuf = reinterpret_cast<__gm__ bfloat16_t *>(out);
        this->m = m;
        this->n = n;
        this->eventId = 0;
        this->hasScale = (scale != nullptr);
        if (pnumTokens != nullptr) {
            GlobalTensor<uint32_t> pnumTokensGm;
            pnumTokensGm.SetGlobalBuffer((__gm__ uint32_t *)pnumTokens);
            uint32_t pnumTokensValue = pnumTokensGm.GetValue(0);
            this->m = pnumTokensValue < m ? pnumTokensValue : m;
        }
        // fusion operator need AIC_tilecount:AIV_tilecount=1:2
        this->isInFused = isInFused;
        if (isInFused) {
            this->mTiles = DIV_ROUND_UP(m, this->m0 * AIC_AIV_RATIO) * AIC_AIV_RATIO;
        } else {
            this->mTiles = DIV_ROUND_UP(this->m, this->m0);
        }

        this->nTiles = this->n0 > 0 ? DIV_ROUND_UP(this->n, this->n0) : 1;
        return static_cast<int64_t>(this->mTiles * this->nTiles);
    }

    // Linear tile index → 2D (mIdx, nIdx): tileIdx = mIdx * nTiles + nIdx
    __aicore__ inline void RunTileByIdx(int64_t idx)
    {
        int64_t mIdx;
        int64_t nIdx;
        if (this->isInFused) {
            int64_t aicIdx = idx >> 1;  // AIC tile linear index (mIdx_aic * nTiles + nIdx)
            int64_t sub = idx & 1;      // which row-half of the AIC m-tile
            mIdx = (aicIdx / this->nTiles) * 2 + sub;
            nIdx = aicIdx % this->nTiles;
        } else {
            mIdx = idx / this->nTiles;
            nIdx = idx % this->nTiles;
        }
        uint32_t rowOffset = static_cast<uint64_t>(mIdx) * this->m0;
        uint32_t colOffset = this->n0 > 0 ? static_cast<uint64_t>(nIdx) * this->n0 : 0;

        if (rowOffset >= this->m || colOffset >= this->n) {  // skip when tile out of range
            return;
        }
        uint32_t actualRows = MIN((this->m - rowOffset), this->m0);
        uint32_t localCols = this->n0 > 0 ? MIN((this->n - colOffset), this->n0) : this->n;

        // Row stride is always this->n (full matrix width in row-major GM layout)
        RunTile(GmView(this->inGmBuf + static_cast<uint64_t>(rowOffset) * this->n + colOffset),
                GmView(this->scaleGmBuf + rowOffset),
                GmView(this->outGmBuf + static_cast<uint64_t>(rowOffset) * this->n + colOffset),
                actualRows, localCols);
    }

    // Row-batched tile processing (any tile: strided or full-width). Column
    // chunks of at most nTile elements; inside a chunk, rows are batched: one
    // 2D DMA per group moves [r, colChunk] — r bursts of colChunk elements,
    // gaps skipping the GM row stride (n - colChunk) and the UB row pad
    // (colsPad - colChunk). Full 256B-aligned chunks have no pad and
    // back-to-back bursts, i.e. one long contiguous transfer. The pad aligns
    // every per-row vector operand to 256B and lets repeats round up over it
    // (pad garbage is converted and scaled but never stored: the store gap
    // skips it). Burst lengths and gaps are byte-granular, so colChunk and
    // (n - colChunk) must be 32B-aligned (all producer shapes are).
    __aicore__ inline void RunTile(const GlobalTensor<dtype> &tileInGm,
                                   const GlobalTensor<float32_t> &tileScaleGm,
                                   const GlobalTensor<bfloat16_t> &tileOutGm, uint32_t localRows,
                                   uint32_t localCols)
    {
        if (localRows == 0 || localCols == 0) {
            return;
        }
        assert(localCols % (BLOCK_SIZE / sizeof(dtype)) == 0 &&
               (this->n - localCols) % (BLOCK_SIZE / sizeof(dtype)) == 0);
        constexpr uint32_t colAlign = VECTOR_MAX_BYTESIZE / sizeof(dtype);
        float scaleValue;
        // Level-0 mask: doc value of the entry-pinned full register
        // (isSetMask=false reads the register, not this argument).
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        uint32_t colOff = 0;
        while (colOff < localCols) {
            uint32_t colRemain = localCols - colOff;
            uint32_t colChunk = colRemain < colAlign
                                    ? colRemain
                                    : MIN(colRemain, this->nTile) / colAlign * colAlign;
            uint32_t colsPad = ROUND_UP(colChunk, colAlign);
            uint32_t rows = MIN(localRows, this->nTile / colsPad);
            uint32_t kRepeats = colsPad / VECTOR_MAX_NUM_OF_FP32;
            uint32_t numGroups = DIV_ROUND_UP(localRows, rows);
            // The 2D bursts below stay inline on purpose: both gaps are only
            // expressible through DataCopyParams fields (blockCount = r bursts,
            // blockLen = row bytes, src/dst gap in 32B blocks), which the
            // contiguous Copy* helpers cannot carry. colChunk and (n -
            // colChunk) must stay 32B-expressible (the %16 contract above).
            uint32_t strideGap = (this->n - colChunk) * sizeof(dtype) / BLOCK_SIZE;  // GM row gap
            uint32_t padGap = (colsPad - colChunk) * sizeof(dtype) / BLOCK_SIZE;     // UB row pad
            for (uint32_t g = 0; g < numGroups; g++) {
                uint32_t base = g * rows;
                uint32_t r = MIN(rows, localRows - base);
                uint32_t rRepeats = r * kRepeats;
                int eventId = this->eventId;
                GlobalTensor<dtype> chunkInGm = tileInGm[(uint64_t)base * this->n + colOff];
                GlobalTensor<bfloat16_t> chunkOutGm = tileOutGm[(uint64_t)base * this->n + colOff];

                // in: GM rows strided (srcGap) -> UB rows padded (dstGap);
                // out: UB rows padded (srcGap) -> GM rows strided (dstGap)
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0 + eventId);
                DataCopy(
                    UbView(this->inUbBuf[eventId], this->nTile), chunkInGm,
                    DataCopyParams(r, colChunk * sizeof(dtype) / BLOCK_SIZE, strideGap, padGap));
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0 + eventId);

                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0 + eventId);
                // rRepeats repeats cover exactly the r rows x colsPad batch,
                // pad columns included: they are converted and scaled but
                // never stored (the store gap skips them).
                ConvertInput(UbView(this->tmpUbBuf[eventId], this->nTile),
                             UbView(this->inUbBuf[eventId], this->nTile), rRepeats);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + eventId);

                if (this->hasScale) {
                    for (uint32_t row = 0; row < r; row++) {
                        scaleValue = tileScaleGm.GetValue(base + row);
                        SetFlag<HardEvent::S_V>(EVENT_ID0);
                        WaitFlag<HardEvent::S_V>(EVENT_ID0);
                        // Per-row scaling: isSetMask=false reads the entry
                        // full mask pin instead of re-emitting the count dance
                        // on every row.
                        Muls<float, false>(
                            UbView(this->tmpUbBuf[eventId], this->nTile)[row * colsPad],
                            UbView(this->tmpUbBuf[eventId], this->nTile)[row * colsPad], scaleValue,
                            fullMask, (uint8_t)kRepeats, UnaryRepeatParams(1, 1, 8, 8));
                    }
                    PipeBarrier<PIPE_V>();
                }

                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0 + eventId);
                ConvertOutput(UbView(this->outUbBuf[eventId], this->nTile),
                              UbView(this->tmpUbBuf[eventId], this->nTile), rRepeats);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0 + eventId);

                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0 + eventId);
                DataCopy(chunkOutGm, UbView(this->outUbBuf[eventId], this->nTile),
                         DataCopyParams(r, colChunk * sizeof(bfloat16_t) / BLOCK_SIZE, padGap,
                                        strideGap));
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0 + eventId);
                this->eventId = 1 - eventId;
            }
            colOff += colChunk;
        }
    }

    __aicore__ inline void WaitFlags()
    {
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    }

    __aicore__ inline void Run(GM_ADDR in, GM_ADDR scale, GM_ADDR out, GM_ADDR pnumTokens,
                               uint64_t m, uint64_t n)
    {
        SetFlags();
        int64_t tiles = TaskTilesInit(in, scale, out, pnumTokens, m, n, false);
        for (int64_t idx = block_idx; idx < tiles; idx += block_num) {
            RunTileByIdx(idx);
        }
        WaitFlags();
    }

    // Grouped-matmul fused mirror, one tile: dequant this AIV's half-row-block
    // of the parent AIC's m0 tile handed out by the shared GroupTileWalker
    // (group_tile_walker.h). The fused shell drives the expert/tile loops and
    // drains the parent's per-tile C2V flag (WaitC2VFlag) BEFORE this call, so
    // the empty-tail skips inside still consume one wait per handed-out tile,
    // matching the AIC's set count. Preconditions: TaskTilesInit has bound the
    // GM buffers and the row stride (n = kN; its flat grid is unused), and the
    // walker was seeded with walkBlockIdx = block_idx (parent AIC of
    // the MIX_AIC_1_2 pair), m0 = the AIC m-tile and n0 = this->n0. The row
    // half is sub = GetSubBlockIdx().
    __aicore__ inline void RunGroupExpertTile(GroupTileWalker &w)
    {
        int64_t parentM0 = w.m0;
        int64_t halfM0 = static_cast<int64_t>(this->m0);
        int64_t n0 = static_cast<int64_t>(this->n0);
        int64_t kN = static_cast<int64_t>(this->n);
        int64_t sub = GetSubBlockIdx();
        // Signed locals: localRows goes negative on tail half-blocks
        // (kM < midx*parentM0 + sub*halfM0 + 1) and must clamp to a skip —
        // as an unsigned it would wrap to a huge row count and the
        // halfM0 clamp would pass it through as an out-of-bounds GM access.
        int64_t rowOffset = w.off + w.midx * parentM0 + sub * halfM0;
        int64_t colOffset = w.nidx * n0;
        int64_t localRows = w.kM - w.midx * parentM0 - sub * halfM0;
        if (localRows > halfM0) {
            localRows = halfM0;
        }
        int64_t localCols = kN - colOffset;
        if (localCols > n0) {
            localCols = n0;
        }
        if (localRows <= 0 || localCols <= 0) {
            return;  // tail half-block fully past kM; the shell's wait consumed the flag
        }
        RunTile(GmView(this->inGmBuf + static_cast<uint64_t>(rowOffset) * kN + colOffset),
                GmView(this->scaleGmBuf + static_cast<uint64_t>(rowOffset)),
                GmView(this->outGmBuf + static_cast<uint64_t>(rowOffset) * kN + colOffset),
                static_cast<uint32_t>(localRows), static_cast<uint32_t>(localCols));
    }

    // Rows per tile. Aim for ~4 tiles per block (grid-stride balance), capped
    // at groupRows — the rows one full 2D batch holds (nTile / colsPad) — so a
    // full tile is exactly one full batch. TP-sharded widths (128..768) give
    // groupRows 16..96, far above what any fixed cap could serve.
    static __aicore__ inline uint64_t PickM0(uint64_t m, uint64_t n)
    {
        constexpr uint64_t colAlign = VECTOR_MAX_BYTESIZE / sizeof(dtype);
        uint64_t colChunk = ROUND_UP(MIN(n, DEQUANT_N_TILE), colAlign);
        uint64_t groupRows = DEQUANT_N_TILE / colChunk;
        uint64_t m0 = DIV_ROUND_UP(m, (uint64_t)block_num * 4);
        return MAX(MIN(m0, groupRows), 1);
    }

private:
    uint64_t m = 0;
    uint64_t n = 0;
    uint64_t m0 = 1;
    uint64_t n0 = 0;
    uint32_t mTiles = 0;
    uint32_t nTiles = 1;
    uint32_t nTile = 0;
    uint32_t nPad = 0;
    bool hasScale = false;
    bool isInFused = false;
    int eventId = 0;
    // GM row addressing goes through GmView views over the raw __gm__ members;
    // the UB members below are raw __ubuf__ pointer arrays (a runtime-indexed
    // LocalTensor array washes the tensor position) rebound at each use site
    // via UbView (kernel_macro.h).
    __gm__ dtype *inGmBuf = nullptr;
    __gm__ float32_t *scaleGmBuf = nullptr;
    __gm__ bfloat16_t *outGmBuf = nullptr;
    __ubuf__ dtype *inUbBuf[PINGPONG] = {nullptr, nullptr};
    __ubuf__ float32_t *tmpUbBuf[PINGPONG] = {nullptr, nullptr};
    __ubuf__ bfloat16_t *outUbBuf[PINGPONG] = {nullptr, nullptr};
};

#define DEQUANT_FUNC_DEFINE(dtype)                                                           \
    extern "C" __global__ __aicore__ void dequant_##dtype(                                   \
        GM_ADDR in, GM_ADDR scale, GM_ADDR out, GM_ADDR pnum_tokens, uint32_t m, uint32_t n) \
    {                                                                                        \
        Dequant<dtype> op;                                                                   \
        op.Init(Dequant<dtype>::PickM0(m, n));                                               \
        op.Run(in, scale, out, pnum_tokens, m, n);                                           \
    }
#else
#define DEQUANT_FUNC_DEFINE(dtype)                                                           \
    extern "C" __global__ __aicore__ void dequant_##dtype(                                   \
        GM_ADDR in, GM_ADDR scale, GM_ADDR out, GM_ADDR pnum_tokens, uint32_t m, uint32_t n) \
    {                                                                                        \
    }
#endif
