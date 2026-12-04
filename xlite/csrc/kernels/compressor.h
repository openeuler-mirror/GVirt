/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
 * FITNESS FOR A PARTICULAR PURPOSE.
 * ===============================================================================
 *
 * DeepSeek-V4 KV Compressor fused kernel (multi-batch). Mirrors deepseek_v4.py
 * Compressor.forward after wkv/wgate GEMMs: overlap_transform + softmax-gated
 * weighted sum + RMSNorm + rotary + compressed KV cache write. Cores stride the
 * global compressed-block index (totalBlockIdx % block_num == block_idx); each
 * core also runs norm/rope on its rows — no cross-core sync.
 *
 * Args (see signature for GM_ADDR types):
 *   kv/score    : [batchedTokens, coff*head_dim] fp32
 *   ape         : [ratio, coff*head_dim]  (null => raw score, no +ape)
 *   norm        : [head_dim]              (null => skip norm)
 *   freqs       : [max_seq_len, rope_head_dim/2] complex64 (null => skip rope+cache)
 *   weightedSum : [nTotalBlocks, head_dim] scratch GM
 *   compressPositions/compressSlotMapping : [nTotalBlocks] — COMPRESSED-token space
 *   state       : [blocks, block_size, 1, 2*coff*head_dim] fp32 (decode state)
 *   stateSlotMapping/stateBlockTable : paged state-cache addressing (spill/decode)
 */
#pragma once
#include "kernel_operator.h"
#include "kernel_macro.h"
#include "kernel_param.h"
#include "norm.h"
#include "rope_complex_and_cache.h"

using namespace AscendC;

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)

#define SPILL_ROWS 4  // max rows per batched run
// Spill prefill tokens into `state`: state[slot] = [kv | score+ape]. Per request
// spill the tail [cutoff,absEnd) (never compressed); under overlap also the last
// full window [cutoff-ratio,cutoff). Score stored WITH ape (decode reads as-is).
// Cores stride over requests. Runs of consecutive slots (capped at SPILL_ROWS):
// MTE2 loads, V computes score+ape, MTE3 stores; split at state-block boundaries
// (2D copies need continuity); PING-PONG halves (fill k+1 while computing k).
//
// State slot = FLAT id = blockId*stateBlockSize + rowInBlock via stateBlockTable.
// Multi-row copies split at block boundaries (rows may span non-adjacent blocks).
// Table entry 0 = UNALLOCATED sentinel: writes skipped, reads unguarded (stale).
__aicore__ inline uint32_t state_block_id(__gm__ const uint32_t *stateBlockTable,
                                          uint32_t maxStateBlocks, uint32_t stateBlockSize,
                                          uint32_t b, uint32_t slot)
{
    // maxStateBlocks==1 (ring state, V4.1): single page per request, force col=0;
    // slot/stateBlockSize would OOB into adjacent requests' pages. maxStateBlocks>1
    // (paged, V4): keep the multi-block column lookup. Row wrap (slot%stateBlockSize)
    // is the caller's rowInBlock.
    uint32_t col = (maxStateBlocks == 1) ? 0u : (slot / stateBlockSize);
    GlobalTensor<uint32_t> table;
    table.SetGlobalBuffer((__gm__ uint32_t *)stateBlockTable);
    return table.GetValue((uint64_t)b * maxStateBlocks + col);
}

__aicore__ inline __gm__ float *state_row_addr(__gm__ float *state,
                                               __gm__ const uint32_t *stateBlockTable,
                                               uint32_t maxStateBlocks, uint32_t stateBlockSize,
                                               uint64_t stateCacheStrideDim0,
                                               uint32_t stateRowFloats, uint32_t b, uint32_t slot)
{
    uint32_t blockId = state_block_id(stateBlockTable, maxStateBlocks, stateBlockSize, b, slot);
    uint32_t rowInBlock = slot % stateBlockSize;
    return state + (uint64_t)blockId * stateCacheStrideDim0 + (uint64_t)rowInBlock * stateRowFloats;
}

// Max consecutive rows from `slot` within one block and `limit` (2D copies need continuity).
__aicore__ inline uint32_t state_rows_in_block(uint32_t slot, uint32_t stateBlockSize,
                                               uint32_t limit)
{
    uint32_t inBlock = stateBlockSize - slot % stateBlockSize;
    return inBlock < limit ? inBlock : limit;
}

// Spill a prefill request's tail window to streaming state (kv raw, score+ape) so the
// next chunk's load_window (abs<cached) finds it. Spill range [spillBeginAbs, absEnd):
//   * overlap & cutoff>=ratio+cached: last full window [cutoff-ratio, cutoff) + tail
//     remainder [cutoff, absEnd) (window-row scores already +ape at spill time).
//   * non-overlap: tail remainder [cutoff, absEnd) (== whole qlen when cutoff==cached,
//     a short prefill segment with no completed ratio window, nTotalBlocks=0).
// Rows addressed by stateSlotMapping (host-built, prefill only). Decode (qLen==1) is
// skipped: its spill range is empty and the decode token's state write goes through
// compressor_decode_token_state (by absolute pos).
__aicore__ inline void compressor_spill_prefill_to_state(
    __gm__ float *gmKv, __gm__ float *gmScore, __gm__ const float *ape, __gm__ float *state,
    __gm__ const uint32_t *stateSlotMapping, __gm__ const int32_t *queryStartLoc,
    __gm__ const int32_t *queryLens, __gm__ const int32_t *cachedLens, uint32_t batch,
    uint32_t ratio, uint32_t overlap, uint32_t head_dim, uint32_t full_dim,
    __gm__ const uint32_t *stateBlockTable, uint32_t maxStateBlocks, uint32_t stateBlockSize,
    uint64_t stateCacheStrideDim0)
{
    const uint32_t blockNum = block_num;
    const uint32_t blockIdx = block_idx;
    const uint32_t coff = 1 + overlap;
    const uint32_t rowFloats = coff * head_dim;     // one half-row (kv or score)
    const uint32_t stateRowFloats = 2 * rowFloats;  // [kv | score] per state slot
    constexpr int calcPad = VECTOR_MAX_BYTESIZE / sizeof(float);

    const uint32_t rowStride = ROUND_UP(rowFloats, calcPad);
    // Ping-pong halves stay raw __ubuf__ pointers (a6d shape): a LocalTensor
    // array element picked by the runtime `curr` washes its position, which
    // keeps the DataCopy position dispatch alive and arms --cce-auto-sync
    // around every copy. Use sites re-bind constant-position views (UbView,
    // kernel_macro.h).
    const uint32_t bufElems = SPILL_ROWS * rowStride;
    uint64_t off = 0;
    __ubuf__ float *kvUb0 = reinterpret_cast<__ubuf__ float *>(off);
    off += SPILL_ROWS * rowStride * sizeof(float);
    __ubuf__ float *kvUb1 = reinterpret_cast<__ubuf__ float *>(off);
    off += SPILL_ROWS * rowStride * sizeof(float);
    __ubuf__ float *kvUb[2] = {kvUb0, kvUb1};
    __ubuf__ float *scoreUb0 = reinterpret_cast<__ubuf__ float *>(off);
    off += SPILL_ROWS * rowStride * sizeof(float);
    __ubuf__ float *scoreUb1 = reinterpret_cast<__ubuf__ float *>(off);
    off += SPILL_ROWS * rowStride * sizeof(float);
    __ubuf__ float *scoreUb[2] = {scoreUb0, scoreUb1};
    __ubuf__ float *apeUb0 = reinterpret_cast<__ubuf__ float *>(off);
    off += SPILL_ROWS * rowStride * sizeof(float);
    __ubuf__ float *apeUb1 = reinterpret_cast<__ubuf__ float *>(off);
    off += SPILL_ROWS * rowStride * sizeof(float);
    __ubuf__ float *apeUb[2] = {apeUb0, apeUb1};
    __ubuf__ float *scoreOutUb0 = reinterpret_cast<__ubuf__ float *>(off);
    off += SPILL_ROWS * rowStride * sizeof(float);
    __ubuf__ float *scoreOutUb1 = reinterpret_cast<__ubuf__ float *>(off);
    off += SPILL_ROWS * rowStride * sizeof(float);
    __ubuf__ float *scoreOutUb[2] = {scoreOutUb0, scoreOutUb1};
    LocalTensor<float> calcUb(TPosition::VECCALC, (uint32_t)off, SPILL_ROWS * rowStride);
    off += SPILL_ROWS * rowStride * sizeof(float);
    assert(off <= UB_SIZE);

    const uint32_t kvBlk = rowFloats * sizeof(float) / BLOCK_SIZE;  // 32B units per half-row
    const uint32_t repeat = DIV_ROUND_UP(rowFloats, calcPad);       // vadd repeats per half-row
    const uint32_t gmTokStride = full_dim * sizeof(float) / BLOCK_SIZE - kvBlk;
    const uint32_t ubHalfStride = rowStride * sizeof(float) / BLOCK_SIZE - kvBlk;
    const uint32_t gmStateGap = stateRowFloats * sizeof(float) / BLOCK_SIZE - kvBlk;
    // Level-0 env for the run-loop Add below: the tiled compress pass may have
    // left a partial slice window in the register, so pin the full mask here
    // (the count form this Add replaces washed it per call).
    set_mask_norm();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);
    uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};

    // GM bases: one SetGlobalBuffer each; state rows re-bind per store (the
    // block-table lookup makes their addresses dynamic). ape may be a null base —
    // it is only dereferenced under the matching null guard.
    GlobalTensor<float> kvGm;
    kvGm.SetGlobalBuffer(gmKv);
    GlobalTensor<float> scoreGm;
    scoreGm.SetGlobalBuffer(gmScore);
    GlobalTensor<float> apeGm;
    apeGm.SetGlobalBuffer((__gm__ float *)ape);
    GlobalTensor<uint32_t> ssmGm;
    ssmGm.SetGlobalBuffer((__gm__ uint32_t *)stateSlotMapping);
    GlobalTensor<int32_t> qStartGm;
    qStartGm.SetGlobalBuffer((__gm__ int32_t *)queryStartLoc);
    GlobalTensor<int32_t> qLensGm;
    qLensGm.SetGlobalBuffer((__gm__ int32_t *)queryLens);
    GlobalTensor<int32_t> cachedGm;
    cachedGm.SetGlobalBuffer((__gm__ int32_t *)cachedLens);

    SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    int curr = 0;  // ping-pong half: 0/1
    for (uint32_t batchIdx = blockIdx; batchIdx < batch; batchIdx += blockNum) {
        uint32_t qLen = (uint32_t)qLensGm.GetValue(batchIdx);
        uint32_t qStart = (uint32_t)qStartGm.GetValue(batchIdx);
        uint32_t cachedLen = (uint32_t)cachedGm.GetValue(batchIdx);
        uint32_t absEnd = cachedLen + qLen;        // absolute end position
        uint32_t cutoff = absEnd / ratio * ratio;  // last full-window boundary
        uint32_t spillBeginAbs = cutoff;           // tail start
        if (overlap && cutoff >= ratio + cachedLen) {
            spillBeginAbs = cutoff - ratio;  // include last window
        }
        if (spillBeginAbs < cachedLen) {
            spillBeginAbs = cachedLen;  // clip to this request
        }
        // Skip decode (qLen==1): spill range is empty on a compress step (cutoff==absEnd),
        // and the host zeros stateSlotMapping for decode rows (0 = unallocated sentinel) —
        // touching it here is UB. The decode token's state write is done by
        // compressor_decode_token_state (by ABSOLUTE pos, see below).
        if (qLen == 1) {
            continue;
        }
        uint32_t spillBegin = qStart + (spillBeginAbs - cachedLen);
        uint32_t spillEnd = qStart + qLen;
        // Runs of consecutive slots capped at SPILL_ROWS and block boundaries.
        for (uint32_t tok = spillBegin; tok < spillEnd;) {
            uint32_t firstSlot = ssmGm.GetValue(tok);
            uint32_t rows = 1;
            while (rows < SPILL_ROWS && tok + rows < spillEnd &&
                   ssmGm.GetValue(tok + rows) == firstSlot + rows) {
                rows++;
            }
            rows = state_rows_in_block(firstSlot, stateBlockSize, rows);
            __gm__ float *dstRow =
                state_row_addr(state, stateBlockTable, maxStateBlocks, stateBlockSize,
                               stateCacheStrideDim0, stateRowFloats, batchIdx, firstSlot);
            GlobalTensor<float> dstRowGm;  // state row view; re-bound per store
            const bool blockAllocated = state_block_id(stateBlockTable, maxStateBlocks,
                                                       stateBlockSize, batchIdx, firstSlot) != 0;
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0 + curr);
            DataCopy(UbView(kvUb[curr], bufElems), kvGm[(uint64_t)tok * full_dim],
                     DataCopyParams((uint16_t)rows, (uint16_t)kvBlk, (uint16_t)gmTokStride,
                                    (uint16_t)ubHalfStride));
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0 + curr);
            WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0 + curr);
            if (blockAllocated) {
                dstRowGm.SetGlobalBuffer(dstRow);
                DataCopy(dstRowGm, UbView(kvUb[curr], bufElems),
                         DataCopyParams((uint16_t)rows, (uint16_t)kvBlk, (uint16_t)ubHalfStride,
                                        (uint16_t)gmStateGap));
            }
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0 + curr);

            // score half: load score + ape, vadd into calc half, store from it.
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);
            DataCopy(UbView(scoreUb[curr], bufElems), scoreGm[(uint64_t)tok * full_dim],
                     DataCopyParams((uint16_t)rows, (uint16_t)kvBlk, (uint16_t)gmTokStride,
                                    (uint16_t)ubHalfStride));
            // ape row = abs pos % ratio; run splits at ratio wrap. Skipped when null.
            if (ape != nullptr) {
                uint32_t apeRow0 = (cachedLen + (tok - qStart)) % ratio;
                if (apeRow0 + rows <= ratio) {
                    DataCopy(UbView(apeUb[curr], bufElems), apeGm[(uint64_t)apeRow0 * full_dim],
                             DataCopyParams((uint16_t)rows, (uint16_t)kvBlk, (uint16_t)gmTokStride,
                                            (uint16_t)ubHalfStride));
                } else {
                    uint32_t wrap = ratio - apeRow0;
                    DataCopy(UbView(apeUb[curr], bufElems), apeGm[(uint64_t)apeRow0 * full_dim],
                             DataCopyParams((uint16_t)wrap, (uint16_t)kvBlk, (uint16_t)gmTokStride,
                                            (uint16_t)ubHalfStride));
                    DataCopy(UbView(apeUb[curr], bufElems)[wrap * rowStride], apeGm,
                             DataCopyParams((uint16_t)(rows - wrap), (uint16_t)kvBlk,
                                            (uint16_t)gmTokStride, (uint16_t)ubHalfStride));
                }
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);
            if (ape != nullptr) {
                // Full envelope (rows*repeat*64 fp32 lanes); isSetMask=false reads
                // the entry-pinned full mask.
                Add<float, false>(calcUb, UbView(scoreUb[curr], bufElems),
                                  UbView(apeUb[curr], bufElems), fullMask, (uint8_t)(rows * repeat),
                                  BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            } else {
                DataCopy(calcUb, UbView(scoreUb[curr], bufElems),
                         DataCopyParams((uint16_t)rows, (uint16_t)kvBlk, (uint16_t)ubHalfStride,
                                        (uint16_t)ubHalfStride));
            }
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID2 + curr);
            DataCopy(UbView(scoreOutUb[curr], bufElems), calcUb,
                     DataCopyParams((uint16_t)rows, (uint16_t)kvBlk, (uint16_t)ubHalfStride,
                                    (uint16_t)ubHalfStride));
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE3>(EVENT_ID2 + curr);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID2 + curr);
            if (blockAllocated) {
                dstRowGm.SetGlobalBuffer(dstRow + rowFloats);
                DataCopy(dstRowGm, UbView(scoreOutUb[curr], bufElems),
                         DataCopyParams((uint16_t)rows, (uint16_t)kvBlk, (uint16_t)ubHalfStride,
                                        (uint16_t)gmStateGap));
            }
            SetFlag<HardEvent::MTE3_V>(EVENT_ID2 + curr);
            curr = 1 - curr;
            tok += rows;
        }
    }
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
}

// Writes each decode request's single token (qLen==1) to state at its ABSOLUTE
// pos (cachedLens[b]) — kv raw, score+ape — so the next step's window read
// (load_window, abs<cached) finds it. Addressed by pos (not stateSlotMapping),
// matching the host's per-token convention. Skips prefill (qLen>1) — spill_remainder
// handles those.
__aicore__ inline void compressor_decode_token_state(
    __gm__ float *gmKv, __gm__ float *gmScore, __gm__ const float *ape, __gm__ float *state,
    __gm__ const int32_t *queryStartLoc, __gm__ const int32_t *queryLens,
    __gm__ const int32_t *cachedLens, uint32_t batch, uint32_t ratio, uint32_t overlap,
    uint32_t head_dim, uint32_t full_dim, __gm__ const uint32_t *stateBlockTable,
    uint32_t maxStateBlocks, uint32_t stateBlockSize, uint64_t stateCacheStrideDim0)
{
    const uint32_t blockNum = block_num;
    const uint32_t blockIdx = block_idx;
    const uint32_t stateRowFloats = 2 * full_dim;
    constexpr int calcPad = VECTOR_MAX_BYTESIZE / sizeof(float);
    const uint32_t repeat = DIV_ROUND_UP(full_dim, calcPad);
    const uint32_t tokBlk = full_dim * sizeof(float) / BLOCK_SIZE;
    // Level-0 env for the request-loop Add below: the tiled compress pass may
    // have left a partial slice window in the register, so pin the full mask
    // here (the count form this Add replaces washed it per call).
    set_mask_norm();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);
    uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};

    uint64_t off = 0;
    // Raw __ubuf__ ping-pong pointers (a6d shape); use sites re-bind
    // constant-position views (UbView) so the DataCopy dispatch folds.
    __ubuf__ float *kvUb0 = reinterpret_cast<__ubuf__ float *>(off);
    off += full_dim * sizeof(float);
    __ubuf__ float *kvUb1 = reinterpret_cast<__ubuf__ float *>(off);
    off += full_dim * sizeof(float);
    __ubuf__ float *kvUb[2] = {kvUb0, kvUb1};
    __ubuf__ float *scoreUb0 = reinterpret_cast<__ubuf__ float *>(off);
    off += full_dim * sizeof(float);
    __ubuf__ float *scoreUb1 = reinterpret_cast<__ubuf__ float *>(off);
    off += full_dim * sizeof(float);
    __ubuf__ float *scoreUb[2] = {scoreUb0, scoreUb1};
    __ubuf__ float *apeUb0 = reinterpret_cast<__ubuf__ float *>(off);
    off += full_dim * sizeof(float);
    __ubuf__ float *apeUb1 = reinterpret_cast<__ubuf__ float *>(off);
    off += full_dim * sizeof(float);
    __ubuf__ float *apeUb[2] = {apeUb0, apeUb1};
    __ubuf__ float *calcUb0 = reinterpret_cast<__ubuf__ float *>(off);
    off += full_dim * sizeof(float);
    __ubuf__ float *calcUb1 = reinterpret_cast<__ubuf__ float *>(off);
    off += full_dim * sizeof(float);
    __ubuf__ float *calcUb[2] = {calcUb0, calcUb1};
    __ubuf__ float *outUb0 = reinterpret_cast<__ubuf__ float *>(off);
    off += full_dim * sizeof(float);
    __ubuf__ float *outUb1 = reinterpret_cast<__ubuf__ float *>(off);
    off += full_dim * sizeof(float);
    __ubuf__ float *outUb[2] = {outUb0, outUb1};
    assert(off <= UB_SIZE);

    GlobalTensor<float> kvGm;
    kvGm.SetGlobalBuffer(gmKv);
    GlobalTensor<float> scoreGm;
    scoreGm.SetGlobalBuffer(gmScore);
    GlobalTensor<float> apeGm;
    apeGm.SetGlobalBuffer((__gm__ float *)ape);
    GlobalTensor<int32_t> qStartGm;
    qStartGm.SetGlobalBuffer((__gm__ int32_t *)queryStartLoc);
    GlobalTensor<int32_t> qLensGm;
    qLensGm.SetGlobalBuffer((__gm__ int32_t *)queryLens);

    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
    int curr = 0;
    for (uint32_t b = blockIdx; b < batch; b += blockNum) {
        uint32_t qLen = (uint32_t)qLensGm.GetValue(b);
        if (qLen > 1) {
            continue;  // prefill request: handled by spill_remainder
        }
        uint32_t pos = (uint32_t)cachedLens[b];
        uint32_t row = pos % ratio;
        // mixed-batch: decode token is packed at its absolute gmKv row queryStartLoc[b];
        // pure decode batch has queryStartLoc[b]==b, unchanged.
        uint32_t tokOff = (uint32_t)qStartGm.GetValue(b);
        __gm__ float *dstRow =
            state_row_addr(state, stateBlockTable, maxStateBlocks, stateBlockSize,
                           stateCacheStrideDim0, stateRowFloats, b, pos);
        GlobalTensor<float> dstRowGm;  // state row view; re-bound per store
        const bool blockAllocated =
            state_block_id(stateBlockTable, maxStateBlocks, stateBlockSize, b, pos) != 0;

        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);
        DataCopy(UbView(kvUb[curr], full_dim), kvGm[(uint64_t)tokOff * full_dim],
                 DataCopyParams(1, (uint16_t)tokBlk, 0, 0));
        DataCopy(UbView(scoreUb[curr], full_dim), scoreGm[(uint64_t)tokOff * full_dim],
                 DataCopyParams(1, (uint16_t)tokBlk, 0, 0));
        if (ape != nullptr) {
            DataCopy(UbView(apeUb[curr], full_dim), apeGm[(uint64_t)row * full_dim],
                     DataCopyParams(1, (uint16_t)tokBlk, 0, 0));
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);
        if (ape != nullptr) {
            // Full envelope (repeat*64 fp32 lanes); isSetMask=false reads the
            // entry-pinned full mask.
            Add<float, false>(UbView(calcUb[curr], full_dim), UbView(scoreUb[curr], full_dim),
                              UbView(apeUb[curr], full_dim), fullMask, (uint8_t)repeat,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        } else {
            DataCopy(UbView(calcUb[curr], full_dim), UbView(scoreUb[curr], full_dim),
                     DataCopyParams(1, (uint16_t)tokBlk, 0, 0));
        }
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);

        WaitFlag<HardEvent::MTE3_V>(EVENT_ID2 + curr);
        DataCopy(UbView(outUb[curr], full_dim), UbView(kvUb[curr], full_dim),
                 DataCopyParams(1, (uint16_t)tokBlk, 0, 0));
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE3>(EVENT_ID2 + curr);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID2 + curr);
        if (blockAllocated) {
            dstRowGm.SetGlobalBuffer(dstRow);
            DataCopy(dstRowGm, UbView(outUb[curr], full_dim),
                     DataCopyParams(1, (uint16_t)tokBlk, 0, 0));
            dstRowGm.SetGlobalBuffer(dstRow + full_dim);
            DataCopy(dstRowGm, UbView(calcUb[curr], full_dim),
                     DataCopyParams(1, (uint16_t)tokBlk, 0, 0));
        }
        SetFlag<HardEvent::MTE3_V>(EVENT_ID2 + curr);
        curr = 1 - curr;
    }
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
}

// out = sum_k softmax(score[k] (+ ape[k])) * kv[k] over mergeSize rows of
// rowStride; ape may be null (no +ape term). May alias kv (Mul consumes kv
// before out is written). dCur > 0 (tiled): only the first dCur channels are
// live; 0 = all lanes. maskArr only documents the expected window (for fp32,
// masks take the low 64 bits, applied per repeat): every call below is
// isSetMask=false and reads the register. Entry contract: the caller pins the
// window before calling (the tiled caller programs its per-slice dcurMask;
// the dCur==0 caller runs under the ambient full window), so an internal
// re-pin would only duplicate the caller's programming. There is no trailing
// mask restore: the register keeps the caller's window on exit.
__aicore__ inline void softmax_weighted_sum(LocalTensor<float> &kv, LocalTensor<float> &score,
                                            LocalTensor<float> *ape, LocalTensor<float> &out,
                                            LocalTensor<float> &tmp, LocalTensor<float> &mx,
                                            LocalTensor<float> &sm, uint32_t mergeSize,
                                            uint32_t rowStride, uint32_t repeat, uint32_t dCur)
{
    float negInf = -3.4028235e+38f;
    uint64_t maskArr[2] = {0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL};
    if (dCur > 0) {
        maskArr[0] = ((uint64_t)1 << dCur) - 1;  // only the low dCur lanes compute
        maskArr[1] = 0;
    }
    const uint32_t totalRepeat = repeat * mergeSize;                                // <=255
    const uint32_t unitStride = (rowStride / repeat) * sizeof(float) / BLOCK_SIZE;  // blocks
    // 1) score += ape
    if (ape != nullptr) {
        Add<float, false>(score, score, *ape, maskArr, (uint8_t)totalRepeat,
                          BinaryRepeatParams(1, 1, 1, (uint8_t)unitStride, (uint8_t)unitStride,
                                             (uint8_t)unitStride));
        PipeBarrier<PIPE_V>();
    }
    // 2) mx = max_k score[k]
    Duplicate<float, false>(mx, negInf, maskArr, (uint8_t)repeat, (uint16_t)1, (uint8_t)8);
    Duplicate<float, false>(sm, 0.0f, maskArr, (uint8_t)repeat, (uint16_t)1, (uint8_t)8);
    PipeBarrier<PIPE_V>();
    for (uint32_t k = 0; k < mergeSize; k++) {
        Max<float, false>(mx, mx, score[k * rowStride], maskArr, (uint8_t)repeat,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();
    }
    // 3) tmp = score - mx
    for (uint32_t k = 0; k < mergeSize; k++) {
        Sub<float, false>(tmp[k * rowStride], score[k * rowStride], mx, maskArr, (uint8_t)repeat,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
    }
    PipeBarrier<PIPE_V>();
    // 4) score = exp(tmp)
    Exp<float, false>(score, tmp, maskArr, (uint8_t)totalRepeat,
                      UnaryRepeatParams(1, 1, (uint8_t)unitStride, (uint8_t)unitStride));
    PipeBarrier<PIPE_V>();
    // 5) sm = sum_k score[k]
    for (uint32_t k = 0; k < mergeSize; k++) {
        Add<float, false>(sm, sm, score[k * rowStride], maskArr, (uint8_t)repeat,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();
    }
    // 6) score /= sm
    for (uint32_t k = 0; k < mergeSize; k++) {
        Div<float, false>(score[k * rowStride], score[k * rowStride], sm, maskArr, (uint8_t)repeat,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
    }
    PipeBarrier<PIPE_V>();
    // 7) tmp = score * kv
    Mul<float, false>(
        tmp, score, kv, maskArr, (uint8_t)totalRepeat,
        BinaryRepeatParams(1, 1, 1, (uint8_t)unitStride, (uint8_t)unitStride, (uint8_t)unitStride));
    PipeBarrier<PIPE_V>();
    // 8) out = sum_k tmp[k]
    Duplicate<float, false>(out, 0.0f, maskArr, (uint8_t)repeat, (uint16_t)1, (uint8_t)8);
    PipeBarrier<PIPE_V>();
    for (uint32_t k = 0; k < mergeSize; k++) {
        Add<float, false>(out, out, tmp[k * rowStride], maskArr, (uint8_t)repeat,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();
    }
}

// Unified window loader. Loads `ratio` rows of a `rowWidth`-float column slice into
// kvUb/scoreUb at [ubStartOff, ubStartOff + ratio*ubRowStride). Per row, source is by
// abs vs cached: abs<cached -> paged state row (score already +ape), abs>=cached ->
// gmKv row (raw score). Contiguous same-source rows batch into one 2D DMA, split at
// state/gmKv boundaries. Two call shapes:
//   * non-tiled half-window: rowWidth=head_dim, ubRowStride=paddedHeadDim, gmColOff =
//     0 front / head_dim back — loads one half (front [:head_dim] / back [head_dim:]).
//   * tiled column-slice (ratio=128, overlap=0): rowWidth=dCur, ubRowStride=slice,
//     gmColOff=c0 — loads column slice [c0, c0+dCur) of [:head_dim].
// noPredecessor front padding is the caller's job (skip the rows, Duplicate them).
__aicore__ inline void load_window(const LocalTensor<float> &kvUb,
                                   const LocalTensor<float> &scoreUb, uint32_t ubStartOff,
                                   __gm__ float *gmKv, __gm__ float *gmScore, __gm__ float *state,
                                   __gm__ const uint32_t *stateBlockTable, uint32_t maxStateBlocks,
                                   uint32_t stateBlockSize, uint64_t stateCacheStrideDim0,
                                   uint32_t stateRowFloats, uint32_t full_dim, uint32_t rowWidth,
                                   uint32_t ubRowStride, uint32_t ratio, uint32_t baseAbs,
                                   uint32_t cached, uint32_t qStart, uint32_t batchIdx,
                                   uint32_t gmColOff)
{
    const uint32_t blkPerRow = rowWidth * sizeof(float) / BLOCK_SIZE;
    const uint32_t gmSrcGap = (full_dim - rowWidth) * sizeof(float) / BLOCK_SIZE;
    const uint32_t stateSrcGap = (stateRowFloats - rowWidth) * sizeof(float) / BLOCK_SIZE;
    const uint32_t dstGap = (ubRowStride - rowWidth) * sizeof(float) / BLOCK_SIZE;

    // State rows resolve to dynamic GM addresses (paged block table), so every
    // 2D burst re-binds srcGm at its row pointer: SetGlobalBuffer only writes
    // address_, making per-run re-binding free.
    GlobalTensor<float> srcGm;
    uint32_t k = 0;
    while (k < ratio) {
        uint32_t absPos = baseAbs + k;
        if (absPos < cached) {
            // state run: contiguous rows within ONE paged block (row stride
            // stateRowFloats). Cap at the block boundary (state_rows_in_block) and at
            // the state/gmKv boundary (cached) so the 2D copy stays contiguous+state.
            uint32_t run = state_rows_in_block(absPos, stateBlockSize, ratio - k);
            if (absPos + run > cached) {
                run = cached - absPos;
            }
            __gm__ float *srow =
                state_row_addr(state, stateBlockTable, maxStateBlocks, stateBlockSize,
                               stateCacheStrideDim0, stateRowFloats, batchIdx, absPos);
            // kv at +gmColOff, score at +full_dim+gmColOff; both span rowWidth, same row stride.
            srcGm.SetGlobalBuffer(srow + gmColOff);
            DataCopy(kvUb[ubStartOff + k * ubRowStride], srcGm,
                     DataCopyParams((uint16_t)run, (uint16_t)blkPerRow, (uint16_t)stateSrcGap,
                                    (uint16_t)dstGap));
            srcGm.SetGlobalBuffer(srow + full_dim + gmColOff);
            DataCopy(scoreUb[ubStartOff + k * ubRowStride], srcGm,
                     DataCopyParams((uint16_t)run, (uint16_t)blkPerRow, (uint16_t)stateSrcGap,
                                    (uint16_t)dstGap));
            k += run;
        } else {
            // gmKv run: contiguous rows [k, k+run) all with abs >= cached.
            uint32_t run = 0;
            while (k + run < ratio && (baseAbs + k + run) >= cached) {
                run++;
            }
            uint32_t gmRow = qStart + ((baseAbs + k) - cached);
            srcGm.SetGlobalBuffer(gmKv + (uint64_t)gmRow * full_dim + gmColOff);
            DataCopy(kvUb[ubStartOff + k * ubRowStride], srcGm,
                     DataCopyParams((uint16_t)run, (uint16_t)blkPerRow, (uint16_t)gmSrcGap,
                                    (uint16_t)dstGap));
            srcGm.SetGlobalBuffer(gmScore + (uint64_t)gmRow * full_dim + gmColOff);
            DataCopy(scoreUb[ubStartOff + k * ubRowStride], srcGm,
                     DataCopyParams((uint16_t)run, (uint16_t)blkPerRow, (uint16_t)gmSrcGap,
                                    (uint16_t)dstGap));
            k += run;
        }
    }
}

// Per (batchIdx, localBlockIdx) -> totalBlockIdx: assemble a mergeSize-row
// kv/score block, compute (kv * score.softmax(dim=2)).sum(dim=2) ->
// weightedSum[totalBlockIdx]. Cores stride totalBlockIdx (disjoint rows).
//
// Window alignment is ABSOLUTE per request: head = (ratio - cachedLen%ratio) % ratio
// leading tokens are skipped as block starts; overlap reads their rows from `state`
// (prev chunk's spill) via load_window. Chunked prefill (cachedLen>0): the first
// overlap block's front half assembles from state (prev) + gmKv (this chunk's head).
template <typename Dtype>
__aicore__ inline void compressor_blocks_weighted_sum(
    __gm__ float *gmKv, __gm__ float *gmScore, __gm__ const float *ape, __gm__ Dtype *weightedSum,
    __gm__ const int32_t *queryStartLoc, __gm__ const int32_t *queryLens,
    __gm__ const int32_t *cachedLens, uint32_t batch, uint32_t nTotalBlocks, uint32_t ratio,
    uint32_t overlap, uint32_t head_dim, __gm__ float *state,
    __gm__ const uint32_t *stateSlotMapping, __gm__ const uint32_t *stateBlockTable,
    uint32_t maxStateBlocks, uint32_t stateBlockSize, uint64_t stateCacheStrideDim0)
{
    uint32_t full_dim = (1 + overlap) * head_dim;
    uint32_t mergeSize = (1 + overlap) * ratio;  // 2*ratio or ratio
    constexpr int calcPad = VECTOR_MAX_BYTESIZE / sizeof(float);
    const uint32_t paddedHeadDim = ROUND_UP(head_dim, calcPad);
    const uint32_t blockNum = block_num;
    const uint32_t blockIdx = block_idx;
    // Non-tiled (ratio=2/4) vs tiled (ratio=128) UB layout, chosen by size.
    // UB footprint of the non-tiled branch below, matched 1:1 to its `off` bumps:
    //   8 × (mergeSize * paddedHeadDim * sizeof(float))  -- kvUb[0/1], scoreUb[0/1],
    //                                                    kvCalcUb, scoreCalcUb, tmpUb, apeUb
    //   4 × (paddedHeadDim * sizeof(float))             -- kvOutUb[0/1] (Dtype; rounded up
    //                                                    to float as a safe upper bound),
    //                                                    mxUb, smUb
    bool useTiled = (8 * mergeSize + 4) * paddedHeadDim * sizeof(float) > (uint64_t)UB_SIZE;

    if (!useTiled) {
        uint64_t off = 0;
        // Raw __ubuf__ ping-pong pointers (a6d shape); use sites re-bind
        // constant-position views (UbView) so the DataCopy dispatch folds.
        const uint32_t winElems = mergeSize * paddedHeadDim;
        const uint32_t outElems = paddedHeadDim;
        __ubuf__ float *kvUb0 = reinterpret_cast<__ubuf__ float *>(off);
        off += mergeSize * paddedHeadDim * sizeof(float);
        __ubuf__ float *kvUb1 = reinterpret_cast<__ubuf__ float *>(off);
        off += mergeSize * paddedHeadDim * sizeof(float);
        __ubuf__ float *scoreUb0 = reinterpret_cast<__ubuf__ float *>(off);
        off += mergeSize * paddedHeadDim * sizeof(float);
        __ubuf__ float *scoreUb1 = reinterpret_cast<__ubuf__ float *>(off);
        off += mergeSize * paddedHeadDim * sizeof(float);
        __ubuf__ Dtype *kvOutUb0 = reinterpret_cast<__ubuf__ Dtype *>(off);
        off += paddedHeadDim * sizeof(Dtype);
        __ubuf__ Dtype *kvOutUb1 = reinterpret_cast<__ubuf__ Dtype *>(off);
        off += paddedHeadDim * sizeof(Dtype);
        __ubuf__ float *kvUb[2] = {kvUb0, kvUb1};
        __ubuf__ float *scoreUb[2] = {scoreUb0, scoreUb1};
        __ubuf__ Dtype *kvOutUb[2] = {kvOutUb0, kvOutUb1};
        LocalTensor<float> kvCalcUb(TPosition::VECCALC, (uint32_t)off, mergeSize * paddedHeadDim);
        off += mergeSize * paddedHeadDim * sizeof(float);
        LocalTensor<float> scoreCalcUb(TPosition::VECCALC, (uint32_t)off,
                                       mergeSize * paddedHeadDim);
        off += mergeSize * paddedHeadDim * sizeof(float);
        LocalTensor<float> mxUb(TPosition::VECCALC, (uint32_t)off, paddedHeadDim);
        off += paddedHeadDim * sizeof(float);
        LocalTensor<float> smUb(TPosition::VECCALC, (uint32_t)off, paddedHeadDim);
        off += paddedHeadDim * sizeof(float);
        LocalTensor<float> tmpUb(TPosition::VECCALC, (uint32_t)off, mergeSize * paddedHeadDim);
        off += mergeSize * paddedHeadDim * sizeof(float);
        LocalTensor<float> apeUb(TPosition::VECCALC, (uint32_t)off, mergeSize * paddedHeadDim);
        off += mergeSize * paddedHeadDim * sizeof(float);
        assert(off <= UB_SIZE);

        const uint32_t repeat = DIV_ROUND_UP(head_dim, calcPad);
        float negInf = -3.4028235e+38f;
        const uint32_t blkPerRow = head_dim * sizeof(float) / BLOCK_SIZE;            // 32B units
        const uint32_t srcGap = (full_dim - head_dim) * sizeof(float) / BLOCK_SIZE;  // overlap only
        const uint32_t dstGap = (paddedHeadDim - head_dim) * sizeof(float) / BLOCK_SIZE;
        // Level-0 env for the block-loop Adds below: the ambient full window
        // (Run's entry pin — the dCur==0 softmax_weighted_sum calls read it and
        // leave it unchanged), which these full-envelope Adds and the trailing
        // ConvertOutput both read.
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};

        // GM bases: ape/kv/score/weightedSum are base+element-offset addressable;
        // ape may be a null base — only dereferenced under its null guard.
        GlobalTensor<float> apeGm;
        apeGm.SetGlobalBuffer((__gm__ float *)ape);
        GlobalTensor<Dtype> wsGm;
        wsGm.SetGlobalBuffer(weightedSum);
        GlobalTensor<int32_t> qStartGm;
        qStartGm.SetGlobalBuffer((__gm__ int32_t *)queryStartLoc);
        GlobalTensor<int32_t> qLensGm;
        qLensGm.SetGlobalBuffer((__gm__ int32_t *)queryLens);
        GlobalTensor<int32_t> cachedGm;
        cachedGm.SetGlobalBuffer((__gm__ int32_t *)cachedLens);

        // Load ape once, rearranged to match scoreUb's row order.
        if (ape != nullptr) {
            if (overlap) {
                DataCopy(apeUb, apeGm,
                         DataCopyParams((uint16_t)ratio, (uint16_t)blkPerRow, (uint16_t)srcGap,
                                        (uint16_t)dstGap));
                DataCopy(apeUb[ratio * paddedHeadDim], apeGm[head_dim],
                         DataCopyParams((uint16_t)ratio, (uint16_t)blkPerRow, (uint16_t)srcGap,
                                        (uint16_t)dstGap));
            } else {
                DataCopy(
                    apeUb, apeGm,
                    DataCopyParams((uint16_t)mergeSize, (uint16_t)blkPerRow, 0, (uint16_t)dstGap));
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }

        uint32_t totalBlockIdx = 0;
        for (uint32_t batchIdx = 0; batchIdx < batch; batchIdx++) {
            uint32_t qLen = (uint32_t)qLensGm.GetValue(batchIdx);
            uint32_t qStart = (uint32_t)qStartGm.GetValue(batchIdx);
            uint32_t cachedLen = (uint32_t)cachedGm.GetValue(batchIdx);
            uint32_t nBlocks = ((cachedLen + qLen) / ratio) - (cachedLen / ratio);
            if (nBlocks == 0) {
                continue;
            }
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
            int curr = 0;
            for (uint32_t localBlockIdx = 0; localBlockIdx < nBlocks;
                 localBlockIdx++, totalBlockIdx++) {
                if (totalBlockIdx % blockNum != blockIdx) {
                    continue;  // not this core's block
                }
                // bStart = absolute pos of block j's first token (ratio-aligned).
                uint32_t bStart = (cachedLen / ratio + localBlockIdx) * ratio;
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);
                // hasStateRows: window holds any state row (abs<cached). With ape!=null those
                // rows already carry ape (spill baked it in), so gmKv rows are pre-added and
                // softmax runs with ape=null (no double-add). overlap's front window extends the
                // check to bStart<cachedLen+ratio.
                bool hasStateRows =
                    overlap ? (bStart < (uint64_t)cachedLen + ratio) : (bStart < cachedLen);
                // noPredecessor: first-ever window (overlap only, bStart==0). Front half
                // [bStart-ratio,bStart) underflows, so load skips it and pad fills 0/-inf — load
                // and pad MUST share this predicate (bStart==0 occurs with cachedLen in
                // (0,ratio), not just cachedLen==0).
                const bool noPredecessor = overlap && (bStart < ratio);
                if (overlap) {
                    // back [ratio,2*ratio) = cur [head_dim:]; front [0,ratio) = prev [:head_dim].
                    const uint32_t frontBase = bStart - ratio;  // abs of front row 0
                    if (noPredecessor) {
                        // pad front 0/-inf (filled after copy_to_calc): load back only.
                        load_window(UbView(kvUb[curr], winElems), UbView(scoreUb[curr], winElems),
                                    ratio * paddedHeadDim, gmKv, gmScore, state, stateBlockTable,
                                    maxStateBlocks, stateBlockSize, stateCacheStrideDim0,
                                    2 * full_dim, full_dim, head_dim, paddedHeadDim, ratio, bStart,
                                    cachedLen, qStart, batchIdx, head_dim);
                    } else {
                        // front: prev window [:head_dim], abs [bStart-ratio, bStart).
                        load_window(UbView(kvUb[curr], winElems), UbView(scoreUb[curr], winElems),
                                    0, gmKv, gmScore, state, stateBlockTable, maxStateBlocks,
                                    stateBlockSize, stateCacheStrideDim0, 2 * full_dim, full_dim,
                                    head_dim, paddedHeadDim, ratio, frontBase, cachedLen, qStart,
                                    batchIdx, 0);
                        // back: cur window [head_dim:], abs [bStart, bStart+ratio).
                        load_window(UbView(kvUb[curr], winElems), UbView(scoreUb[curr], winElems),
                                    ratio * paddedHeadDim, gmKv, gmScore, state, stateBlockTable,
                                    maxStateBlocks, stateBlockSize, stateCacheStrideDim0,
                                    2 * full_dim, full_dim, head_dim, paddedHeadDim, ratio, bStart,
                                    cachedLen, qStart, batchIdx, head_dim);
                    }
                } else {
                    // non-overlap: ratio rows [:head_dim], abs [bStart, bStart+ratio).
                    load_window(UbView(kvUb[curr], winElems), UbView(scoreUb[curr], winElems), 0,
                                gmKv, gmScore, state, stateBlockTable, maxStateBlocks,
                                stateBlockSize, stateCacheStrideDim0, 2 * full_dim, full_dim,
                                head_dim, paddedHeadDim, ratio, bStart, cachedLen, qStart, batchIdx,
                                0);
                }
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);
                DataCopy(kvCalcUb, UbView(kvUb[curr], winElems),
                         DataCopyParams((uint16_t)mergeSize, (uint16_t)blkPerRow, 0, 0));
                DataCopy(scoreCalcUb, UbView(scoreUb[curr], winElems),
                         DataCopyParams((uint16_t)mergeSize, (uint16_t)blkPerRow, 0, 0));
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);
                if (noPredecessor) {
                    // Pad front half 0 (kv) / -inf (score) — load skipped it (same predicate).
                    // Full envelope (ratio*repeat*64 fp32 lanes) under the ambient full
                    // window (entry pin or the previous softmax_weighted_sum exit, dCur==0).
                    Duplicate<float, false>(kvCalcUb, 0.0f, fullMask, (uint8_t)(ratio * repeat),
                                            (uint16_t)1, (uint8_t)8);
                    Duplicate<float, false>(scoreCalcUb, negInf, fullMask,
                                            (uint8_t)(ratio * repeat), (uint16_t)1, (uint8_t)8);
                    PipeBarrier<PIPE_V>();
                }
                if (hasStateRows && ape != nullptr) {
                    // Pre-add ape to raw gmKv rows (abs>=cached) so all rows carry score+ape,
                    // then softmax with ape=null (state rows already carry ape). gmKv rows form a
                    // CONTIGUOUS SUFFIX within each half-window (abs increases with k, crossing
                    // cachedLen at most once per half), so each half's gmKv rows are one Add over
                    // [firstGm, halfEnd) instead of a per-row loop. repeat*rows <= 8*4=32 <= 255.
                    if (overlap) {
                        // Back half [ratio, 2*ratio): row k -> abs = bStart + (k - ratio).
                        uint32_t firstGmBack = cachedLen > bStart ? (cachedLen - bStart) : 0;
                        if (firstGmBack < ratio) {  // has gmKv rows in back half
                            uint32_t off = (ratio + firstGmBack) * paddedHeadDim;
                            uint32_t rows = ratio - firstGmBack;
                            Add<float, false>(scoreCalcUb[off], scoreCalcUb[off], apeUb[off],
                                              fullMask, (uint8_t)(repeat * rows),
                                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                            PipeBarrier<PIPE_V>();
                        }
                        // Front half [0, ratio): row k -> abs = frontBase + k. noPredecessor skips
                        // it entirely (padded -inf; also avoids frontBase uint underflow).
                        if (!noPredecessor) {
                            uint32_t frontBase = bStart - ratio;
                            uint32_t firstGmFront =
                                cachedLen > frontBase ? (cachedLen - frontBase) : 0;
                            if (firstGmFront < ratio) {  // has gmKv rows in front half
                                uint32_t off = firstGmFront * paddedHeadDim;
                                uint32_t rows = ratio - firstGmFront;
                                Add<float, false>(scoreCalcUb[off], scoreCalcUb[off], apeUb[off],
                                                  fullMask, (uint8_t)(repeat * rows),
                                                  BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                                PipeBarrier<PIPE_V>();
                            }
                        }
                    } else {
                        // Non-overlap [0, ratio): row k -> abs = bStart + k.
                        uint32_t firstGm = cachedLen > bStart ? (cachedLen - bStart) : 0;
                        if (firstGm < ratio) {  // has gmKv rows (suffix)
                            uint32_t off = firstGm * paddedHeadDim;
                            uint32_t rows = ratio - firstGm;
                            Add<float, false>(scoreCalcUb[off], scoreCalcUb[off], apeUb[off],
                                              fullMask, (uint8_t)(repeat * rows),
                                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                            PipeBarrier<PIPE_V>();
                        }
                    }
                }
                LocalTensor<float> *apeArg = (hasStateRows || ape == nullptr) ? nullptr : &apeUb;
                softmax_weighted_sum(kvCalcUb, scoreCalcUb, apeArg, kvCalcUb, tmpUb, mxUb, smUb,
                                     mergeSize, paddedHeadDim, repeat, 0);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID2 + curr);
                // fp32 needs no conversion but still a staged copy: ConvertOutput
                // only emits a Cast for the 2B dtypes (a no-op for float would
                // leave kvOutUb stale and the write-back below would store UB
                // residue). The 2D form copies softmax's row 0 (paddedHeadDim
                // fp32, contiguous) into the fp32 kvOutUb row; the barrier
                // mirrors the copy_ubuf_to_ubuf visibility contract above.
                if constexpr (std::is_same_v<Dtype, float>) {
                    DataCopy(UbView(kvOutUb[curr], outElems), kvCalcUb,
                             DataCopyParams(
                                 1, (uint16_t)(paddedHeadDim * sizeof(float) / BLOCK_SIZE), 0, 0));
                    PipeBarrier<PIPE_V>();
                } else {
                    // The helper's isSetMask=false Cast reads the mask register,
                    // which stays at the ambient full window here (the dCur==0
                    // path never programs it).
                    ConvertOutput(UbView(kvOutUb[curr], outElems), kvCalcUb, (uint16_t)repeat);
                }
                SetFlag<HardEvent::V_MTE3>(EVENT_ID2 + curr);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID2 + curr);
                CopyUbufToGmAligned(wsGm[(uint64_t)totalBlockIdx * head_dim],
                                    UbView(kvOutUb[curr], outElems), head_dim * sizeof(Dtype));
                SetFlag<HardEvent::MTE3_V>(EVENT_ID2 + curr);
                curr = 1 - curr;
            }
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        }
    } else {
        const uint32_t slice = calcPad / 2;  // tiled compress column (32 floats)
        uint32_t nSlice = DIV_ROUND_UP(head_dim, slice);
        uint64_t off = 0;
        // Raw __ubuf__ ping-pong pointers (a6d shape); use sites re-bind
        // constant-position views (UbView) so the DataCopy dispatch folds.
        const uint32_t winElems = mergeSize * slice;
        const uint32_t outElems = slice;
        __ubuf__ float *kvUb0 = reinterpret_cast<__ubuf__ float *>(off);
        off += mergeSize * slice * sizeof(float);
        __ubuf__ float *kvUb1 = reinterpret_cast<__ubuf__ float *>(off);
        off += mergeSize * slice * sizeof(float);
        __ubuf__ float *kvUb[2] = {kvUb0, kvUb1};
        __ubuf__ float *scoreUb0 = reinterpret_cast<__ubuf__ float *>(off);
        off += mergeSize * slice * sizeof(float);
        __ubuf__ float *scoreUb1 = reinterpret_cast<__ubuf__ float *>(off);
        off += mergeSize * slice * sizeof(float);
        __ubuf__ float *scoreUb[2] = {scoreUb0, scoreUb1};
        LocalTensor<float> kvCalcUb(TPosition::VECCALC, (uint32_t)off, mergeSize * slice);
        off += mergeSize * slice * sizeof(float);
        LocalTensor<float> scoreCalcUb(TPosition::VECCALC, (uint32_t)off, mergeSize * slice);
        off += mergeSize * slice * sizeof(float);
        LocalTensor<float> kvOutF32Ub(TPosition::VECCALC, (uint32_t)off, slice);
        off += slice * sizeof(float);
        __ubuf__ Dtype *kvOutUb0 = reinterpret_cast<__ubuf__ Dtype *>(off);
        off += slice * sizeof(Dtype);
        __ubuf__ Dtype *kvOutUb1 = reinterpret_cast<__ubuf__ Dtype *>(off);
        off += slice * sizeof(Dtype);
        __ubuf__ Dtype *kvOutUb[2] = {kvOutUb0, kvOutUb1};
        LocalTensor<float> mxUb(TPosition::VECCALC, (uint32_t)off, slice);
        off += slice * sizeof(float);
        LocalTensor<float> smUb(TPosition::VECCALC, (uint32_t)off, slice);
        off += slice * sizeof(float);
        LocalTensor<float> tmpUb(TPosition::VECCALC, (uint32_t)off, mergeSize * slice);
        off += mergeSize * slice * sizeof(float);
        LocalTensor<float> apeUb(TPosition::VECCALC, (uint32_t)off, mergeSize * slice);
        off += mergeSize * slice * sizeof(float);
        assert(off <= UB_SIZE);  // head_dim=512, ratio=128: ~128KB <= 192KB

        GlobalTensor<float> apeGm;
        apeGm.SetGlobalBuffer((__gm__ float *)ape);
        GlobalTensor<Dtype> wsGm;
        wsGm.SetGlobalBuffer(weightedSum);
        GlobalTensor<int32_t> qStartGm;
        qStartGm.SetGlobalBuffer((__gm__ int32_t *)queryStartLoc);
        GlobalTensor<int32_t> qLensGm;
        qLensGm.SetGlobalBuffer((__gm__ int32_t *)queryLens);
        GlobalTensor<int32_t> cachedGm;
        cachedGm.SetGlobalBuffer((__gm__ int32_t *)cachedLens);

        for (uint32_t sIdx = 0; sIdx < nSlice; sIdx++) {
            uint32_t c0 = sIdx * slice;
            uint32_t dCur = (c0 + slice) > head_dim ? (head_dim - c0) : slice;
            uint32_t blkPerRowSlice = dCur * sizeof(float) / BLOCK_SIZE;
            uint32_t srcGapSlice = (full_dim - dCur) * sizeof(float) / BLOCK_SIZE;
            uint32_t dstGapSlice = (slice - dCur) * sizeof(float) / BLOCK_SIZE;
            // Only the low dCur lanes of each 32-float slice row are live (tail
            // slice of head_dim); fp32 masks take the low 64 bits, applied per
            // repeat. Pin the window once per slice: the Level-0
            // isSetMask=false Add below and softmax_weighted_sum's internal
            // calls read it instead of re-emitting it per call (the helper
            // never programs the register itself).
            uint64_t dcurMask[2] = {((uint64_t)1 << dCur) - 1, 0};
            set_vector_mask(dcurMask[1], dcurMask[0]);
            if (ape != nullptr) {
                DataCopy(apeUb, apeGm[c0],
                         DataCopyParams((uint16_t)mergeSize, (uint16_t)blkPerRowSlice,
                                        (uint16_t)srcGapSlice, (uint16_t)dstGapSlice));
                SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
            }
            uint32_t sliceBlockIdx = 0;
            for (uint32_t batchIdx = 0; batchIdx < batch; batchIdx++) {
                uint32_t qLen = (uint32_t)qLensGm.GetValue(batchIdx);
                uint32_t qStart = (uint32_t)qStartGm.GetValue(batchIdx);
                uint32_t cachedLen = (uint32_t)cachedGm.GetValue(batchIdx);
                uint32_t nBlocks = ((cachedLen + qLen) / ratio) - (cachedLen / ratio);
                if (nBlocks == 0) {
                    continue;
                }
                SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
                int curr = 0;
                for (uint32_t localBlockIdx = 0; localBlockIdx < nBlocks;
                     localBlockIdx++, sliceBlockIdx++) {
                    if (sliceBlockIdx % blockNum != blockIdx) {
                        continue;  // not this core's block
                    }
                    uint32_t bStart = (cachedLen / ratio + localBlockIdx) * ratio;
                    bool hasStateRows = (bStart < cachedLen);
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);
                    // Unified source: state rows (abs<cached) + gmKv rows (abs>=cached).
                    load_window(UbView(kvUb[curr], winElems), UbView(scoreUb[curr], winElems),
                                /*ubStartOff=*/0, gmKv, gmScore, state, stateBlockTable,
                                maxStateBlocks, stateBlockSize, stateCacheStrideDim0, 2 * full_dim,
                                full_dim,
                                /*rowWidth=*/dCur, /*ubRowStride=*/slice, ratio,
                                /*baseAbs=*/bStart, cachedLen, qStart, batchIdx,
                                /*gmColOff=*/c0);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);
                    DataCopy(kvCalcUb, UbView(kvUb[curr], winElems),
                             DataCopyParams((uint16_t)mergeSize, (uint16_t)blkPerRowSlice,
                                            (uint16_t)dstGapSlice, (uint16_t)dstGapSlice));
                    DataCopy(scoreCalcUb, UbView(scoreUb[curr], winElems),
                             DataCopyParams((uint16_t)mergeSize, (uint16_t)blkPerRowSlice,
                                            (uint16_t)dstGapSlice, (uint16_t)dstGapSlice));
                    PipeBarrier<PIPE_V>();
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);
                    if (hasStateRows && ape != nullptr) {
                        // Pre-add ape to the gmKv rows (abs>=cached; state rows already carry
                        // ape). gmKv rows form a contiguous suffix (abs rises with k), so one Add
                        // over [firstGm, mergeSize) replaces the per-row loop. The dcurMask masks
                        // each repeat unit; stride=slice/8 blocks (=slice floats) jumps the
                        // dstGapSlice between rows without clobbering.
                        uint32_t firstGm = cachedLen > bStart ? (cachedLen - bStart) : 0;
                        if (firstGm < mergeSize) {  // has gmKv rows (suffix)
                            uint32_t off = firstGm * slice;
                            uint32_t nGm = mergeSize - firstGm;
                            Add<float, false>(
                                scoreCalcUb[off], scoreCalcUb[off], apeUb[off], dcurMask,
                                (uint8_t)nGm,
                                BinaryRepeatParams(
                                    1, 1, 1, (uint8_t)(slice / (BLOCK_SIZE / sizeof(float))),
                                    (uint8_t)(slice / (BLOCK_SIZE / sizeof(float))),
                                    (uint8_t)(slice / (BLOCK_SIZE / sizeof(float)))));
                            PipeBarrier<PIPE_V>();
                        }
                    }
                    LocalTensor<float> *apeArg =
                        (hasStateRows || ape == nullptr) ? nullptr : &apeUb;
                    softmax_weighted_sum(kvCalcUb, scoreCalcUb, apeArg, kvOutF32Ub, tmpUb, mxUb,
                                         smUb, mergeSize, slice, 1, dCur);
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID2 + curr);
                    // The 32-float slice fits one repeat: program the dCur-lane
                    // window the helper's isSetMask=false Cast reads. A full-mask
                    // call would overrun the 32-element slice tensors. fp32 keeps
                    // the same window (register-state parity with the Cast path)
                    // and stages the slice with a plain copy instead — ConvertOutput
                    // emits nothing for float, which would store stale kvOutUb.
                    SetMask(dCur);
                    if constexpr (std::is_same_v<Dtype, float>) {
                        DataCopy(
                            UbView(kvOutUb[curr], outElems), kvOutF32Ub,
                            DataCopyParams(
                                1, (uint16_t)DIV_ROUND_UP(dCur * sizeof(float), BLOCK_SIZE), 0, 0));
                    } else {
                        ConvertOutput(UbView(kvOutUb[curr], outElems), kvOutF32Ub, 1);
                    }
                    PipeBarrier<PIPE_V>();
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID2 + curr);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID2 + curr);
                    CopyUbufToGmAligned(wsGm[(uint64_t)sliceBlockIdx * head_dim + c0],
                                        UbView(kvOutUb[curr], outElems), dCur * sizeof(Dtype));
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID2 + curr);
                    curr = 1 - curr;
                }
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            }
        }
    }
    if (state != nullptr && stateSlotMapping != nullptr) {
        compressor_spill_prefill_to_state(gmKv, gmScore, ape, state, stateSlotMapping,
                                          queryStartLoc, queryLens, cachedLens, batch, ratio,
                                          overlap, head_dim, full_dim, stateBlockTable,
                                          maxStateBlocks, stateBlockSize, stateCacheStrideDim0);
    }
    // Decode-token state writes: spill skips decode (qLen==1), so this pass writes each
    // decode token to state at its ABSOLUTE pos (cachedLens[b], not stateSlotMapping) —
    // matching the host's per-token state convention. Runs every step (compress or not)
    // so the next window read finds the token.
    if (state != nullptr) {
        compressor_decode_token_state(gmKv, gmScore, ape, state, queryStartLoc, queryLens,
                                      cachedLens, batch, ratio, overlap, head_dim, full_dim,
                                      stateBlockTable, maxStateBlocks, stateBlockSize,
                                      stateCacheStrideDim0);
    }
    PipeBarrier<PIPE_ALL>();
}

// Top-level dispatch — UNIFIED. One compressor_blocks_weighted_sum pass handles
// prefill, chunked-prefill, AND decode: block count ((cached+qLen)/ratio -
// cached/ratio) is 1 for a decode compress step, 0 for a non-compress step, so
// decode needs no separate path. Blocks dispatch via totalBlockIdx % blockNum ==
// blockIdx, and the norm/rope tail strides the same range, so each core reads the
// weightedSum[R] it wrote — no cross-core GM barrier. Decode-token state writes
// (skipped by spill, which only does prefill tails) go via compressor_decode_token_state.
template <typename Dtype>
__aicore__ void compressor(GM_ADDR kv, GM_ADDR score, GM_ADDR ape, GM_ADDR normWeight,
                           GM_ADDR freqs, GM_ADDR weightedSum, GM_ADDR queryStartLoc,
                           GM_ADDR queryLens, GM_ADDR cachedLens, uint32_t batch,
                           uint32_t nTotalBlocks, uint32_t ratio, uint32_t overlap,
                           uint32_t head_dim, uint32_t rope_head_dim, float norm_eps,
                           GM_ADDR compressKv, GM_ADDR compressPositions,
                           GM_ADDR compressSlotMapping, uint32_t compressBlockSize,
                           uint32_t compressKvStride, GM_ADDR state, GM_ADDR stateSlotMapping,
                           GM_ADDR stateBlockTable, uint32_t stateBlockSize,
                           uint32_t maxStateBlocks, uint64_t stateCacheStrideDim0, bool hasNorm,
                           bool hasRope, bool hasRotate = false, float rotateScale = 1.0f)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    SetAtomicNone();
    // Conservative mask-mode pin (retention
    // criterion): the Level-0 bit-mask calls below only write the mask register
    // value, not the mode; a previous kernel on this core may have left count
    // mode, which would reinterpret those bit masks as counts.
    set_mask_norm();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);

    __gm__ float *gmKv = (__gm__ float *)kv;
    __gm__ float *gmScore = (__gm__ float *)score;
    __gm__ const float *gmApe = (__gm__ const float *)ape;
    __gm__ Dtype *gmWeightedSum = (__gm__ Dtype *)weightedSum;
    __gm__ const int32_t *gmQStartLoc = (__gm__ const int32_t *)queryStartLoc;
    __gm__ const int32_t *gmQLens = (__gm__ const int32_t *)queryLens;
    __gm__ float *gmState = (__gm__ float *)state;
    __gm__ const uint32_t *gmStateSlotMapping = (__gm__ const uint32_t *)stateSlotMapping;
    __gm__ const uint32_t *gmStateBlockTable = (__gm__ const uint32_t *)stateBlockTable;

    // 1) unified compress pass — prefill/chunked/decode all flow through here.
    //    Writes weightedSum[0..nTotalBlocks) and spills tail + decode tokens to state.
    compressor_blocks_weighted_sum<Dtype>(gmKv, gmScore, gmApe, gmWeightedSum, gmQStartLoc, gmQLens,
                                          (__gm__ const int32_t *)cachedLens, batch, nTotalBlocks,
                                          ratio, overlap, head_dim, gmState, gmStateSlotMapping,
                                          gmStateBlockTable, maxStateBlocks, stateBlockSize,
                                          stateCacheStrideDim0);
    // nTotalBlocks==0 on a decode NON-compress step (qlen=1, cached%ratio!=ratio-1):
    // the pass above still wrote the decode token + spill to state, but no compress
    // block was produced, so the norm+rope tail below (over [0,nTotalBlocks)) has an
    // empty range — skip it. This is the hot path in decode streams (ratio-1 of every
    // ratio launches here); only the compress step (cached%ratio==ratio-1) yields 1
    // block. Also occurs for a short prefill segment with no completed ratio window.
    if (nTotalBlocks == 0) {
        return;
    }
    // 2) single norm + rope tail over the full [0, nTotalBlocks) range. Cores
    //    stride the same totalBlockIdx space as the compress pass, so each row
    //    is read by the core that wrote it (no cross-core sync needed).
    if (hasNorm) {
        auto kind = static_cast<std::underlying_type_t<NormKind>>(NormKind::Rms);
        norm<Dtype>(weightedSum, nullptr, normWeight, nullptr, weightedSum, nTotalBlocks, head_dim,
                    norm_eps, kind, 1, head_dim, head_dim, 0, 0, true, nullptr, 1, nullptr, nullptr,
                    0, 0, 0, nullptr, false);
    }
    if (hasRope) {
        if (compressKv == nullptr) {
            // C8 mode: rope in place on weightedSum; the caller then quantizes the
            // rows into the int8 key cache + fp16 scale cache (quant_cache_c8).
            // doRotate stays off: the rotate is a uniform per-row scale, which the
            // per-row quant scale absorbs (int8 values and rankings unchanged), and
            // the non-cache path would only scale the rope region anyway.
            rope_complex_and_cache<Dtype>(nTotalBlocks, 1, head_dim, rope_head_dim,
                                          head_dim - rope_head_dim, head_dim, weightedSum,
                                          weightedSum, head_dim, head_dim - rope_head_dim, freqs,
                                          compressPositions, 0, nullptr, nullptr, 0, false, true, 0,
                                          0, nullptr, false, rotateScale);
        } else {
            rope_complex_and_cache<Dtype>(
                nTotalBlocks, 1, head_dim, rope_head_dim, head_dim - rope_head_dim, head_dim,
                weightedSum, nullptr, 0, 0, freqs, compressPositions, compressBlockSize, compressKv,
                compressSlotMapping, MAX(compressKvStride, compressBlockSize * head_dim), false,
                true, 0, 0, nullptr, hasRotate, rotateScale);
        }
    }
}

#define COMPRESSOR_FUNC_DEFINE(dtype)                                                           \
    extern "C" __global__ __aicore__ void compressor_##dtype(                                   \
        GM_ADDR kv, GM_ADDR score, GM_ADDR ape, GM_ADDR normWeight, GM_ADDR freqs,              \
        GM_ADDR weightedSum, GM_ADDR queryStartLoc, GM_ADDR queryLens, GM_ADDR cachedLens,      \
        uint32_t batch, uint32_t nTotalBlocks, uint32_t ratio, uint32_t overlap,                \
        uint32_t head_dim, uint32_t rope_head_dim, float norm_eps, GM_ADDR compressKv,          \
        GM_ADDR compressPositions, GM_ADDR compressSlotMapping, uint32_t compressBlockSize,     \
        uint32_t compressKvStride, GM_ADDR state, GM_ADDR stateSlotMapping,                     \
        GM_ADDR stateBlockTable, uint32_t stateBlockSize, uint32_t maxStateBlocks,              \
        uint64_t stateCacheStrideDim0, uint32_t doRotate, float rotateScale)                    \
    {                                                                                           \
        compressor<dtype>(kv, score, ape, normWeight, freqs, weightedSum, queryStartLoc,        \
                          queryLens, cachedLens, batch, nTotalBlocks, ratio, overlap, head_dim, \
                          rope_head_dim, norm_eps, compressKv, compressPositions,               \
                          compressSlotMapping, compressBlockSize, compressKvStride, state,      \
                          stateSlotMapping, stateBlockTable, stateBlockSize, maxStateBlocks,    \
                          stateCacheStrideDim0, normWeight != nullptr, freqs != nullptr,        \
                          doRotate != 0, rotateScale);                                          \
    }
#else
#define COMPRESSOR_FUNC_DEFINE(dtype)                                                       \
    extern "C" __global__ __aicore__ void compressor_##dtype(                               \
        GM_ADDR kv, GM_ADDR score, GM_ADDR ape, GM_ADDR normWeight, GM_ADDR freqs,          \
        GM_ADDR weightedSum, GM_ADDR queryStartLoc, GM_ADDR queryLens, GM_ADDR cachedLens,  \
        uint32_t batch, uint32_t nTotalBlocks, uint32_t ratio, uint32_t overlap,            \
        uint32_t head_dim, uint32_t rope_head_dim, float norm_eps, GM_ADDR compressKv,      \
        GM_ADDR compressPositions, GM_ADDR compressSlotMapping, uint32_t compressBlockSize, \
        uint32_t compressKvStride, GM_ADDR state, GM_ADDR stateSlotMapping,                 \
        GM_ADDR stateBlockTable, uint32_t stateBlockSize, uint32_t maxStateBlocks,          \
        uint64_t stateCacheStrideDim0, uint32_t doRotate, float rotateScale)                \
    {                                                                                       \
    }
#endif
