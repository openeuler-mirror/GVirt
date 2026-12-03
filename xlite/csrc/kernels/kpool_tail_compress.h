/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 *
 * GLM-5.3-Flash indexer kpool tail compress + spill (native-semantics full chain,
 * semantics = vllm-ascend native triton _glm5_next_kpool_tail_compress_kernel +
 * _store_kpool_tail_kernel).
 *
 * Compress kernel (one program per token, strided over cores):
 *   valid = slot in range & token < last_query_end & pos >= 0 & (pos+1) % kpool == 0;
 *   window = positions pos-kpool+1 .. pos; in-batch rows read from the k/gate
 *   inputs (src_row = prev_query_end + eff_pos - request_query_start), older rows
 *   from the request-owned fp32 tail ring (physical = tail_block_table[req_id],
 *   offset = eff_pos % cap, gate adjacent to k in the same row), rows before
 *   position 0 read as 0;
 *   scores = gate + ape -> per-dim softmax over the pool axis -> weighted sum of
 *   raw k -> stored BF16/FP16/FP32 into the paged indexer cache.
 *
 * Dtype only selects the indexerCache store width; k/gate are always FP32,
 * matching the native contract (vllm-ascend sparse_attn_indexer_kpool.py: keys,
 * gates and the compressor tail must be float32; the compressed cache is bf16).
 *
 * Spill kernel (one program per retained row, num_reqs * cap programs):
 *   row = query_end - 1 - retained_offset (only rows of the current batch);
 *   writes the (k, gate) row into tail_cache at physical*tailStride + (pos%cap)*2*headDim (fp32).
 *
 * The compress launch completes before the spill launch (host orders them on one
 * stream) so historical rows are not overwritten while still being read.
 *
 * Layouts (dense inner dims; pool caches carry a dim-0 page pitch via tailStrideT/idxStrideT):
 *   tailCache:    [tailBlocks, cap, 2*headDim] FP32 — row-major [k | gate] per
 *                 pool slot, matching the runner's paged tail pool view
 *   indexerCache: [idxBlocks, indexerBlockSize, 1, headDim] Dtype
 *   k / gate:     [numTokens, headDim] FP32 (row stride passed for safety)
 *   ape:          [kpool, headDim] FP32
 *   positions:    [numTokens] INT64
 *   slotMapping / tailBlockTable / queryStartLoc / lens / cachedLens: INT32 (same
 *   convention as indexer_topk/compressor: queryStartLoc[r] is request r's start,
 *   lens[r] its query length). Derived in-kernel: pooled write slot = mainSlot/kpool;
 *   spill row = physical*tailStride + (pos%cap)*2*headDim; seqLen = cachedLens[req] + lens[req].
 */
#pragma once
#include "kernel_operator.h"
#include "kernel_macro.h"

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)

template <typename Dtype>
class KpoolTailCompress
{
public:
    __aicore__ inline KpoolTailCompress()
    {
    }

    __aicore__ inline void Init(GM_ADDR tailCache, GM_ADDR indexerCache, GM_ADDR k, GM_ADDR gate,
                                GM_ADDR ape, GM_ADDR positions, GM_ADDR queryStartLoc, GM_ADDR lens,
                                GM_ADDR cachedLens, GM_ADDR slotMapping, GM_ADDR tailBlockTable,
                                uint32_t numReqs, uint32_t numTokens, uint32_t headDim,
                                uint32_t kpool, uint32_t cap, uint32_t tailBlocks,
                                uint32_t indexerBlockSize, uint32_t idxBlocks,
                                uint32_t mainBlockSize, uint32_t kStrideT, uint32_t gateStrideT,
                                uint32_t tailStrideT, uint32_t idxStrideT)
    {
        SetAtomicNone();
        set_mask_norm();
        set_vector_mask((uint64_t)-1, (uint64_t)-1);

        this->tailCache.SetGlobalBuffer((__gm__ float *)tailCache);
        this->indexerCache.SetGlobalBuffer((__gm__ Dtype *)indexerCache);
        this->k.SetGlobalBuffer((__gm__ float *)k);
        this->gate.SetGlobalBuffer((__gm__ float *)gate);
        this->ape.SetGlobalBuffer((__gm__ float *)ape);
        this->positions.SetGlobalBuffer((__gm__ int64_t *)positions);
        this->queryStartLoc.SetGlobalBuffer((__gm__ int32_t *)queryStartLoc);
        this->lens.SetGlobalBuffer((__gm__ int32_t *)lens);
        this->cachedLens.SetGlobalBuffer((__gm__ int32_t *)cachedLens);
        this->slotMapping.SetGlobalBuffer((__gm__ int32_t *)slotMapping);
        this->tailBlockTable.SetGlobalBuffer((__gm__ int32_t *)tailBlockTable);
        this->numReqs = numReqs;
        this->numTokens = numTokens;
        this->headDim = headDim;
        this->kpool = kpool;
        this->cap = cap;
        this->tailBlocks = tailBlocks;
        this->indexerBlockSize = indexerBlockSize;
        this->idxBlocks = idxBlocks;
        this->mainBlockSize = mainBlockSize;
        this->kStrideT = kStrideT;
        this->gateStrideT = gateStrideT;
        this->tailStrideT = tailStrideT;
        this->idxStrideT = idxStrideT;

        headBytesF = headDim * sizeof(float);
        headBytesD = headDim * sizeof(Dtype);
        headBlocksF = DIV_ROUND_UP(headBytesF, 32);
        headBlocksD = DIV_ROUND_UP(headBytesD, 32);
        poolBytesF = kpool * headDim * sizeof(float);
        poolBlocksF = DIV_ROUND_UP(poolBytesF, 32);
        headRepeat = DIV_ROUND_UP(headDim, VECTOR_MAX_NUM_OF_FP32);
        numIndexerSlots = idxBlocks * indexerBlockSize;

        // UB layout: contiguous 256B-aligned sections from offset 0, each bound
        // via the (TPosition, addr, size) ctor.
        uint64_t off = 0;
        apeF = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off,
                                  (uint32_t)(ROUND_UP(poolBytesF, 256) / sizeof(float)));
        off += ROUND_UP(poolBytesF, 256);
        kF = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off,
                                (uint32_t)(ROUND_UP(poolBytesF, 256) / sizeof(float)));
        off += ROUND_UP(poolBytesF, 256);
        gF = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off,
                                (uint32_t)(ROUND_UP(poolBytesF, 256) / sizeof(float)));
        off += ROUND_UP(poolBytesF, 256);
        maxF = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off,
                                  (uint32_t)(ROUND_UP(headBytesF, 256) / sizeof(float)));
        off += ROUND_UP(headBytesF, 256);
        sumF = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off,
                                  (uint32_t)(ROUND_UP(headBytesF, 256) / sizeof(float)));
        off += ROUND_UP(headBytesF, 256);
        accF = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off,
                                  (uint32_t)(ROUND_UP(headBytesF, 256) / sizeof(float)));
        off += ROUND_UP(headBytesF, 256);
        tmpF = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off,
                                  (uint32_t)(ROUND_UP(headBytesF, 256) / sizeof(float)));
        off += ROUND_UP(headBytesF, 256);
        gTmpD = LocalTensor<Dtype>(TPosition::VECCALC, (uint32_t)off,
                                   (uint32_t)(ROUND_UP(headBytesD, 256) / sizeof(Dtype)));
        off += ROUND_UP(headBytesD, 256);
        assert(off <= UB_SIZE);
    }

    __aicore__ inline void ConvFloatToHalf(const LocalTensor<Dtype> &dst,
                                           const LocalTensor<float> &src, int repeat)
    {
        uint32_t done = 0;
        int remain = repeat;
        // Level-0 under the ambient full window (Init pins it; no vector op in
        // this kernel re-programs the register): drops the count form's
        // per-call mask dance.
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        while (remain > 0) {
            int rep = remain > VECTOR_MAX_REPEAT ? VECTOR_MAX_REPEAT : remain;
            // Rounds to nearest even for both fp16 and bf16 outputs (legacy
            // f322f16r / f322bf16r), so one CAST_RINT Cast serves both dtypes
            // with the per-chunk repeat envelope (rep x 64 fp32 lanes). Kept
            // local rather than ConvertOutput: its fp16 spelling is CAST_NONE —
            // the same rounding on dav_c220, but the explicit CAST_RINT states
            // the rounding uniformly for both dtypes.
            Cast<Dtype, float, false>(dst[done], src[done], RoundMode::CAST_RINT, fullMask,
                                      (uint8_t)rep, UnaryRepeatParams(1, 1, 4, 8));
            PipeBarrier<PIPE_V>();
            done += static_cast<uint32_t>(rep) * VECTOR_MAX_NUM_OF_FP32;
            remain -= rep;
        }
    }

    // Single-burst GM->UB copy in the DataCopyParams block form (nBurst=1,
    // lenBurst in 32B blocks, no gaps) bundled with the MTE2->V sync every
    // caller needs; kept local because CopyGmToUbufAligned is copy-only and
    // takes a byte count while callers hold 32B block counts.
    __aicore__ inline void LoadFloatVec(const LocalTensor<float> &dst,
                                        const GlobalTensor<float> &src, uint32_t nBlocks)
    {
        DataCopy(dst, src, DataCopyParams(1, (uint16_t)nBlocks, 0, 0));
        PipeBarrier<PIPE_MTE2>();
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }

    // Load one headDim row (FP32) from GM into a given FP32 UB slot. Same
    // block-form copy + fused MTE2->V sync as LoadFloatVec, so it stays local
    // rather than calling the byte-count copy helper.
    __aicore__ inline void LoadRowF32(const LocalTensor<float> &dstF,
                                      const GlobalTensor<float> &src)
    {
        DataCopy(dstF, src, DataCopyParams(1, (uint16_t)headBlocksF, 0, 0));
        PipeBarrier<PIPE_MTE2>();
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }

    __aicore__ inline void GatherWindow(int32_t pos, int32_t reqStart, int32_t seqLen,
                                        int32_t prevEnd, uint32_t reqId)
    {
        const int32_t calcCount = headRepeat * VECTOR_MAX_NUM_OF_FP32;
        int32_t physical = tailBlockTable.GetValue(reqId);
        for (uint32_t p = 0; p < kpool; ++p) {
            int32_t poolPos = pos - static_cast<int32_t>(kpool - 1 - p);
            int32_t eff = poolPos > 0 ? poolPos : 0;
            bool inWindow = (poolPos >= reqStart) && (poolPos < seqLen);
            if (inWindow) {
                // Current-batch row: read straight from the k/gate inputs.
                int32_t srcRow = prevEnd + eff - reqStart;
                srcRow = srcRow < 0 ? 0 : srcRow;
                srcRow = srcRow > static_cast<int32_t>(numTokens - 1)
                             ? static_cast<int32_t>(numTokens - 1)
                             : srcRow;
                LoadRowF32(kF[p * headDim], k[static_cast<uint64_t>(srcRow) * kStrideT]);
                LoadRowF32(gF[p * headDim], gate[static_cast<uint64_t>(srcRow) * gateStrideT]);
            } else if (poolPos >= 0) {
                // Older row: read from the request-owned fp32 tail ring.
                int32_t pageOffset = eff % static_cast<int32_t>(cap);
                uint64_t histBase = static_cast<uint64_t>(physical) * tailStrideT +
                                    static_cast<uint64_t>(pageOffset) * 2 * headDim;
                bool histValid = (physical >= 0) && (static_cast<uint32_t>(physical) < tailBlocks);
                if (histValid) {
                    LoadRowF32(kF[p * headDim], tailCache[histBase]);
                    LoadRowF32(gF[p * headDim], tailCache[histBase + headDim]);
                } else {
                    // Level-0 under the ambient full window (count form's mask
                    // dance dropped; count = headRepeat x 64-lane envelope).
                    uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
                    Duplicate<float, false>(kF[p * headDim], float(0), fullMask,
                                            (uint8_t)headRepeat, (uint16_t)1, (uint8_t)8);
                    PipeBarrier<PIPE_V>();
                    Duplicate<float, false>(gF[p * headDim], float(0), fullMask,
                                            (uint8_t)headRepeat, (uint16_t)1, (uint8_t)8);
                    PipeBarrier<PIPE_V>();
                }
            } else {
                // Before position 0: masked load -> 0.
                uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
                Duplicate<float, false>(kF[p * headDim], float(0), fullMask, (uint8_t)headRepeat,
                                        (uint16_t)1, (uint8_t)8);
                PipeBarrier<PIPE_V>();
                Duplicate<float, false>(gF[p * headDim], float(0), fullMask, (uint8_t)headRepeat,
                                        (uint16_t)1, (uint8_t)8);
                PipeBarrier<PIPE_V>();
            }
        }
    }

    // Softmax(gate + ape) over the pool axis (per-dim) + weighted sum of k.
    // Expects kF/gF already gathered ([kpool, headDim] FP32 each) and apeF loaded.
    __aicore__ inline void CompressAndStore(int64_t slot)
    {
        // Repeat envelope: headRepeat x 64 fp32 lanes (== headDim; the host
        // validates headDim % 64 == 0, so the envelope is exact). Level-0
        // isSetMask=false forms under the ambient full window (Init pins it;
        // no vector op in this kernel re-programs the register): the count
        // forms re-emitted the mask dance per call.
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        const uint8_t rep = (uint8_t)headRepeat;
        for (uint32_t p = 0; p < kpool; ++p) {
            Add<float, false>(gF[p * headDim], gF[p * headDim], apeF[p * headDim], fullMask, rep,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            PipeBarrier<PIPE_V>();
        }
        Max<float, false>(maxF, gF, gF, fullMask, rep, BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();
        for (uint32_t p = 1; p < kpool; ++p) {
            Max<float, false>(maxF, maxF, gF[p * headDim], fullMask, rep,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            PipeBarrier<PIPE_V>();
        }
        for (uint32_t p = 0; p < kpool; ++p) {
            Sub<float, false>(gF[p * headDim], gF[p * headDim], maxF, fullMask, rep,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            PipeBarrier<PIPE_V>();
            Exp<float, false>(gF[p * headDim], gF[p * headDim], fullMask, rep,
                              UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();
        }
        Duplicate<float, false>(sumF, float(0), fullMask, rep, (uint16_t)1, (uint8_t)8);
        PipeBarrier<PIPE_V>();
        for (uint32_t p = 0; p < kpool; ++p) {
            Add<float, false>(sumF, sumF, gF[p * headDim], fullMask, rep,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            PipeBarrier<PIPE_V>();
        }
        Duplicate<float, false>(accF, float(0), fullMask, rep, (uint16_t)1, (uint8_t)8);
        PipeBarrier<PIPE_V>();
        for (uint32_t p = 0; p < kpool; ++p) {
            Mul<float, false>(tmpF, kF[p * headDim], gF[p * headDim], fullMask, rep,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            PipeBarrier<PIPE_V>();
            Add<float, false>(accF, accF, tmpF, fullMask, rep,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            PipeBarrier<PIPE_V>();
        }
        Div<float, false>(accF, accF, sumF, fullMask, rep, BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();

        // Store into the paged indexer cache: slot -> (block, offset).
        uint32_t indexerBlock = static_cast<uint32_t>(slot / indexerBlockSize);
        uint32_t indexerOffset = static_cast<uint32_t>(slot % indexerBlockSize);
        if constexpr (std::is_same<Dtype, float>::value) {
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(indexerCache[static_cast<uint64_t>(indexerBlock) * idxStrideT +
                                  indexerOffset * headDim],
                     accF, DataCopyParams(1, (uint16_t)headBlocksF, 0, 0));
            PipeBarrier<PIPE_MTE3>();
        } else {
            ConvFloatToHalf(gTmpD, accF, headRepeat);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(indexerCache[static_cast<uint64_t>(indexerBlock) * idxStrideT +
                                  indexerOffset * headDim],
                     gTmpD, DataCopyParams(1, (uint16_t)headBlocksD, 0, 0));
            PipeBarrier<PIPE_MTE3>();
        }
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }

    __aicore__ inline void ProcessOneToken(uint32_t ti)
    {
        // Pooled write slot derived from the main-KV token slot: pooled = mainSlot/kpool
        // (mainSlot = block*mainBlockSize + r -> block*(mainBlockSize/kpool) + r/kpool).
        int32_t mainSlot = slotMapping.GetValue(ti);
        int32_t pos = static_cast<int32_t>(positions.GetValue(ti));
        int64_t slot = static_cast<int64_t>(mainSlot) >= 0
                           ? static_cast<int64_t>(mainSlot) / static_cast<int32_t>(kpool)
                           : -1;
        // ti < numTokens == queryStartLoc[numReqs]: padding tokens (slot -1) are filtered
        // by the slot check.
        bool valid = (slot >= 0) && (slot < static_cast<int64_t>(numIndexerSlots)) && (pos >= 0) &&
                     ((pos + 1) % static_cast<int32_t>(kpool) == 0);
        if (!valid) {
            return;
        }
        // Request lookup, same convention as the other kernels (indexer_topk/compressor):
        // queryStartLoc[r] is request r's absolute start ([batch+1] prefix-sum); the last
        // r with start <= ti owns the token.
        uint32_t reqId = 0;
        for (uint32_t r = 0; r < numReqs; ++r) {
            if (ti >= static_cast<uint32_t>(queryStartLoc.GetValue(r))) {
                reqId = r;
            }
        }
        int32_t queryStart = queryStartLoc.GetValue(reqId);
        int32_t queryLen = lens.GetValue(reqId);
        // Full sequence length = cached prefix + current batch query tokens.
        int32_t seqLen = cachedLens.GetValue(reqId) + queryLen;
        int32_t reqStart = seqLen - queryLen;

        GatherWindow(pos, reqStart, seqLen, queryStart, reqId);
        CompressAndStore(slot);
    }

    __aicore__ inline void Process()
    {
        if (headDim > KPOOL_TAIL_MAX_HEAD_DIM || kpool > KPOOL_TAIL_MAX_KPOOL || headDim == 0 ||
            kpool == 0 || numTokens == 0 || numReqs == 0 || cap == 0) {
            return;
        }
        LoadFloatVec(apeF, ape, poolBlocksF);
        for (uint32_t ti = GetBlockIdx(); ti < numTokens; ti += GetBlockNum()) {
            ProcessOneToken(ti);
        }
    }

private:
    GlobalTensor<float> tailCache;
    GlobalTensor<Dtype> indexerCache;
    GlobalTensor<float> k;
    GlobalTensor<float> gate;
    GlobalTensor<float> ape;
    GlobalTensor<int64_t> positions;
    GlobalTensor<int32_t> queryStartLoc;
    GlobalTensor<int32_t> lens;
    GlobalTensor<int32_t> cachedLens;
    GlobalTensor<int32_t> slotMapping;
    GlobalTensor<int32_t> tailBlockTable;

    LocalTensor<float> apeF;
    LocalTensor<float> kF;
    LocalTensor<float> gF;
    LocalTensor<float> maxF;
    LocalTensor<float> sumF;
    LocalTensor<float> accF;
    LocalTensor<float> tmpF;
    LocalTensor<Dtype> gTmpD;

    uint32_t numReqs;
    uint32_t numTokens;
    uint32_t headDim;
    uint32_t kpool;
    uint32_t cap;
    uint32_t tailBlocks;
    uint32_t indexerBlockSize;
    uint32_t idxBlocks;
    uint32_t mainBlockSize;
    uint32_t kStrideT;
    uint32_t gateStrideT;
    uint32_t tailStrideT;
    uint32_t idxStrideT;
    uint32_t headBytesF;
    uint32_t headBytesD;
    uint32_t headBlocksF;
    uint32_t headBlocksD;
    uint32_t poolBytesF;
    uint32_t poolBlocksF;
    uint32_t numIndexerSlots;
    int headRepeat;
};

// Spill has no Dtype-dependent storage (tailCache is FP32, k/gate are FP32); the
// exported symbols keep one instance per dtype name so host dispatch is unchanged.
class KpoolTailSpill
{
public:
    __aicore__ inline KpoolTailSpill()
    {
    }

    __aicore__ inline void Init(GM_ADDR tailCache, GM_ADDR k, GM_ADDR gate, GM_ADDR queryStartLoc,
                                GM_ADDR lens, GM_ADDR tailBlockTable, GM_ADDR positions,
                                uint32_t numReqs, uint32_t numTokens, uint32_t headDim,
                                uint32_t cap, uint32_t tailBlocks, uint32_t kStrideT,
                                uint32_t gateStrideT, uint32_t tailStrideT)
    {
        SetAtomicNone();
        set_mask_norm();
        set_vector_mask((uint64_t)-1, (uint64_t)-1);

        this->tailCache.SetGlobalBuffer((__gm__ float *)tailCache);
        this->k.SetGlobalBuffer((__gm__ float *)k);
        this->gate.SetGlobalBuffer((__gm__ float *)gate);
        this->queryStartLoc.SetGlobalBuffer((__gm__ int32_t *)queryStartLoc);
        this->lens.SetGlobalBuffer((__gm__ int32_t *)lens);
        this->tailBlockTable.SetGlobalBuffer((__gm__ int32_t *)tailBlockTable);
        this->positions.SetGlobalBuffer((__gm__ int64_t *)positions);
        this->numReqs = numReqs;
        this->numTokens = numTokens;
        this->headDim = headDim;
        this->cap = cap;
        this->tailBlocks = tailBlocks;
        this->kStrideT = kStrideT;
        this->gateStrideT = gateStrideT;
        this->tailStrideT = tailStrideT;

        headBytesF = headDim * sizeof(float);
        headBlocksF = DIV_ROUND_UP(headBytesF, 32);

        // UB layout: one 256B-aligned section from offset 0, bound via the
        // (TPosition, addr, size) ctor.
        uint64_t off = 0;
        rowF = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off,
                                  (uint32_t)(ROUND_UP(headBytesF, 256) / sizeof(float)));
        off += ROUND_UP(headBytesF, 256);
        assert(off <= UB_SIZE);
    }

    // Load one headDim row (FP32) into rowF.
    __aicore__ inline void LoadRowF(const GlobalTensor<float> &src)
    {
        DataCopy(rowF, src, DataCopyParams(1, (uint16_t)headBlocksF, 0, 0));
        PipeBarrier<PIPE_MTE2>();
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }

    __aicore__ inline void ProcessOneRow(uint32_t pid)
    {
        uint32_t reqId = pid / cap;
        uint32_t retainedOffset = pid % cap;
        if (reqId >= numReqs) {
            return;
        }
        int32_t start = queryStartLoc.GetValue(reqId);
        int32_t end = start + lens.GetValue(reqId);
        int32_t row = end - 1 - static_cast<int32_t>(retainedOffset);
        bool valid = (row >= start) && (row >= 0) && (row < static_cast<int32_t>(numTokens));
        if (!valid) {
            return;
        }
        // Absolute ring slot derived from the per-request tail block + row position
        // (native tail builder slot formula: block*cap + pos%cap).
        int64_t pos = positions.GetValue(row);
        int32_t physical = tailBlockTable.GetValue(reqId);
        valid = (pos >= 0) && (physical >= 0) && (static_cast<uint32_t>(physical) < tailBlocks);
        if (!valid) {
            return;
        }
        uint32_t block = static_cast<uint32_t>(physical);
        uint32_t offset = static_cast<uint32_t>(pos) % cap;
        uint64_t addr = static_cast<uint64_t>(block) * tailStrideT +
                        static_cast<uint64_t>(offset) * 2 * headDim;
        LoadRowF(k[static_cast<uint64_t>(row) * kStrideT]);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(tailCache[addr], rowF, DataCopyParams(1, (uint16_t)headBlocksF, 0, 0));
        PipeBarrier<PIPE_MTE3>();
        // rowF is rewritten by the gate load/convert below; make sure the k
        // store above has drained first (MTE3 read vs V write / MTE2 write hazard).
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        LoadRowF(gate[static_cast<uint64_t>(row) * gateStrideT]);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(tailCache[addr + headDim], rowF, DataCopyParams(1, (uint16_t)headBlocksF, 0, 0));
        PipeBarrier<PIPE_MTE3>();
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }

    __aicore__ inline void Process()
    {
        if (headDim == 0 || numTokens == 0 || numReqs == 0 || cap == 0) {
            return;
        }
        uint32_t total = numReqs * cap;
        for (uint32_t pid = GetBlockIdx(); pid < total; pid += GetBlockNum()) {
            ProcessOneRow(pid);
        }
    }

private:
    GlobalTensor<float> tailCache;
    GlobalTensor<float> k;
    GlobalTensor<float> gate;
    GlobalTensor<int32_t> queryStartLoc;
    GlobalTensor<int32_t> lens;
    GlobalTensor<int32_t> tailBlockTable;
    GlobalTensor<int64_t> positions;

    LocalTensor<float> rowF;

    uint32_t numReqs;
    uint32_t numTokens;
    uint32_t headDim;
    uint32_t cap;
    uint32_t tailBlocks;
    uint32_t kStrideT;
    uint32_t gateStrideT;
    uint32_t tailStrideT;
    uint32_t headBytesF;
    uint32_t headBlocksF;
};

#define KPOOL_TAIL_COMPRESS_FUNC_DEFINE(dtype)                                                     \
    extern "C" __global__ __aicore__ void kpool_tail_compress_##dtype(                             \
        GM_ADDR tailCache, GM_ADDR indexerCache, GM_ADDR k, GM_ADDR gate, GM_ADDR ape,             \
        GM_ADDR positions, GM_ADDR queryStartLoc, GM_ADDR lens, GM_ADDR cachedLens,                \
        GM_ADDR slotMapping, GM_ADDR tailBlockTable, uint32_t numReqs, uint32_t numTokens,         \
        uint32_t headDim, uint32_t kpool, uint32_t cap, uint32_t tailBlocks,                       \
        uint32_t indexerBlockSize, uint32_t idxBlocks, uint32_t mainBlockSize, uint32_t kStrideT,  \
        uint32_t gateStrideT, uint32_t tailStrideT, uint32_t idxStrideT)                           \
    {                                                                                              \
        KpoolTailCompress<dtype> op;                                                               \
        op.Init(tailCache, indexerCache, k, gate, ape, positions, queryStartLoc, lens, cachedLens, \
                slotMapping, tailBlockTable, numReqs, numTokens, headDim, kpool, cap, tailBlocks,  \
                indexerBlockSize, idxBlocks, mainBlockSize, kStrideT, gateStrideT, tailStrideT,    \
                idxStrideT);                                                                       \
        op.Process();                                                                              \
    }

#define KPOOL_TAIL_SPILL_FUNC_DEFINE(dtype)                                                  \
    extern "C" __global__ __aicore__ void kpool_tail_spill_##dtype(                          \
        GM_ADDR tailCache, GM_ADDR k, GM_ADDR gate, GM_ADDR queryStartLoc, GM_ADDR lens,     \
        GM_ADDR tailBlockTable, GM_ADDR positions, uint32_t numReqs, uint32_t numTokens,     \
        uint32_t headDim, uint32_t cap, uint32_t tailBlocks, uint32_t kStrideT,              \
        uint32_t gateStrideT, uint32_t tailStrideT)                                          \
    {                                                                                        \
        KpoolTailSpill op;                                                                   \
        op.Init(tailCache, k, gate, queryStartLoc, lens, tailBlockTable, positions, numReqs, \
                numTokens, headDim, cap, tailBlocks, kStrideT, gateStrideT, tailStrideT);    \
        op.Process();                                                                        \
    }
#else
#define KPOOL_TAIL_COMPRESS_FUNC_DEFINE(dtype)                                                    \
    extern "C" __global__ __aicore__ void kpool_tail_compress_##dtype(                            \
        GM_ADDR tailCache, GM_ADDR indexerCache, GM_ADDR k, GM_ADDR gate, GM_ADDR ape,            \
        GM_ADDR positions, GM_ADDR queryStartLoc, GM_ADDR lens, GM_ADDR cachedLens,               \
        GM_ADDR slotMapping, GM_ADDR tailBlockTable, uint32_t numReqs, uint32_t numTokens,        \
        uint32_t headDim, uint32_t kpool, uint32_t cap, uint32_t tailBlocks,                      \
        uint32_t indexerBlockSize, uint32_t idxBlocks, uint32_t mainBlockSize, uint32_t kStrideT, \
        uint32_t gateStrideT, uint32_t tailStrideT, uint32_t idxStrideT)                          \
    {                                                                                             \
        (void)tailCache;                                                                          \
        (void)indexerCache;                                                                       \
        (void)k;                                                                                  \
        (void)gate;                                                                               \
        (void)ape;                                                                                \
        (void)positions;                                                                          \
        (void)queryStartLoc;                                                                      \
        (void)lens;                                                                               \
        (void)cachedLens;                                                                         \
        (void)slotMapping;                                                                        \
        (void)tailBlockTable;                                                                     \
        (void)numReqs;                                                                            \
        (void)numTokens;                                                                          \
        (void)headDim;                                                                            \
        (void)kpool;                                                                              \
        (void)cap;                                                                                \
        (void)tailBlocks;                                                                         \
        (void)indexerBlockSize;                                                                   \
        (void)idxBlocks;                                                                          \
        (void)mainBlockSize;                                                                      \
        (void)kStrideT;                                                                           \
        (void)gateStrideT;                                                                        \
        (void)tailStrideT;                                                                        \
        (void)idxStrideT;                                                                         \
    }

#define KPOOL_TAIL_SPILL_FUNC_DEFINE(dtype)                                              \
    extern "C" __global__ __aicore__ void kpool_tail_spill_##dtype(                      \
        GM_ADDR tailCache, GM_ADDR k, GM_ADDR gate, GM_ADDR queryStartLoc, GM_ADDR lens, \
        GM_ADDR tailBlockTable, GM_ADDR positions, uint32_t numReqs, uint32_t numTokens, \
        uint32_t headDim, uint32_t cap, uint32_t tailBlocks, uint32_t kStrideT,          \
        uint32_t gateStrideT, uint32_t tailStrideT)                                      \
    {                                                                                    \
        (void)tailCache;                                                                 \
        (void)k;                                                                         \
        (void)gate;                                                                      \
        (void)queryStartLoc;                                                             \
        (void)lens;                                                                      \
        (void)tailBlockTable;                                                            \
        (void)positions;                                                                 \
        (void)numReqs;                                                                   \
        (void)numTokens;                                                                 \
        (void)headDim;                                                                   \
        (void)cap;                                                                       \
        (void)tailBlocks;                                                                \
        (void)kStrideT;                                                                  \
        (void)gateStrideT;                                                               \
        (void)tailStrideT;                                                               \
    }
#endif
