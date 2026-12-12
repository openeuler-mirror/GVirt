/*
 * Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
 */
#pragma once
#include "kernel_macro.h"
#include "kernel_operator.h"

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
constexpr uint32_t BIT_SIZE_OF_U32 = 32;

template <typename Dtype>
class SoftmaxTopK
{
public:
    __aicore__ inline SoftmaxTopK() = default;

    __aicore__ inline void Init(GM_ADDR scores, GM_ADDR indices, GM_ADDR weightsMap,
                                GM_ADDR routingMap, GM_ADDR routingTable, uint32_t numTokens,
                                uint32_t numRoutedExperts, uint32_t numPhysicalExperts,
                                uint32_t numRows, uint32_t topK, bool normTopKProb)
    {
        set_mask_norm();
        // Raw __gm__ members (baseline storage form): the tensor views are
        // pinned at each use site via GmView so the position stays type-level.
        this->socresGm = reinterpret_cast<__gm__ Dtype *>(scores);
        this->weightsMapGm = reinterpret_cast<__gm__ Dtype *>(weightsMap);
        this->indicesGm = reinterpret_cast<__gm__ uint32_t *>(indices);
        this->routingMapBytesGm = reinterpret_cast<__gm__ uint8_t *>(routingMap);
        // EPLB: routingTable [numRows, nRoutedExperts] int32 logical->physical table; token
        // row t scatters through table[t % numRows] (replica rotation baked in). Null = no
        // remap, logical ids at nRoutedExperts width.
        this->eplb = routingTable != nullptr;
        if (this->eplb) {
            this->routingTableGm = reinterpret_cast<__gm__ uint32_t *>(routingTable);
        }
        this->numRows = numRows;
        this->nOut = this->eplb ? numPhysicalExperts : nRoutedExperts;

        this->nTokens = numTokens;
        this->nRoutedExperts = numRoutedExperts;
        this->topK = topK;
        this->normTopKProb = normTopKProb;
        // SelectTopK() unconditionally 4-way merges (vmrgsort4 with validBits=0xF), so the bitonic
        // sort must hand it at least 4 * SORT_BLOCK_SIZE candidates. With fewer routed experts
        // vbitsort fills only nRoutedExperts/SORT_BLOCK_SIZE blocks and the merge would consume
        // uninitialised sortTmp lanes, silently corrupting topK. Pad the sort width up and size
        // every sort-touched buffer for it. Mirrors the fix already in sigmoid_topk.h.
        this->nSortScores = MAX(numRoutedExperts, (uint32_t)(4 * SORT_BLOCK_SIZE));

        uint32_t pad = ROUND_UP(numRoutedExperts, VECTOR_MAX_NUM_OF_FP32) * sizeof(float);
        uint32_t sortPad = ROUND_UP(nSortScores, VECTOR_MAX_NUM_OF_FP32) * sizeof(float);
        // indicesIn is DMA'd as nRoutedExperts entries but consumed as nSortScores sort keys, and
        // calc feeds vbitsort at the padded width, so both (and the sort scratch) take the wider.
        // nSortScores >= numRoutedExperts, so idxPad >= pad and they are equal for every
        // nRoutedExperts >= 4 * SORT_BLOCK_SIZE: existing shapes keep their exact UB layout.
        uint32_t idxPad = MAX(pad, sortPad);
        uint32_t padDtype =
            ROUND_UP(numRoutedExperts, VECTOR_MAX_BYTESIZE / sizeof(Dtype)) * sizeof(Dtype);
        // EPLB: output-side buffers are physical-slot wide (nOut), not logical.
        uint32_t padOut = ROUND_UP(nOut, VECTOR_MAX_NUM_OF_FP32) * sizeof(float);
        uint32_t padDtypeOut = ROUND_UP(nOut, VECTOR_MAX_BYTESIZE / sizeof(Dtype)) * sizeof(Dtype);
        uint64_t off = 0;
        // Raw __ubuf__ members (baseline storage form): `off` byte addresses
        // accumulate from 0; the views are pinned at each use site via UbView so
        // the tensor position stays compile-time. The *Elems members carry the
        // element counts for those bindings (the reduceTmp/weightsTopK/
        // indicesTopK windows are VECTOR_MAX_BYTESIZE-sized constants).
        this->fp32BufElems = pad / sizeof(float);
        this->idxBufElems = idxPad / sizeof(float);
        this->sortTmpElems = 2 * idxPad / sizeof(float);
        this->dtypeBufElems = padDtype / sizeof(Dtype);
        // EPLB: output-side element counts (logical width when unbound).
        this->outBufElems = padOut / sizeof(float);
        this->dtypeOutElems = padDtypeOut / sizeof(Dtype);
        socresInUb = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += pad;
        indicesInUb = reinterpret_cast<__ubuf__ uint32_t *>((uintptr_t)off);
        off += idxPad;
        routingMapOutUb = reinterpret_cast<__ubuf__ uint32_t *>((uintptr_t)off);
        off += padOut;
        weightsOutUb = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += padOut;
        calcUb = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += idxPad;
        // Brcb reinterprets reduceTmp as uint32 in place: ReinterpretCast at the
        // call sites, matching the old vbrcb (__ubuf__ uint32_t *) casts.
        reduceTmpUb = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += VECTOR_MAX_BYTESIZE;
        sortTmpUb = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += 2 * idxPad;
        sortMrgTmpUb = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += 2 * idxPad;
        weightsTopKUb = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += VECTOR_MAX_BYTESIZE;
        indicesTopKUb = reinterpret_cast<__ubuf__ uint32_t *>((uintptr_t)off);
        if constexpr (std::is_same<Dtype, bfloat16_t>::value) {
            off += pad;
            socresInTmpUb = reinterpret_cast<__ubuf__ Dtype *>((uintptr_t)off);
            off += padDtype;
            weightsOutTmpUb = reinterpret_cast<__ubuf__ Dtype *>((uintptr_t)off);
            off += padDtypeOut;
        } else {
            // indicesTopK slot: the bf16 path accounts it via the `off += pad` above
            // (pad >= VECTOR_MAX_BYTESIZE); fp32 must account it here or the EPLB table
            // row below would overlap it.
            off += VECTOR_MAX_BYTESIZE;
        }
        // EPLB table row (logical width); S<->MTE2 EVENT_ID2 ring: CopyIn fills, FillOutMap reads.
        tableRowUb = reinterpret_cast<__ubuf__ uint32_t *>((uintptr_t)off);
        off += pad;
        // GatherMask pattern-form src0 (topSort = sortTmp/sortMrgTmp) invariant:
        // keep the whole layout below the guard line (UB_GATHERMASK_GUARD).
        assert(off <= UB_SIZE - UB_GATHERMASK_GUARD);
    }

    __aicore__ inline void Run()
    {
        SetAtomicNone();
        // Mask state: the kernel_macro.h ReduceMax/ReduceSum/MrgSort helpers
        // follow the "enter with set_mask_norm, leave with the full mask
        // restored" convention, and the GatherMask fork (dav_c220 window pin /
        // dav_c310 DINTLV) relies on the normal/full-mask entry state like the
        // Level-0 calls below, so the global mask init stays.
        set_mask_norm();
        set_vector_mask((uint64_t)-1, (uint64_t)-1);
        // Prepare the identity indices, shared by all tokens.
        DataCopyPad(UbView(indicesInUb, idxBufElems), GmView(indicesGm),
                    DataCopyExtParams(1, (uint32_t)(nRoutedExperts * sizeof(uint32_t)), 0, 0, 0),
                    DataCopyPadExtParams<uint32_t>());
        PipeBarrier<PIPE_ALL>();
        InitSortTail();
        // Split the tokens across cores.
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        // EPLB table row slot ring: S->MTE2 EVENT_ID2 (free) pairs MTE2->S EVENT_ID2 (filled).
        if (eplb) {
            SetFlag<HardEvent::S_MTE2>(EVENT_ID2);
        }
        for (int tokenIdx = block_idx; tokenIdx < nTokens; tokenIdx += block_num) {
            // Init the output buffers
            InitOutBuf();
            // Copy in the scores
            CopyInScores(tokenIdx);
            // Softmax
            CalcSoftmax();
            // Sort and select topK
            SelectTopK();
            // Fill the sparse outputs
            FillOutMap();
            // Copy out
            CopyOutMap(tokenIdx);
        }
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        if (eplb) {
            WaitFlag<HardEvent::S_MTE2>(EVENT_ID2);
        }
        PipeBarrier<PIPE_ALL>();
    }

    // vmrgsort4 always merges 4 * SORT_BLOCK_SIZE lanes, so the sort width is padded up to
    // nSortScores. indicesIn is the sort key vector and is DMA'd once for nRoutedExperts entries,
    // so zero the padding lanes here (one-time). index 0 duplicates a real expert but can never be
    // selected, because PadCalcTail() pins its score to FLOAT_MIN, which always sorts last.
    __aicore__ inline void InitSortTail()
    {
        // Early-returns when no padding (nRoutedExperts >= 4 * SORT_BLOCK_SIZE): the loop body
        // and its PIPE_ALL fence are only needed when sort-width padding exists.
        if (nSortScores <= nRoutedExperts) {
            return;
        }
        for (uint32_t i = nRoutedExperts; i < nSortScores; i++) {
            indicesInUb[i] = 0;
        }
        // S-pipe scalar stores must be fenced before the V-pipe sort reads them; PIPE_V is V-only.
        PipeBarrier<PIPE_ALL>();
    }

    // CalcSoftmax() rewrites calc every token over DIV_ROUND_UP(nRoutedExperts,
    // VECTOR_MAX_NUM_OF_FP32) repeats, which can reach past nRoutedExperts yet never covers the
    // whole padded width, so the padding lanes are re-pinned per token. Softmax outputs are
    // strictly positive, hence FLOAT_MIN -- not 0 -- is required to guarantee they sort last and
    // never claim a top-K slot. Matches the padding convention in topk.h / sigmoid_topk.h.
    // Early-returns for every nRoutedExperts >= 4 * SORT_BLOCK_SIZE: no cost on existing shapes.
    __aicore__ inline void PadCalcTail()
    {
        if (nSortScores <= nRoutedExperts) {
            return;
        }
        // Fence CalcSoftmax()'s V-pipe writes first. When calcRepeat * VECTOR_MAX_NUM_OF_FP32
        // reaches past nRoutedExperts (e.g. 96 experts -> 2 repeats -> 128 lanes), those V writes
        // overlap the padding lanes: without this barrier the S-pipe stores below can retire
        // before them and be overwritten with in-flight garbage, silently polluting topK.
        PipeBarrier<PIPE_ALL>();
        // FLOAT_MIN is a double literal and aicore forbids double conversions:
        // materialize it as a float local before the tail-fill stores (same
        // pattern as sigmoid_topk.h).
        const float tailFill = FLOAT_MIN;
        for (uint32_t i = nRoutedExperts; i < nSortScores; i++) {
            calcUb[i] = tailFill;
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void InitOutBuf()
    {
        // Level-0 isSetMask=false: both counts are exact full-repeat envelopes
        // (64 u32 / repeat x 64 fp32), so the entry-pinned full mask covers the
        // identical lanes without the count form's per-call mask dance.
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        // init routingMap
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        Duplicate<uint32_t, false>(UbView(routingMapOutUb, outBufElems), uint32_t(0), fullMask, 1,
                                   (uint16_t)1, (uint8_t)8);
        PipeBarrier<PIPE_V>();
        // init weights
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        Duplicate<float, false>(UbView(weightsOutUb, outBufElems), float(0), fullMask,
                                (uint8_t)DIV_ROUND_UP(nOut, VECTOR_MAX_NUM_OF_FP32), (uint16_t)1,
                                (uint8_t)8);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void CopyInScores(int tokenIdx)
    {
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        if constexpr (std::is_same<Dtype, float>::value) {
            DataCopyPad(UbView(socresInUb, fp32BufElems),
                        GmView(socresGm + (uint64_t)tokenIdx * nRoutedExperts),
                        DataCopyExtParams(1, (uint32_t)(nRoutedExperts * sizeof(Dtype)), 0, 0, 0),
                        DataCopyPadExtParams<Dtype>());
        } else if constexpr (std::is_same<Dtype, bfloat16_t>::value) {
            DataCopyPad(UbView(socresInTmpUb, dtypeBufElems),
                        GmView(socresGm + (uint64_t)tokenIdx * nRoutedExperts),
                        DataCopyExtParams(1, (uint32_t)(nRoutedExperts * sizeof(Dtype)), 0, 0, 0),
                        DataCopyPadExtParams<Dtype>());
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        // EPLB: table row queued after the scores-ready flag so the handoff never waits
        // on the table DMA (sqrtsoftplus's shape).
        if (eplb) {
            WaitFlag<HardEvent::S_MTE2>(EVENT_ID2);
            DataCopyPad(
                UbView(tableRowUb, fp32BufElems),
                GmView(routingTableGm + (uint64_t)(tokenIdx % numRows) * nRoutedExperts),
                DataCopyExtParams(1, (uint32_t)(nRoutedExperts * sizeof(uint32_t)), 0, 0, 0),
                DataCopyPadExtParams<uint32_t>());
            SetFlag<HardEvent::MTE2_S>(EVENT_ID2);
        }
    }

    __aicore__ inline void CalcSoftmax()
    {
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        // Constant-position views over the raw UB members.
        LocalTensor<float> socresIn = UbView(socresInUb, fp32BufElems);
        LocalTensor<float> calc = UbView(calcUb, idxBufElems);
        LocalTensor<float> reduceTmp = UbView(reduceTmpUb, VECTOR_MAX_BYTESIZE / sizeof(float));

        if constexpr (std::is_same<Dtype, bfloat16_t>::value) {
            uint64_t repeatf32 = DIV_ROUND_UP(nRoutedExperts, VECTOR_MAX_NUM_OF_FP32);
            // Up-convert the bf16 row to fp32 (shared helper; the envelope
            // covers repeatf32*64 lanes).
            ConvertInput(socresIn, UbView(socresInTmpUb, dtypeBufElems), (uint16_t)repeatf32);
            PipeBarrier<PIPE_V>();
        }

        int repeat = DIV_ROUND_UP(nRoutedExperts, VECTOR_MAX_NUM_OF_FP32);
        // Level-0 mask[]: {lo, hi} = the full mask, matching the call site's
        // pinned full-mask state.
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        // max_socres
        ReduceMax(reduceTmpUb, socresInUb, nRoutedExperts);
        // Broadcast the max over a full block.
        Brcb(reduceTmp.ReinterpretCast<uint32_t>(), reduceTmp.ReinterpretCast<uint32_t>(), 1,
             BrcbRepeatParams(0, 0));
        PipeBarrier<PIPE_V>();
        // socres_i - max_socres
        // src1BlkStride=0 keeps the per-32B-block broadcast (each block reads
        // reduceTmp block 0 = max from the Brcb window); Level-2 would
        // normalize the stride and read outside it, so pass Level-0 with the
        // original strides.
        Sub<float, false>(calc, socresIn, reduceTmp, fullMask, (uint8_t)repeat,
                          BinaryRepeatParams(1, 1, 0, 8, 8, 0));
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        // EXP = exp(socres_i - max_socres): repeat*64 is an exact full repeat
        // envelope, so the isSetMask=false form reads the pinned full mask.
        Exp<float, false>(calc, calc, fullMask, (uint8_t)repeat, UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        // SUM = sum(exp(socres_i - max_socres))
        ReduceSum(reduceTmpUb, calcUb, nRoutedExperts);
        // Broadcast the sum over a full block.
        Brcb(reduceTmp.ReinterpretCast<uint32_t>(), reduceTmp.ReinterpretCast<uint32_t>(), 1,
             BrcbRepeatParams(0, 0));
        PipeBarrier<PIPE_V>();
        // EXP/SUM
        Div<float, false>(calc, calc, reduceTmp, fullMask, (uint8_t)repeat,
                          BinaryRepeatParams(1, 1, 0, 8, 8, 0));
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void SelectTopK()
    {
        // Constant-position views over the raw UB members.
        LocalTensor<float> sortTmp = UbView(sortTmpUb, sortTmpElems);
        LocalTensor<float> sortMrgTmp = UbView(sortMrgTmpUb, sortTmpElems);
        LocalTensor<float> calc = UbView(calcUb, idxBufElems);
        LocalTensor<float> weightsTopK = UbView(weightsTopKUb, VECTOR_MAX_BYTESIZE / sizeof(float));
        LocalTensor<uint32_t> indicesTopK =
            UbView(indicesTopKUb, VECTOR_MAX_BYTESIZE / sizeof(uint32_t));
        LocalTensor<float> reduceTmp = UbView(reduceTmpUb, VECTOR_MAX_BYTESIZE / sizeof(float));
        // Re-pin the padding lanes to FLOAT_MIN before sorting, else the merge
        // reads uninitialized lanes.
        PadCalcTail();
        // Sort in blocks of 32 elements each.
        Sort32(sortTmp, calc, UbView(indicesInUb, idxBufElems),
               (int32_t)(nSortScores / SORT_BLOCK_SIZE));
        PipeBarrier<PIPE_V>();
        // MrgSort() folds every vbitsort block into one descending run. Multi-repeat
        // levels merge four equal, full-width queues; only the final/remain level
        // prunes to topK. The result lands in sortTmp or sortMrgTmp depending on
        // how many merge levels ran, hence the returned buffer address.
        __ubuf__ float *topSort;
        MrgSort(sortTmpUb, sortMrgTmpUb, nSortScores / SORT_BLOCK_SIZE, &topSort, topK);
        PipeBarrier<PIPE_V>();
        // Extract the index payload (pattern 2 = odd lanes) and the weights
        // payload (pattern 1 = even lanes) under the pinned full mask; on
        // dav_c310 KmGatherMaskDintlv<true, true> runs both extractions as
        // separate count-mode squeezes. Arch rationale in kernel_macro.h:
        // KmGatherMask / KmGatherMaskDintlv.
#if defined(__DAV_C220_VEC__)
        KmGatherMask(indicesTopK, UbView((__ubuf__ uint32_t *)topSort, sortTmpElems), (uint8_t)2,
                     GatherMaskParams(1, 1, 8, 0));
        PipeBarrier<PIPE_V>();
        KmGatherMask(weightsTopK.ReinterpretCast<uint32_t>(),
                     UbView((__ubuf__ uint32_t *)topSort, sortTmpElems), (uint8_t)1,
                     GatherMaskParams(1, 1, 8, 0));
#else  // __DAV_C310_VEC__
        KmGatherMaskDintlv<true, true>((__ubuf__ uint32_t *)weightsTopKUb, indicesTopKUb,
                                       (__ubuf__ uint32_t *)topSort, 1);
#endif
        PipeBarrier<PIPE_V>();
        // weights.sum(dim=-1, keepdim=True)
        ReduceSum(reduceTmpUb, weightsTopKUb, topK);
        // Broadcast the sum over a full block.
        Brcb(reduceTmp.ReinterpretCast<uint32_t>(), reduceTmp.ReinterpretCast<uint32_t>(), 1,
             BrcbRepeatParams(0, 0));
        PipeBarrier<PIPE_V>();
        // weights /= weights.sum(dim=-1, keepdim=True)
        if (normTopKProb) {
            // src1BlkStride=0 keeps the per-32B-block broadcast (same
            // rationale as CalcSoftmax).
            uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
            Div<float, false>(weightsTopK, weightsTopK, reduceTmp, fullMask, 1,
                              BinaryRepeatParams(1, 1, 0, 8, 8, 0));
            PipeBarrier<PIPE_V>();
        }
        SetFlag<HardEvent::V_S>(EVENT_ID0);
    }

    __aicore__ inline void FillOutMap()
    {
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        if (eplb) {
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID2);
        }
        for (int i = 0; i < topK; ++i) {
            // Raw UB derefs: GetValue's __inout_pipe__(S) adds implicit per-read
            // pipe handling; the V_S wait above orders the topk results.
            uint32_t idx = *(indicesTopKUb + (uint32_t)i);
            if (eplb) {
                idx = tableRowUb[idx];
                if (idx >= nOut) {
                    continue;
                }
            }
            // kernel_macro.h bitmapSet: retained raw-pointer helper (u64 bit
            // set); the raw __ubuf__ member feeds it directly.
            bitmapSet((__ubuf__ uint64_t *)routingMapOutUb, idx);
            weightsOutUb[idx] = *(weightsTopKUb + i);
        }
        if (eplb) {
            SetFlag<HardEvent::S_MTE2>(EVENT_ID2);
        }
        if constexpr (std::is_same<Dtype, bfloat16_t>::value) {
            uint64_t repeatf32 = DIV_ROUND_UP(nOut, VECTOR_MAX_NUM_OF_FP32);
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
            // Down-convert the fp32 weights to bf16 (round-to-nearest-even).
            ConvertOutput(UbView(weightsOutTmpUb, dtypeOutElems), UbView(weightsOutUb, outBufElems),
                          (uint16_t)repeatf32);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        } else if constexpr (std::is_same<Dtype, float>::value) {
            SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        }
    }

    __aicore__ inline void CopyOutMap(int tokenIdx)
    {
        if constexpr (std::is_same<Dtype, bfloat16_t>::value) {
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        } else if constexpr (std::is_same<Dtype, float>::value) {
            WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        }

        // BIT1 rows are DIV_ROUND_UP(nOut, 8) bytes (272 experts -> 34B): the row stride is not
        // always a 4B multiple, so rows are addressed through the uint8 view (u32 element
        // indexing reaches every row only when nOut % 32 == 0).
        DataCopyPad(GmView(routingMapBytesGm + (uint64_t)tokenIdx * DIV_ROUND_UP(nOut, 8)),
                    UbView((__ubuf__ uint8_t *)routingMapOutUb, DIV_ROUND_UP(nOut, 8)),
                    DataCopyExtParams(1, (uint32_t)DIV_ROUND_UP(nOut, 8), 0, 0, 0));
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        // copy out weight map
        if constexpr (std::is_same<Dtype, float>::value) {
            DataCopyPad(GmView(weightsMapGm + (uint64_t)tokenIdx * nOut),
                        UbView(weightsOutUb, outBufElems),
                        DataCopyExtParams(1, (uint32_t)(nOut * sizeof(Dtype)), 0, 0, 0));
        } else if constexpr (std::is_same<Dtype, bfloat16_t>::value) {
            DataCopyPad(GmView(weightsMapGm + (uint64_t)tokenIdx * nOut),
                        UbView(weightsOutTmpUb, dtypeOutElems),
                        DataCopyExtParams(1, (uint32_t)(nOut * sizeof(Dtype)), 0, 0, 0));
        }
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
    }

private:
    uint32_t nTokens;
    uint32_t nRoutedExperts;
    uint32_t nOut;  // output slots: physical experts with EPLB, else nRoutedExperts
    uint32_t numRows;
    bool eplb;
    uint32_t topK;
    bool normTopKProb;
    uint32_t nSortScores;  // nRoutedExperts padded up to >= 4 * SORT_BLOCK_SIZE for vmrgsort4

    __gm__ Dtype *socresGm;
    __gm__ Dtype *weightsMapGm;
    __gm__ uint32_t *indicesGm;
    __gm__ uint32_t *routingTableGm;    // EPLB
    __gm__ uint8_t *routingMapBytesGm;  // EPLB: uint8 view; bitmap rows are byte-strided

    // Raw UB slots (baseline storage form). The AscendC call surface goes
    // through constant-position UbView bindings at the use sites;
    // DataCopyPad/Cast/Duplicate/Brcb/Sort32, the Level-0 Sub/Div and the
    // kernel_macro.h ReduceMax/ReduceSum/MrgSort helpers consume those views;
    // the retained raw-pointer surface (bitmapSet) consumes the raw pointers
    // directly, the Brcb uint32 reinterpret and the pattern-form GatherMask
    // payloads go through ReinterpretCast, and the S-pipe scalar accesses use
    // SetValue/GetValue on the views; the bf16-only slots are bound and used
    // only in the bf16 instantiation.
    __ubuf__ float *socresInUb;
    __ubuf__ uint32_t *indicesInUb;
    __ubuf__ uint32_t *routingMapOutUb;
    __ubuf__ float *weightsOutUb;
    __ubuf__ float *calcUb;
    __ubuf__ float *reduceTmpUb;
    __ubuf__ float *sortTmpUb;
    __ubuf__ float *sortMrgTmpUb;
    __ubuf__ float *weightsTopKUb;
    __ubuf__ uint32_t *indicesTopKUb;
    __ubuf__ Dtype *socresInTmpUb;
    __ubuf__ Dtype *weightsOutTmpUb;
    __ubuf__ uint32_t *tableRowUb;  // EPLB: this token's table row
    // Element counts for the UbView bindings above (bytes laid out in Init).
    uint32_t fp32BufElems = 0;   // pad / sizeof(float) family
    uint32_t idxBufElems = 0;    // idxPad / sizeof(float) family
    uint32_t sortTmpElems = 0;   // sortTmpUb / sortMrgTmpUb: 2 * idxPad / sizeof(float)
    uint32_t dtypeBufElems = 0;  // bf16 staging slots: padDtype / sizeof(Dtype)
    uint32_t outBufElems = 0;    // EPLB: output slots at padOut / sizeof(float)
    uint32_t dtypeOutElems = 0;  // EPLB: bf16 output slots at padDtypeOut / sizeof(Dtype)
};

#define SOFTMAX_TOPK_FUNC_DEFINE(dtype)                                                  \
    extern "C" __global__ __aicore__ void softmax_topk_##dtype(                          \
        GM_ADDR scores, GM_ADDR indices, GM_ADDR weightsMap, GM_ADDR routingMap,         \
        GM_ADDR routingTable, uint32_t numTokens, uint32_t numRoutedExperts,             \
        uint32_t numPhysicalExperts, uint32_t numRows, uint32_t topK, bool normTopKProb) \
    {                                                                                    \
        SoftmaxTopK<dtype> op;                                                           \
        op.Init(scores, indices, weightsMap, routingMap, routingTable, numTokens,        \
                numRoutedExperts, numPhysicalExperts, numRows, topK, normTopKProb);      \
        op.Run();                                                                        \
    }
#else
#define SOFTMAX_TOPK_FUNC_DEFINE(dtype)                                                  \
    extern "C" __global__ __aicore__ void softmax_topk_##dtype(                          \
        GM_ADDR scores, GM_ADDR indices, GM_ADDR weightsMap, GM_ADDR routingMap,         \
        GM_ADDR routingTable, uint32_t numTokens, uint32_t numRoutedExperts,             \
        uint32_t numPhysicalExperts, uint32_t numRows, uint32_t topK, bool normTopKProb) \
    {                                                                                    \
    }
#endif
