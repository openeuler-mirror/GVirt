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
                                GM_ADDR routingMap, uint32_t numTokens, uint32_t numRoutedExperts,
                                uint32_t topK, bool normTopKProb)
    {
        set_mask_norm();
        this->socresGm.SetGlobalBuffer((__gm__ Dtype *)scores);
        this->weightsMapGm.SetGlobalBuffer((__gm__ Dtype *)weightsMap);
        this->indicesGm.SetGlobalBuffer((__gm__ uint32_t *)indices);
        this->routingMapGm.SetGlobalBuffer((__gm__ uint32_t *)routingMap);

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
        uint64_t off = 0;
        socresInUb = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, pad / sizeof(float));
        off += pad;
        indicesInUb =
            LocalTensor<uint32_t>(TPosition::VECCALC, (uint32_t)off, idxPad / sizeof(uint32_t));
        off += idxPad;
        routingMapOutUb =
            LocalTensor<uint32_t>(TPosition::VECCALC, (uint32_t)off, pad / sizeof(uint32_t));
        off += pad;
        weightsOutUb = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, pad / sizeof(float));
        off += pad;
        calcUb = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, idxPad / sizeof(float));
        off += idxPad;
        // Brcb reinterprets reduceTmp as uint32 in place: ReinterpretCast at the
        // call sites, matching the old vbrcb (__ubuf__ uint32_t *) casts.
        reduceTmpUb = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off,
                                         VECTOR_MAX_BYTESIZE / sizeof(float));
        off += VECTOR_MAX_BYTESIZE;
        sortTmpUb =
            LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, 2 * idxPad / sizeof(float));
        off += 2 * idxPad;
        sortMrgTmpUb =
            LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, 2 * idxPad / sizeof(float));
        off += 2 * idxPad;
        weightsTopKUb = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off,
                                           VECTOR_MAX_BYTESIZE / sizeof(float));
        off += VECTOR_MAX_BYTESIZE;
        indicesTopKUb = LocalTensor<uint32_t>(TPosition::VECCALC, (uint32_t)off,
                                              VECTOR_MAX_BYTESIZE / sizeof(uint32_t));
        if constexpr (std::is_same<Dtype, bfloat16_t>::value) {
            off += pad;
            socresInTmpUb =
                LocalTensor<Dtype>(TPosition::VECCALC, (uint32_t)off, padDtype / sizeof(Dtype));
            off += padDtype;
            weightsOutTmpUb =
                LocalTensor<Dtype>(TPosition::VECCALC, (uint32_t)off, padDtype / sizeof(Dtype));
        }
        // GatherMask pattern-form src0 (topSort = sortTmp/sortMrgTmp) invariant:
        // keep the whole layout below the guard line (UB_GATHERMASK_GUARD).
        assert(off <= UB_SIZE - UB_GATHERMASK_GUARD);
    }

    __aicore__ inline void Run()
    {
        SetAtomicNone();
        // Mask state: SelectTopK's GatherMask leaves the (0, mask) residue in
        // the mask register (the restore lines below clean it up), and the
        // kernel_macro.h ReduceMax/ReduceSum/MrgSort helpers follow the "enter
        // with set_mask_norm, leave with the full mask restored" convention, so
        // the global mask init stays.
        set_mask_norm();
        set_vector_mask((uint64_t)-1, (uint64_t)-1);
        // Prepare the identity indices, shared by all tokens.
        DataCopyPad(indicesInUb, indicesGm[0],
                    DataCopyExtParams(1, (uint32_t)(nRoutedExperts * sizeof(uint32_t)), 0, 0, 0),
                    DataCopyPadExtParams<uint32_t>());
        PipeBarrier<PIPE_ALL>();
        InitSortTail();
        // Split the tokens across cores.
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        for (int tokenIdx = GetBlockIdx(); tokenIdx < nTokens; tokenIdx += GetBlockNum()) {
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
            indicesInUb.SetValue(i, 0);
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
        // materialize it as a float local before SetValue (which instantiates
        // on the argument type; same pattern as sigmoid_topk.h).
        const float tailFill = FLOAT_MIN;
        for (uint32_t i = nRoutedExperts; i < nSortScores; i++) {
            calcUb.SetValue(i, tailFill);
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void InitOutBuf()
    {
        // init routingMap
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        // Level-0 isSetMask=false: both counts are exact full-repeat envelopes
        // (64 u32 / repeat x 64 fp32), so the entry-pinned full mask covers the
        // identical lanes without the count form's per-call mask dance.
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        Duplicate<uint32_t, false>(routingMapOutUb, uint32_t(0), fullMask, 1, (uint16_t)1,
                                   (uint8_t)8);
        PipeBarrier<PIPE_V>();
        // init weights
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        Duplicate<float, false>(weightsOutUb, float(0), fullMask,
                                (uint8_t)DIV_ROUND_UP(nRoutedExperts, VECTOR_MAX_NUM_OF_FP32),
                                (uint16_t)1, (uint8_t)8);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void CopyInScores(int tokenIdx)
    {
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        if constexpr (std::is_same<Dtype, float>::value) {
            DataCopyPad(socresInUb, socresGm[tokenIdx * nRoutedExperts],
                        DataCopyExtParams(1, (uint32_t)(nRoutedExperts * sizeof(Dtype)), 0, 0, 0),
                        DataCopyPadExtParams<Dtype>());
        } else if constexpr (std::is_same<Dtype, bfloat16_t>::value) {
            DataCopyPad(socresInTmpUb, socresGm[tokenIdx * nRoutedExperts],
                        DataCopyExtParams(1, (uint32_t)(nRoutedExperts * sizeof(Dtype)), 0, 0, 0),
                        DataCopyPadExtParams<Dtype>());
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }

    __aicore__ inline void CalcSoftmax()
    {
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        if constexpr (std::is_same<Dtype, bfloat16_t>::value) {
            uint64_t repeatf32 = DIV_ROUND_UP(nRoutedExperts, VECTOR_MAX_NUM_OF_FP32);
            // Up-convert the bf16 row to fp32 (shared helper; the envelope
            // covers repeatf32*64 lanes).
            ConvertInput(socresInUb, socresInTmpUb, (uint16_t)repeatf32);
            PipeBarrier<PIPE_V>();
        }

        int repeat = DIV_ROUND_UP(nRoutedExperts, VECTOR_MAX_NUM_OF_FP32);
        // Level-0 mask[]: {lo, hi} = the full mask, matching the call site's
        // pinned full-mask state.
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        // max_socres
        ReduceMax(reduceTmpUb, socresInUb, nRoutedExperts);
        // Broadcast the max over a full block.
        Brcb(reduceTmpUb.ReinterpretCast<uint32_t>(), reduceTmpUb.ReinterpretCast<uint32_t>(), 1,
             BrcbRepeatParams(0, 0));
        PipeBarrier<PIPE_V>();
        // socres_i - max_socres
        // src1BlkStride=0 keeps the per-32B-block broadcast (each block reads
        // reduceTmp block 0 = max from the Brcb window); Level-2 would
        // normalize the stride and read outside it, so pass Level-0 with the
        // original strides.
        Sub<float, false>(calcUb, socresInUb, reduceTmpUb, fullMask, (uint8_t)repeat,
                          BinaryRepeatParams(1, 1, 0, 8, 8, 0));
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        // EXP = exp(socres_i - max_socres)
        Exp<float, false>(calcUb, calcUb, (uint64_t)-1, (uint8_t)repeat,
                          UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        // SUM = sum(exp(socres_i - max_socres))
        ReduceSum(reduceTmpUb, calcUb, nRoutedExperts);
        // Broadcast the sum over a full block.
        Brcb(reduceTmpUb.ReinterpretCast<uint32_t>(), reduceTmpUb.ReinterpretCast<uint32_t>(), 1,
             BrcbRepeatParams(0, 0));
        PipeBarrier<PIPE_V>();
        // EXP/SUM
        Div<float, false>(calcUb, calcUb, reduceTmpUb, fullMask, (uint8_t)repeat,
                          BinaryRepeatParams(1, 1, 0, 8, 8, 0));
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void SelectTopK()
    {
        // Re-pin the padding lanes to FLOAT_MIN before sorting, else the merge
        // reads uninitialized lanes.
        PadCalcTail();
        // Sort in blocks of 32 elements each.
        Sort32(sortTmpUb, calcUb, indicesInUb, (int32_t)(nSortScores / SORT_BLOCK_SIZE));
        PipeBarrier<PIPE_V>();
        // MrgSort() folds every vbitsort block into one descending run. Multi-repeat
        // levels merge four equal, full-width queues; only the final/remain level
        // prunes to topK. The result lands in sortTmp or sortMrgTmp depending on
        // how many merge levels ran, hence the returned tensor window.
        LocalTensor<float> topSort;
        MrgSort(sortTmpUb, sortMrgTmpUb, nSortScores / SORT_BLOCK_SIZE, topSort, topK);
        PipeBarrier<PIPE_V>();
        // Extract the index payload.
        // GatherMask pattern 2 (odd lanes) takes the index of each (score,
        // index) pair, pattern 1 (even lanes) the score/weights payload; the
        // per-repeat element budget is the full 64-lane window (the calls run
        // under the pinned full mask). The dav_c220 impl switches to count-mask
        // mode and programs set_vector_mask(0, mask) around vreducev2, leaving
        // the (0, mask) residue in the register (SetMaskNorm only switches back
        // to normal mode), so the full-mask restore below is mandatory.
        uint64_t rsvdCnt = 0;
        // Pattern-form src0 (topSort) sits in the capped low-region layout; the
        // dummy src1 (src0 + 4096B) stays inside UB (UB_GATHERMASK_GUARD).
        GatherMask(indicesTopKUb, topSort.ReinterpretCast<uint32_t>(), (uint8_t)2, true,
                   VECTOR_MAX_NUM_OF_FP32, GatherMaskParams(1, 1, 8, 0), rsvdCnt);
        PipeBarrier<PIPE_V>();
        // Extract the weights payload.
        GatherMask(weightsTopKUb.ReinterpretCast<uint32_t>(), topSort.ReinterpretCast<uint32_t>(),
                   (uint8_t)1, true, VECTOR_MAX_NUM_OF_FP32, GatherMaskParams(1, 1, 8, 0), rsvdCnt);
        set_vector_mask((uint64_t)-1, (uint64_t)-1);
        PipeBarrier<PIPE_V>();
        // weights.sum(dim=-1, keepdim=True)
        ReduceSum(reduceTmpUb, weightsTopKUb, topK);
        // Broadcast the sum over a full block.
        Brcb(reduceTmpUb.ReinterpretCast<uint32_t>(), reduceTmpUb.ReinterpretCast<uint32_t>(), 1,
             BrcbRepeatParams(0, 0));
        PipeBarrier<PIPE_V>();
        // weights /= weights.sum(dim=-1, keepdim=True)
        if (normTopKProb) {
            // src1BlkStride=0 keeps the per-32B-block broadcast (same
            // rationale as CalcSoftmax).
            uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
            Div<float, false>(weightsTopKUb, weightsTopKUb, reduceTmpUb, fullMask, 1,
                              BinaryRepeatParams(1, 1, 0, 8, 8, 0));
            PipeBarrier<PIPE_V>();
        }
        SetFlag<HardEvent::V_S>(EVENT_ID0);
    }

    __aicore__ inline void FillOutMap()
    {
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        for (int i = 0; i < topK; ++i) {
            // Raw UB derefs: GetValue's __inout_pipe__(S) adds implicit per-read
            // pipe handling; the V_S wait above orders the topk results.
            uint32_t idx =
                *(reinterpret_cast<__ubuf__ uint32_t *>(indicesTopKUb.GetPhyAddr()) + (uint32_t)i);
            // kernel_macro.h bitmapSet: retained raw-pointer helper (u64 bit
            // set); the u64 view of routingMapOut bridges via GetPhyAddr().
            bitmapSet((__ubuf__ uint64_t *)routingMapOutUb.GetPhyAddr(), idx);
            weightsOutUb.SetValue(
                idx, *(reinterpret_cast<__ubuf__ float *>(weightsTopKUb.GetPhyAddr()) + i));
        }
        if constexpr (std::is_same<Dtype, bfloat16_t>::value) {
            uint64_t repeatf32 = DIV_ROUND_UP(nRoutedExperts, VECTOR_MAX_NUM_OF_FP32);
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
            // Down-convert the fp32 weights to bf16 (round-to-nearest-even).
            ConvertOutput(weightsOutTmpUb, weightsOutUb, (uint16_t)repeatf32);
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

        // copy out indices map
        DataCopyPad(
            routingMapGm[tokenIdx * nRoutedExperts / BIT_SIZE_OF_U32], routingMapOutUb,
            DataCopyExtParams(1, (uint32_t)(nRoutedExperts * sizeof(uint32_t) / BIT_SIZE_OF_U32), 0,
                              0, 0));
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        // copy out weight map
        if constexpr (std::is_same<Dtype, float>::value) {
            DataCopyPad(weightsMapGm[tokenIdx * nRoutedExperts], weightsOutUb,
                        DataCopyExtParams(1, (uint32_t)(nRoutedExperts * sizeof(Dtype)), 0, 0, 0));
        } else if constexpr (std::is_same<Dtype, bfloat16_t>::value) {
            DataCopyPad(weightsMapGm[tokenIdx * nRoutedExperts], weightsOutTmpUb,
                        DataCopyExtParams(1, (uint32_t)(nRoutedExperts * sizeof(Dtype)), 0, 0, 0));
        }
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
    }

private:
    uint32_t nTokens;
    uint32_t nRoutedExperts;
    uint32_t topK;
    bool normTopKProb;
    uint32_t nSortScores;  // nRoutedExperts padded up to >= 4 * SORT_BLOCK_SIZE for vmrgsort4

    GlobalTensor<Dtype> socresGm;
    GlobalTensor<Dtype> weightsMapGm;
    GlobalTensor<uint32_t> indicesGm;
    GlobalTensor<uint32_t> routingMapGm;

    // One same-address LocalTensor view per UB slot (AscendC call surface):
    // DataCopyPad/Cast/Duplicate/Brcb/Sort32, the Level-0 Sub/Div and the
    // kernel_macro.h ReduceMax/ReduceSum/MrgSort helpers go through the
    // tensors; the retained raw-pointer surface (bitmapSet) bridges back
    // through GetPhyAddr(), the Brcb uint32 reinterpret and the pattern-form
    // GatherMask payloads go through ReinterpretCast, and the S-pipe scalar
    // accesses use SetValue/GetValue; the bf16-only views are bound and used
    // only in the bf16 instantiation.
    LocalTensor<float> socresInUb;
    LocalTensor<uint32_t> indicesInUb;
    LocalTensor<uint32_t> routingMapOutUb;
    LocalTensor<float> weightsOutUb;
    LocalTensor<float> calcUb;
    LocalTensor<float> reduceTmpUb;
    LocalTensor<float> sortTmpUb;
    LocalTensor<float> sortMrgTmpUb;
    LocalTensor<float> weightsTopKUb;
    LocalTensor<uint32_t> indicesTopKUb;
    LocalTensor<Dtype> socresInTmpUb;
    LocalTensor<Dtype> weightsOutTmpUb;
};

#define SOFTMAX_TOPK_FUNC_DEFINE(dtype)                                                     \
    extern "C" __global__ __aicore__ void softmax_topk_##dtype(                             \
        GM_ADDR scores, GM_ADDR indices, GM_ADDR weightsMap, GM_ADDR routingMap,            \
        uint32_t numTokens, uint32_t numRoutedExperts, uint32_t topK, bool normTopKProb)    \
    {                                                                                       \
        SoftmaxTopK<dtype> op;                                                              \
        op.Init(scores, indices, weightsMap, routingMap, numTokens, numRoutedExperts, topK, \
                normTopKProb);                                                              \
        op.Run();                                                                           \
    }
#else
#define SOFTMAX_TOPK_FUNC_DEFINE(dtype)                                                  \
    extern "C" __global__ __aicore__ void softmax_topk_##dtype(                          \
        GM_ADDR scores, GM_ADDR indices, GM_ADDR weightsMap, GM_ADDR routingMap,         \
        uint32_t numTokens, uint32_t numRoutedExperts, uint32_t topK, bool normTopKProb) \
    {                                                                                    \
    }
#endif
