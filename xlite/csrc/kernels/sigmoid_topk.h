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

// #define XLITE_KERNEL_DEBUG
#include "debug.h"

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
constexpr uint32_t BIT_SIZE_OF_U32 = 32;
constexpr uint64_t SORT_RESULT_BLOCK_SIZE = SORT_BLOCK_SIZE * 2;

static __aicore__ inline void DumpBufferIndex(__ubuf__ float *buf, const __gm__ char *name,
                                              int size, int step = 1)
{
    DumpBuffer(buf, name, size, step, 1, true);
}

template <typename Dtype>
class SigmoidTopK
{
public:
    __aicore__ inline SigmoidTopK() = default;

    __aicore__ inline void Init(GM_ADDR scores, GM_ADDR indices, GM_ADDR bias, float scale,
                                GM_ADDR weightsMap, GM_ADDR routingMap, uint32_t numTokens,
                                uint32_t numRoutedExperts, uint32_t nGroup, uint32_t nTopkGroup,
                                uint32_t topK, bool normTopKProb)
    {
        // Norm mask mode from the start (Run's full-window pin below is the
        // value every Level-0 false call reads).
        set_mask_norm();
        this->scoresGm.SetGlobalBuffer((__gm__ Dtype *)scores);
        // Null-bias detection goes through the GlobalTensor itself: a null
        // GM_ADDR leaves GetPhyAddr() == nullptr; the DMA uses the biasGm view.
        this->biasGm.SetGlobalBuffer((__gm__ float *)bias);
        this->weightsMapGm.SetGlobalBuffer((__gm__ Dtype *)weightsMap);
        this->indicesGm.SetGlobalBuffer((__gm__ uint32_t *)indices);
        this->routingMapGm.SetGlobalBuffer((__gm__ uint32_t *)routingMap);

        this->nTokens = numTokens;
        this->nRoutedExperts = numRoutedExperts;
        this->nGroup = nGroup;
        this->nTopkGroup = nTopkGroup;
        this->nExpertsPerGroup = numRoutedExperts / nGroup;
        this->nScores = nGroup == 1 ? numRoutedExperts : (nTopkGroup * nExpertsPerGroup);
        // SelectTopK() unconditionally 4-way merges (vmrgsort4), so the bitonic sort needs at
        // least 4 * SORT_BLOCK_SIZE candidates. Models with few routed experts -- GLM-4.7-Flash
        // has 64 with nGroup=1, so nScores=64 -- would otherwise underflow `tailLen` and make
        // vmrgsort4 read and write past sortTmpUb/sortMrgTmpUb. Pad the sort width up and size
        // every buffer the sort touches for the padded width. For all previously supported shapes
        // sortPad <= pad, so the layout is unchanged (DeepSeek-V3: nScores=128 -> no regression).
        this->nSortScores = MAX(nScores, (uint32_t)(4 * SORT_BLOCK_SIZE));
        this->topK = topK;
        this->normTopKProb = normTopKProb;
        this->scale = scale;
        this->calcRepeat = DIV_ROUND_UP(nRoutedExperts, VECTOR_MAX_NUM_OF_FP32);

        uint32_t pad = ROUND_UP(numRoutedExperts, VECTOR_MAX_NUM_OF_FP32) * sizeof(float);
        uint32_t sortPad = ROUND_UP(nSortScores, VECTOR_MAX_NUM_OF_FP32) * sizeof(float);
        // indicesIn is DMA'd as numRoutedExperts entries but consumed as nSortScores sort keys,
        // so it (and the other sort-touched buffers) must cover the wider of the two.
        uint32_t idxPad = MAX(pad, sortPad);
        uint32_t padDtype =
            ROUND_UP(numRoutedExperts, VECTOR_MAX_BYTESIZE / sizeof(Dtype)) * sizeof(Dtype);
        uint64_t off = 0;
        scoresInUb = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, pad / sizeof(float));
        off += pad;
        biasInUb = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, pad / sizeof(float));
        off += pad;
        indicesInUb =
            LocalTensor<uint32_t>(TPosition::VECCALC, (uint32_t)off, idxPad / sizeof(uint32_t));
        off += idxPad;
        routingMapOutUb =
            LocalTensor<uint32_t>(TPosition::VECCALC, (uint32_t)off, pad / sizeof(uint32_t));
        off += pad;
        weightsOutUb = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, pad / sizeof(float));
        off += pad;
        calcUnbiasedUb = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, pad / sizeof(float));
        off += pad;
        calcUb = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, pad / sizeof(float));
        off += pad;
        scoresUb = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, idxPad / sizeof(float));
        off += idxPad;
        indicesUb =
            LocalTensor<uint32_t>(TPosition::VECCALC, (uint32_t)off, idxPad / sizeof(uint32_t));
        off += idxPad;
        groupScoresUb = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off,
                                           VECTOR_MAX_BYTESIZE / sizeof(float));
        off += VECTOR_MAX_BYTESIZE;
        groupIndicesUb = LocalTensor<uint32_t>(TPosition::VECCALC, (uint32_t)off,
                                               VECTOR_MAX_BYTESIZE / sizeof(uint32_t));
        off += VECTOR_MAX_BYTESIZE;
        reduceTmpUb = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, pad / sizeof(float));
        off += pad;
        sortTmpUb =
            LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, 2 * idxPad / sizeof(float));
        off += 2 * idxPad;
        sortMrgTmpUb =
            LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, 2 * idxPad / sizeof(float));
        off += 2 * idxPad;
        weightsTopKUb = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off,
                                           VECTOR_MAX_BYTESIZE / sizeof(float));
        off += VECTOR_MAX_BYTESIZE;
        indicesTopKUb =
            LocalTensor<uint32_t>(TPosition::VECCALC, (uint32_t)off, pad / sizeof(uint32_t));
        off += pad;
        if constexpr (std::is_same<Dtype, bfloat16_t>::value) {
            scoresInTmpUb =
                LocalTensor<Dtype>(TPosition::VECCALC, (uint32_t)off, padDtype / sizeof(Dtype));
            off += padDtype;
            weightsOutTmpUb =
                LocalTensor<Dtype>(TPosition::VECCALC, (uint32_t)off, padDtype / sizeof(Dtype));
        }
        // GatherMask pattern-form src0 (sortTmpUb/sortMrgTmpUb) invariant: keep the
        // whole layout below the guard line (UB_GATHERMASK_GUARD).
        assert(off <= UB_SIZE - UB_GATHERMASK_GUARD);
    }

    __aicore__ inline void Run()
    {
        SetAtomicNone();
        // Mask state: the retained raw vreducev2-based GatherMask and the
        // kernel_macro.h SetMask/ReduceSum helpers do not self-manage the mask
        // register (the Level-0 isSetMask=false calls below also read the pinned
        // full mask), so the global mask init stays.
        set_mask_norm();
        set_vector_mask((uint64_t)-1, (uint64_t)-1);
        DataCopyPad(indicesInUb, indicesGm,
                    DataCopyExtParams(1, (uint32_t)(nRoutedExperts * sizeof(uint32_t)), 0, 0, 0),
                    DataCopyPadExtParams<uint32_t>());
        // The correction bias is a token-invariant constant, yet it used to ride the per-token
        // MTE2->V flag chain in CopyInScores(): with M=8192 that re-DMA'ed the same 1KB 8192
        // times and made MTE2 the longest pipeline (41% of task duration). Copy it ONCE here,
        // before the loop, fenced by the same PIPE_ALL barrier as the indices copy -- the
        // pattern already used by sqrtsoftplus_hash_topk.h.
        if (biasGm.GetPhyAddr() != nullptr) {
            DataCopyPad(biasInUb, biasGm,
                        DataCopyExtParams(1, (uint32_t)(nRoutedExperts * sizeof(float)), 0, 0, 0),
                        DataCopyPadExtParams<float>());
        }
        PipeBarrier<PIPE_ALL>();
        if (biasGm.GetPhyAddr() == nullptr) {
            // Models with no e_score_correction_bias (GLM-4.7-Flash routes on plain sigmoid) pass
            // a null bias. Zero the UB bias once so the unconditional bias adds in
            // CalcGroupScores() stay exact no-ops instead of DMA'ing an invalid GM address.
            // The count envelope (calcRepeat*64 lanes) covers the whole biasIn buffer
            // exactly (calcRepeat*64*4 == pad). Level-0 under the pinned full mask.
            Duplicate<float, false>(biasInUb, float(0), (uint64_t)-1, (uint8_t)calcRepeat,
                                    (uint16_t)1, (uint8_t)8);
            PipeBarrier<PIPE_V>();
        }
        InitSortTail();
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        for (int tokenIdx = GetBlockIdx(); tokenIdx < nTokens; tokenIdx += GetBlockNum()) {
            InitOutBuf();
            CopyInScores(tokenIdx);
            CalcSigmoid();
            CalcGroupScores();
            SelectTopK();
            FillOutMap();
            CopyOutMap(tokenIdx);
        }
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        PipeBarrier<PIPE_ALL>();
    }

    // vmrgsort4 always merges 4 blocks, so when nScores < 4 * SORT_BLOCK_SIZE the sort width is
    // padded up to nSortScores. The score/indices padding lanes are pinned once here with
    // FLOAT_MIN / index 0: they always sort last, can never claim a top-K slot, and never feed
    // vgather an out-of-range index. The nGroup > 1 gather loop writes exactly nScores lanes, so
    // this one-time fill holds for the whole run; the nGroup == 1 vadd, however, spans
    // calcRepeat * VECTOR_MAX_NUM_OF_FP32 lanes and for a non-64-multiple nRoutedExperts (e.g. 96
    // -> 128 lanes) rewrites the padding every token -- PadScoresTail() re-pins it per token.
    // FLOAT_MIN (finite -3.4e38) rather than -inf, matching the padding convention already used by
    // topk.h and by groupScores above, so vbitsort's bitwise ordering stays well defined.
    // indicesIn is the sort key vector when nGroup == 1; the DMA in Run() only filled
    // nRoutedExperts entries, so its padding is zeroed here once (it is never rewritten).
    __aicore__ inline void InitSortTail()
    {
        if (nSortScores <= nScores) {
            return;
        }
        // FLOAT_MIN is a double literal and aicore forbids double conversions:
        // materialize it as a float local before SetValue (which instantiates
        // on the argument type).
        const float tailFill = FLOAT_MIN;
        for (uint32_t i = nScores; i < nSortScores; i++) {
            scoresUb.SetValue(i, tailFill);
            indicesUb.SetValue(i, 0);
        }
        for (uint32_t i = nRoutedExperts; i < nSortScores; i++) {
            indicesInUb.SetValue(i, 0);
        }
        PipeBarrier<PIPE_ALL>();
    }

    // nGroup == 1: CalcGroupScores()'s vadd rewrites `scores` every token over calcRepeat repeats,
    // which for a non-64-multiple nRoutedExperts reaches into the sort padding and clobbers the
    // one-time FLOAT_MIN fill from InitSortTail(). Re-pin those lanes per token, fenced against
    // the V-pipe writes (leading barrier) and before the V-pipe sort reads them (trailing
    // barrier). nGroup > 1 shapes never rewrite the padding and nSortScores <= nScore shapes have
    // none at all: both early-return at zero cost.
    __aicore__ inline void PadScoresTail()
    {
        if (nGroup != 1 || nSortScores <= nScores) {
            return;
        }
        PipeBarrier<PIPE_ALL>();
        const float tailFill = FLOAT_MIN;
        for (uint32_t i = nScores; i < nSortScores; i++) {
            scoresUb.SetValue(i, tailFill);
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void InitOutBuf()
    {
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        Duplicate<uint32_t, false>(routingMapOutUb, uint32_t(0), (uint64_t)-1, (uint8_t)1,
                                   (uint16_t)1, (uint8_t)8);
        PipeBarrier<PIPE_V>();
        DumpBuffer((__ubuf__ uint32_t *)routingMapOutUb.GetPhyAddr(), "routingMapOut [clean]", 5, 1,
                   0, true);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        Duplicate<float, false>(weightsOutUb, float(0), (uint64_t)-1, (uint8_t)calcRepeat,
                                (uint16_t)1, (uint8_t)8);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void CopyInScores(int tokenIdx)
    {
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        if constexpr (std::is_same<Dtype, float>::value) {
            DataCopyPad(scoresInUb, scoresGm[tokenIdx * nRoutedExperts],
                        DataCopyExtParams(1, (uint32_t)(nRoutedExperts * sizeof(Dtype)), 0, 0, 0),
                        DataCopyPadExtParams<Dtype>());
            PipeBarrier<PIPE_V>();
        } else if constexpr (std::is_same<Dtype, bfloat16_t>::value) {
            DataCopyPad(scoresInTmpUb, scoresGm[tokenIdx * nRoutedExperts],
                        DataCopyExtParams(1, (uint32_t)(nRoutedExperts * sizeof(Dtype)), 0, 0, 0),
                        DataCopyPadExtParams<Dtype>());
            PipeBarrier<PIPE_V>();
        }
        // Only the scores depend on the token; bias was hoisted to Run().
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }

    __aicore__ inline void CalcSigmoid()
    {
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        if constexpr (std::is_same<Dtype, bfloat16_t>::value) {
            // Up-convert the bf16 row to fp32 (shared helper; the envelope
            // covers calcRepeat*64 lanes).
            ConvertInput(scoresInUb, scoresInTmpUb, (uint16_t)calcRepeat);
            PipeBarrier<PIPE_V>();
        }

        // 0 - x. Level-0 isSetMask=false forms (calcRepeat*64 is an exact number
        // of full repeats, so the full mask + repeat is bit-equivalent to the
        // count form): the count forms re-emit set_mask_count + a dynamic
        // set_vector_mask plus a full-mask restore per call; these read the
        // pinned full mask instead.
        Duplicate<float, false>(calcUb, float(0), (uint64_t)-1, (uint8_t)calcRepeat, (uint16_t)1,
                                (uint8_t)8);
        PipeBarrier<PIPE_V>();
        Sub<float, false>(calcUb, calcUb, scoresInUb, (uint64_t)-1, (uint8_t)calcRepeat,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();

        // Release the MTE2 track early so the next token's copy-in overlaps
        // with the exp/div computation below.
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);

        Exp<float, false>(calcUb, calcUb, (uint64_t)-1, (uint8_t)calcRepeat,
                          UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();

        // 1 + exp(-x). NB: the duplicate's dstRepStride was fixed from 0 to 8 here.
        Duplicate<float, false>(reduceTmpUb, float(1), (uint64_t)-1, (uint8_t)calcRepeat,
                                (uint16_t)1, (uint8_t)8);
        PipeBarrier<PIPE_V>();
        Add<float, false>(calcUb, reduceTmpUb, calcUb, (uint64_t)-1, (uint8_t)calcRepeat,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();

        // 1 / (1 + exp(-x)) — reduceTmpUb still holds 1, no need to refill it.
        Div<float, false>(calcUnbiasedUb, reduceTmpUb, calcUb, (uint64_t)-1, (uint8_t)calcRepeat,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();

        DumpBuffer((__ubuf__ float *)calcUnbiasedUb.GetPhyAddr(), "calc_unbiased", 160, 1, 0,
                   false);
    }

    __aicore__ inline void CalcGroupScores()
    {
        if (nGroup == 1) {
            // Add bias; Level-0 under the pinned full mask.
            Add<float, false>(scoresUb, calcUnbiasedUb, biasInUb, (uint64_t)-1, (uint8_t)calcRepeat,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            PipeBarrier<PIPE_V>();
            DumpBuffer((__ubuf__ float *)scoresUb.GetPhyAddr(), "scores", 160, 1, 0, false);
            return;
        }
        float min = -3.4028235e+38;
        // Add bias; Level-0 under the pinned full mask.
        Add<float, false>(calcUb, calcUnbiasedUb, biasInUb, (uint64_t)-1, (uint8_t)calcRepeat,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        Duplicate<float, false>(groupScoresUb, min, (uint64_t)-1, (uint8_t)1, (uint16_t)1,
                                (uint8_t)8);
        PipeBarrier<PIPE_V>();

        SetFlag<HardEvent::S_V>(EVENT_ID0);
        for (int gIdx = 0; gIdx < nGroup; gIdx++) {
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
            Sort32(sortTmpUb, calcUb[gIdx * nExpertsPerGroup], indicesInUb,
                   (int32_t)DIV_ROUND_UP(nExpertsPerGroup, SORT_BLOCK_SIZE));
            PipeBarrier<PIPE_V>();

            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            // Raw UB deref: GetValue's __inout_pipe__(S) adds implicit per-read
            // pipe handling; the V_S pair above orders the Sort32 result.
            groupScoresUb.SetValue(
                gIdx, *(reinterpret_cast<__ubuf__ float *>(sortTmpUb.GetPhyAddr())) +
                          *(reinterpret_cast<__ubuf__ float *>(sortTmpUb.GetPhyAddr()) + 2));
            SetFlag<HardEvent::S_V>(EVENT_ID0);
        }
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        PipeBarrier<PIPE_V>();

        // select nTopkGroup
        Sort32(sortTmpUb, groupScoresUb, indicesInUb,
               (int32_t)DIV_ROUND_UP(nTopkGroup, SORT_BLOCK_SIZE));
        PipeBarrier<PIPE_V>();
        // GatherMask pattern 2 (odd lanes) unpacks the group indices from the
        // (score, index) pairs of the sort window - exactly nTopkGroup indices.
        // dav_c220: vreducev2 reads the SetMask(nTopkGroup) ambient as its
        // window; the full-mask restore re-widens the register for the Level-0
        // consumers below. dav_c310: the full-register odd stream carries the
        // same first nTopkGroup indices as that window's squeeze (the ambient
        // stays pinned full). Arch rationale in kernel_macro.h:
        // KmGatherMask / KmGatherMaskDintlv.
#if defined(__DAV_C220_VEC__)
        SetMask(nTopkGroup);
        KmGatherMask(groupIndicesUb, KmUbView((__ubuf__ uint32_t *)sortTmpUb.GetPhyAddr(), 64),
                     (uint8_t)2, GatherMaskParams(1, 1, 8, 0));
        set_vector_mask((uint64_t)-1, (uint64_t)-1);
#else  // __DAV_C310_VEC__
        KmGatherMaskDintlv<false, true>(nullptr, (__ubuf__ uint32_t *)groupIndicesUb.GetPhyAddr(),
                                        (__ubuf__ uint32_t *)sortTmpUb.GetPhyAddr(), 1);
#endif
        PipeBarrier<PIPE_V>();

        int block = DIV_ROUND_UP(nExpertsPerGroup * sizeof(float), BLOCK_SIZE);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        for (int i = 0; i < nTopkGroup; i++) {
            // Raw UB deref: GetValue's __inout_pipe__(S) adds implicit per-read
            // pipe handling; the V_S pair above orders the GatherMask result.
            uint32_t gIdx =
                *(reinterpret_cast<__ubuf__ uint32_t *>(groupIndicesUb.GetPhyAddr()) + (uint32_t)i);
            DataCopy(scoresUb[i * nExpertsPerGroup], calcUb[gIdx * nExpertsPerGroup],
                     DataCopyParams(1, (uint16_t)block, 0, 0));
            DataCopy(indicesUb[i * nExpertsPerGroup], indicesInUb[gIdx * nExpertsPerGroup],
                     DataCopyParams(1, (uint16_t)block, 0, 0));
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void SelectTopK()
    {
        // Re-pin the padding lanes to FLOAT_MIN before sorting (the nGroup == 1
        // vadd rewrites them for non-64-multiple expert counts).
        PadScoresTail();
        Sort32(sortTmpUb, scoresUb, (nGroup > 1) ? indicesUb : indicesInUb,
               (int32_t)(nSortScores / SORT_BLOCK_SIZE));
        PipeBarrier<PIPE_V>();

        {
            MrgSortSrcList<float> srcList(sortTmpUb, sortTmpUb[(uint32_t)SORT_RESULT_BLOCK_SIZE],
                                          sortTmpUb[(uint32_t)(2 * SORT_RESULT_BLOCK_SIZE)],
                                          sortTmpUb[(uint32_t)(3 * SORT_RESULT_BLOCK_SIZE)]);
            const uint16_t elementLengths[4] = {
                static_cast<uint16_t>(SORT_BLOCK_SIZE), static_cast<uint16_t>(SORT_BLOCK_SIZE),
                static_cast<uint16_t>(SORT_BLOCK_SIZE), static_cast<uint16_t>(SORT_BLOCK_SIZE)};
            uint32_t sortedNum[4];
            MrgSort(sortMrgTmpUb, srcList, elementLengths, sortedNum, 0xF, 1);
        }
        PipeBarrier<PIPE_V>();

        // nSortScores >= 4 * SORT_BLOCK_SIZE by construction, so this cannot underflow.
        uint64_t nSortBlocks = nSortScores / SORT_BLOCK_SIZE;
        uint64_t tailLen = nSortBlocks > 4 ? nSortBlocks - 4 : 0;

        DumpBuffer((__ubuf__ float *)sortTmpUb.GetPhyAddr(), "sortTmp 0", 160, 2);

        DataCopy(sortTmpUb, sortMrgTmpUb,
                 DataCopyParams(1,
                                (uint16_t)DIV_ROUND_UP(
                                    4 * SORT_RESULT_BLOCK_SIZE * sizeof(uint32_t), BLOCK_SIZE),
                                0, 0));
        PipeBarrier<PIPE_V>();
        DumpBuffer((__ubuf__ float *)sortMrgTmpUb.GetPhyAddr(), "sortMrgTmp 1", 160, 2);

        for (int i = 4; i < 4 + tailLen; i++) {
            // Running result (i blocks) merged with the next block, two ways
            // valid: the unused ways bind same-address views (validBit masks
            // them off in hardware), their lengths are 0.
            MrgSortSrcList<float> srcList(
                sortTmpUb, sortTmpUb[(uint32_t)(i * SORT_RESULT_BLOCK_SIZE)], sortTmpUb, sortTmpUb);
            const uint16_t elementLengths[4] = {static_cast<uint16_t>(SORT_BLOCK_SIZE * i),
                                                static_cast<uint16_t>(SORT_BLOCK_SIZE), 0, 0};
            uint32_t sortedNum[4];
            MrgSort(sortMrgTmpUb, srcList, elementLengths, sortedNum, 0b11, 1);
            PipeBarrier<PIPE_V>();
            DataCopy(
                sortTmpUb, sortMrgTmpUb,
                DataCopyParams(1,
                               (uint16_t)DIV_ROUND_UP(
                                   (i + 1) * SORT_RESULT_BLOCK_SIZE * sizeof(uint32_t), BLOCK_SIZE),
                               0, 0));
            PipeBarrier<PIPE_V>();
            DumpBuffer((__ubuf__ float *)sortMrgTmpUb.GetPhyAddr(), "sortMrgTmp 3", 160, 2);
            DumpBuffer((__ubuf__ float *)sortMrgTmpUb.GetPhyAddr(), "sortMrgTmp 3", 160, 2, 1,
                       true);
        }

        // Pattern 2 extracts the topK index payload from the fully merged
        // (score, index) run under the pinned full mask; both fork paths
        // leave the ambient untouched (see kernel_macro.h: KmGatherMask /
        // KmGatherMaskDintlv).
#if defined(__DAV_C220_VEC__)
        KmGatherMask(indicesTopKUb, sortMrgTmpUb.ReinterpretCast<uint32_t>(), (uint8_t)2,
                     GatherMaskParams(1, 1, 8, 0));
#else  // __DAV_C310_VEC__
        KmGatherMaskDintlv<false, true>(nullptr, (__ubuf__ uint32_t *)indicesTopKUb.GetPhyAddr(),
                                        (__ubuf__ uint32_t *)sortMrgTmpUb.GetPhyAddr(), 1);
#endif
        PipeBarrier<PIPE_V>();
        DumpBuffer((__ubuf__ uint32_t *)indicesTopKUb.GetPhyAddr(), "indicesTopK 4", 160, 1, 0,
                   true);

        // srcBlkStride=0 keeps the non-canonical stride: the 8 source blocks of
        // the repeat re-read the same 32B block (indices repeat every 8 lanes);
        // Level-2 would normalize the stride and change behavior, so pass
        // Level-0 with the original strides. isSetMask=false reads the full
        // window, which is full on both paths: nGroup > 1 restored it in
        // CalcGroupScores after its GatherMask; nGroup == 1 early-returns and
        // the Run entry pin still holds (this SelectTopK KmGatherMask has zero
        // register side effects on both arch forks).
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        Muls<int32_t, false>(sortMrgTmpUb.ReinterpretCast<int32_t>(),
                             indicesTopKUb.ReinterpretCast<int32_t>(), (int32_t)4, fullMask, 1,
                             UnaryRepeatParams(1, 0, 0, 0));
        PipeBarrier<PIPE_V>();
        // Gather Level-0: src binds the ReinterpretCast u32 view of calcUnbiasedUb
        // at the same address; the mask counts elements (64 = full-mask
        // repeat=1); dstRepStride=0 is inert at repeat=1.
        Gather(weightsTopKUb.ReinterpretCast<uint32_t>(),
               calcUnbiasedUb.ReinterpretCast<uint32_t>(), sortMrgTmpUb.ReinterpretCast<uint32_t>(),
               0, (uint64_t)VECTOR_MAX_NUM_OF_FP32, 1, 0);
        PipeBarrier<PIPE_V>();

        // kernel_macro.h ReduceSum tree-reduction helper.
        ReduceSum(reduceTmpUb, weightsTopKUb, topK);
        Brcb(reduceTmpUb.ReinterpretCast<uint32_t>(), reduceTmpUb.ReinterpretCast<uint32_t>(), 1,
             BrcbRepeatParams(0, 0));
        PipeBarrier<PIPE_V>();
        if (normTopKProb) {
            // src1 stride (0, 0) broadcasts reduceTmpUb[0..7] per 32B block;
            // Level-0 keeps the non-canonical stride (same rationale as the
            // vmuls above). isSetMask=false reads the full window the Brcb
            // above leaves (its impl emits a ResetMask).
            Div<float, false>(weightsTopKUb, weightsTopKUb, reduceTmpUb, fullMask, 1,
                              BinaryRepeatParams(1, 1, 0, 8, 8, 0));
            PipeBarrier<PIPE_V>();
        }
        Muls<float, false>(weightsTopKUb, weightsTopKUb, scale, (uint64_t)-1, (uint8_t)1,
                           UnaryRepeatParams(1, 1, 8, 8));
        SetFlag<HardEvent::V_S>(EVENT_ID0);
    }

    __aicore__ inline void FillOutMap()
    {
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        // Raw UB deref: GetValue's __inout_pipe__(S) adds implicit per-read pipe
        // handling; the V_S pair above (set by SelectTopK) orders the
        // GatherMask/Div results both loops read.
        for (int i = 0; i < topK; ++i) {
            uint32_t idx =
                *(reinterpret_cast<__ubuf__ uint32_t *>(indicesTopKUb.GetPhyAddr()) + (uint32_t)i);
            // kernel_macro.h bitmapSet: retained raw-pointer helper (u64 bit set).
            bitmapSet((__ubuf__ uint64_t *)routingMapOutUb.GetPhyAddr(), idx);
            weightsOutUb.SetValue(
                idx, *(reinterpret_cast<__ubuf__ float *>(weightsTopKUb.GetPhyAddr()) + i));
        }
        if constexpr (std::is_same<Dtype, bfloat16_t>::value) {
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
            // Down-convert the fp32 weights to bf16 (round-to-nearest-even).
            ConvertOutput(weightsOutTmpUb, weightsOutUb, (uint16_t)calcRepeat);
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

        DumpBuffer((__ubuf__ uint32_t *)routingMapOutUb.GetPhyAddr(), "routingMapOut [final]", 5, 1,
                   0, true);
        DataCopyPad(
            routingMapGm[tokenIdx * nRoutedExperts / BIT_SIZE_OF_U32], routingMapOutUb,
            DataCopyExtParams(1, (uint32_t)(nRoutedExperts * sizeof(uint32_t) / BIT_SIZE_OF_U32), 0,
                              0, 0));
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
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
    uint32_t nGroup;
    uint32_t nTopkGroup;
    uint32_t nExpertsPerGroup;
    uint32_t nScores;
    uint32_t nSortScores;  // nScores padded up to >= 4 * SORT_BLOCK_SIZE for vmrgsort4
    uint32_t topK;
    bool normTopKProb;
    float scale;
    int calcRepeat;

    GlobalTensor<Dtype> scoresGm;
    GlobalTensor<float> biasGm;
    GlobalTensor<Dtype> weightsMapGm;
    GlobalTensor<uint32_t> indicesGm;
    GlobalTensor<uint32_t> routingMapGm;

    // UB slots as LocalTensor views (the AscendC call surface). The retained
    // raw-pointer surfaces -- DumpBuffer debugging and the kernel_macro.h
    // bitmapSet helper -- bridge through (__ubuf__ T *)view.GetPhyAddr() at
    // the call sites; the int32/uint32 semantics of Gather/Brcb/Muls and the
    // pattern-form GatherMask src reinterpret derive same-address views on
    // the spot via ReinterpretCast.
    LocalTensor<float> scoresInUb;
    LocalTensor<Dtype> scoresInTmpUb;
    LocalTensor<float> biasInUb;
    LocalTensor<uint32_t> indicesInUb;
    LocalTensor<uint32_t> routingMapOutUb;
    LocalTensor<float> weightsOutUb;
    LocalTensor<Dtype> weightsOutTmpUb;
    LocalTensor<float> calcUnbiasedUb;
    LocalTensor<float> calcUb;
    LocalTensor<float> scoresUb;
    LocalTensor<uint32_t> indicesUb;
    LocalTensor<float> groupScoresUb;
    LocalTensor<uint32_t> groupIndicesUb;
    LocalTensor<float> reduceTmpUb;
    LocalTensor<float> sortTmpUb;
    LocalTensor<float> sortMrgTmpUb;
    LocalTensor<float> weightsTopKUb;
    LocalTensor<uint32_t> indicesTopKUb;
};

#define SIGMOID_TOPK_FUNC_DEFINE(dtype)                                                            \
    extern "C" __global__ __aicore__ void sigmoid_topk_##dtype(                                    \
        GM_ADDR scores, GM_ADDR indices, GM_ADDR bias, float scale, GM_ADDR weightsMap,            \
        GM_ADDR routingMap, uint32_t numTokens, uint32_t numRoutedExperts, uint32_t nGroup,        \
        uint32_t nTopkGroup, uint32_t topK, bool normTopKProb)                                     \
    {                                                                                              \
        SigmoidTopK<dtype> op;                                                                     \
        op.Init(scores, indices, bias, scale, weightsMap, routingMap, numTokens, numRoutedExperts, \
                nGroup, nTopkGroup, topK, normTopKProb);                                           \
        op.Run();                                                                                  \
    }
#else
#define SIGMOID_TOPK_FUNC_DEFINE(dtype)                                                     \
    extern "C" __global__ __aicore__ void sigmoid_topk_##dtype(                             \
        GM_ADDR scores, GM_ADDR indices, GM_ADDR bias, float scale, GM_ADDR weightsMap,     \
        GM_ADDR routingMap, uint32_t numTokens, uint32_t numRoutedExperts, uint32_t nGroup, \
        uint32_t nTopkGroup, uint32_t topK, bool normTopKProb)                              \
    {                                                                                       \
    }
#endif
