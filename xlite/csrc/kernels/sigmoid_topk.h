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

#ifdef __DAV_C220_VEC__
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
        // vmrgsort4 read and write past sortTmp/sortMrgTmp. Pad the sort width up and size every
        // buffer the sort touches for the padded width. For all previously supported shapes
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
        routingMapOut = reinterpret_cast<__ubuf__ uint32_t *>((uintptr_t)off);
        routingMapOutUb =
            LocalTensor<uint32_t>(TPosition::VECCALC, (uint32_t)off, pad / sizeof(uint32_t));
        off += pad;
        weightsOutUb = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, pad / sizeof(float));
        off += pad;
        calc_unbiased = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        calcUnbiasedUb = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, pad / sizeof(float));
        calcUnbiasedU32 =
            LocalTensor<uint32_t>(TPosition::VECCALC, (uint32_t)off, pad / sizeof(uint32_t));
        off += pad;
        calcUb = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, pad / sizeof(float));
        off += pad;
        this->scores = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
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
        reduceTmp = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        reduceTmpUb = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, pad / sizeof(float));
        reduceTmpU32 =
            LocalTensor<uint32_t>(TPosition::VECCALC, (uint32_t)off, pad / sizeof(uint32_t));
        off += pad;
        sortTmp = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        sortTmpUb =
            LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, 2 * idxPad / sizeof(float));
        off += 2 * idxPad;
        sortMrgTmp = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        sortMrgTmpUb =
            LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, 2 * idxPad / sizeof(float));
        sortMrgTmpU32 =
            LocalTensor<uint32_t>(TPosition::VECCALC, (uint32_t)off, 2 * idxPad / sizeof(uint32_t));
        sortMrgTmpS32 =
            LocalTensor<int32_t>(TPosition::VECCALC, (uint32_t)off, 2 * idxPad / sizeof(int32_t));
        off += 2 * idxPad;
        weightsTopK = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        weightsTopKUb = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off,
                                           VECTOR_MAX_BYTESIZE / sizeof(float));
        weightsTopKU32 = LocalTensor<uint32_t>(TPosition::VECCALC, (uint32_t)off,
                                               VECTOR_MAX_BYTESIZE / sizeof(uint32_t));
        off += VECTOR_MAX_BYTESIZE;
        indicesTopK = reinterpret_cast<__ubuf__ uint32_t *>((uintptr_t)off);
        indicesTopKUb =
            LocalTensor<uint32_t>(TPosition::VECCALC, (uint32_t)off, pad / sizeof(uint32_t));
        indicesTopKS32 =
            LocalTensor<int32_t>(TPosition::VECCALC, (uint32_t)off, pad / sizeof(int32_t));
        off += pad;
        if constexpr (std::is_same<Dtype, bfloat16_t>::value) {
            scoresInTmpUb =
                LocalTensor<Dtype>(TPosition::VECCALC, (uint32_t)off, padDtype / sizeof(Dtype));
            off += padDtype;
            weightsOutTmpUb =
                LocalTensor<Dtype>(TPosition::VECCALC, (uint32_t)off, padDtype / sizeof(Dtype));
        }
        // GatherMask pattern-form src0 (sortTmp/sortMrgTmp) invariant: keep the
        // whole layout below the guard line (UB_GATHERMASK_GUARD).
        assert(off <= UB_SIZE - UB_GATHERMASK_GUARD);
    }

    __aicore__ inline void Run()
    {
        SetAtomicNone();
        // Mask state: the retained raw vreducev2-based GatherMask and the
        // kernel_macro.h SetMask/ReduceSum helpers do not self-manage the mask
        // register (the Level-0 Muls/Div below also depend on the pinned full
        // mask), so the global mask init stays.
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
            // exactly (calcRepeat*64*4 == pad).
            Duplicate(biasInUb, float(0), (int32_t)(calcRepeat * VECTOR_MAX_NUM_OF_FP32));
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
        Duplicate(routingMapOutUb, uint32_t(0), (int32_t)VECTOR_MAX_NUM_OF_FP32);
        PipeBarrier<PIPE_V>();
        DumpBuffer(routingMapOut, "routingMapOut [clean]", 5, 1, 0, true);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        Duplicate(weightsOutUb, float(0), (int32_t)(calcRepeat * VECTOR_MAX_NUM_OF_FP32));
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

        // 0 - x
        Duplicate(calcUb, float(0), (int32_t)(calcRepeat * VECTOR_MAX_NUM_OF_FP32));
        PipeBarrier<PIPE_V>();
        Sub(calcUb, calcUb, scoresInUb, (int32_t)(calcRepeat * VECTOR_MAX_NUM_OF_FP32));
        PipeBarrier<PIPE_V>();

        // Release the MTE2 track early so the next token's copy-in overlaps
        // with the exp/div computation below.
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);

        Exp(calcUb, calcUb, (int32_t)(calcRepeat * VECTOR_MAX_NUM_OF_FP32));
        PipeBarrier<PIPE_V>();

        // 1 + exp(-x). NB: the duplicate's dstRepStride was fixed from 0 to 8 here.
        Duplicate(reduceTmpUb, float(1), (int32_t)(calcRepeat * VECTOR_MAX_NUM_OF_FP32));
        PipeBarrier<PIPE_V>();
        Add(calcUb, reduceTmpUb, calcUb, (int32_t)(calcRepeat * VECTOR_MAX_NUM_OF_FP32));
        PipeBarrier<PIPE_V>();

        // 1 / (1 + exp(-x)) — reduceTmp still holds 1, no need to refill it.
        Div(calcUnbiasedUb, reduceTmpUb, calcUb, (int32_t)(calcRepeat * VECTOR_MAX_NUM_OF_FP32));
        PipeBarrier<PIPE_V>();

        DumpBuffer(calc_unbiased, "calc_unbiased", 160, 1, 0, false);
    }

    __aicore__ inline void CalcGroupScores()
    {
        if (nGroup == 1) {
            // Add bias
            Add(scoresUb, calcUnbiasedUb, biasInUb, (int32_t)(calcRepeat * VECTOR_MAX_NUM_OF_FP32));
            PipeBarrier<PIPE_V>();
            DumpBuffer(scores, "scores", 160, 1, 0, false);
            return;
        }
        float min = -3.4028235e+38;
        // Add bias
        Add(calcUb, calcUnbiasedUb, biasInUb, (int32_t)(calcRepeat * VECTOR_MAX_NUM_OF_FP32));
        Duplicate(groupScoresUb, min, (int32_t)VECTOR_MAX_NUM_OF_FP32);
        PipeBarrier<PIPE_V>();

        SetFlag<HardEvent::S_V>(EVENT_ID0);
        for (int gIdx = 0; gIdx < nGroup; gIdx++) {
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
            Sort32(sortTmpUb, calcUb[gIdx * nExpertsPerGroup], indicesInUb,
                   (int32_t)DIV_ROUND_UP(nExpertsPerGroup, SORT_BLOCK_SIZE));
            PipeBarrier<PIPE_V>();

            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            groupScoresUb.SetValue(gIdx, sortTmpUb.GetValue(0) + sortTmpUb.GetValue(2));
            SetFlag<HardEvent::S_V>(EVENT_ID0);
        }
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        PipeBarrier<PIPE_V>();

        // select nTopkGroup
        Sort32(sortTmpUb, groupScoresUb, indicesInUb,
               (int32_t)DIV_ROUND_UP(nTopkGroup, SORT_BLOCK_SIZE));
        PipeBarrier<PIPE_V>();
        SetMask(nTopkGroup);
        // GatherMask pattern 2 (odd lanes) unpacks the group indices from the
        // (score, index) pairs of the sort window. The mask is the per-repeat
        // element budget: nTopkGroup*2 covers both lanes of each of the
        // nTopkGroup pairs, so the squeeze emits exactly nTopkGroup indices.
        // The dav_c220 impl switches to count-mask mode and programs
        // set_vector_mask(0, mask) around vreducev2, leaving the (0, mask)
        // residue in the register (SetMaskNorm only switches back to normal
        // mode), so the full-mask restore below is mandatory.
        uint64_t rsvdCnt = 0;
        // Pattern-form src0 (sortTmp) sits in the capped low-region layout; the
        // dummy src1 (src0 + 4096B) stays inside UB (UB_GATHERMASK_GUARD).
        GatherMask(groupIndicesUb, KmUbView((__ubuf__ uint32_t *)sortTmp, 64), (uint8_t)2, true,
                   nTopkGroup * 2, GatherMaskParams(1, 1, 8, 0), rsvdCnt);
        set_vector_mask((uint64_t)-1, (uint64_t)-1);
        PipeBarrier<PIPE_V>();

        int block = DIV_ROUND_UP(nExpertsPerGroup * sizeof(float), BLOCK_SIZE);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        for (int i = 0; i < nTopkGroup; i++) {
            uint32_t gIdx = groupIndicesUb.GetValue(i);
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

        DumpBuffer(sortTmp, "sortTmp 0", 160, 2);

        DataCopy(sortTmpUb, sortMrgTmpUb,
                 DataCopyParams(1,
                                (uint16_t)DIV_ROUND_UP(
                                    4 * SORT_RESULT_BLOCK_SIZE * sizeof(uint32_t), BLOCK_SIZE),
                                0, 0));
        PipeBarrier<PIPE_V>();
        DumpBuffer(sortMrgTmp, "sortMrgTmp 1", 160, 2);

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
            DumpBuffer(sortMrgTmp, "sortMrgTmp 3", 160, 2);
            DumpBuffer(sortMrgTmp, "sortMrgTmp 3", 160, 2, 1, true);
        }

        // GatherMask pattern 2 (odd lanes) extracts the topK index payload from
        // the fully merged (score, index) run; the per-repeat element budget is
        // the full 64-lane window (the call runs under the pinned full mask).
        // Mask-residue handling as in CalcGroupScores: the full-mask restore
        // below is mandatory.
        uint64_t rsvdCnt = 0;
        GatherMask(indicesTopKUb, sortMrgTmpU32, (uint8_t)2, true, VECTOR_MAX_NUM_OF_FP32,
                   GatherMaskParams(1, 1, 8, 0), rsvdCnt);
        set_vector_mask((uint64_t)-1, (uint64_t)-1);
        PipeBarrier<PIPE_V>();
        DumpBuffer(indicesTopK, "indicesTopK 4", 160, 1, 0, true);

        // srcBlkStride=0 keeps the non-canonical stride: the 8 source blocks of
        // the repeat re-read the same 32B block (indices repeat every 8 lanes);
        // Level-2 would normalize the stride and change behavior, so pass
        // Level-0 with the original strides.
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        Muls(sortMrgTmpS32, indicesTopKS32, (int32_t)4, fullMask, 1, UnaryRepeatParams(1, 0, 0, 0));
        PipeBarrier<PIPE_V>();
        // Gather Level-0: src binds the u32 view of calc_unbiased at the same
        // address; the mask counts elements (64 = full-mask repeat=1);
        // dstRepStride=0 is inert at repeat=1.
        Gather(weightsTopKU32, calcUnbiasedU32, sortMrgTmpU32, 0, (uint64_t)VECTOR_MAX_NUM_OF_FP32,
               1, 0);
        PipeBarrier<PIPE_V>();

        // kernel_macro.h ReduceSum: retained CCE-signature raw-pointer tree-reduction helper.
        ReduceSum(reduceTmp, weightsTopK, topK);
        Brcb(reduceTmpU32, reduceTmpU32, 1, BrcbRepeatParams(0, 0));
        PipeBarrier<PIPE_V>();
        if (normTopKProb) {
            // src1 stride (0, 0) broadcasts reduceTmp[0..7] per 32B block;
            // Level-0 keeps the non-canonical stride (same rationale as the
            // vmuls above).
            Div(weightsTopKUb, weightsTopKUb, reduceTmpUb, fullMask, 1,
                BinaryRepeatParams(1, 1, 0, 8, 8, 0));
            PipeBarrier<PIPE_V>();
        }
        Muls(weightsTopKUb, weightsTopKUb, scale, (int32_t)VECTOR_MAX_NUM_OF_FP32);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
    }

    __aicore__ inline void FillOutMap()
    {
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        for (int i = 0; i < topK; ++i) {
            uint32_t idx = indicesTopKUb.GetValue(i);
            // kernel_macro.h bitmapSet: retained raw-pointer helper (u64 bit set).
            bitmapSet((__ubuf__ uint64_t *)routingMapOut, idx);
            weightsOutUb.SetValue(idx, weightsTopKUb.GetValue(i));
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

        DumpBuffer(routingMapOut, "routingMapOut [final]", 5, 1, 0, true);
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

    // Raw __ubuf__ address-book slots kept for the retained raw-pointer surfaces:
    // DumpBuffer debugging, the kernel_macro.h ReduceSum/bitmapSet helpers, and
    // the pattern-form GatherMask src reinterpret below.
    __ubuf__ uint32_t *routingMapOut;
    __ubuf__ float *calc_unbiased;
    __ubuf__ float *scores;
    __ubuf__ float *reduceTmp;
    __ubuf__ float *sortTmp;
    __ubuf__ float *sortMrgTmp;
    __ubuf__ float *weightsTopK;
    __ubuf__ uint32_t *indicesTopK;

    // Same-address LocalTensor views (AscendC call surface).
    // calc_unbiased/sortMrgTmp/reduceTmp/weightsTopK/indicesTopK carry extra
    // width-specific views for the int32/uint32 semantics of Gather/Brcb/Muls.
    LocalTensor<float> scoresInUb;
    LocalTensor<Dtype> scoresInTmpUb;
    LocalTensor<float> biasInUb;
    LocalTensor<uint32_t> indicesInUb;
    LocalTensor<uint32_t> routingMapOutUb;
    LocalTensor<float> weightsOutUb;
    LocalTensor<Dtype> weightsOutTmpUb;
    LocalTensor<float> calcUnbiasedUb;
    LocalTensor<uint32_t> calcUnbiasedU32;
    LocalTensor<float> calcUb;
    LocalTensor<float> scoresUb;
    LocalTensor<uint32_t> indicesUb;
    LocalTensor<float> groupScoresUb;
    LocalTensor<uint32_t> groupIndicesUb;
    LocalTensor<float> reduceTmpUb;
    LocalTensor<uint32_t> reduceTmpU32;
    LocalTensor<float> sortTmpUb;
    LocalTensor<float> sortMrgTmpUb;
    LocalTensor<uint32_t> sortMrgTmpU32;
    LocalTensor<int32_t> sortMrgTmpS32;
    LocalTensor<float> weightsTopKUb;
    LocalTensor<uint32_t> weightsTopKU32;
    LocalTensor<uint32_t> indicesTopKUb;
    LocalTensor<int32_t> indicesTopKS32;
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
