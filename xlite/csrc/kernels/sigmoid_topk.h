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
                                GM_ADDR weightsMap, GM_ADDR routingMap, GM_ADDR routingTable,
                                uint32_t numTokens, uint32_t numRoutedExperts,
                                uint32_t numPhysicalExperts, uint32_t numRows, uint32_t nGroup,
                                uint32_t nTopkGroup, uint32_t topK, bool normTopKProb)
    {
        // Norm mask mode from the start (Run's full-window pin below is the
        // value every Level-0 false call reads).
        set_mask_norm();
        // Raw __gm__ members (baseline storage form): the tensor views are
        // pinned at each use site via GmView so the position stays type-level.
        this->scoresGm = reinterpret_cast<__gm__ Dtype *>(scores);
        // Null-bias detection reads the raw member: a null GM_ADDR leaves the
        // __gm__ pointer null; the DMA uses the GmView(biasGm) view.
        this->biasGm = reinterpret_cast<__gm__ float *>(bias);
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
        this->nGroup = nGroup;
        this->nTopkGroup = nTopkGroup;
        this->nExpertsPerGroup = numRoutedExperts / nGroup;
        this->nScores = nGroup == 1 ? numRoutedExperts : (nTopkGroup * nExpertsPerGroup);
        // vmrgsort4 always 4-way merges, so the sort needs at least 4 * SORT_BLOCK_SIZE
        // candidates; fewer (GLM-4.7-Flash: nScores=64) would underflow `tailLen` and
        // read/write past sortTmpUb/sortMrgTmpUb. Pad the sort width and size every
        // sort-touched buffer for it (sortPad <= pad for previously supported
        // shapes, so the layout is unchanged).
        this->nSortScores = MAX(nScores, (uint32_t)(4 * SORT_BLOCK_SIZE));
        this->topK = topK;
        this->normTopKProb = normTopKProb;
        this->scale = scale;
        this->calcRepeat = DIV_ROUND_UP(nRoutedExperts, VECTOR_MAX_NUM_OF_FP32);
        this->calcRepeatOut = DIV_ROUND_UP(nOut, VECTOR_MAX_NUM_OF_FP32);

        uint32_t pad = ROUND_UP(numRoutedExperts, VECTOR_MAX_NUM_OF_FP32) * sizeof(float);
        uint32_t sortPad = ROUND_UP(nSortScores, VECTOR_MAX_NUM_OF_FP32) * sizeof(float);
        // indicesIn is DMA'd as numRoutedExperts entries but consumed as nSortScores sort keys,
        // so it (and the other sort-touched buffers) must cover the wider of the two.
        uint32_t idxPad = MAX(pad, sortPad);
        uint32_t padDtype =
            ROUND_UP(numRoutedExperts, VECTOR_MAX_BYTESIZE / sizeof(Dtype)) * sizeof(Dtype);
        // EPLB: output-side buffers are physical-slot wide (nOut), not logical.
        uint32_t padOut = ROUND_UP(nOut, VECTOR_MAX_NUM_OF_FP32) * sizeof(float);
        uint32_t padDtypeOut = ROUND_UP(nOut, VECTOR_MAX_BYTESIZE / sizeof(Dtype)) * sizeof(Dtype);
        uint64_t off = 0;
        // Raw __ubuf__ members: `off` byte addresses accumulate from 0; views are
        // pinned at each use site (UbView) so tensor positions stay compile-time;
        // *Elems carries those bindings' element counts.
        this->fp32BufElems = pad / sizeof(float);
        this->idxBufElems = idxPad / sizeof(float);
        this->sortTmpElems = 2 * idxPad / sizeof(float);
        this->dtypeBufElems = padDtype / sizeof(Dtype);
        // EPLB: output-side element counts (logical width when unbound).
        this->outBufElems = padOut / sizeof(float);
        this->dtypeOutElems = padDtypeOut / sizeof(Dtype);
        scoresInUb = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += pad;
        biasInUb = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += pad;
        indicesInUb = reinterpret_cast<__ubuf__ uint32_t *>((uintptr_t)off);
        off += idxPad;
        routingMapOutUb = reinterpret_cast<__ubuf__ uint32_t *>((uintptr_t)off);
        off += padOut;
        weightsOutUb = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += padOut;
        calcUnbiasedUb = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += pad;
        calcUb = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += pad;
        scoresUb = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += idxPad;
        indicesUb = reinterpret_cast<__ubuf__ uint32_t *>((uintptr_t)off);
        off += idxPad;
        groupScoresUb = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += VECTOR_MAX_BYTESIZE;
        groupIndicesUb = reinterpret_cast<__ubuf__ uint32_t *>((uintptr_t)off);
        off += VECTOR_MAX_BYTESIZE;
        reduceTmpUb = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += pad;
        sortTmpUb = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += 2 * idxPad;
        sortMrgTmpUb = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += 2 * idxPad;
        weightsTopKUb = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += VECTOR_MAX_BYTESIZE;
        indicesTopKUb = reinterpret_cast<__ubuf__ uint32_t *>((uintptr_t)off);
        off += pad;
        if constexpr (std::is_same<Dtype, bfloat16_t>::value) {
            scoresInTmpUb = reinterpret_cast<__ubuf__ Dtype *>((uintptr_t)off);
            off += padDtype;
            weightsOutTmpUb = reinterpret_cast<__ubuf__ Dtype *>((uintptr_t)off);
            off += padDtypeOut;
        }
        // EPLB table row (logical width); S<->MTE2 EVENT_ID2 ring: CopyIn fills, FillOutMap reads.
        tableRowUb = reinterpret_cast<__ubuf__ uint32_t *>((uintptr_t)off);
        off += pad;
        // GatherMask pattern-form src0 (sortTmpUb/sortMrgTmpUb) stays inside UB by
        // construction; the assert just fails fast if the plan outgrows UB.
        assert(off <= UB_SIZE);
    }

    __aicore__ inline void Run()
    {
        SetAtomicNone();
        // GatherMask and the kernel_macro.h SetMask/ReduceSum helpers do not
        // self-manage the mask register (the Level-0 isSetMask=false calls below
        // also read the pinned full mask), so the global mask init stays.
        set_mask_norm();
        set_vector_mask((uint64_t)-1, (uint64_t)-1);
        DataCopyPad(UbView(indicesInUb, idxBufElems), GmView(indicesGm),
                    DataCopyExtParams(1, (uint32_t)(nRoutedExperts * sizeof(uint32_t)), 0, 0, 0),
                    DataCopyPadExtParams<uint32_t>());
        // The correction bias is token-invariant: copying it per token in CopyInScores
        // re-DMA'ed 1KB M times and made MTE2 the longest pipeline (41% of task duration at
        // M=8192). Copy it ONCE here, before the loop, fenced by the same PIPE_ALL barrier
        // as the indices copy.
        if (biasGm != nullptr) {
            DataCopyPad(UbView(biasInUb, fp32BufElems), GmView(biasGm),
                        DataCopyExtParams(1, (uint32_t)(nRoutedExperts * sizeof(float)), 0, 0, 0),
                        DataCopyPadExtParams<float>());
        }
        PipeBarrier<PIPE_ALL>();
        if (biasGm == nullptr) {
            // Null bias (no e_score_correction_bias): zero the UB bias once so the
            // unconditional bias adds in CalcGroupScores() are exact no-ops instead
            // of DMA'ing an invalid GM address. calcRepeat*64 lanes cover biasIn
            // exactly; Level-0 under the pinned full mask.
            Duplicate<float, false>(UbView(biasInUb, fp32BufElems), float(0), (uint64_t)-1,
                                    (uint8_t)calcRepeat, (uint16_t)1, (uint8_t)8);
            PipeBarrier<PIPE_V>();
        }
        InitSortTail();
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        // EPLB table row slot ring: S->MTE2 EVENT_ID2 (free) pairs MTE2->S EVENT_ID2 (filled).
        if (eplb) {
            SetFlag<HardEvent::S_MTE2>(EVENT_ID2);
        }
        for (int tokenIdx = block_idx; tokenIdx < nTokens; tokenIdx += block_num) {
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
        if (eplb) {
            WaitFlag<HardEvent::S_MTE2>(EVENT_ID2);
        }
        PipeBarrier<PIPE_ALL>();
    }

    // nScores < 4 * SORT_BLOCK_SIZE: pad the sort width up to nSortScores. Padding lanes are
    // pinned with FLOAT_MIN / index 0: they always sort last, never claim a top-K slot, never
    // feed vgather an out-of-range index. The nGroup > 1 gather loop writes exactly nScores
    // lanes, so the fill holds for the whole run; the nGroup == 1 vadd spans calcRepeat * 64
    // lanes and for a non-64-multiple nRoutedExperts rewrites the padding every token --
    // PadScoresTail() re-pins it. FLOAT_MIN (finite, not -inf) keeps vbitsort's bitwise
    // ordering defined (topk.h convention); indicesIn's padding is zeroed once here.
    __aicore__ inline void InitSortTail()
    {
        if (nSortScores <= nScores) {
            return;
        }
        // FLOAT_MIN is a double literal and aicore forbids double conversions:
        // materialize it as a float local before the tail-fill stores.
        const float tailFill = FLOAT_MIN;
        for (uint32_t i = nScores; i < nSortScores; i++) {
            scoresUb[i] = tailFill;
            indicesUb[i] = 0;
        }
        for (uint32_t i = nRoutedExperts; i < nSortScores; i++) {
            indicesInUb[i] = 0;
        }
        PipeBarrier<PIPE_ALL>();
    }

    // nGroup == 1: CalcGroupScores()'s vadd rewrites `scores` every token over
    // calcRepeat repeats, which for a non-64-multiple nRoutedExperts clobbers
    // InitSortTail()'s FLOAT_MIN fill. Re-pin per token, fenced against the V
    // writes (leading barrier) and before the V sort reads (trailing barrier);
    // no padding (or nGroup > 1) early-returns.
    __aicore__ inline void PadScoresTail()
    {
        if (nGroup != 1 || nSortScores <= nScores) {
            return;
        }
        PipeBarrier<PIPE_ALL>();
        const float tailFill = FLOAT_MIN;
        for (uint32_t i = nScores; i < nSortScores; i++) {
            scoresUb[i] = tailFill;
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void InitOutBuf()
    {
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        Duplicate<uint32_t, false>(UbView(routingMapOutUb, outBufElems), uint32_t(0), (uint64_t)-1,
                                   (uint8_t)1, (uint16_t)1, (uint8_t)8);
        PipeBarrier<PIPE_V>();
        DumpBuffer(routingMapOutUb, "routingMapOut [clean]", 5, 1, 0, true);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        Duplicate<float, false>(UbView(weightsOutUb, outBufElems), float(0), (uint64_t)-1,
                                (uint8_t)calcRepeatOut, (uint16_t)1, (uint8_t)8);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void CopyInScores(int tokenIdx)
    {
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        if constexpr (std::is_same<Dtype, float>::value) {
            DataCopyPad(UbView(scoresInUb, fp32BufElems),
                        GmView(scoresGm + (uint64_t)tokenIdx * nRoutedExperts),
                        DataCopyExtParams(1, (uint32_t)(nRoutedExperts * sizeof(Dtype)), 0, 0, 0),
                        DataCopyPadExtParams<Dtype>());
            PipeBarrier<PIPE_V>();
        } else if constexpr (std::is_same<Dtype, bfloat16_t>::value) {
            DataCopyPad(UbView(scoresInTmpUb, dtypeBufElems),
                        GmView(scoresGm + (uint64_t)tokenIdx * nRoutedExperts),
                        DataCopyExtParams(1, (uint32_t)(nRoutedExperts * sizeof(Dtype)), 0, 0, 0),
                        DataCopyPadExtParams<Dtype>());
            PipeBarrier<PIPE_V>();
        }
        // Only the scores depend on the token; bias is copied once in Run().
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

    __aicore__ inline void CalcSigmoid()
    {
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        // Constant-position views over the raw UB members.
        LocalTensor<float> calc = UbView(calcUb, fp32BufElems);
        LocalTensor<float> scoresIn = UbView(scoresInUb, fp32BufElems);
        LocalTensor<float> reduceTmp = UbView(reduceTmpUb, fp32BufElems);
        LocalTensor<float> calcUnbiased = UbView(calcUnbiasedUb, fp32BufElems);

        if constexpr (std::is_same<Dtype, bfloat16_t>::value) {
            // Up-convert the bf16 row to fp32 (shared helper; the envelope
            // covers calcRepeat*64 lanes).
            ConvertInput(scoresIn, UbView(scoresInTmpUb, dtypeBufElems), (uint16_t)calcRepeat);
            PipeBarrier<PIPE_V>();
        }

        // 0 - x. Level-0 isSetMask=false (calcRepeat*64 is an exact number of
        // full repeats, so full mask + repeat is bit-equivalent to the count
        // form): reads the pinned full mask instead of the count dance.
        Duplicate<float, false>(calc, float(0), (uint64_t)-1, (uint8_t)calcRepeat, (uint16_t)1,
                                (uint8_t)8);
        PipeBarrier<PIPE_V>();
        Sub<float, false>(calc, calc, scoresIn, (uint64_t)-1, (uint8_t)calcRepeat,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();

        // Release the MTE2 track early so the next token's copy-in overlaps
        // with the exp/div computation below.
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);

        Exp<float, false>(calc, calc, (uint64_t)-1, (uint8_t)calcRepeat,
                          UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();

        // 1 + exp(-x). NB: the duplicate's dstRepStride is 8 (32B blocks), not 0.
        Duplicate<float, false>(reduceTmp, float(1), (uint64_t)-1, (uint8_t)calcRepeat, (uint16_t)1,
                                (uint8_t)8);
        PipeBarrier<PIPE_V>();
        Add<float, false>(calc, reduceTmp, calc, (uint64_t)-1, (uint8_t)calcRepeat,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();

        // 1 / (1 + exp(-x)) — reduceTmpUb still holds 1, no need to refill it.
        Div<float, false>(calcUnbiased, reduceTmp, calc, (uint64_t)-1, (uint8_t)calcRepeat,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();

        DumpBuffer(calcUnbiasedUb, "calc_unbiased", 160, 1, 0, false);
    }

    __aicore__ inline void CalcGroupScores()
    {
        if (nGroup == 1) {
            // Add bias; Level-0 under the pinned full mask.
            Add<float, false>(UbView(scoresUb, idxBufElems), UbView(calcUnbiasedUb, fp32BufElems),
                              UbView(biasInUb, fp32BufElems), (uint64_t)-1, (uint8_t)calcRepeat,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            PipeBarrier<PIPE_V>();
            DumpBuffer(scoresUb, "scores", 160, 1, 0, false);
            return;
        }
        float min = -3.4028235e+38;
        // Add bias; Level-0 under the pinned full mask.
        Add<float, false>(UbView(calcUb, fp32BufElems), UbView(calcUnbiasedUb, fp32BufElems),
                          UbView(biasInUb, fp32BufElems), (uint64_t)-1, (uint8_t)calcRepeat,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        Duplicate<float, false>(UbView(groupScoresUb, VECTOR_MAX_BYTESIZE / sizeof(float)), min,
                                (uint64_t)-1, (uint8_t)1, (uint16_t)1, (uint8_t)8);
        PipeBarrier<PIPE_V>();

        SetFlag<HardEvent::S_V>(EVENT_ID0);
        for (int gIdx = 0; gIdx < nGroup; gIdx++) {
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
            Sort32(UbView(sortTmpUb, sortTmpElems),
                   UbView(calcUb, fp32BufElems)[gIdx * nExpertsPerGroup],
                   UbView(indicesInUb, idxBufElems),
                   (int32_t)DIV_ROUND_UP(nExpertsPerGroup, SORT_BLOCK_SIZE));
            PipeBarrier<PIPE_V>();

            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            // Raw UB deref: GetValue's __inout_pipe__(S) adds implicit per-read
            // pipe handling; the V_S pair above orders the Sort32 result.
            UbView(groupScoresUb, VECTOR_MAX_BYTESIZE / sizeof(float))
                .SetValue(gIdx, *sortTmpUb + *(sortTmpUb + 2));
            SetFlag<HardEvent::S_V>(EVENT_ID0);
        }
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        PipeBarrier<PIPE_V>();

        // select nTopkGroup
        Sort32(UbView(sortTmpUb, sortTmpElems),
               UbView(groupScoresUb, VECTOR_MAX_BYTESIZE / sizeof(float)),
               UbView(indicesInUb, idxBufElems),
               (int32_t)DIV_ROUND_UP(nTopkGroup, SORT_BLOCK_SIZE));
        PipeBarrier<PIPE_V>();
        // GatherMask pattern 2 (odd lanes) unpacks exactly nTopkGroup group indices from the
        // (score, index) pairs. dav_c220: vreducev2 reads the SetMask(nTopkGroup) ambient;
        // the full-mask restore re-widens it for the Level-0 consumers below. dav_c310: the
        // full-register odd stream carries the same first nTopkGroup indices (ambient full).
#if defined(__DAV_C220_VEC__)
        SetMask(nTopkGroup);
        GatherMask(UbView(groupIndicesUb, VECTOR_MAX_BYTESIZE / sizeof(uint32_t)),
                   UbView((__ubuf__ uint32_t *)sortTmpUb, 64), (uint8_t)2, 1);
        set_vector_mask((uint64_t)-1, (uint64_t)-1);
#else  // __DAV_C310_VEC__
        GatherMask(UbView(groupIndicesUb, 32), UbView((__ubuf__ uint32_t *)sortTmpUb, 64),
                   (uint8_t)2, 1);
#endif
        PipeBarrier<PIPE_V>();

        int block = DIV_ROUND_UP(nExpertsPerGroup * sizeof(float), BLOCK_SIZE);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        for (int i = 0; i < nTopkGroup; i++) {
            // Raw UB deref: GetValue's __inout_pipe__(S) adds implicit per-read
            // pipe handling; the V_S pair above orders the GatherMask result.
            uint32_t gIdx = *(groupIndicesUb + (uint32_t)i);
            DataCopy(UbView(scoresUb, idxBufElems)[i * nExpertsPerGroup],
                     UbView(calcUb, fp32BufElems)[gIdx * nExpertsPerGroup],
                     DataCopyParams(1, (uint16_t)block, 0, 0));
            DataCopy(UbView(indicesUb, idxBufElems)[i * nExpertsPerGroup],
                     UbView(indicesInUb, idxBufElems)[gIdx * nExpertsPerGroup],
                     DataCopyParams(1, (uint16_t)block, 0, 0));
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void SelectTopK()
    {
        // Constant-position views over the raw UB members.
        LocalTensor<float> sortTmp = UbView(sortTmpUb, sortTmpElems);
        LocalTensor<float> sortMrgTmp = UbView(sortMrgTmpUb, sortTmpElems);
        LocalTensor<uint32_t> indicesTopK = UbView(indicesTopKUb, fp32BufElems);
        LocalTensor<float> weightsTopK = UbView(weightsTopKUb, VECTOR_MAX_BYTESIZE / sizeof(float));
        LocalTensor<float> reduceTmp = UbView(reduceTmpUb, fp32BufElems);
        // Re-pin the padding lanes to FLOAT_MIN before sorting (the nGroup == 1
        // vadd rewrites them for non-64-multiple expert counts).
        PadScoresTail();
        Sort32(sortTmp, UbView(scoresUb, idxBufElems),
               (nGroup > 1) ? UbView(indicesUb, idxBufElems) : UbView(indicesInUb, idxBufElems),
               (int32_t)(nSortScores / SORT_BLOCK_SIZE));
        PipeBarrier<PIPE_V>();

        {
            MrgSortSrcList<float> srcList(sortTmp, sortTmp[(uint32_t)SORT_RESULT_BLOCK_SIZE],
                                          sortTmp[(uint32_t)(2 * SORT_RESULT_BLOCK_SIZE)],
                                          sortTmp[(uint32_t)(3 * SORT_RESULT_BLOCK_SIZE)]);
            const uint16_t elementLengths[4] = {
                static_cast<uint16_t>(SORT_BLOCK_SIZE), static_cast<uint16_t>(SORT_BLOCK_SIZE),
                static_cast<uint16_t>(SORT_BLOCK_SIZE), static_cast<uint16_t>(SORT_BLOCK_SIZE)};
            uint32_t sortedNum[4];
            MrgSort(sortMrgTmp, srcList, elementLengths, sortedNum, 0xF, 1);
        }
        PipeBarrier<PIPE_V>();

        // nSortScores >= 4 * SORT_BLOCK_SIZE by construction, so this cannot underflow.
        uint64_t nSortBlocks = nSortScores / SORT_BLOCK_SIZE;
        uint64_t tailLen = nSortBlocks > 4 ? nSortBlocks - 4 : 0;

        DumpBuffer(sortTmpUb, "sortTmp 0", 160, 2);

        DataCopy(sortTmp, sortMrgTmp,
                 DataCopyParams(1,
                                (uint16_t)DIV_ROUND_UP(
                                    4 * SORT_RESULT_BLOCK_SIZE * sizeof(uint32_t), BLOCK_SIZE),
                                0, 0));
        PipeBarrier<PIPE_V>();
        DumpBuffer(sortMrgTmpUb, "sortMrgTmp 1", 160, 2);

        for (int i = 4; i < 4 + tailLen; i++) {
            // Running result (i blocks) merged with the next block, two ways
            // valid: the unused ways bind same-address views (validBit masks
            // them off in hardware), their lengths are 0.
            MrgSortSrcList<float> srcList(sortTmp, sortTmp[(uint32_t)(i * SORT_RESULT_BLOCK_SIZE)],
                                          sortTmp, sortTmp);
            const uint16_t elementLengths[4] = {static_cast<uint16_t>(SORT_BLOCK_SIZE * i),
                                                static_cast<uint16_t>(SORT_BLOCK_SIZE), 0, 0};
            uint32_t sortedNum[4];
            MrgSort(sortMrgTmp, srcList, elementLengths, sortedNum, 0b11, 1);
            PipeBarrier<PIPE_V>();
            DataCopy(
                sortTmp, sortMrgTmp,
                DataCopyParams(1,
                               (uint16_t)DIV_ROUND_UP(
                                   (i + 1) * SORT_RESULT_BLOCK_SIZE * sizeof(uint32_t), BLOCK_SIZE),
                               0, 0));
            PipeBarrier<PIPE_V>();
            DumpBuffer(sortMrgTmpUb, "sortMrgTmp 3", 160, 2);
            DumpBuffer(sortMrgTmpUb, "sortMrgTmp 3", 160, 2, 1, true);
        }

        // Pattern 2 extracts the topK index payload from the fully merged
        // (score, index) run; both fork paths exit with the ambient full mask.
#if defined(__DAV_C220_VEC__)
        GatherMask(indicesTopK, sortMrgTmp.ReinterpretCast<uint32_t>(), (uint8_t)2, 1);
#else  // __DAV_C310_VEC__
        GatherMask(UbView(indicesTopKUb, 32), UbView((__ubuf__ uint32_t *)sortMrgTmpUb, 64),
                   (uint8_t)2, 1);
#endif
        PipeBarrier<PIPE_V>();
        DumpBuffer(indicesTopKUb, "indicesTopK 4", 160, 1, 0, true);

        // topK <= 8 contract (MOE_GATE_MAX_TOPK, enforced by the XliteOpSigmoidTopK host
        // guard, issue #70): the block repeat keeps only indicesTopK[0..7] live, so the
        // Gather below fills weightsTopK[i] = calc_unbiased[indices[i % 8]] and a topK > 8
        // would silently duplicate the first 8 experts into lanes [8, topK).
        // srcBlkStride=0 keeps the non-canonical stride (the 8 source blocks of the repeat
        // re-read the same 32B block; Level-2 would normalize it and change behavior).
        // isSetMask=false reads the full window, which holds on both paths: nGroup > 1
        // restored it in CalcGroupScores, and nGroup == 1 early-returns with the Run entry
        // pin intact (GatherMask leaves the register alone on both arch forks).
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        Muls<int32_t, false>(sortMrgTmp.ReinterpretCast<int32_t>(),
                             indicesTopK.ReinterpretCast<int32_t>(), (int32_t)4, fullMask, 1,
                             UnaryRepeatParams(1, 0, 0, 0));
        PipeBarrier<PIPE_V>();
        // Gather Level-0: src binds the ReinterpretCast u32 view of calcUnbiasedUb
        // at the same address; the mask counts elements (64 = full-mask
        // repeat=1); dstRepStride=0 is inert at repeat=1.
        Gather(weightsTopK.ReinterpretCast<uint32_t>(),
               UbView(calcUnbiasedUb, fp32BufElems).template ReinterpretCast<uint32_t>(),
               sortMrgTmp.ReinterpretCast<uint32_t>(), 0, (uint64_t)VECTOR_MAX_NUM_OF_FP32, 1, 0);
        PipeBarrier<PIPE_V>();

        // kernel_macro.h ReduceSum tree-reduction helper.
        ReduceSum(reduceTmpUb, weightsTopKUb, topK);
        Brcb(reduceTmp.ReinterpretCast<uint32_t>(), reduceTmp.ReinterpretCast<uint32_t>(), 1,
             BrcbRepeatParams(0, 0));
        PipeBarrier<PIPE_V>();
        if (normTopKProb) {
            // src1 stride (0, 0) broadcasts reduceTmpUb[0..7] per 32B block;
            // Level-0 keeps the non-canonical stride (same rationale as the
            // vmuls above). isSetMask=false reads the full window the Brcb leaves
            // (its impl emits a ResetMask).
            Div<float, false>(weightsTopK, weightsTopK, reduceTmp, fullMask, 1,
                              BinaryRepeatParams(1, 1, 0, 8, 8, 0));
            PipeBarrier<PIPE_V>();
        }
        Muls<float, false>(weightsTopK, weightsTopK, scale, (uint64_t)-1, (uint8_t)1,
                           UnaryRepeatParams(1, 1, 8, 8));
        SetFlag<HardEvent::V_S>(EVENT_ID0);
    }

    __aicore__ inline void FillOutMap()
    {
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        if (eplb) {
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID2);
        }
        // Raw UB deref: GetValue's __inout_pipe__(S) adds implicit per-read pipe
        // handling; the V_S pair above (set by SelectTopK) orders the
        // GatherMask/Div results both loops read.
        for (int i = 0; i < topK; ++i) {
            uint32_t idx = *(indicesTopKUb + (uint32_t)i);
            if (eplb) {
                idx = tableRowUb[idx];
                if (idx >= nOut) {
                    continue;
                }
            }
            // kernel_macro.h bitmapSet: retained raw-pointer helper (u64 bit set).
            bitmapSet((__ubuf__ uint64_t *)routingMapOutUb, idx);
            weightsOutUb[idx] = *(weightsTopKUb + i);
        }
        if (eplb) {
            SetFlag<HardEvent::S_MTE2>(EVENT_ID2);
        }
        if constexpr (std::is_same<Dtype, bfloat16_t>::value) {
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
            // Down-convert the fp32 weights to bf16 (round-to-nearest-even).
            ConvertOutput(UbView(weightsOutTmpUb, dtypeOutElems), UbView(weightsOutUb, outBufElems),
                          (uint16_t)calcRepeatOut);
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

        DumpBuffer(routingMapOutUb, "routingMapOut [final]", 5, 1, 0, true);
        // BIT1 rows are DIV_ROUND_UP(nOut, 8) bytes (272 experts -> 34B): the row stride is not
        // always a 4B multiple, so rows are addressed through the uint8 view (u32 element
        // indexing reaches every row only when nOut % 32 == 0).
        DataCopyPad(GmView(routingMapBytesGm + (uint64_t)tokenIdx * DIV_ROUND_UP(nOut, 8)),
                    UbView((__ubuf__ uint8_t *)routingMapOutUb, DIV_ROUND_UP(nOut, 8)),
                    DataCopyExtParams(1, (uint32_t)DIV_ROUND_UP(nOut, 8), 0, 0, 0));
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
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
    uint32_t nGroup;
    uint32_t nTopkGroup;
    uint32_t nExpertsPerGroup;
    uint32_t nScores;
    uint32_t nSortScores;  // nScores padded up to >= 4 * SORT_BLOCK_SIZE for vmrgsort4
    uint32_t topK;
    bool normTopKProb;
    float scale;
    int calcRepeat;
    int calcRepeatOut;  // repeat count over the physical output width

    __gm__ Dtype *scoresGm;
    __gm__ float *biasGm;
    __gm__ Dtype *weightsMapGm;
    __gm__ uint32_t *indicesGm;
    __gm__ uint32_t *routingTableGm;    // EPLB
    __gm__ uint8_t *routingMapBytesGm;  // EPLB: uint8 view; bitmap rows are byte-strided

    // Raw UB slots. The AscendC call surface goes through constant-position UbView bindings
    // at the use sites; the raw-pointer surfaces (DumpBuffer debugging, kernel_macro.h
    // bitmapSet) consume the raw pointers directly, and int32/uint32 semantics
    // (Gather/Brcb/Muls, GatherMask src) derive same-address views via ReinterpretCast.
    // bf16-only slots exist only in the bf16 instantiation.
    __ubuf__ float *scoresInUb;
    __ubuf__ Dtype *scoresInTmpUb;
    __ubuf__ float *biasInUb;
    __ubuf__ uint32_t *indicesInUb;
    __ubuf__ uint32_t *routingMapOutUb;
    __ubuf__ float *weightsOutUb;
    __ubuf__ Dtype *weightsOutTmpUb;
    __ubuf__ float *calcUnbiasedUb;
    __ubuf__ float *calcUb;
    __ubuf__ float *scoresUb;
    __ubuf__ uint32_t *indicesUb;
    __ubuf__ float *groupScoresUb;
    __ubuf__ uint32_t *groupIndicesUb;
    __ubuf__ float *reduceTmpUb;
    __ubuf__ float *sortTmpUb;
    __ubuf__ float *sortMrgTmpUb;
    __ubuf__ float *weightsTopKUb;
    __ubuf__ uint32_t *indicesTopKUb;
    __ubuf__ uint32_t *tableRowUb;  // EPLB: this token's table row
    // Element counts for the UbView bindings above (bytes laid out in Init).
    uint32_t fp32BufElems = 0;   // pad / sizeof(float) family
    uint32_t idxBufElems = 0;    // idxPad / sizeof(float) family
    uint32_t sortTmpElems = 0;   // sortTmpUb / sortMrgTmpUb: 2 * idxPad / sizeof(float)
    uint32_t dtypeBufElems = 0;  // bf16 staging slots: padDtype / sizeof(Dtype)
    uint32_t outBufElems = 0;    // EPLB: output slots at padOut / sizeof(float)
    uint32_t dtypeOutElems = 0;  // EPLB: bf16 output slots at padDtypeOut / sizeof(Dtype)
};

#define SIGMOID_TOPK_FUNC_DEFINE(dtype)                                                          \
    extern "C" __global__ __aicore__ void sigmoid_topk_##dtype(                                  \
        GM_ADDR scores, GM_ADDR indices, GM_ADDR bias, float scale, GM_ADDR weightsMap,          \
        GM_ADDR routingMap, GM_ADDR routingTable, uint32_t numTokens, uint32_t numRoutedExperts, \
        uint32_t numPhysicalExperts, uint32_t numRows, uint32_t nGroup, uint32_t nTopkGroup,     \
        uint32_t topK, bool normTopKProb)                                                        \
    {                                                                                            \
        SigmoidTopK<dtype> op;                                                                   \
        op.Init(scores, indices, bias, scale, weightsMap, routingMap, routingTable, numTokens,   \
                numRoutedExperts, numPhysicalExperts, numRows, nGroup, nTopkGroup, topK,         \
                normTopKProb);                                                                   \
        op.Run();                                                                                \
    }
#else
#define SIGMOID_TOPK_FUNC_DEFINE(dtype)                                                          \
    extern "C" __global__ __aicore__ void sigmoid_topk_##dtype(                                  \
        GM_ADDR scores, GM_ADDR indices, GM_ADDR bias, float scale, GM_ADDR weightsMap,          \
        GM_ADDR routingMap, GM_ADDR routingTable, uint32_t numTokens, uint32_t numRoutedExperts, \
        uint32_t numPhysicalExperts, uint32_t numRows, uint32_t nGroup, uint32_t nTopkGroup,     \
        uint32_t topK, bool normTopKProb)                                                        \
    {                                                                                            \
    }
#endif
