/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
 */

/**
 * @brief Select topK elements from a batch of sequences.
 *
 * Constraints:
 *  - Only topK equals 2048 is supported
 *
 * @param[in] scores Scores values for each batch padded up to maxSeqLen [numBatches X maxSeqLen]
 * @param[in] indices torch.arange-like array [0..maxSeqLen]
 * @param[out] outIndices computed topK indices [numBatches X topK]
 * @param[in] lens Number of tokens in each batch [numBatches]
 * @param[in] maxSeqLen Maximal possible number of tokens in a batch
 * @param[in] numBatches Number of batches
 * @param[in] topK How many top elements to find
 */

#pragma once
#include "kernel_macro.h"
#include "kernel_operator.h"
#include <limits>

// #define XLITE_KERNEL_DEBUG
#include "debug.h"

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
constexpr uint32_t BIT_SIZE_OF_U32 = 32;
constexpr uint64_t SORT_RESULT_BLOCK_SIZE = SORT_BLOCK_SIZE * 2;
constexpr uint32_t CHUNK_SIZE = 2048;

static __aicore__ inline void DumpBufferIndex(__ubuf__ float *buf, const __gm__ char *name,
                                              int size, int step = 1)
{
    DumpBuffer(buf, name, size, step, 1, true);
}

template <typename Dtype>
class XliteTopK
{
public:
    __aicore__ inline XliteTopK() = default;

    __aicore__ inline void Init(GM_ADDR scores, GM_ADDR indices, GM_ADDR outIndices,
                                GM_ADDR queryLens, GM_ADDR cachedLens, uint32_t maxSeqLen,
                                uint32_t numBatches, uint32_t topK)
    {
        set_mask_norm();
        // Raw __gm__ members (baseline storage form): the tensor views are
        // pinned at each use site via GmView so the position stays type-level.
        this->scoresGm = reinterpret_cast<__gm__ Dtype *>(scores);
        this->indicesGm = reinterpret_cast<__gm__ uint32_t *>(indices);
        this->outIndicesGm = reinterpret_cast<__gm__ uint32_t *>(outIndices);
        this->queryLensGm = reinterpret_cast<__gm__ uint32_t *>(queryLens);
        this->cachedLensGm = reinterpret_cast<__gm__ uint32_t *>(cachedLens);

        this->topK = topK;
        this->nBatches = numBatches;
        this->maxSeqLen = maxSeqLen;

        uint32_t pad = ROUND_UP(topK, VECTOR_MAX_NUM_OF_FP32) * sizeof(float);
        uint32_t padDtype = ROUND_UP(topK, VECTOR_MAX_BYTESIZE / sizeof(Dtype)) * sizeof(Dtype);
        uint64_t off = 0;
        // Raw __ubuf__ members (baseline storage form): `off` byte addresses
        // accumulate from 0; the views are pinned at each use site via UbView so
        // the tensor position stays compile-time. The *Elems members carry the
        // element counts for those bindings.
        this->padElems = pad / sizeof(float);
        this->topkBufElems = 4 * pad / sizeof(float);
        this->scratchElems = 2 * pad / sizeof(float);
        this->lensElems =
            ROUND_UP(numBatches * sizeof(uint32_t), UB_BUF_ALIGN_SIZE) / sizeof(uint32_t);
        scoresInF32 = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        dbg_printf("scoresIn: %lx\n", off);
        off += pad;
        indicesInUb = reinterpret_cast<__ubuf__ uint32_t *>((uintptr_t)off);
        dbg_printf("indicesIn: %lx\n", off);
        off += pad;
        dbg_printf("indices: %lx\n", off);
        off += pad;

        topkBufF32[0] = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        dbg_printf("topk0: %lx\n", off);
        off += 4 * pad;
        topkBufF32[1] = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        dbg_printf("topk1: %lx\n", off);
        off += 4 * pad;
        scratchUb[0] = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        dbg_printf("scratch0: %lx\n", off);
        off += 2 * pad;
        scratchUb[1] = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        dbg_printf("scratch1: %lx\n", off);
        off += 2 * pad;

        if constexpr (std::is_same<Dtype, bfloat16_t>::value) {
            scoresDtypeUb = reinterpret_cast<__ubuf__ Dtype *>((uintptr_t)off);
            dbg_printf("scoresInTmp: %lx\n", off);
            off += pad / 2;
        } else {
            // fp32: the dtype staging view aliases scoresIn — scores are consumed in place.
            scoresDtypeUb = scoresInF32;
        }
        queryLensInUb = reinterpret_cast<__ubuf__ uint32_t *>((uintptr_t)off);
        dbg_printf("queryLensIn: %lx\n", off);
        off += ROUND_UP(numBatches * sizeof(uint32_t), UB_BUF_ALIGN_SIZE);
        cachedLensInUb = reinterpret_cast<__ubuf__ uint32_t *>((uintptr_t)off);
        dbg_printf("cachedLensIn: %lx\n", off);
        off += ROUND_UP(numBatches * sizeof(uint32_t), UB_BUF_ALIGN_SIZE);
        dbg_printf("Allocated in UB: %lu\n", off);
        // GatherMask pattern-form src0 (topkBuf) invariant: the whole layout
        // stays below the guard line — see UB_GATHERMASK_GUARD in kernel_macro.h.
        assert(off <= UB_SIZE - UB_GATHERMASK_GUARD);
    }

    __aicore__ inline void Merge4(const LocalTensor<float> &dst, const LocalTensor<float> &src,
                                  uint64_t mrgRepeat, uint64_t blockSize)
    {
        uint32_t resultBlockSize = 2 * (uint32_t)blockSize;
        MrgSortSrcList<float> srcList(src, src[resultBlockSize], src[2 * resultBlockSize],
                                      src[3 * resultBlockSize]);
        const uint16_t elementLengths[4] = {
            static_cast<uint16_t>(blockSize), static_cast<uint16_t>(blockSize),
            static_cast<uint16_t>(blockSize), static_cast<uint16_t>(blockSize)};
        uint32_t sortedNum[4];
        MrgSort(dst, srcList, elementLengths, sortedNum, 0xF, (int32_t)mrgRepeat);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Merge2(const LocalTensor<float> &dst, const LocalTensor<float> &src0,
                                  const LocalTensor<float> &src1, uint64_t mrgRepeat,
                                  uint64_t blockSize)
    {
        // Two-way merge: the unused ways bind same-address views (the validBit
        // masks them off in hardware), and their lengths are 0.
        MrgSortSrcList<float> srcList(src0, src1, src0, src1);
        const uint16_t elementLengths[4] = {static_cast<uint16_t>(blockSize),
                                            static_cast<uint16_t>(blockSize), 0, 0};
        uint32_t sortedNum[4];
        MrgSort(dst, srcList, elementLengths, sortedNum, 0b11, (int32_t)mrgRepeat);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Run()
    {
        SetAtomicNone();
        // Mask state: the retained raw primitives (GatherMask around vreducev2,
        // Level-0 calls) do not self-manage the mask register and depend on the
        // pinned norm/full-mask state, so the global mask init stays.
        set_mask_norm();
        set_vector_mask((uint64_t)-1, (uint64_t)-1);
        DataCopyPad(UbView(queryLensInUb, lensElems), GmView(queryLensGm),
                    DataCopyExtParams(1, (uint32_t)(nBatches * sizeof(uint32_t)), 0, 0, 0),
                    DataCopyPadExtParams<uint32_t>());
        DataCopyPad(UbView(cachedLensInUb, lensElems), GmView(cachedLensGm),
                    DataCopyExtParams(1, (uint32_t)(nBatches * sizeof(uint32_t)), 0, 0, 0),
                    DataCopyPadExtParams<uint32_t>());
        PipeBarrier<PIPE_MTE2>();

        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

        uint32_t mIdx = 0;
        for (int batchIdx = 0; batchIdx < nBatches; batchIdx++) {
            // Raw UB scalar loads without the __inout_pipe__(S) implicit sync;
            // the MTE2_S pair above orders the DataCopyPad-produced data.
            uint32_t queryLen = *(queryLensInUb + batchIdx);
            uint32_t cachedLen = *(cachedLensInUb + batchIdx);
            uint32_t len = queryLen + cachedLen;
            for (int queryIdx = 0; queryIdx < queryLen; queryIdx++, mIdx++) {
                if (mIdx % block_num != block_idx) {
                    continue;
                }
                PipeBarrier<PIPE_ALL>();

                initTopk();

                int current = 0;
                uint32_t offset = 0;
                for (uint32_t processed = 0; processed < len;) {
                    uint32_t length = min(len - processed, CHUNK_SIZE);

                    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);

                    SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
                    WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);

                    CopyInIndices(offset, length);
                    CopyInScores(mIdx * maxSeqLen + offset, length);
                    PadInputs(length);

                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

                    if constexpr (std::is_same<Dtype, bfloat16_t>::value) {
                        // Up-convert the bf16 chunk to fp32 (shared helper; the
                        // envelope covers the full CHUNK_SIZE). fp32 needs no
                        // conversion — its dtype staging view aliases scoresIn.
                        ConvertInput(UbView(scoresInF32, padElems), UbView(scoresDtypeUb, padElems),
                                     (uint16_t)DIV_ROUND_UP(CHUNK_SIZE, VECTOR_MAX_NUM_OF_FP32));
                        DumpBuffer(scoresDtypeUb, "scoresInTmp", 10);
                        PipeBarrier<PIPE_V>();
                    }

                    Sort(CHUNK_SIZE, current);

                    processed += length;
                    current = 1 - current;
                    offset += length;
                }

                SetFlag<HardEvent::S_V>(EVENT_ID0);
                WaitFlag<HardEvent::S_V>(EVENT_ID0);

                FillOutScores(mIdx, current);
            }
        }

        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void CopyInIndices(int offset, uint32_t len)
    {
        DataCopyPad(UbView(indicesInUb, padElems), GmView(indicesGm + (uint64_t)offset),
                    DataCopyExtParams(1, (uint32_t)(len * sizeof(uint32_t)), 0, 0, 0),
                    DataCopyPadExtParams<uint32_t>());
        DumpBuffer(indicesInUb, "indicesIn", 10, 1, 0, true);
    }

    __aicore__ inline void CopyInScores(int offset, uint32_t len)
    {
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);

        DataCopyPad(UbView(scoresDtypeUb, padElems), GmView(scoresGm + (uint64_t)offset),
                    DataCopyExtParams(1, (uint32_t)(len * sizeof(Dtype)), 0, 0, 0),
                    DataCopyPadExtParams<Dtype>());
    }

    __aicore__ inline void PadInputs(uint32_t len)
    {
        Dtype min;
        // Elements per duplicate repeat (fp32: 64, bf16: 128 — one 256B vector).
        // The write base must sit on a vbatch (32B) boundary; out-of-range tail
        // lanes are gated by the lane mask.
        uint32_t vbatch;

        if constexpr (std::is_same<Dtype, float>::value) {
            min = -std::numeric_limits<float>::infinity();
            vbatch = 64;

        } else if constexpr (std::is_same<Dtype, bfloat16_t>::value) {
            min = -3.4028235e+38;
            vbatch = 128;
        }
        if (len >= 2048) {
            return;
        }

        uint32_t base = ROUND_DOWN(len, vbatch);
        uint32_t tail = len % vbatch;
        uint64_t top;
        uint64_t bottom;
        uint64_t chunk = DIV_ROUND_UP(len, vbatch) - 1;

        if (tail == 0) {
            top = 0;
            bottom = 0;
        } else if (tail < 64) {
            top = (uint64_t)-1;
            bottom = ((1UL << (tail)) - 1) ^ (uint64_t)-1;
        } else if (tail == 64) {
            top = (uint64_t)-1;
            bottom = 0;
        } else {
            top = ((1UL << (tail - 64)) - 1) ^ (uint64_t)-1;
            bottom = 0;
        }

        uint32_t repeat = (CHUNK_SIZE / vbatch) - DIV_ROUND_UP(len, vbatch);

        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        // Tail window: write exactly the [tail, vbatch) lanes with the base kept
        // on the vbatch boundary. A count-form write from buf[len] would use a
        // non-32B-aligned base and fault (507035, device-verified on the len=1
        // bf16 case), so the masked Level-0 form is mandatory here.
        uint64_t tailMask[2] = {bottom, top};
        Duplicate(UbView(scoresDtypeUb, padElems)[(uint32_t)(chunk * vbatch)], min, tailMask, 1, 1,
                  8);
        // The masked window leaves tailMask in the register; restore the full
        // window before the Level-0 call below (the old count form's dance used
        // to reset the register implicitly; ConvertInput after PadInputs also
        // reads the full window).
        set_vector_mask((uint64_t)-1, (uint64_t)-1);

        // Remaining full vbatch windows up to CHUNK_SIZE: 256B-aligned base, so
        // the count form's repeat x vbatch envelope converts to the Level-0 full
        // mask form (reads the full window restored above; the entry pin itself
        // was already overwritten by initTopk's even/odd windows).
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        Duplicate<Dtype, false>(UbView(scoresDtypeUb, padElems)[(uint32_t)((chunk + 1) * vbatch)],
                                min, fullMask, (uint8_t)repeat, (uint16_t)1, (uint8_t)8);

        (void)base;
    }

    __aicore__ inline void Sort(uint32_t len, int current)
    {
        auto repeat = len / SORT_BLOCK_SIZE;
        Sort32(UbView(scratchUb[current], scratchElems), UbView(scoresInF32, padElems),
               UbView(indicesInUb, padElems), (int32_t)repeat);
        PipeBarrier<PIPE_V>();

        // kernel_macro.h MrgSort tree-merge helper: localSortUb receives
        // whichever scratch buffer (scratch0 or scratch1) holds the merged run.
        LocalTensor<float> localSortUb;
        MrgSort(UbView(scratchUb[current], scratchElems),
                UbView(scratchUb[1 - current], scratchElems), repeat, localSortUb);
        Merge2(UbView(topkBufF32[1 - current], topkBufElems),
               UbView(topkBufF32[current], topkBufElems), localSortUb, 1, 2048);
    }

    __aicore__ inline void initTopk()
    {
        uint64_t even = 0x5555555555555555;
        uint64_t odd = 0xAAAAAAAAAAAAAAAA;
        float min = -std::numeric_limits<float>::infinity();

        // Interleave (value, index) pairs over even/odd lanes: value lanes get
        // -inf, index lanes 0 (Level-0 mask[] Duplicate).
        uint64_t evenMask[2] = {even, even};
        Duplicate(UbView(topkBufF32[0], topkBufElems), min, evenMask, (uint8_t)(topK * 2 / 64), 1,
                  8);
        PipeBarrier<PIPE_V>();

        uint64_t oddMask[2] = {odd, odd};
        Duplicate(UbView(topkBufF32[0], topkBufElems), 0.0f, oddMask, (uint8_t)(topK * 2 / 64), 1,
                  8);
        PipeBarrier<PIPE_V>();
        // Level-0 Duplicate leaves the programmed lane mask in the register;
        // restore the full mask for the retained raw primitives below (same
        // rationale as Run's global init).
        set_vector_mask((uint64_t)-1, (uint64_t)-1);

        DumpBuffer(topkBufF32[0], "topkBuf[0]", 2048, 2, 0, false);
        DumpBuffer(topkBufF32[0], "topkBuf[0]", 2048, 2, 1, true);
    }

    __aicore__ inline void FillOutScores(int offset, int current)
    {
        // Constant-position views over the rotating topk buffers.
        LocalTensor<float> topkBufCur = UbView(topkBufF32[current], topkBufElems);
        LocalTensor<float> topkBufNext = UbView(topkBufF32[1 - current], topkBufElems);
        DumpBuffer((__ubuf__ uint32_t *)topkBufF32[current], "Result", 10, 2, 1, true);

        // Pattern 2 (odd lanes) extracts the index payload from the interleaved
        // (value, index) pairs under the pinned full mask; the dense
        // topK-element output envelope is unchanged on both fork paths (arch
        // rationale in kernel_macro.h: KmGatherMask / KmGatherMaskDintlv).
#if defined(__DAV_C220_VEC__)
        KmGatherMask(topkBufNext.ReinterpretCast<uint32_t>(),
                     topkBufCur.ReinterpretCast<uint32_t>(), (uint8_t)2,
                     GatherMaskParams(1, (uint16_t)(topK / 32), 8, 0));
#else  // __DAV_C310_VEC__
        KmGatherMaskDintlv<false, true>(nullptr, (__ubuf__ uint32_t *)topkBufF32[1 - current],
                                        (__ubuf__ uint32_t *)topkBufF32[current],
                                        (uint16_t)(topK / 32));
#endif
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopyPad(GmView(outIndicesGm + (uint64_t)offset * topK),
                    topkBufNext.ReinterpretCast<uint32_t>(),
                    DataCopyExtParams(1, (uint32_t)(topK * sizeof(uint32_t)), 0, 0, 0));
    }

private:
    uint32_t nBatches;
    uint32_t topK;
    uint32_t maxSeqLen;

    __gm__ Dtype *scoresGm;
    __gm__ uint32_t *indicesGm;
    __gm__ uint32_t *outIndicesGm;
    __gm__ uint32_t *queryLensGm;
    __gm__ uint32_t *cachedLensGm;

    // Raw UB slots (baseline storage form). The AscendC call surface goes
    // through constant-position UbView bindings at the use sites: scoresInF32
    // is the fp32 buffer (Sort32 src); scoresDtypeUb is the dtype staging slot
    // (fp32: aliases scoresIn; bf16: the scoresInTmp slot); topkBufF32 is the
    // interleaved value+index buffer pair (the uint32 index-payload view is
    // derived at the call sites via ReinterpretCast); scratchUb is the sort
    // workspace. The retained raw-pointer surface (DumpBuffer debugging and
    // the S-pipe lens reads) consumes the raw members directly.
    __ubuf__ float *scoresInF32;
    __ubuf__ Dtype *scoresDtypeUb;
    __ubuf__ uint32_t *indicesInUb;
    __ubuf__ uint32_t *queryLensInUb;
    __ubuf__ uint32_t *cachedLensInUb;
    __ubuf__ float *topkBufF32[2];
    __ubuf__ float *scratchUb[2];
    // Element counts for the UbView bindings above (bytes laid out in Init).
    uint32_t padElems = 0;      // scoresInF32 / indicesInUb / scoresDtypeUb: pad bytes
    uint32_t topkBufElems = 0;  // topkBufF32: 4 * pad bytes
    uint32_t scratchElems = 0;  // scratchUb: 2 * pad bytes
    uint32_t lensElems = 0;     // queryLensInUb / cachedLensInUb
};

#define TOPK_FUNC_DEFINE(dtype)                                                                   \
    extern "C" __global__ __aicore__ void topk_##dtype(                                           \
        GM_ADDR scores, GM_ADDR indices, GM_ADDR outIndices, GM_ADDR queryLens,                   \
        GM_ADDR cachedLens, uint32_t maxSeqLen, uint32_t numBatches, uint32_t topK)               \
    {                                                                                             \
        XliteTopK<dtype> op;                                                                      \
        op.Init(scores, indices, outIndices, queryLens, cachedLens, maxSeqLen, numBatches, topK); \
        op.Run();                                                                                 \
    }
#else
#define TOPK_FUNC_DEFINE(dtype)                                                     \
    extern "C" __global__ __aicore__ void topk_##dtype(                             \
        GM_ADDR scores, GM_ADDR indices, GM_ADDR outIndices, GM_ADDR queryLens,     \
        GM_ADDR cachedLens, uint32_t maxSeqLen, uint32_t numBatches, uint32_t topK) \
    {                                                                               \
    }
#endif
