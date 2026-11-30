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

#ifdef __DAV_C220_VEC__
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
        this->scoresGm.SetGlobalBuffer((__gm__ Dtype *)scores);
        this->indicesGm.SetGlobalBuffer((__gm__ uint32_t *)indices);
        this->outIndicesGm.SetGlobalBuffer((__gm__ uint32_t *)outIndices);
        this->queryLensGm.SetGlobalBuffer((__gm__ uint32_t *)queryLens);
        this->cachedLensGm.SetGlobalBuffer((__gm__ uint32_t *)cachedLens);

        this->topK = topK;
        this->nBatches = numBatches;
        this->maxSeqLen = maxSeqLen;

        uint32_t pad = ROUND_UP(topK, VECTOR_MAX_NUM_OF_FP32) * sizeof(float);
        uint32_t padDtype = ROUND_UP(topK, VECTOR_MAX_BYTESIZE / sizeof(Dtype)) * sizeof(Dtype);
        uint64_t off = 0;

        scoresInF32 = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, pad / sizeof(float));
        dbg_printf("scoresIn: %lx\n", off);
        off += pad;
        indicesInUb =
            LocalTensor<uint32_t>(TPosition::VECCALC, (uint32_t)off, pad / sizeof(uint32_t));
        indicesIn = reinterpret_cast<__ubuf__ uint32_t *>((uintptr_t)off);
        dbg_printf("indicesIn: %lx\n", off);
        off += pad;
        dbg_printf("indices: %lx\n", off);
        off += pad;

        this->topkBuf[0] = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        topkBufF32[0] =
            LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, 4 * pad / sizeof(float));
        topkBufU32[0] =
            LocalTensor<uint32_t>(TPosition::VECCALC, (uint32_t)off, 4 * pad / sizeof(uint32_t));
        dbg_printf("topk0: %lx\n", off);
        off += 4 * pad;
        this->topkBuf[1] = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        topkBufF32[1] =
            LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, 4 * pad / sizeof(float));
        topkBufU32[1] =
            LocalTensor<uint32_t>(TPosition::VECCALC, (uint32_t)off, 4 * pad / sizeof(uint32_t));
        dbg_printf("topk1: %lx\n", off);
        off += 4 * pad;
        this->scratch[0] = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        scratchUb[0] =
            LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, 2 * pad / sizeof(float));
        dbg_printf("scratch0: %lx\n", off);
        off += 2 * pad;
        this->scratch[1] = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        scratchUb[1] =
            LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, 2 * pad / sizeof(float));
        dbg_printf("scratch1: %lx\n", off);
        off += 2 * pad;

        if constexpr (std::is_same<Dtype, bfloat16_t>::value) {
            scoresInTmp = reinterpret_cast<__ubuf__ Dtype *>((uintptr_t)off);
            scoresDtypeUb =
                LocalTensor<Dtype>(TPosition::VECCALC, (uint32_t)off, pad / 2 / sizeof(Dtype));
            dbg_printf("scoresInTmp: %lx\n", off);
            off += pad / 2;
        } else {
            // fp32: the dtype staging view aliases scoresIn — scores are consumed in place.
            scoresDtypeUb = LocalTensor<Dtype>(TPosition::VECCALC, 0, pad / sizeof(Dtype));
        }
        queryLensInUb = LocalTensor<uint32_t>(
            TPosition::VECCALC, (uint32_t)off,
            ROUND_UP(numBatches * sizeof(uint32_t), UB_BUF_ALIGN_SIZE) / sizeof(uint32_t));
        dbg_printf("queryLensIn: %lx\n", off);
        off += ROUND_UP(numBatches * sizeof(uint32_t), UB_BUF_ALIGN_SIZE);
        cachedLensInUb = LocalTensor<uint32_t>(
            TPosition::VECCALC, (uint32_t)off,
            ROUND_UP(numBatches * sizeof(uint32_t), UB_BUF_ALIGN_SIZE) / sizeof(uint32_t));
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
        DataCopyPad(queryLensInUb, queryLensGm,
                    DataCopyExtParams(1, (uint32_t)(nBatches * sizeof(uint32_t)), 0, 0, 0),
                    DataCopyPadExtParams<uint32_t>());
        DataCopyPad(cachedLensInUb, cachedLensGm,
                    DataCopyExtParams(1, (uint32_t)(nBatches * sizeof(uint32_t)), 0, 0, 0),
                    DataCopyPadExtParams<uint32_t>());
        PipeBarrier<PIPE_MTE2>();

        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

        uint32_t mIdx = 0;
        for (int batchIdx = 0; batchIdx < nBatches; batchIdx++) {
            uint32_t queryLen = queryLensInUb.GetValue(batchIdx);
            uint32_t cachedLen = cachedLensInUb.GetValue(batchIdx);
            uint32_t len = queryLen + cachedLen;
            for (int queryIdx = 0; queryIdx < queryLen; queryIdx++, mIdx++) {
                if (mIdx % GetBlockNum() != GetBlockIdx()) {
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
                        ConvertInput(scoresInF32, scoresDtypeUb,
                                     (uint16_t)DIV_ROUND_UP(CHUNK_SIZE, VECTOR_MAX_NUM_OF_FP32));
                        DumpBuffer(scoresInTmp, "scoresInTmp", 10);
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
        DataCopyPad(indicesInUb, indicesGm[offset],
                    DataCopyExtParams(1, (uint32_t)(len * sizeof(uint32_t)), 0, 0, 0),
                    DataCopyPadExtParams<uint32_t>());
        DumpBuffer(indicesIn, "indicesIn", 10, 1, 0, true);
    }

    __aicore__ inline void CopyInScores(int offset, uint32_t len)
    {
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);

        DataCopyPad(scoresDtypeUb, scoresGm[offset],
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
        Duplicate(scoresDtypeUb[(uint32_t)(chunk * vbatch)], min, tailMask, 1, 1, 8);

        // Remaining full vbatch windows up to CHUNK_SIZE: 256B-aligned base, so
        // the count form covers exactly the same range.
        Duplicate(scoresDtypeUb[(uint32_t)((chunk + 1) * vbatch)], min, (int32_t)(repeat * vbatch));

        (void)base;
    }

    __aicore__ inline void Sort(uint32_t len, int current)
    {
        __ubuf__ float *scratch0 = scratch[current];
        __ubuf__ float *scratch1 = scratch[1 - current];

        auto repeat = len / SORT_BLOCK_SIZE;
        Sort32(scratchUb[current], scoresInF32, indicesInUb, (int32_t)repeat);
        PipeBarrier<PIPE_V>();

        // kernel_macro.h MrgSort: retained CCE-signature raw-pointer tree-merge helper.
        __ubuf__ float *localSort;
        MrgSort(scratch0, scratch1, repeat, &localSort);

        // localSort is the raw UB pointer returned by the helper (scratch0 or
        // scratch1); bind it to a same-address LocalTensor for the AscendC
        // MrgSort merge below.
        LocalTensor<float> localSortUb(TPosition::VECCALC,
                                       (uint32_t)reinterpret_cast<uint64_t>(localSort), 2 * topK);
        Merge2(topkBufF32[1 - current], topkBufF32[current], localSortUb, 1, 2048);
    }

    __aicore__ inline void initTopk()
    {
        uint64_t even = 0x5555555555555555;
        uint64_t odd = 0xAAAAAAAAAAAAAAAA;
        float min = -std::numeric_limits<float>::infinity();

        // Interleave (value, index) pairs over even/odd lanes: value lanes get
        // -inf, index lanes 0 (Level-0 mask[] Duplicate).
        uint64_t evenMask[2] = {even, even};
        Duplicate(topkBufF32[0], min, evenMask, (uint8_t)(topK * 2 / 64), 1, 8);
        PipeBarrier<PIPE_V>();

        uint64_t oddMask[2] = {odd, odd};
        Duplicate(topkBufF32[0], 0.0f, oddMask, (uint8_t)(topK * 2 / 64), 1, 8);
        PipeBarrier<PIPE_V>();
        // Level-0 Duplicate leaves the programmed lane mask in the register;
        // restore the full mask for the retained raw primitives below (same
        // rationale as Run's global init).
        set_vector_mask((uint64_t)-1, (uint64_t)-1);

        DumpBuffer(topkBuf[0], "topkBuf[0]", 2048, 2, 0, false);
        DumpBuffer(topkBuf[0], "topkBuf[0]", 2048, 2, 1, true);
    }

    __aicore__ inline void FillOutScores(int offset, int current)
    {
        DumpBuffer((__ubuf__ uint32_t *)topkBuf[current], "Result", 10, 2, 1, true);

        // GatherMask pattern 2 (odd lanes) extracts the index payload from the
        // interleaved (value, index) pairs. The mask is the per-repeat element
        // budget — the full 64-lane window under the pinned full mask. The
        // dav_c220 impl switches to count-mask mode and programs
        // set_vector_mask(0, mask) around vreducev2, leaving the (0, mask)
        // residue in the register (SetMaskNorm only switches back to normal
        // mode), so the full-mask restore below is mandatory.
        uint64_t rsvdCnt = 0;
        // src0 (topkBuf) lives in the low region of the capped layout — the
        // pattern-form dummy src1 (src0 + 4096B) stays inside UB (UB_GATHERMASK_GUARD).
        GatherMask(topkBufU32[1 - current], topkBufU32[current], (uint8_t)2, true,
                   VECTOR_MAX_NUM_OF_FP32, GatherMaskParams(1, (uint16_t)(topK / 32), 8, 0),
                   rsvdCnt);
        set_vector_mask((uint64_t)-1, (uint64_t)-1);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopyPad(outIndicesGm[offset * topK], topkBufU32[1 - current],
                    DataCopyExtParams(1, (uint32_t)(topK * sizeof(uint32_t)), 0, 0, 0));
    }

private:
    uint32_t nBatches;
    uint32_t topK;
    uint32_t maxSeqLen;

    GlobalTensor<Dtype> scoresGm;
    GlobalTensor<uint32_t> indicesGm;
    GlobalTensor<uint32_t> outIndicesGm;
    GlobalTensor<uint32_t> queryLensGm;
    GlobalTensor<uint32_t> cachedLensGm;

    // Raw __ubuf__ address-book slots kept for the retained raw-pointer surfaces:
    // DumpBuffer debugging and the kernel_macro.h MrgSort helper.
    __ubuf__ uint32_t *indicesIn;
    __ubuf__ float *topkBuf[2];
    __ubuf__ float *scratch[2];
    __ubuf__ Dtype *scoresInTmp;

    // Same-address LocalTensor views (AscendC call surface). scoresInF32 is the
    // fp32 view (Sort32 src); scoresDtypeUb is the dtype staging view (fp32:
    // aliases scoresIn; bf16: the scoresInTmp slot); topkBufF32/topkBufU32 are
    // the float/uint32 dual views of the interleaved value+index buffers.
    LocalTensor<float> scoresInF32;
    LocalTensor<Dtype> scoresDtypeUb;
    LocalTensor<uint32_t> indicesInUb;
    LocalTensor<uint32_t> queryLensInUb;
    LocalTensor<uint32_t> cachedLensInUb;
    LocalTensor<float> topkBufF32[2];
    LocalTensor<uint32_t> topkBufU32[2];
    LocalTensor<float> scratchUb[2];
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
