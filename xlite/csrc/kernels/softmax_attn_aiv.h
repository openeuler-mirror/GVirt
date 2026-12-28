/*
 * Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
 */
#ifndef _XLITE_SOFTMAX_ATTN_AIV_H_
#define _XLITE_SOFTMAX_ATTN_AIV_H_

#include "kernel_operator.h"
#include "kernel_macro.h"
#include "kernel_param.h"

// #define XLITE_KERNEL_DEBUG
#include "debug.h"

using namespace AscendC;

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)

// kernel_param.h hardcodes VECTOR_MAX_REPEAT - 1 (no include cycle allowed);
// pin the two so the shared long-path capacity bound cannot drift.
static_assert(SOFTMAX_LONG_SUB_CONTEXT_SIZE ==
                  (VECTOR_MAX_REPEAT - 1) * (VECTOR_MAX_BYTESIZE / sizeof(float)),
              "kernel_param.h SOFTMAX_LONG_SUB_CONTEXT_SIZE must mirror VECTOR_MAX_REPEAT");
// The clamped sink bound must itself fit this arch's UB at its own sub-block count
// (256B units: in/out/calc + calcDst + (S+1)*2 max/sum + 1 sink), mirroring the off
// computation in RunAivSoftmaxLong — the host guard never admits a row the device rejects.
static_assert(8 * SOFTMAX_LONG_SUB_CONTEXT_SIZE / VECTOR_MAX_BYTESIZE +
                      (SOFTMAX_LONG_SINK_MAX_SUB_BLOCK_NUM <= 65
                           ? (VECTOR_MAX_REPEAT - 1) / 2
                           : DIV_ROUND_UP(VECTOR_MAX_REPEAT - 1,
                                          VECTOR_MAX_BYTESIZE / sizeof(float))) +
                      (SOFTMAX_LONG_SINK_MAX_SUB_BLOCK_NUM + 1) * 2 + 1 <=
                  UB_SIZE / VECTOR_MAX_BYTESIZE,
              "SOFTMAX_LONG_SINK_MAX_SUB_BLOCK_NUM must fit UB with the sink slot");
// UB budget for RunAivSoftmaxPingPong at the worst-case feature mix (saveMaxSum /
// topK / attnSink all on); each assert mirrors the UB allocation sequence exactly:
//   in[2] + out[2]  4 x ROUND_UP(len * sizeof(Dtype), VECTOR_MAX_BYTESIZE)
//   cal (fp32)      ROUND_UP(len * sizeof(float), VECTOR_MAX_BYTESIZE)
//   temp            (DIV_ROUND_UP(len * sizeof(float), VECTOR_MAX_BYTESIZE) / 2) *
//   VECTOR_MAX_BYTESIZE fixed slots x10 maxOut[2] + sumOut[2] + cmp0 (2) + cmp1 + cmpFp320/1 + sink
//   indices[2] + currIndices  3 x ROUND_UP(topK * sizeof(int32_t), VECTOR_MAX_BYTESIZE)
//   inTopK          ROUND_UP((topK + swaSegWidth) * sizeof(Dtype), VECTOR_MAX_BYTESIZE)
//   indicesFp32 / topkMask[2] topK-sized fp32 / 2 x topK/8 bitmaps, 256B-rounded
// len = MAX(outN, topK + swaSegWidth), and both terms can dominate: no-SWA paths are
// host-checked against MAX_SOFTMAX_PINGPONG_LEN (swaSegWidth = 0; the standalone softmax
// op is caller-routed and, with topK=0 and saveMaxSum off, affords wider rows than this
// all-features bound); SWA paths' outN = swaSegWidth + compress width, enforced by
// XliteOpFlashCXA / the Python cxa layer. Both scenarios assert at
// len = MAX_SOFTMAX_PINGPONG_LEN; they differ only in inTopK (topK vs
// topK + MAX_SWA_SEG_WIDTH).
static_assert(MAX_TOPK_NUM + MAX_SWA_SEG_WIDTH <= MAX_SOFTMAX_PINGPONG_LEN,
              "len = MAX(outN, topK + swaSegWidth): keep the topK+SWA term within the row bound");
static_assert(ROUND_UP(MAX_SOFTMAX_PINGPONG_LEN * sizeof(bfloat16_t), VECTOR_MAX_BYTESIZE) * 4 +
                      ROUND_UP(MAX_SOFTMAX_PINGPONG_LEN * sizeof(float), VECTOR_MAX_BYTESIZE) +
                      (DIV_ROUND_UP(MAX_SOFTMAX_PINGPONG_LEN * sizeof(float), VECTOR_MAX_BYTESIZE) /
                       2) *
                          VECTOR_MAX_BYTESIZE +
                      VECTOR_MAX_BYTESIZE * 10 +
                      ROUND_UP(MAX_TOPK_NUM * sizeof(int32_t), VECTOR_MAX_BYTESIZE) * 3 +
                      ROUND_UP(MAX_TOPK_NUM * sizeof(bfloat16_t), VECTOR_MAX_BYTESIZE) +
                      ROUND_UP(MAX_TOPK_NUM * sizeof(float), VECTOR_MAX_BYTESIZE) +
                      ROUND_UP(MAX_TOPK_NUM / 8, VECTOR_MAX_BYTESIZE) * 2 <=
                  UB_SIZE,
              "MAX_SOFTMAX_PINGPONG_LEN or MAX_TOPK_NUM too large (calc in bfloat16_t)");
static_assert(ROUND_UP(MAX_SOFTMAX_PINGPONG_LEN * sizeof(float16_t), VECTOR_MAX_BYTESIZE) * 4 +
                      ROUND_UP(MAX_SOFTMAX_PINGPONG_LEN * sizeof(float), VECTOR_MAX_BYTESIZE) +
                      (DIV_ROUND_UP(MAX_SOFTMAX_PINGPONG_LEN * sizeof(float), VECTOR_MAX_BYTESIZE) /
                       2) *
                          VECTOR_MAX_BYTESIZE +
                      VECTOR_MAX_BYTESIZE * 10 +
                      ROUND_UP(MAX_TOPK_NUM * sizeof(int32_t), VECTOR_MAX_BYTESIZE) * 3 +
                      ROUND_UP(MAX_TOPK_NUM * sizeof(float16_t), VECTOR_MAX_BYTESIZE) +
                      ROUND_UP(MAX_TOPK_NUM * sizeof(float), VECTOR_MAX_BYTESIZE) +
                      ROUND_UP(MAX_TOPK_NUM / 8, VECTOR_MAX_BYTESIZE) * 2 <=
                  UB_SIZE,
              "MAX_SOFTMAX_PINGPONG_LEN or MAX_TOPK_NUM too large (calc in float16_t)");
static_assert(
    ROUND_UP(MAX_SOFTMAX_PINGPONG_LEN * sizeof(bfloat16_t), VECTOR_MAX_BYTESIZE) * 4 +
            ROUND_UP(MAX_SOFTMAX_PINGPONG_LEN * sizeof(float), VECTOR_MAX_BYTESIZE) +
            (DIV_ROUND_UP(MAX_SOFTMAX_PINGPONG_LEN * sizeof(float), VECTOR_MAX_BYTESIZE) / 2) *
                VECTOR_MAX_BYTESIZE +
            VECTOR_MAX_BYTESIZE * 10 +
            ROUND_UP(MAX_TOPK_NUM * sizeof(int32_t), VECTOR_MAX_BYTESIZE) * 3 +
            ROUND_UP((MAX_TOPK_NUM + MAX_SWA_SEG_WIDTH) * sizeof(bfloat16_t), VECTOR_MAX_BYTESIZE) +
            ROUND_UP(MAX_TOPK_NUM * sizeof(float), VECTOR_MAX_BYTESIZE) +
            ROUND_UP(MAX_TOPK_NUM / 8, VECTOR_MAX_BYTESIZE) * 2 <=
        UB_SIZE,
    "MAX_TOPK_NUM or MAX_SWA_SEG_WIDTH too large (calc in bfloat16_t)");
static_assert(
    ROUND_UP(MAX_SOFTMAX_PINGPONG_LEN * sizeof(float16_t), VECTOR_MAX_BYTESIZE) * 4 +
            ROUND_UP(MAX_SOFTMAX_PINGPONG_LEN * sizeof(float), VECTOR_MAX_BYTESIZE) +
            (DIV_ROUND_UP(MAX_SOFTMAX_PINGPONG_LEN * sizeof(float), VECTOR_MAX_BYTESIZE) / 2) *
                VECTOR_MAX_BYTESIZE +
            VECTOR_MAX_BYTESIZE * 10 +
            ROUND_UP(MAX_TOPK_NUM * sizeof(int32_t), VECTOR_MAX_BYTESIZE) * 3 +
            ROUND_UP((MAX_TOPK_NUM + MAX_SWA_SEG_WIDTH) * sizeof(float16_t), VECTOR_MAX_BYTESIZE) +
            ROUND_UP(MAX_TOPK_NUM * sizeof(float), VECTOR_MAX_BYTESIZE) +
            ROUND_UP(MAX_TOPK_NUM / 8, VECTOR_MAX_BYTESIZE) * 2 <=
        UB_SIZE,
    "MAX_TOPK_NUM or MAX_SWA_SEG_WIDTH too large (calc in float16_t)");
// The raw __ubuf__ windows below stay alive where the sub-32B-aligned scalar block
// in the topK scatter loop still consumes them; plan-bound views are built once via
// UbView, ping-pong windows re-viewed at each use site.
template <typename Dtype>
inline __aicore__ void RunAivSoftmaxPingPong(
    __gm__ Dtype *buf, uint32_t m, uint32_t n, int calcLen, uint32_t outN = 0, bool seqHead = true,
    uint32_t maskOff = 0, uint32_t maskStride = 1, __gm__ float *maxBuf = nullptr,
    __gm__ float *sumBuf = nullptr, bool hasScale = false, float scale = 1.0f,
    uint32_t kvOffset = 0, uint32_t topK = 0, __gm__ int32_t *topkIndices = nullptr,
    uint32_t winSize = 0, uint32_t winCalcLen = 0, uint32_t compressRatio = 1,
    __gm__ float *attnSink = nullptr, uint32_t swaSegWidth = 0)
{
    // Softmax mask value: the most negative fp32 value (≈ -inf). Used to fill invalid/missed
    float min = -3.4028235e+38;
    Dtype minDtype = -3.4028235e+38;
    if (outN == 0 || outN > n) {
        outN = n;
    }
    int len = MAX(outN, topK + swaSegWidth);

    bool saveMaxSum = (maxBuf != nullptr && sumBuf != nullptr);

    SetAtomicNone();
    // Conservative mask-mode init: the Level-0 masked calls below only write the
    // mask value, and the tree reductions read the mask register at mode norm.
    set_mask_norm();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);

    uint64_t off = 0;
    __ubuf__ Dtype *in1 = reinterpret_cast<__ubuf__ Dtype *>((uintptr_t)off);
    off += ROUND_UP(len * sizeof(Dtype), VECTOR_MAX_BYTESIZE);
    __ubuf__ Dtype *in2 = reinterpret_cast<__ubuf__ Dtype *>((uintptr_t)off);
    off += ROUND_UP(len * sizeof(Dtype), VECTOR_MAX_BYTESIZE);
    __ubuf__ Dtype *in[PINGPONG_BUF_NUM] = {in1, in2};
    __ubuf__ Dtype *out1 = reinterpret_cast<__ubuf__ Dtype *>((uintptr_t)off);
    off += ROUND_UP(len * sizeof(Dtype), VECTOR_MAX_BYTESIZE);
    __ubuf__ Dtype *out2 = reinterpret_cast<__ubuf__ Dtype *>((uintptr_t)off);
    off += ROUND_UP(len * sizeof(Dtype), VECTOR_MAX_BYTESIZE);
    __ubuf__ Dtype *out[PINGPONG_BUF_NUM] = {out1, out2};
    __ubuf__ float *cal = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
    off += ROUND_UP(len * sizeof(float), VECTOR_MAX_BYTESIZE);
    __ubuf__ float *temp = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
    off += (DIV_ROUND_UP(len * sizeof(float), VECTOR_MAX_BYTESIZE) / 2) * VECTOR_MAX_BYTESIZE;
    __ubuf__ float *maxOut0 = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
    off += saveMaxSum ? VECTOR_MAX_BYTESIZE : 0;
    __ubuf__ float *maxOut1 = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
    off += saveMaxSum ? VECTOR_MAX_BYTESIZE : 0;
    __ubuf__ float *maxOut[PINGPONG_BUF_NUM] = {maxOut0, maxOut1};
    __ubuf__ float *sumOut0 = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
    off += saveMaxSum ? VECTOR_MAX_BYTESIZE : 0;
    __ubuf__ float *sumOut1 = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
    off += saveMaxSum ? VECTOR_MAX_BYTESIZE : 0;
    __ubuf__ float *sumOut[PINGPONG_BUF_NUM] = {sumOut0, sumOut1};
    __ubuf__ int32_t *indices0 = reinterpret_cast<__ubuf__ int32_t *>((uintptr_t)off);
    off += topK != 0 ? ROUND_UP(topK * sizeof(int32_t), VECTOR_MAX_BYTESIZE) : 0;
    __ubuf__ int32_t *indices1 = reinterpret_cast<__ubuf__ int32_t *>((uintptr_t)off);
    off += topK != 0 ? ROUND_UP(topK * sizeof(int32_t), VECTOR_MAX_BYTESIZE) : 0;
    __ubuf__ int32_t *indices[PINGPONG_BUF_NUM] = {indices0, indices1};
    __ubuf__ Dtype *inTopK = reinterpret_cast<__ubuf__ Dtype *>((uintptr_t)off);
    off += topK != 0 ? ROUND_UP((topK + swaSegWidth) * sizeof(Dtype), VECTOR_MAX_BYTESIZE) : 0;
    __ubuf__ float *indicesFp32 = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
    off += topK != 0 ? ROUND_UP(topK * sizeof(float), VECTOR_MAX_BYTESIZE) : 0;
    __ubuf__ int32_t *cmp0 = reinterpret_cast<__ubuf__ int32_t *>((uintptr_t)off);
    off += topK != 0 ? VECTOR_MAX_BYTESIZE * 2 : 0;
    __ubuf__ int32_t *cmp1 = reinterpret_cast<__ubuf__ int32_t *>((uintptr_t)off);
    off += topK != 0 ? VECTOR_MAX_BYTESIZE : 0;
    __ubuf__ float *cmpFp320 = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
    off += topK != 0 ? VECTOR_MAX_BYTESIZE : 0;
    __ubuf__ float *cmpFp321 = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
    off += topK != 0 ? VECTOR_MAX_BYTESIZE : 0;
    __ubuf__ uint8_t *topkMask0 = reinterpret_cast<__ubuf__ uint8_t *>((uintptr_t)off);
    // Mask sizing: vand works in SOFTMAX_MASK_CHUNK-slot (256B) repeats; round topK
    // up to that granularity so a kpool-widened topK (e.g. 2176) cannot overflow
    // the 256B a plain topK/8 would give.
    off += topK != 0 ? ROUND_UP(topK, SOFTMAX_MASK_CHUNK) / 8 : 0;
    __ubuf__ uint8_t *topkMask1 = reinterpret_cast<__ubuf__ uint8_t *>((uintptr_t)off);
    off += topK != 0 ? ROUND_UP(topK, SOFTMAX_MASK_CHUNK) / 8 : 0;
    __ubuf__ int32_t *currIndices = reinterpret_cast<__ubuf__ int32_t *>((uintptr_t)off);
    off += topK != 0 ? ROUND_UP(topK * sizeof(int32_t), VECTOR_MAX_BYTESIZE) : 0;
    __ubuf__ float *sink = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
    off += attnSink != nullptr ? VECTOR_MAX_BYTESIZE : 0;

    constexpr int calPad = VECTOR_MAX_BYTESIZE / sizeof(float);
    constexpr int pad = VECTOR_MAX_BYTESIZE / sizeof(Dtype);
    constexpr int indicesPad = VECTOR_MAX_BYTESIZE / sizeof(int32_t);
    int indicesRepeat = DIV_ROUND_UP(topK, indicesPad);
    int topKCalRepeat = DIV_ROUND_UP(topK, calPad);
    int topKVandRepeat = DIV_ROUND_UP(topK, SOFTMAX_MASK_CHUNK);
    int topKLoopCnt = DIV_ROUND_UP(topK, 128);
    int firstHitBlock = -1;
    int lastHitBlock = -1;
    int curr = 0;

    // Same-address views over the UB plan (multi-dtype windows follow the cast/gather/
    // and lane layouts). The ping-pong windows stay raw pointer arrays re-viewed at each
    // use site: a LocalTensor in a runtime-indexed array turns its position into a
    // runtime load, keeping the DataCopy/GetValue position dispatch alive and arming
    // --cce-auto-sync around every indexed call.
    const uint32_t dtypeCap =
        (uint32_t)(ROUND_UP(len * sizeof(Dtype), VECTOR_MAX_BYTESIZE) / sizeof(Dtype));
    const uint32_t calCap =
        (uint32_t)(ROUND_UP(len * sizeof(float), VECTOR_MAX_BYTESIZE) / sizeof(float));
    const uint32_t tempCap =
        (uint32_t)((DIV_ROUND_UP(len * sizeof(float), VECTOR_MAX_BYTESIZE) / 2) *
                   VECTOR_MAX_BYTESIZE / sizeof(float));
    const uint32_t indicesCap =
        topK != 0
            ? (uint32_t)(ROUND_UP(topK * sizeof(int32_t), VECTOR_MAX_BYTESIZE) / sizeof(int32_t))
            : 0;
    const uint32_t inTopKCap =
        topK != 0 ? (uint32_t)(ROUND_UP((topK + swaSegWidth) * sizeof(Dtype), VECTOR_MAX_BYTESIZE) /
                               sizeof(Dtype))
                  : 0;
    const uint32_t maskCapBytes =
        topK != 0 ? (uint32_t)(ROUND_UP(topK, SOFTMAX_MASK_CHUNK) / 8) : 0;
    // Full-window bit mask for Level-0 broadcasts ({lo, hi}); the mask
    // parameter is non-const for these APIs.
    uint64_t maskFull[2] = {(uint64_t)-1, (uint64_t)-1};

    LocalTensor<float> calLt = UbView<float>(cal, calCap);
    LocalTensor<float> tempLt = UbView<float>(temp, tempCap);
    LocalTensor<uint32_t> tempU32 =
        UbView<uint32_t>(reinterpret_cast<__ubuf__ uint32_t *>(temp), tempCap);
    LocalTensor<Dtype> inTopKLt = UbView<Dtype>(inTopK, inTopKCap);
    LocalTensor<uint16_t> inTopKU16 =
        UbView<uint16_t>(reinterpret_cast<__ubuf__ uint16_t *>(inTopK), inTopKCap);
    LocalTensor<float> indicesFp32Lt = UbView<float>(indicesFp32, indicesCap);
    LocalTensor<int32_t> cmp0Lt = UbView<int32_t>(cmp0, 2 * VECTOR_MAX_NUM_OF_FP32);
    LocalTensor<int32_t> cmp1Lt = UbView<int32_t>(cmp1, 2 * VECTOR_MAX_NUM_OF_FP32);
    LocalTensor<float> cmpFp320Lt = UbView<float>(cmpFp320, VECTOR_MAX_NUM_OF_FP32);
    LocalTensor<float> cmpFp321Lt = UbView<float>(cmpFp321, VECTOR_MAX_NUM_OF_FP32);
    LocalTensor<uint8_t> topkMask0Lt = UbView<uint8_t>(topkMask0, maskCapBytes);
    LocalTensor<uint8_t> topkMask1Lt = UbView<uint8_t>(topkMask1, maskCapBytes);
    LocalTensor<int16_t> topkMask0U16 =
        UbView<int16_t>(reinterpret_cast<__ubuf__ int16_t *>(topkMask0), maskCapBytes / 2);
    LocalTensor<int16_t> topkMask1U16 =
        UbView<int16_t>(reinterpret_cast<__ubuf__ int16_t *>(topkMask1), maskCapBytes / 2);
    LocalTensor<uint64_t> topkMask0U64 =
        UbView<uint64_t>(reinterpret_cast<__ubuf__ uint64_t *>(topkMask0), maskCapBytes / 8);
    LocalTensor<int32_t> currIndicesLt = UbView<int32_t>(currIndices, indicesCap);
    LocalTensor<float> sinkLt = UbView<float>(sink, VECTOR_MAX_NUM_OF_FP32);

    // The optional GM pointer parameters may be null (nullptr) and are
    // dereferenced only under their enabling flags (maxBuf/sumBuf under
    // saveMaxSum, topkIndices under topK, attnSink under its null check).

    if (topK > 0) {
        Duplicate<int32_t, false>(cmp0Lt, static_cast<int32_t>(kvOffset / compressRatio),
                                  (uint64_t)-1, (uint8_t)1, (uint16_t)1, (uint8_t)8);
        PipeBarrier<PIPE_V>();
        Cast<float, int32_t, false>(cmpFp320Lt, cmp0Lt, RoundMode::CAST_NONE, (uint64_t)-1,
                                    (uint8_t)1, UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
    }

    SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
    for (int idx = 0; idx < m; ++idx) {
        uint32_t seqIdx = seqHead ? (idx + maskOff) / maskStride : (idx + maskOff) % maskStride;
        uint32_t headIdx = seqHead ? (idx + maskOff) % maskStride : (idx + maskOff) / maskStride;
        int actualCalcLen = calcLen + seqIdx;
        int causalLen =
            actualCalcLen / (int)compressRatio;  // causal mask start position for this row
        // fold to compress-token units; must run for non-SWA tiles too (flash kvIdx>0 tiles
        // carry a compress segment whose causal len is in compressed, not absolute, tokens).
        if (swaSegWidth > 0 || compressRatio > 1) {
            actualCalcLen = swaSegWidth + causalLen;
        }
        if (actualCalcLen <= 0) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID2 + curr);
            // Count form's DIV_ROUND_UP(outN, pad) full repeats as Level-0: reads the
            // entry-pinned full mask instead of re-emitting the count-mask dance per
            // call.
            Duplicate<Dtype, false>(UbView<Dtype>(out[curr], dtypeCap), Dtype(0), (uint64_t)-1,
                                    (uint8_t)DIV_ROUND_UP(outN, pad), (uint16_t)1, (uint8_t)8);
            // no max/sum written: Update folds identically and skips this row too.
            PipeBarrier<PIPE_V>();

            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            CopyUbufToGmAligned(GmView(buf + (uint64_t)idx * n), UbView<Dtype>(out[curr], dtypeCap),
                                outN * sizeof(Dtype));
            SetFlag<HardEvent::MTE3_V>(EVENT_ID2 + curr);
        } else {
            if (actualCalcLen > outN) {
                actualCalcLen = outN;
            }
            if (causalLen > outN - swaSegWidth) {
                causalLen = outN - swaSegWidth;
            }

            WaitFlag<HardEvent::V_MTE2>(EVENT_ID2 + curr);
            CopyGmToUbufAligned(UbView<Dtype>(in[curr], dtypeCap), GmView(buf + (uint64_t)idx * n),
                                actualCalcLen * sizeof(Dtype));

            int origActualCalcLen = actualCalcLen;
            // Per-64-slot hit masks, cached during the vgather scan and reused by the
            // scatter loop, reading scalars instead of slow UB loads. Each topLoop covers
            // 128 slots = 2 x uint64; topK <= MAX_TOPK_RUN_NUM bounds the array.
            constexpr int kMaxMaskEntries = 2 * DIV_ROUND_UP(MAX_TOPK_RUN_NUM, 128);
            uint64_t maskCache[kMaxMaskEntries];
            if (topK > 0) {
                CopyGmToUbufAligned(UbView<int32_t>(indices[curr], indicesCap),
                                    GmView(topkIndices + (uint64_t)seqIdx * topK),
                                    topK * sizeof(int32_t));
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

                // Level-0 isSetMask=false forms: the count forms would
                // re-emit set_mask_count + a dynamic set_vector_mask plus a
                // full-mask restore per call; these read the caller's mask env.
                Duplicate<int32_t, false>(
                    cmp1Lt, static_cast<int32_t>(kvOffset / compressRatio + causalLen),
                    (uint64_t)-1, (uint8_t)1, (uint16_t)1, (uint8_t)8);
                Duplicate<Dtype, false>(inTopKLt, minDtype, (uint64_t)-1,
                                        (uint8_t)DIV_ROUND_UP(swaSegWidth + topK, pad), (uint16_t)1,
                                        (uint8_t)8);
                PipeBarrier<PIPE_V>();
                Cast<float, int32_t, false>(cmpFp321Lt, cmp1Lt, RoundMode::CAST_NONE, (uint64_t)-1,
                                            (uint8_t)1, UnaryRepeatParams(1, 1, 8, 8));
                SetFlag<HardEvent::V_S>(EVENT_ID0);

                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                Cast<float, int32_t, false>(
                    indicesFp32Lt, UbView<int32_t>(indices[curr], indicesCap), RoundMode::CAST_NONE,
                    (uint64_t)-1, (uint8_t)indicesRepeat, UnaryRepeatParams(1, 1, 8, 8));
                // cmp0 repeat-broadcast (src1RepStride=0); isSetMask=false reads
                // the caller's mask env instead of re-emitting maskFull.
                Sub<int32_t, false>(currIndicesLt, UbView<int32_t>(indices[curr], indicesCap),
                                    cmp0Lt, maskFull, (uint8_t)indicesRepeat,
                                    BinaryRepeatParams(1, 1, 1, 8, 8, 0));
                PipeBarrier<PIPE_V>();
                Muls<int32_t, false>(UbView<int32_t>(indices[curr], indicesCap), currIndicesLt,
                                     (int32_t)2, (uint64_t)-1, (uint8_t)indicesRepeat,
                                     UnaryRepeatParams(1, 1, 8, 8));

                WaitFlag<HardEvent::V_S>(EVENT_ID0);
                // Raw UB derefs: GetValue's __inout_pipe__(S) adds implicit per-read pipe
                // handling. The V_S pair (SetFlag after the Cast, WaitFlag here) orders
                // both scalars' Cast results; the S_V pair below acks the reads before
                // the next tile rewrites cmpFp321.
                float minIdx = *(reinterpret_cast<__ubuf__ float *>(cmpFp320Lt.GetPhyAddr()));
                float maxIdx = *(reinterpret_cast<__ubuf__ float *>(cmpFp321Lt.GetPhyAddr()));
                SetFlag<HardEvent::S_V>(EVENT_ID0);
                WaitFlag<HardEvent::S_V>(EVENT_ID0);
                // CompareScalar lowers to the same vcmpvs; the mask parameter is
                // ignored in both Level-0 forms, and the explicit false keeps the
                // whole block in the caller's mask env (entry-pinned norm/full).
                CompareScalar<float, uint8_t, false>(
                    topkMask0Lt, indicesFp32Lt, minIdx, CMPMODE::GE, (uint64_t)-1,
                    (uint8_t)topKCalRepeat, UnaryRepeatParams(0, 1, 0, 8));
                CompareScalar<float, uint8_t, false>(
                    topkMask1Lt, indicesFp32Lt, maxIdx, CMPMODE::LT, (uint64_t)-1,
                    (uint8_t)topKCalRepeat, UnaryRepeatParams(0, 1, 0, 8));
                PipeBarrier<PIPE_V>();
                // short-lane vand, Level-0 over topKVandRepeat repeats
                // (topKVandRepeat x 128 shorts): same 256B slot envelope the
                // Level-2 count kept, reading the caller's mask env.
                And<int16_t, false>(topkMask0U16, topkMask0U16, topkMask1U16, (uint64_t)-1,
                                    (uint8_t)topKVandRepeat, BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                WaitFlag<HardEvent::V_S>(EVENT_ID0);

                bool needCalc = false;
                firstHitBlock = -1;
                lastHitBlock = -1;
                if (swaSegWidth > 0) {
                    DataCopy(inTopKLt, UbView<Dtype>(in[curr], dtypeCap),
                             DataCopyParams(
                                 1, (uint16_t)DIV_ROUND_UP(swaSegWidth * sizeof(Dtype), BLOCK_SIZE),
                                 1, 1));
                    PipeBarrier<PIPE_V>();
                }
                for (int topLoop = 0; topLoop < topKLoopCnt; topLoop++) {
                    // Raw UB derefs: GetValue's __inout_pipe__(S) adds implicit per-read
                    // pipe handling; the V_S pair above the loop orders the mask results
                    // (topkMask0 is not rewritten inside the loop).
                    uint64_t mask0 =
                        *(__ubuf__ uint64_t *)topkMask0U64.GetPhyAddr((uint32_t)(topLoop * 2));
                    uint64_t mask1 =
                        *(__ubuf__ uint64_t *)topkMask0U64.GetPhyAddr((uint32_t)(topLoop * 2 + 1));
                    // topK here is the aligned topk stride (host contract), so every
                    // 128-slot topLoop is full. kpool row padding inside the last block
                    // is -1 in GM, which fails both vcmpvs comparisons and yields a zero mask.
                    maskCache[topLoop * 2] = mask0;
                    maskCache[topLoop * 2 + 1] = mask1;
                    if (mask0 != 0 || mask1 != 0) {
                        // Gather Level-0: mask[] = {mask0, mask1}; the src view sits on
                        // the gather base (in[curr] + swaSegWidth) and dst/index advance
                        // by the same 16/32-bit lane offsets.
                        uint64_t gatherMaskArr[2] = {mask0, mask1};
                        Gather(
                            inTopKU16[swaSegWidth + topLoop * 128],
                            UbView<uint16_t>(reinterpret_cast<__ubuf__ uint16_t *>(in[curr]),
                                             dtypeCap)[swaSegWidth],
                            UbView<uint32_t>(reinterpret_cast<__ubuf__ uint32_t *>(indices[curr]),
                                             indicesCap)[topLoop * 128],
                            0, gatherMaskArr, (uint8_t)1, (uint16_t)0);
                        needCalc = true;
                        if (firstHitBlock < 0) {
                            firstHitBlock = topLoop;
                        }
                        lastHitBlock = topLoop;
                    }
                }
                // Restore the full norm-mode window: the gather loop above programmed
                // partial windows; every consumer below (Level-0 false dups, CCE reduce
                // helpers) reads the mask register.
                set_vector_mask((uint64_t)-1, (uint64_t)-1);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE2>(EVENT_ID2 + curr);

                if (!needCalc && swaSegWidth == 0) {
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID2 + curr);
                    Duplicate<Dtype, false>(UbView<Dtype>(out[curr], dtypeCap), Dtype(0),
                                            (uint64_t)-1, (uint8_t)DIV_ROUND_UP(outN, pad),
                                            (uint16_t)1, (uint8_t)8);
                    if (saveMaxSum) {
                        Duplicate<float, false>(UbView<float>(maxOut[curr], VECTOR_MAX_NUM_OF_FP32),
                                                min, (uint64_t)-1, (uint8_t)1, (uint16_t)1,
                                                (uint8_t)8);
                        Duplicate<float, false>(UbView<float>(sumOut[curr], VECTOR_MAX_NUM_OF_FP32),
                                                float(0), (uint64_t)-1, (uint8_t)1, (uint16_t)1,
                                                (uint8_t)8);
                    }
                    PipeBarrier<PIPE_V>();

                    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    CopyUbufToGmAligned(GmView(buf + (uint64_t)idx * n),
                                        UbView<Dtype>(out[curr], dtypeCap), outN * sizeof(Dtype));
                    if (saveMaxSum) {
                        CopyUbufToGmAligned(GmView(maxBuf + idx),
                                            UbView<float>(maxOut[curr], VECTOR_MAX_NUM_OF_FP32),
                                            sizeof(float));
                        CopyUbufToGmAligned(GmView(sumBuf + idx),
                                            UbView<float>(sumOut[curr], VECTOR_MAX_NUM_OF_FP32),
                                            sizeof(float));
                    }
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID2 + curr);
                    curr = 1 - curr;
                    continue;
                }
                actualCalcLen = swaSegWidth + topK;
            } else {
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            }
            int repeat = DIV_ROUND_UP(actualCalcLen, calPad);

            // softmaxOut/softmaxIn stay raw pointers: the scalar scatter block reads
            // 16-bit pairs at (swaSegWidth + k) offsets, not expressible as wider-dtype
            // views for odd swaSegWidth; the Convert faces re-view the window per use.
            __ubuf__ Dtype *softmaxOut = (topK > 0) ? inTopK : out[curr];
            __ubuf__ Dtype *softmaxIn = (topK > 0) ? inTopK : in[curr];
            const uint32_t softmaxCap = topK > 0 ? inTopKCap : dtypeCap;

            ConvertInput(calLt, UbView<Dtype>(softmaxIn, softmaxCap), (uint16_t)repeat);
            PipeBarrier<PIPE_V>();
            if (topK == 0) {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID2 + curr);
            }

            if (swaSegWidth > 0 && winSize > 0) {
                int actualWinLen = (int)winCalcLen + (int)seqIdx;
                if (actualWinLen > (int)swaSegWidth) {
                    actualWinLen = swaSegWidth;
                }
                if (actualWinLen < (int)swaSegWidth) {
                    // right mask: pad [actualWinLen, swaSegWidth) with min (dst at the
                    // repeat-aligned base, lanes via the Level-0 bit mask). The full-mask
                    // restore after each dup is required (CCE reduce helpers read it).
                    int wstart = actualWinLen / calPad;
                    int wend = DIV_ROUND_UP(swaSegWidth, calPad);
                    int wtail = swaSegWidth % calPad;
                    if (wstart == wend - 1) {
                        int lo = actualWinLen % calPad;
                        int hi = wtail != 0 ? wtail : calPad;
                        // SetMaskRange(lo, hi)
                        uint64_t hiMask = hi == 64 ? ~(uint64_t)0 : (((uint64_t)1 << hi) - 1);
                        uint64_t rangeMaskArr[2] = {hiMask ^ (((uint64_t)1 << lo) - 1), 0};
                        Duplicate(calLt[wstart * calPad], min, rangeMaskArr, (uint8_t)1,
                                  (uint16_t)1, (uint8_t)8);
                        set_vector_mask((uint64_t)-1, (uint64_t)-1);
                        PipeBarrier<PIPE_V>();
                    } else {
                        for (int w = wstart; w < wend; w++) {
                            if (w == wstart) {
                                // SetMaskFromHighBit(calPad, calPad - actualWinLen % calPad)
                                int fillLen = calPad - actualWinLen % calPad;
                                uint64_t fillMaskArr[2] = {
                                    ~(((uint64_t)1 << (64 - fillLen % 64)) - 1), 0};
                                Duplicate(calLt[w * calPad], min, fillMaskArr, (uint8_t)1,
                                          (uint16_t)1, (uint8_t)8);
                                set_vector_mask((uint64_t)-1, (uint64_t)-1);
                            } else if (wtail != 0 && w == wend - 1) {
                                // SetMask(wtail)
                                uint64_t tailMaskArr[2] = {((uint64_t)1 << wtail) - 1, 0};
                                Duplicate(calLt[w * calPad], min, tailMaskArr, (uint8_t)1,
                                          (uint16_t)1, (uint8_t)8);
                                set_vector_mask((uint64_t)-1, (uint64_t)-1);
                            } else {
                                // full middle window: count == one 64-lane repeat
                                Duplicate<float, false>(calLt[w * calPad], min, (uint64_t)-1,
                                                        (uint8_t)1, (uint16_t)1, (uint8_t)8);
                            }
                        }
                        PipeBarrier<PIPE_V>();
                    }
                }

                // left causal mask: pad columns [0, lEnd) with min
                int lEnd = actualWinLen > (int)winSize ? actualWinLen - (int)winSize : 0;
                int lFull = lEnd / calPad;
                if (lFull > 0) {
                    Duplicate<float, false>(calLt, min, (uint64_t)-1, (uint8_t)lFull, (uint16_t)1,
                                            (uint8_t)8);
                }
                int lRem = lEnd % calPad;
                if (lRem > 0) {
                    // SetMask(lRem)
                    uint64_t lRemMaskArr[2] = {((uint64_t)1 << lRem) - 1, 0};
                    Duplicate(calLt[lFull * calPad], min, lRemMaskArr, (uint8_t)1, (uint16_t)1,
                              (uint8_t)8);
                    set_vector_mask((uint64_t)-1, (uint64_t)-1);
                }
                if (lEnd > 0) {
                    PipeBarrier<PIPE_V>();
                }
            }

            if (hasScale) {
                Muls<float, false>(calLt, calLt, scale, (uint64_t)-1, (uint8_t)repeat,
                                   UnaryRepeatParams(1, 1, 8, 8));
                PipeBarrier<PIPE_V>();
            }

            // max
            ReduceMaxV2(tempLt, calLt, actualCalcLen);
            PipeBarrier<PIPE_V>();

            // Broadcast the max scalar into a full block via vbrcb instead of scalar ops.
            Brcb(tempU32, tempU32, (uint8_t)1, BrcbRepeatParams(0, 0));
            PipeBarrier<PIPE_V>();

            WaitFlag<HardEvent::MTE3_V>(EVENT_ID2 + curr);
            if (saveMaxSum) {
                DataCopy(UbView<float>(maxOut[curr], VECTOR_MAX_NUM_OF_FP32), tempLt,
                         DataCopyParams(1, 1, 1, 1));
                PipeBarrier<PIPE_V>();
            }

            if (attnSink != nullptr) {
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                WaitFlag<HardEvent::V_S>(EVENT_ID0);
                // Raw GM deref: GetValue's __inout_pipe__(S) implicit sync is
                // redundant under the explicit V_S pair above.
                sinkLt.SetValue(0, *(attnSink + headIdx));
                SetFlag<HardEvent::S_V>(EVENT_ID0);
                WaitFlag<HardEvent::S_V>(EVENT_ID0);
            }

            // QK - max (temp is a vbrcb-broadcast block: src1Blk=0/src1Rep=0
            // repeat broadcast stays Level-0; isSetMask=false reads the pinned
            // full-window register instead of re-emitting maskFull per call)
            Sub<float, false>(calLt, calLt, tempLt, maskFull, (uint8_t)repeat,
                              BinaryRepeatParams(1, 1, 0, 8, 8, 0));
            if (attnSink != nullptr) {
                Sub<float, false>(sinkLt, sinkLt, tempLt, maskFull, (uint8_t)1,
                                  BinaryRepeatParams(1, 1, 0, 8, 8, 0));
            }
            PipeBarrier<PIPE_V>();

            // EXP = exp(QK-max)
            Exp<float, false>(calLt, calLt, (uint64_t)-1, (uint8_t)repeat,
                              UnaryRepeatParams(1, 1, 8, 8));
            if (attnSink != nullptr) {
                Exp<float, false>(sinkLt, sinkLt, (uint64_t)-1, (uint8_t)1,
                                  UnaryRepeatParams(1, 1, 8, 8));
            }
            PipeBarrier<PIPE_V>();

            // s = Reduce_sum(EXP)
            ReduceSumV2(tempLt, calLt, actualCalcLen);
            PipeBarrier<PIPE_V>();

            if (attnSink != nullptr) {
                Add<float, false>(tempLt, tempLt, sinkLt, maskFull, (uint8_t)1,
                                  BinaryRepeatParams(1, 1, 0, 8, 8, 0));
                PipeBarrier<PIPE_V>();
            }

            if (saveMaxSum) {
                DataCopy(UbView<float>(sumOut[curr], VECTOR_MAX_NUM_OF_FP32), tempLt,
                         DataCopyParams(1, 1, 1, 1));
                PipeBarrier<PIPE_V>();
            }

            // Broadcast the sum scalar into a full block via vbrcb instead of scalar ops.
            Brcb(tempU32, tempU32, (uint8_t)1, BrcbRepeatParams(0, 0));
            PipeBarrier<PIPE_V>();

            Div<float, false>(calLt, calLt, tempLt, maskFull, (uint8_t)repeat,
                              BinaryRepeatParams(1, 1, 0, 8, 8, 0));
            PipeBarrier<PIPE_V>();

            ConvertOutput(UbView<Dtype>(softmaxOut, softmaxCap), calLt, (uint16_t)repeat);
            PipeBarrier<PIPE_V>();

            if (topK > 0) {
                Duplicate<Dtype, false>(UbView<Dtype>(out[curr], dtypeCap), Dtype(0), (uint64_t)-1,
                                        (uint8_t)DIV_ROUND_UP(origActualCalcLen, pad), (uint16_t)1,
                                        (uint8_t)8);
                PipeBarrier<PIPE_V>();
                if (swaSegWidth > 0) {
                    DataCopy(UbView<Dtype>(out[curr], dtypeCap),
                             UbView<Dtype>(softmaxOut, softmaxCap),
                             DataCopyParams(
                                 1, (uint16_t)DIV_ROUND_UP(swaSegWidth * sizeof(Dtype), BLOCK_SIZE),
                                 1, 1));
                    PipeBarrier<PIPE_V>();
                }
#if __NPU_ARCH__ == 3510
                // A5 VF scatter — mirror of the vgather scan: one Reg::Scatter per
                // 128-slot topLoop, reusing its byte-offset index tensor and hit bitmap.
                for (int i = firstHitBlock < 0 ? topKLoopCnt : firstHitBlock;
                     i <= lastHitBlock && i < topKLoopCnt; i++) {
                    uint64_t mask0 = maskCache[i * 2];
                    uint64_t mask1 = maskCache[i * 2 + 1];
                    if (!mask0 && !mask1) {
                        continue;
                    }
                    uint64_t scatterMaskArr[2] = {mask0, mask1};
                    Scatter(UbView<Dtype>(out[curr], dtypeCap)[swaSegWidth],
                            UbView<Dtype>(softmaxOut, softmaxCap)[swaSegWidth + i * 128],
                            UbView<uint32_t>(reinterpret_cast<__ubuf__ uint32_t *>(indices[curr]),
                                             indicesCap)[i * 128],
                            0, scatterMaskArr, (uint8_t)1, (uint8_t)0);
                }
                // Bit-mode Scatter reprograms the vector mask register; restore
                // the pinned full window (same contract as the post-gather restore).
                set_vector_mask((uint64_t)-1, (uint64_t)-1);
                PipeBarrier<PIPE_V>();
#else
                // The scatter block stays on raw __ubuf__ scalar loads/stores: its
                // 16-bit pair reads at (swaSegWidth + k)*2 offsets are not expressible
                // as wider-dtype views for odd swaSegWidth, and it is S-pipe code.
                __ubuf__ uint16_t *currOut = (__ubuf__ uint16_t *)(out[curr] + swaSegWidth);
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                WaitFlag<HardEvent::V_S>(EVENT_ID0);

                // Scatter at 64-slot granularity; vgather's hit-block numbers are
                // 128-slot units, so x2 aligns indices. Round up (not >>6) so the partial
                // last group of a non-64-multiple topK still gets scattered.
                int topkLoop = DIV_ROUND_UP(topK, 64);
                for (int i = firstHitBlock < 0 ? topkLoop : firstHitBlock * 2;
                     i <= lastHitBlock * 2 + 1 && i < topkLoop; i++) {
                    uint64_t mask = maskCache[i];
                    if (!mask) {
                        continue;
                    }
                    int currTopKBase = (i << 6);
                    // Scatter 4 slots/iter: tmp1 = packed offsets (currIndices), tmp2 = packed
                    // values (softmaxOut + swaSegWidth = gathered compress weights). full =
                    // all 64 slots hit -> write unconditionally; else per-bit.
                    bool full = (mask == ~(uint64_t)0);
                    for (int j = 0; j < 16; j++) {
                        int j2 = j << 2;
                        uint64_t pair0Mask = mask & (3ull << j2);
                        uint64_t pair1Mask = mask & (3ull << (j2 + 2));
                        if (!full && !(pair0Mask | pair1Mask)) {
                            continue;
                        }
                        int currTopK0 = currTopKBase + j2;
                        int currTopK1 = currTopKBase + j2 + 2;
                        uint64_t tmp1_0 = *(__ubuf__ uint64_t *)(currIndices + currTopK0);
                        uint64_t tmp1_1 = *(__ubuf__ uint64_t *)(currIndices + currTopK1);
                        uint32_t tmp2_0 =
                            *(__ubuf__ uint32_t *)(softmaxOut + swaSegWidth + currTopK0);
                        uint32_t tmp2_1 =
                            *(__ubuf__ uint32_t *)(softmaxOut + swaSegWidth + currTopK1);
                        if (full || (pair0Mask & (1ULL << j2))) {
                            currOut[tmp1_0 & 0xffffffff] = tmp2_0 & 0xffff;
                        }
                        if (full || (pair0Mask & (1ULL << (j2 + 1)))) {
                            currOut[(tmp1_0 >> 32) & 0xffffffff] = (tmp2_0 >> 16) & 0xffff;
                        }
                        if (full || (pair1Mask & (1ULL << (j2 + 2)))) {
                            currOut[tmp1_1 & 0xffffffff] = tmp2_1 & 0xffff;
                        }
                        if (full || (pair1Mask & (1ULL << (j2 + 3)))) {
                            currOut[(tmp1_1 >> 32) & 0xffffffff] = (tmp2_1 >> 16) & 0xffff;
                        }
                    }
                }
                SetFlag<HardEvent::S_V>(EVENT_ID0);
                WaitFlag<HardEvent::S_V>(EVENT_ID0);
#endif
                actualCalcLen = origActualCalcLen;
            }

            if (outN > actualCalcLen) {
                if (actualCalcLen % pad != 0) {
                    // SetMaskFromHighBit bit pattern (2B dtype: fillLen > 64
                    // spans both mask words); the full-mask restore re-pins the
                    // window for the Level-0 false consumers below.
                    int fillLen = pad - actualCalcLen % pad;
                    uint64_t fillMask = ~(((uint64_t)1 << (64 - fillLen % 64)) - 1);
                    uint64_t fillMaskArr[2] = {fillLen > 64 ? fillMask : 0,
                                               fillLen > 64 ? (uint64_t)-1 : fillMask};
                    Duplicate(UbView<Dtype>(out[curr], dtypeCap)[ROUND_DOWN(actualCalcLen, pad)],
                              Dtype(0), fillMaskArr, (uint8_t)1, (uint16_t)1, (uint8_t)8);
                    set_vector_mask((uint64_t)-1, (uint64_t)-1);
                }
                int last = ROUND_UP(actualCalcLen, pad);
                if (outN > last) {
                    Duplicate<Dtype, false>(UbView<Dtype>(out[curr], dtypeCap)[last], Dtype(0),
                                            (uint64_t)-1, (uint8_t)DIV_ROUND_UP(outN - last, pad),
                                            (uint16_t)1, (uint8_t)8);
                }
                PipeBarrier<PIPE_V>();
            }

            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            CopyUbufToGmAligned(GmView(buf + (uint64_t)idx * n), UbView<Dtype>(out[curr], dtypeCap),
                                outN * sizeof(Dtype));
            if (saveMaxSum) {
                CopyUbufToGmAligned(GmView(maxBuf + idx),
                                    UbView<float>(maxOut[curr], VECTOR_MAX_NUM_OF_FP32),
                                    sizeof(float));
                CopyUbufToGmAligned(GmView(sumBuf + idx),
                                    UbView<float>(sumOut[curr], VECTOR_MAX_NUM_OF_FP32),
                                    sizeof(float));
            }
            SetFlag<HardEvent::MTE3_V>(EVENT_ID2 + curr);
        }
        curr = 1 - curr;
    }
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
}

/*
 * Online Softmax Update — incremental merge for Flash Attention chunked softmax.
 * Maintains running (max, sum) across chunks for numerically stable updates:
 *   new_max = max(max_prev, max_curr); scale_prev/curr = exp(local_max - new_max);
 *   new_sum = sum_prev*scale_prev + sum_curr*scale_curr; likewise new_sv;
 *   the final chunk normalizes the accumulated result by new_sum.
 * currSv/currMax/currSum are this chunk's softmax*v / local max / exp-sum; output
 * doubles as sv_prev for the next merge; lastMax/lastSum are the global stats;
 * seqHead selects (seq,head) vs (head,seq) layouts; maskOff/maskStride drive the
 * causal mask; m/nHeads/headSize pick the row/head geometry; isFirstKvTile takes the
 * fast first-chunk path (no prev stats to merge); actualCalcSoftmaxLen is the causally
 * masked softmax length. Dtype converts to fp32 for precision. Ping-pong UB with event
 * sync across MTE2/V/MTE3 stages: EVENT_ID0/1 input ping-pong, 2/3 output ping-pong,
 * 4/5 first-chunk GM sync, 6 V<->S around the newSum scalar read.
 */
template <typename Dtype>
inline __aicore__ void RunAivSoftmaxUpdate(__gm__ Dtype *currSv, __gm__ float *currMax,
                                           __gm__ float *currSum, __gm__ Dtype *output,
                                           __gm__ float *lastMax, __gm__ float *lastSum, uint32_t m,
                                           uint32_t nHeads, uint32_t headSize, int isFirstKvTile,
                                           int actualCalcSoftmaxLen, bool seqHead, uint32_t maskOff,
                                           uint32_t maskStride, uint32_t compressRatio = 1,
                                           uint32_t swaSegWidth = 0)
{
    dbg_printf("RunAivSoftmaxUpdate: m=%u, headSize=%u, isFirstKvTile=%d, actualCalcSoftmaxLen=%d, "
               "compressRatio=%u, swaSegWidth=%u\n",
               m, headSize, isFirstKvTile, actualCalcSoftmaxLen, compressRatio, swaSegWidth);
    SetAtomicNone();
    // Conservative mask init kept (see RunAivSoftmaxPingPong note)
    set_mask_norm();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);

    constexpr int calcPad = VECTOR_MAX_BYTESIZE / sizeof(float);
    uint32_t repeat = DIV_ROUND_UP(headSize, calcPad);
    uint32_t nBytes = ROUND_UP(headSize * sizeof(Dtype), VECTOR_MAX_BYTESIZE);
    uint32_t nFloatBytes = ROUND_UP(headSize * sizeof(float), VECTOR_MAX_BYTESIZE);

    // UB buffer allocation for Ping-Pong buffering strategy
    // Ping-Pong buffering enables overlapping of computation and memory transfers
    // by using two sets of buffers that alternate between processing and I/O
    uint64_t off = 0;
    __ubuf__ Dtype *svPrevUb[2], *svCurrUb[2], *svOutUb[2];
    __ubuf__ float *newSumOutUb[2], *newMaxOutUb[2];
    __ubuf__ float *maxPrevUb[2], *sumPrevUb[2], *maxCurrUb[2], *sumCurrUb[2];
    __ubuf__ float *scalePrevUb, *scaleCurrUb, *tempUb, *svPrevFloatUb, *svCurrFloatUb,
        *svOutFloatUb, *newSumUb, *newMaxUb, *sumPrevCalUb, *sumCurrCalUb;

    // Allocate SV (softmax-weighted value) data buffers in Dtype precision
    // Each Ping-Pong set contains: previous sv, current sv, and output sv
    for (int i = 0; i < 2; ++i) {
        svPrevUb[i] = reinterpret_cast<__ubuf__ Dtype *>((uintptr_t)off);
        off += nBytes;
        svCurrUb[i] = reinterpret_cast<__ubuf__ Dtype *>((uintptr_t)off);
        off += nBytes;
        svOutUb[i] = reinterpret_cast<__ubuf__ Dtype *>((uintptr_t)off);
        off += nBytes;
    }
    // Allocate statistics buffers: max values, sum values, scale factors
    // Each buffer is one VECTOR_MAX_BYTESIZE to hold a single scalar broadcast value
    for (int i = 0; i < 2; ++i) {
        maxPrevUb[i] = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += VECTOR_MAX_BYTESIZE;
        sumPrevUb[i] = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += VECTOR_MAX_BYTESIZE;
        maxCurrUb[i] = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += VECTOR_MAX_BYTESIZE;
        sumCurrUb[i] = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += VECTOR_MAX_BYTESIZE;
        newSumOutUb[i] = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += VECTOR_MAX_BYTESIZE;
        newMaxOutUb[i] = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
        off += VECTOR_MAX_BYTESIZE;
    }
    // Single buffers for scale factors and temporary computation
    scalePrevUb = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
    off += VECTOR_MAX_BYTESIZE;
    scaleCurrUb = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
    off += VECTOR_MAX_BYTESIZE;
    tempUb = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
    off += VECTOR_MAX_BYTESIZE;
    newSumUb = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
    off += VECTOR_MAX_BYTESIZE;
    newMaxUb = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
    off += VECTOR_MAX_BYTESIZE;
    sumPrevCalUb = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
    off += VECTOR_MAX_BYTESIZE;
    sumCurrCalUb = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
    off += VECTOR_MAX_BYTESIZE;
    // Float32 buffers for high-precision computation of sv values
    svPrevFloatUb = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
    off += nFloatBytes;
    svCurrFloatUb = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
    off += nFloatBytes;
    svOutFloatUb = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
    off += nFloatBytes;

    // Same-address views over the UB plan; raw pointers stay for the retained helpers
    // and scalar reads; u32 views feed the vbrcb broadcasts. The ping-pong windows follow
    // the file-top storage-discipline note (raw arrays, re-viewed per use).
    const uint32_t dtypeRowCap = nBytes / sizeof(Dtype);
    const uint32_t floatRowCap = nFloatBytes / sizeof(float);
    uint64_t maskFull[2] = {(uint64_t)-1, (uint64_t)-1};
    LocalTensor<float> scalePrevLt = UbView<float>(scalePrevUb, VECTOR_MAX_NUM_OF_FP32);
    LocalTensor<float> scaleCurrLt = UbView<float>(scaleCurrUb, VECTOR_MAX_NUM_OF_FP32);
    LocalTensor<float> tempLt = UbView<float>(tempUb, VECTOR_MAX_NUM_OF_FP32);
    LocalTensor<float> newSumLt = UbView<float>(newSumUb, VECTOR_MAX_NUM_OF_FP32);
    LocalTensor<float> newMaxLt = UbView<float>(newMaxUb, VECTOR_MAX_NUM_OF_FP32);
    LocalTensor<float> sumPrevCalLt = UbView<float>(sumPrevCalUb, VECTOR_MAX_NUM_OF_FP32);
    LocalTensor<float> sumCurrCalLt = UbView<float>(sumCurrCalUb, VECTOR_MAX_NUM_OF_FP32);
    LocalTensor<float> svPrevFloatLt = UbView<float>(svPrevFloatUb, floatRowCap);
    LocalTensor<float> svCurrFloatLt = UbView<float>(svCurrFloatUb, floatRowCap);
    LocalTensor<float> svOutFloatLt = UbView<float>(svOutFloatUb, floatRowCap);
    LocalTensor<uint32_t> scalePrevU32 = UbView<uint32_t>(
        reinterpret_cast<__ubuf__ uint32_t *>(scalePrevUb), VECTOR_MAX_NUM_OF_FP32);
    LocalTensor<uint32_t> scaleCurrU32 = UbView<uint32_t>(
        reinterpret_cast<__ubuf__ uint32_t *>(scaleCurrUb), VECTOR_MAX_NUM_OF_FP32);
    LocalTensor<uint32_t> sumPrevCalU32 = UbView<uint32_t>(
        reinterpret_cast<__ubuf__ uint32_t *>(sumPrevCalUb), VECTOR_MAX_NUM_OF_FP32);
    LocalTensor<uint32_t> sumCurrCalU32 = UbView<uint32_t>(
        reinterpret_cast<__ubuf__ uint32_t *>(sumCurrCalUb), VECTOR_MAX_NUM_OF_FP32);
    LocalTensor<uint32_t> newSumU32 =
        UbView<uint32_t>(reinterpret_cast<__ubuf__ uint32_t *>(newSumUb), VECTOR_MAX_NUM_OF_FP32);

    // Pipeline sync init (event flags): EVENT_ID0/1 ping-pong input loads (MTE2 waits V),
    // EVENT_ID2/3 ping-pong output stores (V waits MTE3), EVENT_ID4/5 first-chunk GM sync.
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID5);

    int curr = 0;
    for (uint32_t mIdx = 0; mIdx < m; ++mIdx) {
        // Calculate memory offsets for Grouped Query Attention (GQA)
        // seqIdx: seq Offset in output tensor
        // headIdx: head Offset in output tensor
        uint32_t seqIdx = seqHead ? (mIdx + maskOff) / maskStride : (mIdx + maskOff) % maskStride;
        uint32_t headIdx = seqHead ? (mIdx + maskOff) % maskStride : (mIdx + maskOff) / maskStride;
        uint64_t offset = seqIdx * nHeads + headIdx;
        // Adjust actual calculation length based on causal mask position.
        // fold identically to RunAivSoftmaxPingPong so the same rows are skipped;
        // else Update would read PingPong's unwritten max/sum (Bug3).
        int actualCalcLen = actualCalcSoftmaxLen + seqIdx;
        int causalLen =
            actualCalcLen / (int)compressRatio;  // causal mask start position for this row
        // fold to compress-token units; must run for non-SWA tiles too (flash kvIdx>0 tiles
        // carry a compress segment whose causal len is in compressed, not absolute, tokens).
        if (swaSegWidth > 0 || compressRatio > 1) {
            actualCalcLen = swaSegWidth + causalLen;
        }
        if (actualCalcLen <= 0) {
            continue;
        }
        if (isFirstKvTile) {
            // First chunk fast path: directly copy current results to output
            // No merge needed since there's no previous data to combine with
            // Load current chunk data from GM to UB
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID4 + curr);
            CopyGmToUbufAligned(UbView<Dtype>(svCurrUb[curr], dtypeRowCap),
                                GmView(currSv + (uint64_t)mIdx * headSize),
                                headSize * sizeof(Dtype));
            CopyGmToUbufAligned(UbView<float>(maxCurrUb[curr], VECTOR_MAX_NUM_OF_FP32),
                                GmView(currMax + mIdx), sizeof(float));
            CopyGmToUbufAligned(UbView<float>(sumCurrUb[curr], VECTOR_MAX_NUM_OF_FP32),
                                GmView(currSum + mIdx), sizeof(float));

            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID4 + curr);
            WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID4 + curr);

            // Store current results directly to output (first chunk initialization)
            CopyUbufToGmAligned(GmView(output + offset * headSize),
                                UbView<Dtype>(svCurrUb[curr], dtypeRowCap),
                                headSize * sizeof(Dtype));
            CopyUbufToGmAligned(GmView(lastMax + offset),
                                UbView<float>(maxCurrUb[curr], VECTOR_MAX_NUM_OF_FP32),
                                sizeof(float));
            CopyUbufToGmAligned(GmView(lastSum + offset),
                                UbView<float>(sumCurrUb[curr], VECTOR_MAX_NUM_OF_FP32),
                                sizeof(float));
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID4 + curr);
        } else {
            // Non-first chunk: merge with previous results using online softmax algorithm
            // Step 1: Load previous and current statistics from GM
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);
            CopyGmToUbufAligned(UbView<float>(maxPrevUb[curr], VECTOR_MAX_NUM_OF_FP32),
                                GmView(lastMax + offset), sizeof(float));
            CopyGmToUbufAligned(UbView<float>(sumPrevUb[curr], VECTOR_MAX_NUM_OF_FP32),
                                GmView(lastSum + offset), sizeof(float));
            CopyGmToUbufAligned(UbView<float>(maxCurrUb[curr], VECTOR_MAX_NUM_OF_FP32),
                                GmView(currMax + mIdx), sizeof(float));
            CopyGmToUbufAligned(UbView<float>(sumCurrUb[curr], VECTOR_MAX_NUM_OF_FP32),
                                GmView(currSum + mIdx), sizeof(float));
            // Step 2: Load previous and current sv values
            CopyGmToUbufAligned(UbView<Dtype>(svPrevUb[curr], dtypeRowCap),
                                GmView(output + offset * headSize), headSize * sizeof(Dtype));
            CopyGmToUbufAligned(UbView<Dtype>(svCurrUb[curr], dtypeRowCap),
                                GmView(currSv + (uint64_t)mIdx * headSize),
                                headSize * sizeof(Dtype));
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);

            // Step 3: Compute new_max = max(max_prev, max_curr)
            Max<float, false>(newMaxLt, UbView<float>(maxPrevUb[curr], VECTOR_MAX_NUM_OF_FP32),
                              UbView<float>(maxCurrUb[curr], VECTOR_MAX_NUM_OF_FP32), (uint64_t)-1,
                              (uint8_t)1, BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            PipeBarrier<PIPE_V>();

            // Step 4: Compute scale_prev = exp(max_prev - new_max)
            // Step 5: Compute scale_curr = exp(max_curr - new_max)
            Sub<float, false>(scalePrevLt, UbView<float>(maxPrevUb[curr], VECTOR_MAX_NUM_OF_FP32),
                              newMaxLt, (uint64_t)-1, (uint8_t)1,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            Sub<float, false>(scaleCurrLt, UbView<float>(maxCurrUb[curr], VECTOR_MAX_NUM_OF_FP32),
                              newMaxLt, (uint64_t)-1, (uint8_t)1,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            PipeBarrier<PIPE_V>();
            Exp<float, false>(scalePrevLt, scalePrevLt, (uint64_t)-1, (uint8_t)1,
                              UnaryRepeatParams(1, 1, 8, 8));
            Exp<float, false>(scaleCurrLt, scaleCurrLt, (uint64_t)-1, (uint8_t)1,
                              UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();

            // Step 6: Compute new_sum = sum_prev * scale_prev + sum_curr * scale_curr
            Mul<float, false>(tempLt, UbView<float>(sumPrevUb[curr], VECTOR_MAX_NUM_OF_FP32),
                              scalePrevLt, (uint64_t)-1, (uint8_t)1,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            Mul<float, false>(newSumLt, UbView<float>(sumCurrUb[curr], VECTOR_MAX_NUM_OF_FP32),
                              scaleCurrLt, (uint64_t)-1, (uint8_t)1,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            Brcb(sumPrevCalU32,
                 UbView<uint32_t>(reinterpret_cast<__ubuf__ uint32_t *>(sumPrevUb[curr]),
                                  VECTOR_MAX_NUM_OF_FP32),
                 (uint8_t)1, BrcbRepeatParams(0, 0));
            Brcb(sumCurrCalU32,
                 UbView<uint32_t>(reinterpret_cast<__ubuf__ uint32_t *>(sumCurrUb[curr]),
                                  VECTOR_MAX_NUM_OF_FP32),
                 (uint8_t)1, BrcbRepeatParams(0, 0));
            ConvertInput(svPrevFloatLt, UbView<Dtype>(svPrevUb[curr], dtypeRowCap),
                         (uint16_t)repeat);
            ConvertInput(svCurrFloatLt, UbView<Dtype>(svCurrUb[curr], dtypeRowCap),
                         (uint16_t)repeat);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);

            Add<float, false>(newSumLt, newSumLt, tempLt, (uint64_t)-1, (uint8_t)1,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            // sv_prev = sv_prev * sum_prev, sv_curr *= sum_curr
            Brcb(scalePrevU32, scalePrevU32, (uint8_t)1, BrcbRepeatParams(0, 0));
            Brcb(scaleCurrU32, scaleCurrU32, (uint8_t)1, BrcbRepeatParams(0, 0));
            PipeBarrier<PIPE_V>();
            // vbrcb-broadcast operands (src1Blk=0/src1Rep=0) stay Level-0;
            // isSetMask=false reads the pinned full-window register
            Mul<float, false>(svPrevFloatLt, svPrevFloatLt, sumPrevCalLt, maskFull, (uint8_t)repeat,
                              BinaryRepeatParams(1, 1, 0, 8, 8, 0));
            Mul<float, false>(svCurrFloatLt, svCurrFloatLt, sumCurrCalLt, maskFull, (uint8_t)repeat,
                              BinaryRepeatParams(1, 1, 0, 8, 8, 0));
            Brcb(newSumU32, newSumU32, (uint8_t)1, BrcbRepeatParams(0, 0));
            PipeBarrier<PIPE_V>();

            // Step 8: Apply scale factors to sv values
            // sv_prev *= scale_prev, sv_curr *= scale_curr
            Mul<float, false>(svPrevFloatLt, svPrevFloatLt, scalePrevLt, maskFull, (uint8_t)repeat,
                              BinaryRepeatParams(1, 1, 0, 8, 8, 0));
            Mul<float, false>(svCurrFloatLt, svCurrFloatLt, scaleCurrLt, maskFull, (uint8_t)repeat,
                              BinaryRepeatParams(1, 1, 0, 8, 8, 0));
            PipeBarrier<PIPE_V>();

            // Step 9: Merge scaled values: sv_out = sv_prev + sv_curr
            Add<float, false>(svOutFloatLt, svPrevFloatLt, svCurrFloatLt, (uint64_t)-1,
                              (uint8_t)repeat, BinaryRepeatParams(1, 1, 1, 8, 8, 8));

            // Step 10: Normalize by new_sum (always performed for numerical stability)
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID2 + curr);
            DataCopy(UbView<float>(newMaxOutUb[curr], VECTOR_MAX_NUM_OF_FP32), newMaxLt,
                     DataCopyParams(1, 1, 1, 1));
            Brcb(UbView<uint32_t>(reinterpret_cast<__ubuf__ uint32_t *>(newSumOutUb[curr]),
                                  VECTOR_MAX_NUM_OF_FP32),
                 newSumU32, (uint8_t)1, BrcbRepeatParams(0, 0));
            PipeBarrier<PIPE_V>();
            // newSumOutUb is written on PIPE_V; the scalar read below runs on
            // PIPE_S. Sync V->S before the read and S->V after it.
            SetFlag<HardEvent::V_S>(EVENT_ID6);
            WaitFlag<HardEvent::V_S>(EVENT_ID6);
            // First element of the vbrcb broadcast above. Raw deref instead
            // of GetValue: same UB scalar load without the __inout_pipe__(S)
            // implicit sync; the V_S/S_V pair around the read orders it.
            float newSumScalar = *(newSumOutUb[curr]);
            bool zeroSum = (newSumScalar == 0.0f) || (newSumScalar != newSumScalar);
            SetFlag<HardEvent::S_V>(EVENT_ID6);
            WaitFlag<HardEvent::S_V>(EVENT_ID6);
            // All tiles missed: newSum is 0 (or NaN), vdiv would produce 0/0.
            // Emit 0 so the next hit tile starts from a clean lastSum.
            if (zeroSum) {
                Duplicate<float, false>(svOutFloatLt, float(0), (uint64_t)-1, (uint8_t)repeat,
                                        (uint16_t)1, (uint8_t)8);
                // Only [0] is consumed, by the Step 12 lastSum store.
                Duplicate<float, false>(UbView<float>(newSumOutUb[curr], VECTOR_MAX_NUM_OF_FP32),
                                        float(0), (uint64_t)-1, (uint8_t)1, (uint16_t)1,
                                        (uint8_t)8);
                PipeBarrier<PIPE_V>();
            } else {
                Div<float, false>(svOutFloatLt, svOutFloatLt,
                                  UbView<float>(newSumOutUb[curr], VECTOR_MAX_NUM_OF_FP32),
                                  maskFull, (uint8_t)repeat, BinaryRepeatParams(1, 1, 0, 8, 8, 0));
                PipeBarrier<PIPE_V>();
            }

            // Step 11: Convert result back from float32 to Dtype
            ConvertOutput(UbView<Dtype>(svOutUb[curr], dtypeRowCap), svOutFloatLt,
                          (uint16_t)repeat);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE3>(EVENT_ID2 + curr);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID2 + curr);

            // Step 12: Write merged output to GM
            CopyUbufToGmAligned(GmView(output + offset * headSize),
                                UbView<Dtype>(svOutUb[curr], dtypeRowCap),
                                headSize * sizeof(Dtype));
            CopyUbufToGmAligned(GmView(lastMax + offset),
                                UbView<float>(newMaxOutUb[curr], VECTOR_MAX_NUM_OF_FP32),
                                sizeof(float));
            CopyUbufToGmAligned(GmView(lastSum + offset),
                                UbView<float>(newSumOutUb[curr], VECTOR_MAX_NUM_OF_FP32),
                                sizeof(float));
            SetFlag<HardEvent::MTE3_V>(EVENT_ID2 + curr);
        }

        // Toggle Ping-Pong buffer index for next iteration
        curr = 1 - curr;
    }

    // Final synchronization: wait for all pending pipeline operations to complete
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID5);
}

#if __NPU_ARCH__ == 3510
// dav-c310 VF rework of the long-kernel stage chain: one Vector Function per stage
// replaces the membase Level-0 op chain, removing per-op round trips and reduce trees.

// Cast traits for the VF chains (parity with the beta_decay/silu VF precedents): widening
// is exact; narrowing RNE + saturation, matching the membase ConvertOutput exit bits.
static constexpr Reg::CastTrait SMX_VF_WIDEN_TO_F32 = {
    Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
static constexpr Reg::CastTrait SMX_VF_NARROW_TO_DT = {
    Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

// Stage-1 pass A: widen the 16-bit row to fp32 (+scale), store it, fold the row max;
// tail lanes beyond count masked out. winSize>0 block-0 max is recomputed post-mask.
template <typename Dtype, bool kHasScale>
__simd_vf__ inline void SmxWidenMaxVF(__ubuf__ Dtype *srcAddr, __ubuf__ float *calcAddr,
                                      __ubuf__ float *maxOutAddr, float scale, uint32_t count,
                                      uint16_t repeatTimes)
{
    constexpr uint32_t fRep = VECTOR_MAX_BYTESIZE / sizeof(float);
    Reg::RegTensor<Dtype> srcReg;
    Reg::RegTensor<float> calcReg;
    Reg::RegTensor<float> maxAcc;
    Reg::MaskReg mask;
    Reg::MaskReg maskAll;
    maskAll = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    // Element-wise fold, one cross-lane reduce at the end; ZEROING-zero tail lanes
    // only floor the fold at 0, which softmax absorbs (any max basis normalizes away).
    Reg::Duplicate(maxAcc, -3.4028235e+38f);
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        __ubuf__ Dtype *src = srcAddr + i * fRep;
        __ubuf__ float *calc = calcAddr + i * fRep;
        uint32_t remain = count - i * fRep;
        mask = Reg::UpdateMask<float>(remain);
        Reg::LoadAlign<Dtype, Reg::LoadDist::DIST_UNPACK_B16>(srcReg, src);
        Reg::Cast<float, Dtype, SMX_VF_WIDEN_TO_F32>(calcReg, srcReg, mask);
        if constexpr (kHasScale) {
            Reg::Muls(calcReg, calcReg, scale, mask);
        }
        Reg::StoreAlign<float>(calc, calcReg, mask);
        Reg::Max(maxAcc, maxAcc, calcReg, mask);
    }
    Reg::Reduce<ReduceType::MAX, float>(maxAcc, maxAcc, maskAll);
    Reg::Duplicate(maxAcc, maxAcc, maskAll);
    Reg::StoreAlign<float>(maxOutAddr, maxAcc, maskAll);
}

// Stage-1 pass B: exp(x - usedMax) fused with the running exp-sum, in place; the max
// arrives pre-broadcast (DIST_BRC_B32), the sum lands broadcast-valid in sumOutAddr.
template <typename Dtype>
__simd_vf__ inline void SmxSubExpSumVF(__ubuf__ float *calcAddr, __ubuf__ float *maxBcastAddr,
                                       __ubuf__ float *sumOutAddr, uint32_t count,
                                       uint16_t repeatTimes)
{
    constexpr uint32_t fRep = VECTOR_MAX_BYTESIZE / sizeof(float);
    Reg::RegTensor<float> calcReg;
    Reg::RegTensor<float> maxReg;
    Reg::RegTensor<float> sumAcc;
    Reg::MaskReg mask;
    Reg::MaskReg maskAll;
    maskAll = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(maxReg, maxBcastAddr);
    Reg::Duplicate(sumAcc, 0.0f);
    // Element-wise fold: ZEROING zeroes the tail-repeat dst lanes, so no stale
    // lane ever enters the final cross-lane reduce.
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        __ubuf__ float *calc = calcAddr + i * fRep;
        uint32_t remain = count - i * fRep;
        mask = Reg::UpdateMask<float>(remain);
        Reg::LoadAlign<float>(calcReg, calc);
        Reg::Sub(calcReg, calcReg, maxReg, mask);
        Reg::Exp<float, &EXP_FAST_MODE>(calcReg, calcReg, mask);
        Reg::StoreAlign<float>(calc, calcReg, mask);
        Reg::Add(sumAcc, sumAcc, calcReg, mask);
    }
    Reg::Reduce<ReduceType::SUM, float>(sumAcc, sumAcc, maskAll);
    Reg::Duplicate(sumAcc, sumAcc, maskAll);
    Reg::StoreAlign<float>(sumOutAddr, sumAcc, maskAll);
}

// Stage-1 pass B, exp store only (no sum): used for the last sub-block of a
// tail row, whose sum must come from the membase V2 tree (see the call site).
template <typename Dtype>
__simd_vf__ inline void SmxSubExpVF(__ubuf__ float *calcAddr, __ubuf__ float *maxBcastAddr,
                                    uint32_t count, uint16_t repeatTimes)
{
    constexpr uint32_t fRep = VECTOR_MAX_BYTESIZE / sizeof(float);
    Reg::RegTensor<float> calcReg;
    Reg::RegTensor<float> maxReg;
    Reg::MaskReg mask;
    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(maxReg, maxBcastAddr);
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        __ubuf__ float *calc = calcAddr + i * fRep;
        uint32_t remain = count - i * fRep;
        mask = Reg::UpdateMask<float>(remain);
        Reg::LoadAlign<float>(calcReg, calc);
        Reg::Sub(calcReg, calcReg, maxReg, mask);
        Reg::Exp<float, &EXP_FAST_MODE>(calcReg, calcReg, mask);
        Reg::StoreAlign<float>(calc, calcReg, mask);
    }
}

// Stage-2: normalize the exp row by 1/sum and narrow-pack to the output dtype,
// one pass replacing the membase Muls + ConvertOutput pair.
template <typename Dtype>
__simd_vf__ inline void SmxNormPackVF(__ubuf__ float *calcAddr, __ubuf__ Dtype *dstAddr,
                                      float invSum, uint32_t count, uint16_t repeatTimes)
{
    constexpr uint32_t fRep = VECTOR_MAX_BYTESIZE / sizeof(float);
    Reg::RegTensor<float> calcReg;
    Reg::RegTensor<Dtype> dstReg;
    Reg::MaskReg mask;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        __ubuf__ float *calc = calcAddr + i * fRep;
        __ubuf__ Dtype *dst = dstAddr + i * fRep;
        uint32_t remain = count - i * fRep;
        mask = Reg::UpdateMask<float>(remain);
        Reg::LoadAlign<float>(calcReg, calc);
        Reg::Muls(calcReg, calcReg, invSum, mask);
        Reg::Cast<Dtype, float, SMX_VF_NARROW_TO_DT>(dstReg, calcReg, mask);
        Reg::StoreAlign<Dtype, Reg::StoreDist::DIST_PACK_B32>(dst, dstReg, mask);
    }
}
#endif

/*
 * UB capacity (192KB), mirroring the allocation sequence below exactly:
 *   in + out + calc  (VECTOR_MAX_REPEAT - 1) * VECTOR_MAX_BYTESIZE * 2
 *   calcDst          VECTOR_MAX_BYTESIZE * DIV_ROUND_UP(VECTOR_MAX_REPEAT - 1, calcPad)
 *   max + sum        VECTOR_MAX_BYTESIZE * (subBlockNum + 1) * 2
 *   sink             VECTOR_MAX_BYTESIZE (attnSink only)
 * Without attnSink the budget is exactly UB_SIZE at subBlockNum = 127 (fp16/bf16
 * n <= 2064512); with attnSink (cxa) the extra slot leaves no room at 127 (<= 126,
 * n <= 2048256). C310's 248KB would fit more, but the stage1/stage2 merge flags
 * hold one slot per sub-block, capping any long-path row at 128 sub-blocks (the
 * sink bound is clamped to that in kernel_param.h). Enforced by the host guard
 * (XliteOpCXA, the runtime sink-row bound) and the off asserts below (issue #36).
 */
template <typename Dtype>
inline __aicore__ void RunAivSoftmaxLong(
    __gm__ Dtype *buf, __gm__ float *expBuf, int32_t m, uint32_t n, uint32_t calcLen,
    uint32_t outN = 0, bool seqHead = true, uint32_t maskOff = 0, uint32_t maskStride = 1,
    bool hasScale = false, float scale = 1.0f, uint32_t kvOffset = 0, uint32_t topK = 0,
    __gm__ int32_t *topkIndices = nullptr, uint32_t winSize = 0, uint32_t winCalcLen = 0,
    uint32_t compressRatio = 1, __gm__ float *attnSink = nullptr, uint32_t swaSegWidth = 0)
{
    SetAtomicNone();
    // Conservative mask init kept (see RunAivSoftmaxPingPong note)
    set_mask_norm();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);

    float min = -3.4028235e+38;
    constexpr int calcPad = VECTOR_MAX_BYTESIZE / sizeof(float);
    constexpr int pad = VECTOR_MAX_BYTESIZE / sizeof(Dtype);

    if (outN == 0 || outN > n) {
        outN = n;
    }

    // VECTOR_MAX_REPEAT - 1 for Dtype size 2, float size 4
    uint32_t maxRepeat = VECTOR_MAX_REPEAT - 1;
    const uint32_t MAX_SUB_CONTEXT_SIZE = maxRepeat * calcPad;
    uint32_t totalSubBlockNum = DIV_ROUND_UP(outN, MAX_SUB_CONTEXT_SIZE);

    uint32_t off = 0;
    auto *in = reinterpret_cast<__ubuf__ Dtype *>((uintptr_t)off);
    off += MAX_SUB_CONTEXT_SIZE * sizeof(Dtype);
    auto *out = reinterpret_cast<__ubuf__ Dtype *>((uintptr_t)off);
    off += MAX_SUB_CONTEXT_SIZE * sizeof(Dtype);
    __ubuf__ float *calc = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
    off += MAX_SUB_CONTEXT_SIZE * sizeof(float);
    __ubuf__ float *calcDst = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
    int useV2 = 0;
    if (totalSubBlockNum <= 65) {
        useV2 = 1;
        off += (VECTOR_MAX_REPEAT - 1) / 2 * VECTOR_MAX_BYTESIZE;
        ;
    } else {
        off += DIV_ROUND_UP(VECTOR_MAX_REPEAT - 1, calcPad) * VECTOR_MAX_BYTESIZE;
    }
    auto *max = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
    off += (totalSubBlockNum + 1) * VECTOR_MAX_BYTESIZE;
    auto *sum = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
    off += (totalSubBlockNum + 1) * VECTOR_MAX_BYTESIZE;
    __ubuf__ float *sink = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
    off += attnSink != nullptr ? VECTOR_MAX_BYTESIZE : 0;
    // Capacity formula mirror (header comment above): with the sink slot the
    // 127-sub-block row is 196864B > UB — fail fast instead of writing sink
    // past the UB limit.
    assert(off <= UB_SIZE);
    // The stage1/stage2 merge flags hold one slot per sub-block: rows beyond
    // SOFTMAX_LONG_MAX_SUB_BLOCK_NUM would index maxFlag out of bounds. C220 subsumes
    // this in the UB assert (127 cap); on C310 it also bounds the no-sink long path,
    // whose UB budget alone would admit 255.
    assert(totalSubBlockNum <= SOFTMAX_LONG_MAX_SUB_BLOCK_NUM);

    // Same-address tensor views over the UB plan above; per-block sub-windows
    // are addressed as offsets of these views.
    uint64_t maskFull[2] = {(uint64_t)-1, (uint64_t)-1};
    LocalTensor<Dtype> inLt = UbView<Dtype>(in, MAX_SUB_CONTEXT_SIZE);
    LocalTensor<Dtype> outLt = UbView<Dtype>(out, MAX_SUB_CONTEXT_SIZE);
    LocalTensor<float> calcLt = UbView<float>(calc, MAX_SUB_CONTEXT_SIZE);
    const uint32_t calcDstBytes =
        useV2 ? (uint32_t)((VECTOR_MAX_REPEAT - 1) / 2 * VECTOR_MAX_BYTESIZE)
              : (uint32_t)(DIV_ROUND_UP(VECTOR_MAX_REPEAT - 1, calcPad) * VECTOR_MAX_BYTESIZE);
    LocalTensor<float> calcDstLt = UbView<float>(calcDst, calcDstBytes / sizeof(float));
    LocalTensor<uint32_t> calcDstU32 = UbView<uint32_t>(
        reinterpret_cast<__ubuf__ uint32_t *>(calcDst), calcDstBytes / sizeof(float));
    LocalTensor<float> maxLt = UbView<float>(max, (totalSubBlockNum + 1) * VECTOR_MAX_NUM_OF_FP32);
    LocalTensor<float> sumLt = UbView<float>(sum, (totalSubBlockNum + 1) * VECTOR_MAX_NUM_OF_FP32);
    LocalTensor<float> sinkLt = UbView<float>(sink, VECTOR_MAX_NUM_OF_FP32);
    LocalTensor<uint32_t> sumU32 =
        UbView<uint32_t>(reinterpret_cast<__ubuf__ uint32_t *>(sum),
                         (totalSubBlockNum + 1) * VECTOR_MAX_NUM_OF_FP32);

    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);  // for MTE2 in
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);  // for MTE2 calc
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);  // for V calc
    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);  // for V out
    for (int idx = 0; idx < m; idx++) {
        uint32_t seqIdx = seqHead ? (idx + maskOff) / maskStride : (idx + maskOff) % maskStride;
        uint32_t headIdx = seqHead ? (idx + maskOff) % maskStride : (idx + maskOff) / maskStride;
        int actualCalcLen = calcLen + seqIdx;
        int causalLen =
            actualCalcLen / (int)compressRatio;  // causal mask start position for this row
        // fold to compress-token units; must run for non-SWA tiles too (flash kvIdx>0 tiles
        // carry a compress segment whose causal len is in compressed, not absolute, tokens).
        if (swaSegWidth > 0 || compressRatio > 1) {
            actualCalcLen = swaSegWidth + causalLen;
        }
        if (actualCalcLen > outN) {
            actualCalcLen = outN;
        }
        int actualCaclWinLen = winSize == 0 ? 0 : winCalcLen + seqIdx;
        if (actualCaclWinLen > (int)swaSegWidth) {
            actualCaclWinLen = swaSegWidth;
        }
        uint64_t calcOutLen = ROUND_UP(actualCalcLen, MAX_SUB_CONTEXT_SIZE);
        if (calcOutLen > outN) {
            calcOutLen = outN;
        }
        if (attnSink != nullptr) {
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            // Raw GM deref: GetValue's __inout_pipe__(S) implicit sync is
            // redundant under the explicit V_S pair above.
            sinkLt.SetValue(0, *(attnSink + headIdx));
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
        }

        // stage1: max(x) & sum(exp(x - max(x)))
        uint32_t subBlockNum = DIV_ROUND_UP(actualCalcLen, MAX_SUB_CONTEXT_SIZE);
        // Sub-block merge slots, addressed as offsets of the init-scope views.
        LocalTensor<float> totalMaxLt = maxLt[subBlockNum * calcPad];
        LocalTensor<float> totalSumLt = sumLt[subBlockNum * calcPad];
        LocalTensor<uint32_t> totalSumU32 = sumU32[subBlockNum * calcPad];
        bool maxFlag[SOFTMAX_LONG_MAX_SUB_BLOCK_NUM] = {false};
        int block;
        for (block = 0; block < subBlockNum; block++) {
            uint32_t offset = block * MAX_SUB_CONTEXT_SIZE;
            uint32_t curLen = MAX_SUB_CONTEXT_SIZE;
            uint32_t curRepeat = maxRepeat;
            if (block == subBlockNum - 1) {
                curLen = actualCalcLen - offset;
                curRepeat = DIV_ROUND_UP(curLen, calcPad);
            }
            float curMaxVal, totalMaxVal;

            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            CopyGmToUbufAligned(UbView<Dtype>(in, MAX_SUB_CONTEXT_SIZE),
                                GmView(buf + (uint64_t)idx * n + offset), curLen * sizeof(Dtype));
            SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);

            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
#if __NPU_ARCH__ == 3510
            // useV2 tier: widen (+scale) + row max in one VF (replaces ConvertInput +
            // ReduceMaxV2 + UB tree); the membase plain-reduce chain wins above it.
            if (useV2) {
                if (hasScale) {
                    asc_vf_call<SmxWidenMaxVF<Dtype, true>>(in, calc, calcDst, scale, curLen,
                                                            (uint16_t)curRepeat);
                } else {
                    asc_vf_call<SmxWidenMaxVF<Dtype, false>>(in, calc, calcDst, 1.0f, curLen,
                                                             (uint16_t)curRepeat);
                }
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            } else {
                ConvertInput(calcLt, inLt, (uint16_t)curRepeat);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            }
#else
            ConvertInput(calcLt, inLt, (uint16_t)curRepeat);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
#endif

            // winSize == 0 (compress-only attention) has no SWA segment: swaSegWidth == 0
            // and actualCaclWinLen == 0, so both masks below are no-ops.
            if (block == 0 && winSize > 0) {
                // Right causal mask: pad [actualCaclWinLen, swaSegWidth) with -inf, in
                // the same Level-0 bit-mask form as the ping-pong window masks (dst at the
                // repeat-aligned base, lanes via mask[2]). The full-mask restore after
                // each dup is likewise required (CCE reduce helpers read the register).
                if (actualCaclWinLen < (int)swaSegWidth) {
                    int wstart = actualCaclWinLen / calcPad;
                    int wend = DIV_ROUND_UP(swaSegWidth, calcPad);
                    int wtail = swaSegWidth % calcPad;
                    if (wstart == wend - 1) {
                        int lo = actualCaclWinLen % calcPad;
                        int hi = wtail != 0 ? wtail : calcPad;
                        // SetMaskRange(lo, hi)
                        uint64_t hiMask = hi == 64 ? ~(uint64_t)0 : (((uint64_t)1 << hi) - 1);
                        uint64_t rangeMaskArr[2] = {hiMask ^ (((uint64_t)1 << lo) - 1), 0};
                        Duplicate(calcLt[wstart * calcPad], min, rangeMaskArr, (uint8_t)1,
                                  (uint16_t)1, (uint8_t)8);
                        set_vector_mask((uint64_t)-1, (uint64_t)-1);
                        PipeBarrier<PIPE_V>();
                    } else {
                        for (int w = wstart; w < wend; w++) {
                            if (w == wstart) {
                                // SetMaskFromHighBit(calcPad, calcPad - actualCaclWinLen % calcPad)
                                int fillLen = calcPad - actualCaclWinLen % calcPad;
                                uint64_t fillMaskArr[2] = {
                                    ~(((uint64_t)1 << (64 - fillLen % 64)) - 1), 0};
                                Duplicate(calcLt[w * calcPad], min, fillMaskArr, (uint8_t)1,
                                          (uint16_t)1, (uint8_t)8);
                                set_vector_mask((uint64_t)-1, (uint64_t)-1);
                            } else if (wtail != 0 && w == wend - 1) {
                                // SetMask(wtail)
                                uint64_t tailMaskArr[2] = {((uint64_t)1 << wtail) - 1, 0};
                                Duplicate(calcLt[w * calcPad], min, tailMaskArr, (uint8_t)1,
                                          (uint16_t)1, (uint8_t)8);
                                set_vector_mask((uint64_t)-1, (uint64_t)-1);
                            } else {
                                // full middle window: count == one 64-lane repeat
                                Duplicate<float, false>(calcLt[w * calcPad], min, (uint64_t)-1,
                                                        (uint8_t)1, (uint16_t)1, (uint8_t)8);
                            }
                        }
                        PipeBarrier<PIPE_V>();
                    }
                }

                // Left causal mask: pad columns [0, lEnd) with -inf.
                int lEnd = actualCaclWinLen > (int)winSize ? actualCaclWinLen - (int)winSize : 0;
                int lFull = lEnd / calcPad;
                if (lFull > 0) {
                    Duplicate<float, false>(calcLt, min, (uint64_t)-1, (uint8_t)lFull, (uint16_t)1,
                                            (uint8_t)8);
                }
                int lRem = lEnd % calcPad;
                if (lRem > 0) {
                    // SetMask(lRem)
                    uint64_t lRemMaskArr[2] = {((uint64_t)1 << lRem) - 1, 0};
                    Duplicate(calcLt[lFull * calcPad], min, lRemMaskArr, (uint8_t)1, (uint16_t)1,
                              (uint8_t)8);
                    set_vector_mask((uint64_t)-1, (uint64_t)-1);
                }
                if (lEnd > 0) {
                    PipeBarrier<PIPE_V>();
                }
            }

#if __NPU_ARCH__ == 3510
            if (!useV2) {
                if (hasScale) {
                    Muls<float, false>(calcLt, calcLt, scale, (uint64_t)-1, (uint8_t)curRepeat,
                                       UnaryRepeatParams(1, 1, 8, 8));
                    PipeBarrier<PIPE_V>();
                }
                ReduceMax(calcDstLt, calcLt, curLen);
                Brcb(calcDstU32, calcDstU32, (uint8_t)1, BrcbRepeatParams(0, 0));
            } else if (block == 0 && winSize > 0) {
                // Block 0's SWA/causal masks ran after the VF fold, so the masked columns
                // still hold raw workspace residue: recompute the max via the membase V2 tree.
                ReduceMaxV2(calcDstLt, calcLt, curLen);
                PipeBarrier<PIPE_V>();
                Brcb(calcDstU32, calcDstU32, (uint8_t)1, BrcbRepeatParams(0, 0));
            }
            // useV2 tier otherwise: scale + row max + broadcast done by SmxWidenMaxVF.
#else
            if (hasScale) {
                Muls<float, false>(calcLt, calcLt, scale, (uint64_t)-1, (uint8_t)curRepeat,
                                   UnaryRepeatParams(1, 1, 8, 8));
                PipeBarrier<PIPE_V>();
            }

            if (useV2) {
                ReduceMaxV2(calcDstLt, calcLt, curLen);
                PipeBarrier<PIPE_V>();
            } else {
                ReduceMax(calcDstLt, calcLt, curLen);
            }

            Brcb(calcDstU32, calcDstU32, (uint8_t)1, BrcbRepeatParams(0, 0));
#endif

            if (block == 0) {
                // init max[]/sum[] slots for the sub-block merge and trailing total
                // scalars; subBlockNum==1 still saves totalMax so attnSink folds once
                // after the loop with the global max.
                Duplicate<float, false>(maxLt, min, (uint64_t)-1, (uint8_t)(subBlockNum + 1),
                                        (uint16_t)1, (uint8_t)8);
                Duplicate<float, false>(sumLt, float(0), (uint64_t)-1, (uint8_t)(subBlockNum + 1),
                                        (uint16_t)1, (uint8_t)8);
            }
            PipeBarrier<PIPE_V>();

            if (subBlockNum == 1) {
                // single-block: totalMax = this block's max (== global max)
                DataCopy(totalMaxLt, calcDstLt, DataCopyParams(1, 8, 1, 1));
                PipeBarrier<PIPE_V>();
            }

            if (subBlockNum > 1) {
                SetFlag<HardEvent::V_S>(EVENT_ID2);
                WaitFlag<HardEvent::V_S>(EVENT_ID2);
                // GetPhyAddr derefs (GetValue's __inout_pipe__(S) implicit sync is
                // redundant under the explicit V_S pair above).
                curMaxVal = *(__ubuf__ float *)calcDstLt.GetPhyAddr();
                totalMaxVal = *(__ubuf__ float *)totalMaxLt.GetPhyAddr();
                LocalTensor<float> curMaxLt = maxLt[block * calcPad];
                if (curMaxVal > totalMaxVal) {
                    for (int i = 0; i < block; i++) {
                        maxFlag[i] = 1;
                    }
                    DataCopy(curMaxLt, calcDstLt, DataCopyParams(1, 8, 1, 1));
                    DataCopy(totalMaxLt, calcDstLt, DataCopyParams(1, 8, 1, 1));
                } else {
                    DataCopy(curMaxLt, totalMaxLt, DataCopyParams(1, 8, 1, 1));
                    DataCopy(calcDstLt, totalMaxLt, DataCopyParams(1, 8, 1, 1));
                    PipeBarrier<PIPE_V>();
                }
            }

#if __NPU_ARCH__ == 3510
            // Last tail-row block (curLen not a multiple of 64): the Reg fold+vcadd sum
            // rounds 1-2 ULP off the membase V2 tree (gate is bit-exact) -- ReduceSumV2 owns it.
            const bool kTailSum =
                useV2 && block == subBlockNum - 1 &&
                (curLen % static_cast<uint32_t>(VECTOR_MAX_BYTESIZE / sizeof(float))) != 0;
            if (useV2) {
                // exp(x - usedMax) [+ running sum] in one VF, in place on calc; the sum
                // lands broadcast-valid in sumLt[block]. calcDst holds the used-max slot.
                if (kTailSum) {
                    asc_vf_call<SmxSubExpVF<Dtype>>(calc, calcDst, curLen, (uint16_t)curRepeat);
                    PipeBarrier<PIPE_V>();
                    if (subBlockNum > 1) {
                        SetFlag<HardEvent::V_MTE3>(EVENT_ID4);
                    }
                    ReduceSumV2(calcDstLt, calcLt, curLen);
                    PipeBarrier<PIPE_V>();
                    Brcb(calcDstU32, calcDstU32, (uint8_t)1, BrcbRepeatParams(0, 0));
                    PipeBarrier<PIPE_V>();
                } else {
                    asc_vf_call<SmxSubExpSumVF<Dtype>>(calc, calcDst, sum + block * calcPad, curLen,
                                                       (uint16_t)curRepeat);
                    PipeBarrier<PIPE_V>();
                    if (subBlockNum > 1) {
                        // SmxSubExpSumVF above is the last calc writer: release the expBuf store.
                        SetFlag<HardEvent::V_MTE3>(EVENT_ID4);
                    }
                }
            } else {
                Sub<float, false>(calcLt, calcLt, calcDstLt, maskFull, (uint8_t)curRepeat,
                                  BinaryRepeatParams(1, 1, 0, 8, 8, 0));
                PipeBarrier<PIPE_V>();
                Exp<float, false>(calcLt, calcLt, (uint64_t)-1, (uint8_t)curRepeat,
                                  UnaryRepeatParams(1, 1, 8, 8));
                PipeBarrier<PIPE_V>();
                if (subBlockNum > 1) {
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID4);
                }
                ReduceSum(calcDstLt, calcLt, curLen);
                Brcb(calcDstU32, calcDstU32, (uint8_t)1, BrcbRepeatParams(0, 0));
                PipeBarrier<PIPE_V>();
            }
#else
            Sub<float, false>(calcLt, calcLt, calcDstLt, maskFull, (uint8_t)curRepeat,
                              BinaryRepeatParams(1, 1, 0, 8, 8, 0));
            PipeBarrier<PIPE_V>();
            Exp<float, false>(calcLt, calcLt, (uint64_t)-1, (uint8_t)curRepeat,
                              UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();
            if (subBlockNum > 1) {
                SetFlag<HardEvent::V_MTE3>(EVENT_ID4);
            }

            if (useV2) {
                ReduceSumV2(calcDstLt, calcLt, curLen);
                PipeBarrier<PIPE_V>();
            } else {
                ReduceSum(calcDstLt, calcLt, curLen);
            }

            Brcb(calcDstU32, calcDstU32, (uint8_t)1, BrcbRepeatParams(0, 0));
            PipeBarrier<PIPE_V>();
#endif

            if (subBlockNum > 1) {
                if (block > 0) {
                    LocalTensor<float> lastMaxLt = maxLt[(block - 1) * calcPad];
                    LocalTensor<float> lastSumLt = sumLt[(block - 1) * calcPad];
#if __NPU_ARCH__ == 3510
                    // The raw running sum sits in sumLt[block] (VF chain) or calcDstLt
                    // (V2 tree + Brcb); fold the max-basis correction into its owner.
                    LocalTensor<float> blkSumLt =
                        (useV2 && !kTailSum) ? sumLt[block * calcPad] : calcDstLt;
                    if (curMaxVal > totalMaxVal) {
                        LocalTensor<float> calcTempLt = calcDstLt[calcPad];
                        Sub<float, false>(calcTempLt, lastMaxLt, totalMaxLt, (uint64_t)-1,
                                          (uint8_t)1, BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                        PipeBarrier<PIPE_V>();
                        Exp<float, false>(calcTempLt, calcTempLt, (uint64_t)-1, (uint8_t)1,
                                          UnaryRepeatParams(1, 1, 8, 8));
                        PipeBarrier<PIPE_V>();
                        Mul<float, false>(calcTempLt, lastSumLt, calcTempLt, (uint64_t)-1,
                                          (uint8_t)1, BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                        PipeBarrier<PIPE_V>();
                        Add<float, false>(blkSumLt, blkSumLt, calcTempLt, (uint64_t)-1, (uint8_t)1,
                                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                        PipeBarrier<PIPE_V>();
                    } else {
                        Add<float, false>(blkSumLt, blkSumLt, lastSumLt, (uint64_t)-1, (uint8_t)1,
                                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                        PipeBarrier<PIPE_V>();
                    }
#else
                    if (curMaxVal > totalMaxVal) {
                        LocalTensor<float> calcTempLt = calcDstLt[calcPad];
                        Sub<float, false>(calcTempLt, lastMaxLt, totalMaxLt, (uint64_t)-1,
                                          (uint8_t)1, BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                        PipeBarrier<PIPE_V>();
                        Exp<float, false>(calcTempLt, calcTempLt, (uint64_t)-1, (uint8_t)1,
                                          UnaryRepeatParams(1, 1, 8, 8));
                        PipeBarrier<PIPE_V>();
                        Mul<float, false>(calcTempLt, lastSumLt, calcTempLt, (uint64_t)-1,
                                          (uint8_t)1, BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                        PipeBarrier<PIPE_V>();
                        Add<float, false>(calcDstLt, calcDstLt, calcTempLt, (uint64_t)-1,
                                          (uint8_t)1, BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                        PipeBarrier<PIPE_V>();
                    } else {
                        Add<float, false>(calcDstLt, calcDstLt, lastSumLt, (uint64_t)-1, (uint8_t)1,
                                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                        PipeBarrier<PIPE_V>();
                    }
#endif
                }
#if __NPU_ARCH__ == 3510
                if (!useV2 || kTailSum) {
                    // The fold above landed in calcDstLt: publish it to the sumLt slot;
                    // non-tail useV2 blocks skip this (SmxSubExpSumVF wrote sumLt[block]).
                    DataCopy(sumLt[block * calcPad], calcDstLt, DataCopyParams(1, 8, 1, 1));
                }
#else
                DataCopy(sumLt[block * calcPad], calcDstLt, DataCopyParams(1, 8, 1, 1));
#endif

                WaitFlag<HardEvent::V_MTE3>(EVENT_ID4);
                CopyUbufToGmAligned(GmView(expBuf + offset),
                                    UbView<float>(calc, MAX_SUB_CONTEXT_SIZE),
                                    curLen * sizeof(float));
            }
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
#if __NPU_ARCH__ == 3510
            if (useV2 && !kTailSum) {
                DataCopy(totalSumLt, sumLt[block * calcPad], DataCopyParams(1, 8, 1, 1));
            } else {
                DataCopy(totalSumLt, calcDstLt, DataCopyParams(1, 8, 1, 1));
            }
#else
            DataCopy(totalSumLt, calcDstLt, DataCopyParams(1, 8, 1, 1));
#endif
            PipeBarrier<PIPE_V>();
        }

        // Fold attnSink into the global sum ONCE with the global max: per-sub-block
        // folding with local maxes would pollute the sink scalar across iterations and
        // inflate the denominator when subBlockNum > 1.
        if (attnSink != nullptr) {
            Sub<float, false>(sinkLt, sinkLt, totalMaxLt, maskFull, (uint8_t)1,
                              BinaryRepeatParams(1, 1, 0, 8, 8, 0));
            PipeBarrier<PIPE_V>();
            Exp<float, false>(sinkLt, sinkLt, (uint64_t)-1, (uint8_t)1,
                              UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();
            Add<float, false>(totalSumLt, totalSumLt, sinkLt, maskFull, (uint8_t)1,
                              BinaryRepeatParams(1, 1, 0, 8, 8, 0));
            PipeBarrier<PIPE_V>();
            Brcb(totalSumU32, totalSumU32, (uint8_t)1, BrcbRepeatParams(0, 0));
            PipeBarrier<PIPE_V>();
        }

        if (subBlockNum > 1) {
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID5);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID5);
        }

        // stage2: exp(x - max(x)) / sum(exp(x - max(x)))
        for (block = 0; block < subBlockNum; block++) {
            uint32_t offset = block * MAX_SUB_CONTEXT_SIZE;
            uint32_t curLen = MAX_SUB_CONTEXT_SIZE;
            uint32_t curRepeat = maxRepeat;
            if (block == subBlockNum - 1) {
                curLen = actualCalcLen - offset;
                curRepeat = DIV_ROUND_UP(curLen, calcPad);
            }

            if (subBlockNum > 1) {
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                CopyGmToUbufAligned(UbView<float>(calc, MAX_SUB_CONTEXT_SIZE),
                                    GmView(expBuf + offset), curLen * sizeof(float));
                SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);

                if (maxFlag[block]) {
                    LocalTensor<float> calcTempLt = calcDstLt[calcPad];
                    Sub<float, false>(calcTempLt, maxLt[block * calcPad], totalMaxLt, (uint64_t)-1,
                                      (uint8_t)1, BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                    PipeBarrier<PIPE_V>();
                    Exp<float, false>(calcTempLt, calcTempLt, (uint64_t)-1, (uint8_t)1,
                                      UnaryRepeatParams(1, 1, 8, 8));
                    PipeBarrier<PIPE_V>();
                    Mul<float, false>(calcLt, calcLt, calcTempLt, maskFull, (uint8_t)curRepeat,
                                      BinaryRepeatParams(1, 1, 0, 8, 8, 0));
                    PipeBarrier<PIPE_V>();
                }
            }

#if __NPU_ARCH__ == 3510
            // dav_c310: vdiv INTRINSIC is the only issue #57 defect (exp exonerated by A/B);
            // GetValue fences the S read. useV2 then normalizes + narrow-packs as one VF.
            const float invTotalSum = 1.0f / totalSumLt.GetValue(0);
            if (useV2) {
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
                asc_vf_call<SmxNormPackVF<Dtype>>(calc, out, invTotalSum, curLen,
                                                  (uint16_t)curRepeat);
                PipeBarrier<PIPE_V>();
            } else {
                Muls<float, false>(calcLt, calcLt, invTotalSum, maskFull, (uint8_t)curRepeat,
                                   UnaryRepeatParams(1, 1, 8, 8));
                PipeBarrier<PIPE_V>();
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
                ConvertOutput(outLt, calcLt, (uint16_t)curRepeat);
            }
#else
            // dav_c220: vdiv is accurate here; keep the broadcast Div and
            // skip the S-pipe scalar read (its implicit pipe dependency has a
            // known 2201 perf cost).
            Div<float, false>(calcLt, calcLt, totalSumLt, maskFull, (uint8_t)curRepeat,
                              BinaryRepeatParams(1, 1, 0, 8, 8, 0));
            PipeBarrier<PIPE_V>();
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
            ConvertOutput(outLt, calcLt, (uint16_t)curRepeat);
#endif
            if (subBlockNum > 1) {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
            }
            PipeBarrier<PIPE_V>();

            if (block == subBlockNum - 1 && calcOutLen > actualCalcLen) {
                if (curLen % pad != 0) {
                    // SetMaskFromHighBit(pad, pad - curLen % pad) inlined; the
                    // full-mask restore re-pins the window for the Level-0
                    // false consumers below.
                    int fillLen = pad - curLen % pad;
                    uint64_t fillMask = ~(((uint64_t)1 << (64 - fillLen % 64)) - 1);
                    uint64_t fillMaskArr[2] = {fillLen > 64 ? fillMask : 0,
                                               fillLen > 64 ? (uint64_t)-1 : fillMask};
                    Duplicate(outLt[ROUND_DOWN(curLen, pad)], Dtype(0), fillMaskArr, (uint8_t)1,
                              (uint16_t)1, (uint8_t)8);
                    set_vector_mask((uint64_t)-1, (uint64_t)-1);
                }
                int last = ROUND_UP(curLen, pad);
                if (calcOutLen - offset > last) {
                    Duplicate<Dtype, false>(outLt[last], Dtype(0), (uint64_t)-1,
                                            (uint8_t)DIV_ROUND_UP(calcOutLen - offset - last, pad),
                                            (uint16_t)1, (uint8_t)8);
                }
                PipeBarrier<PIPE_V>();
                curLen = calcOutLen - offset;
            }

            SetFlag<HardEvent::V_MTE3>(EVENT_ID4);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID4);
            CopyUbufToGmAligned(GmView(buf + (uint64_t)idx * n + offset),
                                UbView<Dtype>(out, MAX_SUB_CONTEXT_SIZE), curLen * sizeof(Dtype));
            SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        }

        if (block < totalSubBlockNum) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
            Duplicate<Dtype, false>(outLt, Dtype(0), (uint64_t)-1,
                                    (uint8_t)DIV_ROUND_UP(MAX_SUB_CONTEXT_SIZE, pad), (uint16_t)1,
                                    (uint8_t)8);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID4);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID4);
        }

        for (; block < totalSubBlockNum; block++) {
            uint32_t offset = block * MAX_SUB_CONTEXT_SIZE;
            uint32_t curLen = MAX_SUB_CONTEXT_SIZE;
            if (block == totalSubBlockNum - 1) {
                curLen = outN - offset;
            }
            CopyUbufToGmAligned(GmView(buf + (uint64_t)idx * n + offset),
                                UbView<Dtype>(out, MAX_SUB_CONTEXT_SIZE), curLen * sizeof(Dtype));
            if (block == totalSubBlockNum - 1) {
                SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
            }
        }
    }
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
}

template <typename Dtype>
inline __aicore__ void RunAivSoftmax(__gm__ Dtype *buf, __gm__ float *expBuf, uint32_t m,
                                     uint32_t n, uint32_t calcLen, uint32_t outN = 0,
                                     bool seqHead = true, uint32_t maskOff = 0,
                                     uint32_t maskStride = 1, bool hasScale = false,
                                     float scale = 1.0f, uint32_t kvOffset = 0, uint32_t topK = 0,
                                     __gm__ int32_t *topkIndices = nullptr, uint32_t winSize = 0,
                                     uint32_t winCalcLen = 0, uint32_t compressRatio = 1,
                                     __gm__ float *attnSink = nullptr, uint32_t swaSegWidth = 0)
{
    RunAivSoftmaxLong<Dtype>(buf, expBuf, m, n, calcLen, outN, seqHead, maskOff, maskStride,
                             hasScale, scale, kvOffset, topK, topkIndices, winSize, winCalcLen,
                             compressRatio, attnSink, swaSegWidth);
}

#else
template <typename Dtype>
inline __aicore__ void RunAivSoftmaxPingPong(
    __gm__ Dtype *buf, uint32_t m, uint32_t n, int calcLen, uint32_t outN = 0, bool seqHead = true,
    uint32_t maskOff = 0, uint32_t maskStride = 1, __gm__ float *maxBuf = nullptr,
    __gm__ float *sumBuf = nullptr, bool hasScale = false, float scale = 1.0f,
    uint32_t kvOffset = 0, uint32_t topK = 0, __gm__ int32_t *topkIndices = nullptr,
    uint32_t winSize = 0, uint32_t winCalcLen = 0, uint32_t compressRatio = 1,
    __gm__ float *attnSink = nullptr, uint32_t swaSegWidth = 0)
{
}
template <typename Dtype>
inline __aicore__ void RunAivSoftmaxLong(
    __gm__ Dtype *buf, __gm__ float *expBuf, int32_t m, uint32_t n, uint32_t calcLen,
    uint32_t outN = 0, bool seqHead = true, uint32_t maskOff = 0, uint32_t maskStride = 1,
    bool hasScale = false, float scale = 1.0f, uint32_t kvOffset = 0, uint32_t topK = 0,
    __gm__ int32_t *topkIndices = nullptr, uint32_t winSize = 0, uint32_t winCalcLen = 0,
    uint32_t compressRatio = 1, __gm__ float *attnSink = nullptr, uint32_t swaSegWidth = 0)
{
}
#endif
#endif
