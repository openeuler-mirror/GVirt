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

#if __DAV_C220_VEC__
// UB budget for RunAivSoftmaxPingPong at the worst-case feature mix (all of
// saveMaxSum / topK / attnSink on simultaneously). Each assert must mirror the
// UB allocation sequence in RunAivSoftmaxPingPong exactly:
//   in[2] + out[2]     4 x ROUND_UP(len * sizeof(Dtype), VECTOR_MAX_BYTESIZE)
//   cal (fp32)        ROUND_UP(len * sizeof(float), VECTOR_MAX_BYTESIZE)
//   temp              (DIV_ROUND_UP(len * sizeof(float), VECTOR_MAX_BYTESIZE) / 2)
//                        * VECTOR_MAX_BYTESIZE
//   fixed slots x10    maxOut[2] + sumOut[2] (saveMaxSum) + cmp0 (2 slots) + cmp1
//                        + cmpFp320 + cmpFp321 + sink (attnSink)
//   indices[2] +
//   currIndices       3 x ROUND_UP(topK * sizeof(int32_t), VECTOR_MAX_BYTESIZE)
//   inTopK            ROUND_UP((topK + swaSegWidth) * sizeof(Dtype), VECTOR_MAX_BYTESIZE)
//   indicesFp32       ROUND_UP(topK * sizeof(float), VECTOR_MAX_BYTESIZE)
//   topkMask[2]       2 x ROUND_UP(topK / 8, VECTOR_MAX_BYTESIZE)
//
// len = MAX(outN, topK + swaSegWidth), and BOTH terms can dominate:
//   - no-SWA paths (flash_attention / flash_mla_v2 / mla_v2): outN is the
//     row, host-checked against MAX_SOFTMAX_PINGPONG_LEN (the flash/mla
//     entries check the tile / maxSeqLen); swaSegWidth = 0. The standalone
//     softmax op is caller-routed (softmax vs softmax_long) and, with topK=0
//     and saveMaxSum off, affords wider rows than this all-features bound.
//   - SWA paths: outN = swaSegWidth + compress width and dominates whenever
//     the compress width exceeds topK (always, for cxa, whose topK path
//     requires ncCalcLen > indexTopK; flash_cxa tile 0 whenever the compress
//     tile is wider than topK). The row outN <= MAX_SOFTMAX_PINGPONG_LEN is
//     enforced by XliteOpFlashCXA (swaSegWidth + tileSizeOfCachedKV) for
//     flash_cxa and by the Python layer for cxa (tests/kernels/cxa.py,
//     max_row check); swaSegWidth <= MAX_SWA_SEG_WIDTH is enforced by
//     XliteOpCXA / XliteOpFlashCXA.
// Both scenarios are therefore asserted at len = MAX_SOFTMAX_PINGPONG_LEN
// (the guard below keeps the topK + swaSegWidth term inside the same bound);
// they differ only in inTopK (topK vs topK + MAX_SWA_SEG_WIDTH).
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

    set_atomic_none();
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
    // Mask sizing: vcmpvs writes DIV_ROUND_UP(topK,64) x 8 B, the hit-block loop
    // reads up to DIV_ROUND_UP(topK,128) x 16 B, and vand works in
    // SOFTMAX_MASK_CHUNK-slot (256 B) repeats. Round topK up to the vand
    // granularity so a kpool-widened topK (e.g. 2176) cannot overflow the
    // 256 B a plain topK/8 would give.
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

    if (topK > 0) {
        vector_dup(cmp0, kvOffset / compressRatio, 1, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);
        vconv_s322f32(cmpFp320, cmp0, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }

    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
    for (int idx = 0; idx < m; ++idx) {
        uint32_t seqIdx = seqHead ? (idx + maskOff) / maskStride : (idx + maskOff) % maskStride;
        uint32_t headIdx = seqHead ? (idx + maskOff) % maskStride : (idx + maskOff) / maskStride;
        int actualCalcLen = calcLen + seqIdx;
        int causalLen = actualCalcLen / (int)compressRatio;  // 每一行开始mask的位置
        // fold to compress-token units; must run for non-SWA tiles too (flash kvIdx>0 tiles
        // carry a compress segment whose causal len is in compressed, not absolute, tokens).
        if (swaSegWidth > 0 || compressRatio > 1) {
            actualCalcLen = swaSegWidth + causalLen;
        }
        if (actualCalcLen <= 0) {
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2 + curr);
            vector_dup(out[curr], Dtype(0), DIV_ROUND_UP(outN, pad), 1, 1, 8, 0);
            // no max/sum written: Update folds identically and skips this row too.
            pipe_barrier(PIPE_V);

            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            CopyUbufToGmAligned(buf + idx * n, out[curr], outN * sizeof(Dtype));
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2 + curr);
        } else {
            if (actualCalcLen > outN) {
                actualCalcLen = outN;
            }
            if (causalLen > outN - swaSegWidth) {
                causalLen = outN - swaSegWidth;
            }

            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2 + curr);
            CopyGmToUbufAligned(in[curr], buf + idx * n, actualCalcLen * sizeof(Dtype));

            int origActualCalcLen = actualCalcLen;
            // Per-64-slot hit masks, cached during the vgather scan and reused by the scatter
            // loop after softmax, so scatter reads them from scalars instead of slow UB loads.
            // Each topLoop covers 128 slots = 2 x uint64; topK <= MAX_TOPK_RUN_NUM bounds the
            // array.
            constexpr int kMaxMaskEntries = 2 * DIV_ROUND_UP(MAX_TOPK_RUN_NUM, 128);
            uint64_t maskCache[kMaxMaskEntries];
            if (topK > 0) {
                CopyGmToUbufAligned(indices[curr], topkIndices + seqIdx * topK,
                                    topK * sizeof(int32_t));
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

                vector_dup(cmp1, kvOffset / compressRatio + causalLen, 1, 1, 1, 8, 0);
                vector_dup(inTopK, minDtype, DIV_ROUND_UP(swaSegWidth + topK, pad), 1, 1, 8, 0);
                pipe_barrier(PIPE_V);
                vconv_s322f32(cmpFp321, cmp1, 1, 1, 1, 8, 8);
                set_flag(PIPE_V, PIPE_S, EVENT_ID0);

                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                vconv_s322f32(indicesFp32, indices[curr], indicesRepeat, 1, 1, 8, 8);
                vsub(currIndices, indices[curr], cmp0, indicesRepeat, 1, 1, 1, 8, 8, 0);
                pipe_barrier(PIPE_V);
                vmuls(indices[curr], currIndices, 2, indicesRepeat, 1, 1, 8, 8);

                wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                float minIdx = cmpFp320[0];
                float maxIdx = cmpFp321[0];
                set_flag(PIPE_S, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
                vcmpvs_ge(topkMask0, indicesFp32, minIdx, topKCalRepeat, 0, 1, 0, 8);
                vcmpvs_lt(topkMask1, indicesFp32, maxIdx, topKCalRepeat, 0, 1, 0, 8);
                pipe_barrier(PIPE_V);
                vand((__ubuf__ short *)topkMask0, (__ubuf__ short *)topkMask0,
                     (__ubuf__ short *)topkMask1, topKVandRepeat, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                set_flag(PIPE_V, PIPE_S, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_S, EVENT_ID0);

                bool needCalc = false;
                firstHitBlock = -1;
                lastHitBlock = -1;
                uint64_t addrOffset = (uint64_t)(in[curr] + swaSegWidth);
                __ubuf__ Dtype *gatherDst = inTopK + swaSegWidth;
                if (swaSegWidth > 0) {
                    copy_ubuf_to_ubuf(inTopK, in[curr], 0, 1,
                                      DIV_ROUND_UP(swaSegWidth * sizeof(Dtype), BLOCK_SIZE), 1, 1);
                    pipe_barrier(PIPE_V);
                }
                for (int topLoop = 0; topLoop < topKLoopCnt; topLoop++) {
                    uint64_t mask0 = *(__ubuf__ uint64_t *)(topkMask0 + topLoop * 16);
                    uint64_t mask1 = *(__ubuf__ uint64_t *)(topkMask0 + topLoop * 16 + 8);
                    // topK here is the aligned topk stride (host contract), so every
                    // 128-slot topLoop is full. kpool row padding inside the last block
                    // is -1 in GM, which fails both vcmpvs comparisons and yields a zero mask.
                    maskCache[topLoop * 2] = mask0;
                    maskCache[topLoop * 2 + 1] = mask1;
                    __ubuf__ int32_t *indicesOffset = indices[curr] + topLoop * 128;
                    if (mask0 != 0 || mask1 != 0) {
                        set_vector_mask(mask1, mask0);
                        vgather((__ubuf__ uint16_t *)gatherDst + topLoop * 128,
                                (__ubuf__ uint32_t *)indicesOffset, addrOffset, 0, 1);
                        needCalc = true;
                        if (firstHitBlock < 0) {
                            firstHitBlock = topLoop;
                        }
                        lastHitBlock = topLoop;
                    }
                }
                set_vector_mask((uint64_t)-1, (uint64_t)-1);
                pipe_barrier(PIPE_V);
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2 + curr);

                if (!needCalc && swaSegWidth == 0) {
                    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2 + curr);
                    vector_dup(out[curr], Dtype(0), DIV_ROUND_UP(outN, pad), 1, 1, 8, 0);
                    if (saveMaxSum) {
                        vector_dup(maxOut[curr], min, 1, 1, 1, 8, 0);
                        vector_dup(sumOut[curr], float(0), 1, 1, 1, 8, 0);
                    }
                    pipe_barrier(PIPE_V);

                    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                    CopyUbufToGmAligned(buf + idx * n, out[curr], outN * sizeof(Dtype));
                    if (saveMaxSum) {
                        copy_ubuf_to_gm_align_b16(maxBuf + idx, maxOut[curr], 0, 1, sizeof(float),
                                                  0, 0, 0, 0);
                        copy_ubuf_to_gm_align_b16(sumBuf + idx, sumOut[curr], 0, 1, sizeof(float),
                                                  0, 0, 0, 0);
                    }
                    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2 + curr);
                    curr = 1 - curr;
                    continue;
                }
                actualCalcLen = swaSegWidth + topK;
            } else {
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            }
            int repeat = DIV_ROUND_UP(actualCalcLen, calPad);

            __ubuf__ Dtype *softmaxIn = (topK > 0) ? inTopK : in[curr];
            __ubuf__ Dtype *softmaxOut = (topK > 0) ? inTopK : out[curr];

            if constexpr (std::is_same<Dtype, half>::value) {
                vconv_f162f32(cal, softmaxIn, repeat, 1, 1, 8, 4);
            } else {
                vconv_bf162f32(cal, softmaxIn, repeat, 1, 1, 8, 4);
            }
            pipe_barrier(PIPE_V);
            if (topK == 0) {
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2 + curr);
            }

            if (swaSegWidth > 0 && winSize > 0) {
                int actualWinLen = (int)winCalcLen + (int)seqIdx;
                if (actualWinLen > (int)swaSegWidth) {
                    actualWinLen = swaSegWidth;
                }
                if (actualWinLen < (int)swaSegWidth) {
                    // right mask: pad [actualWinLen, swaSegWidth) with min
                    int wstart = actualWinLen / calPad;
                    int wend = DIV_ROUND_UP(swaSegWidth, calPad);
                    int wtail = swaSegWidth % calPad;
                    if (wstart == wend - 1) {
                        int lo = actualWinLen % calPad;
                        int hi = wtail != 0 ? wtail : calPad;
                        SetMaskRange(lo, hi);
                        vector_dup(cal + wstart * calPad, min, 1, 1, 1, 8, 0);
                        set_vector_mask((uint64_t)-1, (uint64_t)-1);
                        pipe_barrier(PIPE_V);
                    } else {
                        for (int w = wstart; w < wend; w++) {
                            if (w == wstart) {
                                SetMaskFromHighBit(calPad, calPad - actualWinLen % calPad);
                                vector_dup(cal + w * calPad, min, 1, 1, 1, 8, 0);
                                set_vector_mask((uint64_t)-1, (uint64_t)-1);
                            } else if (wtail != 0 && w == wend - 1) {
                                SetMask(wtail);
                                vector_dup(cal + w * calPad, min, 1, 1, 1, 8, 0);
                                set_vector_mask((uint64_t)-1, (uint64_t)-1);
                            } else {
                                vector_dup(cal + w * calPad, min, 1, 1, 1, 8, 0);
                            }
                        }
                        pipe_barrier(PIPE_V);
                    }
                }

                // left causal mask: pad columns [0, lEnd) with min
                int lEnd = actualWinLen > (int)winSize ? actualWinLen - (int)winSize : 0;
                int lFull = lEnd / calPad;
                if (lFull > 0) {
                    vector_dup(cal, min, lFull, 1, 1, 8, 0);
                }
                int lRem = lEnd % calPad;
                if (lRem > 0) {
                    SetMask(lRem);
                    vector_dup(cal + lFull * calPad, min, 1, 1, 1, 8, 0);
                    set_vector_mask((uint64_t)-1, (uint64_t)-1);
                }
                if (lEnd > 0) {
                    pipe_barrier(PIPE_V);
                }
            }

            if (hasScale) {
                vmuls(cal, cal, scale, repeat, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
            }

            // max
            ReduceMaxV2(temp, cal, actualCalcLen);
            pipe_barrier(PIPE_V);

            // broadcast一个max标量为一个block大小的向量，避免使用scalar运算
            vbrcb((__ubuf__ uint32_t *)temp, (__ubuf__ uint32_t *)temp, 0, 0, 1);
            pipe_barrier(PIPE_V);

            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2 + curr);
            if (saveMaxSum) {
                copy_ubuf_to_ubuf(maxOut[curr], temp, 0, 1, 1, 1, 1);
                pipe_barrier(PIPE_V);
            }

            if (attnSink != nullptr) {
                set_flag(PIPE_V, PIPE_S, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                *sink = attnSink[headIdx];
                set_flag(PIPE_S, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
            }

            // QK - max
            vsub(cal, cal, temp, repeat, 1, 1, 0, 8, 8, 0);
            if (attnSink != nullptr) {
                vsub(sink, sink, temp, 1, 1, 1, 0, 8, 8, 0);
            }
            pipe_barrier(PIPE_V);

            // EXP = exp(QK-max)
            vexp(cal, cal, repeat, 1, 1, 8, 8);
            if (attnSink != nullptr) {
                vexp(sink, sink, 1, 1, 1, 8, 8);
            }
            pipe_barrier(PIPE_V);

            // s = Reduce_sum(EXP)
            ReduceSumV2(temp, cal, actualCalcLen);
            pipe_barrier(PIPE_V);

            if (attnSink != nullptr) {
                vadd(temp, temp, sink, 1, 1, 1, 0, 8, 8, 0);
                pipe_barrier(PIPE_V);
            }

            if (saveMaxSum) {
                copy_ubuf_to_ubuf(sumOut[curr], temp, 0, 1, 1, 1, 1);
                pipe_barrier(PIPE_V);
            }

            // broadcast一个s = Reduce_sum(EXP)标量为一个block大小的向量，避免使用scalar运算
            vbrcb((__ubuf__ uint32_t *)temp, (__ubuf__ uint32_t *)temp, 0, 0, 1);
            pipe_barrier(PIPE_V);

            vdiv(cal, cal, temp, repeat, 1, 1, 0, 8, 8, 0);
            pipe_barrier(PIPE_V);

            if constexpr (std::is_same<Dtype, half>::value) {
                vconv_f322f16r(softmaxOut, cal, repeat, 1, 1, 4, 8);
            } else {
                vconv_f322bf16r(softmaxOut, cal, repeat, 1, 1, 4, 8);
            }
            pipe_barrier(PIPE_V);

            if (topK > 0) {
                vector_dup(out[curr], Dtype(0), DIV_ROUND_UP(origActualCalcLen, pad), 1, 1, 8, 0);
                pipe_barrier(PIPE_V);
                if (swaSegWidth > 0) {
                    copy_ubuf_to_ubuf(out[curr], softmaxOut, 0, 1,
                                      DIV_ROUND_UP(swaSegWidth * sizeof(Dtype), BLOCK_SIZE), 1, 1);
                    pipe_barrier(PIPE_V);
                }
                __ubuf__ uint16_t *currOut = (__ubuf__ uint16_t *)(out[curr] + swaSegWidth);
                set_flag(PIPE_V, PIPE_S, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_S, EVENT_ID0);

                // Scatter at 64-slot granularity (1 x uint64 mask); vgather's firstHitBlock/
                // lastHitBlock are 128-slot block numbers, so multiply by 2 to align indices.
                // Round up (not >>6) so the partial last group of a non-64-multiple topK
                // (kpool-widened rows) still gets scattered.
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
                set_flag(PIPE_S, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
                actualCalcLen = origActualCalcLen;
            }

            if (outN > actualCalcLen) {
                if (actualCalcLen % pad != 0) {
                    SetMaskFromHighBit(pad, pad - actualCalcLen % pad);
                    vector_dup(out[curr] + ROUND_DOWN(actualCalcLen, pad), Dtype(0), 1, 1, 1, 8, 0);
                    set_vector_mask((uint64_t)-1, (uint64_t)-1);
                }
                int last = ROUND_UP(actualCalcLen, pad);
                if (outN > last) {
                    vector_dup(out[curr] + last, Dtype(0), DIV_ROUND_UP(outN - last, pad), 1, 1, 8,
                               0);
                }
                pipe_barrier(PIPE_V);
            }

            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            CopyUbufToGmAligned(buf + idx * n, out[curr], outN * sizeof(Dtype));
            if (saveMaxSum) {
                copy_ubuf_to_gm_align_b16(maxBuf + idx, maxOut[curr], 0, 1, sizeof(float), 0, 0, 0,
                                          0);
                copy_ubuf_to_gm_align_b16(sumBuf + idx, sumOut[curr], 0, 1, sizeof(float), 0, 0, 0,
                                          0);
            }
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2 + curr);
        }
        curr = 1 - curr;
    }
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
}

/*
 * Online Softmax Update Function - Incremental computation for Flash Attention
 *
 * Background:
 * In Flash Attention, when the KV sequence length exceeds the capacity for single-pass softmax
 * computation, the sequence must be processed in chunks. This function implements the online
 * softmax algorithm to incrementally merge results from multiple KV chunks.
 *
 * Online Softmax Algorithm:
 * The algorithm maintains running statistics (max and sum) across chunks to enable numerically
 * stable incremental updates. For each new chunk:
 *
 *   1. new_max = max(max_prev, max_curr)
 *   2. scale_prev = exp(max_prev - new_max)
 *   3. scale_curr = exp(max_curr - new_max)
 *   4. new_sum = sum_prev * scale_prev + sum_curr * scale_curr
 *   5. new_sv = sv_prev * scale_prev + sv_curr * scale_curr
 *
 * When processing the final chunk, the accumulated result is normalized by dividing by new_sum.
 *
 * Parameters:
 *   @param currSv      GM pointer to current chunk's softmax-weighted values (softmax * v_curr)
 *   @param currMax     GM pointer to current chunk's local maximum values
 *   @param currSum     GM pointer to current chunk's sum of exponentials
 *                      sum(exp(x_curr - local_max_curr))
 *   @param output      GM pointer to accumulated output (also serves as sv_prev for next merge)
 *   @param lastMax     GM pointer to global maximum statistics across all processed chunks
 *   @param lastSum     GM pointer to global sum statistics across all processed chunks
 *   @param m           Number of query rows to process in this batch
 *   @param nHeads      Number of query attention heads
 *   @param headSize    Dimension of each attention head
 *   @param isFirstKvTile Flag indicating if this is the first KV chunk
 *   @param actualCalcSoftmaxLen Base length for softmax computation (adjusted by causal mask)
 *   @param seqHead     currSv/currMax/currSum format; true: (seq, head); false: (head, seq)
 *   @param maskOff     Offset for causal mask calculation
 *   @param maskStride  Stride for causal mask calculation
 *
 * Implementation Details:
 *   - Uses Ping-Pong buffering (double buffering) for pipeline parallelism
 *   - Allocates UB buffers for: sv_prev, sv_curr, sv_out, max/sum statistics, scale factors
 *   - Employs event-based synchronization between pipeline stages (MTE2, V, MTE3)
 *   - Converts Dtype (half/bfloat16) to float32 for numerical precision in computation
 *   - Supports both aligned and unaligned memory access patterns
 *
 * Pipeline Stages:
 *   - MTE2: Memory transfer from GM to UB (load data)
 *   - V: Vector computation (softmax update operations)
 *   - MTE3: Memory transfer from UB to GM (store results)
 *
 * Event IDs Usage:
 *   - EVENT_ID0/1: Ping-Pong sync for input buffer loads
 *   - EVENT_ID2/3: Ping-Pong sync for output buffer stores
 *   - EVENT_ID4/5: GM read/write synchronization for first chunk path
 *   - EVENT_ID6: V<->S sync around the newSum scalar read in Step 10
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
    set_atomic_none();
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

    // Pipeline synchronization initialization using event flags
    // These flags coordinate between different pipeline stages to ensure correct execution order
    // EVENT_ID0/1: Ping-Pong sync for input buffer loads (MTE2 waits for V to finish)
    // EVENT_ID2/3: Ping-Pong sync for output buffer stores (V waits for MTE3 to finish)
    // EVENT_ID4/5: GM read/write synchronization for first chunk fast path
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID4);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);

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
        int causalLen = actualCalcLen / (int)compressRatio;  // 每一行开始mask的位置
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
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID4 + curr);
            CopyGmToUbufAligned(svCurrUb[curr], currSv + mIdx * headSize, headSize * sizeof(Dtype));
            copy_gm_to_ubuf_align_b16(maxCurrUb[curr], currMax + mIdx, 0, 1, sizeof(float), 0, 0, 0,
                                      0);
            copy_gm_to_ubuf_align_b16(sumCurrUb[curr], currSum + mIdx, 0, 1, sizeof(float), 0, 0, 0,
                                      0);

            set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID4 + curr);
            wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID4 + curr);

            // Store current results directly to output (first chunk initialization)
            CopyUbufToGmAligned(output + offset * headSize, svCurrUb[curr],
                                headSize * sizeof(Dtype));
            copy_ubuf_to_gm_align_b16(lastMax + offset, maxCurrUb[curr], 0, 1, sizeof(float), 0, 0,
                                      0, 0);
            copy_ubuf_to_gm_align_b16(lastSum + offset, sumCurrUb[curr], 0, 1, sizeof(float), 0, 0,
                                      0, 0);
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID4 + curr);
        } else {
            // Non-first chunk: merge with previous results using online softmax algorithm
            // Step 1: Load previous and current statistics from GM
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0 + curr);
            copy_gm_to_ubuf_align_b16(maxPrevUb[curr], lastMax + offset, 0, 1, sizeof(float), 0, 0,
                                      0, 0);
            copy_gm_to_ubuf_align_b16(sumPrevUb[curr], lastSum + offset, 0, 1, sizeof(float), 0, 0,
                                      0, 0);
            copy_gm_to_ubuf_align_b16(maxCurrUb[curr], currMax + mIdx, 0, 1, sizeof(float), 0, 0, 0,
                                      0);
            copy_gm_to_ubuf_align_b16(sumCurrUb[curr], currSum + mIdx, 0, 1, sizeof(float), 0, 0, 0,
                                      0);
            // Step 2: Load previous and current sv values
            CopyGmToUbufAligned(svPrevUb[curr], output + offset * headSize,
                                headSize * sizeof(Dtype));
            CopyGmToUbufAligned(svCurrUb[curr], currSv + mIdx * headSize, headSize * sizeof(Dtype));
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0 + curr);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0 + curr);

            // Step 3: Compute new_max = max(max_prev, max_curr)
            vmax(newMaxUb, maxPrevUb[curr], maxCurrUb[curr], 1, 1, 1, 1, 8, 8, 1);
            pipe_barrier(PIPE_V);

            // Step 4: Compute scale_prev = exp(max_prev - new_max)
            // Step 5: Compute scale_curr = exp(max_curr - new_max)
            vsub(scalePrevUb, maxPrevUb[curr], newMaxUb, 1, 1, 1, 1, 8, 8, 1);
            vsub(scaleCurrUb, maxCurrUb[curr], newMaxUb, 1, 1, 1, 1, 8, 8, 1);
            pipe_barrier(PIPE_V);
            vexp(scalePrevUb, scalePrevUb, 1, 1, 1, 8, 8);
            vexp(scaleCurrUb, scaleCurrUb, 1, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);

            // Step 6: Compute new_sum = sum_prev * scale_prev + sum_curr * scale_curr
            vmul(tempUb, sumPrevUb[curr], scalePrevUb, 1, 1, 1, 1, 8, 8, 1);
            vmul(newSumUb, sumCurrUb[curr], scaleCurrUb, 1, 1, 1, 1, 8, 8, 1);
            vbrcb((__ubuf__ uint32_t *)sumPrevCalUb, (__ubuf__ uint32_t *)sumPrevUb[curr], 0, 0, 1);
            vbrcb((__ubuf__ uint32_t *)sumCurrCalUb, (__ubuf__ uint32_t *)sumCurrUb[curr], 0, 0, 1);
            if constexpr (std::is_same<Dtype, half>::value) {
                vconv_f162f32(svPrevFloatUb, svPrevUb[curr], repeat, 1, 1, 8, 4);
                vconv_f162f32(svCurrFloatUb, svCurrUb[curr], repeat, 1, 1, 8, 4);
            } else {
                vconv_bf162f32(svPrevFloatUb, svPrevUb[curr], repeat, 1, 1, 8, 4);
                vconv_bf162f32(svCurrFloatUb, svCurrUb[curr], repeat, 1, 1, 8, 4);
            }
            pipe_barrier(PIPE_V);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0 + curr);

            vadd(newSumUb, newSumUb, tempUb, 1, 1, 1, 1, 8, 8, 1);
            // sv_prev = sv_prev * sum_prev, sv_curr *= sum_curr
            vbrcb((__ubuf__ uint32_t *)scalePrevUb, (__ubuf__ uint32_t *)scalePrevUb, 0, 0, 1);
            vbrcb((__ubuf__ uint32_t *)scaleCurrUb, (__ubuf__ uint32_t *)scaleCurrUb, 0, 0, 1);
            pipe_barrier(PIPE_V);
            vmul(svPrevFloatUb, svPrevFloatUb, sumPrevCalUb, repeat, 1, 1, 0, 8, 8, 0);
            vmul(svCurrFloatUb, svCurrFloatUb, sumCurrCalUb, repeat, 1, 1, 0, 8, 8, 0);
            vbrcb((__ubuf__ uint32_t *)newSumUb, (__ubuf__ uint32_t *)newSumUb, 0, 0, 1);
            pipe_barrier(PIPE_V);

            // Step 8: Apply scale factors to sv values
            // sv_prev *= scale_prev, sv_curr *= scale_curr
            vmul(svPrevFloatUb, svPrevFloatUb, scalePrevUb, repeat, 1, 1, 0, 8, 8, 0);
            vmul(svCurrFloatUb, svCurrFloatUb, scaleCurrUb, repeat, 1, 1, 0, 8, 8, 0);
            pipe_barrier(PIPE_V);

            // Step 9: Merge scaled values: sv_out = sv_prev + sv_curr
            vadd(svOutFloatUb, svPrevFloatUb, svCurrFloatUb, repeat, 1, 1, 1, 8, 8, 8);

            // Step 10: Normalize by new_sum (always performed for numerical stability)
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2 + curr);
            copy_ubuf_to_ubuf(newMaxOutUb[curr], newMaxUb, 0, 1, 1, 1, 1);
            vbrcb((__ubuf__ uint32_t *)newSumOutUb[curr], (__ubuf__ uint32_t *)newSumUb, 0, 0, 1);
            pipe_barrier(PIPE_V);
            // newSumOutUb is written on PIPE_V; the scalar read below runs on
            // PIPE_S. Sync V->S before the read and S->V after it.
            set_flag(PIPE_V, PIPE_S, EVENT_ID6);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
            // First element of the vbrcb broadcast above.
            float newSumScalar = newSumOutUb[curr][0];
            bool zeroSum = (newSumScalar == 0.0f) || (newSumScalar != newSumScalar);
            set_flag(PIPE_S, PIPE_V, EVENT_ID6);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID6);
            // All tiles missed: newSum is 0 (or NaN), vdiv would produce 0/0.
            // Emit 0 so the next hit tile starts from a clean lastSum.
            if (zeroSum) {
                vector_dup(svOutFloatUb, float(0), repeat, 1, 1, 8, 0);
                // Only [0] is consumed, by the Step 12 lastSum store.
                vector_dup(newSumOutUb[curr], float(0), 1, 1, 1, 8, 0);
                pipe_barrier(PIPE_V);
            } else {
                vdiv(svOutFloatUb, svOutFloatUb, newSumOutUb[curr], repeat, 1, 1, 0, 8, 8, 0);
                pipe_barrier(PIPE_V);
            }

            // Step 11: Convert result back from float32 to Dtype
            if constexpr (std::is_same<Dtype, half>::value) {
                vconv_f322f16r(svOutUb[curr], svOutFloatUb, repeat, 1, 1, 4, 8);
            } else {
                vconv_f322bf16r(svOutUb[curr], svOutFloatUb, repeat, 1, 1, 4, 8);
            }
            pipe_barrier(PIPE_V);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2 + curr);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2 + curr);

            // Step 12: Write merged output to GM
            CopyUbufToGmAligned(output + offset * headSize, svOutUb[curr],
                                headSize * sizeof(Dtype));
            copy_ubuf_to_gm_align_b16(lastMax + offset, newMaxOutUb[curr], 0, 1, sizeof(float), 0,
                                      0, 0, 0);
            copy_ubuf_to_gm_align_b16(lastSum + offset, newSumOutUb[curr], 0, 1, sizeof(float), 0,
                                      0, 0, 0);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2 + curr);
        }

        // Toggle Ping-Pong buffer index for next iteration
        curr = 1 - curr;
    }

    // Final synchronization: wait for all pending pipeline operations to complete
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID4);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
}

/*
 * UB capacity (192KB), mirroring the UB allocation sequence below exactly:
 *   in + out + calc   (VECTOR_MAX_REPEAT - 1) * VECTOR_MAX_BYTESIZE * 2
 *   calcDst           VECTOR_MAX_BYTESIZE * DIV_ROUND_UP(VECTOR_MAX_REPEAT - 1, calcPad)
 *   max + sum         VECTOR_MAX_BYTESIZE * (subBlockNum + 1) * 2
 *   sink              VECTOR_MAX_BYTESIZE (attnSink != nullptr only)
 * Without attnSink the budget is exactly UB_SIZE at subBlockNum = 127:
 *   float16_t or bfloat16_t: subBlockNum <= 127, n <= 2064512
 * With attnSink (cxa) the extra slot leaves no room at 127:
 *   float16_t or bfloat16_t: subBlockNum <= 126, n <= 2048256
 */
// RunAivSoftmaxLong's UB layout, single-sourced: the function body allocates
// through this plan; fused consumers (MLAV2::LayoutAivFusedUb) take .total as
// their softmax-region watermark instead of hand-kept constants.
// total depends only on (maxSubCtx, sizeof(Dtype), totalSubBlockNum, hasSink);
// calcDst halves the repeat budget in the V2 scatter form (two 32B outs/rep).
struct SoftmaxLongUbPlan {
    uint32_t inOff;
    uint32_t outOff;
    uint32_t calcOff;
    uint32_t calcDstOff;
    uint32_t maxOff;
    uint32_t sumOff;
    uint32_t sinkOff;
    uint32_t total;
};

template <typename Dtype>
inline __aicore__ SoftmaxLongUbPlan PlanSoftmaxLongUb(uint32_t maxSubCtx, uint32_t totalSubBlockNum,
                                                      bool hasSink)
{
    constexpr uint32_t calcPad = VECTOR_MAX_BYTESIZE / (uint32_t)sizeof(float);
    SoftmaxLongUbPlan p{};
    p.inOff = 0;
    p.outOff = p.inOff + maxSubCtx * (uint32_t)sizeof(Dtype);
    p.calcOff = p.outOff + maxSubCtx * (uint32_t)sizeof(Dtype);
    p.calcDstOff = p.calcOff + maxSubCtx * (uint32_t)sizeof(float);
    p.maxOff =
        p.calcDstOff + (totalSubBlockNum <= 65
                            ? (VECTOR_MAX_REPEAT - 1) / 2 * VECTOR_MAX_BYTESIZE
                            : DIV_ROUND_UP(VECTOR_MAX_REPEAT - 1, calcPad) * VECTOR_MAX_BYTESIZE);
    p.sumOff = p.maxOff + (totalSubBlockNum + 1) * VECTOR_MAX_BYTESIZE;
    p.sinkOff = p.sumOff + (totalSubBlockNum + 1) * VECTOR_MAX_BYTESIZE;
    p.total = p.sinkOff + (hasSink ? VECTOR_MAX_BYTESIZE : 0);
    return p;
}

template <typename Dtype>
inline __aicore__ void RunAivSoftmaxLong(
    __gm__ Dtype *buf, __gm__ float *expBuf, int32_t m, uint32_t n, uint32_t calcLen,
    uint32_t outN = 0, bool seqHead = true, uint32_t maskOff = 0, uint32_t maskStride = 1,
    bool hasScale = false, float scale = 1.0f, uint32_t kvOffset = 0, uint32_t topK = 0,
    __gm__ int32_t *topkIndices = nullptr, uint32_t winSize = 0, uint32_t winCalcLen = 0,
    uint32_t compressRatio = 1, __gm__ float *attnSink = nullptr, uint32_t swaSegWidth = 0,
    uint32_t maxSubContextSize = 0)
{
    set_atomic_none();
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
    const uint32_t MAX_SUB_CONTEXT_SIZE =
        maxSubContextSize > 0 ? MIN(maxSubContextSize, maxRepeat * calcPad) : maxRepeat * calcPad;
    uint32_t totalSubBlockNum = DIV_ROUND_UP(outN, MAX_SUB_CONTEXT_SIZE);

    auto ub = PlanSoftmaxLongUb<Dtype>(MAX_SUB_CONTEXT_SIZE, totalSubBlockNum, attnSink != nullptr);
    auto *in = reinterpret_cast<__ubuf__ Dtype *>((uintptr_t)ub.inOff);
    auto *out = reinterpret_cast<__ubuf__ Dtype *>((uintptr_t)ub.outOff);
    __ubuf__ float *calc = reinterpret_cast<__ubuf__ float *>((uintptr_t)ub.calcOff);
    __ubuf__ float *calcDst = reinterpret_cast<__ubuf__ float *>((uintptr_t)ub.calcDstOff);
    auto *max = reinterpret_cast<__ubuf__ float *>((uintptr_t)ub.maxOff);
    auto *sum = reinterpret_cast<__ubuf__ float *>((uintptr_t)ub.sumOff);
    __ubuf__ float *sink = reinterpret_cast<__ubuf__ float *>((uintptr_t)ub.sinkOff);
    int useV2 = totalSubBlockNum <= 65 ? 1 : 0;

    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);  // for MTE2 in
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);  // for MTE2 calc
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);  // for V calc
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);  // for V out
    for (int idx = 0; idx < m; idx++) {
        uint32_t seqIdx = seqHead ? (idx + maskOff) / maskStride : (idx + maskOff) % maskStride;
        uint32_t headIdx = seqHead ? (idx + maskOff) % maskStride : (idx + maskOff) / maskStride;
        int actualCalcLen = calcLen + seqIdx;
        int causalLen = actualCalcLen / (int)compressRatio;  // 每一行开始mask的位置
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
        if (attnSink) {
            set_flag(PIPE_V, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
            *sink = attnSink[headIdx];
            set_flag(PIPE_S, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        }

        // stage1: max(x) & sum(exp(x - max(x)))
        uint32_t subBlockNum = DIV_ROUND_UP(actualCalcLen, MAX_SUB_CONTEXT_SIZE);
        auto *totalMax = max + subBlockNum * calcPad;
        auto *totalSum = sum + subBlockNum * calcPad;
        __gm__ Dtype *curBuf = buf + idx * n;
        bool maxFlag[128] = {false};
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

            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            CopyGmToUbufAligned(in, curBuf + offset, curLen * sizeof(Dtype));
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);

            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            if constexpr (std::is_same<Dtype, bfloat16_t>::value) {
                vconv_bf162f32(calc, in, curRepeat, 1, 1, 8, 4);
            } else {
                vconv_f162f32(calc, in, curRepeat, 1, 1, 8, 4);
            }
            pipe_barrier(PIPE_V);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);

            // winSize == 0 (compress-only attention) has no SWA segment: swaSegWidth == 0
            // and actualCaclWinLen == 0, so both masks below are no-ops.
            if (block == 0 && winSize > 0) {
                // Right causal mask: pad columns [actualCaclWinLen, swaSegWidth) with -inf.
                if (actualCaclWinLen < (int)swaSegWidth) {
                    int wstart = actualCaclWinLen / calcPad;
                    int wend = DIV_ROUND_UP(swaSegWidth, calcPad);
                    int wtail = swaSegWidth % calcPad;
                    if (wstart == wend - 1) {
                        int lo = actualCaclWinLen % calcPad;
                        int hi = wtail != 0 ? wtail : calcPad;
                        SetMaskRange(lo, hi);
                        vector_dup(calc + wstart * calcPad, min, 1, 1, 1, 8, 0);
                        set_vector_mask((uint64_t)-1, (uint64_t)-1);
                        pipe_barrier(PIPE_V);
                    } else {
                        for (int w = wstart; w < wend; w++) {
                            if (w == wstart) {
                                SetMaskFromHighBit(calcPad, calcPad - actualCaclWinLen % calcPad);
                                vector_dup(calc + w * calcPad, min, 1, 1, 1, 8, 0);
                                set_vector_mask((uint64_t)-1, (uint64_t)-1);
                            } else if (wtail != 0 && w == wend - 1) {
                                SetMask(wtail);
                                vector_dup(calc + w * calcPad, min, 1, 1, 1, 8, 0);
                                set_vector_mask((uint64_t)-1, (uint64_t)-1);
                            } else {
                                vector_dup(calc + w * calcPad, min, 1, 1, 1, 8, 0);
                            }
                        }
                        pipe_barrier(PIPE_V);
                    }
                }

                // Left causal mask: pad columns [0, lEnd) with -inf.
                int lEnd = actualCaclWinLen > (int)winSize ? actualCaclWinLen - (int)winSize : 0;
                int lFull = lEnd / calcPad;
                if (lFull > 0) {
                    vector_dup(calc, min, lFull, 1, 1, 8, 0);
                }
                int lRem = lEnd % calcPad;
                if (lRem > 0) {
                    SetMask(lRem);
                    vector_dup(calc + lFull * calcPad, min, 1, 1, 1, 8, 0);
                    set_vector_mask((uint64_t)-1, (uint64_t)-1);
                }
                if (lEnd > 0) {
                    pipe_barrier(PIPE_V);
                }
            }

            if (hasScale) {
                vmuls(calc, calc, scale, curRepeat, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
            }

            if (useV2) {
                ReduceMaxV2(calcDst, calc, curLen);
                pipe_barrier(PIPE_V);
            } else {
                ReduceMax(calcDst, calc, curLen);
            }

            vbrcb((__ubuf__ uint32_t *)calcDst, (__ubuf__ uint32_t *)calcDst, 0, 0, 1);

            if (block == 0) {
                // init max[]/sum[] slots for sub-block merge and the trailing
                // totalMax/totalSum scalars; single-block (subBlockNum==1) still needs
                // totalMax saved so attnSink can be folded once after the loop using the
                // global max.
                vector_dup(max, min, subBlockNum + 1, 1, 1, 8, 0);
                vector_dup(sum, float(0), subBlockNum + 1, 1, 1, 8, 0);
            }
            pipe_barrier(PIPE_V);

            if (subBlockNum == 1) {
                // single-block: totalMax = this block's max (== global max)
                copy_ubuf_to_ubuf(totalMax, calcDst, 0, 1, 8, 1, 1);
                pipe_barrier(PIPE_V);
            }

            if (subBlockNum > 1) {
                set_flag(PIPE_V, PIPE_S, EVENT_ID2);
                wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
                curMaxVal = *calcDst;
                totalMaxVal = *totalMax;
                auto *curMax = max + block * calcPad;
                if (curMaxVal > totalMaxVal) {
                    for (int i = 0; i < block; i++) {
                        maxFlag[i] = 1;
                    }
                    copy_ubuf_to_ubuf(curMax, calcDst, 0, 1, 8, 1, 1);
                    copy_ubuf_to_ubuf(totalMax, calcDst, 0, 1, 8, 1, 1);
                } else {
                    copy_ubuf_to_ubuf(curMax, totalMax, 0, 1, 8, 1, 1);
                    copy_ubuf_to_ubuf(calcDst, totalMax, 0, 1, 8, 1, 1);
                    pipe_barrier(PIPE_V);
                }
            }

            vsub(calc, calc, calcDst, curRepeat, 1, 1, 0, 8, 8, 0);
            pipe_barrier(PIPE_V);
            vexp(calc, calc, curRepeat, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            if (subBlockNum > 1) {
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
            }

            if (useV2) {
                ReduceSumV2(calcDst, calc, curLen);
                pipe_barrier(PIPE_V);
            } else {
                ReduceSum(calcDst, calc, curLen);
            }

            vbrcb((__ubuf__ uint32_t *)calcDst, (__ubuf__ uint32_t *)calcDst, 0, 0, 1);
            pipe_barrier(PIPE_V);

            if (subBlockNum > 1) {
                if (block > 0) {
                    auto *lastMax = max + (block - 1) * calcPad;
                    auto *lastSum = sum + (block - 1) * calcPad;
                    if (curMaxVal > totalMaxVal) {
                        auto *calcTemp = calcDst + calcPad;
                        vsub(calcTemp, lastMax, totalMax, 1, 1, 1, 1, 8, 8, 1);
                        pipe_barrier(PIPE_V);
                        vexp(calcTemp, calcTemp, 1, 1, 1, 8, 8);
                        pipe_barrier(PIPE_V);
                        vmul(calcTemp, lastSum, calcTemp, 1, 1, 1, 1, 8, 8, 8);
                        pipe_barrier(PIPE_V);
                        vadd(calcDst, calcDst, calcTemp, 1, 1, 1, 1, 8, 8, 8);
                        pipe_barrier(PIPE_V);
                    } else {
                        vadd(calcDst, calcDst, lastSum, 1, 1, 1, 1, 8, 8, 8);
                        pipe_barrier(PIPE_V);
                    }
                }
                auto *curSum = sum + block * calcPad;
                copy_ubuf_to_ubuf(curSum, calcDst, 0, 1, 8, 1, 1);

                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
                CopyUbufToGmAligned(expBuf + offset, calc, curLen * sizeof(float));
            }
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            copy_ubuf_to_ubuf(totalSum, calcDst, 0, 1, 8, 1, 1);
            pipe_barrier(PIPE_V);
        }

        // Fold attnSink into the global sum ONCE using the global max (totalMax).
        // Previously sink was folded per sub-block inside the loop: sink was subtracted
        // by each block's local max (polluting the scalar across iterations) and its exp
        // added to every block's partial sum, so the denominator was inflated and the
        // max reference was wrong -- intermittently corrupting rows where subBlockNum>1.
        if (attnSink) {
            vsub(sink, sink, totalMax, 1, 1, 1, 0, 8, 8, 0);
            pipe_barrier(PIPE_V);
            vexp(sink, sink, 1, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(totalSum, totalSum, sink, 1, 1, 1, 0, 8, 8, 0);
            pipe_barrier(PIPE_V);
            vbrcb((__ubuf__ uint32_t *)totalSum, (__ubuf__ uint32_t *)totalSum, 0, 0, 1);
            pipe_barrier(PIPE_V);
        }

        if (subBlockNum > 1) {
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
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
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
                CopyGmToUbufAligned(calc, expBuf + offset, curLen * sizeof(float));
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);

                if (maxFlag[block]) {
                    auto *calcTemp = calcDst + calcPad;
                    auto *curMax = max + block * calcPad;
                    vsub(calcTemp, curMax, totalMax, 1, 1, 1, 1, 8, 8, 1);
                    pipe_barrier(PIPE_V);
                    vexp(calcTemp, calcTemp, 1, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                    vmul(calc, calc, calcTemp, curRepeat, 1, 1, 0, 8, 8, 0);
                    pipe_barrier(PIPE_V);
                }
            }

            vdiv(calc, calc, totalSum, curRepeat, 1, 1, 0, 8, 8, 0);
            pipe_barrier(PIPE_V);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
            if constexpr (std::is_same<Dtype, bfloat16_t>::value) {
                vconv_f322bf16r(out, calc, curRepeat, 1, 1, 4, 8);
            } else {
                vconv_f322f16r(out, calc, curRepeat, 1, 1, 4, 8);
            }
            if (subBlockNum > 1) {
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
            }
            pipe_barrier(PIPE_V);

            if (block == subBlockNum - 1 && calcOutLen > actualCalcLen) {
                if (curLen % pad != 0) {
                    SetMaskFromHighBit(pad, pad - curLen % pad);
                    vector_dup(out + ROUND_DOWN(curLen, pad), Dtype(0), 1, 1, 1, 8, 0);
                    set_vector_mask((uint64_t)-1, (uint64_t)-1);
                }
                int last = ROUND_UP(curLen, pad);
                if (calcOutLen - offset > last) {
                    vector_dup(out + last, Dtype(0), DIV_ROUND_UP(calcOutLen - offset - last, pad),
                               1, 1, 8, 0);
                }
                pipe_barrier(PIPE_V);
                curLen = calcOutLen - offset;
            }

            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
            CopyUbufToGmAligned(curBuf + offset, out, curLen * sizeof(Dtype));
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
        }

        if (block < totalSubBlockNum) {
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
            vector_dup(out, Dtype(0), DIV_ROUND_UP(MAX_SUB_CONTEXT_SIZE, pad), 1, 1, 8, 0);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
        }

        for (; block < totalSubBlockNum; block++) {
            uint32_t offset = block * MAX_SUB_CONTEXT_SIZE;
            uint32_t curLen = MAX_SUB_CONTEXT_SIZE;
            if (block == totalSubBlockNum - 1) {
                curLen = outN - offset;
            }
            CopyUbufToGmAligned(curBuf + offset, out, curLen * sizeof(Dtype));
            if (block == totalSubBlockNum - 1) {
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
            }
        }
    }
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
}

template <typename Dtype>
inline __aicore__ void RunAivSoftmax(__gm__ Dtype *buf, __gm__ float *expBuf, uint32_t m,
                                     uint32_t n, uint32_t calcLen, uint32_t outN = 0,
                                     bool seqHead = true, uint32_t maskOff = 0,
                                     uint32_t maskStride = 1, bool hasScale = false,
                                     float scale = 1.0f, uint32_t kvOffset = 0, uint32_t topK = 0,
                                     __gm__ int32_t *topkIndices = nullptr, uint32_t winSize = 0,
                                     uint32_t winCalcLen = 0, uint32_t compressRatio = 1,
                                     __gm__ float *attnSink = nullptr, uint32_t swaSegWidth = 0,
                                     uint32_t maxSubContextSize = 0)
{
    RunAivSoftmaxLong<Dtype>(buf, expBuf, m, n, calcLen, outN, seqHead, maskOff, maskStride,
                             hasScale, scale, kvOffset, topK, topkIndices, winSize, winCalcLen,
                             compressRatio, attnSink, swaSegWidth, maxSubContextSize);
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
    __gm__ Dtype *buf, __gm__ float *expBuf, uint32_t m, uint32_t n, uint32_t calcLen,
    uint32_t outN = 0, bool seqHead = true, uint32_t maskOff = 0, uint32_t maskStride = 1,
    bool hasScale = false, float scale = 1.0f, uint32_t kvOffset = 0, uint32_t topK = 0,
    __gm__ int32_t *topkIndices = nullptr, uint32_t winSize = 0, uint32_t winCalcLen = 0,
    uint32_t compressRatio = 1, __gm__ float *attnSink = nullptr, uint32_t swaSegWidth = 0,
    uint32_t maxSubContextSize = 0)
{
}
#endif
#endif
