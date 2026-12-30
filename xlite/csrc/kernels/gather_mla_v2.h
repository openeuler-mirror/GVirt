/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 */
#pragma once
#include "kernel_macro.h"
#include "kernel_param.h"
#include "kernel_operator.h"
#include "softmax_smx_vf.h"
// #define XLITE_KERNEL_DEBUG
#include "debug.h"
#include "mla_aic_helper.h"
#include "gather_sparse_kv_cache.h"

// XLITE_GATHER_MLA_ROW_TILE / XLITE_GATHER_MLA_TILE_WS_PHASES come from op.h;
// redefined here so the header compiles standalone (keep in sync). The tile workspace is
// triple-buffered: gather writes tile N into phase N%3, QK reads one step behind, deferred
// SV two behind — 2 phases would collide. Each phase holds ROW_TILE*block_num rows, row r
// of group g at r*block_num + block_idx — groups never alias.
#ifndef XLITE_GATHER_MLA_ROW_TILE
#define XLITE_GATHER_MLA_ROW_TILE 1
#endif
#ifndef XLITE_GATHER_MLA_TILE_WS_PHASES
#define XLITE_GATHER_MLA_TILE_WS_PHASES 3
#endif

// Cross-core flag ids of the fused pipeline; all inner-group mode=2
// (AIC:AIV=1:2), owned here:
#define MLA_DENSE_FLAG_QK_DONE 0  // AIC->AIV: one QK done (per row)
#define MLA_DENSE_FLAG_SM_DONE 1  // AIV->AIC: one softmax done (per row tile)
// AIV->AIC: gather of one row tile done (set once the tile's gather MTE3
// retires; the CUBE half waits it before the tile's QK, so the AIC never
// reads an ungathered workspace row).
#define MLA_DENSE_FLAG_GATHER 2

// Row base of the tile whose first row is batch-local token firstIdx, on the triple-
// buffered dense workspace: -block_idx disambiguates MIX groups, wsPhase selects the
// phase. Shared by the AIC read side and the AIV gather side so they cannot drift.
__aicore__ inline int32_t MlaTileWsRowBase(int32_t queryStart, uint32_t firstIdx, uint32_t wsPhase)
{
    uint32_t tileWsRows = XLITE_GATHER_MLA_ROW_TILE * block_num;
    return queryStart + (int32_t)firstIdx - (int32_t)block_idx - (int32_t)(wsPhase * tileWsRows);
}

// Private capped copy of softmax_attn_aiv.h's RunAivSoftmaxLong: that header is
// inlined into the mla_v2/attention/cxa hot-kernel TUs, where any text edit
// re-rolls codegen (3-4% daily, 20261210).
#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)

// RunAivSoftmaxLongCapped's UB layout, single-sourced: the function body allocates
// through this plan; fused consumers (FusionGatherMLAV2::LayoutAivFusedUb)
// take .total as their softmax-region watermark, not hand-kept constants.
// total depends only on (maxSubCtx, sizeof(Dtype), totalSubBlockNum, hasSink);
// calcDst halves the repeat budget in the V2 scatter form (two 32B outs/rep).
// maxSubContextSize is clamped HERE (single point): both the runtime layout
// and the fused-side watermark derive from the same clamped value, so the
// reserved region always matches the actual occupancy.
struct SoftmaxLongUbPlan {
    uint32_t inOff;
    uint32_t outOff;
    uint32_t calcOff;
    uint32_t calcDstOff;
    uint32_t maxOff;
    uint32_t sumOff;
    uint32_t sinkOff;
    uint32_t total;
    uint32_t maxSubCtx;         // clamped per-row sub-context (the MAX_SUB_CONTEXT_SIZE input)
    uint32_t totalSubBlockNum;  // sub-blocks for worstOutN under maxSubCtx
};

template <typename Dtype>
inline __aicore__ SoftmaxLongUbPlan PlanSoftmaxLongUb(uint32_t maxSubContextSize,
                                                      uint32_t worstOutN, bool hasSink)
{
    constexpr uint32_t calcPad = VECTOR_MAX_BYTESIZE / (uint32_t)sizeof(float);
    const uint32_t maxSubCtx = maxSubContextSize > 0
                                   ? MIN(maxSubContextSize, (VECTOR_MAX_REPEAT - 1) * calcPad)
                                   : (VECTOR_MAX_REPEAT - 1) * calcPad;
    const uint32_t totalSubBlockNum = MAX(DIV_ROUND_UP(worstOutN, maxSubCtx), 1u);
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
    p.maxSubCtx = maxSubCtx;
    p.totalSubBlockNum = totalSubBlockNum;
    return p;
}

template <typename Dtype>
inline __aicore__ void RunAivSoftmaxLongCapped(
    __gm__ Dtype *buf, __gm__ float *expBuf, int32_t m, uint32_t n, uint32_t calcLen,
    uint32_t outN = 0, bool seqHead = true, uint32_t maskOff = 0, uint32_t maskStride = 1,
    bool hasScale = false, float scale = 1.0f, uint32_t kvOffset = 0, uint32_t topK = 0,
    __gm__ int32_t *topkIndices = nullptr, uint32_t winSize = 0, uint32_t winCalcLen = 0,
    uint32_t compressRatio = 1, __gm__ float *attnSink = nullptr, uint32_t swaSegWidth = 0,
    uint32_t maxSubContextSize = 0)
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
    auto ub = PlanSoftmaxLongUb<Dtype>(maxSubContextSize, outN, attnSink != nullptr);
    const uint32_t MAX_SUB_CONTEXT_SIZE = ub.maxSubCtx;
    uint32_t totalSubBlockNum = ub.totalSubBlockNum;
    // maxSubContextSize contract: a nonzero cap must keep every row single
    // sub-block (maxSubContextSize >= the row's actualCalcLen after the
    // clamp). The vector ops below read/write in/calc at the fixed
    // curRepeat = maxRepeat granularity on non-final blocks (254*64
    // elements), which would run past a region sized to the clamped
    // MAX_SUB_CONTEXT_SIZE and silently corrupt the adjacent UB area. The
    // only nonzero caller (the fused gather's staged softmax) is host-gated
    // to single-sub-block rows (indexTopK <= MAX_TOPK_NUM); keep this assert
    // so a future multi-sub-block caller fails loud instead.
    assert(maxSubContextSize == 0 || totalSubBlockNum == 1);

    auto *in = reinterpret_cast<__ubuf__ Dtype *>((uintptr_t)ub.inOff);
    auto *out = reinterpret_cast<__ubuf__ Dtype *>((uintptr_t)ub.outOff);
    __ubuf__ float *calc = reinterpret_cast<__ubuf__ float *>((uintptr_t)ub.calcOff);
    __ubuf__ float *calcDst = reinterpret_cast<__ubuf__ float *>((uintptr_t)ub.calcDstOff);
    auto *max = reinterpret_cast<__ubuf__ float *>((uintptr_t)ub.maxOff);
    auto *sum = reinterpret_cast<__ubuf__ float *>((uintptr_t)ub.sumOff);
    __ubuf__ float *sink = reinterpret_cast<__ubuf__ float *>((uintptr_t)ub.sinkOff);
    int useV2 = totalSubBlockNum <= 65 ? 1 : 0;
    // Capacity formula mirror (header comment above): with the sink slot the
    // 127-sub-block row is 196864B > UB — fail fast instead of writing sink
    // past the UB limit.
    assert(ub.total <= UB_SIZE);
    // The stage1/stage2 merge flags below hold one slot per sub-block: rows
    // beyond SOFTMAX_LONG_MAX_SUB_BLOCK_NUM would index maxFlag out of
    // bounds. On C220 this is subsumed by the UB assert above (the UB-fitting
    // row cap is 127 sub-blocks); on C310 it also bounds the no-sink long
    // path, whose UB-derived budget alone would admit 255.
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
            // Pad the row tail with -inf so every VF lane is written (the folds run
            // maskAll) and no load sees stale UB; exp(-inf - basis) = 0 keeps it inert.
            if (uint32_t tail = uint32_t(curRepeat) * calcPad - curLen) {
                uint64_t lo = curLen % pad;
                uint64_t hiRaw = (curLen + tail) % pad;
                uint64_t hi = hiRaw == 0 ? uint64_t(pad) : hiRaw;
                uint64_t fillMaskArr[2] = {0, 0};
                for (uint64_t b = lo; b < hi; ++b) {
                    if (b < 64) {
                        fillMaskArr[0] |= (uint64_t)1 << b;
                    } else {
                        fillMaskArr[1] |= (uint64_t)1 << (b - 64);
                    }
                }
                Duplicate(inLt[curLen - lo], Dtype(min), fillMaskArr, (uint8_t)1, (uint16_t)1,
                          (uint8_t)8);
                set_vector_mask((uint64_t)-1, (uint64_t)-1);
                PipeBarrier<PIPE_V>();
            }
            // useV2 tier: one widen VF; winSize == 0 folds the max in and skips the
            // ReduceMax below (winSize > 0 keeps the split: its SWA fill precedes the max).
            if (useV2) {
                if (winSize == 0) {
                    if (hasScale) {
                        asc_vf_call<SmxWidenMaxVF<Dtype, true>>(in, calc, calcDst, scale,
                                                                (uint16_t)curRepeat);
                    } else {
                        asc_vf_call<SmxWidenMaxVF<Dtype, false>>(in, calc, calcDst, 1.0f,
                                                                 (uint16_t)curRepeat);
                    }
                } else if (hasScale) {
                    asc_vf_call<SmxWidenVF<Dtype, true>>(in, calc, scale, (uint16_t)curRepeat);
                } else {
                    asc_vf_call<SmxWidenVF<Dtype, false>>(in, calc, 1.0f, (uint16_t)curRepeat);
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
                // Right causal mask: pad columns [actualCaclWinLen, swaSegWidth) with -inf.
                // Same Level-0 bit-mask form as RunAivSoftmaxPingPong's window
                // masks: dst stays at the repeat-aligned base; lanes are
                // selected through mask[2]; the explicit full-mask restore
                // after each dup is likewise required (the Level-0 false
                // consumers and CCE reduce helpers read the mask register).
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
            // The row max: membase ReduceMax for every tier, except useV2 && winSize
            // == 0 where SmxWidenMaxVF already folded it (exact over the -inf pad).
            if (hasScale && !useV2) {
                Muls<float, false>(calcLt, calcLt, scale, (uint64_t)-1, (uint8_t)curRepeat,
                                   UnaryRepeatParams(1, 1, 8, 8));
                PipeBarrier<PIPE_V>();
            }
            if (!(useV2 && winSize == 0)) {
                ReduceMax(calcDstLt, calcLt, curLen);
                Brcb(calcDstU32, calcDstU32, (uint8_t)1, BrcbRepeatParams(0, 0));
            }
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
                // init max[]/sum[] slots for sub-block merge and the trailing
                // totalMax/totalSum scalars; single-block (subBlockNum==1) still needs
                // totalMax saved so attnSink can be folded once after the loop using the
                // global max.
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
            // The sum must round exactly like the shared header's chain (the bit-exact
            // A/B gates compare the two routes at zero tolerance): the fold for aligned
            // useV2 blocks, the same V2 tree for the misaligned last block. The fold is
            // the maskAll form (the -inf pad keeps every lane written).
            const bool kTailSum =
                useV2 && block == subBlockNum - 1 &&
                (curLen % static_cast<uint32_t>(VECTOR_MAX_BYTESIZE / sizeof(float))) != 0;
            if (useV2) {
                if (kTailSum) {
                    asc_vf_call<SmxSubExpVF<Dtype>>(calc, calcDst, (uint16_t)curRepeat);
                    PipeBarrier<PIPE_V>();
                    if (subBlockNum > 1) {
                        SetFlag<HardEvent::V_MTE3>(EVENT_ID4);
                    }
                    ReduceSumV2(calcDstLt, calcLt, curLen);
                    PipeBarrier<PIPE_V>();
                    Brcb(calcDstU32, calcDstU32, (uint8_t)1, BrcbRepeatParams(0, 0));
                    PipeBarrier<PIPE_V>();
                } else {
                    asc_vf_call<SmxSubExpSumVF<Dtype>>(calc, calcDst, sum + block * calcPad,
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
                    // The raw running sum sits in sumLt[block] (fold) or calcDstLt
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
                    // aligned useV2 blocks skip this (SmxSubExpSumVF wrote sumLt[block]).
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

        // Fold attnSink into the global sum ONCE using the global max. Folding
        // per sub-block with each block's local max would pollute the sink
        // scalar across iterations and inflate the denominator, corrupting
        // rows where subBlockNum > 1.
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
            // dav_c310: vdiv INTRINSIC is the only issue #57 defect (exp
            // exonerated by A/B); 1/sum once via GetValue — its
            // __inout_pipe__(S) fences the S read against the V writes. useV2 then
            // normalizes + narrow-packs as one VF, matching the shared header.
            const float invTotalSum = 1.0f / totalSumLt.GetValue(0);
            if (useV2) {
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
                asc_vf_call<SmxNormPackVF<Dtype>>(calc, out, invTotalSum, (uint16_t)curRepeat);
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

#endif

// ============================================================================
// FusionGatherMLAV2: the fused gather_mla_v2 operator
// ============================================================================
//
// One MIX_AIC_1_2 launch fuses the DSA dense-attention sequence (gather, QK, softmax, SV)
// over a per-query-row dense layout. Routing lives in ForwardAttnMLAV2 (model.cpp); the
// canonical host contract is XliteOpGatherMLAV2 (op.h/op.cpp).
//
// RunTileByIdx walks a ROW_TILE-row tile through the four stages with two one-tile-lag
// deferrals — SV of tile N on tile N+1's entry (flag1), softmax of tile N on tile N+1's
// (flag0*N) — flag set/wait counts pairing 1:1 so both halves stay balanced. Gather is
// group-aligned (groupIdx % block_num == block_idx, like the AIC's firstCore): no
// cross-group workspace sharing, no all-core sync. The AIV-half UB (softmax region +
// gather slots) is laid out by LayoutAivFusedUb from PlanSoftmaxLongUb + the subOp's
// slot helpers.
template <typename CacheDtype, typename Dtype = bfloat16_t>
class FusionGatherMLAV2
{
public:
    // Row-tile batching held at 1: decode callers have <= 1 group row (nGroupRows <= 1
    // when queryLen <= block_num) and small batches take the serial two-op path
    // (model.cpp), while large-prefill already runs flat per-chunk time at 1 (22ms/chunk
    // at query=8192/topk=2048); a wider tile only inflates the workspace (~566MB at 4 vs
    // ~142MB at 1, topK=2048/kvLoraRank=512/aicNum=20). Re-enabling ROW_TILE > 1 requires:
    //   1. keeping the op.cpp geometry check the sole enforcement of ROW_TILE*nHeads + 4
    //      <= XLITE_MAX_M0 (the softmax expBuf parks at qk rows [nHeads, nHeads+4));
    //   2. scaling that parking offset with curRows (AivBuildSoftmaxCtx);
    //   3. re-profiling the flag2-per-tile handshake count.
    static constexpr uint32_t ROW_TILE = XLITE_GATHER_MLA_ROW_TILE;

    // Cap on the row-tile width the AIC deferred-SV ring (aicSaved/
    // aicPrevSaved) can hold.
    static constexpr uint32_t MAX_ROW_TILE = 16;
    // XLITE_GATHER_MLA_ROW_TILE is a plain -D-overridable macro; a value
    // above the ring capacity would write past aicSaved/aicPrevSaved.
    static_assert(ROW_TILE <= MAX_ROW_TILE,
                  "XLITE_GATHER_MLA_ROW_TILE exceeds the deferred-SV ring");

    __aicore__ inline FusionGatherMLAV2()
    {
    }

    __aicore__ inline void Init(GM_ADDR qAbsorb, GM_ADDR qr, GM_ADDR kDense, GM_ADDR peDense,
                                GM_ADDR pagedKCache, GM_ADDR pagedPeCache, GM_ADDR topkIndices,
                                GM_ADDR qk, GM_ADDR oAbsorb, GM_ADDR queryStartLoc,
                                GM_ADDR queryLens, GM_ADDR cachedLens, GM_ADDR blockTables,
                                uint32_t nHeads, uint32_t ropeHeadDim, uint32_t kvLoraRank,
                                uint32_t blockSize, uint32_t batch, uint32_t blockTableStride,
                                uint32_t maxSeqLen, float scale, uint32_t topK,
                                uint32_t pagedKCacheStride, uint32_t pagedPeCacheStride,
                                uint32_t compressRatio, uint32_t burstCopySize, GM_ADDR zeroGm)
    {
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
        // QK/softmax/SV side: kDense/peDense are the tile-local ring (pitch =
        // maxSeqLen * channel width); topK stays 0 here -- gather already
        // selected the tokens, so the softmax runs full-row.
        this->qAbsorb.SetGlobalBuffer((__gm__ Dtype *)qAbsorb);
        this->qr.SetGlobalBuffer((__gm__ Dtype *)qr);
        this->kCache.SetGlobalBuffer((__gm__ Dtype *)kDense);
        this->peCache.SetGlobalBuffer((__gm__ Dtype *)peDense);
        this->oAbsorb.SetGlobalBuffer((__gm__ Dtype *)oAbsorb);
        this->zeroGm.SetGlobalBuffer((__gm__ Dtype *)zeroGm);
        this->queryStartLoc = (__gm__ int32_t *)queryStartLoc;
        this->queryLens = (__gm__ int32_t *)queryLens;
        this->cachedLens = (__gm__ int32_t *)cachedLens;
        this->nHeads = nHeads;
        this->ropeHeadDim = ropeHeadDim;
        this->kvLoraRank = kvLoraRank;
        this->batch = batch;
        this->maxSeqLen = maxSeqLen;
        this->kCacheStride = maxSeqLen * kvLoraRank;
        this->peCacheStride = maxSeqLen * ropeHeadDim;
        this->scale = scale;
        this->compressRatio = compressRatio;
        this->qk[0].SetGlobalBuffer((__gm__ Dtype *)qk + block_idx * XLITE_MAX_M0 * maxSeqLen);
        this->qk[1].SetGlobalBuffer((__gm__ Dtype *)qk + block_idx * XLITE_MAX_M0 * maxSeqLen +
                                    block_num * XLITE_MAX_M0 * maxSeqLen);
        // blockSize passes through (the helper never consumes it under dense).
        svk0 = aicHelper.Init(nHeads, ropeHeadDim, kvLoraRank, blockSize, kCacheStride,
                              peCacheStride, maxSeqLen, /*dense=*/1, this->zeroGm);

        // Gather stage: the standalone kernel's GatherSparseKVCache subOp on
        // its fused path; one GM set per launch binds here.
#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
        gatherOp.Init(topK, blockSize, blockTableStride, kvLoraRank, ropeHeadDim, pagedKCacheStride,
                      pagedPeCacheStride, compressRatio, burstCopySize,
                      /*isFused=*/true);
        gatherOp.TaskTilesInit(pagedKCache, pagedPeCache, blockTables, topkIndices, queryStartLoc,
                               queryLens, cachedLens, kDense, peDense, batch);
        LayoutAivFusedUb();
#endif

        // Core-mode setup belongs to Init, not Run (mirrors Dequant/Matmul::Init). The
        // VEC arm is already pinned by gatherOp.Init above; set_padding/set_nd_para are
        // cube-side matmul primitives with no AscendC equivalent (kept CCE surface).
#if defined(__DAV_C220_CUBE__) || defined(__DAV_C310_CUBE__)
        set_padding(0);
        SetAtomicNone();
        set_nd_para((uint64_t)1);
#endif
    }

    // Reset per-launch chain state (mirrors Dequant::SetFlags). flag0/1 need no pre-arm
    // (the stage helpers manage the pipes); the gather slots pre-arm in gatherOp.SetFlags
    // (EVENT_ID6/7, 2 slots; the standalone EVENT_ID0 channels stay unused).
    __aicore__ inline void SetFlags()
    {
#if defined(__DAV_C220_CUBE__) || defined(__DAV_C310_CUBE__)
        aicNeedDoSV = 0;
        aicPrevRows = 0;
        aicLast = 0;
        aicCurr = 0;
        aicWsPhase = 0;
#elif defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
        gatherOp.SetFlags();
        aivCurr = 0;
        aivHasStaged = false;
        // aivWsPhase re-asserts the NSDMI in lock-step with the CUBE-side
        // aicWsPhase above: both must start 0 so MlaTileWsRowBase agrees
        // across the core pair.
        aivWsPhase = 0;
        gatherSlot = 0;
#endif
    }

    // One row tile of the fused pipeline:
    //   CUBE: wait flag2 -> SV of the previous tile (flag1) -> QK of this tile's rows
    //         (flag0 per row -> AIV softmax).
    //   VEC : gather this tile's rows (overlapping the deferred softmax on the V pipe)
    //         -> set flag2 -> run the deferred softmax -> stage this tile's ctx.
    // firstIdx must be the REAL batch-local token index (firstCore + bs*block_num), NOT
    // the tile ordinal bs — the sequence's k-th element is firstCore + k*block_num.
    __aicore__ inline void RunTileByIdx(uint32_t batchIdx, int firstIdx, int rowStride,
                                        uint32_t curRows, int32_t queryStart, int32_t cachedLen)
    {
#if defined(__DAV_C220_CUBE__) || defined(__DAV_C310_CUBE__)
        CrossCoreWaitFlag<0x2>(MLA_DENSE_FLAG_GATHER);
        AicRunDeferredSV();
        AicQkRows(batchIdx, queryStart, cachedLen, firstIdx, rowStride, curRows);
        aicWsPhase = (aicWsPhase + 1) % XLITE_GATHER_MLA_TILE_WS_PHASES;
#elif defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
        // gather: dispatch curRows rows, slot alternating (row i+1's MTE2
        // overlaps row i's MTE3); aivWsPhase ticks once per tile in
        // lock-step with the CUBE-side aicWsPhase.
        int32_t rowBase = MlaTileWsRowBase(queryStart, firstIdx, aivWsPhase);
        for (uint32_t r = 0; r < curRows; r++) {
            int32_t offsetInQuery = firstIdx + (int32_t)r * rowStride;
            gatherOp.RunRow(batchIdx, offsetInQuery, queryStart, cachedLen, rowBase,
                            kBufs[gatherSlot], peBufs[gatherSlot], topkBufs[gatherSlot],
                            inputBufs[gatherSlot], xBufs[gatherSlot], gatherSlot);
            gatherSlot = 1 - gatherSlot;
        }

        // flag2 rides PIPE_MTE3 so it fires only after the gather stores
        // retired (FusedQuantMatmulDequant's V2C form).
        CrossCoreSetFlag<0x2, PIPE_MTE3>(MLA_DENSE_FLAG_GATHER);

        // softmax: run the previous tile's deferred softmax, then stage this
        // tile's ctx; aivCurr tracks the QK slot sequence (0,1,0,...).
        AivRunStagedSoftmax();
        aivStaged = AivBuildSoftmaxCtx(queryStart, cachedLen, firstIdx, rowStride, curRows);
        aivHasStaged = true;
        aivCurr = 1 - aivCurr;
        aivWsPhase = (aivWsPhase + 1) % XLITE_GATHER_MLA_TILE_WS_PHASES;
#endif
    }

    // Flush the trailing deferred work (the last tile's SV/softmax was never
    // triggered, since both run off the *next* tile's entry); VEC also drains
    // the gather pipe flags.
    __aicore__ inline void WaitFlags()
    {
#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
        gatherOp.WaitFlags();
        AivRunStagedSoftmax();
#elif defined(__DAV_C220_CUBE__) || defined(__DAV_C310_CUBE__)
        AicRunDeferredSV();
#endif
    }

    __aicore__ inline void Run()
    {
        SetFlags();
        int32_t aicCoreOffset = 0;
        for (uint32_t batchIdx = 0; batchIdx < batch; batchIdx++) {
            int queryStart = queryStartLoc[batchIdx];
            int queryLen = queryLens[batchIdx];
            int cachedLen = cachedLens[batchIdx];

            int firstCore = (block_idx + block_num - aicCoreOffset) % block_num;

            // This group's rows are the arithmetic sequence firstCore + k*block_num (group-
            // aligned, matching the AIC's firstCore). Computed, not collected.
            int nGroupRows = firstCore < queryLen
                                 ? (queryLen - firstCore + (int)block_num - 1) / (int)block_num
                                 : 0;

            for (int bs = 0; bs < nGroupRows; bs += ROW_TILE) {
                uint32_t curRows = MIN(ROW_TILE, (uint32_t)(nGroupRows - bs));
                RunTileByIdx(batchIdx, firstCore + bs * (int)block_num, (int)block_num, curRows,
                             queryStart, cachedLen);
            }
            aicCoreOffset = (aicCoreOffset + queryLen) % block_num;
        }
        WaitFlags();
    }

private:
    // Per-task geometry for the dense loops, single source for the AIC (QK/SV) and AIV
    // (softmax outN) sides: one query token per task (m0 = nHeads, queryTaskSize = 1),
    // so task idx == batch-local token idx.
    struct DenseTaskGeo {
        int queryTaskStart;   // batch-local token index (== task idx)
        int queryTaskLen;     // dense tile: always 1
        int queryTaskOffset;  // global query row (queryStart + queryTaskStart)
        uint32_t calcLen;     // cachedLen + start + len, clipped to the dense width
    };

    __aicore__ inline DenseTaskGeo DenseTaskGeoAt(int queryStart, int cachedLen, int idx)
    {
        DenseTaskGeo geo;
        geo.queryTaskStart = idx;
        geo.queryTaskLen = 1;
        uint32_t calcLen = cachedLen + geo.queryTaskStart + geo.queryTaskLen;
        if (calcLen > maxSeqLen) {
            // dense cache only holds maxSeqLen (= indexTopK) tokens
            calcLen = maxSeqLen;
        }
        geo.calcLen = calcLen;
        geo.queryTaskOffset = queryStart + geo.queryTaskStart;
        return geo;
    }

    // ---- CUBE half: single-stage helpers ----------------------------------

    // GM row offsets of the mh block (one query row's nHeads heads): qAbsorb/
    // oAbsorb row (kvLoraRank cols) and qr row (ropeHeadDim cols).
    __aicore__ inline void AicMhOffsets(uint32_t mhOffset, uint32_t &absorbOffset,
                                        uint32_t &qrOffset) const
    {
        absorbOffset = mhOffset * kvLoraRank;
        qrOffset = mhOffset * ropeHeadDim;
    }

    // Deferred SV of the previous tile: wait this group's AIV softmax done
    // (flag1), then run one SV per row QK wrote last time. Also the WaitFlags
    // flush body.
    __aicore__ inline void AicRunDeferredSV()
    {
#if defined(__DAV_C220_CUBE__) || defined(__DAV_C310_CUBE__)
        if (aicNeedDoSV != 0) {
            CrossCoreWaitFlag(MLA_DENSE_FLAG_SM_DONE);
            for (uint32_t r = 0; r < aicPrevRows; r++) {
                uint32_t qkRowOff = r * nHeads * maxSeqLen;
                dbg_printf("block%d: SV row %u, use %d buf\n", block_idx, r, aicLast);
                aicHelper.RunAicSV(qk[aicLast][qkRowOff], aicPrevSaved[r].kCache,
                                   aicPrevSaved[r].queryTaskLen, aicPrevSaved[r].blockTable, 0,
                                   aicPrevSaved[r].calcLen, oAbsorb[aicPrevSaved[r].absorbOffset]);
            }
        }
#endif
    }

    // QK of this tile's curRows rows into qk[aicCurr] (flag0 per row ->
    // AIV softmax), then promote the rows to the deferred-SV batch.
    __aicore__ inline void AicQkRows(uint32_t batchIdx, int queryStart, int cachedLen, int firstIdx,
                                     int rowStride, uint32_t curRows)
    {
#if defined(__DAV_C220_CUBE__) || defined(__DAV_C310_CUBE__)
        int rowBase = MlaTileWsRowBase(queryStart, firstIdx, aicWsPhase);
        for (uint32_t r = 0; r < curRows; r++) {
            int idx = firstIdx + (int)r * rowStride;
            DenseTaskGeo geo = DenseTaskGeoAt(queryStart, cachedLen, idx);
            int cacheRow = geo.queryTaskOffset - rowBase;

            aicSaved[r].kCache = kCache[(uint64_t)cacheRow * kCacheStride];
            aicSaved[r].queryTaskLen = geo.queryTaskLen;
            aicSaved[r].calcLen = geo.calcLen;
            aicSaved[r].blockTable = nullptr;  // dense rows are flat subviews

            uint32_t mhOffset = geo.queryTaskOffset * nHeads;
            uint32_t absorbOffset, qrOffset;
            AicMhOffsets(mhOffset, absorbOffset, qrOffset);
            aicSaved[r].absorbOffset = absorbOffset;

            uint32_t qkRowOff = r * nHeads * maxSeqLen;
            dbg_printf("block%d: {batch %d, query [%u - %u), calcLen %d}"
                       " use %d buf row %u: QK\n",
                       block_idx, batchIdx, geo.queryTaskOffset,
                       geo.queryTaskOffset + geo.queryTaskLen, geo.calcLen, aicCurr, r);
            aicHelper.RunAicQK(qAbsorb[absorbOffset], qr[qrOffset], aicSaved[r].kCache,
                               peCache[(uint64_t)cacheRow * peCacheStride], geo.queryTaskLen,
                               nullptr, 0, geo.calcLen, qk[aicCurr][qkRowOff]);
            // flag0 rides PIPE_FIX so it fires only after the QK's CopyToGm
            // retired (FusionMatmulDequantPipeline's C2V form).
            CrossCoreSetFlag<0x2, PIPE_FIX>(MLA_DENSE_FLAG_QK_DONE);
        }

        // Promote to the deferred-SV batch (consumed by the next tile).
        for (uint32_t r = 0; r < curRows; r++) {
            aicPrevSaved[r] = aicSaved[r];
        }
        aicPrevRows = curRows;
        aicLast = aicCurr;
        aicNeedDoSV = 1;
        aicCurr = 1 - aicCurr;
#endif
    }

    // ---- VEC half: single-stage helpers -----------------------------------

    // Split this task's queryTaskLen*nHeads softmax rows over the 2 AIV
    // subcores; qkOffset = this subcore's first row in the qk workspace.
    __aicore__ inline void AivSubcoreSplit(int queryTaskLen, uint32_t subIdx, uint32_t &nWorkStart,
                                           uint32_t &nWorkCurCore, uint32_t &qkOffset) const
    {
        int nWork = queryTaskLen * nHeads;
        int nWorkPerCore = DIV_ROUND_UP(nWork, 2);
        int curCore = nWorkPerCore;
        nWorkStart = subIdx * nWorkPerCore;
        if (nWorkStart + curCore > nWork) {
            curCore = nWork - nWorkStart;
        }
        nWorkCurCore = (uint32_t)curCore;
        qkOffset = nWorkStart * maxSeqLen;
    }

    // Softmax output width: len padded to 4*svk0 so RunAicSV's 4*svk0-column
    // QK reads skip residual dirty data, clamped to the dense cache width.
    __aicore__ inline uint32_t AivSoftmaxOutN(uint32_t len) const
    {
        uint32_t outN = ROUND_UP(len, 4 * svk0);
        if (outN > maxSeqLen) {
            outN = maxSeqLen;
        }
        return outN;
    }

    // AIV-half fused UB: softmax region + gather pingpong slots (gather MTE overlaps the
    // softmax V pipe). Sizes are DERIVED — the softmax region from the worst-case
    // PlanSoftmaxLongUb total (single source alongside RunAivSoftmaxLongCapped above),
    // slot sizes from the subOp's helpers.
    __aicore__ inline void LayoutAivFusedUb()
    {
#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
        // The clamp lives inside PlanSoftmaxLongUb (single point): the watermark below and
        // RunAivSoftmaxLongCapped's runtime layout derive from the same clamped maxSubCtx,
        // so the reserved region always covers the actual occupancy (ctx.softmaxMaxCtx
        // passes it unclamped).
        uint32_t dtypePad = VECTOR_MAX_BYTESIZE / (uint32_t)sizeof(Dtype);
        uint32_t softmaxMaxSubCtx = ROUND_UP(maxSeqLen, dtypePad);
        SoftmaxLongUbPlan sm =
            PlanSoftmaxLongUb<Dtype>(softmaxMaxSubCtx, maxSeqLen, /*hasSink=*/false);
        uint64_t off = sm.total;

        constexpr bool c8 = std::is_same<CacheDtype, int8_t>::value;
        constexpr uint32_t cnt =
            c8 ? GATHER_SPARSE_KV_CACHE_C8_CNT_ONE_LOOP : GATHER_SPARSE_KV_CACHE_CNT_ONE_LOOP;
        uint32_t kSlotBytes = GatherOp::KSlotBytes(kvLoraRank, cnt);
        uint32_t peSlotBytes = GatherOp::PeSlotBytes(ropeHeadDim, cnt);
        uint32_t topkSlotBytes = GatherOp::TopkSlotBytes(cnt);

        // 2 slots for cross-row pingpong: gather row i+1 into slot 1 while
        // gather row i's MTE3 drains (disjoint pipes, disjoint regions).
        for (uint32_t b = 0; b < PINGPONG_BUF_NUM; b++) {
            if constexpr (c8) {
                off = ROUND_UP(off, UB_BANKGROUP_ROW_SIZE);
                inputBufs[b] = reinterpret_cast<__ubuf__ int8_t *>((uintptr_t)off);
                off += gatherOp.C8InputSlotBytes();
                xBufs[b] = reinterpret_cast<__ubuf__ float *>((uintptr_t)off);
                off += cnt * kvLoraRank * sizeof(float);
            }
            kBufs[b] = reinterpret_cast<__ubuf__ Dtype *>((uintptr_t)off);
            off += kSlotBytes;
            peBufs[b] = reinterpret_cast<__ubuf__ Dtype *>((uintptr_t)off);
            off += peSlotBytes;
            topkBufs[b] = reinterpret_cast<__ubuf__ uint32_t *>((uintptr_t)off);
            off += topkSlotBytes;
        }
        assert(off <= UB_SIZE);
#endif
    }

    // Softmax staging ctx of one row tile: the softmax runs one tile later
    // than the staging, so the qk/expBuf pointers are captured at staging.
    struct AivSoftmaxCtx {
        __gm__ Dtype *qkBuf = nullptr;
        __gm__ float *expBuf = nullptr;
        uint32_t m = 0;        // rows this subcore processes
        uint32_t curRows = 0;  // rows in this row tile
        uint32_t calcSoftmaxLen = 0;
        uint32_t outN = 0;
        uint32_t nWorkStart = 0;
        // RunAivSoftmaxLongCapped maxSubContextSize arg (single sub-block,
        // expBuf never written).
        uint32_t softmaxMaxCtx = 0;
        // Multi-row addressing (dormant, ROW_TILE=1): row r's causal len is calcSoftmaxLen
        // + r*rowStride, its QK block r*nHeads rows into the slot; a single batched
        // RunAivSoftmaxLongCapped cannot express rowStride > 1, so rows r>=1 would skip
        // softmax and feed raw QK logits to SV (observed qlen>=24 diff ~1e9). curRows<=1
        // keeps the single-call path bit-identical.
        uint32_t rowStride = 1;
    };

    // Deferred softmax of the previous tile: wait the AIC's curRows QK-done
    // signals (flag0), run one batched softmax, set flag1 for the AIC's
    // deferred SV. Also the WaitFlags flush body.
    __aicore__ inline void AivRunStagedSoftmax()
    {
#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
        if (aivHasStaged) {
            AivSoftmaxBatch(aivStaged);
        }
#endif
    }

    // Build the softmax ctx for a row tile WITHOUT running softmax (the
    // softmax itself is deferred to the next tile's entry).
    __aicore__ inline AivSoftmaxCtx AivBuildSoftmaxCtx(int queryStart, int cachedLen, int firstIdx,
                                                       int rowStride, uint32_t curRows)
    {
#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
        uint32_t subIdx = GetSubBlockIdx();

        // per-query tiles: one query token per task (m0 = nHeads,
        // queryTaskSize = 1)
        DenseTaskGeo geo = DenseTaskGeoAt(queryStart, cachedLen, firstIdx);
        uint32_t m0 = nHeads;

        uint32_t nWorkStart, nWorkCurCore, qkOffset;
        AivSubcoreSplit(geo.queryTaskLen, subIdx, nWorkStart, nWorkCurCore, qkOffset);

        // calcSoftmaxLen = first row's causal len; outN covers the widest
        // row, padded to 4*svk0 for RunAicSV's block-aligned QK reads.
        uint32_t calcSoftmaxLen = (uint32_t)(cachedLen + geo.queryTaskStart + 1);
        uint32_t lastCalcLen =
            (uint32_t)(cachedLen + firstIdx + (curRows - 1) * (uint32_t)rowStride + 1);
        if (lastCalcLen > maxSeqLen) {
            lastCalcLen = maxSeqLen;
        }
        uint32_t outN = AivSoftmaxOutN(lastCalcLen);

        dbg_printf("block%d sub%u: stage batch softmax m %u, outN %u, use %d buf\n", block_idx,
                   subIdx, nWorkCurCore, outN, aivCurr);

        AivSoftmaxCtx ctx;
        ctx.qkBuf = (__gm__ Dtype *)qk[aivCurr][qkOffset].GetPhyAddr();
        ctx.expBuf = m0 > (XLITE_MAX_M0 - 4)
                         ? nullptr
                         : (__gm__ float *)qk[aivCurr][(m0 + subIdx * 2) * maxSeqLen].GetPhyAddr();
        ctx.m = nWorkCurCore;
        ctx.curRows = curRows;
        ctx.calcSoftmaxLen = calcSoftmaxLen;
        ctx.outN = outN;
        ctx.nWorkStart = nWorkStart;
        ctx.rowStride = (uint32_t)rowStride;
        // Gather already selected the tokens: the softmax is always full-row
        // over the gathered dense row. Single-sub-block bound keeps expBuf
        // (parked just past m0 rows) unused, as before.
        constexpr uint32_t dtypePad = VECTOR_MAX_BYTESIZE / sizeof(Dtype);
        ctx.softmaxMaxCtx = ROUND_UP(maxSeqLen, dtypePad);
        return ctx;
#else
        (void)queryStart;
        (void)cachedLen;
        (void)firstIdx;
        (void)rowStride;
        (void)curRows;
        return AivSoftmaxCtx{};
#endif
    }

    // One batched softmax + its flag0/flag1 handshake over a staged ctx (gather already
    // selected the tokens). curRows > 1 runs one softmax per row — row r's QK block sits
    // r*nHeads rows into the staged slot, its causal len the first row's plus r*rowStride.
    __aicore__ inline void AivSoftmaxBatch(const AivSoftmaxCtx &ctx)
    {
#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
        // wait the AIC's curRows QK-done signals (flag0 per row)
        for (uint32_t r = 0; r < ctx.curRows; r++) {
            CrossCoreWaitFlag(MLA_DENSE_FLAG_QK_DONE);
        }

        uint32_t subIdx = GetSubBlockIdx();
        dbg_printf("block%d sub%u: batch softmax m %u, outN %u\n", block_idx, subIdx, ctx.m,
                   ctx.outN);
        // RunAivSoftmaxLongCapped takes raw __gm__ pointers: pass the staged
        // buffers directly (null stays null, matching the nullptr defaults).
        if (ctx.curRows <= 1) {
            RunAivSoftmaxLongCapped<Dtype>(ctx.qkBuf, ctx.expBuf, ctx.m, maxSeqLen,
                                           ctx.calcSoftmaxLen, ctx.outN, true, ctx.nWorkStart,
                                           nHeads, true, scale, 0, 0, nullptr, 0, 0, compressRatio,
                                           nullptr, 0, ctx.softmaxMaxCtx);
        } else {
            for (uint32_t r = 0; r < ctx.curRows; r++) {
                RunAivSoftmaxLongCapped<Dtype>(
                    ctx.qkBuf + (uint64_t)r * nHeads * maxSeqLen, ctx.expBuf, ctx.m, maxSeqLen,
                    ctx.calcSoftmaxLen + r * ctx.rowStride, ctx.outN, true, ctx.nWorkStart, nHeads,
                    true, scale, 0, 0, nullptr, 0, 0, compressRatio, nullptr, 0, ctx.softmaxMaxCtx);
            }
        }

        // flag1 rides PIPE_MTE3 so it fires only after the softmax stores
        // retired (FusedQuantMatmulDequant's V2C form).
        CrossCoreSetFlag<0x2, PIPE_MTE3>(MLA_DENSE_FLAG_SM_DONE);
#endif
    }

    // ---- members ---------------------------------------------------------
    // QK/softmax/SV side. kCache/peCache are the tile-ring dense workspace;
    // qk is the per-core pingpong staging (2 XLITE_MAX_M0-row slots).
    GlobalTensor<Dtype> qAbsorb;
    GlobalTensor<Dtype> qr;
    GlobalTensor<Dtype> kCache;
    GlobalTensor<Dtype> peCache;
    GlobalTensor<Dtype> oAbsorb;
    GlobalTensor<Dtype> qk[PINGPONG_BUF_NUM];
    GlobalTensor<Dtype> zeroGm;

    MlaAicHelper<Dtype> aicHelper;

    // Batch scan state for the Run driver (both halves read these).
    __gm__ int32_t *queryStartLoc;
    __gm__ int32_t *queryLens;
    __gm__ int32_t *cachedLens;

    uint32_t nHeads;
    uint32_t ropeHeadDim;
    uint32_t kvLoraRank;
    uint32_t batch;
    uint32_t maxSeqLen;
    float scale;
    uint32_t kCacheStride;
    uint32_t peCacheStride;
    int svk0;
    // consumed by the AIV softmax half (RunAivSoftmaxLongCapped divides by it
    // unguarded; host-side op.cpp enforces 1 on the fused path)
    uint32_t compressRatio = 1;

    // ---- AIC deferred-SV chain: per-row geometry of the tile whose QK is
    // done but whose SV is deferred to the next tile's entry (sized by
    // MAX_ROW_TILE). ----
    struct SavedRow {
        int queryTaskLen;
        uint32_t calcLen;
        uint32_t absorbOffset;
        GlobalTensor<Dtype> kCache;
        // Dense rows are flat subviews and pass nullptr.
        __gm__ uint32_t *blockTable = nullptr;
    };
    SavedRow aicSaved[MAX_ROW_TILE];
    SavedRow aicPrevSaved[MAX_ROW_TILE];
    uint32_t aicPrevRows = 0;
    int aicLast = 0;
    int aicNeedDoSV = 0;
    uint32_t aicWsPhase = 0;
    int aicCurr = 0;

    // ---- AIV deferred-softmax staging: the ctx of the tile whose softmax is
    // deferred to the next tile's entry. ----
    AivSoftmaxCtx aivStaged;
    bool aivHasStaged = false;
    int aivCurr = 0;

    // ---- gather stage: the shared GatherSparseKVCache subOp on its fused
    // path (the class template lives in gather_sparse_kv_cache.h's VEC build
    // branch, hence the #if around every gatherOp reference). ----
#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
    using GatherOp = GatherSparseKVCache<CacheDtype, Dtype, PINGPONG_BUF_NUM>;
    GatherOp gatherOp;

    // Gather pingpong slots, laid out by LayoutAivFusedUb.
    __ubuf__ Dtype *kBufs[PINGPONG_BUF_NUM] = {};
    __ubuf__ Dtype *peBufs[PINGPONG_BUF_NUM] = {};
    __ubuf__ uint32_t *topkBufs[PINGPONG_BUF_NUM] = {};
    __ubuf__ int8_t *inputBufs[PINGPONG_BUF_NUM] = {};
    __ubuf__ float *xBufs[PINGPONG_BUF_NUM] = {};
#endif

    // ---- VEC-half gather state (declared on both halves for #if references; CUBE never
    // reads them): aivWsPhase is the VEC twin of aicWsPhase (both must start 0 so
    // MlaTileWsRowBase agrees across the core pair); gatherSlot alternates per row across
    // the whole launch, never reset per tile. ----
    uint32_t aivWsPhase = 0;
    uint32_t gatherSlot = 0;
};

// Kernel entry export macro: instantiates the gather_mla_v2_<dtype> __global__ entry over
// FusionGatherMLAV2 so units like gather_mla_v2_bfloat16_t.cpp emit the launchable kernel
// (GATHER_SPARSE_KV_CACHE_FUNC_DEFINE is the standalone-gather counterpart).
#define GATHER_MLA_V2_FUNC_DEFINE(dtype)                                                           \
    extern "C" __global__ __aicore__ void gather_mla_v2_##dtype(                                   \
        GM_ADDR qAbsorb, GM_ADDR qr, GM_ADDR kDense, GM_ADDR peDense, GM_ADDR pagedKCache,         \
        GM_ADDR pagedPeCache, GM_ADDR topkIndices, GM_ADDR qk, GM_ADDR oAbsorb,                    \
        GM_ADDR queryStartLoc, GM_ADDR queryLens, GM_ADDR cachedLens, GM_ADDR blockTables,         \
        uint32_t nHeads, uint32_t ropeHeadDim, uint32_t kvLoraRank, uint32_t blockSize,            \
        uint32_t batch, uint32_t blockTableStride, uint32_t maxSeqLen, float scale, uint32_t topK, \
        uint32_t pagedKCacheStride, uint32_t pagedPeCacheStride, uint32_t compressRatio,           \
        uint32_t burstCopySize, GM_ADDR zeroGm)                                                    \
    {                                                                                              \
        FusionGatherMLAV2<dtype> op;                                                               \
        op.Init(qAbsorb, qr, kDense, peDense, pagedKCache, pagedPeCache, topkIndices, qk, oAbsorb, \
                queryStartLoc, queryLens, cachedLens, blockTables, nHeads, ropeHeadDim,            \
                kvLoraRank, blockSize, batch, blockTableStride, maxSeqLen, scale, topK,            \
                pagedKCacheStride, pagedPeCacheStride, compressRatio, burstCopySize, zeroGm);      \
        op.Run();                                                                                  \
    }
