/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 */
#pragma once
#include "hc_act.h"
#include "kernel_macro.h"
#include "kernel_param.h"
#include "kernel_operator.h"
#include "matmul.h"
#include "norm.h"

using namespace AscendC;

// hc_pre_fused: the whole ForwardHcPre pipeline (RMSNorm -> matmul -> hc_act gates ->
// optional merge) in ONE mixed-core launch (KERNEL_TYPE_MIX_AIC_1_2), replacing the
// norm_bfloat16_t / matmul_float / hc_act_float (+ hc_pre_bfloat16_t) operator chain.
//
// Math (identical to the composed host ops; see tests/kernels/test_hc_pre_fused.py):
//   xNorm[m, hcDim] = rmsnorm_noaffine(x[m, hcDim])             bf16 in, fp32 ws
//   mixes[m, mixHc] = xNorm x hcFn^T                            fp32 ws, fp32 GEMM
//   pre[m, K]       = sigmoid(mixes[:, :K]     * scale[0] + base[:K])     + eps
//   post[m, K]      = 2 * sigmoid(mixes[:, K:2K] * scale[1] + base[K:2K])
//   comb[m, K*K]    = sinkhorn(softmax(mixes[:, 2K:] * scale[2] + base[2K:]) + eps)
//   y[m, hidden]    = sum_h pre[h] * x[m, h, hidden]            merge, bf16 out
//
// Pipeline (AIC:AIV = 1:2, full-grid launch; two SyncAll<false> barriers order the
// three phases -- rows spread across the whole core array rather than mTiles tile
// groups, so the AIV-bound norm/act phases never scale down with the tile count
// (the GEMM itself is k-pipeline-latency bound and independent of the tile count)):
//   AIV phase 1: RMSNorm the flat-owned row chunk (block_idx*2+sub of 2*aicNum
//                workers, ceil(m/workers) rows each) into the xNorm fp32 workspace;
//                the SyncAll raise rides PIPE_MTE3 behind the ws stores, so the
//                normed rows are visible to the AIC L1 loads after barrier #1.
//   AIC:         TaskTilesInit once, tiles driven idx = block_idx..block_num stride
//                (a tile covers whole mixes rows), WaitFlags drains FIX, then the
//                barrier raise rides PIPE_FIX behind the fixpipe stores.
//   AIV phase 2: after barrier #2 every mixes row (or split-K partial) is landed;
//                the act rows spread across the full AIV grid like phase 1 (gates +
//                sinkhorn + merge per row).
//
// nLoop == 1 is a host guarantee (n0 >= mixHc, PickMatmulTiling never goes below 64):
// one matmul tile covers a whole mixes row.
//
// Precision parity (UT: tests/kernels/test_hc_pre_fused.py asserts bitwise equality
// for m > 32 and tolerances for the m <= 32 split-K path):
//   - the AIC runs the same Matmul class with the same PickMatmulTiling result as
//     XliteOpMatmul (same k0 -> same L0C accumulation order -> bitwise-equal mixes;
//     swizzle only reorders tiles, never per-tile math);
//   - the act rows re-run hc_act's instruction sequence verbatim, sharing
//     hc_col_normalize / hc_row_normalize / hc_softmax_rows from hc_act.h;
//   - the norm rows replicate norm.h's dispatch: rmsnorm_noaffine_tiled's two-pass
//     scan for hcDim > 6144, norm()'s single-pass sequence (reduce_sum /
//     duplicate_item, including the normDim == 128 cross-repeat special case) for
//     hcDim <= 6144.
//
// mergeMode: 0 = hc_split_sinkhorn (write pre/post/comb, no merge); 1 = hc_act V4
// (merge with the in-kernel pre; pre unused); 2 = ForwardHcPre V4.1 (write the
// sinkhorn pre AND merge with the external preMix routing weights, replacing the
// trailing hc_pre launch). headOnly (hc_head) is derived host-side from
// mixHc == hcMult: mixes is [m, hcMult], only pre (+ merge) runs, post/comb may be
// null GM. preMix is only dereferenced under mergeMode 2, yOut only when merging,
// pre only when mergeMode != 1.

// Split-K decode path (single m-tile, splitK AICs each GEMM one k-slice of it
// m-tile): synchronization is two hardware SyncAll<false> barriers on the full-grid
// launch (#1 publishes the normed rows, #2 retires every slice's fixpiped partial).
// The single tile's rows spread across the full AIV grid for both the norm and the
// act (flat block_idx*2+sub ownership). The fused entry keeps a fixed parameter list
// (the host encodes splitK in m0's high bits); Level-0 vector ops run under the
// ambient mask register (kernel_macro.h's isSetMask=false convention), so the split
// reduce pins the full mask explicitly before its Adds.

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)

// RMSNorm (no-affine, fp32 out) over the row range [rowBegin, rowBegin + rowCount) of
// x [m, normDim] -> ws [m, normDim] fp32. Range-restricted so rows can be spread
// across the full AIV grid (flat block_idx*2+sub ownership). The per-row math
// replicates norm.h's dispatch bitwise (see the class comment).
template <typename Dtype>
__aicore__ inline void rmsnorm_rows_fp32(__gm__ Dtype *input, __gm__ float *output,
                                         uint32_t rowBegin, uint32_t rowCount, uint32_t normDim,
                                         float normEps)
{
    SetAtomicNone();
    // Mask-mode pin: every Level-0 call below carries its own mask value, but the
    // act phase may have left the mask in count mode on this core.
    set_mask_norm();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);

    constexpr int calcPad = VECTOR_MAX_BYTESIZE / sizeof(float);
    uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
    uint64_t laneMask[2] = {0x1, 0x0};
    const float inv_n = (float)1.0 / normDim;

    if (normDim > 6144) {
        // ---- two-pass tiled scan: rmsnorm_noaffine_tiled verbatim, range loop ----
        // Two 8192-element passes per row (re-reads GM in pass 2); sum(x^2)
        // accumulates per tile through ReduceSum into a scalar, rsqrt comes from the
        // lane-0 Sqrt + S-pipe read, and pass 2 scales by the scalar. ~128KB UB.
        const uint32_t tileDim = 8192;
        const uint32_t nTile = DIV_ROUND_UP(normDim, tileDim);

        const uint64_t dtypeLen = ROUND_UP(tileDim * sizeof(Dtype), UB_BUF_ALIGN_SIZE);
        const uint64_t fp32Len = ROUND_UP(tileDim * sizeof(float), UB_BUF_ALIGN_SIZE);

        uint64_t off = 0;
        __ubuf__ Dtype *in0 = reinterpret_cast<__ubuf__ Dtype *>(off);
        off += dtypeLen;
        __ubuf__ Dtype *in1 = reinterpret_cast<__ubuf__ Dtype *>(off);
        off += dtypeLen;
        __ubuf__ Dtype *inArr[2] = {in0, in1};
        const uint32_t inElems = (uint32_t)(dtypeLen / sizeof(Dtype));
        __ubuf__ float *calc = reinterpret_cast<__ubuf__ float *>(off);
        off += fp32Len;
        const uint32_t calcElems = (uint32_t)(fp32Len / sizeof(float));
        __ubuf__ float *outFp0 = reinterpret_cast<__ubuf__ float *>(off);
        off += fp32Len;
        __ubuf__ float *outFp1 = reinterpret_cast<__ubuf__ float *>(off);
        off += fp32Len;
        __ubuf__ float *outFpArr[2] = {outFp0, outFp1};
        const uint32_t outElems = (uint32_t)(fp32Len / sizeof(float));
        // vector_dup/vsqrt landing (32B)
        __ubuf__ float *scalar = reinterpret_cast<__ubuf__ float *>(off);
        const uint32_t scalarElems = ROUND_UP(sizeof(float), UB_BUF_ALIGN_SIZE) / sizeof(float);
        off += ROUND_UP(sizeof(float), UB_BUF_ALIGN_SIZE);
        assert(off <= UB_SIZE);

        // Prime: ID0/ID1 -> in slots 0/1; ID2/ID3 -> out slots 0/1.
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID3);

        for (uint32_t i = 0; i < rowCount; i++) {
            const uint32_t tok = rowBegin + i;
            const uint64_t rowOff = (uint64_t)tok * normDim;

            // Pass 1: accumulate sum(x^2) over tiles.
            float sum_sq = 0.f;
            int curr = 0;
            for (uint32_t t = 0; t < nTile; t++) {
                const uint32_t tileOffset = t * tileDim;
                const uint32_t dLeft = normDim - tileOffset;
                const uint32_t dCur = dLeft < tileDim ? dLeft : tileDim;
                const int repeat = DIV_ROUND_UP(dCur, calcPad);
                const uint32_t dBytes = dCur * sizeof(Dtype);

                // IN: MTE2 load -> V cast to fp32.
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);
                CopyGmToUbufAligned(UbView(inArr[curr], inElems),
                                    GmView(input + rowOff + tileOffset), dBytes);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);
                ConvertInput(UbView(calc, calcElems), UbView(inArr[curr], inElems),
                             (uint16_t)repeat);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);

                // CALC: x^2 -> in-place reduce to calc[0] -> S-pipe gather.
                Mul<float, false>(UbView(calc, calcElems), UbView(calc, calcElems),
                                  UbView(calc, calcElems), fullMask, (uint8_t)repeat,
                                  BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                PipeBarrier<PIPE_V>();
                ReduceSum(calc, calc, dCur);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                WaitFlag<HardEvent::V_S>(EVENT_ID0);
                // Raw UB deref: GetValue's __inout_pipe__(S) adds implicit per-read
                // pipe handling; the V_S pair above orders the ReduceSum result.
                sum_sq += *calc;
                curr = 1 - curr;
            }

            // rsqrt(sum_sq/n + eps): sqrtf is unavailable in AIV -- broadcast via
            // Duplicate, Sqrt one element, read back through S pipe; vrec is
            // low-precision, so invert as scalar 1.0f/x. Lane-0 window (SetMask(1))
            // pinned once for the pair; ResetMask restores full for pass 2.
            SetMask(1);
            Duplicate<float, false>(UbView(scalar, scalarElems), sum_sq * inv_n + normEps, laneMask,
                                    (uint8_t)1, (uint16_t)1, (uint8_t)8);
            PipeBarrier<PIPE_V>();
            Sqrt<float, false>(UbView(scalar, scalarElems), UbView(scalar, scalarElems), laneMask,
                               (uint8_t)1, UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();
            ResetMask();
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            // Raw UB deref: GetValue's __inout_pipe__(S) adds implicit per-read pipe
            // handling; the V_S pair above orders the Sqrt result.
            float sqrt_val = *scalar;
            float rsqrt = 1.0f / sqrt_val;
            PipeBarrier<PIPE_ALL>();

            // Pass 2: y = x * rsqrt. Pass-1 tail left both in slots reusable.
            curr = 0;
            for (uint32_t t = 0; t < nTile; t++) {
                const uint32_t tileOffset = t * tileDim;
                const uint32_t dLeft = normDim - tileOffset;
                const uint32_t dCur = dLeft < tileDim ? dLeft : tileDim;
                const int repeat = DIV_ROUND_UP(dCur, calcPad);
                const uint32_t dBytes = dCur * sizeof(Dtype);

                // IN: re-load x.
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);
                CopyGmToUbufAligned(UbView(inArr[curr], inElems),
                                    GmView(input + rowOff + tileOffset), dBytes);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);
                ConvertInput(UbView(calc, calcElems), UbView(inArr[curr], inElems),
                             (uint16_t)repeat);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);

                // CALC + OUT: x*rsqrt -> fp32 store.
                Muls<float, false>(UbView(calc, calcElems), UbView(calc, calcElems), rsqrt,
                                   fullMask, (uint8_t)repeat, UnaryRepeatParams(1, 1, 8, 8));
                PipeBarrier<PIPE_V>();

                WaitFlag<HardEvent::MTE3_V>(EVENT_ID2 + curr);
                DataCopy(UbView(outFpArr[curr], outElems), UbView(calc, calcElems),
                         DataCopyParams(1, (uint16_t)DIV_ROUND_UP(dCur * sizeof(float), BLOCK_SIZE),
                                        0, 0));
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE3>(EVENT_ID2 + curr);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID2 + curr);
                CopyUbufToGmAligned(GmView(output + rowOff + tileOffset),
                                    UbView(outFpArr[curr], outElems), dCur * sizeof(float));
                SetFlag<HardEvent::MTE3_V>(EVENT_ID2 + curr);
                curr = 1 - curr;
            }
        }
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        PipeBarrier<PIPE_ALL>();
        return;
    }

    // ---- single-pass: norm()'s Rms/no-affine sequence verbatim (cnt_per_token == 1,
    // no weight/bias), reusing norm.h's reduce_sum / duplicate_item so the
    // normDim == 128 cross-repeat special case and the tree-reduce lane order stay
    // identical to the standalone norm_bfloat16_t chain. The whole row fits UB
    // (normDim <= 6144: <= 6144*4B fp32 calc slots).
    const uint32_t total_dim = normDim;
    const uint64_t len_burst = DIV_ROUND_UP(total_dim * sizeof(Dtype), BLOCK_SIZE);
    const uint64_t len_burst_float = DIV_ROUND_UP(total_dim * sizeof(float), BLOCK_SIZE);
    const uint32_t inout_blocksize = ROUND_UP(total_dim * sizeof(Dtype), BLOCK_SIZE);
    const uint32_t inout_blocksize_float = ROUND_UP(total_dim * sizeof(float), BLOCK_SIZE);
    const uint32_t calc_blocksize = ROUND_UP(total_dim * sizeof(float), BLOCK_SIZE);
    const uint64_t repeat = DIV_ROUND_UP(total_dim, calcPad);
    const uint64_t repeat_stride = DIV_ROUND_UP(normDim * sizeof(float), BLOCK_SIZE);
    // The Level-0 full-mask repeats carry the repeat envelopes (repeat x calcPad
    // lanes); copy_count is the element form of the len_burst single 32B-block burst.
    uint32_t copy_count = (uint32_t)(len_burst * BLOCK_SIZE / sizeof(Dtype));
    const uint32_t inElems = (uint32_t)(inout_blocksize / sizeof(Dtype));
    const uint32_t outFloatElems = (uint32_t)(inout_blocksize_float / sizeof(float));
    const uint32_t calcElems = (uint32_t)(calc_blocksize / sizeof(float));

    uint64_t off = 0;
    __ubuf__ Dtype *in0 = reinterpret_cast<__ubuf__ Dtype *>(off);
    off += inout_blocksize;
    __ubuf__ Dtype *in1 = reinterpret_cast<__ubuf__ Dtype *>(off);
    off += inout_blocksize;
    __ubuf__ Dtype *in[2] = {in0, in1};
    __ubuf__ float *out_float0 = reinterpret_cast<__ubuf__ float *>(off);
    off += inout_blocksize_float;
    __ubuf__ float *out_float1 = reinterpret_cast<__ubuf__ float *>(off);
    off += inout_blocksize_float;
    __ubuf__ float *out_float[2] = {out_float0, out_float1};
    __ubuf__ float *calc0 = reinterpret_cast<__ubuf__ float *>(off);
    off += calc_blocksize;
    __ubuf__ float *calc1 = reinterpret_cast<__ubuf__ float *>(off);
    off += calc_blocksize;
    assert(off <= UB_SIZE);

    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
    int inCurr = 0;
    int outCurr = 0;
    for (uint32_t i = 0; i < rowCount; i++) {
        const uint32_t tok = rowBegin + i;
        const uint64_t rowOff = (uint64_t)tok * normDim;

        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0 + inCurr);
        DataCopy(UbView(in[inCurr], inElems), GmView(input + rowOff), copy_count);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0 + inCurr);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0 + inCurr);
        ConvertInput(UbView(calc0, calcElems), UbView(in[inCurr], inElems), (uint16_t)repeat);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + inCurr);
        inCurr = 1 - inCurr;

        // x ^ 2
        Mul<float, false>(UbView(calc1, calcElems), UbView(calc0, calcElems),
                          UbView(calc0, calcElems), fullMask, (uint8_t)repeat,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();
        // x ^ 2 / n
        Muls<float, false>(UbView(calc1, calcElems), UbView(calc1, calcElems), inv_n, fullMask,
                           (uint8_t)repeat, UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        // sum(x ^ 2 / n) (normDim == 128 takes reduce_sum's vcadd special case)
        reduce_sum(calc1, 1, normDim);
        PipeBarrier<PIPE_V>();

        // Level-0 bit-mask calls (mask[0]=lo=0x1, mask[1]=hi=0): lane 0 only. The
        // lane-0 window is pinned once for the Adds/Sqrt pair; the set_vector_mask
        // below restores the full ambient mask for the isSetMask=false chain after.
        uint64_t lane0Mask[2] = {0x1, 0x0};
        set_vector_mask(lane0Mask[1], lane0Mask[0]);
        // sum(x ^ 2 / n) + eps
        Adds<float, false>(UbView(calc1, calcElems), UbView(calc1, calcElems), normEps, lane0Mask,
                           (uint8_t)1,
                           UnaryRepeatParams(1, 1, (uint8_t)repeat_stride, (uint8_t)repeat_stride));
        PipeBarrier<PIPE_V>();
        // sqrt(sum(x ^ 2 / n) + eps)
        Sqrt<float, false>(UbView(calc1, calcElems), UbView(calc1, calcElems), lane0Mask,
                           (uint8_t)1,
                           UnaryRepeatParams(1, 1, (uint8_t)repeat_stride, (uint8_t)repeat_stride));
        PipeBarrier<PIPE_V>();
        set_vector_mask((uint64_t)-1, (uint64_t)-1);

        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);

        // duplicate item (broadcast lane 0 over the whole row)
        duplicate_item(calc1, 1, repeat, normDim);
        PipeBarrier<PIPE_V>();

        // x / sqrt(sum(x ^ 2 / n) + eps)
        Div<float, false>(UbView(calc1, calcElems), UbView(calc0, calcElems),
                          UbView(calc1, calcElems), fullMask, (uint8_t)repeat,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();

        // cast/store: fp32 output staged into the out_float slot, byte-granular row
        // store (b32 primitive) -- norm()'s outFp32 form.
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0 + outCurr);
        DataCopy(UbView(out_float[outCurr], outFloatElems), UbView(calc1, calcElems),
                 DataCopyParams(1, (uint16_t)len_burst_float, 0, 0));
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0 + outCurr);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0 + outCurr);
        DataCopyPad(GmView(output + rowOff), UbView(out_float[outCurr], outFloatElems),
                    DataCopyExtParams(1, total_dim * sizeof(float), 0, 0, 0));
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0 + outCurr);
        outCurr = 1 - outCurr;
    }
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    PipeBarrier<PIPE_ALL>();
}

#endif  // __DAV_C220_VEC__ || __DAV_C310_VEC__

template <typename Dtype>
class HcPreFused
{
public:
    __aicore__ inline HcPreFused()
    {
    }

    // GM bindings + tile geometry; runs on both the AIC and the AIV (MIX_AIC_1_2).
    // Task type is set by the entry macro before Init. block_idx/block_num stay raw
    // CCE builtins (the AscendC block-id API is subblock-flattened on the AIV, which
    // would desynchronize the flat group ownership); GetSubBlockIdx() is safe
    // (cxa.h's Init note). Split-K decode path: the host encodes splitK in
    // m0's high bits (m0 = m0 | splitK << 16; > 1 enables) and carves the per-slice
    // [m, mixHc] fp32 partials out of the tail of mixesWs (rows [m, (1+splitK)*m);
    // the single-slice path keeps rows [0, m)). The kernel ABI delivers a fixed arg
    // budget, so the launch arg list is fixed at 21 parameters.
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR hcFn, GM_ADDR hcScale, GM_ADDR hcBase,
                                GM_ADDR xNormWs, GM_ADDR mixesWs, GM_ADDR post, GM_ADDR comb,
                                GM_ADDR pre, GM_ADDR preMix, GM_ADDR yOut, uint32_t m,
                                uint32_t mixHc, uint32_t hcDim, uint32_t hcMult, float normEps,
                                float hcEps, uint32_t sinkhornIters, uint32_t mergeMode,
                                uint64_t m0, uint64_t n0, uint64_t k0)
    {
        this->x = (__gm__ Dtype *)x;
        this->hcFn = (__gm__ float *)hcFn;
        this->hcScale = (__gm__ float *)hcScale;
        this->hcBase = (__gm__ float *)hcBase;
        this->xNormWs = (__gm__ float *)xNormWs;
        this->mixesWs = (__gm__ float *)mixesWs;
        this->splitK = (uint32_t)(m0 >> 16);
        this->m0 = (uint32_t)(m0 & 0xffffu);
        // Partials region: rows [m, (1+splitK)*m) of the oversized mixes ws (the host
        // allocates (1+splitK)*m rows; the final mixes stay rows [0, m)). mixesWs is
        // the raw GM_ADDR byte pointer, so the row offset must scale by sizeof(float).
        this->mixPartWs = (__gm__ float *)(mixesWs + (uint64_t)m * mixHc * sizeof(float));
        // kSlice = ceil(hcDim/splitK); tail slices clamp to hcDim (AIC side). Every
        // slice non-empty is a HOST contract: the host re-derives splitK so
        // (splitK-1)*kSlice < hcDim -- do not change splitK host-side without keeping
        // that invariant (an empty slice would be skipped by the AIC but summed by
        // the AIV act).
        this->kSlice = this->splitK > 1 ? DIV_ROUND_UP(hcDim, this->splitK) : hcDim;
        this->post = (__gm__ float *)post;
        this->comb = (__gm__ float *)comb;
        this->pre = (__gm__ float *)pre;
        this->preMix = (__gm__ float *)preMix;
        this->yOut = (__gm__ Dtype *)yOut;

        this->m = m;
        this->mixHc = mixHc;
        this->hcDim = hcDim;
        this->hcMult = hcMult;
        this->hidden = hcDim / hcMult;
        this->normEps = normEps;
        this->hcEps = hcEps;
        this->sinkhornIters = sinkhornIters;
        this->mergeMode = mergeMode;
        this->headOnly = mixHc == hcMult;
        this->doMerge = mergeMode != 0;
        this->writePre = mergeMode != 1;
        this->extPre = mergeMode == 2;
        this->n0 = n0;
        this->k0 = k0;
    }

    __aicore__ inline void Run()
    {
#if defined(__DAV_C220_CUBE__) || defined(__DAV_C310_CUBE__)
        RunAic();
#elif defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
        RunAiv();
#endif
    }

#if defined(__DAV_C220_CUBE__) || defined(__DAV_C310_CUBE__)

    // AIC stage: the standalone matmul_float GEMM over the normed rows. Same Matmul
    // class + tiling as XliteOpMatmul -> bitwise equal mixes for the non-split path
    // (see the class comment). Synchronization is two full-grid SyncAll<false>
    // barriers with the AIV side (see RunAiv): #1 orders every AIV's normed xNorm
    // rows ahead of the AIC L1 loads, #2 retires every tile's fixpiped mixes (or
    // every split-K slice's partial) ahead of the AIV act. Rows spread across the
    // whole core array (not mTiles tile groups) so the AIV-bound norm/act phases
    // never scale down with the tile count (the GEMM itself is k-pipeline-latency
    // bound and independent of the tile count).
    __aicore__ inline void RunAic()
    {
        Matmul<float, float, float> matmulOp;
        matmulOp.Init(m0, n0, k0, false /*bias*/, false /*deqScale*/, 0 /*transpose*/, 0 /*nz*/,
                      0 /*swizzle: linear tile order == pipeline order*/);
        matmulOp.SetFlags();
        SyncAll<false>();
        if (splitK > 1) {
            // Decode split-K (single m-tile): each of the splitK AICs computes one
            // k-slice of the tile into its partials slot (the AIV act sums the
            // slices). AICs beyond splitK join both barriers without slicing.
            if (block_idx < splitK) {
                // Per-slice k range [kOff, min(kOff+kSlice, hcDim)): the host
                // contract keeps every slice >= 1 and the tail clamps to hcDim.
                const uint32_t kOff = block_idx * kSlice;
                if (kOff < hcDim) {  // host contract: every slice non-empty (see Init)
                    const uint32_t kTail = hcDim - kOff;
                    const uint32_t kLen = kTail < kSlice ? kTail : kSlice;
                    int64_t tiles = matmulOp.TaskTilesInit(
                        reinterpret_cast<GM_ADDR>(xNormWs + kOff),
                        reinterpret_cast<GM_ADDR>(hcFn + kOff),
                        reinterpret_cast<GM_ADDR>(mixPartWs + (uint64_t)block_idx * m * mixHc),
                        nullptr, nullptr, m, mixHc, kLen, static_cast<int>(hcDim), -1,
                        static_cast<int>(hcDim));
                    matmulOp.RunTileByIdx(0);
                }
            }
            matmulOp.WaitFlags();
            SyncAll<false>();
            return;
        }
        int64_t tiles = matmulOp.TaskTilesInit(
            reinterpret_cast<GM_ADDR>(xNormWs), reinterpret_cast<GM_ADDR>(hcFn),
            reinterpret_cast<GM_ADDR>(mixesWs), nullptr, nullptr, m, mixHc, hcDim);
        // nLoop == 1 is a host guarantee (n0 >= mixHc): each tile covers a whole
        // mixes row block, so tiles == mTiles.
        for (int64_t idx = block_idx; idx < tiles; idx += block_num) {
            matmulOp.RunTileByIdx(idx);
        }
        matmulOp.WaitFlags();
        SyncAll<false>();
    }

#elif defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)

    // AIV stage: phase 1 norms the flat-owned row chunk into the xNorm ws; phase 2
    // (after the barriers) runs the hc_act rows. Splitting the phases keeps the
    // matmul overlapped with the norm stream and the UB plans disjoint (the two
    // phases never interleave on one core).
    __aicore__ inline void RunAiv()
    {
        const uint32_t sub = GetSubBlockIdx();

        // ---- phase 1: RMSNorm -> xNorm ws, rows spread across the full grid ----
        // (block_num groups x 2 subcores, flat block_idx*2+sub ownership): the norm
        // cost per core scales down with the core count.
        const uint32_t workers = block_num * 2;
        const uint32_t flat = block_idx * 2 + sub;
        const uint32_t chunk = DIV_ROUND_UP(m, workers);
        const uint32_t normBegin = flat * chunk;
        if (normBegin < m) {
            const uint32_t normCnt = chunk < m - normBegin ? chunk : m - normBegin;
            rmsnorm_rows_fp32<Dtype>(x, xNormWs, normBegin, normCnt, hcDim, normEps);
        }

        // No local PIPE_ALL: rmsnorm_rows_fp32's tail already drains its MTE3
        // stores, and the SyncAll pair below is the cross-core barrier.
        // Two hardware barriers with the AIC side (see RunAic): #1 publishes the
        // normed rows; #2 retires every tile's fixpiped mixes (split-K: every
        // slice's partial), so the act reads landed GM data.
        SyncAll<false>();
        SyncAll<false>();
        RunActRows();
    }

private:
    // hc_act's per-row body verbatim (hc_act.h hc_act<Dtype>, preSum=1 branch +
    // !preSum pre write, headOnly branches intact), with the rows spread across the
    // full AIV grid (flat block_idx*2+sub ownership; the merge coefficient optionally
    // taken from the external preMix row (mergeMode 2) instead of the in-kernel
    // sigmoid output). Runs after the second SyncAll: every mixes row / split-K
    // partial is landed.
    __aicore__ inline void RunActRows()
    {
        const uint32_t sub = GetSubBlockIdx();

        SetAtomicNone();
        // Pin mask mode to norm at entry: the Level-0 calls below (Add/Muls/Exp/Adds/
        // Div, WholeReduceSum/WholeReduceMax, Gather) only supply mask values, not the
        // mode, so the norm phase's pin has aged through count-form calls.
        set_mask_norm();
        set_vector_mask((uint64_t)-1, (uint64_t)-1);

        constexpr int calcPad = VECTOR_MAX_BYTESIZE / sizeof(float);  // fp32 elems per full vector
        // Bit-masks below assume all segments fit in one fp32 vector (64 lanes): pre/post/comb
        // together occupy at most 2*hcMult + hcMult*hcMult bits, and (1ULL << (hcMult*hcMult)) is
        // UB at hcMult>=8. Enforce hcMult in [1,7].
        assert(hcMult >= 1 && hcMult <= 7);
        const uint32_t combElems = hcMult * hcMult;
        const uint32_t prePostBytes = hcMult * sizeof(float);
        const uint64_t lenPrePost = ROUND_UP(prePostBytes, VECTOR_MAX_BYTESIZE);
        int repeat = DIV_ROUND_UP(hcMult, calcPad);

        const uint64_t maskPre = (hcMult >= 64) ? (uint64_t)-1 : ((1ULL << hcMult) - 1);
        const uint64_t maskPost = maskPre << hcMult;
        const uint64_t maskPrePost = maskPre | (headOnly ? 0 : maskPost);
        const uint64_t maskComb =
            headOnly ? 0 : (((1ULL << (hcMult * hcMult)) - 1) << (2 * hcMult));
        const uint64_t maskAll = maskPrePost | maskComb;
        // Level-0 bit-mask operands (mask[0]=lo, mask[1]=hi), one per masked call.
        uint64_t maskPreArr[2] = {maskPre, 0};
        uint64_t maskPostArr[2] = {maskPost, 0};
        uint64_t maskCombArr[2] = {maskComb, 0};
        uint64_t maskAllArr[2] = {maskAll, 0};
        uint64_t maskPrePostArr[2] = {maskPrePost, 0};

        const uint64_t baseUbBytes = mixHc * sizeof(float);
        const uint64_t lenBaseUb = ROUND_UP(baseUbBytes, VECTOR_MAX_BYTESIZE);

        // UB layout keeps hc_act's 0-based byte-offset plan; segments stay raw __ubuf__
        // pointers, ping-pong pairs aggregate into two-element arrays. Views bind at
        // each use site via UbView so the tensor position stays compile-time. The plan
        // aliases the norm phase's buffers: the phases never interleave on one core
        // (phase 1 fully precedes this call), separated by its trailing PIPE_ALL.
        const uint32_t baseElems = (uint32_t)(lenBaseUb / sizeof(float));
        const uint32_t prePostElems = (uint32_t)(lenPrePost / sizeof(float));
        uint64_t off = 0;
        __ubuf__ float *mixesUb0 = reinterpret_cast<__ubuf__ float *>(off);
        off += lenBaseUb;
        __ubuf__ float *mixesUb1 = reinterpret_cast<__ubuf__ float *>(off);
        off += lenBaseUb;
        __ubuf__ float *mixesUb[2] = {mixesUb0, mixesUb1};

        __ubuf__ float *calcUb = reinterpret_cast<__ubuf__ float *>(off);
        off += lenBaseUb;

        __ubuf__ float *postOut0 = reinterpret_cast<__ubuf__ float *>(off);
        off += lenPrePost;
        __ubuf__ float *postOut1 = reinterpret_cast<__ubuf__ float *>(off);
        off += lenPrePost;
        __ubuf__ float *combOut0 = reinterpret_cast<__ubuf__ float *>(off);
        off += lenBaseUb;
        __ubuf__ float *combOut1 = reinterpret_cast<__ubuf__ float *>(off);
        off += lenBaseUb;
        __ubuf__ float *postOut[2] = {postOut0, postOut1};
        __ubuf__ float *combOut[2] = {combOut0, combOut1};

        const uint32_t hcMultAlign = ROUND_UP(hcMult, BLOCK_SIZE / sizeof(float));  // hcMult=4 -> 8
        const uint64_t combAlignBytes = hcMult * hcMultAlign * sizeof(float);       // 4*8*4 = 128B
        const uint64_t lenCombAlign = ROUND_UP(combAlignBytes, VECTOR_MAX_BYTESIZE);  // 256B
        const int combRep = DIV_ROUND_UP(hcMult * hcMultAlign, calcPad);
        const uint32_t combAlignElems = (uint32_t)(lenCombAlign / sizeof(float));
        __ubuf__ float *combAlign = reinterpret_cast<__ubuf__ float *>(off);
        off += lenCombAlign;

        __ubuf__ float *baseUb = reinterpret_cast<__ubuf__ float *>(off);
        off += lenBaseUb;

        __ubuf__ float *colBuf = reinterpret_cast<__ubuf__ float *>(off);  // colSum scratch
        off += lenPrePost;

        __ubuf__ float *scalarBuf = reinterpret_cast<__ubuf__ float *>(off);
        off += lenCombAlign;
        __ubuf__ float *brcbBuf = reinterpret_cast<__ubuf__ float *>(off);
        // Widened to the batched broadcast window (G tokens); the per-token
        // window is its prefix.
        off += headOnly ? lenCombAlign
                        : ROUND_UP((uint64_t)HC_BATCH_GROUP * hcMult * hcMultAlign * sizeof(float),
                                   VECTOR_MAX_BYTESIZE);

        __ubuf__ float *onesUb = reinterpret_cast<__ubuf__ float *>(off);  // 1.0 for Div-based 1/x
        off += lenPrePost;
        __ubuf__ float *scaleUb =
            reinterpret_cast<__ubuf__ float *>(off);  // {scalePre[,post,comb]}
        off += lenPrePost;
        __ubuf__ uint32_t *offRamp =
            reinterpret_cast<__ubuf__ uint32_t *>(off);  // Gather byte ramp
        off += lenPrePost;
        // Split-K partial rows: one UB slot per slice (no reuse), so the whole reduce
        // needs a single MTE2 batch + one MTE2/V sync and no per-slice flag churn.
        __ubuf__ float *mixPartsUb = reinterpret_cast<__ubuf__ float *>(off);
        off += (splitK > 1 ? splitK - 1 : 1) * lenBaseUb;

        const uint64_t residDtypeLen = ROUND_UP(hcMult * hidden * sizeof(Dtype), UB_BUF_ALIGN_SIZE);
        // yDtypeLen must hold the fp32->Dtype ConvertOutput's 64-lane envelope
        // (vecRep x calcPad), else hidden%64 != 0 spills it into the next slot.
        const uint64_t yDtypeLen = ROUND_UP(hidden * sizeof(Dtype), calcPad * sizeof(Dtype));
        // xFp32 stages ONE h row only: staging the whole [hcMult, hidden] block
        // overflowed UB once hcMult*hidden passed 16384 (hcDim 20480 configs died
        // with a VEC UB-out-of-bounds; the same plan shape also breaks the standalone
        // hc_act there). The convert of row h now interleaves with its Axpy below.
        // Rounding to VECTOR_MAX_BYTESIZE keeps the 64-lane conv/Axpy envelope
        // (calcPad=64 fp32) inside this and the adjacent yCalc segment — with only
        // 32B rounding, the fill lanes of a hidden%64 != 0 row spill into yCalc's
        // start (and past it into preOut) and clobber the accumulated merge result.
        const uint64_t mergeFp32Len = ROUND_UP(hidden * sizeof(float), VECTOR_MAX_BYTESIZE);
        const uint32_t residElems = (uint32_t)(residDtypeLen / sizeof(Dtype));
        const uint32_t yElems = (uint32_t)(yDtypeLen / sizeof(Dtype));
        const uint32_t mergeF32Elems = (uint32_t)(mergeFp32Len / sizeof(float));
        __ubuf__ float *preOut0 = nullptr;  // bound when writePre
        __ubuf__ float *preOut1 = nullptr;
        __ubuf__ Dtype *inDtype0 = nullptr;  // bound when doMerge
        __ubuf__ Dtype *inDtype1 = nullptr;
        __ubuf__ Dtype *outDtype0 = nullptr;
        __ubuf__ Dtype *outDtype1 = nullptr;
        __ubuf__ float *xFp32 = nullptr;
        __ubuf__ float *yCalc = nullptr;
        __ubuf__ float *preGather = nullptr;  // mergeMode 2: pre-lane staging for the pre write
        __ubuf__ float *preMixRowArr[2] = {nullptr, nullptr};  // mergeMode 2: ext coefficient rows
        if (doMerge) {
            // IO slot 0/1: residual [hcMult, hidden] bf16 in, y [hidden] bf16 out.
            inDtype0 = reinterpret_cast<__ubuf__ Dtype *>(off);
            off += residDtypeLen;
            outDtype0 = reinterpret_cast<__ubuf__ Dtype *>(off);
            off += yDtypeLen;
            inDtype1 = reinterpret_cast<__ubuf__ Dtype *>(off);
            off += residDtypeLen;
            outDtype1 = reinterpret_cast<__ubuf__ Dtype *>(off);
            off += yDtypeLen;
            xFp32 = reinterpret_cast<__ubuf__ float *>(off);  // one h row, fp32
            off += mergeFp32Len;
            yCalc = reinterpret_cast<__ubuf__ float *>(off);  // sum_h pre[h]*x
            off += mergeFp32Len;
        }
        if (writePre) {
            preOut0 = reinterpret_cast<__ubuf__ float *>(off);
            off += lenPrePost;
            preOut1 = reinterpret_cast<__ubuf__ float *>(off);
            off += lenPrePost;
            if (extPre) {
                preGather = reinterpret_cast<__ubuf__ float *>(off);
                off += lenPrePost;
                // preMixRow is double-slotted (curr-indexed) like mixesUb: token k+1
                // overwrites the OTHER slot, so its MTE2 load -- armed only by the
                // PREVIOUS token's release -- is never ordered against this token's
                // S-pipe coefficient reads. The k/k+2 slot-reuse pair is the one the
                // merge-tail release orders (see the release site below).
                preMixRowArr[0] = reinterpret_cast<__ubuf__ float *>(off);
                off += lenPrePost;
                preMixRowArr[1] = reinterpret_cast<__ubuf__ float *>(off);
                off += lenPrePost;
            } else {
                // Reused as the merge accumulator when doMerge: size it for the
                // accumulator's 64-lane envelope, not just the Gather staging.
                yCalc = reinterpret_cast<__ubuf__ float *>(off);  // Gather pre staging
                off += doMerge && mergeFp32Len > lenPrePost ? mergeFp32Len : lenPrePost;
            }
        }
        __ubuf__ float *preOut[2] = {preOut0, preOut1};
        __ubuf__ Dtype *inDtypeArr[2] = {inDtype0, inDtype1};
        __ubuf__ Dtype *outDtypeArr[2] = {outDtype0, outDtype1};
        const uint32_t yCalcElems = doMerge ? mergeF32Elems : prePostElems;
        // [G] comb staging (the per-token path keeps combAlign/combOut);
        // scalarBuf/colBuf already cover the batched windows (G*hcMult <= 56).
        const uint32_t combBatchElems = HC_BATCH_GROUP * hcMult * hcMultAlign;
        __ubuf__ float *combBatch = headOnly ? nullptr : reinterpret_cast<__ubuf__ float *>(off);
        if (!headOnly) {
            off += ROUND_UP((uint64_t)combBatchElems * sizeof(float), VECTOR_MAX_BYTESIZE);
        }
        assert(off <= UB_SIZE);

        // GM operands stay raw __gm__ pointers; row addressing goes through GmView(ptr +
        // offset) at each use site. post/comb/pre/preMix/yOut may be null on the unused
        // paths and are only dereferenced under the matching mode branch.
        CopyGmToUbufAligned(UbView(baseUb, baseElems), GmView(hcBase), (uint32_t)baseUbBytes);
        const uint32_t scaleBytes = headOnly ? sizeof(float) : 3 * sizeof(float);
        CopyGmToUbufAligned(UbView(scaleUb, prePostElems), GmView(hcScale), scaleBytes);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        // Raw UB derefs: GetValue's __inout_pipe__(S) adds implicit per-read pipe
        // handling; the MTE2_S pair above orders the GM->UB scale loads this reads.
        float scalePre = scaleUb[0];
        float scalePost = headOnly ? 0.0f : scaleUb[1];
        float scaleComb = headOnly ? 0.0f : scaleUb[2];
        if (!headOnly) {
            for (uint32_t p = 0; p < hcMult; p++) {
                offRamp[p] = (uint32_t)(p * sizeof(float));
            }
        }
        // Level-0 under the entry-pinned full window (count = repeat x 64-lane envelope);
        // nothing between the entry pin and here touches the register.
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        Duplicate<float, false>(UbView(onesUb, prePostElems), 1.0f, fullMask, (uint8_t)repeat,
                                (uint16_t)1, (uint8_t)8);

        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        if (!headOnly) {
            // comb writeback ping-pong uses EVENT_ID2/3; head mode skips it entirely.
            SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
        }
        SetFlag<HardEvent::MTE3_V>(EVENT_ID6);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID7);
        // Merge loop-invariant constants (hidden is the per-row merge dim, fixed across
        // tokens).
        const int vecRep = DIV_ROUND_UP(hidden, calcPad);  // vector repeats over hidden
        const uint32_t dBytes = hidden * sizeof(Dtype);
        int curr = 0;
        // Rows spread across the full AIV grid (flat ownership, see RunAiv): the
        // per-row gate+sinkhorn chain parallelizes with the core count.
        const uint32_t workers = block_num * 2;
        const uint32_t flat = block_idx * 2 + sub;
        const uint32_t chunk = DIV_ROUND_UP(m, workers);
        const uint32_t actBegin = flat * chunk;
        const uint32_t actEnd = actBegin + chunk < m ? actBegin + chunk : m;
        // Batched-sinkhorn groups: the first fullGroups * HC_BATCH_GROUP tokens of
        // this AIV's flat range stage their comb Gathers into combBatch and run the
        // whole Sinkhorn per group (phase 2 in the loop below); head mode and the
        // tail tokens keep the per-token path.
        const uint32_t tokensThisAiv = actBegin < m ? actEnd - actBegin : 0;
        const uint32_t fullGroups = headOnly ? 0 : tokensThisAiv / HC_BATCH_GROUP;
        const uint32_t groupTokens = fullGroups * HC_BATCH_GROUP;
        const int combRepBatch = (int)(combBatchElems / (uint32_t)calcPad);
        const uint32_t combBatchRowElems = hcMult * hcMultAlign;
        for (uint32_t process = actBegin; process < actEnd; process++) {
            const uint64_t mixOff = (uint64_t)process * mixHc;
            const uint64_t xBase = (uint64_t)process * hcMult * hidden;
            const uint64_t yRow = (uint64_t)process * hidden;
            const uint32_t tok = process - actBegin;
            const bool batched = tok < groupTokens;
            const uint32_t k = batched ? tok % HC_BATCH_GROUP : 0;

            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);
            if (splitK > 1) {
                // Decode split-K: the tile's mixes row is the fp32 sum of the
                // splitK per-slice partials (each AIC's fixpiped L0C tile over its
                // own k range). Load slice 0 into the mixes slot, the rest into the
                // scratch, and accumulate lane-wise; the k-summation order differs
                // from the single-slice GEMM (~1e-6 relative, see the host note).
                CopyGmToUbufAligned(UbView(mixesUb[curr], baseElems), GmView(mixPartWs + mixOff),
                                    (uint32_t)baseUbBytes);
                // Batch-load slices 1..splitK-1 into their own UB slots (MTE2
                // in-order), one sync, then accumulate lane-wise.
                for (uint32_t s = 1; s < splitK; s++) {
                    CopyGmToUbufAligned(
                        UbView(mixPartsUb + (uint64_t)(s - 1) * baseElems, baseElems),
                        GmView(mixPartWs + (uint64_t)s * m * mixHc + mixOff),
                        (uint32_t)baseUbBytes);
                }
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);
                PipeBarrier<PIPE_V>();
                set_vector_mask(maskAllArr[1], maskAllArr[0]);
                for (uint32_t s = 1; s < splitK; s++) {
                    Add<float, false>(
                        UbView(mixesUb[curr], baseElems), UbView(mixesUb[curr], baseElems),
                        UbView(mixPartsUb + (uint64_t)(s - 1) * baseElems, baseElems), maskAllArr,
                        (uint8_t)repeat, BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                    PipeBarrier<PIPE_V>();
                }
            } else {
                CopyGmToUbufAligned(UbView(mixesUb[curr], baseElems), GmView(mixesWs + mixOff),
                                    (uint32_t)baseUbBytes);
            }
            if (extPre) {
                CopyGmToUbufAligned(UbView(preMixRowArr[curr], prePostElems),
                                    GmView(preMix + (uint64_t)process * hcMult), prePostBytes);
            }
            if (doMerge) {
                for (uint32_t h = 0; h < hcMult; h++) {
                    CopyGmToUbufAligned(UbView(inDtypeArr[curr], residElems)[h * hidden],
                                        GmView(x + xBase + h * hidden), dBytes);
                }
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);
            if (extPre) {
                // The merge coefficient is scalar-read below: order the MTE2
                // preMixRow load into the S pipe on its own event id.
                SetFlag<HardEvent::MTE2_S>(EVENT_ID5);
            }
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);

#if __NPU_ARCH__ == 3510
            if (doMerge) {
                // VF leaves the Level-0 mask register stale; pin before the isSetMask=false
                // Duplicate.
                set_vector_mask((uint64_t)-1, (uint64_t)-1);
                Duplicate<float, false>(UbView(yCalc, yCalcElems), 0.0f, fullMask, (uint8_t)vecRep,
                                        (uint16_t)1, (uint8_t)8);
            }
            // Whole gate chain in one register-resident VF call (HcSigmoidVF above);
            // head mode takes the pre-only window (count = hcMult).
            if (headOnly) {
                asc_vf_call<HcSigmoidVF<true>>(calcUb, mixesUb[curr], baseUb, scalePre, scalePost,
                                               scaleComb, hcEps, hcMult, hcMult, (uint16_t)repeat);
            } else {
                asc_vf_call<HcSigmoidVF<false>>(calcUb, mixesUb[curr], baseUb, scalePre, scalePost,
                                                scaleComb, hcEps, mixHc, hcMult, (uint16_t)repeat);
            }
            // Drain the VF's stores before the comb/post Gathers and the merge consume calcUb.
            PipeBarrier<PIPE_V>();
            // WAR release of mixesUb[curr] behind the whole VF read; extPre defers it
            // into the merge block: the gate drain still precedes the merge's S-pipe
            // coefficient reads, and the next consumer of this event (token k+2)
            // overwrites the same preMixRow slot.
            if (!extPre) {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);
            }
#else
            Muls(UbView(calcUb, baseElems), UbView(mixesUb[curr], baseElems), scalePre, maskPreArr,
                 (uint8_t)repeat, UnaryRepeatParams(1, 1, 8, 8));
            if (!headOnly) {
                Muls(UbView(calcUb, baseElems), UbView(mixesUb[curr], baseElems), scalePost,
                     maskPostArr, (uint8_t)repeat, UnaryRepeatParams(1, 1, 8, 8));
                Muls(UbView(calcUb, baseElems), UbView(mixesUb[curr], baseElems), scaleComb,
                     maskCombArr, (uint8_t)repeat, UnaryRepeatParams(1, 1, 8, 8));
            }
            if (doMerge) {
                // Pin the full window the Add/sigmoid chain below consumes, and
                // zero the merge accumulator; the per-h residual convert runs next
                // to its Axpy (see the late merge block).
                set_vector_mask((uint64_t)-1, (uint64_t)-1);
                Duplicate<float, false>(UbView(yCalc, yCalcElems), 0.0f, fullMask, (uint8_t)vecRep,
                                        (uint16_t)1, (uint8_t)8);
            }
            PipeBarrier<PIPE_V>();  // Muls(calcUb<-mixesUb) must drain before MTE2 reuses mixesUb
            // extPre defers the release into the merge block (see the 3510 comment).
            if (!extPre) {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);
            }

            // `mixes*scale + base` is shared by pre/post/comb.
            Add(UbView(calcUb, baseElems), UbView(calcUb, baseElems), UbView(baseUb, baseElems),
                maskAllArr, (uint8_t)repeat, BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            PipeBarrier<PIPE_V>();
            // Sigmoid chain runs only on pre+post lanes (comb is not sigmoided).
            // The 4-call chain shares maskPrePostArr, pinned once instead of each
            // call re-emitting it.
            set_vector_mask(maskPrePostArr[1], maskPrePostArr[0]);
            Muls<float, false>(UbView(calcUb, baseElems), UbView(calcUb, baseElems), -1.0f,
                               maskPrePostArr, (uint8_t)repeat, UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();
            Exp<float, false>(UbView(calcUb, baseElems), UbView(calcUb, baseElems), maskPrePostArr,
                              (uint8_t)repeat, UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();
            Adds<float, false>(UbView(calcUb, baseElems), UbView(calcUb, baseElems), 1.0f,
                               maskPrePostArr, (uint8_t)repeat, UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();
            Div<float, false>(UbView(calcUb, baseElems), UbView(onesUb, prePostElems),
                              UbView(calcUb, baseElems), maskPrePostArr, (uint8_t)repeat,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            PipeBarrier<PIPE_V>();
            // pre = sigmoid + eps (maskPre, always); post = 2*sigmoid, no eps (maskPost,
            // headOnly skips it). Each sub window is pinned once; the calls read it.
            set_vector_mask(maskPreArr[1], maskPreArr[0]);
            Adds<float, false>(UbView(calcUb, baseElems), UbView(calcUb, baseElems), hcEps,
                               maskPreArr, (uint8_t)repeat, UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();
#endif
            if (!headOnly) {
#if !(__NPU_ARCH__ == 3510)
                set_vector_mask(maskPostArr[1], maskPostArr[0]);
                Muls<float, false>(UbView(calcUb, baseElems), UbView(calcUb, baseElems), 2.0f,
                                   maskPostArr, (uint8_t)repeat, UnaryRepeatParams(1, 1, 8, 8));
                PipeBarrier<PIPE_V>();
#endif
                if (batched && k == 0) {
                    // Phase-2 comb GM copies of the previous group may still be
                    // draining MTE3; the Gathers below overwrite combBatch, so wait
                    // (token 0 only -- the wait is program-order for the whole group).
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
                }
                // Gather Level-2 with count=hcMult (<64) lowers to the same bit-masked
                // vgather (dstRepStride=8, repeat=1); the source is addressed as base
                // tensor + byte offset.
                __ubuf__ float *combStage =
                    batched ? combBatch + (uint64_t)k * combBatchRowElems : combAlign;
                for (uint32_t r = 0; r < hcMult; r++) {
                    Gather(UbView(combStage, hcMult * hcMultAlign)[r * hcMultAlign],
                           UbView(calcUb, baseElems), UbView(offRamp, prePostElems),
                           (uint32_t)((2 * hcMult + r * hcMult) * sizeof(float)), hcMult);
                }
            }
            PipeBarrier<PIPE_V>();

            if (writePre) {
                // Gather the sigmoided pre lanes for the GM pre write (mergeMode 0/2;
                // hc_act's !preSum staging -- under mergeMode 2 the yCalc merge
                // accumulator is live, so the lanes stage into preGather instead).
                Gather(UbView(extPre ? preGather : yCalc, prePostElems), UbView(calcUb, baseElems),
                       UbView(offRamp, prePostElems), 0, hcMult);
                PipeBarrier<PIPE_V>();
            }

            if (doMerge) {
                // y = sum_h pre[h]*x[h,hidden]
                if (extPre) {
                    WaitFlag<HardEvent::MTE2_S>(EVENT_ID5);
                } else {
                    SetFlag<HardEvent::V_S>(EVENT_ID4);
                    WaitFlag<HardEvent::V_S>(EVENT_ID4);
                }
                // The chain above leaves a partial window in the register (gather
                // count residue in merge mode, post-sigmoid lane mask in head mode);
                // pin the full window the Level-0 Axpy reads.
                set_vector_mask((uint64_t)-1, (uint64_t)-1);
                for (uint32_t h = 0; h < hcMult; h++) {
                    // Raw UB deref: GetValue's __inout_pipe__(S) adds implicit
                    // per-read pipe handling; the MTE2_S pair (external pre) or the
                    // V_S pair (in-kernel pre) above orders the coefficient.
                    float preH = extPre ? preMixRowArr[curr][h] : calcUb[h];
                    // Convert row h's bf16 residual slice into the hidden-sized
                    // fp32 buffer, then fold: xFp32 only ever holds one h, and
                    // convert+fold stay in the original h order (bitwise-equal).
                    // Chunked because the conversion repeat count is 8-bit.
                    for (int chunk = 0; chunk < vecRep; chunk += VECTOR_MAX_REPEAT) {
                        const int rep = (vecRep - chunk) < VECTOR_MAX_REPEAT ? (vecRep - chunk)
                                                                             : VECTOR_MAX_REPEAT;
                        ConvertInput(
                            UbView(xFp32, mergeF32Elems)[chunk * calcPad],
                            UbView(inDtypeArr[curr], residElems)[h * hidden + chunk * calcPad],
                            (uint16_t)rep);
                    }
                    Axpy<float, float, false>(UbView(yCalc, yCalcElems),
                                              UbView(xFp32, mergeF32Elems), preH, fullMask,
                                              (uint8_t)vecRep, UnaryRepeatParams(1, 1, 8, 8));
                    PipeBarrier<PIPE_V>();
                }
                if (extPre) {
                    // Release the deferred MTE2 window: this V marker retires behind
                    // the whole Axpy chain and each preH scalar read gates its own
                    // Axpy issue, so every S-pipe read of preMixRowArr[curr] has
                    // retired before the next user of EVENT_ID0+curr (token k+2) may
                    // overwrite this slot. Token k+1 wrote the other slot.
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);
                }
            }

            WaitFlag<HardEvent::MTE3_V>(EVENT_ID6 + curr);
            if (doMerge) {
                // ConvertOutput dispatches the round mode per dtype (fp16: CAST_NONE,
                // bf16: CAST_RINT) -- both round-to-nearest-even, split only because
                // dav_c220 implements CAST_NONE for f32->f16 but not f32->bf16. Its
                // Cast reads the mask register; the gather/axpy chain leaves count
                // residue, restore full.
                set_vector_mask((uint64_t)-1, (uint64_t)-1);
                ConvertOutput(UbView(outDtypeArr[curr], yElems), UbView(yCalc, yCalcElems),
                              (uint16_t)vecRep);
            }
            if (writePre) {
                const uint32_t preBlocks = lenPrePost / BLOCK_SIZE;
                DataCopy(UbView(preOut[curr], prePostElems),
                         UbView(extPre ? preGather : yCalc, prePostElems),
                         DataCopyParams(1, (uint16_t)preBlocks, 0, 0));
            }
            if (!headOnly) {
                Gather(UbView(postOut[curr], prePostElems), UbView(calcUb, baseElems),
                       UbView(offRamp, prePostElems), (uint32_t)(hcMult * sizeof(float)), hcMult);
            }
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE3>(EVENT_ID6 + curr);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID6 + curr);
            if (doMerge) {
                CopyUbufToGmAligned(GmView(yOut + yRow), UbView(outDtypeArr[curr], yElems), dBytes);
            }
            if (writePre) {
                CopyUbufToGmAligned(GmView(pre + (uint64_t)process * hcMult),
                                    UbView(preOut[curr], prePostElems), prePostBytes);
            }
            if (!headOnly) {
                CopyUbufToGmAligned(GmView(post + (uint64_t)process * hcMult),
                                    UbView(postOut[curr], prePostElems), prePostBytes);
            }
            SetFlag<HardEvent::MTE3_V>(EVENT_ID6 + curr);

            // comb Sinkhorn + writeback: batched tokens at the group boundary run the
            // same helper chain over combBatch (tokens=HC_BATCH_GROUP) and write the whole
            // group back on EVENT_ID2; tail tokens run it over combAlign (tokens=1) and
            // relay through combOut on EVENT_ID2+curr.
            if (!headOnly && (!batched || k == HC_BATCH_GROUP - 1)) {
                __ubuf__ float *combSink = batched ? combBatch : combAlign;
                const int combRepSink = batched ? combRepBatch : combRep;
                const uint32_t sinkTokens = batched ? HC_BATCH_GROUP : 1u;
                PipeBarrier<PIPE_V>();
                // Softmax over rows + Sinkhorn: col-norm once, then (row-norm, col-norm)*(iters-1).
                hc_softmax_rows(combSink, scalarBuf, brcbBuf, hcMult, hcMultAlign, combRepSink,
                                hcEps, sinkTokens);
                hc_col_normalize(combSink, colBuf, hcMult, hcMultAlign, hcEps, sinkTokens);
                for (uint32_t it = 0; it + 1 < sinkhornIters; it++) {
                    hc_row_normalize(combSink, scalarBuf, brcbBuf, hcMult, hcMultAlign, combRepSink,
                                     hcEps, sinkTokens);
                    hc_col_normalize(combSink, colBuf, hcMult, hcMultAlign, hcEps, sinkTokens);
                }
                const uint32_t combBytes = hcMult * sizeof(float);
                if (batched) {
                    // Group writeback on EVENT_ID2 (orders the next group's Gathers).
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
                    const uint32_t gFirst = process + 1 - HC_BATCH_GROUP;
                    for (uint32_t j2 = 0; j2 < HC_BATCH_GROUP; j2++) {
                        for (uint32_t r = 0; r < hcMult; r++) {
                            CopyUbufToGmAligned(
                                GmView(comb + (uint64_t)(gFirst + j2) * combElems + r * hcMult),
                                UbView(combBatch,
                                       combBatchElems)[j2 * combBatchRowElems + r * hcMultAlign],
                                combBytes);
                        }
                    }
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
                } else {
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID2 + curr);
                    // Relay hcMult contiguous 32B blocks from combAlign to combOut (no gap).
                    DataCopy(UbView(combOut[curr], baseElems), UbView(combAlign, combAlignElems),
                             DataCopyParams(hcMult, 1, 0, 0));
                    PipeBarrier<PIPE_V>();
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID2 + curr);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID2 + curr);
                    for (uint32_t r = 0; r < hcMult; r++) {
                        CopyUbufToGmAligned(
                            GmView(comb + (uint64_t)process * combElems + r * hcMult),
                            UbView(combOut[curr], baseElems)[r * hcMultAlign], combBytes);
                    }
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID2 + curr);
                }
            }
            curr = 1 - curr;
        }
        // EVENT_ID2/3 are comb-only (head skips them); trailing waits must match what
        // was set.
        if (!headOnly) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
        }
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID7);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID6);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        // No trailing PIPE_ALL: the waits above retire every in-flight op and this
        // is the phase tail (matches the standalone hc_act tail).
    }

#endif  // __DAV_C220_VEC__ || __DAV_C310_VEC__

private:
    // GM bindings stay raw __gm__ pointers; use-site views: GmView / UbView
    // (kernel_macro.h). The Matmul/UB state lives inside the core-type branches.
    __gm__ Dtype *x;
    __gm__ float *hcFn;
    __gm__ float *hcScale;
    __gm__ float *hcBase;
    __gm__ float *xNormWs;
    __gm__ float *mixesWs;
    __gm__ float *mixPartWs;  // split-K partials [splitK, m, mixHc] fp32 (decode path)
    uint32_t splitK;
    uint32_t kSlice;
    __gm__ float *post;
    __gm__ float *comb;
    __gm__ float *pre;
    __gm__ float *preMix;
    __gm__ Dtype *yOut;

    uint32_t m;
    uint32_t mixHc;
    uint32_t hcDim;
    uint32_t hcMult;
    uint32_t hidden;
    uint32_t m0;
    uint64_t n0;
    uint64_t k0;
    float normEps;
    float hcEps;
    uint32_t sinkhornIters;
    uint32_t mergeMode;
    bool headOnly;
    bool doMerge;   // mergeMode 1/2: fold the pre sum into the kernel
    bool writePre;  // mergeMode 0/2: write the sinkhorn pre to GM
    bool extPre;    // mergeMode 2: merge coefficients come from preMix
};

#define HC_PRE_FUSED_FUNC_DEFINE(dtype)                                                          \
    extern "C" __global__ __aicore__ void hc_pre_fused_##dtype(                                  \
        GM_ADDR x, GM_ADDR hcFn, GM_ADDR hcScale, GM_ADDR hcBase, GM_ADDR xNormWs,               \
        GM_ADDR mixesWs, GM_ADDR post, GM_ADDR comb, GM_ADDR pre, GM_ADDR preMix, GM_ADDR yOut,  \
        uint32_t m, uint32_t mixHc, uint32_t hcDim, uint32_t hcMult, float normEps, float hcEps, \
        uint32_t sinkhornIters, uint32_t mergeMode, uint64_t m0, uint64_t n0, uint64_t k0)       \
    {                                                                                            \
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);                                       \
        HcPreFused<dtype> op;                                                                    \
        op.Init(x, hcFn, hcScale, hcBase, xNormWs, mixesWs, post, comb, pre, preMix, yOut, m,    \
                mixHc, hcDim, hcMult, normEps, hcEps, sinkhornIters, mergeMode, m0, n0, k0);     \
        op.Run();                                                                                \
    }
