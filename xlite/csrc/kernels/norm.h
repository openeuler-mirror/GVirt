/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 */
#pragma once
#include "kernel_operator.h"
#include "kernel_macro.h"
#include "kernel_param.h"

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)

// reduce_sum / duplicate_item keep their raw __ubuf__* signatures:
// indexer_prepare*, mla_prepare_c8 call them with raw pointers. The
// cross-repeat tree reduction stays on kernel_macro.h's ReduceSum helper (the
// AscendC high-level reduce is not 1:1 with its divide-and-conquer
// lane order).

__aicore__ inline void reduce_sum(__ubuf__ float *buf, uint32_t cnt_per_token, uint32_t norm_dim)
{
    // Re-bind the raw window offset through the 3-arg ctor (cast to
    // uint64 first, then narrowed: a direct uint32 reinterpret does not
    // compile).
    LocalTensor<float> bufL(TPosition::VECCALC, (uint32_t)reinterpret_cast<uint64_t>(buf),
                            cnt_per_token * norm_dim);
    if (norm_dim == 128) {
        uint64_t fullMask[2] = {0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL};
        // half[i] += half[i+1] per 128-float segment (rep stride 16 = 512B).
        // isSetMask=false reads the caller's full ambient mask - the same
        // contract duplicate_item already relies on (every caller arrives with
        // the register in (norm, full) state) - and leaves it unchanged,
        // instead of re-emitting the window per call.
        Add<float, false>(bufL, bufL, bufL[64], fullMask, (uint8_t)cnt_per_token,
                          BinaryRepeatParams(1, 1, 1, 16, 16, 16));
        PipeBarrier<PIPE_V>();
        for (uint32_t norm_idx = 0; norm_idx < cnt_per_token; norm_idx++) {
            LocalTensor<float> buf_norm = bufL[norm_idx * norm_dim];
            // Single-instruction vcadd under the explicit full mask.
            WholeReduceSum<float, false>(buf_norm, buf_norm, fullMask, 1, 1, 1, 8);
        }
    } else {
        for (uint32_t norm_idx = 0; norm_idx < cnt_per_token; norm_idx++) {
            LocalTensor<float> buf_norm = bufL[norm_idx * norm_dim];
            ReduceSum(buf_norm, buf_norm, norm_dim);
        }
    }
}

__aicore__ inline void duplicate_item(__ubuf__ float *buf, uint32_t cnt_per_token, uint64_t repeat,
                                      uint32_t norm_dim)
{
    LocalTensor<float> bufL(TPosition::VECCALC, (uint32_t)reinterpret_cast<uint64_t>(buf),
                            cnt_per_token * norm_dim);
    uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
    for (uint32_t norm_idx = 0; norm_idx < cnt_per_token; norm_idx++) {
        LocalTensor<float> calc_norm = bufL[norm_idx * norm_dim];
        // Raw UB deref: GetValue's __inout_pipe__(S) adds implicit per-read pipe
        // handling; every caller's V_S pair (before duplicate_item) orders the
        // reduce_sum result this reads.
        float dupnum = *(reinterpret_cast<__ubuf__ float *>(calc_norm.GetPhyAddr()));
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        // Duplicate envelope: repeat repeats x 64 fp32 lanes each (the
        // hardware dup ignores the src-side stride). isSetMask=false reads the
        // caller's full ambient mask; the Level-2 count form would re-emit the
        // mask dance on every norm segment.
        Duplicate<float, false>(calc_norm, dupnum, fullMask, (uint8_t)repeat, (uint16_t)1,
                                (uint8_t)8);
    }
}

// Tiled no-affine RMSNorm for norm_dim > NORM_TILED_THRESHOLD.
// Two-pass scan in tileDim chunks (re-reads GM in pass 2; row ~32KB so cheap):
//   pass 1: sum(x^2) -> scalar;  pass 2: y = x * rsqrt(sum/norm_dim + eps)
template <typename Dtype>
__aicore__ inline void rmsnorm_noaffine_tiled(__gm__ Dtype *input, __gm__ Dtype *output,
                                              uint32_t token_num, uint32_t norm_dim, float norm_eps,
                                              uint32_t in_step, uint32_t out_step,
                                              bool outFp32 = false)
{
    SetAtomicNone();
    // Mask-mode pin: every call below carries its own mask, but a previous
    // kernel on this core may have left the mask in count mode.
    set_mask_norm();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);

    constexpr int calcPad = VECTOR_MAX_BYTESIZE / sizeof(float);
    uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
    uint64_t laneMask[2] = {0x1, 0x0};
    // Two-pass scan over tileDim chunks (re-reads GM in pass 2; one row ~32KB).
    // IO ping-pong (in/out dual slot) + single compute buffer: x and x^2/√ never
    // coexist across the two passes, so one calc suffices (unlike single-pass
    // norm<>(), which needs calc0=x and calc1=√ alive together for vdiv).
    // ~96KB UB. flag protocol (IN->CALC->OUT) modeled on hc_post.h; PipeBarrier
    // does not wait GM<->UB DMA, hence the MTE2/MTE3 flags.
    const uint32_t tileDim = 8192;
    const uint32_t nTile = DIV_ROUND_UP(norm_dim, tileDim);

    const uint64_t dtypeLen = ROUND_UP(tileDim * sizeof(Dtype), UB_BUF_ALIGN_SIZE);
    const uint64_t fp32Len = ROUND_UP(tileDim * sizeof(float), UB_BUF_ALIGN_SIZE);

    // Each UB section binds a LocalTensor at its integer window offset.
    uint64_t off = 0;
    LocalTensor<Dtype> inArr[2] = {
        LocalTensor<Dtype>(TPosition::VECCALC, (uint32_t)off, (uint32_t)(dtypeLen / sizeof(Dtype))),
        LocalTensor<Dtype>(TPosition::VECCALC, (uint32_t)(off + dtypeLen),
                           (uint32_t)(dtypeLen / sizeof(Dtype)))};
    off += 2 * dtypeLen;
    LocalTensor<float> calc(TPosition::VECCALC, (uint32_t)off, (uint32_t)(fp32Len / sizeof(float)));
    off += fp32Len;
    // out buffer: fp32-sized when outFp32 (result staged as fp32 before GM
    // store), else Dtype-sized (cast path). Always ping-pong (ID2/ID3) so the
    // MTE3 GM store is decoupled from V's next-tile load+convert on calc.
    const uint64_t outLen = outFp32 ? fp32Len : dtypeLen;
    LocalTensor<Dtype> outArr[2];
    LocalTensor<float> outFpArr[2];
    if (outFp32) {
        outFpArr[0] = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off,
                                         (uint32_t)(outLen / sizeof(float)));
        off += outLen;
        outFpArr[1] = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off,
                                         (uint32_t)(outLen / sizeof(float)));
        off += outLen;
    } else {
        outArr[0] = LocalTensor<Dtype>(TPosition::VECCALC, (uint32_t)off,
                                       (uint32_t)(outLen / sizeof(Dtype)));
        off += outLen;
        outArr[1] = LocalTensor<Dtype>(TPosition::VECCALC, (uint32_t)off,
                                       (uint32_t)(outLen / sizeof(Dtype)));
        off += outLen;
    }
    LocalTensor<float> scalar(TPosition::VECCALC, (uint32_t)off,
                              ROUND_UP(sizeof(float), UB_BUF_ALIGN_SIZE) / sizeof(float));
    off += ROUND_UP(sizeof(float), UB_BUF_ALIGN_SIZE);
    assert(off <= UB_SIZE);

    const float inv_n = (float)1.0 / norm_dim;

    // GM bindings: one per actual element type of the output buffer (the same
    // GM base under two dtypes needs two GlobalTensors).
    GlobalTensor<Dtype> inGm;
    inGm.SetGlobalBuffer(input);
    GlobalTensor<Dtype> outDtypeGm;
    outDtypeGm.SetGlobalBuffer(output);
    GlobalTensor<float> outFpGm;
    outFpGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(output));

    // Prime: ID0/ID1 -> in slots 0/1; ID2/ID3 -> out slots 0/1.
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID3);

    for (uint32_t tok = GetBlockIdx(); tok < token_num; tok += (uint32_t)GetBlockNum()) {
        const uint64_t inElemOff = (uint64_t)tok * in_step;
        // out_step is an element count passed by the host (op.cpp sends
        // out.shape[1]). The cast path addresses through the Dtype-typed
        // tensor; outFp32 writes fp32 (4B) to an fp32 GM buffer, so the same
        // element offset via the float-typed tensor lands on the right row.
        const uint64_t outElemOff = (uint64_t)tok * out_step;

        // Pass 1: accumulate sum(x^2) over tiles.
        float sum_sq = 0.f;
        int curr = 0;
        for (uint32_t t = 0; t < nTile; t++) {
            const uint32_t tileOffset = t * tileDim;
            const uint32_t dLeft = norm_dim - tileOffset;
            const uint32_t dCur = dLeft < tileDim ? dLeft : tileDim;
            const int repeat = DIV_ROUND_UP(dCur, calcPad);
            const uint32_t dBytes = dCur * sizeof(Dtype);
            const uint32_t calcCount = (uint32_t)(repeat * calcPad);

            // IN: MTE2 load -> V cast to fp32.
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);
            CopyGmToUbufAligned(inArr[curr], inGm[inElemOff + tileOffset], dBytes);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);
            ConvertInput(calc, inArr[curr], (uint16_t)repeat);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);

            // CALC: x^2 -> in-place reduce to calc[0] -> S-pipe gather.
            Mul<float, false>(calc, calc, calc, fullMask, (uint8_t)repeat,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            PipeBarrier<PIPE_V>();
            ReduceSum(calc, calc, dCur);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            // Raw UB deref: GetValue's __inout_pipe__(S) adds implicit per-read
            // pipe handling; the V_S pair above orders the ReduceSum result.
            sum_sq += *(reinterpret_cast<__ubuf__ float *>(calc.GetPhyAddr()));
            curr = 1 - curr;
        }

        // rsqrt(sum_sq/n + eps). sqrtf is unavailable in AIV; broadcast via
        // Duplicate, Sqrt one element, read back through S pipe. vrec is
        // low-precision, so invert as scalar 1.0f/x. count=1 keeps the single
        // fp32 write within the 32B scalar slot.
        // Legacy SetMask(1) window: one lane0 slot write; the isSetMask=false
        // pair reads the window register instead of re-emitting the count
        // dance per call.
        SetMask(1);
        Duplicate<float, false>(scalar, sum_sq * inv_n + norm_eps, laneMask, (uint8_t)1,
                                (uint16_t)1, (uint8_t)8);
        PipeBarrier<PIPE_V>();
        Sqrt<float, false>(scalar, scalar, laneMask, (uint8_t)1, UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        ResetMask();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        // Raw UB deref: GetValue's __inout_pipe__(S) adds implicit per-read pipe
        // handling; the V_S pair above orders the Sqrt result.
        float sqrt_val = *(reinterpret_cast<__ubuf__ float *>(scalar.GetPhyAddr()));
        float rsqrt = 1.0f / sqrt_val;
        PipeBarrier<PIPE_ALL>();

        // Pass 2: y = x * rsqrt. Pass-1 tail left both in slots reusable.
        curr = 0;
        for (uint32_t t = 0; t < nTile; t++) {
            const uint32_t tileOffset = t * tileDim;
            const uint32_t dLeft = norm_dim - tileOffset;
            const uint32_t dCur = dLeft < tileDim ? dLeft : tileDim;
            const int repeat = DIV_ROUND_UP(dCur, calcPad);
            const uint32_t dBytes = dCur * sizeof(Dtype);
            const uint32_t calcCount = (uint32_t)(repeat * calcPad);

            // IN: re-load x.
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);
            CopyGmToUbufAligned(inArr[curr], inGm[inElemOff + tileOffset], dBytes);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);
            ConvertInput(calc, inArr[curr], (uint16_t)repeat);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);

            // CALC + OUT: x*rsqrt -> cast -> store.
            Muls<float, false>(calc, calc, rsqrt, fullMask, (uint8_t)repeat,
                               UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();

            if (outFp32) {
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID2 + curr);
                DataCopy(outFpArr[curr], calc,
                         DataCopyParams(1, (uint16_t)DIV_ROUND_UP(dCur * sizeof(float), BLOCK_SIZE),
                                        0, 0));
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE3>(EVENT_ID2 + curr);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID2 + curr);
                CopyUbufToGmAligned(outFpGm[outElemOff + tileOffset], outFpArr[curr],
                                    dCur * sizeof(float));
                SetFlag<HardEvent::MTE3_V>(EVENT_ID2 + curr);
            } else {
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID2 + curr);
                ConvertOutput(outArr[curr], calc, (uint16_t)repeat);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE3>(EVENT_ID2 + curr);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID2 + curr);
                CopyUbufToGmAligned(outDtypeGm[outElemOff + tileOffset], outArr[curr], dBytes);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID2 + curr);
            }
            curr = 1 - curr;
        }
    }
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    PipeBarrier<PIPE_ALL>();
}

template <typename Dtype>
__aicore__ inline void norm(GM_ADDR input, GM_ADDR addInOut, GM_ADDR weight, GM_ADDR bias,
                            GM_ADDR output, uint32_t token_num, uint32_t norm_dim, float norm_eps,
                            int kind, uint32_t cnt_per_token, uint32_t in_step, uint32_t out_step,
                            uint32_t in_start_offset, uint32_t out_start_offset, bool useNorm,
                            GM_ADDR variance, uint32_t tpSize, GM_ADDR kcache = nullptr,
                            GM_ADDR slot_mapping = nullptr, uint32_t block_size = 0,
                            uint32_t kcacheStride = 0, int coreOffset = 0,
                            int *nextCoreOffset = nullptr, bool outFp32 = false)
{
    SetAtomicNone();
    // Mask-mode pin: the Level-0 bit-mask calls below only write the mask
    // value, not the mode; a previous kernel on this core may have left count
    // mode.
    set_mask_norm();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);

    auto normKind = static_cast<NormKind>(kind);

    if (useNorm && !weight && norm_dim > 6144 && cnt_per_token == 1 && normKind == NormKind::Rms) {
        rmsnorm_noaffine_tiled<Dtype>(reinterpret_cast<__gm__ Dtype *>(input),
                                      reinterpret_cast<__gm__ Dtype *>(output), token_num, norm_dim,
                                      norm_eps, in_step, out_step, outFp32);
        if (nextCoreOffset) {
            *nextCoreOffset = (coreOffset + token_num) % GetBlockNum();
        }
        return;
    }

    float inv_n = (float)1.0 / norm_dim;
    float divTpSize = (float)1.0 / tpSize;
    uint32_t total_dim = norm_dim * cnt_per_token;
    uint64_t len_burst = DIV_ROUND_UP(total_dim * sizeof(Dtype), BLOCK_SIZE);
    uint64_t len_burst_per_norm = DIV_ROUND_UP(norm_dim * sizeof(Dtype), BLOCK_SIZE);
    uint32_t inout_blocksize = ROUND_UP(total_dim * sizeof(Dtype), BLOCK_SIZE);
    uint32_t inout_blocksize_float = ROUND_UP(total_dim * sizeof(float), BLOCK_SIZE);
    uint32_t calc_blocksize = ROUND_UP(total_dim * sizeof(float), BLOCK_SIZE);
    int calcPad = VECTOR_MAX_BYTESIZE / sizeof(float);
    uint64_t repeat = DIV_ROUND_UP(total_dim, calcPad);
    uint64_t repeat_per_norm = DIV_ROUND_UP(norm_dim, calcPad);
    uint64_t len_burst_float_per_norm = DIV_ROUND_UP(norm_dim * sizeof(float), BLOCK_SIZE);
    uint64_t len_burst_float = DIV_ROUND_UP(total_dim * sizeof(float), BLOCK_SIZE);
    uint64_t repeat_stride = DIV_ROUND_UP(norm_dim * sizeof(float), BLOCK_SIZE);
    // Level-2 counts carry the repeat envelopes (repeat x calcPad lanes):
    // envelope tails beyond the exact length refresh the same stale UB lanes
    // on every pass. copy_count is the element form of the len_burst single
    // 32B-block burst.
    uint32_t calc_count = (uint32_t)(repeat * VECTOR_MAX_NUM_OF_FP32);
    uint32_t copy_count = (uint32_t)(len_burst * BLOCK_SIZE / sizeof(Dtype));
    uint32_t copy_count_per_norm = (uint32_t)(len_burst_per_norm * BLOCK_SIZE / sizeof(Dtype));
    // Level-0 forms below read this full ambient mask (entry pin) instead of
    // re-emitting the Level-2 count dance per call.
    uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};

    // Each UB section binds a LocalTensor at its integer window offset; calc1
    // also keeps a raw __ubuf__ view for the raw-pointer reduce_sum /
    // duplicate_item helpers.
    uint64_t off = 0;
    LocalTensor<Dtype> in[2] = {
        LocalTensor<Dtype>(TPosition::VECCALC, (uint32_t)off,
                           (uint32_t)(inout_blocksize / sizeof(Dtype))),
        LocalTensor<Dtype>(TPosition::VECCALC, (uint32_t)(off + inout_blocksize),
                           (uint32_t)(inout_blocksize / sizeof(Dtype)))};
    off += 2 * inout_blocksize;

    LocalTensor<Dtype> out[2];
    LocalTensor<float> out_float[2];
    LocalTensor<float> in_variance_float[2];

    // When useNorm is set to false, only variance is calculated, so no need for bias or weight
    assert(useNorm || (!weight && !bias));
    // addInOut is only passed by AddAndRmsNorm, which launches with outFp32=false (EachXDtype
    // forces in==out dtype there). The addInOut residue path below uses the Dtype out buffer,
    // so outFp32 (which leaves out unallocated) must never combine with a non-null addInOut.
    assert(!(addInOut && outFp32));

    if (useNorm && !outFp32) {
        out[0] = LocalTensor<Dtype>(TPosition::VECCALC, (uint32_t)off,
                                    (uint32_t)(inout_blocksize / sizeof(Dtype)));
        off += inout_blocksize;
        out[1] = LocalTensor<Dtype>(TPosition::VECCALC, (uint32_t)off,
                                    (uint32_t)(inout_blocksize / sizeof(Dtype)));
        off += inout_blocksize;
    } else {
        out_float[0] = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off,
                                          (uint32_t)(inout_blocksize_float / sizeof(float)));
        off += inout_blocksize_float;
        out_float[1] = LocalTensor<float>(TPosition::VECCALC, (uint32_t)off,
                                          (uint32_t)(inout_blocksize_float / sizeof(float)));
        off += inout_blocksize_float;
    }
    if (variance) {
        in_variance_float[0] = LocalTensor<float>(
            TPosition::VECCALC, (uint32_t)off, (uint32_t)(inout_blocksize_float / sizeof(float)));
        off += inout_blocksize_float;
        in_variance_float[1] = LocalTensor<float>(
            TPosition::VECCALC, (uint32_t)off, (uint32_t)(inout_blocksize_float / sizeof(float)));
        off += inout_blocksize_float;
    }

    LocalTensor<float> calc0(TPosition::VECCALC, (uint32_t)off,
                             (uint32_t)(calc_blocksize / sizeof(float)));
    off += calc_blocksize;
    LocalTensor<float> calc1(TPosition::VECCALC, (uint32_t)off,
                             (uint32_t)(calc_blocksize / sizeof(float)));
    __ubuf__ float *calc1Raw = reinterpret_cast<__ubuf__ float *>(off);
    off += calc_blocksize;
    LocalTensor<float> weight_calc(TPosition::VECCALC, (uint32_t)off,
                                   (uint32_t)(calc_blocksize / sizeof(float)));
    off += calc_blocksize;
    LocalTensor<float> bias_calc(TPosition::VECCALC, (uint32_t)off,
                                 (uint32_t)(calc_blocksize / sizeof(float)));
    off += calc_blocksize;
    assert(off <= UB_SIZE);

    // GM bindings: one per actual element type (the fp32-storing views of
    // output are bound separately from the Dtype view).
    GlobalTensor<Dtype> inGm;
    inGm.SetGlobalBuffer(reinterpret_cast<__gm__ Dtype *>(input));
    GlobalTensor<Dtype> addInOutGm;
    addInOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ Dtype *>(addInOut));
    GlobalTensor<Dtype> weightGm;
    weightGm.SetGlobalBuffer(reinterpret_cast<__gm__ Dtype *>(weight));
    GlobalTensor<Dtype> biasGm;
    biasGm.SetGlobalBuffer(reinterpret_cast<__gm__ Dtype *>(bias));
    GlobalTensor<Dtype> outGm;
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ Dtype *>(output));
    GlobalTensor<float> outFpGm;
    outFpGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(output));
    GlobalTensor<float> varianceGm;
    varianceGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(variance));
    GlobalTensor<Dtype> kcacheGm;
    kcacheGm.SetGlobalBuffer(reinterpret_cast<__gm__ Dtype *>(kcache));
    GlobalTensor<uint32_t> slotMappingGm;
    slotMappingGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(slot_mapping));

    int inCurr = 0;
    int outCurr = 0;

    if (token_num >= GetBlockNum() ||
        (GetBlockIdx() >= coreOffset && GetBlockIdx() < coreOffset + token_num) ||
        (GetBlockIdx() < coreOffset &&
         GetBlockIdx() < ((coreOffset + token_num) % GetBlockNum()))) {
        if (weight) {
            DataCopy(in[inCurr], weightGm, copy_count_per_norm);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0 + inCurr);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0 + inCurr);
            if constexpr (std::is_same_v<Dtype, float>) {
                DataCopy(weight_calc, in[inCurr],
                         DataCopyParams(1, (uint16_t)len_burst_per_norm, 0, 0));
            } else {
                ConvertInput(weight_calc, in[inCurr], (uint16_t)repeat_per_norm);
            }
            inCurr = 1 - inCurr;
        }
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);

        if (bias) {
            DataCopy(in[inCurr], biasGm, copy_count_per_norm);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0 + inCurr);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0 + inCurr);
            ConvertInput(bias_calc, in[inCurr], (uint16_t)repeat_per_norm);
            inCurr = 1 - inCurr;
        }
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);

        PipeBarrier<PIPE_V>();

        if (weight || bias) {
            for (uint32_t norm_idx = 1; norm_idx < cnt_per_token; norm_idx++) {
                if (weight) {
                    DataCopy(weight_calc[norm_idx * norm_dim], weight_calc,
                             DataCopyParams(1, (uint16_t)len_burst_float_per_norm, 0, 0));
                }
                if (bias) {
                    DataCopy(bias_calc[norm_idx * norm_dim], bias_calc,
                             DataCopyParams(1, (uint16_t)len_burst_float_per_norm, 0, 0));
                }
                if (norm_idx == cnt_per_token - 1) {
                    PipeBarrier<PIPE_V>();
                }
            }
        }
    } else {
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    }

    bool need_cache = (block_size != 0) && (kcache != nullptr) && (slot_mapping != nullptr);
    if (need_cache) {
        assert(useNorm);
    }

    if (nextCoreOffset) {
        *nextCoreOffset = (coreOffset + token_num) % GetBlockNum();
    }
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
    int first = (int)((GetBlockIdx() + GetBlockNum() - coreOffset) % GetBlockNum());
    for (uint32_t loop = first; loop < token_num; loop += (uint32_t)GetBlockNum()) {
        uint32_t block = 0, block_offset = 0;
        if (need_cache) {
            // Raw GM deref: host-written slot mapping, no intra-kernel producer;
            // drops only GetValue's __inout_pipe__(S) overhead.
            uint32_t slot_idx = (uint32_t)*(slotMappingGm.GetPhyAddr(loop));
            block = slot_idx / block_size;
            block_offset = slot_idx % block_size;
            SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        }

        uint32_t in_offset = in_start_offset + loop * in_step;
        uint32_t out_offset = out_start_offset + loop * out_step;

        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0 + inCurr);
        DataCopy(in[inCurr], inGm[in_offset], copy_count);

        SetFlag<HardEvent::MTE2_V>(EVENT_ID0 + inCurr);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0 + inCurr);

        ConvertInput(calc0, in[inCurr], (uint16_t)repeat);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + inCurr);
        inCurr = 1 - inCurr;

        if (addInOut) {
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0 + inCurr);
            DataCopy(in[inCurr], addInOutGm[in_offset], copy_count);

            SetFlag<HardEvent::MTE2_V>(EVENT_ID0 + inCurr);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0 + inCurr);

            ConvertInput(calc1, in[inCurr], (uint16_t)repeat);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + inCurr);
            inCurr = 1 - inCurr;
            Add<float, false>(calc0, calc1, calc0, fullMask, (uint8_t)repeat,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            PipeBarrier<PIPE_V>();
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0 + outCurr);
            ConvertOutput(out[outCurr], calc0, (uint16_t)repeat);

            PipeBarrier<PIPE_V>();

            SetFlag<HardEvent::V_MTE3>(EVENT_ID0 + outCurr);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0 + outCurr);

            DataCopy(addInOutGm[in_offset], out[outCurr], copy_count);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0 + outCurr);
            outCurr = 1 - outCurr;
        }

        // Compute (x - mean) if LayerNorm
        if (normKind == NormKind::Layer) {
            // x / n
            Muls<float, false>(calc1, calc0, inv_n, fullMask, (uint8_t)repeat,
                               UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();

            // mean = sum(x / n)
            reduce_sum(calc1Raw, cnt_per_token, norm_dim);
            PipeBarrier<PIPE_V>();

            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);

            // duplicate item
            duplicate_item(calc1Raw, cnt_per_token, repeat_per_norm, norm_dim);
            PipeBarrier<PIPE_V>();

            // x - mean
            Sub<float, false>(calc0, calc0, calc1, fullMask, (uint8_t)repeat,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            PipeBarrier<PIPE_V>();
        }

        if (variance) {
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0 + inCurr);
            // 4-byte scalar load: the float binding selects the b32
            // byte-granular primitive.
            DataCopyPad(in_variance_float[inCurr], varianceGm[loop],
                        DataCopyExtParams(1, sizeof(float), 0, 0, 0),
                        DataCopyPadExtParams<float>());
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0 + inCurr);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0 + inCurr);
            // count = one 64-lane fp32 vector.
            Muls<float, false>(calc1, in_variance_float[inCurr], divTpSize, fullMask, (uint8_t)1,
                               UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + inCurr);
        } else {
            // x ^ 2
            Mul<float, false>(calc1, calc0, calc0, fullMask, (uint8_t)repeat,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            PipeBarrier<PIPE_V>();

            if (normKind != NormKind::L2) {
                // x ^ 2 / n
                Muls<float, false>(calc1, calc1, inv_n, fullMask, (uint8_t)repeat,
                                   UnaryRepeatParams(1, 1, 8, 8));
                PipeBarrier<PIPE_V>();
            }

            // sum(x ^ 2)
            reduce_sum(calc1Raw, cnt_per_token, norm_dim);
            PipeBarrier<PIPE_V>();
        }

        if (useNorm) {
            // Level-0 bit-mask calls (mask[0]=lo=0x1, mask[1]=hi=0): lane 0 of
            // every norm segment only. The lane-0 window is pinned once for the
            // Adds/Sqrt pair (each used to re-emit the same window per call -
            // fba7670c's pair-math pin pattern); the set_vector_mask below
            // restores the full ambient mask for the isSetMask=false
            // Duplicate/Div chain that follows, so the kernel exits with the
            // mask in (norm, full) state.
            uint64_t lane0Mask[2] = {0x1, 0x0};
            set_vector_mask(lane0Mask[1], lane0Mask[0]);
            // sum(x ^ 2) + eps
            Adds<float, false>(
                calc1, calc1, norm_eps, lane0Mask, (uint8_t)cnt_per_token,
                UnaryRepeatParams(1, 1, (uint8_t)repeat_stride, (uint8_t)repeat_stride));
            PipeBarrier<PIPE_V>();

            // sqrt(sum(x ^ 2) + eps)
            Sqrt<float, false>(
                calc1, calc1, lane0Mask, (uint8_t)cnt_per_token,
                UnaryRepeatParams(1, 1, (uint8_t)repeat_stride, (uint8_t)repeat_stride));
            PipeBarrier<PIPE_V>();
            // Restore the full ambient mask for the isSetMask=false chain below
            // (the legacy chain reset right after vsqrt; the count forms used to
            // do it as a hidden side effect of their dance).
            set_vector_mask((uint64_t)-1, (uint64_t)-1);

            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);

            // duplicate item
            duplicate_item(calc1Raw, cnt_per_token, repeat_per_norm, norm_dim);
            PipeBarrier<PIPE_V>();

            // x / sqrt(sum(x ^ 2) + eps)
            Div<float, false>(calc1, calc0, calc1, fullMask, (uint8_t)repeat,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            PipeBarrier<PIPE_V>();

            // x / sqrt(sum(x ^ 2) + eps) * weight
            if (weight) {
                Mul<float, false>(calc1, weight_calc, calc1, fullMask, (uint8_t)repeat,
                                  BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                PipeBarrier<PIPE_V>();
            }

            // x / sqrt(sum(x ^ 2) + eps) * weight + bias
            if (bias) {
                Add<float, false>(calc1, bias_calc, calc1, fullMask, (uint8_t)repeat,
                                  BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                PipeBarrier<PIPE_V>();
            }

            // cast data type
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0 + outCurr);
            if (outFp32) {
                // FP32 output contains every head/group, not only the first norm segment.
                DataCopy(out_float[outCurr], calc1,
                         DataCopyParams(1, (uint16_t)len_burst_float, 0, 0));
            } else {
                ConvertOutput(out[outCurr], calc1, (uint16_t)repeat);
            }
            PipeBarrier<PIPE_V>();
        } else {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0 + outCurr);
            DataCopy(out_float[outCurr], calc1,
                     DataCopyParams(1, (uint16_t)len_burst_float_per_norm, 0, 0));
            PipeBarrier<PIPE_V>();
        }

        SetFlag<HardEvent::V_MTE3>(EVENT_ID0 + outCurr);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0 + outCurr);

        if (useNorm && !outFp32) {
            if (output) {
                DataCopy(outGm[out_offset], out[outCurr], copy_count);
            }
            if (need_cache) {
                const uint64_t kcacheOff =
                    (uint64_t)block * MAX(kcacheStride, block_size * total_dim) +
                    (uint64_t)block_offset * total_dim;
                DataCopy(kcacheGm[kcacheOff], out[outCurr], copy_count);
            }
        } else if (useNorm && outFp32) {
            if (output) {
                // byte-granular store (b32 primitive)
                DataCopyPad(outFpGm[out_offset], out_float[outCurr],
                            DataCopyExtParams(1, total_dim * sizeof(float), 0, 0, 0));
            }
        } else {
            if (output) {
                DataCopyPad(outFpGm[out_offset], out_float[outCurr],
                            DataCopyExtParams(1, sizeof(float), 0, 0, 0));
            }
        }
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0 + outCurr);
        outCurr = 1 - outCurr;
    }
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    PipeBarrier<PIPE_ALL>();
}

#define NORM_FUNC_DEFINE(dtype)                                                                   \
    extern "C" __global__ __aicore__ void norm_##dtype(                                           \
        GM_ADDR input, GM_ADDR addInOut, GM_ADDR weight, GM_ADDR bias, GM_ADDR out,               \
        uint32_t token_num, uint32_t norm_dim, float norm_eps, int kind, uint32_t cnt_per_token,  \
        uint32_t in_step, uint32_t out_step, uint32_t in_start_offset, uint32_t out_start_offset, \
        bool useNorm, GM_ADDR variance, uint32_t tpSize, bool outFp32)                            \
    {                                                                                             \
        norm<dtype>(input, addInOut, weight, bias, out, token_num, norm_dim, norm_eps, kind,      \
                    cnt_per_token, in_step, out_step, in_start_offset, out_start_offset, useNorm, \
                    variance, tpSize, nullptr, nullptr, 0, 0, 0, nullptr, outFp32);               \
    }
#else
#define NORM_FUNC_DEFINE(dtype)                                                                   \
    extern "C" __global__ __aicore__ void norm_##dtype(                                           \
        GM_ADDR input, GM_ADDR addInOut, GM_ADDR weight, GM_ADDR bias, GM_ADDR out,               \
        uint32_t token_num, uint32_t norm_dim, float norm_eps, int kind, uint32_t cnt_per_token,  \
        uint32_t in_step, uint32_t out_step, uint32_t in_start_offset, uint32_t out_start_offset, \
        bool useNorm, GM_ADDR variance, uint32_t tpSize, bool outFp32)                            \
    {                                                                                             \
    }
#endif
