/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 */
#pragma once
#include "kernel_operator.h"
#include "kernel_macro.h"
#include "kernel_param.h"
#include "norm.h"
#include "rope_complex_and_cache.h"
#include "muls.h"

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)

template <typename Dtype>
__aicore__ void norm_ropex_cache_muls(GM_ADDR kw, GM_ADDR weight, GM_ADDR bias, GM_ADDR position,
                                      float norm_eps, bool norm_in_fp32, GM_ADDR freqs,
                                      uint32_t n_rows, uint32_t n_cols, uint32_t norm_dim,
                                      uint32_t rope_dim, GM_ADDR kcache = nullptr,
                                      GM_ADDR slot_mapping = nullptr, uint32_t block_size = 0,
                                      uint32_t kcache_stride = 0, uint32_t scale_dim = 0,
                                      float scale = 1.0f, uint32_t top_k = 2048,
                                      int core_offset = 0, int *next_core_offset = nullptr)
{
    /*
     * | <----------------------------- n_cols ------------------------------> |
     * | <------------------------- calc_dim ------------------------> |
     * | <-------------- norm_dim -------------> | <--- scale_dim ---> |
     * | <--- rope_dim ---> | <--- nope_dim ---> | <--- scale_dim ---> |
     *
     * NOTES:
     * 1. `weight` and `bias` should be of dtype float32 or the same Dtype as `kw`
     * 2. set `index_k_cache` to nullptr if no caching is needed
     * 3. set `scale_dim` to 0 if no scaling is needed
     * 4. currently only support LayerNorm with one attention head, assuming rope_dim > 0
     * 5. `rope` is the first half of the norm_dim, and `nope` is the second half of the norm_dim
     * 6. all dims are expected to be multiples of 64 to avoid unexpected overflows
     *
     */
    uint32_t n_rows_per_core = DIV_ROUND_UP(n_rows, GetBlockNum());
    uint32_t rel_block_idx =
        (GetBlockIdx() + GetBlockNum() - core_offset) % GetBlockNum();  // relative block index
    if (next_core_offset) {
        *next_core_offset = (core_offset + n_rows) % GetBlockNum();
    }
    if (rel_block_idx * n_rows_per_core >= n_rows) {
        return;
    }

    // mask-mode pin: the Level-0 isSetMask=false calls in the row loop read
    // the mask register env instead of carrying their own masks.
    set_mask_norm();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);

    float inv_norm_dim = 1.0f / norm_dim;
    uint32_t calc_dim = norm_dim + scale_dim;
    uint32_t col_size = n_cols * sizeof(Dtype);
    uint32_t calc_size = calc_dim * sizeof(Dtype);
    uint32_t norm_size = norm_dim * sizeof(Dtype);
    uint32_t scale_size = scale_dim * sizeof(Dtype);
    bool needs_position = rope_dim > 0 || scale_dim > 0;
    bool needs_cache = (kcache != nullptr) && (slot_mapping != nullptr) && (block_size != 0);

    // bytesizes, repeats, etc.
    uint32_t ub_pos_num = MIN(n_rows_per_core, GM_UB_BURST_SIZE / sizeof(uint64_t));
    // One repeat covers VECTOR_MAX_NUM_OF_FP32 fp32 lanes; the u32 views below use
    // the same block-rounded window (rope_repeat * lanes) as the GatherMask calls.
    uint32_t rope_repeat = DIV_ROUND_UP(rope_dim, VECTOR_MAX_NUM_OF_FP32);

    // The following UB layout is designed for NPU arch 220*
    // The top-down region grows from UB_SIZE - UB_GATHERMASK_GUARD (not
    // UB_BANKGROUP_ROW_SIZE): out_float below is the pattern-form GatherMask
    // src0 for the in_even/in_odd split, and the dummy src1 (src0 + 4096B,
    // see kernel_macro.h) must stay inside the UB window for the hardware
    // address check — subsumes the old 512B bank-group reservation.
    uint64_t off = 0, invoff = UB_SIZE - UB_GATHERMASK_GUARD;
    uint32_t norm_size_row =
        ROUND_UP(norm_dim * sizeof(float) + UB_BANK_CONFLICT_OFFSET, UB_BANKGROUP_ROW_SIZE);
    // Weight/bias rows start at bank group 8 or 0 (bank-conflict offset trick).
    LocalTensor<float> weightUb(TPosition::VECCALC, (uint32_t)(off + UB_BANK_CONFLICT_OFFSET),
                                norm_size_row / sizeof(float));
    off += norm_size_row;
    LocalTensor<float> biasUb(TPosition::VECCALC, (uint32_t)(off + UB_BANK_CONFLICT_OFFSET),
                              norm_size_row / sizeof(float));
    off += norm_size_row;
    LocalTensor<uint64_t> ubPosUb(TPosition::VECCALC, (uint32_t)off, ub_pos_num);
    off += ROUND_UP(ub_pos_num * sizeof(uint64_t), UB_BANKGROUP_ROW_SIZE);
    LocalTensor<uint32_t> ubSlotMappingUb(TPosition::VECCALC, (uint32_t)off, ub_pos_num);
    if (needs_cache) {
        off += ROUND_UP(ub_pos_num * sizeof(uint32_t), UB_BANKGROUP_ROW_SIZE);
    }

    // in/out buffers with Dtype, and copy in buffer for freqs with float
    uint32_t col_size_row = ROUND_UP(col_size + UB_BANK_CONFLICT_OFFSET, UB_BANKGROUP_ROW_SIZE);
    uint32_t rope_size_row =
        ROUND_UP(rope_dim * sizeof(float) + UB_BANK_CONFLICT_OFFSET, UB_BANKGROUP_ROW_SIZE);
    LocalTensor<Dtype> inUb0(TPosition::VECCALC, (uint32_t)off, col_size_row / sizeof(Dtype));
    off += col_size_row;
    LocalTensor<Dtype> outUb0(TPosition::VECCALC, (uint32_t)off, col_size_row / sizeof(Dtype));
    off += col_size_row;
    LocalTensor<Dtype> inUb1(TPosition::VECCALC, (uint32_t)off, col_size_row / sizeof(Dtype));
    off += col_size_row;
    LocalTensor<Dtype> outUb1(TPosition::VECCALC, (uint32_t)off, col_size_row / sizeof(Dtype));
    off += col_size_row;
    LocalTensor<float> freqsUb0(TPosition::VECCALC, (uint32_t)off, rope_size_row / sizeof(float));
    // u32 views of the freqs windows: GatherMask consumes the fp32 bit patterns
    // as u32 (pattern form). Built once here, never inside the row loop.
    LocalTensor<uint32_t> freqsU32Ub0(TPosition::VECCALC, (uint32_t)off,
                                      rope_repeat * VECTOR_MAX_NUM_OF_FP32);
    off += rope_size_row;
    LocalTensor<float> freqsUb1(TPosition::VECCALC, (uint32_t)off, rope_size_row / sizeof(float));
    LocalTensor<uint32_t> freqsU32Ub1(TPosition::VECCALC, (uint32_t)off,
                                      rope_repeat * VECTOR_MAX_NUM_OF_FP32);
    off += rope_size_row;
    LocalTensor<float> calcEvenCosUb(
        TPosition::VECCALC, (uint32_t)off,
        rope_size_row / sizeof(float));  // rope, starts at bank group 0
    off += rope_size_row;
    LocalTensor<float> calcEvenSinUb(
        TPosition::VECCALC, (uint32_t)off,
        rope_size_row / sizeof(float));  // rope, starts at bank group 0
    off += rope_size_row;
    LocalTensor<float> calcOddCosUb(TPosition::VECCALC, (uint32_t)(off + UB_BANK_CONFLICT_OFFSET),
                                    rope_size_row / sizeof(float));  // rope, starts at group 8 or 0
    off += rope_size_row;
    LocalTensor<float> calcOddSinUb(TPosition::VECCALC, (uint32_t)(off + UB_BANK_CONFLICT_OFFSET),
                                    rope_size_row / sizeof(float));  // rope, starts at group 8 or 0
    off += rope_size_row;

    // Indexer K RoPE must be interleaved ([r0,i0,r1,i1,...]) to match vllm SFA's non-NeoX
    // RoPE layout for glm_moe_dsa.
    LocalTensor<float> ropeScratchUb(TPosition::VECCALC, (uint32_t)(off + UB_BANK_CONFLICT_OFFSET),
                                     rope_size_row / sizeof(float));
    // u32 view of rope_scratch: the Gather source (fp32 bit patterns gathered as u32).
    LocalTensor<uint32_t> ropeScratchU32(TPosition::VECCALC,
                                         (uint32_t)(off + UB_BANK_CONFLICT_OFFSET),
                                         rope_size_row / sizeof(uint32_t));
    off += rope_size_row;
    LocalTensor<uint32_t> vgatherIndicesUb(TPosition::VECCALC, (uint32_t)off,
                                           rope_size_row / sizeof(uint32_t));
    off += rope_size_row;

    // TODO: optimize for bank conflict
    uint32_t calc_size_row =
        ROUND_UP(calc_dim * sizeof(float) + UB_BANK_CONFLICT_OFFSET, UB_BANKGROUP_ROW_SIZE);
    invoff -= calc_size_row;
    // in_float/calc_float keep raw __ubuf__ pointers: norm.h's reduce_sum/duplicate_item
    // retained their CCE __ubuf__* signatures and consume them directly.
    __ubuf__ float *in_float = reinterpret_cast<UBA(float)>(invoff);  // for norm + rope + scale
    LocalTensor<float> inFloatUb(TPosition::VECCALC, (uint32_t)invoff,
                                 calc_size_row / sizeof(float));
    invoff -= calc_size_row;
    LocalTensor<float> outFloatUb(TPosition::VECCALC, (uint32_t)(invoff + UB_BANK_CONFLICT_OFFSET),
                                  calc_size_row / sizeof(float));
    // u32 view of out_float: the Gather destination (interleaved rope bit patterns), and
    // the pattern-form GatherMask src0 for the in_even/in_odd split (capacity covers
    // the rope window).
    LocalTensor<uint32_t> outFloatU32(TPosition::VECCALC,
                                      (uint32_t)(invoff + UB_BANK_CONFLICT_OFFSET),
                                      calc_size_row / sizeof(uint32_t));
    invoff -= norm_size_row;
    __ubuf__ float *calc_float = reinterpret_cast<UBA(float)>(invoff);  // only for norm
    LocalTensor<float> calcFloatUb(TPosition::VECCALC, (uint32_t)invoff,
                                   norm_size_row / sizeof(float));
    invoff -= rope_size_row;
    // Rope-only windows; in_even starts at group 8 or 0. The u32 twins feed the
    // pattern-form GatherMask (built once here, never inside the row loop).
    LocalTensor<float> inEvenUb(TPosition::VECCALC, (uint32_t)(invoff + UB_BANK_CONFLICT_OFFSET),
                                rope_size_row / sizeof(float));
    LocalTensor<uint32_t> inEvenU32(TPosition::VECCALC,
                                    (uint32_t)(invoff + UB_BANK_CONFLICT_OFFSET),
                                    rope_repeat * VECTOR_MAX_NUM_OF_FP32);
    invoff -= rope_size_row;
    LocalTensor<float> inOddUb(TPosition::VECCALC, (uint32_t)invoff, rope_size_row / sizeof(float));
    LocalTensor<uint32_t> inOddU32(TPosition::VECCALC, (uint32_t)invoff,
                                   rope_repeat * VECTOR_MAX_NUM_OF_FP32);
    invoff -= rope_size_row;
    LocalTensor<float> cosFloatUb(TPosition::VECCALC, (uint32_t)invoff,
                                  rope_size_row / sizeof(float));
    LocalTensor<uint32_t> cosFloatU32(TPosition::VECCALC, (uint32_t)invoff,
                                      rope_repeat * VECTOR_MAX_NUM_OF_FP32);
    invoff -= rope_size_row;
    LocalTensor<float> sinFloatUb(TPosition::VECCALC, (uint32_t)(invoff + UB_BANK_CONFLICT_OFFSET),
                                  rope_size_row / sizeof(float));
    LocalTensor<uint32_t> sinFloatU32(TPosition::VECCALC,
                                      (uint32_t)(invoff + UB_BANK_CONFLICT_OFFSET),
                                      rope_repeat * VECTOR_MAX_NUM_OF_FP32);
    assert(off <= invoff);

    LocalTensor<Dtype> inUb[2] = {inUb0, inUb1};
    LocalTensor<Dtype> outUb[2] = {outUb0, outUb1};
    LocalTensor<float> freqsUb[2] = {freqsUb0, freqsUb1};
    LocalTensor<uint32_t> freqsU32Ub[2] = {freqsU32Ub0, freqsU32Ub1};

    uint32_t len_burst_calc = DIV_ROUND_UP(calc_dim, BLOCK_SIZE / sizeof(Dtype));
    uint32_t calc_repeat = DIV_ROUND_UP(calc_dim, VECTOR_REPEAT_BYTESIZE / sizeof(float));
    uint32_t norm_repeat = DIV_ROUND_UP(norm_dim, VECTOR_REPEAT_BYTESIZE / sizeof(float));
    uint32_t rope_blocks = DIV_ROUND_UP(rope_dim, BLOCK_SIZE / sizeof(float));
    uint32_t half_rope_blocks = DIV_ROUND_UP(rope_dim, BLOCK_SIZE * 2 / sizeof(float));
    uint32_t scale_repeat = DIV_ROUND_UP(scale_dim, VECTOR_REPEAT_BYTESIZE / sizeof(float));
    // assert(scale_dim == 0 || scale != 1.0f);
    // Level-0 masks: one repeat covers VECTOR_MAX_NUM_OF_FP32 fp32 lanes, so the
    // norm/scale segments run full-mask repeats (they keep the tail-lane UB
    // refresh of the old Level-2 envelope counts), and the RoPE pair math runs
    // on the [0, rope_dim / 2) lane window — SetMask programs the register and
    // rope_mask is that window's doc value (rope_dim <= 64 asserted at the
    // vgather below keeps it inside the low mask register).
    uint64_t rope_mask = ((uint64_t)1 << (rope_dim / 2)) - 1;

    GlobalTensor<Dtype> kwGm;
    GlobalTensor<float> weightFp32Gm;
    GlobalTensor<Dtype> weightDtypeGm;
    GlobalTensor<float> biasFp32Gm;
    GlobalTensor<Dtype> biasDtypeGm;
    GlobalTensor<float> freqsGm;
    GlobalTensor<uint64_t> positionGm;
    GlobalTensor<uint32_t> slotMappingGm;
    GlobalTensor<Dtype> kcacheGm;
    // Null GM formals are bound as-is: the views are only dereferenced behind the
    // matching `if (weight)` / `if (bias)` / needs_cache guards.
    kwGm.SetGlobalBuffer((__gm__ Dtype *)kw);
    weightFp32Gm.SetGlobalBuffer((__gm__ float *)weight);
    weightDtypeGm.SetGlobalBuffer((__gm__ Dtype *)weight);
    biasFp32Gm.SetGlobalBuffer((__gm__ float *)bias);
    biasDtypeGm.SetGlobalBuffer((__gm__ Dtype *)bias);
    freqsGm.SetGlobalBuffer((__gm__ float *)freqs);
    positionGm.SetGlobalBuffer((__gm__ uint64_t *)position);
    slotMappingGm.SetGlobalBuffer((__gm__ uint32_t *)slot_mapping);
    kcacheGm.SetGlobalBuffer((__gm__ Dtype *)kcache);

    uint32_t curr = 0;
    // whether to load weights/biases from GM to UB, only load once per core
    if (norm_in_fp32) {
        uint32_t len_burst_norm = DIV_ROUND_UP(norm_dim, BLOCK_SIZE / sizeof(float));
        if (weight) {
            DataCopy(weightUb, weightFp32Gm, len_burst_norm * BLOCK_SIZE / sizeof(float));
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }
        if (bias) {
            DataCopy(biasUb, biasFp32Gm, len_burst_norm * BLOCK_SIZE / sizeof(float));
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        }
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
    } else {
        uint32_t len_burst_norm = DIV_ROUND_UP(norm_dim, BLOCK_SIZE / sizeof(Dtype));
        if (weight) {
            DataCopy(inUb[curr], weightDtypeGm, len_burst_norm * BLOCK_SIZE / sizeof(Dtype));
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);
            ConvertInput(weightUb, inUb[curr], norm_repeat);
            curr = 1 - curr;
        }
        if (bias) {
            DataCopy(inUb[curr], biasDtypeGm, len_burst_norm * BLOCK_SIZE / sizeof(Dtype));
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);
            ConvertInput(biasUb, inUb[curr], norm_repeat);
            curr = 1 - curr;
        }
        PipeBarrier<PIPE_V>();
    }

    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);  // copy in -> in
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);  // copy in -> in
    SetFlag<HardEvent::V_MTE2>(EVENT_ID2);  // copy in -> freqs
    SetFlag<HardEvent::V_MTE2>(EVENT_ID3);  // copy in -> freqs
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);  // copy out <- out
    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);  // copy out <- out

    // Fill the vgather index table once: indices[2k]=k*4 (real[k]), indices[2k+1]=(half+k)*4
    // (imag[k]); vgather interleaves half-split [real|imag] -> [r0,i0,r1,i1,...].
    SetFlag<HardEvent::V_S>(EVENT_ID4);
    WaitFlag<HardEvent::V_S>(EVENT_ID4);
    {
        uint32_t half_rope = rope_dim / 2;
        for (uint32_t k = 0; k < half_rope; k++) {
            vgatherIndicesUb.SetValue(2 * k, (uint32_t)(k * sizeof(float)));
            vgatherIndicesUb.SetValue(2 * k + 1, (uint32_t)((half_rope + k) * sizeof(float)));
        }
    }
    SetFlag<HardEvent::S_V>(EVENT_ID4);
    WaitFlag<HardEvent::S_V>(EVENT_ID4);

    uint32_t ub_pos_start = 0, ub_pos_end = 0;  // end is exclusive
    uint32_t irow_end = MIN(n_rows, (rel_block_idx + 1) * n_rows_per_core);
    for (uint32_t irow = rel_block_idx * n_rows_per_core; irow < irow_end; irow++) {
        // move position/slot_mapping to UB if needed
        if (irow >= ub_pos_end) {
            ub_pos_start = irow;
            ub_pos_end = MIN(irow + ub_pos_num, n_rows);
            uint32_t n_rows_pos = ub_pos_end - ub_pos_start;
            SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
            CopyGmToUbufAligned(ubPosUb, positionGm[ub_pos_start], n_rows_pos * sizeof(uint64_t));
            if (needs_cache) {
                CopyGmToUbufAligned(ubSlotMappingUb, slotMappingGm[ub_pos_start],
                                    n_rows_pos * sizeof(uint32_t));
            }
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        }

        // copy in: GM -> UB
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);  // acquire in[curr]
        GlobalTensor<Dtype> inputGm = kwGm[(uint64_t)irow * n_cols];
        DataCopy(inUb[curr], inputGm, len_burst_calc * BLOCK_SIZE / sizeof(Dtype));
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);
        ConvertInput(inFloatUb, inUb[curr], calc_repeat);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);  // release in[curr]

        // scalar unit fetches position/slot_mapping from UB. Raw UB deref:
        // GetValue's __inout_pipe__(S) adds implicit per-read pipe handling;
        // the MTE2_S pair at the window load above orders these reads (the
        // window stays stable between reloads).
        uint64_t ipos =
            *(reinterpret_cast<__ubuf__ uint64_t *>(ubPosUb.GetPhyAddr()) + (irow - ub_pos_start));
        GlobalTensor<float> freqsRowGm = freqsGm[(uint64_t)ipos * rope_dim];
        GlobalTensor<Dtype> outputNormGm = inputGm;
        if (needs_cache) {
            uint32_t slot = *(reinterpret_cast<__ubuf__ uint32_t *>(ubSlotMappingUb.GetPhyAddr()) +
                              (irow - ub_pos_start));
            outputNormGm =
                kcacheGm[(uint64_t)(slot / block_size) * MAX(kcache_stride, block_size * norm_dim) +
                         (slot % block_size) * norm_dim];
        }

        // ub_freqs[curr]: GM -> UB
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID2 + curr);  // acquire ub_freqs[curr]
        DataCopy(freqsUb[curr], freqsRowGm, rope_blocks * BLOCK_SIZE / sizeof(float));
        SetFlag<HardEvent::MTE2_V>(EVENT_ID2 + curr);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID2 + curr);
        // freqs: separate into sin/cos
        SetMask(rope_dim);
        // [cos(k/(theta^(2t/dim))]
        // Pattern-form GatherMask: pattern 1 (0x5555) picks the even lanes, pattern 2
        // (0xaaaa) the odd lanes; stride/repeat stay in 32B blocks (8 blocks per 256B
        // repeat window) and the result lands dense in dst. The mask argument is the
        // per-repeat input element budget: the SetMask(rope_dim) window does not
        // truncate this de-interleave (each repeat yields 32 <= in-window active lanes
        // and consumers read only the first rope_dim/2), so the full 64-lane window
        // reproduces the effective prefix. Mask side effect: the dav_c220 impl switches
        // to count-mask mode and programs set_vector_mask(0, mask) around vreducev2;
        // the trailing SetMaskNorm only restores normal mode without resetting the
        // mask value — the (0, mask) residue does not self-recover, and the full-mask
        // restore below is its cleanup.
        uint64_t rsvdCnt = 0;
        GatherMask(cosFloatU32, freqsU32Ub[curr], (uint8_t)1, true, VECTOR_MAX_NUM_OF_FP32,
                   GatherMaskParams(1, (uint16_t)rope_repeat, 8, 0), rsvdCnt);
        // [sin(k/(theta^(2t/dim)]
        GatherMask(sinFloatU32, freqsU32Ub[curr], (uint8_t)2, true, VECTOR_MAX_NUM_OF_FP32,
                   GatherMaskParams(1, (uint16_t)rope_repeat, 8, 0), rsvdCnt);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID2 + curr);  // release ub_freqs[curr]

        PipeBarrier<PIPE_V>();
        // The full-mask restore stays for the retained CCE-surface helpers below
        // (reduce_sum/duplicate_item/ConvertInput read the mask register state)
        // and feeds the full-mask env the Level-0 isSetMask=false calls read.
        set_vector_mask((uint64_t)-1, (uint64_t)-1);

        // BEGIN: muls
        bool need_muls = scale_repeat > 0 && ipos >= top_k;
        if (need_muls) {
            // scale: multiply by scale factor
            Muls<float, false>(outFloatUb[norm_dim], inFloatUb[norm_dim], scale, (uint64_t)-1,
                               (uint8_t)scale_repeat, UnaryRepeatParams(1, 1, 8, 8));
        }
        // DONE: muls

        // BEGIN: norm
        // x / n. Level-0 forms with isSetMask=false: the calls read the loop's
        // full-mask register env instead of paying the per-call count-mask
        // dance (set_mask_count + dynamic set_vector_mask + full-mask restore)
        // of the Level-2 count form.
        Muls<float, false>(calcFloatUb, inFloatUb, inv_norm_dim, (uint64_t)-1, (uint8_t)norm_repeat,
                           UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        // mean = sum (x / n)
        reduce_sum(calc_float, 1, norm_dim);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        // duplicate mean
        duplicate_item(calc_float, 1, norm_repeat, norm_dim);
        PipeBarrier<PIPE_V>();
        // x - mean
        Sub<float, false>(outFloatUb, inFloatUb, calcFloatUb, (uint64_t)-1, (uint8_t)norm_repeat,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();
        // (x - mean)^2
        Mul<float, false>(calcFloatUb, outFloatUb, outFloatUb, (uint64_t)-1, (uint8_t)norm_repeat,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();
        // (x - mean)^2 / n
        Muls<float, false>(inFloatUb, calcFloatUb, inv_norm_dim, (uint64_t)-1, (uint8_t)norm_repeat,
                           UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        // sum ((x - mean)^2 / n)
        reduce_sum(in_float, 1, norm_dim);
        PipeBarrier<PIPE_V>();
        // sum ((x - mean)^2 / n) + eps
        // count=1 ops under the SetMask(1) lane-0 window: the Level-0 calls
        // read the register window; ResetMask restores the full-mask env (the
        // CCE original's set_vector_mask(-1, -1) restore, which the Level-2
        // self-restore had been masking).
        SetMask(1);
        Adds<float, false>(inFloatUb, inFloatUb, norm_eps, (uint64_t)0x1, (uint8_t)1,
                           UnaryRepeatParams(1, 1, 0, 0));
        PipeBarrier<PIPE_V>();
        // sqrt(sum ((x - mean)^2 / n) + eps)
        Sqrt<float, false>(inFloatUb, inFloatUb, (uint64_t)0x1, (uint8_t)1,
                           UnaryRepeatParams(1, 1, 0, 0));
        PipeBarrier<PIPE_V>();
        ResetMask();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        // duplicate sqrt(sum ((x - mean)^2 / n) + eps)
        duplicate_item(in_float, 1, norm_repeat, norm_dim);
        PipeBarrier<PIPE_V>();
        // (x - mean) / sqrt(sum ((x - mean)^2 / n) + eps)
        Div<float, false>(calcFloatUb, outFloatUb, inFloatUb, (uint64_t)-1, (uint8_t)norm_repeat,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();
        // (x - mean) / sqrt(sum ((x - mean)^2 / n) + eps) * weight
        if (weight) {
            Mul<float, false>(bias ? inFloatUb : outFloatUb, calcFloatUb, weightUb, (uint64_t)-1,
                              (uint8_t)norm_repeat, BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            PipeBarrier<PIPE_V>();
        }
        // (x - mean) / sqrt(sum ((x - mean)^2 / n) + eps) * weight + bias
        if (bias) {
            Add<float, false>(outFloatUb, weight ? inFloatUb : calcFloatUb, biasUb, (uint64_t)-1,
                              (uint8_t)norm_repeat, BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            PipeBarrier<PIPE_V>();
        }
        // END: norm

        // BEGIN: rope
        // DSA indexer K layout is [rope | nope]: RoPE applies to the FIRST rope_dim elements
        SetMask(rope_dim);  // rope_fim must not be 0
        // [x0, x2, x4, ...]
        // [x0, x2, x4, ...] — pattern-form GatherMask on the src0 (out_float) window,
        // same pattern semantics and mask-residue side effect as the cos/sin split
        // above. Restore SetMask(rope_dim) after the two calls: the (0, mask) residue
        // does not self-recover, and the Level-0 calls below re-program the window
        // they need. rsvdCnt reuses the cos/sin output slot (pure out-param: the impl
        // clears AR before writing it back).
        rsvdCnt = 0;
        // src0 (out_float) lives in the top-down region, which grows from
        // UB_SIZE - UB_GATHERMASK_GUARD — the pattern-form dummy src1
        // (src0 + 4096B, see kernel_macro.h) stays inside the UB window.
        GatherMask(inEvenU32, outFloatU32, (uint8_t)1, true, VECTOR_MAX_NUM_OF_FP32,
                   GatherMaskParams(1, (uint16_t)rope_repeat, 8, 0), rsvdCnt);
        // [x1, x3, x5, ...]
        GatherMask(inOddU32, outFloatU32, (uint8_t)2, true, VECTOR_MAX_NUM_OF_FP32,
                   GatherMaskParams(1, (uint16_t)rope_repeat, 8, 0), rsvdCnt);
        SetMask(rope_dim);
        PipeBarrier<PIPE_V>();
        // Only [0, rope_dim / 2) lanes participate: program the pair window the
        // Level-0 isSetMask=false calls below read (rope_mask is its doc value),
        // as in the CCE original.
        SetMask(rope_dim / 2);
        // x[0::2] * cos
        Mul<float, false>(
            calcEvenCosUb, cosFloatUb, inEvenUb, rope_mask, (uint8_t)1,
            BinaryRepeatParams(1, 1, 1, (uint8_t)half_rope_blocks, (uint8_t)half_rope_blocks, 0));
        // x[0::2] * sin
        Mul<float, false>(
            calcEvenSinUb, sinFloatUb, inEvenUb, rope_mask, (uint8_t)1,
            BinaryRepeatParams(1, 1, 1, (uint8_t)half_rope_blocks, (uint8_t)half_rope_blocks, 0));
        // x[1::2] * sin
        Mul<float, false>(
            calcOddSinUb, sinFloatUb, inOddUb, rope_mask, (uint8_t)1,
            BinaryRepeatParams(1, 1, 1, (uint8_t)half_rope_blocks, (uint8_t)half_rope_blocks, 0));
        // x[1::2] * cos
        Mul<float, false>(
            calcOddCosUb, cosFloatUb, inOddUb, rope_mask, (uint8_t)1,
            BinaryRepeatParams(1, 1, 1, (uint8_t)half_rope_blocks, (uint8_t)half_rope_blocks, 0));
        PipeBarrier<PIPE_V>();
        // real : x[0::2] * cos - x[1::2] * sin
        Sub<float, false>(ropeScratchUb, calcEvenCosUb, calcOddSinUb, rope_mask, (uint8_t)1,
                          BinaryRepeatParams(1, 1, 1, (uint8_t)rope_blocks,
                                             (uint8_t)half_rope_blocks, (uint8_t)half_rope_blocks));
        // img : x[0::2] * sin + x[1::2] * cos
        Add<float, false>(ropeScratchUb[rope_dim / 2], calcEvenSinUb, calcOddCosUb, rope_mask,
                          (uint8_t)1,
                          BinaryRepeatParams(1, 1, 1, (uint8_t)rope_blocks,
                                             (uint8_t)half_rope_blocks, (uint8_t)half_rope_blocks));
        PipeBarrier<PIPE_V>();
        // Interleave the half-split rope [real|imag] -> [r0,i0,r1,i1,...]: Gather with
        // an element-count mask (srcBaseOffset folds into the ropeScratchU32 base).
        // The count mask lowers to a single-register bit mask, which only reproduces
        // the count window while rope_dim <= 64; larger dims would need the
        // cross-register mask shape.
        assert(rope_dim <= 64);
        Gather(outFloatU32, ropeScratchU32, vgatherIndicesUb, 0, (uint64_t)rope_dim, 1, 0);
        PipeBarrier<PIPE_V>();
        // Full-mask restore before ConvertOutput (its Level-0 Cast reads the mask register).
        set_mask_norm();
        set_vector_mask((uint64_t)-1, (uint64_t)-1);

        // out_float -> out[curr] ith row
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0 + curr);  // acquire out[curr]
        ConvertOutput(outUb[curr], outFloatUb, calc_repeat);
        PipeBarrier<PIPE_V>();

        SetFlag<HardEvent::V_MTE3>(EVENT_ID0 + curr);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0 + curr);
        // copy out: UB -> GM
        if (needs_cache) {
            CopyUbufToGmAligned(outputNormGm, outUb[curr], norm_size);
            if (need_muls) {
                CopyUbufToGmAligned(inputGm[norm_dim], outUb[curr][norm_dim], scale_size);
            }
        } else {
            DataCopy(inputGm, outUb[curr], len_burst_calc * BLOCK_SIZE / sizeof(Dtype));
        }
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0 + curr);  // release out[curr]
        curr = 1 - curr;
    }

    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);  // copy in -> in
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);  // copy in -> in
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);  // copy in -> freqs
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);  // copy in -> freqs
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);  // copy out <- out
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);  // copy out <- out

    set_mask_norm();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);
    PipeBarrier<PIPE_ALL>();
}

template <typename Dtype>
__aicore__ inline void indexer_prepare(
    GM_ADDR kw, GM_ADDR kNorm, GM_ADDR kNormBias, GM_ADDR freqs, GM_ADDR position,
    uint32_t token_num, uint32_t index_head_dim, uint32_t index_n_heads, uint32_t rope_head_dim,
    uint32_t block_size, float norm_eps, bool norm_in_fp32 = false, GM_ADDR index_k_cache = nullptr,
    GM_ADDR slot_mapping = nullptr, uint32_t index_k_cache_stride = 0, GM_ADDR q = nullptr,
    float scale = 1.0f, uint32_t top_k = 2048, bool is_long = false)
{
    SetAtomicNone();
    // The raw mask init stays: the retained CCE-surface consumers below (GatherMask
    // leaves (0, mask) residue; norm.h reduce_sum/duplicate_item and the Level-0 Casts
    // inside ConvertInput/ConvertOutput read the mask register state).
    set_mask_norm();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);

    uint32_t total_dim = index_head_dim + index_n_heads;
    int core_offset = 0;

    norm_ropex_cache_muls<Dtype>(
        kw, kNorm, kNormBias, position, norm_eps, norm_in_fp32, freqs, token_num, total_dim,
        index_head_dim, rope_head_dim, index_k_cache, slot_mapping, block_size,
        index_k_cache_stride, is_long ? index_n_heads : 0, scale, top_k, core_offset, &core_offset);

    if (is_long) {
        rope_complex_and_cache<Dtype>(token_num, index_n_heads, index_head_dim, rope_head_dim, 0,
                                      rope_head_dim, q, q, index_head_dim, 0, freqs, position, 0,
                                      nullptr, nullptr, 0, false, true, top_k, core_offset);
    }
}

#define INDEXER_PREPARE_FUNC_DEFINE(dtype)                                                         \
    extern "C" __global__ __aicore__ void indexer_prepare_##dtype(                                 \
        GM_ADDR kw, GM_ADDR kNorm, GM_ADDR kNormBias, GM_ADDR freqs, GM_ADDR position,             \
        uint32_t token_num, uint32_t index_head_dim, uint32_t index_n_heads,                       \
        uint32_t rope_head_dim, uint32_t block_size, float norm_eps, bool norm_in_fp32,            \
        GM_ADDR index_k_cache, GM_ADDR slot_mapping, uint32_t index_k_cache_stride, GM_ADDR q,     \
        float scale, uint32_t top_k, bool is_long)                                                 \
    {                                                                                              \
        indexer_prepare<dtype>(kw, kNorm, kNormBias, freqs, position, token_num, index_head_dim,   \
                               index_n_heads, rope_head_dim, block_size, norm_eps, norm_in_fp32,   \
                               index_k_cache, slot_mapping, index_k_cache_stride, q, scale, top_k, \
                               is_long);                                                           \
    }
#else
#define INDEXER_PREPARE_FUNC_DEFINE(dtype)                                                     \
    extern "C" __global__ __aicore__ void indexer_prepare_##dtype(                             \
        GM_ADDR kw, GM_ADDR kNorm, GM_ADDR kNormBias, GM_ADDR freqs, GM_ADDR position,         \
        uint32_t token_num, uint32_t index_head_dim, uint32_t index_n_heads,                   \
        uint32_t rope_head_dim, uint32_t block_size, float norm_eps, bool norm_in_fp32,        \
        GM_ADDR index_k_cache, GM_ADDR slot_mapping, uint32_t index_k_cache_stride, GM_ADDR q, \
        float scale, uint32_t top_k, bool is_long)                                             \
    {                                                                                          \
    }
#endif
