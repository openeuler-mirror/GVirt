/*
 * Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
 */
#include "kernel_operator.h"
#include "kernel_macro.h"

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)

// UB capacity contract of the bf16 variant: the six staging buffers hold 5 fp32 views
// (x32 double buffer 2x2, tmp 1) plus 5 bf16 views (output 1, bf16 double buffer 2x2) per
// column, and every offset/size is a multiple of padded_dim = ROUND_UP(dim_split,
// SILU_AND_MUL_BF16_CALC_PAD) columns, so the layout is exactly
// SILU_AND_MUL_BF16_BYTES_PER_COL * padded_dim bytes. The raw-column budget
// DIV_ROUND_UP(UB_SIZE, 30) = 6554 ignores the ROUND_UP padding and lets dim_split in
// (6528, 6554] build a 30 * 6592 = 197760B layout, 1152B past the 196608B UB (C220; 3510
// likewise). The bound below is the tightest dim_split whose padded layout still fits —
// wider rows just halve into more segments. Segment widths must be 16-element multiples
// for the per-segment GM copies to be exact 32B blocks.
constexpr int SILU_AND_MUL_BF16_BYTES_PER_COL = 5 * sizeof(float) + 5 * sizeof(bfloat16_t);
constexpr int SILU_AND_MUL_BF16_CALC_PAD = VECTOR_MAX_BYTESIZE / sizeof(float);
constexpr int SILU_AND_MUL_BF16_MAX_SPLIT_DIM =
    ROUND_DOWN(UB_SIZE / SILU_AND_MUL_BF16_BYTES_PER_COL, SILU_AND_MUL_BF16_CALC_PAD);
static_assert(SILU_AND_MUL_BF16_BYTES_PER_COL * SILU_AND_MUL_BF16_MAX_SPLIT_DIM <= UB_SIZE,
              "bf16 silu_and_mul: max split width must keep the 30B/column padded layout in UB");
static_assert(SILU_AND_MUL_BF16_BYTES_PER_COL *
                      ROUND_UP(SILU_AND_MUL_BF16_MAX_SPLIT_DIM + 1, SILU_AND_MUL_BF16_CALC_PAD) >
                  UB_SIZE,
              "bf16 silu_and_mul: max split width must be tight (one column past it overflows UB)");

#if __NPU_ARCH__ == 3510
// Cast traits for the VF chain (cast-vf parity with the CANN arch35 reference
// kernels): widening needs no rounding; narrowing rounds nearest-even to match
// the membase Cast<bfloat16_t, float, CAST_RINT> exit bit for bit.
static constexpr AscendC::Reg::CastTrait SILU_VF_WIDEN_BF16_TO_F32 = {
    AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
static constexpr AscendC::Reg::CastTrait SILU_VF_NARROW_F32_TO_BF16 = {
    AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

// SwiGLU chain as one Reg-base Vector Function (dav_c310 only, issue #47 T4).
// The membase form pays the bf16->f32 cast pair, five chain ops and the
// f32->bf16 cast as ten separate UB round trips with PipeBarriers between the
// RAW neighbors; the VF form loads the two bf16 halves once, widens them in
// registers, keeps the whole clamp+silu+product chain register-resident, and
// narrows+stores the single result lane. Register arithmetic is dual-issue on
// 950PR/950DT, so the chain runs at issue rate instead of the UB's 2-VL-per-
// cycle read cap.
// Cast-chain rules (cast-vf parity with the CANN arch35 reference kernels):
// the widest type (float) sets both the mask format and the per-iteration lane
// count (64), so the bf16 loads use DIST_UNPACK_B16 (each 16-bit lane into a
// 32-bit slot) and the store uses DIST_PACK_B32; the address stride is 64
// bfloat16_t elements per iteration either way.
// The narrow trait rounds CAST_RINT (nearest-even) to match the membase
// Cast<bfloat16_t, float> exit rounding bit for bit. The loop stays
// HardwareLoop-shaped: uint16_t induction from 0, step +1, no jumps inside
// (the clamp is a compile-time template arm).
// CLAMP=false leaves swigluLimit unused; the parameter stays so both arms
// share one call signature.
template <bool CLAMP>
__simd_vf__ inline void SiluMulBf16VF(__ubuf__ bfloat16_t *dstAddr, __ubuf__ bfloat16_t *gateAddr,
                                      __ubuf__ bfloat16_t *upAddr, float swigluLimit,
                                      uint32_t count, uint16_t repeatTimes)
{
    // Cast chain widest type is float -> 64 f32 lanes per VF register.
    constexpr uint32_t fOneRepeatSize = VECTOR_MAX_BYTESIZE / sizeof(float);
    AscendC::Reg::RegTensor<bfloat16_t> gateBfReg;
    AscendC::Reg::RegTensor<bfloat16_t> upBfReg;
    AscendC::Reg::RegTensor<bfloat16_t> outBfReg;
    AscendC::Reg::RegTensor<float> gateReg;
    AscendC::Reg::RegTensor<float> upReg;
    AscendC::Reg::RegTensor<float> actReg;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::AddrReg addr;
    if constexpr (!CLAMP) {
        (void)swigluLimit;
    }
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        addr = AscendC::Reg::CreateAddrReg<bfloat16_t>(i, fOneRepeatSize);
        uint32_t remain = count - i * fOneRepeatSize;
        // Widest type in the cast chain (float) sets the mask format.
        mask = AscendC::Reg::UpdateMask<float>(remain);
        AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(
            gateBfReg, gateAddr, addr);
        AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(upBfReg,
                                                                                     upAddr, addr);
        AscendC::Reg::Cast<float, bfloat16_t, SILU_VF_WIDEN_BF16_TO_F32>(gateReg, gateBfReg, mask);
        AscendC::Reg::Cast<float, bfloat16_t, SILU_VF_WIDEN_BF16_TO_F32>(upReg, upBfReg, mask);
        if constexpr (CLAMP) {
            // SwiGLU clamp: up = clamp(up, -L, L), gate = clamp(gate, max=L).
            AscendC::Reg::Mins(gateReg, gateReg, swigluLimit, mask);
            AscendC::Reg::Mins(upReg, upReg, swigluLimit, mask);
            AscendC::Reg::Maxs(upReg, upReg, -swigluLimit, mask);
        }
        AscendC::Reg::Muls(actReg, gateReg, -1.0f, mask);
        AscendC::Reg::Exp(actReg, actReg, mask);
        AscendC::Reg::Adds(actReg, actReg, 1.0f, mask);
        // gate * sigmoid(gate) = gate / (1 + e^-gate); Reg::Div is the same
        // VDIV instruction the membase chain lowers to, so per-lane numerics
        // are unchanged.
        AscendC::Reg::Div(actReg, gateReg, actReg, mask);
        AscendC::Reg::Mul(actReg, actReg, upReg, mask);
        AscendC::Reg::Cast<bfloat16_t, float, SILU_VF_NARROW_F32_TO_BF16>(outBfReg, actReg, mask);
        AscendC::Reg::StoreAlign<bfloat16_t, AscendC::Reg::StoreDist::DIST_PACK_B32>(
            dstAddr, outBfReg, addr, mask);
    }
}
#endif

extern "C" __global__ __aicore__ void silu_and_mul_bfloat16_t(GM_ADDR x, GM_ADDR y, GM_ADDR pm,
                                                              uint32_t n_tokens, uint32_t dim,
                                                              float swiglu_limit)
{
    set_mask_norm();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);
    SetAtomicNone();
#if !(__NPU_ARCH__ == 3510)
    // Doc value of the entry-pinned full register for the C220 Level-0
    // isSetMask=false calls below (the dav_c310 VF chain carries its own
    // MaskReg and ignores the pinned state).
    uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
#endif

    if (pm) {
        uint32_t pm_val = *(reinterpret_cast<__gm__ uint32_t *>(pm));
        n_tokens = pm_val < n_tokens ? pm_val : n_tokens;
    }
    int calc_pad = SILU_AND_MUL_BF16_CALC_PAD;
    int step = dim * 2;
    int dim_split = dim;
    int max_dim = SILU_AND_MUL_BF16_MAX_SPLIT_DIM;
    while (dim_split > max_dim) {
        dim_split = dim_split / 2;
    }
    // Segment widths must be 16-element multiples for exact 32B block copies; split
    // covers the whole row, so the last segment is shorter.
    dim_split = ROUND_DOWN(dim_split, 16);
    int split = DIV_ROUND_UP(dim, dim_split);
    int padded_dim = ROUND_UP(dim_split, calc_pad);

    // UB layout (byte offsets): x32 f32 double buffer @0 / 8*padded_dim, tmp f32
    // @16*padded_dim (C220 membase chain only), output_ub (bf16) @20*padded_dim,
    // bf16 double buffer @22*padded_dim / 26*padded_dim. The segments stay raw
    // __ubuf__ pointers with views bound at each use site (UbView) so the tensor
    // position stays compile-time; GM operands keep raw __gm__. The f32 views
    // are retired on the dav_c310 VF path (register-resident chain) but the
    // offsets stay pinned so the two paths remain a single-variable A/B;
    // shrinking the 30B/column layout is a follow-up once the VF win is
    // field-confirmed. On dav_c310 only the pointer derivations that start
    // from the retired f32 views are rewritten to byte-offset constants (the
    // 2201 view below stays byte-for-byte the original code).
#if !(__NPU_ARCH__ == 3510)
    __ubuf__ float *x32_ub0 = reinterpret_cast<__ubuf__ float *>((uintptr_t)0);
    __ubuf__ float *x32_ub1 = reinterpret_cast<__ubuf__ float *>(x32_ub0 + 2 * padded_dim);
    __ubuf__ float *tmp = reinterpret_cast<__ubuf__ float *>(x32_ub0 + 4 * padded_dim);
    __ubuf__ bfloat16_t *output_ub = reinterpret_cast<__ubuf__ bfloat16_t *>(tmp + padded_dim);
    __ubuf__ bfloat16_t *x32_ub0_bf16 =
        reinterpret_cast<__ubuf__ bfloat16_t *>(output_ub + padded_dim);
    __ubuf__ bfloat16_t *x32_ub1_bf16 =
        reinterpret_cast<__ubuf__ bfloat16_t *>(x32_ub0_bf16 + 2 * padded_dim);
#else
    __ubuf__ bfloat16_t *output_ub =
        reinterpret_cast<__ubuf__ bfloat16_t *>((uintptr_t)(20 * padded_dim));
    __ubuf__ bfloat16_t *x32_ub0_bf16 =
        reinterpret_cast<__ubuf__ bfloat16_t *>((uintptr_t)(22 * padded_dim));
    __ubuf__ bfloat16_t *x32_ub1_bf16 =
        reinterpret_cast<__ubuf__ bfloat16_t *>((uintptr_t)(26 * padded_dim));
#endif
    const uint32_t x32Elems = 2 * (uint32_t)padded_dim;
    const uint32_t tmpElems = (uint32_t)padded_dim;

    int event_id = 0;
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    for (int index = static_cast<int>(block_idx); index < n_tokens * split;
         index += static_cast<int>(block_num)) {
        int row = index / split;
        int line = index % split;
        // Segment width: dim_split, or the shorter row-tail segment covering
        // the tail columns; 16-element multiples keep the 32B copies exact.
        int seg_dim = line == split - 1 ? dim - line * dim_split : dim_split;
        int x_first_offset = row * step + line * dim_split;
        int y_offset = row * dim + line * dim_split;
#if !(__NPU_ARCH__ == 3510)
        __ubuf__ float *x32_ub = event_id == 0 ? x32_ub0 : x32_ub1;
#endif
        __ubuf__ bfloat16_t *x32_ub_bf16 = event_id == 0 ? x32_ub0_bf16 : x32_ub1_bf16;

        int burst_copy = DIV_ROUND_UP(seg_dim * sizeof(bfloat16_t), BLOCK_SIZE);
        // Repeat envelope of the segment (full 64-lane repeats); lanes past
        // seg_dim read stale staging but are never copied out (exact bursts).
        // On the VF path the same number is the HardwareLoop trip count and
        // the tail repeat masks off instead of computing stale lanes.
        int repeat_cal = DIV_ROUND_UP(seg_dim, calc_pad);
        DataCopyParams burst_copy_config(1, burst_copy, 0, 0);

        WaitFlag<HardEvent::V_MTE2>(event_id);
        DataCopy(UbView(x32_ub_bf16, x32Elems), GmView((__gm__ bfloat16_t *)x + x_first_offset),
                 burst_copy_config);
        DataCopy(UbView(x32_ub_bf16, x32Elems)[padded_dim],
                 GmView((__gm__ bfloat16_t *)x + x_first_offset + dim), burst_copy_config);

        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
#if __NPU_ARCH__ == 3510
        // dav_c310: one Reg-base VF call replaces the Cast-in pair, the whole
        // clamp+silu chain and the Cast-out (SiluMulBf16VF above). The VF
        // writes output_ub directly, so the previous copy-out's MTE3 read of
        // output_ub must complete first — the wait that used to guard the
        // Cast-out now guards the VF. asc_vf_call is a synchronous in-order
        // V-pipe call, so the V_MTE3 flag below still orders the VF stores
        // before the copy-out.
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        if (swiglu_limit > 0.0f) {
            asc_vf_call<SiluMulBf16VF<true>>(output_ub, x32_ub_bf16, x32_ub_bf16 + padded_dim,
                                             swiglu_limit, (uint32_t)seg_dim, (uint16_t)repeat_cal);
        } else {
            asc_vf_call<SiluMulBf16VF<false>>(output_ub, x32_ub_bf16, x32_ub_bf16 + padded_dim,
                                              swiglu_limit, (uint32_t)seg_dim,
                                              (uint16_t)repeat_cal);
        }
        // WAR release of the bf16 staging for the next-but-one segment's
        // copy-in: fires once the VF's loads are done. The fused VF could not
        // release right after its loads the way the membase form released
        // after the Cast-in pair — the flag follows the whole in-order VF —
        // so the copy-in overlap window shrinks by the chain duration while
        // the chain itself drops ~15 UB element round trips.
        SetFlag<HardEvent::V_MTE2>(event_id);
#else
        // Level-0 calls read the entry-pinned full mask; the two Casts split
        // the gate/up halves so each stays within VECTOR_MAX_REPEAT on 248KB-UB archs.
        Cast<float, bfloat16_t, false>(UbView(x32_ub, x32Elems), UbView(x32_ub_bf16, x32Elems),
                                       RoundMode::CAST_NONE, fullMask, (uint8_t)repeat_cal,
                                       UnaryRepeatParams(1, 1, 8, 4));
        Cast<float, bfloat16_t, false>(
            UbView(x32_ub, x32Elems)[padded_dim], UbView(x32_ub_bf16, x32Elems)[padded_dim],
            RoundMode::CAST_NONE, fullMask, (uint8_t)repeat_cal, UnaryRepeatParams(1, 1, 8, 4));
        SetFlag<HardEvent::V_MTE2>(event_id);
        PipeBarrier<PIPE_V>();

        // SwiGLU clamp: up = clamp(up, -L, L), gate = clamp(gate, max=L).
        if (swiglu_limit > 0.0f) {
            Mins<float, false>(UbView(x32_ub, x32Elems)[padded_dim],
                               UbView(x32_ub, x32Elems)[padded_dim], (float)swiglu_limit, fullMask,
                               (uint8_t)repeat_cal, UnaryRepeatParams(1, 1, 8, 8));
            Mins<float, false>(UbView(x32_ub, x32Elems), UbView(x32_ub, x32Elems),
                               (float)swiglu_limit, fullMask, (uint8_t)repeat_cal,
                               UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();
            Maxs<float, false>(UbView(x32_ub, x32Elems)[padded_dim],
                               UbView(x32_ub, x32Elems)[padded_dim], (float)(-swiglu_limit),
                               fullMask, (uint8_t)repeat_cal, UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();
        }

        Muls<float, false>(UbView(tmp, tmpElems), UbView(x32_ub, x32Elems),
                           float(-1.0000000000000000e+00f), fullMask, (uint8_t)repeat_cal,
                           UnaryRepeatParams(1, 1, 8, 8));  // gate half
        PipeBarrier<PIPE_V>();

        Exp<float, false>(UbView(tmp, tmpElems), UbView(tmp, tmpElems), fullMask,
                          (uint8_t)repeat_cal, UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();

        Adds<float, false>(UbView(tmp, tmpElems), UbView(tmp, tmpElems), float(1.0), fullMask,
                           (uint8_t)repeat_cal, UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();

        // x * sigmoid(x) = x / (1 + exp(-x))
        Div<float, false>(UbView(tmp, tmpElems), UbView(x32_ub, x32Elems), UbView(tmp, tmpElems),
                          fullMask, (uint8_t)repeat_cal, BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();

        Mul<float, false>(UbView(tmp, tmpElems), UbView(tmp, tmpElems),
                          UbView(x32_ub, x32Elems)[padded_dim], fullMask, (uint8_t)repeat_cal,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();

        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        Cast<bfloat16_t, float, false>(UbView(output_ub, tmpElems), UbView(tmp, tmpElems),
                                       RoundMode::CAST_RINT, fullMask, (uint8_t)repeat_cal,
                                       UnaryRepeatParams(1, 1, 4, 8));
#endif
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(GmView((__gm__ bfloat16_t *)y + y_offset), UbView(output_ub, tmpElems),
                 burst_copy_config);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);

        event_id = 1 - event_id;
    }
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);

    PipeBarrier<PIPE_ALL>();
}

#endif
