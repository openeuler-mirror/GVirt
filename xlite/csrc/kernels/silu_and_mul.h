/*
 * Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
 */
#pragma once
#include "kernel_operator.h"
#include "kernel_macro.h"

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)

// ~= UB_SIZE(196608) / buffer_num(5); aliases the host-checked
// SILU_AND_MUL_MAX_HIDDENSIZE_BYTES (kernel_param.h).
#define MAX_HIDDENSIZE_PER_PIECE SILU_AND_MUL_MAX_HIDDENSIZE_BYTES

#if __NPU_ARCH__ == 3510
// SwiGLU activation chain as one Reg-base Vector Function (dav_c310 only, issue
// #47 T4): the membase form pays one UB read+write per chain op plus a
// PipeBarrier between RAW neighbors; the VF form loads gate/up into registers
// once, keeps every intermediate (negated gate, exp, 1+exp, the silu quotient
// and the product) register-resident, and stores the single result lane back.
// Register arithmetic is dual-issue on 950PR/950DT, so the five-op chain runs
// at issue rate instead of the UB's 2-VL-per-cycle read cap.
// The loop is HardwareLoop-shaped on purpose: uint16_t induction from 0, step
// +1, no jumps inside (the clamp is a compile-time template arm selected by the
// caller, and the mask/address update is branchless PLT/AddrReg hardware state).
// CLAMP=false leaves swigluLimit unused; the parameter stays so both arms share
// one call signature.
template <typename T, bool CLAMP>
__simd_vf__ inline void SiluMulVF(__ubuf__ T *dstAddr, __ubuf__ T *gateAddr, __ubuf__ T *upAddr,
                                  float swigluLimit, uint32_t count, uint32_t oneRepeatSize,
                                  uint16_t repeatTimes)
{
    AscendC::Reg::RegTensor<T> gateReg;
    AscendC::Reg::RegTensor<T> upReg;
    AscendC::Reg::RegTensor<T> actReg;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::AddrReg addr;
    if constexpr (!CLAMP) {
        (void)swigluLimit;
    }
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        addr = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize);
        uint32_t remain = count - i * oneRepeatSize;
        mask = AscendC::Reg::UpdateMask<T>(remain);
        AscendC::Reg::LoadAlign(gateReg, gateAddr, addr);
        AscendC::Reg::LoadAlign(upReg, upAddr, addr);
        if constexpr (CLAMP) {
            // SwiGLU clamp: up = clamp(up, -L, L), gate = clamp(gate, max=L).
            AscendC::Reg::Mins(gateReg, gateReg, static_cast<T>(swigluLimit), mask);
            AscendC::Reg::Mins(upReg, upReg, static_cast<T>(swigluLimit), mask);
            AscendC::Reg::Maxs(upReg, upReg, static_cast<T>(-swigluLimit), mask);
        }
        AscendC::Reg::Muls(actReg, gateReg, static_cast<T>(-1.0f), mask);
        AscendC::Reg::Exp(actReg, actReg, mask);
        AscendC::Reg::Adds(actReg, actReg, static_cast<T>(1.0f), mask);
        // silu = gate / (1 + e^-gate); Reg::Div is the same VDIV instruction
        // the membase chain lowers to, so per-lane numerics are unchanged.
        AscendC::Reg::Div(actReg, gateReg, actReg, mask);
        AscendC::Reg::Mul(actReg, actReg, upReg, mask);
        AscendC::Reg::StoreAlign(dstAddr, actReg, addr, mask);
    }
}
#endif

// See "XY-Serve: End-to-End Versatile Production Serving for Dynamic LLM
// Workloads" [ASPLOS 2026].
template <typename SrcType, typename CalType>
__aicore__ void silu_and_mul(GM_ADDR x, GM_ADDR y, GM_ADDR pnum_tokens, uint32_t num_tokens,
                             uint32_t dim, float swiglu_limit = 0.0f)
{
    SetAtomicNone();
    // Mask-mode pin: the C220 tile-loop vector calls below run as Level-0
    // isSetMask=false forms that read this full mask instead of re-emitting
    // mask state per call (the dav_c310 VF chain carries its own MaskReg and
    // ignores the pinned state).
    set_mask_norm();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);

    if (pnum_tokens) {
        uint32_t pnum_tokens_val = *(reinterpret_cast<__gm__ uint32_t *>(pnum_tokens));
        num_tokens = pnum_tokens_val < num_tokens ? pnum_tokens_val : num_tokens;
    }

    // split the matrix in a row-major manner such that each row (2 * dim elements) is contained in
    // a single block
    int32_t block_dims = static_cast<int32_t>(block_num);
    int32_t tokens_per_block = DIV_ROUND_UP(num_tokens, block_dims);

    // calculate actual batch size == how many tokens (rows) are handled in current block
    int32_t tokens_copied = tokens_per_block * static_cast<int32_t>(block_idx);
    int32_t tokens_to_copy = tokens_per_block;
    if (tokens_copied + tokens_to_copy > num_tokens) {
        tokens_to_copy = num_tokens - tokens_copied;
    }

    if (tokens_to_copy <= 0) {
        return;
    }

    int32_t x_offset = tokens_copied * dim * 2;
    int32_t y_offset = tokens_copied * dim;

    // Double buffer, each needs 2 sub-buffers — 5 segments in total. UB
    // five-segment layout at byte offsets 0..4x MAX_HIDDENSIZE_PER_PIECE;
    // segments stay raw __ubuf__ pointers with UbView bindings at each use site
    // (GM operands keep raw __gm__ pointers with GmView addressing). The fifth
    // (cal) segment holds the membase chain's -exp staging on C220 only; the
    // dav_c310 VF keeps the whole chain in registers and leaves the segment
    // unallocated — the offsets stay pinned so the two paths remain a
    // single-variable A/B (the layout shrink is a follow-up once the VF win is
    // field-confirmed).
    uint32_t slot_elems = MAX_HIDDENSIZE_PER_PIECE / sizeof(CalType);
    __ubuf__ CalType *ubuf0 = reinterpret_cast<__ubuf__ CalType *>((uintptr_t)0);
    __ubuf__ CalType *ubuf1 =
        reinterpret_cast<__ubuf__ CalType *>((uintptr_t)MAX_HIDDENSIZE_PER_PIECE);
    __ubuf__ CalType *ubuf2 =
        reinterpret_cast<__ubuf__ CalType *>((uintptr_t)(MAX_HIDDENSIZE_PER_PIECE * 2));
    __ubuf__ CalType *ubuf3 =
        reinterpret_cast<__ubuf__ CalType *>((uintptr_t)(MAX_HIDDENSIZE_PER_PIECE * 3));
#if !(__NPU_ARCH__ == 3510)
    __ubuf__ CalType *cal_ubuf =
        reinterpret_cast<__ubuf__ CalType *>((uintptr_t)(MAX_HIDDENSIZE_PER_PIECE * 4));
#endif

    int32_t token_len = dim * sizeof(CalType);
    int32_t tokens_per_tile = MAX_HIDDENSIZE_PER_PIECE / token_len;

#if !(__NPU_ARCH__ == 3510)
    // The tile-loop vector ops run repeat_dtype full repeats, not the exact tile
    // element count: the block-rounded GM writeback carries the tail lanes out,
    // so they must hold refreshed values.
    uint32_t lanes_per_repeat = VECTOR_MAX_BYTESIZE / sizeof(CalType);
    uint64_t repeat_dtype = DIV_ROUND_UP(tokens_per_tile * dim, lanes_per_repeat);
    // Level-0 isSetMask=false forms: the tile element count is padded to an
    // exact number of full repeats, so the full mask + repeat is bit-equivalent
    // to the count form; these read the pinned full mask instead.
    uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
#endif

    // Config for copy operation
    uint16_t token_len_burst = DIV_ROUND_UP(token_len, BLOCK_SIZE);
    DataCopyParams out_copy_config(1, DIV_ROUND_UP(tokens_per_tile * token_len, BLOCK_SIZE), 0, 0);
    DataCopyParams token_copy_config(tokens_per_tile, token_len_burst, token_len_burst, 0);

    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    for (int32_t copied = 0, ping = 1; copied < tokens_to_copy; copied += tokens_per_tile) {
        __ubuf__ CalType *x_ubuf = ping ? ubuf0 : ubuf2;
        __ubuf__ CalType *y_ubuf = ping ? ubuf1 : ubuf3;
        auto event_id = ping ? EVENT_ID0 : EVENT_ID1;

        int32_t to_copy = tokens_per_tile;
        if (copied + to_copy > tokens_to_copy) {
            to_copy = tokens_to_copy - copied;
            out_copy_config.blockLen = DIV_ROUND_UP(to_copy * token_len, BLOCK_SIZE);
            token_copy_config.blockCount = to_copy;
        }

        WaitFlag<HardEvent::MTE3_MTE2>(event_id);

        DataCopy(UbView(x_ubuf, slot_elems), GmView((__gm__ SrcType *)x + x_offset),
                 token_copy_config);
        DataCopy(UbView(y_ubuf, slot_elems), GmView((__gm__ SrcType *)x + x_offset + dim),
                 token_copy_config);

        x_offset += 2 * dim * to_copy;
        SetFlag<HardEvent::MTE2_V>(event_id);
        WaitFlag<HardEvent::MTE2_V>(event_id);

#if __NPU_ARCH__ == 3510
        // dav_c310: one Reg-base VF call replaces the whole clamp+silu chain
        // (SiluMulVF above). count covers exactly this tile's valid elements
        // (to_copy * dim — a 32B multiple by the host row-alignment contract),
        // so the tail repeat masks off instead of recomputing the full-repeat
        // envelope over stale staging lanes; the exact-burst GM writeback never
        // reads those lanes either way. asc_vf_call is a synchronous in-order
        // V-pipe call, so the V_MTE3 flag below still orders the VF stores
        // before the copy-out.
        {
            const uint32_t count = static_cast<uint32_t>(to_copy) * dim;
            constexpr uint32_t oneRepeatSize = VECTOR_MAX_BYTESIZE / sizeof(CalType);
            const uint16_t repeatTimes = (uint16_t)DIV_ROUND_UP(count, oneRepeatSize);
            if (swiglu_limit > 0.0f) {
                asc_vf_call<SiluMulVF<CalType, true>>(x_ubuf, x_ubuf, y_ubuf, swiglu_limit, count,
                                                      oneRepeatSize, repeatTimes);
            } else {
                asc_vf_call<SiluMulVF<CalType, false>>(x_ubuf, x_ubuf, y_ubuf, swiglu_limit, count,
                                                       oneRepeatSize, repeatTimes);
            }
        }
#else
        // SwiGLU clamp: up = clamp(up, -L, L), gate = clamp(gate, max=L).
        // x_ubuf = gate, y_ubuf = up.
        if (swiglu_limit > 0.0f) {
            Mins<CalType, false>(UbView(x_ubuf, slot_elems), UbView(x_ubuf, slot_elems),
                                 (CalType)swiglu_limit, fullMask, (uint8_t)repeat_dtype,
                                 UnaryRepeatParams(1, 1, 8, 8));
            Mins<CalType, false>(UbView(y_ubuf, slot_elems), UbView(y_ubuf, slot_elems),
                                 (CalType)swiglu_limit, fullMask, (uint8_t)repeat_dtype,
                                 UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();
            Maxs<CalType, false>(UbView(y_ubuf, slot_elems), UbView(y_ubuf, slot_elems),
                                 (CalType)(-swiglu_limit), fullMask, (uint8_t)repeat_dtype,
                                 UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();
        }

        Muls<CalType, false>(UbView(cal_ubuf, slot_elems), UbView(x_ubuf, slot_elems),
                             (CalType)-1.0, fullMask, (uint8_t)repeat_dtype,
                             UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();

        Exp<CalType, false>(UbView(cal_ubuf, slot_elems), UbView(cal_ubuf, slot_elems), fullMask,
                            (uint8_t)repeat_dtype, UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();

        Adds<CalType, false>(UbView(cal_ubuf, slot_elems), UbView(cal_ubuf, slot_elems),
                             (CalType)1.0, fullMask, (uint8_t)repeat_dtype,
                             UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();

        // silu = x / (1 + e^-x)
        Div<CalType, false>(UbView(cal_ubuf, slot_elems), UbView(x_ubuf, slot_elems),
                            UbView(cal_ubuf, slot_elems), fullMask, (uint8_t)repeat_dtype,
                            BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();

        // x * silu(x) = y * x / (1 + e^-x)
        Mul<CalType, false>(UbView(x_ubuf, slot_elems), UbView(y_ubuf, slot_elems),
                            UbView(cal_ubuf, slot_elems), fullMask, (uint8_t)repeat_dtype,
                            BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();
#endif

        SetFlag<HardEvent::V_MTE3>(event_id);
        WaitFlag<HardEvent::V_MTE3>(event_id);

        DataCopy(GmView((__gm__ SrcType *)y + y_offset), UbView(x_ubuf, slot_elems),
                 out_copy_config);
        SetFlag<HardEvent::MTE3_MTE2>(event_id);

        ping = 1 - ping;
        y_offset += to_copy * dim;
    }
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    PipeBarrier<PIPE_ALL>();
}

#define SILU_AND_MUL_FUNC_DEFINE(dtype, cast_type)                                      \
    extern "C" __global__ __aicore__ void silu_and_mul_##dtype(                         \
        GM_ADDR x, GM_ADDR y, GM_ADDR pnum_tokens, uint32_t n_tokens, uint32_t dim,     \
        float swiglu_limit)                                                             \
    {                                                                                   \
        silu_and_mul<dtype, cast_type>(x, y, pnum_tokens, n_tokens, dim, swiglu_limit); \
    }

#else
#define SILU_AND_MUL_FUNC_DEFINE(dtype, cast_type)                                  \
    extern "C" __global__ __aicore__ void silu_and_mul_##dtype(                     \
        GM_ADDR x, GM_ADDR y, GM_ADDR pnum_tokens, uint32_t n_tokens, uint32_t dim, \
        float swiglu_limit)                                                         \
    {                                                                               \
    }
#endif
