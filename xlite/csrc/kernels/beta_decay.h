/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
 */
#pragma once
#include "kernel_operator.h"
#include "kernel_macro.h"

#include "debug.h"

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)

static __aicore__ inline void DumpBufferIndex(__ubuf__ float *buf, const __gm__ char *name,
                                              int size, int step = 1)
{
    DumpBuffer(buf, name, size, step, 1, true);
}

#if __NPU_ARCH__ == 3510
// Cast traits for the VF chains (cast-vf parity with the CANN arch35 reference
// kernels, same spelling as the silu_and_mul precedent): widening is exact so
// round/sat stay UNKNOWN; narrowing rounds nearest-even (CAST_RINT) to match
// the membase Cast<Dtype, float> exit bit for bit (membase passes CAST_RINT
// for bf16 and CAST_NONE for f16, which the Reg layer maps to the same RNE).
static constexpr AscendC::Reg::CastTrait BETA_VF_WIDEN_TO_F32 = {
    AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
static constexpr AscendC::Reg::CastTrait BETA_VF_NARROW_TO_DT = {
    AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::SAT, AscendC::Reg::MaskMergeMode::ZEROING,
    RoundMode::CAST_RINT};

// Sigmoid chain beta = 1 / (1 + e^-x) as one Reg-base Vector Function (dav_c310
// only, issue #47 T4). The membase form pays one UB read+write per chain op
// (Muls/Exp/Adds/Div) plus a PipeBarrier between RAW neighbors — and for the
// 16-bit dtypes two more for the dtype<->fp32 Cast pair; the VF form loads the
// row once, keeps every intermediate (negated input, exp, 1+exp, the ones
// constant and the quotient) register-resident, and stores the single result
// lane back. Register arithmetic is dual-issue on 950PR/950DT, so the chain
// runs at issue rate instead of the UB's 2-VL-per-cycle read cap.
// Cast-chain rules: the widest type (float) sets both the mask format and the
// per-iteration lane count (64), so the 16-bit loads use DIST_UNPACK_B16 (each
// 16-bit lane into a 32-bit slot) and the store uses DIST_PACK_B32. Iteration
// addressing advances the raw pointers by 64 elements per repeat (the
// CastIntrinsicsImplVF pattern); the per-repeat offset via CreateAddrReg's
// index/stride pair was measured on the 950 camodel to address only the first
// repeat window (the vag intrinsic on arch 3510 carries a single stride and
// drops the index), so plain pointer advancement is used instead.
// The ones numerator is a Reg::Duplicate in-register, so the membase ones_buf
// staging is retired on this arch. Reg::Div keeps the same VDIV lowering the
// membase chain maps to, so per-lane numerics are unchanged. The loop is
// HardwareLoop-shaped: uint16_t induction from 0, step +1, no jumps inside
// (the dtype cast arms are compile-time if constexpr on the template
// parameter); the tail repeat masks off instead of computing the full envelope.
// count is the exact valid element count (num_v_heads); lanes past it are
// never copied out for 32B-aligned head counts (the in-service shapes), and
// for non-aligned counts the block-rounded DataCopy writeback already
// over-writes neighboring rows in the membase form as well.
template <typename Dtype>
__simd_vf__ inline void BetaSigmoidVF(__ubuf__ Dtype *dstAddr, __ubuf__ Dtype *srcAddr,
                                      uint32_t count, uint16_t repeatTimes)
{
    constexpr bool kNarrow = !std::is_same<Dtype, float>::value;
    // Cast chain widest type is float -> 64 f32 lanes per VF register.
    constexpr uint32_t fOneRepeatSize = VECTOR_MAX_BYTESIZE / sizeof(float);
    AscendC::Reg::RegTensor<Dtype> srcDReg;
    AscendC::Reg::RegTensor<Dtype> dstDReg;
    AscendC::Reg::RegTensor<float> actReg;
    AscendC::Reg::RegTensor<float> onesReg;
    AscendC::Reg::MaskReg mask;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        __ubuf__ Dtype *src = srcAddr + i * fOneRepeatSize;
        __ubuf__ Dtype *dst = dstAddr + i * fOneRepeatSize;
        uint32_t remain = count - i * fOneRepeatSize;
        // Widest type in the cast chain (float) sets the mask format.
        mask = AscendC::Reg::UpdateMask<float>(remain);
        if constexpr (kNarrow) {
            AscendC::Reg::LoadAlign<Dtype, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(srcDReg, src);
            AscendC::Reg::Cast<float, Dtype, BETA_VF_WIDEN_TO_F32>(actReg, srcDReg, mask);
        } else {
            AscendC::Reg::LoadAlign(actReg, reinterpret_cast<__ubuf__ float *>(src));
        }
        AscendC::Reg::Muls(actReg, actReg, -1.0f, mask);
        AscendC::Reg::Exp(actReg, actReg, mask);
        AscendC::Reg::Adds(actReg, actReg, 1.0f, mask);
        AscendC::Reg::Duplicate(onesReg, 1.0f, mask);
        // sigmoid(x) = 1 / (1 + e^-x); Reg::Div keeps the membase VDIV numerics.
        AscendC::Reg::Div(actReg, onesReg, actReg, mask);
        if constexpr (kNarrow) {
            AscendC::Reg::Cast<Dtype, float, BETA_VF_NARROW_TO_DT>(dstDReg, actReg, mask);
            AscendC::Reg::StoreAlign<Dtype, AscendC::Reg::StoreDist::DIST_PACK_B32>(dst, dstDReg,
                                                                                    mask);
        } else {
            AscendC::Reg::StoreAlign(reinterpret_cast<__ubuf__ float *>(dst), actReg, mask);
        }
    }
}

// Per-head decay gate -exp(A_log) as one Reg-base Vector Function (dav_c310
// only, issue #47 T4): Exp + Muls(-1) in registers, with the dtype<->fp32
// cast-in fused for the 16-bit dtypes (the narrow A_log row is loaded with
// DIST_UNPACK_B16 and widened in-register). The dst is always the fp32
// A_log_buf slot; the src is A_log_buf itself for the fp32/native-fp32 input
// and the conv_A_log staging for the 16-bit input. Pointer advancement per
// repeat: 64 narrow elements on the src, 64 floats on the dst.
template <typename Dtype>
__simd_vf__ inline void DecayGateVF(__ubuf__ float *dstAddr, __ubuf__ Dtype *srcAddr,
                                    uint32_t count, uint16_t repeatTimes)
{
    constexpr bool kNarrow = !std::is_same<Dtype, float>::value;
    constexpr uint32_t fOneRepeatSize = VECTOR_MAX_BYTESIZE / sizeof(float);
    AscendC::Reg::RegTensor<Dtype> srcDReg;
    AscendC::Reg::RegTensor<float> actReg;
    AscendC::Reg::MaskReg mask;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        __ubuf__ Dtype *src = srcAddr + i * fOneRepeatSize;
        __ubuf__ float *dst = dstAddr + i * fOneRepeatSize;
        uint32_t remain = count - i * fOneRepeatSize;
        mask = AscendC::Reg::UpdateMask<float>(remain);
        if constexpr (kNarrow) {
            AscendC::Reg::LoadAlign<Dtype, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(srcDReg, src);
            AscendC::Reg::Cast<float, Dtype, BETA_VF_WIDEN_TO_F32>(actReg, srcDReg, mask);
        } else {
            AscendC::Reg::LoadAlign(actReg, reinterpret_cast<__ubuf__ float *>(src));
        }
        // e^x then -(e^x), both in-register (same op order as the membase chain).
        AscendC::Reg::Exp(actReg, actReg, mask);
        AscendC::Reg::Muls(actReg, actReg, -1.0f, mask);
        AscendC::Reg::StoreAlign(dst, actReg, mask);
    }
}

// dtype->fp32 widening alone (dt_bias staging) as one Reg-base Vector Function
// (dav_c310 only): DIST_UNPACK_B16 load + in-register Cast, fp32 store. Only
// the 16-bit dtypes take this path (the fp32/native-fp32 input copies straight
// into the fp32 slot). Pointer advancement per repeat: 64 narrow elements in,
// 64 floats out.
template <typename Dtype>
__simd_vf__ inline void CastWidenVF(__ubuf__ float *dstAddr, __ubuf__ Dtype *srcAddr,
                                    uint32_t count, uint16_t repeatTimes)
{
    constexpr uint32_t fOneRepeatSize = VECTOR_MAX_BYTESIZE / sizeof(float);
    AscendC::Reg::RegTensor<Dtype> srcDReg;
    AscendC::Reg::RegTensor<float> dstReg;
    AscendC::Reg::MaskReg mask;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        __ubuf__ Dtype *src = srcAddr + i * fOneRepeatSize;
        __ubuf__ float *dst = dstAddr + i * fOneRepeatSize;
        uint32_t remain = count - i * fOneRepeatSize;
        mask = AscendC::Reg::UpdateMask<float>(remain);
        AscendC::Reg::LoadAlign<Dtype, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(srcDReg, src);
        AscendC::Reg::Cast<float, Dtype, BETA_VF_WIDEN_TO_F32>(dstReg, srcDReg, mask);
        AscendC::Reg::StoreAlign(dst, dstReg, mask);
    }
}

// Per-row decay chain g = -e^A_log * softplus(a + dt_bias) as one Reg-base
// Vector Function (dav_c310 only, issue #47 T4): Add/Exp/Adds/Ln/Mul in
// registers with the dt_bias and -exp(A_log) operands loaded from their fp32
// staging slots. Two output arms replace the membase runtime output branch:
// DecayRowF32VF below stores the fp32 result to a_buf for the fp32-gate
// copy-out (fp32 rows and the native fp32 gate), DecayRowNarrowVF narrows
// back to the row dtype in-register and stores conv_a for the plain dtype
// copy-out. The 16-bit input is loaded with DIST_UNPACK_B16 and widened
// in-register; for Dtype=float the widen is the identity load. All pointers
// advance 64 elements per repeat (narrow on the 16-bit slots, floats on the
// fp32 side inputs and output).
template <typename Dtype>
__simd_vf__ inline void DecayRowF32VF(__ubuf__ float *dstAddr, __ubuf__ Dtype *srcAddr,
                                      __ubuf__ float *dtBiasAddr, __ubuf__ float *negExpALogAddr,
                                      uint32_t count, uint16_t repeatTimes)
{
    constexpr bool kNarrow = !std::is_same<Dtype, float>::value;
    constexpr uint32_t fOneRepeatSize = VECTOR_MAX_BYTESIZE / sizeof(float);
    AscendC::Reg::RegTensor<Dtype> srcDReg;
    AscendC::Reg::RegTensor<float> actReg;
    AscendC::Reg::RegTensor<float> biasReg;
    AscendC::Reg::RegTensor<float> gateReg;
    AscendC::Reg::MaskReg mask;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        __ubuf__ Dtype *src = srcAddr + i * fOneRepeatSize;
        __ubuf__ float *bias = dtBiasAddr + i * fOneRepeatSize;
        __ubuf__ float *gate = negExpALogAddr + i * fOneRepeatSize;
        __ubuf__ float *dst = dstAddr + i * fOneRepeatSize;
        uint32_t remain = count - i * fOneRepeatSize;
        mask = AscendC::Reg::UpdateMask<float>(remain);
        if constexpr (kNarrow) {
            AscendC::Reg::LoadAlign<Dtype, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(srcDReg, src);
            AscendC::Reg::Cast<float, Dtype, BETA_VF_WIDEN_TO_F32>(actReg, srcDReg, mask);
        } else {
            AscendC::Reg::LoadAlign(actReg, reinterpret_cast<__ubuf__ float *>(src));
        }
        AscendC::Reg::LoadAlign(biasReg, bias);
        AscendC::Reg::LoadAlign(gateReg, gate);
        // x = a + dt_bias
        AscendC::Reg::Add(actReg, actReg, biasReg, mask);
        AscendC::Reg::Exp(actReg, actReg, mask);
        AscendC::Reg::Adds(actReg, actReg, 1.0f, mask);
        // softplus(x) = ln(1 + e^x)
        AscendC::Reg::Ln(actReg, actReg, mask);
        // g = -e^A_log * softplus(x)
        AscendC::Reg::Mul(actReg, actReg, gateReg, mask);
        AscendC::Reg::StoreAlign(dst, actReg, mask);
    }
}

// Narrow-out variant of the per-row decay chain (16-bit dtypes only, plain
// dtype copy-out): in-place on the conv_a staging slot — the entry widen, the
// whole softplus chain and the exit narrow all stay register-resident, so the
// a_buf round trip and both Cast barriers of the membase form drop out. The
// narrow in/out advance 64 narrow elements per repeat, the fp32 side inputs
// 64 floats.
template <typename Dtype>
__simd_vf__ inline void DecayRowNarrowVF(__ubuf__ Dtype *dstAddr, __ubuf__ Dtype *srcAddr,
                                         __ubuf__ float *dtBiasAddr, __ubuf__ float *negExpALogAddr,
                                         uint32_t count, uint16_t repeatTimes)
{
    constexpr uint32_t fOneRepeatSize = VECTOR_MAX_BYTESIZE / sizeof(float);
    AscendC::Reg::RegTensor<Dtype> srcDReg;
    AscendC::Reg::RegTensor<Dtype> dstDReg;
    AscendC::Reg::RegTensor<float> actReg;
    AscendC::Reg::RegTensor<float> biasReg;
    AscendC::Reg::RegTensor<float> gateReg;
    AscendC::Reg::MaskReg mask;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        __ubuf__ Dtype *src = srcAddr + i * fOneRepeatSize;
        __ubuf__ Dtype *dst = dstAddr + i * fOneRepeatSize;
        __ubuf__ float *bias = dtBiasAddr + i * fOneRepeatSize;
        __ubuf__ float *gate = negExpALogAddr + i * fOneRepeatSize;
        uint32_t remain = count - i * fOneRepeatSize;
        mask = AscendC::Reg::UpdateMask<float>(remain);
        AscendC::Reg::LoadAlign<Dtype, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(srcDReg, src);
        AscendC::Reg::Cast<float, Dtype, BETA_VF_WIDEN_TO_F32>(actReg, srcDReg, mask);
        AscendC::Reg::LoadAlign(biasReg, bias);
        AscendC::Reg::LoadAlign(gateReg, gate);
        // x = a + dt_bias
        AscendC::Reg::Add(actReg, actReg, biasReg, mask);
        AscendC::Reg::Exp(actReg, actReg, mask);
        AscendC::Reg::Adds(actReg, actReg, 1.0f, mask);
        // softplus(x) = ln(1 + e^x)
        AscendC::Reg::Ln(actReg, actReg, mask);
        // g = -e^A_log * softplus(x)
        AscendC::Reg::Mul(actReg, actReg, gateReg, mask);
        AscendC::Reg::Cast<Dtype, float, BETA_VF_NARROW_TO_DT>(dstDReg, actReg, mask);
        AscendC::Reg::StoreAlign<Dtype, AscendC::Reg::StoreDist::DIST_PACK_B32>(dst, dstDReg, mask);
    }
}
#endif

template <typename Dtype>
class BetaDecay
{
public:
    __aicore__ inline BetaDecay()
    {
    }

    __aicore__ inline void Init(GM_ADDR b, GM_ADDR a, GM_ADDR A_log, GM_ADDR dt_bias, GM_ADDR beta,
                                GM_ADDR g, uint32_t bsz, uint32_t seqlen, uint32_t num_v_heads,
                                uint32_t logFp32 = 0, uint32_t biasFp32 = 0, uint32_t gFp32 = 0)
    {
        SetAtomicNone();
        set_mask_norm();
        set_vector_mask((uint64_t)-1, (uint64_t)-1);
        // The members hold raw __gm__/__ubuf__ pointers; the fp32-gated paths read
        // A_log/dt_bias/g as float through reinterpret casts of the same bases.
        // Views are bound at each use site (UbView/GmView) so positions stay
        // compile-time.
        this->b = reinterpret_cast<__gm__ Dtype *>(b);
        this->a = reinterpret_cast<__gm__ Dtype *>(a);
        this->A_log = reinterpret_cast<__gm__ Dtype *>(A_log);
        this->dt_bias = reinterpret_cast<__gm__ Dtype *>(dt_bias);
        this->beta = reinterpret_cast<__gm__ Dtype *>(beta);
        this->g = reinterpret_cast<__gm__ Dtype *>(g);

        this->bsz = bsz;
        this->seqlen = seqlen;
        this->num_v_heads = num_v_heads;
        this->logFp32 = logFp32;
        this->biasFp32 = biasFp32;
        this->gFp32 = gFp32;

        num = DIV_ROUND_UP(num_v_heads * sizeof(Dtype), 32);
        // Every Level-0 vector instruction runs on the fp32 compute buffers and
        // consumes 64 floats (8 blocks) per repeat, so the repeat envelope is
        // derived from the fp32 width, not the staging dtype's block count
        // (issue #69); for fp32 it coincides with that block-count derivation.
        calcRepeat = DIV_ROUND_UP(num_v_heads * sizeof(float), 32 * 8);

        // UB layout: zero-based slot offsets, every slot 256B-aligned.
        uint64_t off = 0;
        uint64_t stride = DIV_ROUND_UP(num_v_heads * sizeof(Dtype), 256) * 256;
        convElems = (uint32_t)(stride / sizeof(Dtype));
        if constexpr (!(std::is_same<Dtype, float>::value)) {
            conv_b = reinterpret_cast<__ubuf__ Dtype *>(off);
            off += stride;
            conv_a = reinterpret_cast<__ubuf__ Dtype *>(off);
            off += stride;
            conv_A_log = reinterpret_cast<__ubuf__ Dtype *>(off);
            off += stride;
            conv_dt_bias = reinterpret_cast<__ubuf__ Dtype *>(off);
            off += stride;
        }
        stride = DIV_ROUND_UP(num_v_heads * sizeof(float), 256) * 256;
        bufElems = (uint32_t)(stride / sizeof(float));
        b_buf = reinterpret_cast<__ubuf__ float *>(off);
        off += stride;
        a_buf = reinterpret_cast<__ubuf__ float *>(off);
        off += stride;
        A_log_buf = reinterpret_cast<__ubuf__ float *>(off);
        off += stride;
        dt_bias_buf = reinterpret_cast<__ubuf__ float *>(off);
        off += stride;
        beta_buf = reinterpret_cast<__ubuf__ float *>(off);
        off += stride;
        g_buf = reinterpret_cast<__ubuf__ float *>(off);
        off += stride;
        ones_buf = reinterpret_cast<__ubuf__ float *>(off);
    }

    __aicore__ inline void Beta()
    {
#if !(__NPU_ARCH__ == 3510)
        // ones covers the full repeat envelope (DIV_ROUND_UP(num_v_heads, 64) x 64
        // lanes).
        int lanesPerRepeat = VECTOR_MAX_BYTESIZE / sizeof(float);
        int onesCount = DIV_ROUND_UP(num_v_heads, lanesPerRepeat) * lanesPerRepeat;
        // The dtype<->fp32 casts stay Level-0 under the ambient full window (the
        // count forms would re-emit the mask dance per call): strides are the
        // canonical mixed-width Cast values — 8 blocks on the fp32 side, 4 on
        // the fp16/bf16 side, since a repeat counts 64 elements of the wider
        // operand (issue #69).
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        // Level-0 under the ambient full window (kernel entry pins it; no
        // partial-window op runs in this kernel).
        Duplicate<float, false>(UbView(ones_buf, bufElems), (float)1.0, fullMask,
                                (uint8_t)(onesCount / lanesPerRepeat), (uint16_t)1, (uint8_t)8);
        PipeBarrier<PIPE_V>();
        const uint8_t castRepeat = static_cast<uint8_t>(calcRepeat);
#else
        // dav_c310: the sigmoid chain runs as one Reg-base VF (BetaSigmoidVF
        // above); its constant numerator is a Reg::Duplicate in-register, so the
        // ones_buf staging init is retired here (the slot stays allocated so the
        // two paths remain a single-variable A/B). calcRepeat already equals the
        // VF trip count ceil(num_v_heads / 64) — see the Init comment.
        const uint32_t vfCount = num_v_heads;
        const uint16_t vfRepeat = static_cast<uint16_t>(calcRepeat);
#endif
        for (int i = 0; i < bsz * seqlen; i++) {
            if (i % block_num != block_idx)
                continue;
            int bOffset = num_v_heads * i;
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            if constexpr (std::is_same<Dtype, float>::value) {
                DataCopy(UbView(b_buf, bufElems), GmView(b + bOffset),
                         DataCopyParams(num, 1, 0, 0));
                PipeBarrier<PIPE_MTE2>();
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            } else {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                DataCopy(UbView(conv_b, convElems), GmView(b + bOffset),
                         DataCopyParams(num, 1, 0, 0));
                PipeBarrier<PIPE_MTE2>();
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            }

#if __NPU_ARCH__ == 3510
            // dav_c310: one Reg-base VF call replaces the entry Cast, the sigmoid
            // chain and (for the 16-bit dtypes) the exit Cast (BetaSigmoidVF
            // above). The VF loads the copy-in's conv_b/b_buf lanes — the
            // MTE2_V wait above orders them — and stores the result lanes back
            // in-place. asc_vf_call is a synchronous in-order V-pipe call, so
            // the V_MTE3 flag below still orders the VF stores before the
            // copy-out; the V_MTE2 handshake above still guards the WAR of
            // conv_b against the previous row's copy-out.
            if constexpr (std::is_same<Dtype, float>::value) {
                asc_vf_call<BetaSigmoidVF<float>>(b_buf, b_buf, vfCount, vfRepeat);
            } else {
                asc_vf_call<BetaSigmoidVF<Dtype>>(conv_b, conv_b, vfCount, vfRepeat);
            }
#else
            if constexpr (!std::is_same<Dtype, float>::value) {
                Cast<float, Dtype, false>(UbView(b_buf, bufElems), UbView(conv_b, convElems),
                                          RoundMode::CAST_NONE, fullMask, castRepeat,
                                          UnaryRepeatParams{1, 1, 8, 4});
                PipeBarrier<PIPE_V>();
            }

            // sigmoid chain in Level-0 under the ambient full window: the count
            // forms would re-emit the mask dance per call (envelope = castRepeat
            // x 64 lanes).
            Muls<float, false>(UbView(b_buf, bufElems), UbView(b_buf, bufElems), (float)-1.0,
                               fullMask, castRepeat, UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();

            Exp<float, false>(UbView(b_buf, bufElems), UbView(b_buf, bufElems), fullMask,
                              castRepeat, UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();

            Adds<float, false>(UbView(b_buf, bufElems), UbView(b_buf, bufElems), (float)1.0,
                               fullMask, castRepeat, UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();

            // sigmoid(x) = 1 / (1 + e^-x)
            Div<float, false>(UbView(b_buf, bufElems), UbView(ones_buf, bufElems),
                              UbView(b_buf, bufElems), fullMask, castRepeat,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            PipeBarrier<PIPE_V>();
#endif

            if constexpr (std::is_same<Dtype, float>::value) {
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopy(GmView(beta + bOffset), UbView(b_buf, bufElems),
                         DataCopyParams(num, 1, 0, 0));
                PipeBarrier<PIPE_MTE3>();
            } else {
#if __NPU_ARCH__ == 3510
                // The dtype<->fp32 cast pair and the sigmoid chain ran inside the
                // VF; conv_b already holds the narrowed result lanes.
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopy(GmView(beta + bOffset), UbView(conv_b, convElems),
                         DataCopyParams(num, 1, 0, 0));
                PipeBarrier<PIPE_MTE3>();
#else
                // CAST_NONE and CAST_RINT denote the same round-to-nearest-even for
                // the lossy f32->f16/bf16 conversions; the per-dtype pick exists
                // because dav_c220 implements CAST_NONE only for f32->f16.
                constexpr RoundMode kRound = std::is_same<Dtype, float16_t>::value
                                                 ? RoundMode::CAST_NONE
                                                 : RoundMode::CAST_RINT;
                Cast<Dtype, float, false>(UbView(conv_b, convElems), UbView(b_buf, bufElems),
                                          kRound, fullMask, castRepeat,
                                          UnaryRepeatParams{1, 1, 4, 8});
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopy(GmView(beta + bOffset), UbView(conv_b, convElems),
                         DataCopyParams(num, 1, 0, 0));
                PipeBarrier<PIPE_MTE3>();
#endif
            }
        }
    }

    __aicore__ inline void Decay()
    {
#if !(__NPU_ARCH__ == 3510)
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        const uint8_t castRepeat = static_cast<uint8_t>(calcRepeat);
#else
        const uint32_t vfCount = num_v_heads;
        const uint16_t vfRepeat = static_cast<uint16_t>(calcRepeat);
#endif
        const uint32_t gateBytes = num_v_heads * sizeof(float);
        // load A_log
        if (logFp32 || std::is_same<Dtype, float>::value) {
            CopyGmToUbufAligned(UbView(A_log_buf, bufElems),
                                GmView(reinterpret_cast<__gm__ float *>(A_log)), gateBytes);
            PipeBarrier<PIPE_MTE2>();
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
#if __NPU_ARCH__ == 3510
            // dav_c310: the gate chain (Exp + Muls(-1)) runs as one Reg-base VF
            // in-place on the fp32 slot (DecayGateVF above); the MTE2_V wait
            // above orders its loads.
            asc_vf_call<DecayGateVF<float>>(A_log_buf, A_log_buf, vfCount, vfRepeat);
#endif
        } else {
            DataCopy(UbView(conv_A_log, convElems), GmView(A_log), DataCopyParams(num, 1, 0, 0));
            PipeBarrier<PIPE_MTE2>();
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
#if __NPU_ARCH__ == 3510
            // dav_c310: the entry Cast and the gate chain run fused as one
            // Reg-base VF (DecayGateVF above): unpacked load of conv_A_log,
            // in-register widen, Exp + Muls(-1), fp32 store to A_log_buf.
            asc_vf_call<DecayGateVF<Dtype>>(A_log_buf, conv_A_log, vfCount, vfRepeat);
#else
            Cast<float, Dtype, false>(UbView(A_log_buf, bufElems), UbView(conv_A_log, convElems),
                                      RoundMode::CAST_NONE, fullMask, castRepeat,
                                      UnaryRepeatParams{1, 1, 8, 4});
            PipeBarrier<PIPE_V>();
#endif
        }
#if !(__NPU_ARCH__ == 3510)
        // e^x; Level-0 under the ambient full window.
        Exp<float, false>(UbView(A_log_buf, bufElems), UbView(A_log_buf, bufElems), fullMask,
                          castRepeat, UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();

        // -(e^x); Level-0 under the ambient full window.
        Muls<float, false>(UbView(A_log_buf, bufElems), UbView(A_log_buf, bufElems), (float)-1.0,
                           fullMask, castRepeat, UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
#endif
        // load dt_bias
        if (biasFp32 || std::is_same<Dtype, float>::value) {
            CopyGmToUbufAligned(UbView(dt_bias_buf, bufElems),
                                GmView(reinterpret_cast<__gm__ float *>(dt_bias)), gateBytes);
            PipeBarrier<PIPE_MTE2>();
        } else {
            DataCopy(UbView(conv_dt_bias, convElems), GmView(dt_bias),
                     DataCopyParams(num, 1, 0, 0));
            PipeBarrier<PIPE_MTE2>();
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
#if __NPU_ARCH__ == 3510
            // dav_c310: the entry Cast runs as one Reg-base VF (CastWidenVF
            // above): unpacked load of conv_dt_bias, in-register widen, fp32
            // store to dt_bias_buf.
            asc_vf_call<CastWidenVF<Dtype>>(dt_bias_buf, conv_dt_bias, vfCount, vfRepeat);
#else
            Cast<float, Dtype, false>(UbView(dt_bias_buf, bufElems),
                                      UbView(conv_dt_bias, convElems), RoundMode::CAST_NONE,
                                      fullMask, castRepeat, UnaryRepeatParams{1, 1, 8, 4});
            PipeBarrier<PIPE_V>();
#endif
        }
        // load a and calc decay
        for (int i = 0; i < bsz * seqlen; i++) {
            if (i % block_num != block_idx)
                continue;
            int aOffset = num_v_heads * i;
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            if constexpr (std::is_same<Dtype, float>::value) {
                DataCopy(UbView(a_buf, bufElems), GmView(a + aOffset),
                         DataCopyParams(num, 1, 0, 0));
                PipeBarrier<PIPE_MTE2>();
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            } else {
                DataCopy(UbView(conv_a, convElems), GmView(a + aOffset),
                         DataCopyParams(num, 1, 0, 0));
                PipeBarrier<PIPE_MTE2>();
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            }

#if __NPU_ARCH__ == 3510
            // dav_c310: one Reg-base VF call replaces the entry Cast, the
            // softplus chain and (for the plain dtype output) the exit Cast
            // (DecayRowF32VF/DecayRowNarrowVF above). The runtime gate output
            // branch picks the VF: the fp32-gate path stores the fp32 result
            // lanes to a_buf for CopyUbufToGmAligned, the plain dtype path
            // narrows back in-register and stores conv_a. asc_vf_call is a
            // synchronous in-order V-pipe call, so the V_MTE3 flag inside
            // each arm still orders the VF stores before the copy-out.
            if (gFp32 || std::is_same<Dtype, float>::value) {
                if constexpr (std::is_same<Dtype, float>::value) {
                    asc_vf_call<DecayRowF32VF<float>>(a_buf, a_buf, dt_bias_buf, A_log_buf, vfCount,
                                                      vfRepeat);
                } else {
                    asc_vf_call<DecayRowF32VF<Dtype>>(a_buf, conv_a, dt_bias_buf, A_log_buf,
                                                      vfCount, vfRepeat);
                }
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                CopyUbufToGmAligned(GmView(reinterpret_cast<__gm__ float *>(g) + aOffset),
                                    UbView(a_buf, bufElems), gateBytes);
                PipeBarrier<PIPE_MTE3>();
            } else {
                asc_vf_call<DecayRowNarrowVF<Dtype>>(conv_a, conv_a, dt_bias_buf, A_log_buf,
                                                     vfCount, vfRepeat);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopy(GmView(g + aOffset), UbView(conv_a, convElems),
                         DataCopyParams(num, 1, 0, 0));
                PipeBarrier<PIPE_MTE3>();
            }
#else
            if constexpr (!std::is_same<Dtype, float>::value) {
                Cast<float, Dtype, false>(UbView(a_buf, bufElems), UbView(conv_a, convElems),
                                          RoundMode::CAST_NONE, fullMask, castRepeat,
                                          UnaryRepeatParams{1, 1, 8, 4});
                PipeBarrier<PIPE_V>();
            }

            // softplus chain in Level-0 under the ambient full window: the count
            // forms would re-emit the mask dance per call (envelope = castRepeat
            // x 64 lanes).
            // x = a + dt_bias
            Add<float, false>(UbView(a_buf, bufElems), UbView(a_buf, bufElems),
                              UbView(dt_bias_buf, bufElems), fullMask, castRepeat,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            PipeBarrier<PIPE_V>();

            Exp<float, false>(UbView(a_buf, bufElems), UbView(a_buf, bufElems), fullMask,
                              castRepeat, UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();

            Adds<float, false>(UbView(a_buf, bufElems), UbView(a_buf, bufElems), (float)1.0,
                               fullMask, castRepeat, UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();

            // softplus(x) = ln(1 + e^x)
            Ln<float, false>(UbView(a_buf, bufElems), UbView(a_buf, bufElems), fullMask, castRepeat,
                             UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();

            // g = -e^A_log * softplus(x)
            Mul<float, false>(UbView(a_buf, bufElems), UbView(a_buf, bufElems),
                              UbView(A_log_buf, bufElems), fullMask, castRepeat,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            PipeBarrier<PIPE_V>();

            if (gFp32 || std::is_same<Dtype, float>::value) {
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                CopyUbufToGmAligned(GmView(reinterpret_cast<__gm__ float *>(g) + aOffset),
                                    UbView(a_buf, bufElems), gateBytes);
                PipeBarrier<PIPE_MTE3>();
            } else {
                // Same per-dtype round-mode pick as the Beta() output cast: the two
                // spellings are numerically the same RNE, but dav_c220 implements
                // CAST_NONE only for f32->f16.
                constexpr RoundMode kRound = std::is_same<Dtype, float16_t>::value
                                                 ? RoundMode::CAST_NONE
                                                 : RoundMode::CAST_RINT;
                Cast<Dtype, float, false>(UbView(conv_a, convElems), UbView(a_buf, bufElems),
                                          kRound, fullMask, castRepeat,
                                          UnaryRepeatParams{1, 1, 4, 8});
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopy(GmView(g + aOffset), UbView(conv_a, convElems),
                         DataCopyParams(num, 1, 0, 0));
                PipeBarrier<PIPE_MTE3>();
            }
#endif
        }
    }

private:
    __gm__ Dtype *b;
    __gm__ Dtype *a;
    __gm__ Dtype *A_log;
    __gm__ Dtype *dt_bias;
    __gm__ Dtype *beta;
    __gm__ Dtype *g;

    __ubuf__ Dtype *conv_b;
    __ubuf__ Dtype *conv_a;
    __ubuf__ Dtype *conv_A_log;
    __ubuf__ Dtype *conv_dt_bias;
    __ubuf__ float *beta_buf;
    __ubuf__ float *g_buf;
    __ubuf__ float *b_buf;
    __ubuf__ float *a_buf;
    __ubuf__ float *A_log_buf;
    __ubuf__ float *dt_bias_buf;
    __ubuf__ float *ones_buf;
    // Element counts for the UbView bindings above (256B-aligned slot extents).
    uint32_t convElems;
    uint32_t bufElems;

    uint32_t bsz;
    uint32_t seqlen;
    uint32_t num_v_heads;
    uint32_t logFp32, biasFp32, gFp32;

    int num;
    int calcRepeat;
};

#define BETA_DECAY_FUNC_DEFINE(dtype)                                                  \
    extern "C" __global__ __aicore__ void beta_decay_##dtype(                          \
        GM_ADDR b, GM_ADDR a, GM_ADDR A_log, GM_ADDR dt_bias, GM_ADDR beta, GM_ADDR g, \
        uint32_t bsz, uint32_t seqlen, uint32_t num_v_heads)                           \
    {                                                                                  \
        BetaDecay<dtype> op;                                                           \
        op.Init(b, a, A_log, dt_bias, beta, g, bsz, seqlen, num_v_heads);              \
        op.Beta();                                                                     \
        op.Decay();                                                                    \
    }
#else
#define BETA_DECAY_FUNC_DEFINE(dtype)                                                  \
    extern "C" __global__ __aicore__ void beta_decay_##dtype(                          \
        GM_ADDR b, GM_ADDR a, GM_ADDR A_log, GM_ADDR dt_bias, GM_ADDR beta, GM_ADDR g, \
        uint32_t bsz, uint32_t seqlen, uint32_t num_v_heads)                           \
    {                                                                                  \
    }
#endif

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
#define BETA_DECAY_NATIVE_BODY(dtype)                                                  \
    BetaDecay<dtype> op;                                                               \
    op.Init(b, a, A_log, dt_bias, beta, g, bsz, seqlen, heads, logFp32, biasFp32, 1u); \
    op.Beta();                                                                         \
    op.Decay();
#else
#define BETA_DECAY_NATIVE_BODY(dtype)
#endif
#define BETA_DECAY_NATIVE_FUNC_DEFINE(dtype)                                                \
    extern "C" __global__ __aicore__ void beta_decay_native_##dtype(                        \
        GM_ADDR b, GM_ADDR a, GM_ADDR A_log, GM_ADDR dt_bias, GM_ADDR beta, GM_ADDR g,      \
        uint32_t bsz, uint32_t seqlen, uint32_t heads, uint32_t logFp32, uint32_t biasFp32) \
    {                                                                                       \
        BETA_DECAY_NATIVE_BODY(dtype)                                                       \
    }
