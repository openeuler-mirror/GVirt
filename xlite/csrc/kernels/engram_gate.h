/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 *
 * DeepSeek-V4.1 engram gate: fused post-wkv gate + residual inject on the
 * residual stream (AIV). wkv (a matmul) runs outside; this op consumes its
 * [T, (HC+1)*DIM] output (HC*DIM key rows ++ DIM value row) and writes hidden
 * in place.
 *
 * Per token t, per hc branch b (HC branches):
 *   rstd = rsqrt(Σh²/DIM+eps) * rsqrt(Σkey²/DIM+eps)
 *   dot  = Σ(h · (qw*kw) · key) · rstd · DIM^-0.5
 *   mag  = sqrt(max(|dot|, 1e-6))
 *   gate = sigmoid(copysign(mag, dot))   (dot≥0 -> +mag, dot<0 -> -mag)
 *   gate = mask[t] ? gate : 0
 *   out[t,b] = hResid[t,b] + gate · value[t]
 *
 * Rotated checkpoints have two hidden bases: the gate-math (dot/rstd) runs on
 * the un-rotated hidden (hidden @ R.T), the inject adds onto the rotated
 * residual stream (hiddenResidual). On unrotated checkpoints the caller may
 * omit hiddenResidual (host default, ptr==nullptr) or alias hidden's storage;
 * nullptr aliases hidden (no extra GM load). resIn is always loaded and the
 * FMA always injects onto resIn.
 *
 * Layout:
 *   hidden, hiddenResidual, out  [T, HC, DIM] bf16, stride-1 on DIM
 *                               (hiddenResidual may == hidden)
 *   kv     [T, (HC+1)*DIM] bf16  — [t] = key[t, 0..HC*DIM) ++ value[t, DIM)
 *   qw, kw [HC, DIM] bf16
 *   mask   [T] int32 (nonzero = active)
 *
 * One block strides over (token*HC + branch) pairs by block_num: one branch's
 * hidden[DIM] per work item. DIM (V4.1 = 5120) fits a single UB row, loaded
 * whole and not tiled. Single-pass per work item (load -> reduce -> FMA ->
 * store) with inter-work-item ping-pong.
 *
 * Flag protocol (in/out buffers separated):
 *   V<->MTE2 ID0/ID1   h/key ping-pong
 *   V<->MTE3 ID2/ID3   out ping-pong
 *   V<->MTE2 ID4       qw/kw (shared slot, counting-semaphore)
 *   V<->MTE2 ID5/ID6   val/res ping-pong
 * V-internal ordering is pipe_barrier(PIPE_V) only. Scalar readback
 * (hh/kk/hk/rstd/mag/gate) uses V->S EVENT_ID0; each read is acked S->V
 * EVENT_ID0 before V reuses the landing word (calcH/calcKey/scalarRstdH).
 */
#pragma once
#include "kernel_operator.h"
#include "kernel_macro.h"

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)

#if __NPU_ARCH__ == 3510
// Site-width survey of the membase chain (why this kernel is a VF candidate):
// every Repeat-site op (8 bf16->f32 Cast-in, 2 Squares, 3 chain Muls, 2 Muls,
// Add, f32->bf16 Cast-out) walks the full DIM row = repeat repeats of 64 f32
// lanes (DIM=5120 -> 80); the sigmoid/Sqrt/rstd Exp-Div band lives in 1-lane
// scalar slots pinned through SetMask(1) lane windows. The scalar band stays
// byte-identical (per-work-item scalars: a 1-lane VF would pay the same
// V↔S flag pairs and save nothing — the cross-pipe S readback is the cost,
// not the arithmetic); the DIM-wide band rewrites into 3 VF calls, each
// folding per-64-lane register reduces (Reg::Reduce = the vcadd the membase
// WholeReduceSum lowers to on dav_3510) with a small tail fold outside.
// Cast traits (cast-vf parity with the CANN arch35 reference kernels):
// widening needs no rounding; narrowing rounds nearest-even to match the
// membase Cast<bfloat16_t, float, CAST_RINT> exit bit for bit.
static constexpr AscendC::Reg::CastTrait ENGRAM_VF_WIDEN_BF16_TO_F32 = {
    AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
static constexpr AscendC::Reg::CastTrait ENGRAM_VF_NARROW_F32_TO_BF16 = {
    AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

// (A) row-squares VF: reads a bf16 row, widens it to f32 registers, squares,
// and tree-reduces each 64-lane register (Reg::Reduce = the same vcadd the
// membase WholeReduceSum lowers to on dav_3510); the per-register sums emit
// one f32 each via StoreUnAlign (the same emission the membase reduce's
// ReduceUnalignCall uses), landing contiguously in dstSumAddr[0..repeatTimes).
// The call site then folds those partials with the shared ReduceSum helper —
// the same fold the membase form runs over its own per-repeat partials, over
// bit-identical values (same vcadd tree, same VMUL square, same vconv widen).
template <typename T>
__simd_vf__ inline void EngramSquaresVF(__ubuf__ T *srcAddr, __ubuf__ float *dstSumAddr,
                                        uint32_t count, uint16_t repeatTimes)
{
    constexpr uint32_t fOneRepeatSize = VECTOR_MAX_BYTESIZE / sizeof(float);
    AscendC::Reg::RegTensor<T> rowBfReg;
    AscendC::Reg::RegTensor<float> rowReg;
    AscendC::Reg::RegTensor<float> sumReg;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::AddrReg addr;
    AscendC::Reg::UnalignReg ureg;
    __ubuf__ float *dstSum = dstSumAddr;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        addr = AscendC::Reg::CreateAddrReg<T>(i, fOneRepeatSize);
        uint32_t remain = count - i * fOneRepeatSize;
        // Widest type in the cast chain (float) sets the mask format.
        mask = AscendC::Reg::UpdateMask<float>(remain);
        AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(rowBfReg, srcAddr,
                                                                            addr);
        AscendC::Reg::Cast<float, T, ENGRAM_VF_WIDEN_BF16_TO_F32>(rowReg, rowBfReg, mask);
        AscendC::Reg::Mul(rowReg, rowReg, rowReg, mask);
        AscendC::Reg::Reduce<AscendC::ReduceType::SUM, float>(sumReg, rowReg, mask);
        AscendC::Reg::StoreUnAlign<float>(dstSum, sumReg, ureg, 1);
    }
    AscendC::Reg::StoreUnAlignPost<float>(dstSum, ureg, 0);
}

// (B) triple-dot VF: hk chain h·(qw·kw)·key. One pass over the three rows
// (bf16 h, bf16 key, f32 qwF) replaces the membase Cast-in pair + 2 Muls +
// PipeBarriers; per-lane op order and VMUL rounding match the membase chain
// (h*(qw*kw) then *key, one rounding per Mul), then each 64-lane register of
// the product tree-reduces (Reg::Reduce = the membase WholeReduceSum's vcadd)
// and emits one f32 partial via StoreUnAlign, landing contiguously in
// dstSumAddr[0..repeatTimes). The call site folds them with the shared
// ReduceSum helper over bit-identical partials.
template <typename T>
__simd_vf__ inline void EngramTripleDotVF(__ubuf__ T *hAddr, __ubuf__ T *keyAddr,
                                          __ubuf__ float *qwFAddr, __ubuf__ float *dstSumAddr,
                                          uint32_t count, uint16_t repeatTimes)
{
    constexpr uint32_t fOneRepeatSize = VECTOR_MAX_BYTESIZE / sizeof(float);
    AscendC::Reg::RegTensor<T> hBfReg;
    AscendC::Reg::RegTensor<T> keyBfReg;
    AscendC::Reg::RegTensor<float> hReg;
    AscendC::Reg::RegTensor<float> keyReg;
    AscendC::Reg::RegTensor<float> qwFReg;
    AscendC::Reg::RegTensor<float> sumReg;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::AddrReg addr;
    AscendC::Reg::AddrReg addrF;
    AscendC::Reg::UnalignReg ureg;
    __ubuf__ float *dstSum = dstSumAddr;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        addr = AscendC::Reg::CreateAddrReg<T>(i, fOneRepeatSize);
        // qwF is fp32: its address register must step in fp32 elements (the
        // bf16-typed addr steps in 16-bit elements and misaligns qwF for
        // every repeat past the first).
        addrF = AscendC::Reg::CreateAddrReg<float>(i, fOneRepeatSize);
        uint32_t remain = count - i * fOneRepeatSize;
        mask = AscendC::Reg::UpdateMask<float>(remain);
        AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(hBfReg, hAddr, addr);
        AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(keyBfReg, keyAddr,
                                                                            addr);
        AscendC::Reg::LoadAlign(qwFReg, qwFAddr, addrF);
        AscendC::Reg::Cast<float, T, ENGRAM_VF_WIDEN_BF16_TO_F32>(hReg, hBfReg, mask);
        AscendC::Reg::Cast<float, T, ENGRAM_VF_WIDEN_BF16_TO_F32>(keyReg, keyBfReg, mask);
        // hk = h * (qw·kw) * key: two VMULs, one rounding each, same per-lane
        // order as the membase chain.
        AscendC::Reg::Mul(hReg, hReg, qwFReg, mask);
        AscendC::Reg::Mul(hReg, hReg, keyReg, mask);
        AscendC::Reg::Reduce<AscendC::ReduceType::SUM, float>(sumReg, hReg, mask);
        AscendC::Reg::StoreUnAlign<float>(dstSum, sumReg, ureg, 1);
    }
    AscendC::Reg::StoreUnAlignPost<float>(dstSum, ureg, 0);
}

// (C) FMA + narrow VF: out = res + gate*value, computed on widened registers
// and narrowed to the bf16 output row. The membase FMA is an independent
// vmul+vadd (doc contract: no fused FMA contraction); Reg::Muls/Reg::Add are
// the same two instructions. Masked tail lanes never reach GM (exact-burst
// DataCopy contract, host dim%64==0).
template <typename T>
__simd_vf__ inline void EngramFmaVF(__ubuf__ T *dstAddr, __ubuf__ T *resAddr, __ubuf__ T *valAddr,
                                    float gate, uint32_t count, uint16_t repeatTimes)
{
    constexpr uint32_t fOneRepeatSize = VECTOR_MAX_BYTESIZE / sizeof(float);
    AscendC::Reg::RegTensor<T> resBfReg;
    AscendC::Reg::RegTensor<T> valBfReg;
    AscendC::Reg::RegTensor<T> outBfReg;
    AscendC::Reg::RegTensor<float> resReg;
    AscendC::Reg::RegTensor<float> valReg;
    AscendC::Reg::RegTensor<float> prodReg;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::AddrReg addr;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        addr = AscendC::Reg::CreateAddrReg<T>(i, fOneRepeatSize);
        uint32_t remain = count - i * fOneRepeatSize;
        mask = AscendC::Reg::UpdateMask<float>(remain);
        AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(resBfReg, resAddr,
                                                                            addr);
        AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(valBfReg, valAddr,
                                                                            addr);
        AscendC::Reg::Cast<float, T, ENGRAM_VF_WIDEN_BF16_TO_F32>(resReg, resBfReg, mask);
        AscendC::Reg::Cast<float, T, ENGRAM_VF_WIDEN_BF16_TO_F32>(valReg, valBfReg, mask);
        // out = res + gate * value (independent Muls + Add, no FMA contraction)
        AscendC::Reg::Muls(prodReg, valReg, gate, mask);
        AscendC::Reg::Add(resReg, resReg, prodReg, mask);
        AscendC::Reg::Cast<T, float, ENGRAM_VF_NARROW_F32_TO_BF16>(outBfReg, resReg, mask);
        AscendC::Reg::StoreAlign<T, AscendC::Reg::StoreDist::DIST_PACK_B32>(dstAddr, outBfReg, addr,
                                                                            mask);
    }
}
#endif

template <typename Dtype>
__aicore__ void engram_gate(__gm__ Dtype *hidden, __gm__ Dtype *hiddenResidual, __gm__ Dtype *kv,
                            __gm__ Dtype *qw, __gm__ Dtype *kw, __gm__ int32_t *mask,
                            __gm__ Dtype *out, uint32_t numTokens, uint32_t hcMult, uint32_t dim,
                            float eps)
{
    SetAtomicNone();
    set_mask_norm();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);
    // Doc value of the entry-pinned full register for the Level-0
    // isSetMask=false calls below.
    uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
    // Doc value of the lane-0 window the scalar chains pin via SetMask(1).
    uint64_t laneMask[2] = {0x1, 0x0};

    constexpr int calcPad = VECTOR_MAX_NUM_OF_FP32;  // fp32 elems per full vector repeat
    const int repeat = DIV_ROUND_UP(static_cast<int>(dim), calcPad);
    const uint64_t dtypeLen = ROUND_UP(dim * sizeof(Dtype), UB_BUF_ALIGN_SIZE);
    const uint64_t f32Len = ROUND_UP(dim * sizeof(float), UB_BUF_ALIGN_SIZE);
    // The host validates dim % 64 == 0 (XliteOpEngramGate), so the repeat envelope
    // is exact: the Level-0 repeats touch exactly the row's lanes (repeat x 64
    // fp32 lanes == dim). Cast repeat strides: fp32 side 8 x 32B blocks per
    // repeat, Dtype side calcPad * sizeof(Dtype) / 32 blocks.
    constexpr uint8_t dtypeRepStride =
        (uint8_t)(VECTOR_MAX_NUM_OF_FP32 * sizeof(Dtype) / BLOCK_SIZE);

    // UB layout (DIM=5120: bf16 row=10KB, fp32=20KB; ~190KB < 196KB A3). In/out
    // ping-pong pairs are separated so MTE2 load and MTE3 store never target the
    // same slot: hIn/keyIn/valIn/resIn/outIn pairs (bf16 rows; valIn read once in
    // the FMA, resIn the inject base), qwIn/kwIn per-branch constants (ID4 shared
    // slot), and single full-dim fp32 buffers: qwF (qw·kw), calcH/calcKey scratch
    // (reused across gate-math and FMA), scalar* landing words. kwF folds into
    // calcKey (kw converts into calcKey, then qwF=qwF·kw before the key convert).
    uint64_t off = 0;
    __ubuf__ Dtype *hIn0 = reinterpret_cast<__ubuf__ Dtype *>(off);
    off += dtypeLen;
    __ubuf__ Dtype *hIn1 = reinterpret_cast<__ubuf__ Dtype *>(off);
    off += dtypeLen;
    __ubuf__ Dtype *keyIn0 = reinterpret_cast<__ubuf__ Dtype *>(off);
    off += dtypeLen;
    __ubuf__ Dtype *keyIn1 = reinterpret_cast<__ubuf__ Dtype *>(off);
    off += dtypeLen;
    __ubuf__ Dtype *valIn0 = reinterpret_cast<__ubuf__ Dtype *>(off);
    off += dtypeLen;
    __ubuf__ Dtype *valIn1 = reinterpret_cast<__ubuf__ Dtype *>(off);
    off += dtypeLen;
    __ubuf__ Dtype *resIn0 = reinterpret_cast<__ubuf__ Dtype *>(off);
    off += dtypeLen;
    __ubuf__ Dtype *resIn1 = reinterpret_cast<__ubuf__ Dtype *>(off);
    off += dtypeLen;
    __ubuf__ Dtype *outIn0 = reinterpret_cast<__ubuf__ Dtype *>(off);
    off += dtypeLen;
    __ubuf__ Dtype *outIn1 = reinterpret_cast<__ubuf__ Dtype *>(off);
    off += dtypeLen;
    __ubuf__ Dtype *qwIn = reinterpret_cast<__ubuf__ Dtype *>(off);
    off += dtypeLen;
    __ubuf__ Dtype *kwIn = reinterpret_cast<__ubuf__ Dtype *>(off);
    off += dtypeLen;
    __ubuf__ float *qwF = reinterpret_cast<__ubuf__ float *>(off);
    off += f32Len;
    __ubuf__ float *calcH = reinterpret_cast<__ubuf__ float *>(off);
    off += f32Len;
    __ubuf__ float *calcKey = reinterpret_cast<__ubuf__ float *>(off);
    off += f32Len;
    // Scalar landing buffers: distinct UB words so V's write to one cannot race
    // S's pending read of another. Slot capacity is the 32B-aligned word.
    constexpr uint32_t scalarSlot = ROUND_UP(sizeof(float), UB_BUF_ALIGN_SIZE) / sizeof(float);
    __ubuf__ float *scalarRstdH = reinterpret_cast<__ubuf__ float *>(off);
    off += ROUND_UP(sizeof(float), UB_BUF_ALIGN_SIZE);
    __ubuf__ float *scalarRstdK = reinterpret_cast<__ubuf__ float *>(off);
    off += ROUND_UP(sizeof(float), UB_BUF_ALIGN_SIZE);
    __ubuf__ float *scalarMag = reinterpret_cast<__ubuf__ float *>(off);
    off += ROUND_UP(sizeof(float), UB_BUF_ALIGN_SIZE);
    __ubuf__ float *scalarGate = reinterpret_cast<__ubuf__ float *>(off);
    off += ROUND_UP(sizeof(float), UB_BUF_ALIGN_SIZE);
    assert(off <= UB_SIZE);

    __ubuf__ Dtype *hIn[2] = {hIn0, hIn1};
    __ubuf__ Dtype *keyIn[2] = {keyIn0, keyIn1};
    __ubuf__ Dtype *valIn[2] = {valIn0, valIn1};
    __ubuf__ Dtype *resIn[2] = {resIn0, resIn1};
    __ubuf__ Dtype *outIn[2] = {outIn0, outIn1};
    // Element envelopes for the UbView bindings (debug-side tensor checks).
    const uint32_t dtypeElems = (uint32_t)(dtypeLen / sizeof(Dtype));
    const uint32_t f32Elems = (uint32_t)(f32Len / sizeof(float));

    PipeBarrier<PIPE_V>();

    // total work = numTokens * hcMult, strided across blocks.
    const uint32_t totalWork = numTokens * hcMult;
    const uint32_t kvStrideT = (hcMult + 1) * dim;  // kv row stride in elements
    const float invDim = (float)1.0 / dim;
    // Precompute dim^-0.5 via Sqrt on the scalar landing word (AIV has no
    // scalar sqrtf); the lane-0 pair runs under one pinned window (the CCE
    // form) instead of the Level-2 count-form mask dance per call.
    SetMask(1);
    Duplicate<float, false>(UbView(scalarRstdH, scalarSlot), 1.0f / dim, laneMask, (uint8_t)1,
                            (uint16_t)1, (uint8_t)8);
    PipeBarrier<PIPE_V>();
    Sqrt<float, false>(UbView(scalarRstdH, scalarSlot), UbView(scalarRstdH, scalarSlot), laneMask,
                       (uint8_t)1, UnaryRepeatParams(1, 1, 8, 8));
    PipeBarrier<PIPE_V>();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    // Raw UB deref: the V_S pair above orders the Sqrt result.
    const float invSqrtDim = *scalarRstdH;
    // Ack the scalar read before V rewrites scalarRstdH (Duplicate in the loop).
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);

    // Prime: ID0/ID1 -> h/key slots; ID2/ID3 -> out slots; ID4 -> qw/kw slot;
    // ID5/ID6 -> val/res slots.
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID4);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID5);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID6);

    int curr = 0;
    for (uint32_t work = block_idx; work < totalWork; work += uint32_t(block_num)) {
        const uint32_t token = work / hcMult;
        const uint32_t branch = work % hcMult;
        const uint32_t branchDimOff = branch * dim;
        const uint64_t rowOff = (uint64_t)token * hcMult * dim + branchDimOff;
        // resid: residual stream (rotated basis). On unrotated checkpoints the
        // caller may pass nullptr (host default) or alias hidden's storage; both
        // mean "inject onto hidden". nullptr aliases hidden (no extra GM load).
        __gm__ Dtype *resid = (hiddenResidual != nullptr) ? hiddenResidual : hidden;
        const uint64_t kvKeyOff = (uint64_t)token * kvStrideT + branchDimOff;
        const uint64_t kvValOff = (uint64_t)token * kvStrideT + hcMult * dim;
        const uint32_t dBytes = dim * sizeof(Dtype);

        // --- Load qw/kw (ID4) and precompute qw·kw into qwF. ---
        // Row copies: host dim % 64 == 0 makes dBytes 32B-aligned, so each row
        // copy is a single full burst.
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID4);
        DataCopy(UbView(qwIn, dtypeElems), GmView(qw + branchDimOff), dim);
        DataCopy(UbView(kwIn, dtypeElems), GmView(kw + branchDimOff), dim);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID4);

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID4);
        Cast<float, Dtype, false>(UbView(qwF, f32Elems), UbView(qwIn, dtypeElems),
                                  RoundMode::CAST_NONE, fullMask, (uint8_t)repeat,
                                  UnaryRepeatParams(1, 1, 8, dtypeRepStride));
        Cast<float, Dtype, false>(UbView(calcKey, f32Elems), UbView(kwIn, dtypeElems),
                                  RoundMode::CAST_NONE, fullMask, (uint8_t)repeat,
                                  UnaryRepeatParams(1, 1, 8, dtypeRepStride));
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(EVENT_ID4);

        Mul<float, false>(UbView(qwF, f32Elems), UbView(qwF, f32Elems), UbView(calcKey, f32Elems),
                          fullMask, (uint8_t)repeat, BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();

        // --- Load h/key (ID0+curr) and val/res (ID5+curr). ---
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);
        DataCopy(UbView(hIn[curr], dtypeElems), GmView(hidden + rowOff), dim);
        DataCopy(UbView(keyIn[curr], dtypeElems), GmView(kv + kvKeyOff), dim);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);

        WaitFlag<HardEvent::V_MTE2>(EVENT_ID5 + curr);
        DataCopy(UbView(valIn[curr], dtypeElems), GmView(kv + kvValOff), dim);
        DataCopy(UbView(resIn[curr], dtypeElems), GmView(resid + rowOff), dim);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID5 + curr);

        // hh = Σ h², kk = Σ key².
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);
#if __NPU_ARCH__ == 3510
        // dav_c310: the square + tree-reduce head of the membase chain becomes
        // one Reg-base VF call per row (EngramSquaresVF above). The VF widens
        // each 64-lane register of the bf16 row, squares it in registers and
        // tree-reduces it into one lane; those per-register partial sums land
        // in calcH[0..repeat) / calcKey[0..repeat) (repeat * 64 == dim, host
        // contract), and the tail tree reduce below folds them the same way
        // the membase helper folded its raw row. The scalar readback and the
        // slot-release flag ordering are identical to the membase form.
        {
            const uint32_t count = dim;
            const uint16_t repeatTimes = (uint16_t)repeat;
            asc_vf_call<EngramSquaresVF<Dtype>>(hIn[curr], calcH, count, repeatTimes);
            asc_vf_call<EngramSquaresVF<Dtype>>(keyIn[curr], calcKey, count, repeatTimes);
            PipeBarrier<PIPE_V>();
            // Tail tree reduce over the VF's per-register partial sums (for
            // repeat==1 the single partial in lane 0 already is the row sum —
            // the membase helper's single masked WholeReduceSum and the VF's
            // single full-mask Reg::Reduce lower to the same vcadd); the fold
            // balance below matches the membase helper's own fold over its
            // per-repeat partials.
            if (repeat > 1) {
                ReduceSum(calcH, calcH, repeat);
                ReduceSum(calcKey, calcKey, repeat);
            }
            PipeBarrier<PIPE_V>();
        }
#else
        Cast<float, Dtype, false>(UbView(calcH, f32Elems), UbView(hIn[curr], dtypeElems),
                                  RoundMode::CAST_NONE, fullMask, (uint8_t)repeat,
                                  UnaryRepeatParams(1, 1, 8, dtypeRepStride));
        Cast<float, Dtype, false>(UbView(calcKey, f32Elems), UbView(keyIn[curr], dtypeElems),
                                  RoundMode::CAST_NONE, fullMask, (uint8_t)repeat,
                                  UnaryRepeatParams(1, 1, 8, dtypeRepStride));
        PipeBarrier<PIPE_V>();
        Mul<float, false>(UbView(calcH, f32Elems), UbView(calcH, f32Elems), UbView(calcH, f32Elems),
                          fullMask, (uint8_t)repeat, BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        Mul<float, false>(UbView(calcKey, f32Elems), UbView(calcKey, f32Elems),
                          UbView(calcKey, f32Elems), fullMask, (uint8_t)repeat,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();
        // CCE tree-reduction helper.
        ReduceSum(calcH, calcH, dim);
        ReduceSum(calcKey, calcKey, dim);
        PipeBarrier<PIPE_V>();
#endif
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        // Raw UB derefs: the V_S pair above orders the ReduceSum results.
        float hh = *calcH;
        float kk = *calcKey;
        // Ack the scalar reads before V reuses calcH/calcKey (Cast below).
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);

        // hk = Σ (h · (qw·kw) · key). Reconvert h/key from UB (overwrite the
        // reduce scalars). h/key slot curr's last V read.
#if __NPU_ARCH__ == 3510
        // dav_c310: the reconvert pair + hk chain Muls run as one Reg-base VF
        // call (EngramTripleDotVF above) over the bf16 h/key slots. The VF's
        // loads of hIn/keyIn must complete before the slot release fires, so
        // the V_MTE2 SetFlag moves after the call (the membase form could
        // release right after the Cast-in pair). The hk partials land in
        // calcH[0..repeat); the tail tree reduce folds them exactly like the
        // membase helper folds its own per-repeat partials, and the scalar
        // readback is unchanged.
        {
            const uint32_t count = dim;
            const uint16_t repeatTimes = (uint16_t)repeat;
            asc_vf_call<EngramTripleDotVF<Dtype>>(hIn[curr], keyIn[curr], qwF, calcH, count,
                                                  repeatTimes);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);  // release h/key slot curr
            // Tail tree reduce over the VF's per-register partial sums (same
            // fold balance as the membase helper; repeat==1 needs none — the
            // single partial in lane 0 already is the row sum).
            if (repeat > 1) {
                ReduceSum(calcH, calcH, repeat);
            }
            PipeBarrier<PIPE_V>();
        }
#else
        Cast<float, Dtype, false>(UbView(calcH, f32Elems), UbView(hIn[curr], dtypeElems),
                                  RoundMode::CAST_NONE, fullMask, (uint8_t)repeat,
                                  UnaryRepeatParams(1, 1, 8, dtypeRepStride));
        Cast<float, Dtype, false>(UbView(calcKey, f32Elems), UbView(keyIn[curr], dtypeElems),
                                  RoundMode::CAST_NONE, fullMask, (uint8_t)repeat,
                                  UnaryRepeatParams(1, 1, 8, dtypeRepStride));
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);  // release h/key slot curr
        Mul<float, false>(UbView(calcH, f32Elems), UbView(calcH, f32Elems), UbView(qwF, f32Elems),
                          fullMask, (uint8_t)repeat, BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();
        Mul<float, false>(UbView(calcH, f32Elems), UbView(calcH, f32Elems),
                          UbView(calcKey, f32Elems), fullMask, (uint8_t)repeat,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();
        ReduceSum(calcH, calcH, dim);
        PipeBarrier<PIPE_V>();
#endif
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        // Raw UB deref: the V_S pair above orders the ReduceSum result.
        float hk = *calcH;
        // Ack the scalar read before V reuses calcH/calcKey (Cast below).
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);

        // Convert res/value into calcH/calcKey (reused scratch — holding res/value).
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID5 + curr);
#if __NPU_ARCH__ == 3510
        // dav_c310: the reconvert pair retires — the FMA VF below widens the
        // bf16 res/value slots in registers instead. The slots stay held
        // until the VF's loads complete (the V_MTE2 release moves after the
        // FMA call below), and calcH/calcKey stay free for the next work
        // item's square VF (the S_V ack above already drained their hk reads).
#else
        Cast<float, Dtype, false>(UbView(calcH, f32Elems), UbView(resIn[curr], dtypeElems),
                                  RoundMode::CAST_NONE, fullMask, (uint8_t)repeat,
                                  UnaryRepeatParams(1, 1, 8, dtypeRepStride));
        Cast<float, Dtype, false>(UbView(calcKey, f32Elems), UbView(valIn[curr], dtypeElems),
                                  RoundMode::CAST_NONE, fullMask, (uint8_t)repeat,
                                  UnaryRepeatParams(1, 1, 8, dtypeRepStride));
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(EVENT_ID5 + curr);  // release val/res slot curr
#endif

        // --- Derive gate (scalar math). ---
        // The lane-0 chain pins the lane-0 window once per work item instead of
        // per-call count-mask dances; the full window is restored before the FMA.
        SetMask(1);
        Duplicate<float, false>(UbView(scalarRstdH, scalarSlot), hh * invDim + eps, laneMask,
                                (uint8_t)1, (uint16_t)1, (uint8_t)8);
        Duplicate<float, false>(UbView(scalarRstdK, scalarSlot), kk * invDim + eps, laneMask,
                                (uint8_t)1, (uint16_t)1, (uint8_t)8);
        PipeBarrier<PIPE_V>();
        Sqrt<float, false>(UbView(scalarRstdH, scalarSlot), UbView(scalarRstdH, scalarSlot),
                           laneMask, (uint8_t)1, UnaryRepeatParams(1, 1, 8, 8));
        Sqrt<float, false>(UbView(scalarRstdK, scalarSlot), UbView(scalarRstdK, scalarSlot),
                           laneMask, (uint8_t)1, UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        // Raw UB derefs: the V_S pair above orders the Sqrt results.
        float rstdH = 1.0f / *scalarRstdH;
        float rstdK = 1.0f / *scalarRstdK;
        float rstd = rstdH * rstdK;

        // dot = hk * rstd * DIM^-0.5; mag = sqrt(max(|dot|, 1e-6)).
        float dot = hk * rstd * invSqrtDim;
        float absDot = dot < 0.0f ? -dot : dot;
        float magSrc = absDot > 1e-6f ? absDot : 1e-6f;
        Duplicate<float, false>(UbView(scalarMag, scalarSlot), magSrc, laneMask, (uint8_t)1,
                                (uint16_t)1, (uint8_t)8);
        PipeBarrier<PIPE_V>();
        Sqrt<float, false>(UbView(scalarMag, scalarSlot), UbView(scalarMag, scalarSlot), laneMask,
                           (uint8_t)1, UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        // Raw UB deref: the V_S pair above orders the Sqrt result.
        float mag = *scalarMag;

        // copysign(mag, dot): negate mag when dot's sign bit is set.
        union {
            float f;
            int32_t i;
        } u;
        u.f = dot;
        float signedMag = (u.i & 0x80000000) ? -mag : mag;
        // gate = sigmoid(signedMag) = 1/(1+exp(-signedMag)). Reciprocal via
        // scalar divide (not vdiv/vrec).
        Duplicate<float, false>(UbView(scalarGate, scalarSlot), -signedMag, laneMask, (uint8_t)1,
                                (uint16_t)1, (uint8_t)8);
        PipeBarrier<PIPE_V>();
        Exp<float, false>(UbView(scalarGate, scalarSlot), UbView(scalarGate, scalarSlot), laneMask,
                          (uint8_t)1, UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        Adds<float, false>(UbView(scalarGate, scalarSlot), UbView(scalarGate, scalarSlot), 1.0f,
                           laneMask, (uint8_t)1, UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        // Raw UB deref: the V_S pair above orders the Exp/Adds result.
        float gate = 1.0f / *scalarGate;
        ResetMask();

        // mask: gate = mask[t] ? gate : 0
        if (mask[token] == 0) {
            gate = 0.0f;
        }

        // --- FMA + store: out = res + gate·value. ---
#if __NPU_ARCH__ == 3510
        // dav_c310: the FMA + narrow tail becomes one Reg-base VF call
        // (EngramFmaVF above). It loads the bf16 res/value slots directly
        // (the membase reconvert pair retired — the widening happens in
        // registers), computes res + gate*value as an independent Muls+Add
        // (the doc contract's no-FMA-contraction order), narrows to bf16 with
        // the CAST_RINT trait and stores the output row; the masked tail
        // lanes never reach GM (exact-burst DataCopy contract, host
        // dim%64==0). The V_MTE3 wait below guards the previous copy-out of
        // outIn[curr] from the VF stores; asc_vf_call is a synchronous
        // in-order V-pipe call, so the V_MTE3 SetFlag still orders the VF
        // stores before the copy-out.
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID2 + curr);
        {
            const uint32_t count = dim;
            const uint16_t repeatTimes = (uint16_t)repeat;
            asc_vf_call<EngramFmaVF<Dtype>>(outIn[curr], resIn[curr], valIn[curr], gate, count,
                                            repeatTimes);
        }
        // WAR release of the bf16 val/res slots for the next work item's
        // copy-in: fires once the VF's loads are done (the flag follows the
        // in-order VF, mirroring the membase form's release after the
        // reconvert pair).
        SetFlag<HardEvent::V_MTE2>(EVENT_ID5 + curr);  // release val/res slot curr
        PipeBarrier<PIPE_V>();
#else
        Muls<float, false>(UbView(calcKey, f32Elems), UbView(calcKey, f32Elems), gate, fullMask,
                           (uint8_t)repeat, UnaryRepeatParams(1, 1, 8, 8));
        PipeBarrier<PIPE_V>();
        Add<float, false>(UbView(calcH, f32Elems), UbView(calcH, f32Elems),
                          UbView(calcKey, f32Elems), fullMask, (uint8_t)repeat,
                          BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();

        WaitFlag<HardEvent::MTE3_V>(EVENT_ID2 + curr);
        // CAST_NONE and CAST_RINT denote the same round-to-nearest-even for the
        // lossy f32->f16/bf16 conversions; the per-dtype pick exists because
        // dav_c220 implements CAST_NONE only for f32->f16.
        constexpr RoundMode kRound =
            std::is_same_v<Dtype, float16_t> ? RoundMode::CAST_NONE : RoundMode::CAST_RINT;
        Cast<Dtype, float, false>(UbView(outIn[curr], dtypeElems), UbView(calcH, f32Elems), kRound,
                                  fullMask, (uint8_t)repeat,
                                  UnaryRepeatParams(1, 1, dtypeRepStride, 8));
        PipeBarrier<PIPE_V>();
#endif
        SetFlag<HardEvent::V_MTE3>(EVENT_ID2 + curr);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID2 + curr);
        DataCopy(GmView(out + rowOff), UbView(outIn[curr], dtypeElems), dim);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID2 + curr);
        curr = 1 - curr;
    }
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID6);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID4);
}

#define ENGRAM_GATE_FUNC_DEFINE(dtype)                                                            \
    extern "C" __global__ __aicore__ void engram_gate_##dtype(                                    \
        GM_ADDR hidden, GM_ADDR hiddenResidual, GM_ADDR kv, GM_ADDR qw, GM_ADDR kw, GM_ADDR mask, \
        GM_ADDR out, uint32_t numTokens, uint32_t hcMult, uint32_t dim, float eps)                \
    {                                                                                             \
        engram_gate((__gm__ dtype *)hidden, (__gm__ dtype *)hiddenResidual, (__gm__ dtype *)kv,   \
                    (__gm__ dtype *)qw, (__gm__ dtype *)kw, (__gm__ int32_t *)mask,               \
                    (__gm__ dtype *)out, numTokens, hcMult, dim, eps);                            \
    }
#else
#define ENGRAM_GATE_FUNC_DEFINE(dtype)                                                            \
    extern "C" __global__ __aicore__ void engram_gate_##dtype(                                    \
        GM_ADDR hidden, GM_ADDR hiddenResidual, GM_ADDR kv, GM_ADDR qw, GM_ADDR kw, GM_ADDR mask, \
        GM_ADDR out, uint32_t numTokens, uint32_t hcMult, uint32_t dim, float eps)                \
    {                                                                                             \
    }
#endif
