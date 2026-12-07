/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 */
#pragma once
#include "kernel_operator.h"
#include "kernel_macro.h"

#define UBA(T) __ubuf__ T *

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
template <typename Dtype>
__aicore__ __inline__ void rope_complex_and_cache(
    uint32_t nTokens, uint32_t nLocalHeads, uint32_t shape1, uint32_t ropeDim, uint32_t offset,
    uint32_t vdim, GM_ADDR input_ptr, GM_ADDR output_ptr, uint32_t outShape1, uint32_t outOffset,
    GM_ADDR freqs_ptr, GM_ADDR position, uint32_t block_size, GM_ADDR vcache, GM_ADDR slot_mapping,
    uint32_t vcacheStride, bool inverse, bool outInterleaved, uint64_t minPosition = 0,
    int coreOffset = 0, int *nextCoreOffset = nullptr, bool doRotate = false,
    float rotateScale = 1.0f)
{
    SetAtomicNone();
    // Raw mask init: the SetMask/SetVectorMask choreography below (the
    // dav_c220 vreducev2 window pins; the dav_c310 DINTLV path never touches
    // the register) writes mask values only, mode-sensitively, so pinning
    // norm mode up front prevents inheriting a residual count mode left by an
    // earlier kernel on the same core. Every other vector op is a Level-0/
    // Level-2 AscendC call that sets (and, for Level-2, restores) its own mask.
    set_mask_norm();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);

    bool need_v_cache = (block_size != 0) && (vcache != nullptr) && (slot_mapping != nullptr);
    if (need_v_cache) {
        assert(nLocalHeads == 1);
    }
    // skip rope computation for positions below minPosition when caching is not needed
    minPosition = need_v_cache ? 0 : minPosition;

    int ropeDtypeBytes = ropeDim * sizeof(Dtype);
    int vCacheBytes = vdim * sizeof(Dtype);
    int ropeFPBytes = ropeDim * sizeof(float);
    int inputBytes = need_v_cache ? vCacheBytes : ropeDtypeBytes;
    int vRemainBytes = need_v_cache ? (vCacheBytes - ropeDtypeBytes) : 0;
    int freqsBytes = ropeFPBytes;
    int outputBytes = ropeDtypeBytes;
    int output_blocks = DIV_ROUND_UP(outputBytes, BLOCK_SIZE);
    int totalRopeFPBytes = ropeFPBytes * nLocalHeads;
    int totalInputBytes = inputBytes * nLocalHeads;
    int totalVRemainBytes = vRemainBytes * nLocalHeads;
    int totalOutputBytes = outputBytes * nLocalHeads;
    int totalShape1 = shape1 * nLocalHeads;
    int totalOutShape1 = outShape1 * nLocalHeads;
    int srcStride =
        DIV_ROUND_UP((shape1 - (need_v_cache ? vdim : ropeDim)) * sizeof(Dtype), BLOCK_SIZE);
    int dstStride = DIV_ROUND_UP((outShape1 - ropeDim) * sizeof(Dtype), BLOCK_SIZE);
    int remainStride = DIV_ROUND_UP(ropeDtypeBytes, BLOCK_SIZE);
    int input_blocks = DIV_ROUND_UP(inputBytes, BLOCK_SIZE);
    int remain_blocks = DIV_ROUND_UP(vRemainBytes, BLOCK_SIZE);
    int rope_blocks = DIV_ROUND_UP(ropeFPBytes, BLOCK_SIZE);
    int half_rope_blocks = DIV_ROUND_UP(ropeFPBytes / 2, BLOCK_SIZE);
    int half = ropeDim / 2;
    constexpr int calcPad = VECTOR_MAX_BYTESIZE / sizeof(float);
    int repeat = DIV_ROUND_UP(ropeDim, calcPad);
    int totalRepeat = DIV_ROUND_UP(ropeDim * nLocalHeads, calcPad);

    // When need_v_cache and remain>0, the whole [remain | rope] head is loaded into UB
    // once and written back once after the rope step. The rope region may sit at the head
    // start (offset==0) or at the tail (offset!=0, CXA)
    bool fullHeadLoad = need_v_cache && remain_blocks > 0;

    int totalHeadFPBytes = vdim * nLocalHeads * sizeof(float);
    int rotateRepeat = DIV_ROUND_UP(vdim * nLocalHeads, calcPad);

    // Level-0 masks: fullMask equals the entry set_vector_mask(-1, -1); halfMask equals
    // the legacy SetMask(ropeDim / 2) register value around the pair-math chain (only the
    // low ropeDim/2 fp32 lanes participate). Level-0 reads mask[1] as set_vector_mask's
    // first arg and mask[0] as its second, so the elements mirror SetMask's argument
    // order bit for bit (rope_and_cache's rotMask is the same convention).
    uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
    // Per-head cast window (ropeDim <= 64): norm-mode bit form of the legacy
    // set_vector_mask(0x0, ropeDim) count window - exactly the first ropeDim
    // lanes, so sub-64 rope dims keep the count window's lane set (a fixed
    // 64-lane window would over-cover them).
    uint64_t headMask[2] = {ropeDim >= 64 ? (uint64_t)-1 : (((uint64_t)1) << ropeDim) - 1, 0x0ULL};
    uint32_t halfLen = ropeDim / 2;
    uint64_t halfMask[2] = {
        halfLen >= VECTOR_MAX_NUM_OF_FP32 ? (uint64_t)-1 : (((uint64_t)1 << (halfLen % 64)) - 1),
        halfLen == 2 * VECTOR_MAX_NUM_OF_FP32
            ? (uint64_t)-1
            : (halfLen >= VECTOR_MAX_NUM_OF_FP32 ? (((uint64_t)1 << (halfLen % 64)) - 1) : 0)};

    int maxCnt = 256;
    uint64_t off = 0;
    // The token-loop ping-pong buffers stay raw __ubuf__ pointers (a6d49217
    // form); views are pinned at each use site (UbView) so the tensor position
    // stays compile-time. Buffers consumed by the GatherMask primitives keep
    // their __ubuf__ pointers (the UbView hoist below dereferences them);
    // everything else binds a LocalTensor at that address.
    __ubuf__ Dtype *inputUb0 = reinterpret_cast<__ubuf__ Dtype *>(off);
    off += ROUND_UP(totalInputBytes, VECTOR_MAX_BYTESIZE);
    __ubuf__ Dtype *inputUb1 = reinterpret_cast<__ubuf__ Dtype *>(off);
    off += ROUND_UP(totalInputBytes, VECTOR_MAX_BYTESIZE);
    __ubuf__ float *freqs0 = reinterpret_cast<UBA(float)>(off);
    off += ROUND_UP(freqsBytes, VECTOR_MAX_BYTESIZE);
    __ubuf__ float *freqs1 = reinterpret_cast<UBA(float)>(off);
    off += ROUND_UP(freqsBytes, VECTOR_MAX_BYTESIZE);
    __ubuf__ Dtype *outUb0 = reinterpret_cast<__ubuf__ Dtype *>(off);
    off += ROUND_UP(totalInputBytes, VECTOR_MAX_BYTESIZE);
    __ubuf__ Dtype *outUb1 = reinterpret_cast<__ubuf__ Dtype *>(off);
    off += ROUND_UP(totalInputBytes, VECTOR_MAX_BYTESIZE);
    LocalTensor<Dtype> vRemainUb(TPosition::VECCALC, (uint32_t)off,
                                 totalVRemainBytes / sizeof(Dtype));
    off += need_v_cache ? ROUND_UP(totalVRemainBytes, VECTOR_MAX_BYTESIZE) : 0;

    __ubuf__ float *inOutFP32 = reinterpret_cast<UBA(float)>(off);
    LocalTensor<float> inOutUb(TPosition::VECCALC, (uint32_t)off, totalRopeFPBytes / sizeof(float));
    // u32 view of inOutFP32: the Gather source (fp32 bit patterns gathered as u32).
    LocalTensor<uint32_t> inOutU32(TPosition::VECCALC, (uint32_t)off,
                                   totalRopeFPBytes / sizeof(uint32_t));
    off += ROUND_UP(totalRopeFPBytes, VECTOR_MAX_BYTESIZE);
    __ubuf__ float *x_even = reinterpret_cast<UBA(float)>(off);
    LocalTensor<float> xEvenUb(TPosition::VECCALC, (uint32_t)off, totalRopeFPBytes / sizeof(float));
    off += ROUND_UP(totalRopeFPBytes, VECTOR_MAX_BYTESIZE);
    __ubuf__ float *x_odd = reinterpret_cast<UBA(float)>(off);
    LocalTensor<float> xOddUb(TPosition::VECCALC, (uint32_t)off, totalRopeFPBytes / sizeof(float));
    off += ROUND_UP(totalRopeFPBytes, VECTOR_MAX_BYTESIZE);
    __ubuf__ float *cos = reinterpret_cast<UBA(float)>(off);
    LocalTensor<float> cosUb(TPosition::VECCALC, (uint32_t)off, totalRopeFPBytes / sizeof(float));
    off += ROUND_UP(totalRopeFPBytes, VECTOR_MAX_BYTESIZE);
    __ubuf__ float *sin = reinterpret_cast<UBA(float)>(off);
    LocalTensor<float> sinUb(TPosition::VECCALC, (uint32_t)off, totalRopeFPBytes / sizeof(float));
    off += ROUND_UP(totalRopeFPBytes, VECTOR_MAX_BYTESIZE);
    __ubuf__ float *x_even_cos = reinterpret_cast<UBA(float)>(off);
    LocalTensor<float> xEvenCosUb(TPosition::VECCALC, (uint32_t)off,
                                  totalRopeFPBytes / sizeof(float));
    off += ROUND_UP(totalRopeFPBytes, VECTOR_MAX_BYTESIZE);
    __ubuf__ float *x_odd_sin = reinterpret_cast<UBA(float)>(off);
    LocalTensor<float> xOddSinUb(TPosition::VECCALC, (uint32_t)off,
                                 totalRopeFPBytes / sizeof(float));
    off += ROUND_UP(totalRopeFPBytes, VECTOR_MAX_BYTESIZE);
    __ubuf__ float *x_even_sin = reinterpret_cast<UBA(float)>(off);
    LocalTensor<float> xEvenSinUb(TPosition::VECCALC, (uint32_t)off,
                                  totalRopeFPBytes / sizeof(float));
    off += ROUND_UP(totalRopeFPBytes, VECTOR_MAX_BYTESIZE);
    uint64_t interleavedAddr = off;  // x_odd_cos aliases the interleave staging below
    __ubuf__ float *x_odd_cos = reinterpret_cast<UBA(float)>(off);
    LocalTensor<float> xOddCosUb(TPosition::VECCALC, (uint32_t)off,
                                 totalRopeFPBytes / sizeof(float));
    off += ROUND_UP(totalRopeFPBytes, VECTOR_MAX_BYTESIZE);
    LocalTensor<uint64_t> positionUb(TPosition::VECCALC, (uint32_t)off, maxCnt);
    off += ROUND_UP((maxCnt) * sizeof(uint64_t), VECTOR_MAX_BYTESIZE);
    LocalTensor<uint32_t> slotMappingUb(TPosition::VECCALC, (uint32_t)off, maxCnt);
    off += need_v_cache ? ROUND_UP((maxCnt) * sizeof(uint32_t), VECTOR_MAX_BYTESIZE) : 0;
    LocalTensor<float> rotateFp32Ub(TPosition::VECCALC, (uint32_t)off,
                                    totalHeadFPBytes / sizeof(float));
    off += (doRotate && fullHeadLoad) ? ROUND_UP(totalHeadFPBytes, VECTOR_MAX_BYTESIZE) : 0;
    // GatherMask pattern-form src0 (freqs / inOutFP32) invariant: keep the whole
    // layout below the guard line (UB_GATHERMASK_GUARD, kernel_macro.h).
    assert(off <= UB_SIZE - UB_GATHERMASK_GUARD);

    // Token-loop ping-pong arrays as raw pointers; the element counts feed the
    // use-site UbView bindings.
    __ubuf__ Dtype *inputUb[2] = {inputUb0, inputUb1};
    __ubuf__ Dtype *outUb[2] = {outUb0, outUb1};
    __ubuf__ float *freqs[2] = {freqs0, freqs1};
    const uint32_t headElems = (uint32_t)(totalInputBytes / sizeof(Dtype));
    const uint32_t freqsElems = (uint32_t)(freqsBytes / sizeof(float));

    // GatherMask u32 views over the raw fp32 buffers; cos/sin/x_even/x_odd
    // are bound once here, the freqs pair is re-bound per token (see the
    // in-loop gathers).
    LocalTensor<uint32_t> cosU32 = UbView((__ubuf__ uint32_t *)cos, repeat * 64);
    LocalTensor<uint32_t> sinU32 = UbView((__ubuf__ uint32_t *)sin, repeat * 64);
    LocalTensor<uint32_t> xEvenU32 = UbView((__ubuf__ uint32_t *)x_even, totalRepeat * 64);
    LocalTensor<uint32_t> xOddU32 = UbView((__ubuf__ uint32_t *)x_odd, totalRepeat * 64);
    LocalTensor<uint32_t> inOutU32View = UbView((__ubuf__ uint32_t *)inOutFP32, totalRepeat * 64);
    __ubuf__ uint32_t *freqsU32[2] = {(__ubuf__ uint32_t *)freqs[0], (__ubuf__ uint32_t *)freqs[1]};

    // ropeDim == 64 aligns the flat table rows with heads, so one multi-repeat vgather
    // plus one vconv interleaves the whole token, replacing the per-head
    // [vgather + vconv + barriers] chain that dominates outInterleaved prefill time.
    // Shapes that fail the conditions keep the per-head chain.
    uint64_t flatTableBytes =
        ROUND_UP(ropeDim * nLocalHeads * sizeof(uint32_t), VECTOR_MAX_BYTESIZE);
    bool flatGather = outInterleaved && ropeDim == calcPad && totalRepeat <= 255 &&
                      off + flatTableBytes <= UB_SIZE;
    // Flat table: absolute per-slot offsets. Non-flat: per-head relative offsets.
    LocalTensor<uint32_t> vgatherIndicesUb(TPosition::VECCALC, (uint32_t)off,
                                           flatGather ? ropeDim * nLocalHeads : ropeDim);
    // i32 view: the flat-table row fill adds the head base with int32 scalar adds.
    LocalTensor<int32_t> vgatherIndicesI32Ub(TPosition::VECCALC, (uint32_t)off,
                                             flatGather ? ropeDim * nLocalHeads : ropeDim);
    off += outInterleaved ? (flatGather ? flatTableBytes
                                        : ROUND_UP(ropeDim * sizeof(uint32_t), VECTOR_MAX_BYTESIZE))
                          : 0;
    // GatherMask pattern-form src0 (freqs / inOutFP32) invariant: keep the whole
    // layout below the guard line (UB_GATHERMASK_GUARD, kernel_macro.h).
    assert(off <= UB_SIZE - UB_GATHERMASK_GUARD);

    // Interleave staging aliases x_odd_cos (dead by the conversion point), so the flat
    // path costs no UB beyond the table. u32 view: fp32 bit patterns for Gather.
    LocalTensor<float> interleavedUb = xOddCosUb;
    LocalTensor<uint32_t> interleavedU32(TPosition::VECCALC, (uint32_t)interleavedAddr,
                                         totalRopeFPBytes / sizeof(uint32_t));

    // GM bases: raw __gm__ pointers; views are pinned at each use site (GmView).
    // Null GM formals are bound as-is (dequant precedent): the pointers are only
    // dereferenced behind the matching need_v_cache / output_ptr guards below.
    __gm__ Dtype *inputGm = reinterpret_cast<__gm__ Dtype *>(input_ptr);
    __gm__ Dtype *outputGm = reinterpret_cast<__gm__ Dtype *>(output_ptr);
    __gm__ float *freqsGm = reinterpret_cast<__gm__ float *>(freqs_ptr);
    __gm__ uint64_t *positionGm = reinterpret_cast<__gm__ uint64_t *>(position);
    __gm__ Dtype *vcacheGm = reinterpret_cast<__gm__ Dtype *>(vcache);
    __gm__ uint32_t *slotMappingGm = reinterpret_cast<__gm__ uint32_t *>(slot_mapping);

    int taskNum = nTokens;
    if (nextCoreOffset) {
        *nextCoreOffset = (int)((coreOffset + taskNum) % block_num);
    }

    // Fill the vgather index table: byte offsets that interleave the half-split
    // [real|imag] rope result into [r0,i0,r1,i1,...]. Flat rows are head-aligned
    // (row h = row 0 + h*ropeDim*4), so the scalar unit writes only row 0 and one
    // vadds per head adds the base on the vector unit, keeping per-launch scalar
    // cost O(nLocalHeads).
    if (outInterleaved) {
        SetFlag<HardEvent::V_S>(EVENT_ID4);
        WaitFlag<HardEvent::V_S>(EVENT_ID4);
        if (flatGather) {
            for (int k = 0; k < half; k++) {
                vgatherIndicesUb.SetValue(2 * k, (uint32_t)(k * sizeof(float)));
                vgatherIndicesUb.SetValue(2 * k + 1, (uint32_t)((half + k) * sizeof(float)));
            }
            SetFlag<HardEvent::S_V>(EVENT_ID4);
            WaitFlag<HardEvent::S_V>(EVENT_ID4);
            for (uint32_t h = 1; h < nLocalHeads; h++) {
                // Level-0 under the entry-pinned full mask (set_mask_norm +
                // set_vector_mask(-1, -1) above; the SetValue fills in between
                // are scalar stores that leave the register alone): the count
                // form's ropeDim = 64 int32 elements (flatGather implies
                // ropeDim == calcPad) is exactly one full repeat, so one
                // full-mask repeat covers the identical lanes.
                Adds<int32_t, false>(vgatherIndicesI32Ub[h * ropeDim], vgatherIndicesI32Ub,
                                     int32_t(h * ropeDim * sizeof(float)), fullMask, (uint8_t)1,
                                     UnaryRepeatParams(1, 1, 8, 8));
            }
            PipeBarrier<PIPE_V>();
        } else {
            // Relative per-head offsets; each per-head vgather below adds its head
            // base address.
            for (int k = 0; k < half; k++) {
                vgatherIndicesUb.SetValue(2 * k, (uint32_t)(k * sizeof(float)));
                vgatherIndicesUb.SetValue(2 * k + 1, (uint32_t)((half + k) * sizeof(float)));
            }
            SetFlag<HardEvent::S_V>(EVENT_ID4);
            WaitFlag<HardEvent::S_V>(EVENT_ID4);
        }
    }

    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    int curr = 0;
    int baseTokenIdx = -1;
    uint32_t blockNum = (uint32_t)block_num;
    int first = (int)((block_idx + block_num - coreOffset) % block_num);
    for (uint32_t index = (uint32_t)first; index < (uint32_t)taskNum; index += blockNum) {
        int token_idx = index;
        if (baseTokenIdx == -1 || token_idx >= baseTokenIdx + maxCnt) {
            int remain = maxCnt;
            if (token_idx + maxCnt > nTokens) {
                remain = nTokens - token_idx;
            }
            SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
            uint32_t posBytes = (uint32_t)(remain * sizeof(uint64_t));
            CopyGmToUbufAligned(positionUb, GmView(positionGm + token_idx), posBytes);
            if (need_v_cache) {
                uint32_t slotBytes = (uint32_t)(remain * sizeof(uint32_t));
                CopyGmToUbufAligned(slotMappingUb, GmView(slotMappingGm + token_idx), slotBytes);
            }
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            baseTokenIdx = token_idx;
        }
        // Raw UB deref: GetValue's __inout_pipe__(S) adds implicit per-read pipe
        // handling; the MTE2_S pair above orders the position/slot loads.
        uint64_t pos_per_row = *(reinterpret_cast<__ubuf__ uint64_t *>(positionUb.GetPhyAddr()) +
                                 (uint32_t)(token_idx - baseTokenIdx));
        if (pos_per_row < minPosition) {  // skip rope computation for positions below minPosition
            continue;
        }

        // rope source/output point at the rope region within the head.
        __ubuf__ Dtype *ropeIn = fullHeadLoad ? inputUb[curr] + offset : inputUb[curr];
        __ubuf__ Dtype *ropeOut = fullHeadLoad ? outUb[curr] + offset : outUb[curr];
        __gm__ Dtype *inputView =
            inputGm + (uint64_t)token_idx * totalShape1 + (fullHeadLoad ? 0 : offset);
        __gm__ Dtype *outputView = outputGm + (uint64_t)token_idx * totalOutShape1 + outOffset;
        __gm__ float *freqsView = freqsGm + pos_per_row * ropeDim;

        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);
        // input GM -> UB (nBurst = nLocalHeads, per-head srcGap = srcStride)
        DataCopy(
            UbView(inputUb[curr], headElems), GmView(inputView),
            DataCopyParams((uint16_t)nLocalHeads, (uint16_t)input_blocks, (uint16_t)srcStride, 0));
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);

        WaitFlag<HardEvent::V_MTE2>(EVENT_ID2 + curr);
        // freqs GM -> UB
        CopyGmToUbufAligned(UbView(freqs[curr], freqsElems), GmView(freqsView), freqsBytes);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID2 + curr);

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0 + curr);
        // Upcast to fp32: both dtype branches are no-rounding upcasts, so one
        // CAST_NONE covers both. Level-0 keeps the multi-head repeat strides
        // (rope-region dst pitch vs input row pitch); isSetMask=false reads the
        // full ambient mask (entry pin on the first token, the pair-math
        // restore / full-mask sets on later ones - no vector op between the
        // loop top and here re-programs the register). fp32 input is already
        // the calc dtype: a per-head 2D copy stages it instead (Cast would emit
        // nothing for the same-type pair and leave inOutUb stale).
        if constexpr (std::is_same_v<Dtype, float>) {
            DataCopy(inOutUb, UbView(ropeIn, headElems),
                     DataCopyParams((uint16_t)nLocalHeads, (uint16_t)rope_blocks,
                                    (uint16_t)(input_blocks - rope_blocks), 0));
        } else {
            Cast<float, Dtype, false>(
                inOutUb, UbView(ropeIn, headElems), RoundMode::CAST_NONE, fullMask,
                (uint8_t)nLocalHeads,
                UnaryRepeatParams{1, 1, (uint8_t)rope_blocks, (uint8_t)input_blocks});
        }
        // stash remain (rope-after when offset!=0, rope-before when offset==0) for writeback.
        if (fullHeadLoad) {
            if (offset == 0) {
                DataCopy(vRemainUb, UbView(inputUb[curr], headElems)[ropeDim],
                         DataCopyParams((uint16_t)nLocalHeads, (uint16_t)remain_blocks,
                                        (uint16_t)remainStride, 0));
            } else {
                DataCopy(vRemainUb, UbView(inputUb[curr], headElems),
                         DataCopyParams((uint16_t)nLocalHeads, (uint16_t)remain_blocks,
                                        (uint16_t)remainStride, 0));
            }
        }
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0 + curr);
        PipeBarrier<PIPE_V>();

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID2 + curr);
        // [cos(k/(theta^(2t/dim))] / [sin(k/(theta^(2t/dim))] / [x0, x2, x4, ...] /
        // [x1, x3, x5, ...]: pattern 1 (0x5555) takes the even lanes, pattern 2
        // (0xaaaa) the odd lanes - the legacy de-interleave; geometry stays in
        // 32B block units, 8 blocks per repeat (256B window per register). c220
        // keeps the caller's register state (the bare vreducev2 reads the pinned
        // SetMask(ropeDim) window and never touches the register); the c310
        // squeeze rewrites the register with the pattern bitmap and the helper
        // restores the full mask. Both write the dense
        // prefix; consumers read only the first ropeDim/2 (arch rationale in
        // kernel_macro.h: KmGatherMask / KmGatherMaskDintlv).
#if defined(__DAV_C220_VEC__)
        // vreducev2 reads the ambient register as its window: pin it per token.
        SetMask(ropeDim);
        KmGatherMask(cosU32, UbView(freqsU32[curr], repeat * 64), (uint8_t)1,
                     GatherMaskParams(1, (uint16_t)repeat, 8, 0));
        KmGatherMask(sinU32, UbView(freqsU32[curr], repeat * 64), (uint8_t)2,
                     GatherMaskParams(1, (uint16_t)repeat, 8, 0));
        SetFlag<HardEvent::V_MTE2>(EVENT_ID2 + curr);

        KmGatherMask(xEvenU32, inOutU32View, (uint8_t)1,
                     GatherMaskParams(1, (uint16_t)totalRepeat, 8, 0));
        KmGatherMask(xOddU32, inOutU32View, (uint8_t)2,
                     GatherMaskParams(1, (uint16_t)totalRepeat, 8, 0));
#else  // __DAV_C310_VEC__
        KmGatherMaskDintlv<true, true>((__ubuf__ uint32_t *)cos, (__ubuf__ uint32_t *)sin,
                                       (__ubuf__ uint32_t *)freqs[curr], (uint16_t)repeat);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID2 + curr);

        KmGatherMaskDintlv<true, true>((__ubuf__ uint32_t *)x_even, (__ubuf__ uint32_t *)x_odd,
                                       (__ubuf__ uint32_t *)inOutFP32, (uint16_t)totalRepeat);
#endif
        PipeBarrier<PIPE_V>();
        // The pair-math chain below runs entirely isSetMask=false: the half
        // window is pinned once here per token instead of every call
        // re-emitting set_vector_mask(halfMask[1], halfMask[0]) (the value its
        // halfMask argument still documents). SetMask(ropeDim) above stays
        // because it clears the (0, mask) count-mode residue the GatherMask
        // impl leaves behind (its trailing SetMaskNorm already restored norm
        // mode); the pin overwrites the register value after it.
        // set_vector_mask takes (high, low) while the Level-0 mask array is
        // {low, high}, so the two arguments swap. The set_vector_mask(-1, -1)
        // after the chain restores the full window for the doRotate Muls.
        set_vector_mask(halfMask[1], halfMask[0]);

        // The half-rotation lane window (SetMask(ropeDim/2) value) folds into
        // the Level-0 mask params; the cos/sin repeat-broadcast (src1RepStride=0)
        // and the row-pitch strides are not expressible with Level-2 canonical
        // strides.
        // x[0::2] * cos
        Mul<float, false>(
            xEvenCosUb, xEvenUb, cosUb, halfMask, (uint8_t)nLocalHeads,
            BinaryRepeatParams{1, 1, 1, (uint8_t)half_rope_blocks, (uint8_t)half_rope_blocks, 0});
        // x[1::2] * sin
        Mul<float, false>(
            xOddSinUb, xOddUb, sinUb, halfMask, (uint8_t)nLocalHeads,
            BinaryRepeatParams{1, 1, 1, (uint8_t)half_rope_blocks, (uint8_t)half_rope_blocks, 0});
        // x[0::2] * sin
        Mul<float, false>(
            xEvenSinUb, xEvenUb, sinUb, halfMask, (uint8_t)nLocalHeads,
            BinaryRepeatParams{1, 1, 1, (uint8_t)half_rope_blocks, (uint8_t)half_rope_blocks, 0});
        // x[1::2] * cos
        Mul<float, false>(
            xOddCosUb, xOddUb, cosUb, halfMask, (uint8_t)nLocalHeads,
            BinaryRepeatParams{1, 1, 1, (uint8_t)half_rope_blocks, (uint8_t)half_rope_blocks, 0});
        PipeBarrier<PIPE_V>();

        if (inverse) {
            // real : x[0::2] * cos + x[1::2] * sin  (rotates by -theta)
            Add<float, false>(
                inOutUb, xEvenCosUb, xOddSinUb, halfMask, (uint8_t)nLocalHeads,
                BinaryRepeatParams{1, 1, 1, (uint8_t)rope_blocks, (uint8_t)half_rope_blocks,
                                   (uint8_t)half_rope_blocks});
            // img : -x[0::2] * sin + x[1::2] * cos
            Sub<float, false>(
                inOutUb[ropeDim / 2], xOddCosUb, xEvenSinUb, halfMask, (uint8_t)nLocalHeads,
                BinaryRepeatParams{1, 1, 1, (uint8_t)rope_blocks, (uint8_t)half_rope_blocks,
                                   (uint8_t)half_rope_blocks});
        } else {
            // real : x[0::2] * cos - x[1::2] * sin
            Sub<float, false>(
                inOutUb, xEvenCosUb, xOddSinUb, halfMask, (uint8_t)nLocalHeads,
                BinaryRepeatParams{1, 1, 1, (uint8_t)rope_blocks, (uint8_t)half_rope_blocks,
                                   (uint8_t)half_rope_blocks});
            // img : x[0::2] * sin + x[1::2] * cos
            Add<float, false>(
                inOutUb[ropeDim / 2], xEvenSinUb, xOddCosUb, halfMask, (uint8_t)nLocalHeads,
                BinaryRepeatParams{1, 1, 1, (uint8_t)rope_blocks, (uint8_t)half_rope_blocks,
                                   (uint8_t)half_rope_blocks});
        }
        PipeBarrier<PIPE_V>();
        set_vector_mask((uint64_t)-1, (uint64_t)-1);

        // standalone rotate_activation: scale the rope-region FP32 in place by 1/sqrt(stepDim).
        // The nope region is scaled by the caller via muls. Cache path scales the whole head
        // below (fullHeadLoad), so guard with !need_v_cache to avoid double-scaling.
        if (doRotate && !need_v_cache) {
            // Level-0 Muls, repeat envelope: reads the full ambient mask left
            // by the set_vector_mask(-1, -1) after the half-window pair-math.
            Muls<float, false>(inOutUb, inOutUb, rotateScale, fullMask, (uint8_t)totalRepeat,
                               UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();
        }

        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0 + curr);
        // out FP32 -> Dtype: the flat path converts the whole token at once
        // (heads stay contiguous, so the strides match the non-interleaved
        // path); non-flat keeps the per-head loop; the non-interleaved path
        // converts all heads at once.
        if (outInterleaved) {
            if (flatGather) {
                // Level-0 Gather under the full mask; the absolute source base is
                // carried by inOutU32 (srcBaseOffset = 0 - the impl adds the
                // tensor base to the table entries). The Casts below run
                // isSetMask=false: the register still holds the full window the
                // pair-math restore left (the Gather's own full-mask set keeps
                // it live), which the doRotate Muls also read.
                Gather(interleavedU32, inOutU32, vgatherIndicesUb, 0, fullMask,
                       (uint8_t)totalRepeat, 8);
                PipeBarrier<PIPE_V>();
                if constexpr (std::is_same_v<Dtype, float16_t>) {
                    Cast<Dtype, float, false>(
                        UbView(ropeOut, headElems), interleavedUb, RoundMode::CAST_NONE, fullMask,
                        (uint8_t)totalRepeat,
                        UnaryRepeatParams{1, 1, (uint8_t)input_blocks, (uint8_t)rope_blocks});
                } else if constexpr (std::is_same_v<Dtype, bfloat16_t>) {
                    Cast<Dtype, float, false>(
                        UbView(ropeOut, headElems), interleavedUb, RoundMode::CAST_RINT, fullMask,
                        (uint8_t)totalRepeat,
                        UnaryRepeatParams{1, 1, (uint8_t)input_blocks, (uint8_t)rope_blocks});
                } else if constexpr (std::is_same_v<Dtype, float>) {
                    // fp32 writeback is a pitch-mapped copy (the interleaved
                    // staging is contiguous per head; ropeOut's heads sit
                    // input_blocks apart, mirroring the Cast dst pitch above).
                    DataCopy(UbView(ropeOut, headElems), interleavedUb,
                             DataCopyParams((uint16_t)nLocalHeads, (uint16_t)rope_blocks, 0,
                                            (uint16_t)(input_blocks - rope_blocks)));
                }
            } else {
                // Per-head gather + cast under one explicit lane window: the
                // legacy count-mode window (set_mask_count +
                // set_vector_mask(0x0, ropeDim)) becomes a norm-mode bit mask
                // of exactly the first ropeDim lanes (ropeDim <= 64)
                // programmed once outside the head loop; the Casts read it
                // with isSetMask=false instead of paying the count dance per
                // call. set_vector_mask takes (high, low): high=0, low=window.
                assert(ropeDim <= 64);
                set_vector_mask(0x0ULL, headMask[0]);
                for (uint32_t h = 0; h < nLocalHeads; h++) {
                    Gather(interleavedU32, inOutU32[h * ropeDim], vgatherIndicesUb, 0,
                           (uint64_t)ropeDim, 1, 0);
                    PipeBarrier<PIPE_V>();
                    if constexpr (std::is_same_v<Dtype, float16_t>) {
                        Cast<Dtype, float, false>(
                            UbView(ropeOut, headElems)[h * ropeDim], interleavedUb,
                            RoundMode::CAST_NONE, headMask, (uint8_t)1,
                            UnaryRepeatParams(1, 1, (uint8_t)input_blocks, (uint8_t)rope_blocks));
                    } else if constexpr (std::is_same_v<Dtype, bfloat16_t>) {
                        Cast<Dtype, float, false>(
                            UbView(ropeOut, headElems)[h * ropeDim], interleavedUb,
                            RoundMode::CAST_RINT, headMask, (uint8_t)1,
                            UnaryRepeatParams(1, 1, (uint8_t)input_blocks, (uint8_t)rope_blocks));
                    } else if constexpr (std::is_same_v<Dtype, float>) {
                        // fp32 writeback: the staging copy, rounded up to a
                        // whole 32B block (both sides are 256B-padded UB
                        // segments, so the rounded tail stays in bounds).
                        DataCopy(UbView(ropeOut, headElems)[h * ropeDim], interleavedUb,
                                 DataCopyParams(
                                     1, (uint16_t)DIV_ROUND_UP(ropeDim * sizeof(float), BLOCK_SIZE),
                                     0, 0));
                    }
                    PipeBarrier<PIPE_V>();
                }
                set_vector_mask((uint64_t)-1, (uint64_t)-1);
            }
        } else {
            // Same writeback Casts with the full ambient mask the pair-math
            // restore left (the doRotate Muls above read and keep it).
            if constexpr (std::is_same_v<Dtype, float16_t>) {
                Cast<Dtype, float, false>(
                    UbView(ropeOut, headElems), inOutUb, RoundMode::CAST_NONE, fullMask,
                    (uint8_t)nLocalHeads,
                    UnaryRepeatParams{1, 1, (uint8_t)input_blocks, (uint8_t)rope_blocks});
            } else if constexpr (std::is_same_v<Dtype, bfloat16_t>) {
                Cast<Dtype, float, false>(
                    UbView(ropeOut, headElems), inOutUb, RoundMode::CAST_RINT, fullMask,
                    (uint8_t)nLocalHeads,
                    UnaryRepeatParams{1, 1, (uint8_t)input_blocks, (uint8_t)rope_blocks});
            } else if constexpr (std::is_same_v<Dtype, float>) {
                // fp32 writeback: per-head copy from the contiguous pair-math
                // result into the input-pitched ropeOut rows.
                DataCopy(UbView(ropeOut, headElems), inOutUb,
                         DataCopyParams((uint16_t)nLocalHeads, (uint16_t)rope_blocks, 0,
                                        (uint16_t)(input_blocks - rope_blocks)));
            }
        }
        if (fullHeadLoad) {
            if (offset == 0) {
                DataCopy(UbView(outUb[curr], headElems)[ropeDim], vRemainUb,
                         DataCopyParams((uint16_t)nLocalHeads, (uint16_t)remain_blocks, 0,
                                        (uint16_t)remainStride));
            } else {
                DataCopy(UbView(outUb[curr], headElems), vRemainUb,
                         DataCopyParams((uint16_t)nLocalHeads, (uint16_t)remain_blocks, 0,
                                        (uint16_t)remainStride));
            }
        }
        PipeBarrier<PIPE_V>();

        // cache-path rotate: scale the whole head by 1/sqrt(vdim) after rope, before the cache
        // write. fullHeadLoad => cache path (nLocalHeads==1), so rotateRepeat <= VECTOR_MAX_REPEAT.
        if (doRotate && fullHeadLoad) {
            if constexpr (std::is_same_v<Dtype, float>) {
                // fp32 is already the calc dtype: scale the whole head in place
                // (the upcast/downcast pair below emits nothing for the
                // same-type Casts, so the round trip would drop the scale).
                Muls<float, false>(UbView(outUb[curr], headElems), UbView(outUb[curr], headElems),
                                   rotateScale, fullMask, (uint8_t)rotateRepeat,
                                   UnaryRepeatParams(1, 1, 8, 8));
            } else {
                // Upcast: both dtypes are no-rounding == one CAST_NONE; Level-0
                // with the repeat envelope (canonical strides, repeat * 64 lanes)
                // reads the full ambient mask (every writeback path above leaves
                // the full window: the flat Gather's full-mask set, the per-head
                // loop's restore, or the pair-math reset).
                Cast<float, Dtype, false>(rotateFp32Ub, UbView(outUb[curr], headElems),
                                          RoundMode::CAST_NONE, fullMask, (uint8_t)rotateRepeat,
                                          UnaryRepeatParams(1, 1, 8, 4));
                PipeBarrier<PIPE_V>();
                Muls<float, false>(rotateFp32Ub, rotateFp32Ub, rotateScale, fullMask,
                                   (uint8_t)rotateRepeat, UnaryRepeatParams(1, 1, 8, 8));
                PipeBarrier<PIPE_V>();
                // Downcast: fp32->fp16 CAST_NONE, fp32->bf16 CAST_RINT - the same
                // round-to-nearest-even; the split exists because dav_c220
                // implements CAST_NONE only for the f32->fp16 pair.
                if constexpr (std::is_same_v<Dtype, bfloat16_t>) {
                    Cast<Dtype, float, false>(UbView(outUb[curr], headElems), rotateFp32Ub,
                                              RoundMode::CAST_RINT, fullMask, (uint8_t)rotateRepeat,
                                              UnaryRepeatParams(1, 1, 4, 8));
                } else if constexpr (std::is_same_v<Dtype, float16_t>) {
                    Cast<Dtype, float, false>(UbView(outUb[curr], headElems), rotateFp32Ub,
                                              RoundMode::CAST_NONE, fullMask, (uint8_t)rotateRepeat,
                                              UnaryRepeatParams(1, 1, 4, 8));
                }
            }
            PipeBarrier<PIPE_V>();
        }

        SetFlag<HardEvent::V_MTE3>(EVENT_ID0 + curr);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0 + curr);
        // out UB -> GM. Cache path writes the whole head to vcache (plus the separate
        // output when given); the non-cache path writes the separate output. The input
        // is never written back.
        if (need_v_cache) {
            // Raw UB deref: GetValue's __inout_pipe__(S) adds implicit per-read
            // pipe handling; the MTE2_S pair above orders the slot-mapping
            // window load.
            uint32_t slot_idx =
                *(reinterpret_cast<__ubuf__ uint32_t *>(slotMappingUb.GetPhyAddr()) +
                  (uint32_t)(token_idx - baseTokenIdx));
            // vllm fills dummy slots (execute_dummy_batch / uniform-decode) with -1 = "skip KV
            // write" sentinel. 0xFFFFFFFF would OOB the pointer arithmetic (vector-core 507035),
            // so skip the paged write; the event/curr pingpong still advances. No-op on real path.
            if (slot_idx != 0xFFFFFFFF) {
                // flat slot = block * block_size + offsetInBlock; vcacheStride is the dim-0 pitch
                __gm__ Dtype *vcacheView = vcacheGm +
                                           (uint64_t)(slot_idx / block_size) *
                                               MAX(vcacheStride, block_size * nLocalHeads * vdim) +
                                           (uint64_t)(slot_idx % block_size) * nLocalHeads * vdim;
                CopyUbufToGmAligned(GmView(vcacheView), UbView(outUb[curr], headElems),
                                    vCacheBytes);
            }
            if (output_ptr != nullptr) {
                DataCopy(GmView(outputView), UbView(ropeOut, headElems),
                         DataCopyParams((uint16_t)nLocalHeads, (uint16_t)output_blocks, 0,
                                        (uint16_t)dstStride));
            }
        } else {
            DataCopy(GmView(outputView), UbView(outUb[curr], headElems),
                     DataCopyParams((uint16_t)nLocalHeads, (uint16_t)input_blocks, 0,
                                    (uint16_t)dstStride));
        }
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0 + curr);
        curr = 1 - curr;
    }

    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);

    set_mask_norm();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);
    PipeBarrier<PIPE_ALL>();
}

#define ROPE_COMPLEX_CACHE_FUNC_DEFINE(dtype)                                                      \
    extern "C" __global__ __aicore__ void rope_complex_and_cache_##dtype(                          \
        uint32_t nTokens, uint32_t nLocalHeads, uint32_t shape1, uint32_t ropeDim,                 \
        uint32_t offset, uint32_t vdim, GM_ADDR input_ptr, GM_ADDR output_ptr, uint32_t outShape1, \
        uint32_t outOffset, GM_ADDR freqs_ptr, GM_ADDR position, uint32_t block_size,              \
        GM_ADDR vcache, GM_ADDR slot_mapping, uint32_t vcacheStride, uint32_t inverse,             \
        uint32_t outInterleaved, uint64_t minPosition, uint32_t doRotate, float rotateScale)       \
    {                                                                                              \
        rope_complex_and_cache<dtype>(nTokens, nLocalHeads, shape1, ropeDim, offset, vdim,         \
                                      input_ptr, output_ptr, outShape1, outOffset, freqs_ptr,      \
                                      position, block_size, vcache, slot_mapping, vcacheStride,    \
                                      inverse != 0, outInterleaved != 0, minPosition, 0, nullptr,  \
                                      doRotate != 0, rotateScale);                                 \
    }
#else
#define ROPE_COMPLEX_CACHE_FUNC_DEFINE(dtype)                                                      \
    extern "C" __global__ __aicore__ void rope_complex_and_cache_##dtype(                          \
        uint32_t nTokens, uint32_t nLocalHeads, uint32_t shape1, uint32_t ropeDim,                 \
        uint32_t offset, uint32_t vdim, GM_ADDR input_ptr, GM_ADDR output_ptr, uint32_t outShape1, \
        uint32_t outOffset, GM_ADDR freqs_ptr, GM_ADDR position, uint32_t block_size,              \
        GM_ADDR vcache, GM_ADDR slot_mapping, uint32_t vcacheStride, uint32_t inverse,             \
        uint32_t outInterleaved, uint64_t minPosition, uint32_t doRotate, float rotateScale)       \
    {                                                                                              \
    }
#endif
