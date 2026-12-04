/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 */
#pragma once
#include "mla_cache_c8.h"
#include "norm.h"

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
// Capacity envelope (kernel_param.h MLA_PREPARE_C8_MAX_LATENT_DIM /
// MLA_C8_MAX_ROPE_DIM): the corner of the envelope must fit the ping-pong
// layout below, or the host guard would admit a shape the device rejects
// (the layout grows monotonically in both dims, so the corner bounds the
// whole rectangle). The expression mirrors the off accumulation in
// mla_prepare_c8 exactly — 2 x (inputs/normalized/packed/trig), the x row
// (the max of the fp32 norm calc row and the RoPE row), the tmp/weight/bias
// fp32 rows, the 8 RoPE de-interleave windows, the amax/factor repeats and
// the groupSize half staging row — against UB_SIZE - UB_GATHERMASK_GUARD
// (top-of-UB headroom, kernel_macro.h). Evaluated per arch (the C220 192KB
// UB is the binding side; the entry is BF16-only, so sizeof(bfloat16_t) is
// the dtype size).
static_assert(
    2 * (ROUND_UP((MLA_PREPARE_C8_MAX_LATENT_DIM + MLA_C8_MAX_ROPE_DIM) * sizeof(bfloat16_t),
                  VECTOR_REPEAT_BYTESIZE) +
         ROUND_UP(MLA_PREPARE_C8_MAX_LATENT_DIM * sizeof(bfloat16_t), VECTOR_REPEAT_BYTESIZE) +
         ROUND_UP(MLA_PREPARE_C8_MAX_LATENT_DIM + MLA_C8_MAX_ROPE_DIM * sizeof(bfloat16_t) +
                      MLA_PREPARE_C8_MAX_LATENT_DIM / 128 * sizeof(float),
                  VECTOR_REPEAT_BYTESIZE) +
         ROUND_UP(MLA_C8_MAX_ROPE_DIM * sizeof(float), VECTOR_REPEAT_BYTESIZE)) +
            MAX(MLA_PREPARE_C8_MAX_LATENT_DIM * sizeof(float),
                ROUND_UP(MLA_C8_MAX_ROPE_DIM * sizeof(float), VECTOR_REPEAT_BYTESIZE)) +
            3 * MLA_PREPARE_C8_MAX_LATENT_DIM * sizeof(float) +
            8 * ROUND_UP(MLA_C8_MAX_ROPE_DIM * sizeof(float), VECTOR_REPEAT_BYTESIZE) +
            2 * VECTOR_REPEAT_BYTESIZE + 128 * sizeof(float16_t) <=
        UB_SIZE - UB_GATHERMASK_GUARD,
    "MLA_PREPARE_C8_MAX_LATENT_DIM / MLA_C8_MAX_ROPE_DIM must fit the mla_prepare_c8 UB layout");
template <typename Dtype>
__aicore__ inline void mla_prepare_c8(GM_ADDR attnQkvc, GM_ADDR qNorm, GM_ADDR qNormBias,
                                      GM_ADDR attnNormQc, GM_ADDR kvNorm, GM_ADDR kvNormBias,
                                      GM_ADDR attnNormKvc, GM_ADDR freqs, GM_ADDR position,
                                      GM_ADDR cache, GM_ADDR peCache, GM_ADDR scaleCache,
                                      GM_ADDR slots, uint32_t tokens, uint32_t qLoraRank,
                                      uint32_t latentDim, uint32_t ropeDim, float normEps,
                                      uint32_t tpSize)
{
    uint32_t totalDim = qLoraRank + latentDim + ropeDim;
    int coreOffset = 0;
    auto kind = static_cast<std::underlying_type_t<NormKind>>(NormKind::Rms);
    norm<Dtype>(attnQkvc, nullptr, qNorm, qNormBias, attnNormQc, tokens, qLoraRank, normEps, kind,
                1, totalDim, qLoraRank, 0, 0, true, nullptr, tpSize, nullptr, nullptr, 0, 0, 0,
                &coreOffset);
    // Entry full-mask env: the Level-0 isSetMask=false calls below (and the
    // ConvertInput/ConvertOutput/reduce helpers) read this register state.
    set_mask_norm();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);
    uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};

    uint32_t first = (GetBlockIdx() + GetBlockNum() - coreOffset) % GetBlockNum();
    if (first >= tokens) {
        return;
    }
    constexpr uint32_t groupSize = 128;
    uint32_t groupNum = latentDim / groupSize;
    uint32_t scaleOffset = latentDim + ropeDim * sizeof(Dtype);
    uint32_t cacheBytes = scaleOffset + groupNum * sizeof(float);
    uint32_t repeat = latentDim / VECTOR_MAX_NUM_OF_FP32;
    uint32_t ropeRepeat = DIV_ROUND_UP(ropeDim, VECTOR_MAX_NUM_OF_FP32);
    float invDim = 1.0f / latentDim;
    // One repeat covers VECTOR_MAX_NUM_OF_FP32 fp32 lanes, so the count APIs take
    // repeat * lanes (== latentDim; the host enforces latentDim % 128 == 0).
    int32_t calcCount = (int32_t)repeat * VECTOR_MAX_NUM_OF_FP32;

    GlobalTensor<Dtype> attnQkvcGm;
    GlobalTensor<Dtype> kvNormGm;
    GlobalTensor<Dtype> kvNormBiasGm;
    GlobalTensor<Dtype> attnNormKvcGm;
    GlobalTensor<float> freqsGm;
    GlobalTensor<int64_t> positionGm;
    GlobalTensor<int32_t> slotsGm;
    GlobalTensor<int8_t> cacheGm;
    GlobalTensor<Dtype> peCacheGm;
    GlobalTensor<float> scaleCacheGm;
    attnQkvcGm.SetGlobalBuffer((__gm__ Dtype *)attnQkvc);
    kvNormGm.SetGlobalBuffer((__gm__ Dtype *)kvNorm);
    kvNormBiasGm.SetGlobalBuffer((__gm__ Dtype *)kvNormBias);
    attnNormKvcGm.SetGlobalBuffer((__gm__ Dtype *)attnNormKvc);
    freqsGm.SetGlobalBuffer((__gm__ float *)freqs);
    positionGm.SetGlobalBuffer((__gm__ int64_t *)position);
    slotsGm.SetGlobalBuffer((__gm__ int32_t *)slots);
    cacheGm.SetGlobalBuffer((__gm__ int8_t *)cache);
    peCacheGm.SetGlobalBuffer((__gm__ Dtype *)peCache);
    scaleCacheGm.SetGlobalBuffer((__gm__ float *)scaleCache);

    // Ping-pong UB windows (byte offsets from the window start). The raw __ubuf__
    // pointers feed the retained raw-signature helpers (KmUbView for the
    // dav_c220 GatherMask views, raw pointers for the dav_c310 DINTLV
    // de-interleave, norm.h reduce_sum/duplicate_item); the LocalTensor views
    // serve the count APIs. packed holds [latent int8 | pe Dtype | scale float];
    // peUb/scaleUb bind its interior slots.
    uint32_t inputBytes = ROUND_UP((latentDim + ropeDim) * sizeof(Dtype), VECTOR_REPEAT_BYTESIZE);
    uint32_t normalizedBytes = ROUND_UP(latentDim * sizeof(Dtype), VECTOR_REPEAT_BYTESIZE);
    uint32_t packedBytes = ROUND_UP(cacheBytes, VECTOR_REPEAT_BYTESIZE);
    uint32_t trigBytes = ROUND_UP(ropeDim * sizeof(float), VECTOR_REPEAT_BYTESIZE);
    LocalTensor<Dtype> inputsUb[PINGPONG_BUF_NUM];
    LocalTensor<Dtype> normalizedUb[PINGPONG_BUF_NUM];
    LocalTensor<int8_t> packedUb[PINGPONG_BUF_NUM];
    LocalTensor<Dtype> peUb[PINGPONG_BUF_NUM];
    LocalTensor<float> scaleUb[PINGPONG_BUF_NUM];
    LocalTensor<float> trigUb[PINGPONG_BUF_NUM];
    __ubuf__ float *trig[PINGPONG_BUF_NUM];
    uint64_t off = 0;
    for (uint32_t curr = 0; curr < PINGPONG_BUF_NUM; ++curr) {
        inputsUb[curr] =
            LocalTensor<Dtype>(TPosition::VECCALC, (uint32_t)off, inputBytes / sizeof(Dtype));
        off += inputBytes;
        normalizedUb[curr] =
            LocalTensor<Dtype>(TPosition::VECCALC, (uint32_t)off, normalizedBytes / sizeof(Dtype));
        off += normalizedBytes;
        packedUb[curr] = LocalTensor<int8_t>(TPosition::VECCALC, (uint32_t)off, packedBytes);
        peUb[curr] = LocalTensor<Dtype>(TPosition::VECCALC, (uint32_t)off + latentDim, ropeDim);
        scaleUb[curr] =
            LocalTensor<float>(TPosition::VECCALC, (uint32_t)off + scaleOffset, groupNum);
        off += packedBytes;
        trig[curr] = reinterpret_cast<__ubuf__ float *>(off);
        trigUb[curr] =
            LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, trigBytes / sizeof(float));
        off += trigBytes;
    }
    uint32_t calcBytes = latentDim * sizeof(float);
    // x doubles as the norm calc row (latentDim fp32) and the RoPE row (ropeRepeat *
    // VECTOR_MAX_NUM_OF_FP32 fp32 == trigBytes); MAX picks the larger envelope.
    uint32_t xBytes = MAX(calcBytes, trigBytes);
    auto x = reinterpret_cast<__ubuf__ float *>(off);
    LocalTensor<float> xUb(TPosition::VECCALC, (uint32_t)off, xBytes / sizeof(float));
    off += xBytes;
    auto tmp = reinterpret_cast<__ubuf__ float *>(off);
    LocalTensor<float> tmpUb(TPosition::VECCALC, (uint32_t)off, latentDim);
    off += calcBytes;
    LocalTensor<float> weightUb(TPosition::VECCALC, (uint32_t)off, latentDim);
    off += calcBytes;
    LocalTensor<float> biasUb(TPosition::VECCALC, (uint32_t)off, latentDim);
    off += calcBytes;
    LocalTensor<float> ropeUb[8];
    // ropeBase anchors the GatherMask destination views (even/odd/cos/sin
    // windows at i * trigBytes).
    auto ropeBase = reinterpret_cast<__ubuf__ float *>(off);
    uint32_t ropeStep = trigBytes / sizeof(float);
    for (uint32_t i = 0; i < 8; ++i) {
        ropeUb[i] =
            LocalTensor<float>(TPosition::VECCALC, (uint32_t)off, trigBytes / sizeof(float));
        off += trigBytes;
    }
    LocalTensor<float> amaxUb(TPosition::VECCALC, (uint32_t)off,
                              VECTOR_REPEAT_BYTESIZE / sizeof(float));
    off += VECTOR_REPEAT_BYTESIZE;
    LocalTensor<float> factorUb(TPosition::VECCALC, (uint32_t)off,
                                VECTOR_REPEAT_BYTESIZE / sizeof(float));
    off += VECTOR_REPEAT_BYTESIZE;
    LocalTensor<half> halfUb(TPosition::VECCALC, (uint32_t)off, groupSize);
    off += groupSize * sizeof(half);
    // GatherMask src0 windows (x/trig) stay inside UB: keep the whole layout
    // below the guard line (conservative headroom) — see UB_GATHERMASK_GUARD
    // in kernel_macro.h.
    assert(off <= UB_SIZE - UB_GATHERMASK_GUARD);

    // Loop-invariant GatherMask operands, built once instead of per task
    // (KmUbView stays out of the hot loop): even/odd de-interleave x, cos/sin
    // de-interleave trig[curr].
    LocalTensor<uint32_t> ropeEvenKm = KmUbView((__ubuf__ uint32_t *)ropeBase, ropeRepeat * 64);
    LocalTensor<uint32_t> ropeOddKm =
        KmUbView((__ubuf__ uint32_t *)(ropeBase + ropeStep), ropeRepeat * 64);
    LocalTensor<uint32_t> ropeCosKm =
        KmUbView((__ubuf__ uint32_t *)(ropeBase + 2 * ropeStep), ropeRepeat * 64);
    LocalTensor<uint32_t> ropeSinKm =
        KmUbView((__ubuf__ uint32_t *)(ropeBase + 3 * ropeStep), ropeRepeat * 64);
    LocalTensor<uint32_t> xKm = KmUbView((__ubuf__ uint32_t *)x, ropeRepeat * 64);
    LocalTensor<uint32_t> trigKm[PINGPONG_BUF_NUM];
    for (uint32_t curr = 0; curr < PINGPONG_BUF_NUM; ++curr) {
        trigKm[curr] = KmUbView((__ubuf__ uint32_t *)trig[curr], ropeRepeat * 64);
    }

    if (kvNorm) {
        DataCopy(inputsUb[0], kvNormGm, latentDim);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Cast(weightUb, inputsUb[0], RoundMode::CAST_NONE, calcCount);
    }
    if (kvNormBias) {
        DataCopy(inputsUb[1], kvNormBiasGm, latentDim);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        Cast(biasUb, inputsUb[1], RoundMode::CAST_NONE, calcCount);
    }
    // Reuse the weight-loading buffers for token inputs.
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    for (uint32_t curr = 0; curr < PINGPONG_BUF_NUM; ++curr) {
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID4 + curr);
    }
    int32_t slot = slotsGm.GetValue(first);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
    if (slot >= 0 || attnNormKvc) {
        DataCopy(inputsUb[0], attnQkvcGm[(uint64_t)first * totalDim + qLoraRank],
                 latentDim + ropeDim);
    }
    if (slot >= 0) {
        int64_t pos = positionGm.GetValue(first);
        DataCopy(trigUb[0], freqsGm[(uint64_t)pos * ropeDim], ropeDim);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID2);

    uint32_t taskNum = DIV_ROUND_UP(tokens - first, GetBlockNum());
    for (uint32_t task = 0; task < taskNum; ++task) {
        uint32_t curr = task % PINGPONG_BUF_NUM;
        uint32_t row = first + task * GetBlockNum();
        int32_t nextSlot = -1;
        if (task + 1 < taskNum) {
            uint32_t next = 1 - curr;
            uint32_t nextRow = row + GetBlockNum();
            nextSlot = slotsGm.GetValue(nextRow);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID4 + next);
            if (nextSlot >= 0 || attnNormKvc) {
                DataCopy(inputsUb[next], attnQkvcGm[(uint64_t)nextRow * totalDim + qLoraRank],
                         latentDim + ropeDim);
            }
            if (nextSlot >= 0) {
                int64_t pos = positionGm.GetValue(nextRow);
                DataCopy(trigUb[next], freqsGm[(uint64_t)pos * ropeDim], ropeDim);
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2 + next);
        }
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID2 + curr);
        if (slot >= 0 || attnNormKvc) {
            // Match norm.h, including the BF16 boundary before quantization.
            // calcCount is an exact repeat envelope (latentDim % 128 == 0):
            // isSetMask=false reads the entry-pinned full mask.
            Cast<float, Dtype, false>(
                xUb, inputsUb[curr], RoundMode::CAST_NONE, fullMask, (uint8_t)repeat,
                UnaryRepeatParams(1, 1, 8,
                                  (uint8_t)(VECTOR_MAX_NUM_OF_FP32 * sizeof(Dtype) / BLOCK_SIZE)));
            PipeBarrier<PIPE_V>();
            Mul<float, false>(tmpUb, xUb, xUb, fullMask, (uint8_t)repeat,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            PipeBarrier<PIPE_V>();
            Muls<float, false>(tmpUb, tmpUb, invDim, fullMask, (uint8_t)repeat,
                               UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();
            reduce_sum(tmp, 1, latentDim);
            PipeBarrier<PIPE_V>();
            // Scalar lane-0 chain: the count=1 forms meant lane 0 only; pin the
            // lane-0 window once (SetMask(1)) instead of the per-call count-mask
            // dance, then restore the full window duplicate_item reads.
            uint64_t laneMask[2] = {0x1, 0x0};
            SetMask(1);
            Adds<float, false>(tmpUb, tmpUb, normEps, laneMask, (uint8_t)1,
                               UnaryRepeatParams(1, 1, 8, 8));
            PipeBarrier<PIPE_V>();
            Sqrt<float, false>(tmpUb, tmpUb, laneMask, (uint8_t)1, UnaryRepeatParams(1, 1, 8, 8));
            ResetMask();
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            duplicate_item(tmp, 1, repeat, latentDim);
            PipeBarrier<PIPE_V>();
            Div<float, false>(tmpUb, xUb, tmpUb, fullMask, (uint8_t)repeat,
                              BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            PipeBarrier<PIPE_V>();
            if (kvNorm) {
                Mul<float, false>(tmpUb, weightUb, tmpUb, fullMask, (uint8_t)repeat,
                                  BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                PipeBarrier<PIPE_V>();
            }
            if (kvNormBias) {
                Add<float, false>(tmpUb, biasUb, tmpUb, fullMask, (uint8_t)repeat,
                                  BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                PipeBarrier<PIPE_V>();
            }
            // Downcast round mode follows dtype: fp16 runs CAST_NONE, bf16 runs
            // CAST_RINT. Not a numerical split (CAST_NONE == CAST_RINT semantics per
            // the CANN RoundMode doc) but a dav_c220 implementation gap: f32->bf16
            // has no CAST_NONE case. Repeat envelope.
            if constexpr (std::is_same_v<Dtype, float16_t>) {
                Cast<Dtype, float, false>(normalizedUb[curr], tmpUb, RoundMode::CAST_NONE, fullMask,
                                          (uint8_t)repeat, UnaryRepeatParams(1, 1, 4, 8));
            } else {
                Cast<Dtype, float, false>(normalizedUb[curr], tmpUb, RoundMode::CAST_RINT, fullMask,
                                          (uint8_t)repeat, UnaryRepeatParams(1, 1, 4, 8));
            }
        }
        if (slot >= 0) {
            // RoPE: interleaved input to [real | imag], as in rope_complex_and_cache.
            // ropeRepeat * 64 == trigBytes elements cover the GatherMask write envelope.
            auto &evenUb = ropeUb[0], &oddUb = ropeUb[1], &cosUb = ropeUb[2], &sinUb = ropeUb[3];
            auto &evenCos = ropeUb[4], &oddSin = ropeUb[5], &evenSin = ropeUb[6],
                 &oddCos = ropeUb[7];
            Cast<float, Dtype, false>(
                xUb, inputsUb[curr][latentDim], RoundMode::CAST_NONE, fullMask, (uint8_t)ropeRepeat,
                UnaryRepeatParams(1, 1, 8,
                                  (uint8_t)(VECTOR_MAX_NUM_OF_FP32 * sizeof(Dtype) / BLOCK_SIZE)));
            PipeBarrier<PIPE_V>();
            // Pattern 1 (0x5555) selects the even lanes, pattern 2 (0xaaaa)
            // the odd lanes - the RoPE de-interleave under the pinned full-mask
            // ambient. Both fork paths leave the mask register untouched and
            // write the dense prefix; the count-API Muls below read only
            // [0, ropeDim/2) (arch rationale in kernel_macro.h:
            // KmGatherMask / KmGatherMaskDintlv).
#if defined(__DAV_C220_VEC__)
            KmGatherMask(ropeEvenKm, xKm, (uint8_t)1,
                         GatherMaskParams(1, (uint16_t)ropeRepeat, 8, 0));
            KmGatherMask(ropeOddKm, xKm, (uint8_t)2,
                         GatherMaskParams(1, (uint16_t)ropeRepeat, 8, 0));
            KmGatherMask(ropeCosKm, trigKm[curr], (uint8_t)1,
                         GatherMaskParams(1, (uint16_t)ropeRepeat, 8, 0));
            KmGatherMask(ropeSinKm, trigKm[curr], (uint8_t)2,
                         GatherMaskParams(1, (uint16_t)ropeRepeat, 8, 0));
#else  // __DAV_C310_VEC__
            KmGatherMaskDintlv<true, true>((__ubuf__ uint32_t *)ropeBase,
                                           (__ubuf__ uint32_t *)(ropeBase + ropeStep),
                                           (__ubuf__ uint32_t *)x, (uint16_t)ropeRepeat);
            KmGatherMaskDintlv<true, true>((__ubuf__ uint32_t *)(ropeBase + 2 * ropeStep),
                                           (__ubuf__ uint32_t *)(ropeBase + 3 * ropeStep),
                                           (__ubuf__ uint32_t *)trig[curr], (uint16_t)ropeRepeat);
#endif
            PipeBarrier<PIPE_V>();
            // Only [0, ropeDim/2) lanes participate. A pinned bit window can
            // express the count window only while ropeDim/2 <= 64 (one repeat,
            // low register — the DSV geometry rope_dim=64 keeps it at 32): the
            // fp32 bit mask applies per repeat from the low register, so a
            // wider window needs multiple partial repeats, which bit mode
            // cannot express — those keep the Level-2 count forms.
            int32_t ropeCount = (int32_t)(ropeDim / 2);
            if (ropeCount <= (int32_t)VECTOR_MAX_NUM_OF_FP32) {
                uint64_t ropeMask[2] = {ropeCount == (int32_t)VECTOR_MAX_NUM_OF_FP32
                                            ? (uint64_t)-1
                                            : (((uint64_t)1 << ropeCount) - 1),
                                        0};
                SetMask(ropeCount);
                Mul<float, false>(evenCos, evenUb, cosUb, ropeMask, (uint8_t)1,
                                  BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                Mul<float, false>(oddSin, oddUb, sinUb, ropeMask, (uint8_t)1,
                                  BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                Mul<float, false>(evenSin, evenUb, sinUb, ropeMask, (uint8_t)1,
                                  BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                Mul<float, false>(oddCos, oddUb, cosUb, ropeMask, (uint8_t)1,
                                  BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                PipeBarrier<PIPE_V>();
                Sub<float, false>(xUb, evenCos, oddSin, ropeMask, (uint8_t)1,
                                  BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                Add<float, false>(xUb[ropeDim / 2], evenSin, oddCos, ropeMask, (uint8_t)1,
                                  BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                ResetMask();
            } else {
                Mul(evenCos, evenUb, cosUb, ropeCount);
                Mul(oddSin, oddUb, sinUb, ropeCount);
                Mul(evenSin, evenUb, sinUb, ropeCount);
                Mul(oddCos, oddUb, cosUb, ropeCount);
                PipeBarrier<PIPE_V>();
                Sub(xUb, evenCos, oddSin, ropeCount);
                Add(xUb[ropeDim / 2], evenSin, oddCos, ropeCount);
            }
            PipeBarrier<PIPE_V>();
            // Same dtype round-mode split as the norm downcast above (dav_c220
            // has no f32->bf16 CAST_NONE case). The [0, ropeDim) window folds
            // to a pinned bit mask only when one repeat covers it (ropeDim <=
            // 64) or the envelope is whole repeats (ropeDim % 64 == 0); other
            // widths keep the count form.
            if (ropeDim < VECTOR_MAX_NUM_OF_FP32 || ropeDim % VECTOR_MAX_NUM_OF_FP32 == 0) {
                uint64_t ropeCastMask[2] = {ropeDim >= VECTOR_MAX_NUM_OF_FP32
                                                ? (uint64_t)-1
                                                : (((uint64_t)1 << ropeDim) - 1),
                                            0};
                SetMask((int32_t)ropeDim);
                if constexpr (std::is_same_v<Dtype, float16_t>) {
                    Cast<Dtype, float, false>(
                        peUb[curr], xUb, RoundMode::CAST_NONE, ropeCastMask,
                        (uint8_t)DIV_ROUND_UP(ropeDim, VECTOR_MAX_NUM_OF_FP32),
                        UnaryRepeatParams(1, 1, 4, 8));
                } else {
                    Cast<Dtype, float, false>(
                        peUb[curr], xUb, RoundMode::CAST_RINT, ropeCastMask,
                        (uint8_t)DIV_ROUND_UP(ropeDim, VECTOR_MAX_NUM_OF_FP32),
                        UnaryRepeatParams(1, 1, 4, 8));
                }
                ResetMask();
            } else {
                if constexpr (std::is_same_v<Dtype, float16_t>) {
                    Cast(peUb[curr], xUb, RoundMode::CAST_NONE, ropeDim);
                } else {
                    Cast(peUb[curr], xUb, RoundMode::CAST_RINT, ropeDim);
                }
            }
            PipeBarrier<PIPE_V>();
            for (uint32_t group = 0; group < groupNum; ++group) {
                Cast<float, Dtype, false>(
                    xUb, normalizedUb[curr][group * groupSize], RoundMode::CAST_NONE, fullMask,
                    (uint8_t)(groupSize / VECTOR_MAX_NUM_OF_FP32),
                    UnaryRepeatParams(
                        1, 1, 8, (uint8_t)(VECTOR_MAX_NUM_OF_FP32 * sizeof(Dtype) / BLOCK_SIZE)));
                PipeBarrier<PIPE_V>();
                mla_cache_c8_quant(xUb, tmpUb, amaxUb, factorUb, scaleUb[curr][group], groupSize);
                Cast<half, float, false>(halfUb, xUb, RoundMode::CAST_ODD, fullMask,
                                         (uint8_t)(groupSize / VECTOR_MAX_NUM_OF_FP32),
                                         UnaryRepeatParams(1, 1, 4, 8));
                PipeBarrier<PIPE_V>();
                Cast<int8_t, half, false>(
                    packedUb[curr][group * groupSize], halfUb, RoundMode::CAST_RINT, fullMask,
                    (uint8_t)(groupSize / VECTOR_MAX_NUM_OF_FP16), UnaryRepeatParams(1, 1, 4, 8));
            }
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        if (attnNormKvc) {
            DataCopy(attnNormKvcGm[(uint64_t)row * latentDim], normalizedUb[curr], latentDim);
        }
        if (slot >= 0) {
            // latentDim (int8) and ropeDim * sizeof(Dtype) are 32B multiples
            // (host-checked latentDim % 128 == 0 and ropeDim * 2 % 32 == 0) -> plain
            // DataCopy; groupNum * sizeof(float) is byte-granular -> DataCopyPad with
            // blockLen in BYTES.
            DataCopy(cacheGm[(uint64_t)slot * latentDim], packedUb[curr], latentDim);
            DataCopy(peCacheGm[(uint64_t)slot * ropeDim], peUb[curr], ropeDim);
            DataCopyPad(scaleCacheGm[(uint64_t)slot * groupNum], scaleUb[curr],
                        DataCopyExtParams(1, groupNum * sizeof(float), 0, 0, 0));
        }
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID4 + curr);
        slot = nextSlot;
    }
    for (uint32_t curr = 0; curr < PINGPONG_BUF_NUM; ++curr) {
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID4 + curr);
    }
}

#define MLA_PREPARE_C8_FUNC_DEFINE(dtype)                                                        \
    extern "C" __global__ __aicore__ void mla_prepare_c8_##dtype(                                \
        GM_ADDR attnQkvc, GM_ADDR qNorm, GM_ADDR qNormBias, GM_ADDR attnNormQc, GM_ADDR kvNorm,  \
        GM_ADDR kvNormBias, GM_ADDR attnNormKvc, GM_ADDR freqs, GM_ADDR position, GM_ADDR cache, \
        GM_ADDR peCache, GM_ADDR scaleCache, GM_ADDR slots, uint32_t tokens, uint32_t qLoraRank, \
        uint32_t latentDim, uint32_t ropeDim, float normEps, uint32_t tpSize)                    \
    {                                                                                            \
        mla_prepare_c8<dtype>(attnQkvc, qNorm, qNormBias, attnNormQc, kvNorm, kvNormBias,        \
                              attnNormKvc, freqs, position, cache, peCache, scaleCache, slots,   \
                              tokens, qLoraRank, latentDim, ropeDim, normEps, tpSize);           \
    }
#else
#define MLA_PREPARE_C8_FUNC_DEFINE(dtype)                                                        \
    extern "C" __global__ __aicore__ void mla_prepare_c8_##dtype(                                \
        GM_ADDR attnQkvc, GM_ADDR qNorm, GM_ADDR qNormBias, GM_ADDR attnNormQc, GM_ADDR kvNorm,  \
        GM_ADDR kvNormBias, GM_ADDR attnNormKvc, GM_ADDR freqs, GM_ADDR position, GM_ADDR cache, \
        GM_ADDR peCache, GM_ADDR scaleCache, GM_ADDR slots, uint32_t tokens, uint32_t qLoraRank, \
        uint32_t latentDim, uint32_t ropeDim, float normEps, uint32_t tpSize)                    \
    {                                                                                            \
    }
#endif
