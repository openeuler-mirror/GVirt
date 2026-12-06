/*
 * Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
 */
#pragma once
#include "kernel_operator.h"
#include "kernel_macro.h"

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)

#define HEAD_SIZE_64 64
#define HEAD_SIZE_128 128

// Kernel contributed by the Xiaoyi team; see "XY-Serve: End-to-End Versatile
// Production Serving for Dynamic LLM Workloads" [ASPLOS 2026].
// Rotate x (staged in local_buf as Dtype) against the fp32 cos/sin buffers and
// leave the fp32 result in local_fp32_buf. COSSIN_FP32=true leaves the single
// final fp32->Dtype rounding to the caller (after its fp32 scale step);
// COSSIN_FP32=false [LEGACY, bf16 only] emulates torch_npu per-op bf16 rounding
// via an intermediate round-trip and rounds the result to local_buf.
template <typename Dtype, bool COSSIN_FP32>
__aicore__ inline void calc_cossin_cast(
    GlobalTensor<Dtype> gm_buf_loop, const LocalTensor<Dtype> &local_buf,
    const LocalTensor<Dtype> &tmp_buf, const LocalTensor<float> &local_fp32_buf,
    const LocalTensor<float> &calc_fp32_buf, const LocalTensor<float> &sin_fp32_buf,
    const LocalTensor<float> &cos_fp32_buf, const LocalTensor<float> &sin_h_buf,
    const LocalTensor<float> &cos_h_buf, const LocalTensor<float> &sin_w_buf,
    const LocalTensor<float> &cos_w_buf, uint32_t embed_dim, uint32_t rot_dim, int event_id,
    uint32_t n_head, uint32_t head_size, uint32_t pos_dim, uint64_t mrope_mask_h,
    uint64_t mrope_mask_w, const DataCopyParams &copy_params)
{
    uint64_t calc_size = n_head * head_size;
    uint64_t head_stride = DIV_ROUND_UP(head_size * sizeof(float), BLOCK_SIZE);
    // Repeat envelope: each Cast below covers full VECTOR_MAX_NUM_OF_FP32-lane
    // repeats, so the Level-2 counts take repeat * lanes (block-rounded, not
    // the exact element count); envelope tails refresh stale UB lanes by
    // design.
    uint32_t calc_count = (uint32_t)DIV_ROUND_UP(calc_size * sizeof(float), VECTOR_MAX_BYTESIZE) *
                          VECTOR_MAX_NUM_OF_FP32;
    // Doc value of the entry-pinned full register for the Level-0
    // isSetMask=false calls below; each mask group pins its own window with
    // set_vector_mask(mask[1], mask[0]) and the members read the register.
    uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
    DataCopy(local_buf, gm_buf_loop, copy_params);
    SetFlag<HardEvent::MTE2_V>(event_id);
    WaitFlag<HardEvent::MTE2_V>(event_id);

    // Inlined ConvertInput semantics: fp16/bf16 are both no-rounding upcasts
    // with canonical strides, so a single CAST_NONE call covers both. Level-0
    // isSetMask=false: calc_count is an exact repeat envelope, so the pinned
    // full mask + repeat covers the identical lanes without the count form's
    // per-call mask dance.
    Cast<float, Dtype, false>(local_fp32_buf, local_buf, RoundMode::CAST_NONE, fullMask,
                              (uint8_t)(calc_count / VECTOR_MAX_NUM_OF_FP32),
                              UnaryRepeatParams(1, 1, 8, 4));
    PipeBarrier<PIPE_V>();

    if (pos_dim > 1) {
        // The mrope lane masks are sparse bit patterns that cannot fold into
        // Level-2 counts: Level-0 forms (mask[0] = lo, mask[1] = hi). Each mask
        // group runs isSetMask=false under one pin of its window (the value the
        // mask argument still documents) instead of every call re-emitting
        // set_vector_mask(mask[1], mask[0]).
        uint64_t maskHw[2] = {mrope_mask_h + mrope_mask_w, 0};
        uint64_t maskH[2] = {mrope_mask_h, 0};
        uint64_t maskW[2] = {mrope_mask_w, 0};
        set_vector_mask(maskHw[1], maskHw[0]);
        Duplicate<float, false>(sin_fp32_buf, (float)0, maskHw, 1, 1, 8);
        Duplicate<float, false>(cos_fp32_buf, (float)0, maskHw, 1, 1, 8);
        PipeBarrier<PIPE_V>();

        set_vector_mask(maskH[1], maskH[0]);
        Add<float, false>(sin_fp32_buf, sin_fp32_buf, sin_h_buf, maskH, 1,
                          BinaryRepeatParams{1, 1, 1, 8, 8, 8});
        Add<float, false>(cos_fp32_buf, cos_fp32_buf, cos_h_buf, maskH, 1,
                          BinaryRepeatParams{1, 1, 1, 8, 8, 8});
        PipeBarrier<PIPE_V>();

        set_vector_mask(maskW[1], maskW[0]);
        Add<float, false>(sin_fp32_buf, sin_fp32_buf, sin_w_buf, maskW, 1,
                          BinaryRepeatParams{1, 1, 1, 8, 8, 8});
        Add<float, false>(cos_fp32_buf, cos_fp32_buf, cos_w_buf, maskW, 1,
                          BinaryRepeatParams{1, 1, 1, 8, 8, 8});
        PipeBarrier<PIPE_V>();

        // The UB->UB DataCopy lowers to copy_ubuf_to_ubuf on the vector pipe,
        // which reads the mask register: restore the full window before the
        // shift copies (the CCE original pinned full around them) so no lane
        // is dropped, and leave it full for the pair-math chain below.
        set_vector_mask((uint64_t)-1, (uint64_t)-1);
        DataCopy(sin_fp32_buf[embed_dim], sin_fp32_buf,
                 DataCopyParams(1, DIV_ROUND_UP(embed_dim * sizeof(float), BLOCK_SIZE), 1, 1));
        DataCopy(cos_fp32_buf[embed_dim], cos_fp32_buf,
                 DataCopyParams(1, DIV_ROUND_UP(embed_dim * sizeof(float), BLOCK_SIZE), 1, 1));
        PipeBarrier<PIPE_V>();
    }
    if (rot_dim == HEAD_SIZE_128) {
        // q * sin (q : numHeads * headDim  sin: 1 * headDim (headDim = 128)).
        // In fp32 the sin operand is headDim(128) * 4 B = 512 B, twice
        // VECTOR_MAX_BYTESIZE (256 B), so the product runs as two consecutive
        // instructions; both write the same dst, with a dst block stride of
        // 512 / 32 (one datablock = 32 B) = 16.
        // The head_stride row pitch and the src1RepStride=0 table broadcast are
        // not expressible with Level-2 canonical strides: Level-0 forms reading
        // the full window pinned above.
        Mul<float, false>(
            calc_fp32_buf, local_fp32_buf, sin_fp32_buf, fullMask, (uint8_t)n_head,
            BinaryRepeatParams{1, 1, 1, (uint8_t)head_stride, (uint8_t)head_stride, 0});
        Mul<float, false>(
            calc_fp32_buf[embed_dim], local_fp32_buf[embed_dim], sin_fp32_buf, fullMask,
            (uint8_t)n_head,
            BinaryRepeatParams{1, 1, 1, (uint8_t)head_stride, (uint8_t)head_stride, 0});
        PipeBarrier<PIPE_V>();
        // q * cos (q : numHeads * headDim  cos: 1 * headDim)
        Mul<float, false>(
            local_fp32_buf, local_fp32_buf, cos_fp32_buf, fullMask, (uint8_t)n_head,
            BinaryRepeatParams{1, 1, 1, (uint8_t)head_stride, (uint8_t)head_stride, 0});
        Mul<float, false>(
            local_fp32_buf[embed_dim], local_fp32_buf[embed_dim], cos_fp32_buf, fullMask,
            (uint8_t)n_head,
            BinaryRepeatParams{1, 1, 1, (uint8_t)head_stride, (uint8_t)head_stride, 0});
        PipeBarrier<PIPE_V>();
    } else {
        // q * sin (q : numHeads * headDim  sin: 1 * headDim (headDim = 64))
        Mul<float, false>(
            calc_fp32_buf, local_fp32_buf, sin_fp32_buf, fullMask, (uint8_t)n_head,
            BinaryRepeatParams{1, 1, 1, (uint8_t)head_stride, (uint8_t)head_stride, 0});
        PipeBarrier<PIPE_V>();

        // q * cos (q : numHeads * headDim  cos: 1 * headDim)
        Mul<float, false>(
            local_fp32_buf, local_fp32_buf, cos_fp32_buf, fullMask, (uint8_t)n_head,
            BinaryRepeatParams{1, 1, 1, (uint8_t)head_stride, (uint8_t)head_stride, 0});
        PipeBarrier<PIPE_V>();
    }

    // [LEGACY bf16 round-trip] torch_npu per-op parity: round the fp32
    // products to bf16 and re-expand, emulating per-op bf16 rounding.
    if constexpr (!COSSIN_FP32 && std::is_same_v<Dtype, bfloat16_t>) {
        Cast<Dtype, float, false>(local_buf, local_fp32_buf, RoundMode::CAST_RINT, fullMask,
                                  (uint8_t)(calc_count / VECTOR_MAX_NUM_OF_FP32),
                                  UnaryRepeatParams(1, 1, 4, 8));
        PipeBarrier<PIPE_V>();
        Cast<Dtype, float, false>(tmp_buf, calc_fp32_buf, RoundMode::CAST_RINT, fullMask,
                                  (uint8_t)(calc_count / VECTOR_MAX_NUM_OF_FP32),
                                  UnaryRepeatParams(1, 1, 4, 8));
        PipeBarrier<PIPE_V>();
        Cast<float, Dtype, false>(local_fp32_buf, local_buf, RoundMode::CAST_NONE, fullMask,
                                  (uint8_t)(calc_count / VECTOR_MAX_NUM_OF_FP32),
                                  UnaryRepeatParams(1, 1, 8, 4));
        PipeBarrier<PIPE_V>();
        Cast<float, Dtype, false>(calc_fp32_buf, tmp_buf, RoundMode::CAST_NONE, fullMask,
                                  (uint8_t)(calc_count / VECTOR_MAX_NUM_OF_FP32),
                                  UnaryRepeatParams(1, 1, 8, 4));
        PipeBarrier<PIPE_V>();
    }

    // rot_dim == 64 narrows the half-rotation to the low embed_dim fp32 lanes
    // (set_vector_mask(0, 0xFFFFFFFF) value); folded into the Level-0 masks.
    uint64_t rotMask[2] = {rot_dim == HEAD_SIZE_64 ? 0x00000000FFFFFFFFull : (uint64_t)-1,
                           rot_dim == HEAD_SIZE_64 ? 0 : (uint64_t)-1};

    // The half-rotation pair shares one pin of rotMask (a true sub-window for
    // rot_dim=64): both calls run isSetMask=false reading it, and the trailing
    // restore returns the full window for the caller's next vector op.
    set_vector_mask(rotMask[1], rotMask[0]);
    // q * cos - q * sin > q[:half] * cos - q[half:] * sin
    Sub<float, false>(local_fp32_buf, local_fp32_buf, calc_fp32_buf[embed_dim], rotMask,
                      (uint8_t)n_head,
                      BinaryRepeatParams{1, 1, 1, (uint8_t)head_stride, (uint8_t)head_stride,
                                         (uint8_t)head_stride});
    PipeBarrier<PIPE_V>();

    // q * cos + q * sin > q[half:] * cos + q[:half] * sin
    Add<float, false>(local_fp32_buf[embed_dim], local_fp32_buf[embed_dim], calc_fp32_buf, rotMask,
                      (uint8_t)n_head,
                      BinaryRepeatParams{1, 1, 1, (uint8_t)head_stride, (uint8_t)head_stride,
                                         (uint8_t)head_stride});
    PipeBarrier<PIPE_V>();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);

    // [LEGACY bf16 final rounding] round the rotated result so the caller's
    // fp32 scale step re-expands it; in fp32 mode the caller owns the single
    // final rounding.
    if constexpr (!COSSIN_FP32 && std::is_same_v<Dtype, bfloat16_t>) {
        Cast<Dtype, float, false>(local_buf, local_fp32_buf, RoundMode::CAST_RINT, fullMask,
                                  (uint8_t)(calc_count / VECTOR_MAX_NUM_OF_FP32),
                                  UnaryRepeatParams(1, 1, 4, 8));
        PipeBarrier<PIPE_V>();
    }
}

// [LEGACY fp16 direct-math rope]: fp16 arithmetic on a Dtype-staged cossin
// cache. TODO(deprecate-isFp32): remove with the COSSIN_FP32=false paths.
template <typename Dtype>
__aicore__ inline void calc_cossin(
    GlobalTensor<Dtype> gm_buf_loop, const LocalTensor<Dtype> &local_buf,
    const LocalTensor<Dtype> &calc_buf, const LocalTensor<Dtype> &sin_buf,
    const LocalTensor<Dtype> &cos_buf, const LocalTensor<Dtype> &sin_h_buf,
    const LocalTensor<Dtype> &cos_h_buf, const LocalTensor<Dtype> &sin_w_buf,
    const LocalTensor<Dtype> &cos_w_buf, uint32_t embed_dim, uint32_t rot_dim, int event_id,
    uint32_t n_head, uint32_t head_size, uint32_t pos_dim, uint64_t mrope_mask_h,
    uint64_t mrope_mask_w, const DataCopyParams &copy_params)
{
    uint64_t head_stride = DIV_ROUND_UP(head_size * sizeof(float16_t), BLOCK_SIZE);
    DataCopy(local_buf, gm_buf_loop, copy_params);
    SetFlag<HardEvent::MTE2_V>(event_id);
    WaitFlag<HardEvent::MTE2_V>(event_id);

    if (pos_dim > 1) {
        // Sparse mrope lane masks: Level-0 masked forms (mask[0] = lo, mask[1] =
        // hi). Each mask group runs isSetMask=false under one pin of its window
        // instead of every call re-emitting set_vector_mask(mask[1], mask[0]).
        uint64_t maskHw[2] = {mrope_mask_h + mrope_mask_w, 0};
        uint64_t maskH[2] = {mrope_mask_h, 0};
        uint64_t maskW[2] = {mrope_mask_w, 0};
        set_vector_mask(maskHw[1], maskHw[0]);
        Duplicate<Dtype, false>(sin_buf, (Dtype)0, maskHw, 1, 1, 8);
        Duplicate<Dtype, false>(cos_buf, (Dtype)0, maskHw, 1, 1, 8);
        PipeBarrier<PIPE_V>();

        set_vector_mask(maskH[1], maskH[0]);
        Add<Dtype, false>(sin_buf, sin_buf, sin_h_buf, maskH, 1,
                          BinaryRepeatParams{1, 1, 1, 8, 8, 8});
        Add<Dtype, false>(cos_buf, cos_buf, cos_h_buf, maskH, 1,
                          BinaryRepeatParams{1, 1, 1, 8, 8, 8});
        PipeBarrier<PIPE_V>();

        set_vector_mask(maskW[1], maskW[0]);
        Add<Dtype, false>(sin_buf, sin_buf, sin_w_buf, maskW, 1,
                          BinaryRepeatParams{1, 1, 1, 8, 8, 8});
        Add<Dtype, false>(cos_buf, cos_buf, cos_w_buf, maskW, 1,
                          BinaryRepeatParams{1, 1, 1, 8, 8, 8});
        PipeBarrier<PIPE_V>();

        // copy_ubuf_to_ubuf reads the mask register: restore the full window
        // before the shift copies (CCE original pinned full around them) and
        // leave it full on exit for the caller's next vector op.
        set_vector_mask((uint64_t)-1, (uint64_t)-1);
        DataCopy(sin_buf[embed_dim], sin_buf,
                 DataCopyParams(1, DIV_ROUND_UP(embed_dim * sizeof(Dtype), BLOCK_SIZE), 1, 1));
        DataCopy(cos_buf[embed_dim], cos_buf,
                 DataCopyParams(1, DIV_ROUND_UP(embed_dim * sizeof(Dtype), BLOCK_SIZE), 1, 1));
        PipeBarrier<PIPE_V>();
    }

    // Masks: the products cover the full row for rot_dim 128 (128 fp16 lanes)
    // and the low 64 lanes for rot_dim 64; the half-rotation writes only the
    // first embed_dim lanes. Folded into the Level-0 masks below; each mask
    // group is pinned once and read isSetMask=false, with the trailing restore
    // returning the full window for the caller's next vector op.
    uint64_t mulMask[2] = {(uint64_t)-1, rot_dim == HEAD_SIZE_128 ? (uint64_t)-1 : 0};
    uint64_t rotMask[2] = {rot_dim == HEAD_SIZE_128 ? (uint64_t)-1 : 0x00000000FFFFFFFFull, 0};

    set_vector_mask(mulMask[1], mulMask[0]);
    // k * sin
    Mul<Dtype, false>(calc_buf, local_buf, sin_buf, mulMask, (uint8_t)n_head,
                      BinaryRepeatParams{1, 1, 1, (uint8_t)head_stride, (uint8_t)head_stride, 0});
    PipeBarrier<PIPE_V>();

    // k * cos
    Mul<Dtype, false>(local_buf, local_buf, cos_buf, mulMask, (uint8_t)n_head,
                      BinaryRepeatParams{1, 1, 1, (uint8_t)head_stride, (uint8_t)head_stride, 0});
    PipeBarrier<PIPE_V>();

    set_vector_mask(rotMask[1], rotMask[0]);
    // k * cos - k * sin > k[:half] * cos - k[half:] * sin
    Sub<Dtype, false>(local_buf, local_buf, calc_buf[embed_dim], rotMask, (uint8_t)n_head,
                      BinaryRepeatParams{1, 1, 1, (uint8_t)head_stride, (uint8_t)head_stride,
                                         (uint8_t)head_stride});
    PipeBarrier<PIPE_V>();

    // k * cos + k * sin > k[half:] * cos + k[:half] * sin
    Add<Dtype, false>(local_buf[embed_dim], local_buf[embed_dim], calc_buf, rotMask,
                      (uint8_t)n_head,
                      BinaryRepeatParams{1, 1, 1, (uint8_t)head_stride, (uint8_t)head_stride,
                                         (uint8_t)head_stride});
    PipeBarrier<PIPE_V>();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);
}

// COSSIN_FP32: the cossin cache is fp32 (checked from the tensor on host);
// cos/sin are staged GM->UB directly with no cast, rotation runs in fp32 and
// takes a single final rounding back to Dtype. COSSIN_FP32=false is the
// legacy model-dtype cache path (bf16 round-trip emulation / fp16 direct
// math). TODO(deprecate-isFp32): remove the false paths.
template <typename Dtype, bool COSSIN_FP32>
__aicore__ inline void rope_and_cache(GM_ADDR positions, GM_ADDR query, GM_ADDR key, GM_ADDR value,
                                      GM_ADDR cos_sin_cache, GM_ADDR key_cache, GM_ADDR value_cache,
                                      GM_ADDR slot_mapping, uint32_t positions_stride,
                                      uint32_t key_cache_stride, uint32_t value_cache_stride,
                                      uint32_t num_tokens, uint32_t rot_dim, uint32_t query_stride,
                                      uint32_t key_stride, uint32_t value_stride,
                                      uint32_t num_heads, uint32_t num_kv_heads, uint32_t head_size,
                                      uint32_t block_size, float scale_, uint64_t mrope_mask_h,
                                      uint64_t mrope_mask_w)
{
    SetAtomicNone();
    // The raw mask init pins the mask mode to norm up front so the Level-0
    // calls below (whose SetMask only writes the mask value) can never
    // inherit a residual count mode left by an earlier kernel on the same
    // core. Every other vector op is a Level-0/Level-2 API that sets and
    // restores its own mask; the in-loop mask programming is folded into the
    // Level-0 mask arguments.
    set_mask_norm();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);
    // Doc value of the entry-pinned full register for the Level-0
    // isSetMask=false calls below; the helpers restore it on exit.
    uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
    Dtype scale = (Dtype)scale_;
    float scale_fp32 = scale_;
    uint32_t embed_dim = rot_dim / 2;
    uint32_t q_size = num_heads * head_size;
    uint32_t kv_size = num_kv_heads * head_size;
    uint32_t pos_dim = (mrope_mask_h != 0 || mrope_mask_w != 0) ? 3 : 1;

    // GM bases: raw __gm__ pointers; views are pinned at each use site
    // (GmView). One cossin GM region, two dtype views: fp32 staging vs legacy
    // Dtype staging.
    __gm__ Dtype *queryGm = reinterpret_cast<__gm__ Dtype *>(query);
    __gm__ Dtype *keyGm = reinterpret_cast<__gm__ Dtype *>(key);
    __gm__ Dtype *valueGm = reinterpret_cast<__gm__ Dtype *>(value);
    __gm__ Dtype *keyCacheGm = reinterpret_cast<__gm__ Dtype *>(key_cache);
    __gm__ Dtype *valueCacheGm = reinterpret_cast<__gm__ Dtype *>(value_cache);
    __gm__ float *cossinF32Gm = reinterpret_cast<__gm__ float *>(cos_sin_cache);
    __gm__ Dtype *cossinDtypeGm = reinterpret_cast<__gm__ Dtype *>(cos_sin_cache);
    __gm__ int64_t *positionsGm = reinterpret_cast<__gm__ int64_t *>(positions);
    __gm__ int32_t *slotMappingGm = reinterpret_cast<__gm__ int32_t *>(slot_mapping);

    // Each UB slot binds a raw __ubuf__ pointer at its byte offset; views are
    // pinned at each use site (UbView) so the tensor position stays
    // compile-time.
    uint32_t q_bytesize = q_size * sizeof(Dtype);
    __ubuf__ Dtype *queryDtypeUb[PINGPONG_BUF_NUM] = {
        reinterpret_cast<__ubuf__ Dtype *>(0), reinterpret_cast<__ubuf__ Dtype *>(q_bytesize)};
    const uint32_t qElems = q_size;

    uint32_t kv_start = PINGPONG_BUF_NUM * q_bytesize;
    uint32_t kv_bytesize = kv_size * sizeof(Dtype);
    __ubuf__ Dtype *keyDtypeUb[PINGPONG_BUF_NUM] = {
        reinterpret_cast<__ubuf__ Dtype *>(kv_start),
        reinterpret_cast<__ubuf__ Dtype *>(kv_start + kv_bytesize)};
    __ubuf__ Dtype *valueDtypeUb[PINGPONG_BUF_NUM] = {
        reinterpret_cast<__ubuf__ Dtype *>(kv_start + 2 * kv_bytesize),
        reinterpret_cast<__ubuf__ Dtype *>(kv_start + 3 * kv_bytesize)};
    const uint32_t kvElems = kv_size;

    // cossin staged in Dtype (legacy paths; idle when the cache is fp32)
    uint32_t cossin_start = kv_start + 4 * kv_bytesize;
    uint32_t cossin_blocksize = ROUND_UP(rot_dim * sizeof(Dtype), BLOCK_SIZE);
    uint32_t cossin_elems = cossin_blocksize / sizeof(Dtype);
    __ubuf__ Dtype *cosDtypeUb[PINGPONG_BUF_NUM];
    __ubuf__ Dtype *sinDtypeUb[PINGPONG_BUF_NUM];
    __ubuf__ Dtype *cosMropeHUb[PINGPONG_BUF_NUM], *cosMropeWUb[PINGPONG_BUF_NUM];
    __ubuf__ Dtype *sinMropeHUb[PINGPONG_BUF_NUM], *sinMropeWUb[PINGPONG_BUF_NUM];
    {
        int ubuf_num = 0;
        cosDtypeUb[0] =
            reinterpret_cast<__ubuf__ Dtype *>(cossin_start + cossin_blocksize * (ubuf_num++));
        cosDtypeUb[1] =
            reinterpret_cast<__ubuf__ Dtype *>(cossin_start + cossin_blocksize * (ubuf_num++));
        sinDtypeUb[0] =
            reinterpret_cast<__ubuf__ Dtype *>(cossin_start + cossin_blocksize * (ubuf_num++));
        sinDtypeUb[1] =
            reinterpret_cast<__ubuf__ Dtype *>(cossin_start + cossin_blocksize * (ubuf_num++));
        if (pos_dim > 1) {
            cosMropeHUb[0] =
                reinterpret_cast<__ubuf__ Dtype *>(cossin_start + cossin_blocksize * (ubuf_num++));
            cosMropeHUb[1] =
                reinterpret_cast<__ubuf__ Dtype *>(cossin_start + cossin_blocksize * (ubuf_num++));
            cosMropeWUb[0] =
                reinterpret_cast<__ubuf__ Dtype *>(cossin_start + cossin_blocksize * (ubuf_num++));
            cosMropeWUb[1] =
                reinterpret_cast<__ubuf__ Dtype *>(cossin_start + cossin_blocksize * (ubuf_num++));
            sinMropeHUb[0] =
                reinterpret_cast<__ubuf__ Dtype *>(cossin_start + cossin_blocksize * (ubuf_num++));
            sinMropeHUb[1] =
                reinterpret_cast<__ubuf__ Dtype *>(cossin_start + cossin_blocksize * (ubuf_num++));
            sinMropeWUb[0] =
                reinterpret_cast<__ubuf__ Dtype *>(cossin_start + cossin_blocksize * (ubuf_num++));
            sinMropeWUb[1] =
                reinterpret_cast<__ubuf__ Dtype *>(cossin_start + cossin_blocksize * (ubuf_num++));
        }
        cossin_start += ubuf_num * cossin_blocksize;
    }

    __ubuf__ Dtype *queryCalcDtypeUb, *keyCalcDtypeUb;
    __ubuf__ float *queryFp32Ub[PINGPONG_BUF_NUM], *keyFp32Ub[PINGPONG_BUF_NUM];
    __ubuf__ float *cosFp32Ub[PINGPONG_BUF_NUM], *sinFp32Ub[PINGPONG_BUF_NUM];
    __ubuf__ float *cosFp32MropeHUb[PINGPONG_BUF_NUM], *cosFp32MropeWUb[PINGPONG_BUF_NUM];
    __ubuf__ float *sinFp32MropeHUb[PINGPONG_BUF_NUM], *sinFp32MropeWUb[PINGPONG_BUF_NUM];
    __ubuf__ float *queryCalcFp32Ub, *keyCalcFp32Ub;
    uint32_t queryCalcElems = 0, keyCalcElems = 0;
    uint32_t cossinF32Elems = 0;

    uint32_t calcbuf_start = ROUND_UP(cossin_start, BLOCK_SIZE);
    if constexpr (COSSIN_FP32 || std::is_same_v<Dtype, bfloat16_t>) {
        // fp32 rotation pipeline: legacy bf16 round-trip emulation, or any
        // Dtype with a fp32 cossin cache. The fp32 cos/sin rows are the direct
        // GM staging targets in fp32 mode, else the vconv targets of the
        // staged Dtype rows.
        uint32_t q_fp32_blocksize = ROUND_UP(q_size * sizeof(float), BLOCK_SIZE);
        uint32_t kv_fp32_blocksize = ROUND_UP(kv_size * sizeof(float), BLOCK_SIZE);
        uint32_t cossin_fp32_blocksize = ROUND_UP(rot_dim * sizeof(float), BLOCK_SIZE);
        cossinF32Elems = cossin_fp32_blocksize / sizeof(float);

        queryCalcDtypeUb = reinterpret_cast<__ubuf__ Dtype *>(calcbuf_start);
        calcbuf_start += MAX(q_bytesize, kv_bytesize);
        queryCalcElems = MAX(q_bytesize, kv_bytesize) / sizeof(Dtype);

        {
            int ubuf_num = 0;
            queryFp32Ub[0] =
                reinterpret_cast<__ubuf__ float *>(calcbuf_start + q_fp32_blocksize * (ubuf_num++));
            queryFp32Ub[1] =
                reinterpret_cast<__ubuf__ float *>(calcbuf_start + q_fp32_blocksize * (ubuf_num++));
            calcbuf_start += ubuf_num * q_fp32_blocksize;
        }
        {
            int ubuf_num = 0;
            keyFp32Ub[0] = reinterpret_cast<__ubuf__ float *>(calcbuf_start +
                                                              kv_fp32_blocksize * (ubuf_num++));
            keyFp32Ub[1] = reinterpret_cast<__ubuf__ float *>(calcbuf_start +
                                                              kv_fp32_blocksize * (ubuf_num++));
            calcbuf_start += ubuf_num * kv_fp32_blocksize;
        }

        // T-row cos/sin; ubuf_num continues into the mrope rows below (do NOT reset it there — that
        // would alias mrope onto cos/sin and the merge would zero the h/w lanes)
        {
            int ubuf_num = 0;
            cosFp32Ub[0] = reinterpret_cast<__ubuf__ float *>(calcbuf_start +
                                                              cossin_fp32_blocksize * (ubuf_num++));
            cosFp32Ub[1] = reinterpret_cast<__ubuf__ float *>(calcbuf_start +
                                                              cossin_fp32_blocksize * (ubuf_num++));
            sinFp32Ub[0] = reinterpret_cast<__ubuf__ float *>(calcbuf_start +
                                                              cossin_fp32_blocksize * (ubuf_num++));
            sinFp32Ub[1] = reinterpret_cast<__ubuf__ float *>(calcbuf_start +
                                                              cossin_fp32_blocksize * (ubuf_num++));
            if (pos_dim > 1) {
                cosFp32MropeHUb[0] = reinterpret_cast<__ubuf__ float *>(
                    calcbuf_start + cossin_fp32_blocksize * (ubuf_num++));
                cosFp32MropeHUb[1] = reinterpret_cast<__ubuf__ float *>(
                    calcbuf_start + cossin_fp32_blocksize * (ubuf_num++));
                cosFp32MropeWUb[0] = reinterpret_cast<__ubuf__ float *>(
                    calcbuf_start + cossin_fp32_blocksize * (ubuf_num++));
                cosFp32MropeWUb[1] = reinterpret_cast<__ubuf__ float *>(
                    calcbuf_start + cossin_fp32_blocksize * (ubuf_num++));
                sinFp32MropeHUb[0] = reinterpret_cast<__ubuf__ float *>(
                    calcbuf_start + cossin_fp32_blocksize * (ubuf_num++));
                sinFp32MropeHUb[1] = reinterpret_cast<__ubuf__ float *>(
                    calcbuf_start + cossin_fp32_blocksize * (ubuf_num++));
                sinFp32MropeWUb[0] = reinterpret_cast<__ubuf__ float *>(
                    calcbuf_start + cossin_fp32_blocksize * (ubuf_num++));
                sinFp32MropeWUb[1] = reinterpret_cast<__ubuf__ float *>(
                    calcbuf_start + cossin_fp32_blocksize * (ubuf_num++));
            }
            calcbuf_start += ubuf_num * cossin_fp32_blocksize;
        }

        queryCalcFp32Ub = reinterpret_cast<__ubuf__ float *>(calcbuf_start);
        keyCalcFp32Ub = reinterpret_cast<__ubuf__ float *>(calcbuf_start + q_fp32_blocksize);
        calcbuf_start += (q_fp32_blocksize + kv_fp32_blocksize);

        // round-trip tmp; only written by the legacy bf16 path
        keyCalcDtypeUb = queryCalcDtypeUb;
        keyCalcElems = queryCalcElems;
    } else {
        // [LEGACY fp16 direct math] TODO(deprecate-isFp32)
        queryCalcDtypeUb = reinterpret_cast<__ubuf__ Dtype *>(calcbuf_start);
        keyCalcDtypeUb = reinterpret_cast<__ubuf__ Dtype *>(calcbuf_start + q_bytesize);
        calcbuf_start += 2 * q_bytesize;
        queryCalcElems = q_size;
        keyCalcElems = kv_size;
    }

    // pos and slot
    uint32_t params_start = calcbuf_start;
    assert(params_start <= UB_SIZE);  // UB_SIZE - params_start below must not underflow
    // Round down to a multiple of 8 tokens (never round up; may cause ubuf overflow)
    uint32_t iter_posslot_num = ROUND_DOWN(UB_SIZE - params_start, pos_dim * BLOCK_SIZE) /
                                (sizeof(uint64_t) * pos_dim + sizeof(uint32_t));
    iter_posslot_num = MIN(ROUND_DOWN(iter_posslot_num, BLOCK_SIZE / sizeof(uint32_t)), num_tokens);
    assert(iter_posslot_num > 0);
    uint32_t posslot_iters = DIV_ROUND_UP(num_tokens, iter_posslot_num);

    uint32_t pos_size = ROUND_UP(iter_posslot_num * sizeof(uint64_t), BLOCK_SIZE);
    uint32_t slot_size = ROUND_UP(iter_posslot_num * sizeof(uint32_t), BLOCK_SIZE);
    __ubuf__ int64_t *posUb = reinterpret_cast<__ubuf__ int64_t *>(params_start);
    __ubuf__ int64_t *posHUbt, *posWUbt;
    if (pos_dim > 1) {
        posHUbt = reinterpret_cast<__ubuf__ int64_t *>(params_start + pos_size);
        posWUbt = reinterpret_cast<__ubuf__ int64_t *>(params_start + 2 * pos_size);
    }
    __ubuf__ int32_t *slotUb =
        reinterpret_cast<__ubuf__ int32_t *>(params_start + pos_dim * pos_size);
    const uint32_t posElems = pos_size / sizeof(int64_t);
    const uint32_t slotElems = slot_size / sizeof(int32_t);

    uint64_t q_repeat;
    if constexpr (COSSIN_FP32 || std::is_same_v<Dtype, bfloat16_t>) {
        q_repeat = DIV_ROUND_UP(q_size, VECTOR_MAX_NUM_OF_FP32);
    } else {
        q_repeat = DIV_ROUND_UP(q_size, VECTOR_MAX_NUM_OF_FP16);
    }

    uint64_t lenBurst_q = DIV_ROUND_UP(q_bytesize, BLOCK_SIZE);
    uint64_t lenBurst_kv = DIV_ROUND_UP(kv_bytesize, BLOCK_SIZE);
    uint64_t lenBurst_cossin =
        DIV_ROUND_UP(embed_dim * (COSSIN_FP32 ? sizeof(float) : sizeof(Dtype)), BLOCK_SIZE);  // d/2
    uint64_t lenBurst_pos = DIV_ROUND_UP(pos_size, BLOCK_SIZE);
    uint64_t lenBurst_slot = DIV_ROUND_UP(slot_size, BLOCK_SIZE);

    // Burst descriptors: single burst, sid 0, no gaps.
    DataCopyParams qParams(1, lenBurst_q, 0, 0);
    DataCopyParams kvParams(1, lenBurst_kv, 0, 0);
    DataCopyParams cossinParams(1, lenBurst_cossin, 0, 0);
    DataCopyParams posParams(1, lenBurst_pos, 0, 0);
    DataCopyParams slotParams(1, lenBurst_slot, 0, 0);

    uint32_t cos_shift;
    uint32_t sin_shift;
    uint64_t kcache_startidx;
    uint64_t vcache_startidx;
    uint32_t poslot_idx;
    for (uint32_t loop0 = 0; loop0 < posslot_iters; loop0 += 1) {
        uint32_t processed_num_tokens = loop0 * iter_posslot_num;
        if (loop0 == posslot_iters - 1) {
            iter_posslot_num = num_tokens - processed_num_tokens;
            lenBurst_pos = DIV_ROUND_UP(iter_posslot_num * sizeof(uint64_t), BLOCK_SIZE);
            lenBurst_slot = DIV_ROUND_UP(iter_posslot_num * sizeof(uint32_t), BLOCK_SIZE);
            // Tail iteration: only the burst length shrinks.
            posParams.blockLen = lenBurst_pos;
            slotParams.blockLen = lenBurst_slot;
        }
        // copy positions and slotmapping
        DataCopy(UbView(posUb, posElems), GmView(positionsGm + processed_num_tokens), posParams);
        if (pos_dim > 1) {
            // mrope rows are contiguous runs; only the row-to-row jump uses the dim-0 pitch
            DataCopy(UbView(posHUbt, posElems),
                     GmView(positionsGm + processed_num_tokens + positions_stride), posParams);
            DataCopy(UbView(posWUbt, posElems),
                     GmView(positionsGm + processed_num_tokens + 2 * (uint64_t)positions_stride),
                     posParams);
        }
        DataCopy(UbView(slotUb, slotElems), GmView(slotMappingGm + processed_num_tokens),
                 slotParams);
        PipeBarrier<PIPE_ALL>();

        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        key_cache_stride = MAX(key_cache_stride, block_size * kv_size);
        value_cache_stride = MAX(value_cache_stride, block_size * kv_size);
        for (uint32_t loop1 = (block_idx + processed_num_tokens), ping = 1;
             loop1 < (processed_num_tokens + iter_posslot_num); loop1 += block_num) {
            auto event_id = ping == 1 ? EVENT_ID0 : EVENT_ID1;
            poslot_idx = loop1 - processed_num_tokens;

            // qkv
            __gm__ Dtype *gm_query = queryGm + (uint64_t)loop1 * query_stride;
            __gm__ Dtype *gm_key = keyGm + (uint64_t)loop1 * key_stride;
            __gm__ Dtype *gm_value = valueGm + (uint64_t)loop1 * value_stride;
            // cossin (row = [cos(d/2) | sin(d/2)]; element offsets are dtype-independent)
            // Raw UB derefs: the PIPE_ALL barrier above orders the MTE2 window loads.
            cos_shift = (uint32_t)(*(posUb + poslot_idx) * rot_dim);
            sin_shift = cos_shift + embed_dim;
            // slot: flat slot = block * block_size + offsetInBlock
            uint64_t slot_idx = (uint64_t)(*(slotUb + poslot_idx));
            kcache_startidx =
                slot_idx / block_size * key_cache_stride + slot_idx % block_size * kv_size;
            vcache_startidx =
                slot_idx / block_size * value_cache_stride + slot_idx % block_size * kv_size;
            __gm__ Dtype *gm_kcache = keyCacheGm + kcache_startidx;
            __gm__ Dtype *gm_vcache = valueCacheGm + vcache_startidx;

            SetFlag<HardEvent::S_MTE2>(event_id);
            WaitFlag<HardEvent::S_MTE2>(event_id);

            WaitFlag<HardEvent::MTE3_MTE2>(event_id);
            // cache value
            DataCopy(UbView(valueDtypeUb[event_id], kvElems), GmView(gm_value), kvParams);
            SetFlag<HardEvent::MTE2_MTE3>(event_id);
            WaitFlag<HardEvent::MTE2_MTE3>(event_id);
            DataCopy(GmView(gm_vcache), UbView(valueDtypeUb[event_id], kvElems), kvParams);

            if constexpr (COSSIN_FP32) {
                // copy fp32 cos and sin, repeat for d/2
                DataCopy(UbView(cosFp32Ub[event_id], cossinF32Elems),
                         GmView(cossinF32Gm + cos_shift), cossinParams);
                DataCopy(UbView(cosFp32Ub[event_id], cossinF32Elems)[embed_dim],
                         GmView(cossinF32Gm + cos_shift), cossinParams);
                DataCopy(UbView(sinFp32Ub[event_id], cossinF32Elems),
                         GmView(cossinF32Gm + sin_shift), cossinParams);
                DataCopy(UbView(sinFp32Ub[event_id], cossinF32Elems)[embed_dim],
                         GmView(cossinF32Gm + sin_shift), cossinParams);
                SetFlag<HardEvent::MTE2_V>(event_id);
                WaitFlag<HardEvent::MTE2_V>(event_id);
                if (pos_dim > 1) {
                    // Raw UB derefs: the PIPE_ALL barrier above orders the MTE2 window loads.
                    uint32_t cos_h_shift = (uint32_t)(*(posHUbt + poslot_idx) * rot_dim);
                    uint32_t sin_h_shift = cos_h_shift + embed_dim;
                    uint32_t cos_w_shift = (uint32_t)(*(posWUbt + poslot_idx) * rot_dim);
                    uint32_t sin_w_shift = cos_w_shift + embed_dim;
                    DataCopy(UbView(cosFp32MropeHUb[event_id], cossinF32Elems),
                             GmView(cossinF32Gm + cos_h_shift), cossinParams);
                    DataCopy(UbView(sinFp32MropeHUb[event_id], cossinF32Elems),
                             GmView(cossinF32Gm + sin_h_shift), cossinParams);
                    DataCopy(UbView(cosFp32MropeWUb[event_id], cossinF32Elems),
                             GmView(cossinF32Gm + cos_w_shift), cossinParams);
                    DataCopy(UbView(sinFp32MropeWUb[event_id], cossinF32Elems),
                             GmView(cossinF32Gm + sin_w_shift), cossinParams);
                    SetFlag<HardEvent::MTE2_V>(event_id);
                    WaitFlag<HardEvent::MTE2_V>(event_id);
                }
            } else {
                // copy cos and sin, repeat for d/2
                DataCopy(UbView(cosDtypeUb[event_id], cossin_elems),
                         GmView(cossinDtypeGm + cos_shift), cossinParams);
                DataCopy(UbView(cosDtypeUb[event_id], cossin_elems)[embed_dim],
                         GmView(cossinDtypeGm + cos_shift), cossinParams);
                DataCopy(UbView(sinDtypeUb[event_id], cossin_elems),
                         GmView(cossinDtypeGm + sin_shift), cossinParams);
                DataCopy(UbView(sinDtypeUb[event_id], cossin_elems)[embed_dim],
                         GmView(cossinDtypeGm + sin_shift), cossinParams);
                SetFlag<HardEvent::MTE2_V>(event_id);
                WaitFlag<HardEvent::MTE2_V>(event_id);
                if constexpr (std::is_same<Dtype, bfloat16_t>::value) {
                    // staged T-row cossin -> fp32 for the cast pipeline; Level-0
                    // repeats keep the envelope (block-rounded, not exact rot_dim)
                    // under the pinned full mask.
                    Cast<float, Dtype, false>(
                        UbView(sinFp32Ub[event_id], cossinF32Elems),
                        UbView(sinDtypeUb[event_id], cossin_elems), RoundMode::CAST_NONE, fullMask,
                        (uint8_t)DIV_ROUND_UP(rot_dim * sizeof(float), VECTOR_MAX_BYTESIZE),
                        UnaryRepeatParams(1, 1, 8, 4));
                    Cast<float, Dtype, false>(
                        UbView(cosFp32Ub[event_id], cossinF32Elems),
                        UbView(cosDtypeUb[event_id], cossin_elems), RoundMode::CAST_NONE, fullMask,
                        (uint8_t)DIV_ROUND_UP(rot_dim * sizeof(float), VECTOR_MAX_BYTESIZE),
                        UnaryRepeatParams(1, 1, 8, 4));
                    PipeBarrier<PIPE_V>();
                }
                if (pos_dim > 1) {
                    // Raw UB derefs: the PIPE_ALL barrier above orders the MTE2 window loads.
                    uint32_t cos_h_shift = (uint32_t)(*(posHUbt + poslot_idx) * rot_dim);
                    uint32_t sin_h_shift = cos_h_shift + embed_dim;
                    uint32_t cos_w_shift = (uint32_t)(*(posWUbt + poslot_idx) * rot_dim);
                    uint32_t sin_w_shift = cos_w_shift + embed_dim;
                    DataCopy(UbView(cosMropeHUb[event_id], cossin_elems),
                             GmView(cossinDtypeGm + cos_h_shift), cossinParams);
                    DataCopy(UbView(sinMropeHUb[event_id], cossin_elems),
                             GmView(cossinDtypeGm + sin_h_shift), cossinParams);
                    DataCopy(UbView(cosMropeWUb[event_id], cossin_elems),
                             GmView(cossinDtypeGm + cos_w_shift), cossinParams);
                    DataCopy(UbView(sinMropeWUb[event_id], cossin_elems),
                             GmView(cossinDtypeGm + sin_w_shift), cossinParams);
                    SetFlag<HardEvent::MTE2_V>(event_id);
                    WaitFlag<HardEvent::MTE2_V>(event_id);
                    if constexpr (std::is_same<Dtype, bfloat16_t>::value) {
                        // Level-0 repeats keep the envelope: one repeat covers
                        // VECTOR_MAX_NUM_OF_FP32 lanes even when embed_dim is
                        // smaller, under the pinned full mask.
                        Cast<float, Dtype, false>(
                            UbView(cosFp32MropeHUb[event_id], cossinF32Elems),
                            UbView(cosMropeHUb[event_id], cossin_elems), RoundMode::CAST_NONE,
                            fullMask,
                            (uint8_t)DIV_ROUND_UP(embed_dim * sizeof(float), VECTOR_MAX_BYTESIZE),
                            UnaryRepeatParams(1, 1, 8, 4));
                        Cast<float, Dtype, false>(
                            UbView(sinFp32MropeHUb[event_id], cossinF32Elems),
                            UbView(sinMropeHUb[event_id], cossin_elems), RoundMode::CAST_NONE,
                            fullMask,
                            (uint8_t)DIV_ROUND_UP(embed_dim * sizeof(float), VECTOR_MAX_BYTESIZE),
                            UnaryRepeatParams(1, 1, 8, 4));
                        Cast<float, Dtype, false>(
                            UbView(cosFp32MropeWUb[event_id], cossinF32Elems),
                            UbView(cosMropeWUb[event_id], cossin_elems), RoundMode::CAST_NONE,
                            fullMask,
                            (uint8_t)DIV_ROUND_UP(embed_dim * sizeof(float), VECTOR_MAX_BYTESIZE),
                            UnaryRepeatParams(1, 1, 8, 4));
                        Cast<float, Dtype, false>(
                            UbView(sinFp32MropeWUb[event_id], cossinF32Elems),
                            UbView(sinMropeWUb[event_id], cossin_elems), RoundMode::CAST_NONE,
                            fullMask,
                            (uint8_t)DIV_ROUND_UP(embed_dim * sizeof(float), VECTOR_MAX_BYTESIZE),
                            UnaryRepeatParams(1, 1, 8, 4));
                    }
                    PipeBarrier<PIPE_V>();
                }
            }

            if constexpr (!COSSIN_FP32 && !std::is_same_v<Dtype, bfloat16_t>) {
                // [LEGACY fp16 direct math] TODO(deprecate-isFp32)
                calc_cossin(GmView(gm_key), UbView(keyDtypeUb[event_id], kvElems),
                            UbView(keyCalcDtypeUb, keyCalcElems),
                            UbView(sinDtypeUb[event_id], cossin_elems),
                            UbView(cosDtypeUb[event_id], cossin_elems),
                            UbView(sinMropeHUb[event_id], cossin_elems),
                            UbView(cosMropeHUb[event_id], cossin_elems),
                            UbView(sinMropeWUb[event_id], cossin_elems),
                            UbView(cosMropeWUb[event_id], cossin_elems), embed_dim, rot_dim,
                            event_id, num_kv_heads, head_size, pos_dim, mrope_mask_h, mrope_mask_w,
                            kvParams);
            } else {
                calc_cossin_cast<Dtype, COSSIN_FP32>(
                    GmView(gm_key), UbView(keyDtypeUb[event_id], kvElems),
                    UbView(queryCalcDtypeUb, queryCalcElems), UbView(keyFp32Ub[event_id], kvElems),
                    UbView(keyCalcFp32Ub, kvElems), UbView(sinFp32Ub[event_id], cossinF32Elems),
                    UbView(cosFp32Ub[event_id], cossinF32Elems),
                    UbView(sinFp32MropeHUb[event_id], cossinF32Elems),
                    UbView(cosFp32MropeHUb[event_id], cossinF32Elems),
                    UbView(sinFp32MropeWUb[event_id], cossinF32Elems),
                    UbView(cosFp32MropeWUb[event_id], cossinF32Elems), embed_dim, rot_dim, event_id,
                    num_kv_heads, head_size, pos_dim, mrope_mask_h, mrope_mask_w, kvParams);
                if constexpr (COSSIN_FP32) {
                    // Single final rounding of the rotated key, ConvertOutput
                    // semantics kept inline: fp32->fp16 CAST_NONE, fp32->bf16
                    // CAST_RINT - the same round-to-nearest-even (CANN RoundMode
                    // doc); the spelling split exists because dav_c220 implements
                    // CAST_NONE only for the f32->fp16 pair. Level-0 repeats keep
                    // the envelope under the pinned full mask (calc_cossin_cast
                    // restores it on exit).
                    if constexpr (std::is_same_v<Dtype, float16_t>) {
                        Cast<Dtype, float, false>(
                            UbView(keyDtypeUb[event_id], kvElems),
                            UbView(keyFp32Ub[event_id], kvElems), RoundMode::CAST_NONE, fullMask,
                            (uint8_t)DIV_ROUND_UP(kv_size * sizeof(float), VECTOR_MAX_BYTESIZE),
                            UnaryRepeatParams(1, 1, 4, 8));
                    } else {
                        Cast<Dtype, float, false>(
                            UbView(keyDtypeUb[event_id], kvElems),
                            UbView(keyFp32Ub[event_id], kvElems), RoundMode::CAST_RINT, fullMask,
                            (uint8_t)DIV_ROUND_UP(kv_size * sizeof(float), VECTOR_MAX_BYTESIZE),
                            UnaryRepeatParams(1, 1, 4, 8));
                    }
                    PipeBarrier<PIPE_V>();
                }
            }
            SetFlag<HardEvent::V_MTE3>(event_id);
            WaitFlag<HardEvent::V_MTE3>(event_id);

            // Update key and cache key
            DataCopy(GmView(gm_key), UbView(keyDtypeUb[event_id], kvElems), kvParams);
            DataCopy(GmView(gm_kcache), UbView(keyDtypeUb[event_id], kvElems), kvParams);

            if constexpr (!COSSIN_FP32 && !std::is_same_v<Dtype, bfloat16_t>) {
                // [LEGACY fp16 direct math] TODO(deprecate-isFp32)
                calc_cossin(GmView(gm_query), UbView(queryDtypeUb[event_id], qElems),
                            UbView(queryCalcDtypeUb, queryCalcElems),
                            UbView(sinDtypeUb[event_id], cossin_elems),
                            UbView(cosDtypeUb[event_id], cossin_elems),
                            UbView(sinMropeHUb[event_id], cossin_elems),
                            UbView(cosMropeHUb[event_id], cossin_elems),
                            UbView(sinMropeWUb[event_id], cossin_elems),
                            UbView(cosMropeWUb[event_id], cossin_elems), embed_dim, rot_dim,
                            event_id, num_heads, head_size, pos_dim, mrope_mask_h, mrope_mask_w,
                            qParams);
                // Level-0 repeats keep the envelope: q_repeat repeats of full
                // VECTOR_MAX_NUM_OF_FP16 lanes under the pinned full mask
                // (calc_cossin restores it on exit).
                Muls<Dtype, false>(UbView(queryDtypeUb[event_id], qElems),
                                   UbView(queryDtypeUb[event_id], qElems), scale, fullMask,
                                   (uint8_t)q_repeat, UnaryRepeatParams(1, 1, 8, 8));
                PipeBarrier<PIPE_V>();
            } else {
                calc_cossin_cast<Dtype, COSSIN_FP32>(
                    GmView(gm_query), UbView(queryDtypeUb[event_id], qElems),
                    UbView(queryCalcDtypeUb, queryCalcElems), UbView(queryFp32Ub[event_id], qElems),
                    UbView(queryCalcFp32Ub, qElems), UbView(sinFp32Ub[event_id], cossinF32Elems),
                    UbView(cosFp32Ub[event_id], cossinF32Elems),
                    UbView(sinFp32MropeHUb[event_id], cossinF32Elems),
                    UbView(cosFp32MropeHUb[event_id], cossinF32Elems),
                    UbView(sinFp32MropeWUb[event_id], cossinF32Elems),
                    UbView(cosFp32MropeWUb[event_id], cossinF32Elems), embed_dim, rot_dim, event_id,
                    num_heads, head_size, pos_dim, mrope_mask_h, mrope_mask_w, qParams);
                if constexpr (COSSIN_FP32) {
                    // fp32 scale, then the single final rounding back to Dtype
                    Muls<float, false>(UbView(queryFp32Ub[event_id], qElems),
                                       UbView(queryFp32Ub[event_id], qElems), scale_fp32, fullMask,
                                       (uint8_t)q_repeat, UnaryRepeatParams(1, 1, 8, 8));
                    PipeBarrier<PIPE_V>();
                    if constexpr (std::is_same_v<Dtype, float16_t>) {
                        Cast<Dtype, float, false>(UbView(queryDtypeUb[event_id], qElems),
                                                  UbView(queryFp32Ub[event_id], qElems),
                                                  RoundMode::CAST_NONE, fullMask, (uint8_t)q_repeat,
                                                  UnaryRepeatParams(1, 1, 4, 8));
                    } else {
                        Cast<Dtype, float, false>(UbView(queryDtypeUb[event_id], qElems),
                                                  UbView(queryFp32Ub[event_id], qElems),
                                                  RoundMode::CAST_RINT, fullMask, (uint8_t)q_repeat,
                                                  UnaryRepeatParams(1, 1, 4, 8));
                    }
                    PipeBarrier<PIPE_V>();
                } else {
                    // [LEGACY bf16] re-expand the rounded rotation, scale in
                    // fp32, round again (torch_npu per-op parity)
                    Cast<float, Dtype, false>(UbView(queryFp32Ub[event_id], qElems),
                                              UbView(queryDtypeUb[event_id], qElems),
                                              RoundMode::CAST_NONE, fullMask, (uint8_t)q_repeat,
                                              UnaryRepeatParams(1, 1, 8, 4));
                    PipeBarrier<PIPE_V>();
                    Muls<float, false>(UbView(queryFp32Ub[event_id], qElems),
                                       UbView(queryFp32Ub[event_id], qElems), scale_fp32, fullMask,
                                       (uint8_t)q_repeat, UnaryRepeatParams(1, 1, 8, 8));
                    PipeBarrier<PIPE_V>();
                    Cast<Dtype, float, false>(UbView(queryDtypeUb[event_id], qElems),
                                              UbView(queryFp32Ub[event_id], qElems),
                                              RoundMode::CAST_RINT, fullMask, (uint8_t)q_repeat,
                                              UnaryRepeatParams(1, 1, 4, 8));
                    PipeBarrier<PIPE_V>();
                }
            }
            SetFlag<HardEvent::V_MTE3>(event_id);
            WaitFlag<HardEvent::V_MTE3>(event_id);
            DataCopy(GmView(gm_query), UbView(queryDtypeUb[event_id], qElems), qParams);

            SetFlag<HardEvent::MTE3_MTE2>(event_id);
            ping = 1 - ping;
        }
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    }

    PipeBarrier<PIPE_ALL>();
}

#define ROPEANDCACHE_FUNC_DEFINE(dtype)                                                            \
    extern "C" __global__ __aicore__ void rope_and_cache_##dtype(                                  \
        GM_ADDR positions, GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR cossinCache,         \
        GM_ADDR keyCache, GM_ADDR valueCache, GM_ADDR slotMapping, uint32_t positionsStride,       \
        uint32_t keyCacheStride, uint32_t valueCacheStride, uint32_t numTokens, uint32_t rotDim,   \
        uint32_t queryStride, uint32_t keyStride, uint32_t valueStride, uint32_t numHeads,         \
        uint32_t numKVHeads, uint32_t headDim, uint32_t blockSize, float scaleIn,                  \
        uint64_t mropeMaskH, uint64_t mropeMaskW, bool cossinInFp32)                               \
    {                                                                                              \
        if (cossinInFp32) {                                                                        \
            rope_and_cache<dtype, true>(positions, query, key, value, cossinCache, keyCache,       \
                                        valueCache, slotMapping, positionsStride, keyCacheStride,  \
                                        valueCacheStride, numTokens, rotDim, queryStride,          \
                                        keyStride, valueStride, numHeads, numKVHeads, headDim,     \
                                        blockSize, scaleIn, mropeMaskH, mropeMaskW);               \
        } else {                                                                                   \
            rope_and_cache<dtype, false>(positions, query, key, value, cossinCache, keyCache,      \
                                         valueCache, slotMapping, positionsStride, keyCacheStride, \
                                         valueCacheStride, numTokens, rotDim, queryStride,         \
                                         keyStride, valueStride, numHeads, numKVHeads, headDim,    \
                                         blockSize, scaleIn, mropeMaskH, mropeMaskW);              \
        }                                                                                          \
    }
#else
#define ROPEANDCACHE_FUNC_DEFINE(dtype)                                                          \
    extern "C" __global__ __aicore__ void rope_and_cache_##dtype(                                \
        GM_ADDR positions, GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR cossinCache,       \
        GM_ADDR keyCache, GM_ADDR valueCache, GM_ADDR slotMapping, uint32_t positionsStride,     \
        uint32_t keyCacheStride, uint32_t valueCacheStride, uint32_t numTokens, uint32_t rotDim, \
        uint32_t queryStride, uint32_t keyStride, uint32_t valueStride, uint32_t numHeads,       \
        uint32_t numKVHeads, uint32_t headDim, uint32_t blockSize, float scaleIn,                \
        uint64_t mropeMaskH, uint64_t mropeMaskW, bool cossinInFp32)                             \
    {                                                                                            \
    }
#endif
