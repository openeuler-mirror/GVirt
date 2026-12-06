/*
 * Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
 */
#pragma once
#include "kernel_operator.h"
#include "kernel_macro.h"

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
template <typename SrcType, typename TarType>
__aicore__ void cast_kernel(GM_ADDR x, GM_ADDR y, uint32_t length)
{
    SetAtomicNone();
    // Mask-mode pin: the tile-loop Cast calls below run as Level-0
    // isSetMask=false forms that read this full mask instead of re-emitting
    // mask state per call.
    set_mask_norm();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);

    uint32_t max_num = MAX_REPEAT_TIMES * VECTOR_MAX_BYTESIZE / sizeof(float);
    // Two UB segments: t1 stages the source, t2 holds the converted result. The
    // segments stay raw __ubuf__ pointers; each direction reinterprets them to its
    // own dtype at the use sites and binds a constant-position view (kernel_macro.h
    // UbView). The GM operands keep their raw __gm__ pointers with GmView addressing.
    __ubuf__ uint8_t *t1 = reinterpret_cast<__ubuf__ uint8_t *>((uintptr_t)0);
    __ubuf__ uint8_t *t2 = reinterpret_cast<__ubuf__ uint8_t *>(
        (uintptr_t)(max_num *
                    ((std::is_same<SrcType, bfloat16_t>::value) ? sizeof(__bf16) : sizeof(float))));

    // tile_size must align to 32B in output granularity; unaligned interior splits make the
    // block-rounded GM write spill stale UB tail lanes into the next core's region (16B corruption)
    uint32_t elem_per_blk = BLOCK_SIZE / sizeof(TarType);
    uint32_t tile_size = length <= max_num * block_num ? DIV_ROUND_UP(length, block_num) : max_num;
    tile_size = DIV_ROUND_UP(tile_size, elem_per_blk) * elem_per_blk;
    uint32_t process_num = DIV_ROUND_UP(length, tile_size);

    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    for (uint32_t process = block_idx; process < process_num; process += uint32_t(block_num)) {
        uint32_t actual_len =
            length - process * tile_size >= tile_size ? tile_size : length - process * tile_size;
        // The cast spans the full repeat envelope (cast_repeat x 64 fp32 lanes
        // per 256B repeat), not the exact actual_len: the block-rounded GM store
        // carries t2 tail lanes beyond actual_len out to GM, and those lanes must
        // hold converted results of loaded data (the S4 regression case relies on
        // this).
        uint32_t cast_repeat = DIV_ROUND_UP(actual_len * sizeof(float), VECTOR_MAX_BYTESIZE);
        // bf16 > fp32
        if ((std::is_same<SrcType, bfloat16_t>::value) && (std::is_same<TarType, float>::value)) {
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            DataCopy(
                UbView(reinterpret_cast<__ubuf__ bfloat16_t *>(t1), max_num),
                GmView((__gm__ bfloat16_t *)x + process * tile_size),
                DataCopyParams(1, DIV_ROUND_UP(actual_len * sizeof(__bf16), BLOCK_SIZE), 0, 0));
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            // Level-0 isSetMask=false: reads the pinned full mask instead of
            // the count form's per-call set_mask_count + set_vector_mask +
            // full-mask restore.
            Cast<float, bfloat16_t, false>(
                UbView(reinterpret_cast<__ubuf__ float *>(t2), max_num),
                UbView(reinterpret_cast<__ubuf__ bfloat16_t *>(t1), max_num), RoundMode::CAST_NONE,
                (uint64_t)-1, (uint8_t)cast_repeat, UnaryRepeatParams(1, 1, 8, 4));
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);

            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

            DataCopy(GmView((__gm__ float *)y + process * tile_size),
                     UbView(reinterpret_cast<__ubuf__ float *>(t2), max_num),
                     DataCopyParams(1, DIV_ROUND_UP(actual_len * sizeof(float), BLOCK_SIZE), 0, 0));
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        }

        // fp32 > bf16
        // fp32->bf16 vconv over-reads UB past the GM->UB load; the garbage bf16 would reach
        // GM whenever the load (ceil-to-8 fp32) is smaller than the block-aligned write
        // (ceil-to-16 bf16) — i.e. actual_len mod 16 in (0,8]. Load the bf16-block-aligned fp32
        // count so the garbage lands past the write boundary; a no-op (same block count) for
        // actual_len mod 16 in (8,16] or ==0, keeping already-correct cases byte-identical.
        if ((std::is_same<SrcType, float>::value) && (std::is_same<TarType, bfloat16_t>::value)) {
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            DataCopy(
                UbView(reinterpret_cast<__ubuf__ float *>(t1), max_num),
                GmView((__gm__ float *)x + process * tile_size),
                DataCopyParams(1, 2 * DIV_ROUND_UP(actual_len * sizeof(__bf16), BLOCK_SIZE), 0, 0));
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            Cast<bfloat16_t, float, false>(
                UbView(reinterpret_cast<__ubuf__ bfloat16_t *>(t2), max_num),
                UbView(reinterpret_cast<__ubuf__ float *>(t1), max_num), RoundMode::CAST_RINT,
                (uint64_t)-1, (uint8_t)cast_repeat, UnaryRepeatParams(1, 1, 4, 8));
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);

            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

            DataCopy(
                GmView((__gm__ bfloat16_t *)y + process * tile_size),
                UbView(reinterpret_cast<__ubuf__ bfloat16_t *>(t2), max_num),
                DataCopyParams(1, DIV_ROUND_UP(actual_len * sizeof(__bf16), BLOCK_SIZE), 0, 0));
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        }
    }
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    PipeBarrier<PIPE_ALL>();
}

#define CAST_FUNC_DEFINE(SrcType, TarType)                                                 \
    extern "C" __global__ __aicore__ void cast_##SrcType##_##TarType(GM_ADDR x, GM_ADDR y, \
                                                                     uint32_t length)      \
    {                                                                                      \
        cast_kernel<SrcType, TarType>(x, y, length);                                       \
    }
#else
#define CAST_FUNC_DEFINE(SrcType, TarType)                                                 \
    extern "C" __global__ __aicore__ void cast_##SrcType##_##TarType(GM_ADDR x, GM_ADDR y, \
                                                                     uint32_t length)      \
    {                                                                                      \
    }
#endif
