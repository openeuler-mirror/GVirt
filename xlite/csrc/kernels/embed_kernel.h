/*
 * Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
 */
#pragma once
#include "kernel_operator.h"
#include "kernel_macro.h"

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
template <typename Dtype>
__aicore__ void embed_kernel(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t dim, uint32_t batch_size,
                             uint32_t emb_start_idx, uint32_t emb_end_idx, uint32_t tp_size)
{
    SetAtomicNone();
    set_mask_norm();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);

    GlobalTensor<Dtype> xGm;
    GlobalTensor<uint32_t> yGm;
    GlobalTensor<Dtype> zGm;
    xGm.SetGlobalBuffer((__gm__ Dtype *)x);
    yGm.SetGlobalBuffer((__gm__ uint32_t *)y);
    zGm.SetGlobalBuffer((__gm__ Dtype *)z);
    // UB layout (dim elements each): [zero template | staging ping | staging
    // pong]. Rows are gathered by token id, so per-row transfers cannot be
    // merged; the win comes from pipelining: the MTE2 read of row i+1 into one
    // staging half overlaps the MTE3 write of row i from the other half. The
    // previous implementation fenced PIPE_ALL between every row's read and
    // write, serializing the copy engine phases row by row.
    // Capacity (3 * dim elements <= EMBED_UB_BUDGET, the shared kernel_param.h
    // constant equal to this arch's UB_SIZE) and dim % 16 == 0 are enforced
    // host-side in XliteOpEmbed; the assert below is debug-only (NDEBUG compiles
    // it out), so the host check is the real guard. Kernel and host assert the
    // same single constant, so the two checks cannot drift apart.
    assert((uint64_t)dim * 3 * sizeof(Dtype) <= EMBED_UB_BUDGET && dim % 16 == 0);
    // LocalTensors bind raw UB offsets directly via the 3-arg ctor (no TPipe
    // allocation).
    LocalTensor<Dtype> zeroUb(TPosition::VECCALC, 0, dim);
    LocalTensor<Dtype> stageUb[2] = {
        LocalTensor<Dtype>(TPosition::VECCALC, dim * 2, dim),
        LocalTensor<Dtype>(TPosition::VECCALC, dim * 4, dim),
    };
    int start = GetBlockIdx();
    // Each row transfer is dim elements (dim * sizeof(Dtype) bytes, a 32B
    // multiple by the dim % 16 == 0 invariant).
    uint32_t copyCount = dim;
    // dupCount rounds down to whole repeats; tail lanes past the dup stay
    // uninitialized and are still written out by the row copy.
    uint32_t dupCount = dim / VECTOR_MAX_NUM_OF_FP16 * VECTOR_MAX_NUM_OF_FP16;

    if (tp_size > 1) {
        Duplicate(zeroUb, (Dtype)0, static_cast<int32_t>(dupCount));
    }
    // Make the zero template visible to MTE3 once, instead of fencing after
    // every row like the previous per-row pipe_barrier(PIPE_ALL) loop.
    PipeBarrier<PIPE_ALL>();

    // Below a few rows per core the ping-pong flag chain costs more per row
    // than it wins back: there is no subsequent row whose read can overlap
    // the current write, so the loop degenerates to flag overhead on top of
    // the same serialized copy phases. Keep the barrier-per-row loop for that
    // regime (decode batches) and pipeline the rest (prefill / large batches).
    constexpr uint32_t PIPE_MIN_ROWS_PER_CORE = 4;
    if (batch_size < (uint32_t)GetBlockNum() * PIPE_MIN_ROWS_PER_CORE) {
        for (int index = start; index < (int)batch_size; index += GetBlockNum()) {
            uint32_t row = yGm.GetValue(index);
            if ((row >= emb_end_idx) || (row < emb_start_idx)) {
                DataCopy(zGm[(uint64_t)index * dim], zeroUb, copyCount);
            } else {
                DataCopy(stageUb[0], xGm[(uint64_t)(row - emb_start_idx) * dim], copyCount);
                PipeBarrier<PIPE_ALL>();
                DataCopy(zGm[(uint64_t)index * dim], stageUb[0], copyCount);
            }
            PipeBarrier<PIPE_ALL>();
        }
        return;
    }

    // Seed both MTE3->MTE2 flags so each staging half's first wait can consume.
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);

    uint32_t curr = 0;
    bool hasPending = false;
    uint64_t pendIdx = 0;
    for (int index = start; index < (int)batch_size; index += GetBlockNum()) {
        uint32_t row = yGm.GetValue(index);
        if ((row >= emb_end_idx) || (row < emb_start_idx)) {
            // Out-of-range row: write the zero template straight to the output.
            // Disjoint output row and zeroUb is never rewritten after init,
            // so this write is independent of the ping-pong chain.
            DataCopy(zGm[(uint64_t)index * dim], zeroUb, copyCount);
        } else {
            // A staging half is free once the MTE3 write from two rows ago has
            // drained (flag set after that write).
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0 + curr);
            DataCopy(stageUb[curr], xGm[(uint64_t)(row - emb_start_idx) * dim], copyCount);
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0 + curr);
            // Write out the previously staged row while this one is being read.
            if (hasPending) {
                uint32_t wbuf = 1 - curr;
                WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0 + wbuf);
                DataCopy(zGm[pendIdx * dim], stageUb[wbuf], copyCount);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0 + wbuf);
            }
            pendIdx = index;
            hasPending = true;
            curr = 1 - curr;
        }
    }

    // Flush the last staged row.
    if (hasPending) {
        uint32_t wbuf = 1 - curr;
        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0 + wbuf);
        DataCopy(zGm[pendIdx * dim], stageUb[wbuf], copyCount);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0 + wbuf);
    }

    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    PipeBarrier<PIPE_ALL>();
}

#define EMBED_FUNC_DEFINE(dtype)                                                            \
    extern "C" __global__ __aicore__ void embed_kernel_##dtype(                             \
        GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t dim, uint32_t batch_size,                 \
        uint32_t emb_start_idx, uint32_t emb_end_idx, uint32_t tp_size)                     \
    {                                                                                       \
        embed_kernel<dtype>(x, y, z, dim, batch_size, emb_start_idx, emb_end_idx, tp_size); \
    }
#else
#define EMBED_FUNC_DEFINE(dtype)                                            \
    extern "C" __global__ __aicore__ void embed_kernel_##dtype(             \
        GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t dim, uint32_t batch_size, \
        uint32_t emb_start_idx, uint32_t emb_end_idx, uint32_t tp_size)     \
    {                                                                       \
    }
#endif
