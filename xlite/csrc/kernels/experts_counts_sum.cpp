/*
 * Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
 */

#include "kernel_operator.h"
#include "kernel_macro.h"

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)

// Zeroing envelope: the Duplicate count must cover the whole repeat-rounded
// region (repeatTimes x VECTOR_MAX_BYTESIZE bytes), not the bare byte count,
// or the zeroed span would silently shrink.
__aicore__ inline uint32_t dupZeroElems(uint32_t bytes)
{
    return DIV_ROUND_UP(bytes, VECTOR_MAX_BYTESIZE) * (VECTOR_MAX_BYTESIZE / sizeof(uint32_t));
}

__aicore__ inline void experts_counts_sum_kernel(GM_ADDR experts_counts_input,
                                                 GM_ADDR tokens_per_epgroup,
                                                 GM_ADDR experts_counts_output,
                                                 uint32_t n_routed_experts, uint32_t ep_size)
{
    SetAtomicNone();
    set_mask_norm();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);
    uint32_t experts_ep_group = n_routed_experts / ep_size;

    // ----- work distribution -----
    uint32_t row_start, row_end;
    {
        uint32_t remain = ep_size % GetBlockNum();
        uint32_t avg = ep_size / GetBlockNum();
        if (GetBlockIdx() < remain) {
            row_start = GetBlockIdx() * avg + GetBlockIdx();
            row_end = row_start + avg + 1;
        } else {
            row_start = GetBlockIdx() * avg + remain;
            row_end = row_start + avg;
        }
    }

    // pick Phase 2 block: first idle block, or block 0 if none idle
    uint32_t phase2Block = (ep_size < GetBlockNum()) ? ep_size : 0;

    GlobalTensor<uint32_t> inputGm;
    inputGm.SetGlobalBuffer((__gm__ uint32_t *)experts_counts_input);
    GlobalTensor<uint32_t> epgGm;
    epgGm.SetGlobalBuffer((__gm__ uint32_t *)tokens_per_epgroup);
    GlobalTensor<uint32_t> outputGm;
    outputGm.SetGlobalBuffer((__gm__ uint32_t *)experts_counts_output);

    // ----- Phase 1: compute tokens_per_epgroup -----
    if (row_start < ep_size) {
        uint32_t row_bytes = n_routed_experts * sizeof(uint32_t);
        uint32_t ep_counts_row_bytes = ep_size * sizeof(uint32_t);

        // The accumulation cursors keep raw __ubuf__ pointers for the scalar
        // (S-pipe) read-modify-write loops; the MTE- and Duplicate-touched
        // buffers bind LocalTensors at the same addresses.
        uint64_t off = 0;
        __ubuf__ uint32_t *c_row = (__ubuf__ uint32_t *)((uintptr_t)off);
        LocalTensor<uint32_t> cRowLocal(
            TPosition::VECCALC, (uint32_t)off,
            ROUND_UP(row_bytes, VECTOR_MAX_BYTESIZE) / sizeof(uint32_t));
        off += ROUND_UP(row_bytes, VECTOR_MAX_BYTESIZE);
        __ubuf__ uint32_t *ep_counts_row = (__ubuf__ uint32_t *)((uintptr_t)off);
        LocalTensor<uint32_t> epCountsLocal(TPosition::VECCALC, (uint32_t)off,
                                            dupZeroElems(ep_counts_row_bytes));

        for (uint32_t ep_idx = row_start; ep_idx < row_end; ep_idx++) {
            DataCopy(cRowLocal, inputGm[ep_idx * n_routed_experts],
                     DataCopyParams(1, (uint16_t)DIV_ROUND_UP(row_bytes, BLOCK_SIZE), 0, 0));
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

            // Level-0 isSetMask=false under the entry-pinned full mask: the
            // count is the exact repeat envelope (dupZeroElems), so the
            // covered span is identical to the count form.
            uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
            Duplicate<uint32_t, false>(
                epCountsLocal, uint32_t(0), fullMask,
                (uint8_t)DIV_ROUND_UP(ep_counts_row_bytes, VECTOR_MAX_BYTESIZE), (uint16_t)1,
                (uint8_t)8);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);

            for (uint32_t curr_expert = 0; curr_expert < n_routed_experts; curr_expert++) {
                uint32_t ep_id = curr_expert / experts_ep_group;
                ep_counts_row[ep_id] += c_row[curr_expert];
            }

            SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
            DataCopyPad(epgGm[ep_idx * ep_size], epCountsLocal,
                        DataCopyExtParams(1, ep_counts_row_bytes, 0, 0, 0));
        }
    }

    // ----- Phase 2: one block computes experts_counts_output -----
    if (GetBlockIdx() == phase2Block) {
        uint32_t input_bytes = ep_size * n_routed_experts * sizeof(uint32_t);

        uint64_t off = 0;
        __ubuf__ uint32_t *c = (__ubuf__ uint32_t *)((uintptr_t)off);
        LocalTensor<uint32_t> cLocal(TPosition::VECCALC, (uint32_t)off,
                                     ROUND_UP(input_bytes, VECTOR_MAX_BYTESIZE) / sizeof(uint32_t));
        off += ROUND_UP(input_bytes, VECTOR_MAX_BYTESIZE);
        __ubuf__ uint32_t *experts_counts = (__ubuf__ uint32_t *)((uintptr_t)off);
        LocalTensor<uint32_t> expertsCountsLocal(TPosition::VECCALC, (uint32_t)off,
                                                 dupZeroElems(n_routed_experts * sizeof(uint32_t)));

        DataCopy(cLocal, inputGm,
                 DataCopyParams(1, (uint16_t)DIV_ROUND_UP(input_bytes, BLOCK_SIZE), 0, 0));
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

        // Level-0 isSetMask=false under the entry-pinned full mask: the count
        // is the exact repeat envelope (dupZeroElems), so the covered span is
        // identical to the count form.
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        Duplicate<uint32_t, false>(
            expertsCountsLocal, uint32_t(0), fullMask,
            (uint8_t)DIV_ROUND_UP(n_routed_experts * sizeof(uint32_t), VECTOR_MAX_BYTESIZE),
            (uint16_t)1, (uint8_t)8);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);

        for (uint32_t ep_idx = 0; ep_idx < ep_size; ep_idx++) {
            __ubuf__ uint32_t *c_row = c + ep_idx * n_routed_experts;
            for (uint32_t curr_expert = 0; curr_expert < n_routed_experts; curr_expert++) {
                experts_counts[curr_expert] += c_row[curr_expert];
            }
        }

        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        DataCopyPad(outputGm, expertsCountsLocal,
                    DataCopyExtParams(1, n_routed_experts * sizeof(uint32_t), 0, 0, 0));
        PipeBarrier<PIPE_ALL>();
    }
}

extern "C" __global__ __aicore__ void experts_counts_sum(GM_ADDR experts_counts_input,
                                                         GM_ADDR tokens_per_epgroup,
                                                         GM_ADDR experts_counts_output,
                                                         uint32_t n_routed_experts,
                                                         uint32_t ep_size)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    experts_counts_sum_kernel(experts_counts_input, tokens_per_epgroup, experts_counts_output,
                              n_routed_experts, ep_size);
}
#endif
