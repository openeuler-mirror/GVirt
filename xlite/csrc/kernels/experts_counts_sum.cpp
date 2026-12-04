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

// Compile-time UB proof for the shape envelope the host enforces
// (XliteOpExpertsCountsSum: n_routed_experts <= EXPERTS_COUNTS_SUM_MAX_EXPERTS
// and ep_size <= EXPERTS_COUNTS_SUM_MAX_EP_SIZE). The disjoint layout needs
// need(n, e) = 2 * ROUND_UP(4n) + ROUND_UP(4e) + ROUND_UP(4en) bytes, which
// is monotone in both arguments, so every in-envelope shape stays under the
// corner, and the corner itself fits UB_SIZE. This is the only place the
// exact layout math is asserted; the host keeps a decoupled component check
// (r2 review). Rectangular bounds are deliberately conservative: unbalanced
// shapes such as (512, 16) or (256, 128) would individually fit UB but are
// rejected rather than mirroring the layout on the host.
static_assert(2 * ROUND_UP(EXPERTS_COUNTS_SUM_MAX_EXPERTS * sizeof(uint32_t), VECTOR_MAX_BYTESIZE) +
                      ROUND_UP(EXPERTS_COUNTS_SUM_MAX_EP_SIZE * sizeof(uint32_t),
                               VECTOR_MAX_BYTESIZE) +
                      ROUND_UP(EXPERTS_COUNTS_SUM_MAX_EXPERTS * EXPERTS_COUNTS_SUM_MAX_EP_SIZE *
                                   sizeof(uint32_t),
                               VECTOR_MAX_BYTESIZE) <=
                  UB_SIZE,
              "experts_counts_sum shape envelope exceeds the per-block UB");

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

    // ----- UB layout -----
    // The two phases occupy disjoint UB regions (r1 review of PR #780):
    // [cRow | epCountsRow || c | expertsCounts]. phase1Bytes closes the
    // Phase 1 window and is the Phase 2 base, so Phase 2 no longer re-covers
    // the Phase 1 window from offset 0. Regions never overlap on any shape,
    // so Phase 1's in-flight MTE3 write-out (the DataCopyPad reading
    // epCountsLocal) cannot meet Phase 2's MTE2 load or its Duplicate and no
    // cross-phase fence is needed. The reuse *inside* the Phase 1 loop (each
    // iteration's Duplicate re-zeroes epCountsLocal while the previous
    // iteration's write-out reads it) is untouched by the layout and keeps
    // its MTE3 -> V fence below.
    uint32_t row_bytes = n_routed_experts * sizeof(uint32_t);
    uint32_t ep_counts_row_bytes = ep_size * sizeof(uint32_t);
    uint64_t phase1Bytes = ROUND_UP(row_bytes, VECTOR_MAX_BYTESIZE) +
                           ROUND_UP(ep_counts_row_bytes, VECTOR_MAX_BYTESIZE);

    // ----- Phase 1: compute tokens_per_epgroup -----
    if (row_start < ep_size) {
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

            // Loop-carried handoff: the previous iteration's write-out is
            // still reading epCountsLocal through MTE3 while this iteration's
            // Duplicate re-zeroes the same window, so the zeroing must wait
            // for the write-out to drain. The S accumulation below is covered
            // transitively: it already waits for the Duplicate through V_S.
            // The first iteration of every block sees an empty MTE3 queue, so
            // the flag fires immediately there (issue #45: multi-row blocks
            // only exist once ep_size > GetBlockNum(), which is also when
            // this window opens).
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);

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

        // Both Phase 2 buffers base at phase1Bytes (UB isolation, issue #45
        // / r1 review): on the same-block path (ep_size >= GetBlockNum(),
        // phase2Block = 0, which also ran Phase 1) the MTE2 load below and
        // the Duplicate only touch [phase1Bytes, off), disjoint from the
        // Phase 1 window [0, phase1Bytes) that the write-out may still be
        // reading through MTE3 — the cross-phase MTE3 -> MTE2 drain fence
        // this layout replaces is gone. On the cross-block path phase2Block
        // is an idle block, so the base is simply higher than the old one.
        uint64_t off = phase1Bytes;
        __ubuf__ uint32_t *c = (__ubuf__ uint32_t *)((uintptr_t)off);
        LocalTensor<uint32_t> cLocal(TPosition::VECCALC, (uint32_t)off,
                                     ROUND_UP(input_bytes, VECTOR_MAX_BYTESIZE) / sizeof(uint32_t));
        off += ROUND_UP(input_bytes, VECTOR_MAX_BYTESIZE);
        __ubuf__ uint32_t *experts_counts = (__ubuf__ uint32_t *)((uintptr_t)off);
        LocalTensor<uint32_t> expertsCountsLocal(TPosition::VECCALC, (uint32_t)off,
                                                 dupZeroElems(n_routed_experts * sizeof(uint32_t)));
        off += ROUND_UP(n_routed_experts * sizeof(uint32_t), VECTOR_MAX_BYTESIZE);
        // Device-side backstop: the host envelope (component bounds above)
        // plus the file-scope static_assert already prove off <= UB_SIZE for
        // every accepted shape, so this only fires if a future layout edit
        // drifts past the proven envelope (kept per the reorder_moe
        // assert(off <= UB_SIZE) precedent; Release builds keep device
        // asserts alive on this stack).
        assert(off <= UB_SIZE);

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
