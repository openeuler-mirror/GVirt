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

// Compile-time UB proof for the host-enforced envelope (n_routed_experts <=
// EXPERTS_COUNTS_SUM_MAX_EXPERTS, ep_size <= EXPERTS_COUNTS_SUM_MAX_EP_SIZE): the disjoint
// layout needs ROUND_UP(4n) + ROUND_UP(4e) + ROUND_UP(4en) bytes, monotone in both
// arguments, so every in-envelope shape stays under this corner and the corner fits UB.
// The rectangular bounds deliberately reject unbalanced shapes (e.g. (512, 16),
// (256, 128)) that would individually fit UB; the host keeps a decoupled component check.
static_assert(ROUND_UP(EXPERTS_COUNTS_SUM_MAX_EXPERTS * sizeof(uint32_t), VECTOR_MAX_BYTESIZE) +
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
        uint32_t remain = ep_size % block_num;
        uint32_t avg = ep_size / block_num;
        if (block_idx < remain) {
            row_start = block_idx * avg + block_idx;
            row_end = row_start + avg + 1;
        } else {
            row_start = block_idx * avg + remain;
            row_end = row_start + avg;
        }
    }

    // pick Phase 2 block: first idle block, or block 0 if none idle
    uint32_t phase2Block = (ep_size < block_num) ? ep_size : 0;

    GlobalTensor<uint32_t> inputGm;
    inputGm.SetGlobalBuffer((__gm__ uint32_t *)experts_counts_input);
    GlobalTensor<uint32_t> epgGm;
    epgGm.SetGlobalBuffer((__gm__ uint32_t *)tokens_per_epgroup);
    GlobalTensor<uint32_t> outputGm;
    outputGm.SetGlobalBuffer((__gm__ uint32_t *)experts_counts_output);

    // ----- UB layout -----
    // The two phases occupy disjoint UB regions: [cRow | epCountsRow || c | expertsCounts].
    // phase1Bytes closes the Phase 1 window and is the Phase 2 base, so Phase 2 never
    // re-covers Phase 1 from offset 0: Phase 1's in-flight MTE3 write-out (the DataCopyPad
    // reading epCountsLocal) cannot meet Phase 2's MTE2 load or its Duplicate, so no
    // cross-phase fence is needed. The reuse inside the Phase 1 loop (each Duplicate
    // re-zeroes epCountsLocal while the previous write-out reads it) keeps its MTE3 -> V fence.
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

            // Loop-carried handoff: the previous iteration's write-out still reads
            // epCountsLocal through MTE3 while this iteration's Duplicate re-zeroes the same
            // window, so the zeroing must wait for the write-out to drain; the S accumulation
            // below is covered transitively via V_S. The first iteration of every block sees
            // an empty MTE3 queue (multi-row blocks only exist once ep_size > block_num,
            // which is also when this window opens).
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
    if (block_idx == phase2Block) {
        uint32_t input_bytes = ep_size * n_routed_experts * sizeof(uint32_t);

        // Phase 2 bases at phase1Bytes (UB isolation from the Phase 1 window
        // the same-block path's write-out may still be reading via MTE3).
        uint64_t off = phase1Bytes;
        __ubuf__ uint32_t *c = (__ubuf__ uint32_t *)((uintptr_t)off);
        LocalTensor<uint32_t> cLocal(TPosition::VECCALC, (uint32_t)off,
                                     ROUND_UP(input_bytes, VECTOR_MAX_BYTESIZE) / sizeof(uint32_t));
        off += ROUND_UP(input_bytes, VECTOR_MAX_BYTESIZE);
        // Device-side backstop: the static_assert above plus the host envelope prove
        // off <= UB_SIZE for every accepted shape, so this only fires if a future layout
        // edit drifts past the proven envelope (Release builds keep device asserts alive).
        assert(off <= UB_SIZE);

        DataCopy(cLocal, inputGm,
                 DataCopyParams(1, (uint16_t)DIV_ROUND_UP(input_bytes, BLOCK_SIZE), 0, 0));
        // Both pipes read the load: the V adds (full column blocks) through
        // MTE2_V and the odd-width scalar tail through MTE2_S.
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

        // Pairwise in-place row reduction on the V pipe: level log2(ep_size) adds
        // disjoint row pairs (one V barrier per level), leaving column sums in row
        // 0; int32 views are bit-exact (positive tallies); odd widths keep the
        // <64-lane scalar tail (disjoint lanes).
        uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
        const uint32_t fullBlocks = n_routed_experts / VECTOR_MAX_NUM_OF_FP32;
        const uint32_t tailBase = fullBlocks * VECTOR_MAX_NUM_OF_FP32;
        for (uint32_t level = 1; level < ep_size; level <<= 1) {
            for (uint32_t i = 0; i + level < ep_size; i += 2 * level) {
                __ubuf__ int32_t *dst =
                    reinterpret_cast<__ubuf__ int32_t *>(c + (uint64_t)i * n_routed_experts);
                __ubuf__ int32_t *src = reinterpret_cast<__ubuf__ int32_t *>(
                    c + (uint64_t)(i + level) * n_routed_experts);
                if (fullBlocks > 0) {
                    Add<int32_t, false>(UbView(dst, fullBlocks * VECTOR_MAX_NUM_OF_FP32),
                                        UbView(dst, fullBlocks * VECTOR_MAX_NUM_OF_FP32),
                                        UbView(src, fullBlocks * VECTOR_MAX_NUM_OF_FP32), fullMask,
                                        (uint8_t)fullBlocks, BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                }
                for (uint32_t e = tailBase; e < n_routed_experts; e++) {
                    dst[e] += src[e];
                }
            }
            PipeBarrier<PIPE_V>();
        }

        // Row 0 has two producers: V adds the full column blocks, S the scalar tail
        // [64*fullBlocks, n) (the whole row when n < 64) — MTE3 waits for both pipes.
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        DataCopyPad(outputGm, cLocal,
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
