/*
 * Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
 */
#include "kernel_operator.h"
#include "kernel_macro.h"

#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
#define TOKEN_TILE 4096

__aicore__ inline void permutation1(GM_ADDR input, GM_ADDR routing_map, GM_ADDR output,
                                    GM_ADDR unp_idx, GM_ADDR counts, GM_ADDR expert_load,
                                    GM_ADDR record_flag, uint32_t n_tokens, uint32_t dim,
                                    uint32_t max_expert_sorted, uint32_t n_routed_experts,
                                    uint32_t experts_start_idx, uint32_t experts_end_idx)
{
    SetAtomicNone();
    set_mask_norm();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);

    // TOKEN_TILE=4096 overflows UB at 384 experts (routing bitmap alone = 192KB = UB_SIZE →
    // vector-core 507035). Fit the tile to UB for the actual expert count, capped at TOKEN_TILE
    // so small-expert models (e.g. V4, 256) keep the original 4096 tile. The EPLB load staging
    // buffer below reserves another n_routed_experts u32 region, so budget for both.
    uint32_t per_token_bytes = n_routed_experts / 8 + sizeof(uint32_t);
    uint32_t max_token_tile = (UB_SIZE - 2 * n_routed_experts * sizeof(uint32_t)) / per_token_bytes;
    max_token_tile =
        max_token_tile > BLOCK_SIZE ? max_token_tile - BLOCK_SIZE : 1;  // headroom for ROUND_UP
    if (max_token_tile > TOKEN_TILE)
        max_token_tile = TOKEN_TILE;
    if (max_token_tile == 0)
        max_token_tile = 1;

    // c / load / routing / routing_count keep raw __ubuf__ pointers for the scalar
    // (S-pipe) loop bodies and bitmapTest; the LocalTensors bind the same
    // addresses for the MTE / vector calls (same-address dual binding).
    // load (EPLB): low 32B-aligned staging for the expert_load slice RMW; the slice
    // copies below use DataCopyPad, which tolerates the 4B-aligned slice bases.
    uint32_t loadOff = n_routed_experts * sizeof(uint32_t);
    uint32_t routingOff = 2 * n_routed_experts * sizeof(uint32_t);
    uint32_t routingTileBytes = ROUND_UP(max_token_tile * n_routed_experts / 8, BLOCK_SIZE);
    __ubuf__ uint32_t *c = (__ubuf__ uint32_t *)(uintptr_t)0;
    __ubuf__ uint32_t *load = (__ubuf__ uint32_t *)(uintptr_t)loadOff;
    __ubuf__ uint64_t *routing = (__ubuf__ uint64_t *)(uintptr_t)routingOff;
    __ubuf__ uint32_t *routing_count =
        (__ubuf__ uint32_t *)(uintptr_t)(routingOff + routingTileBytes);
    LocalTensor<uint32_t> cUb(TPosition::VECCALC, 0, n_routed_experts);
    LocalTensor<uint32_t> loadUb(TPosition::VECCALC, loadOff, n_routed_experts);
    LocalTensor<uint8_t> routingUb(TPosition::VECCALC, routingOff, routingTileBytes);
    LocalTensor<uint32_t> routingCountUb(TPosition::VECCALC, routingOff + routingTileBytes,
                                         max_token_tile);

    uint32_t experts_local = (experts_end_idx - experts_start_idx) / block_num;
    uint32_t experts_remain = (experts_end_idx - experts_start_idx) % block_num;
    uint32_t local_start, local_end;
    if (experts_remain == 0) {
        local_start = experts_start_idx + experts_local * block_idx;
        local_end = local_start + experts_local;
    } else if (block_idx < experts_remain) {
        local_start = experts_start_idx + experts_local * block_idx + block_idx;
        local_end = local_start + experts_local + 1;
    } else {
        local_start = experts_start_idx + experts_local * block_idx + experts_remain;
        local_end = local_start + experts_local;
    }
    if (block_idx == 0) {
        local_start = 0;
    }
    if (block_idx == block_num - 1) {
        local_end = n_routed_experts;
    }

    // Duplicate covers a repeat-rounded span, not the exact expert count; the
    // over-write past n_routed_experts is harmless because the routing bitmap
    // is loaded (and overwrites this region) after the zeroing.
    uint32_t cRepeat = DIV_ROUND_UP(n_routed_experts * sizeof(uint32_t), VECTOR_MAX_BYTESIZE);
    // Level-0 under the full ambient mask pinned at entry (set_mask_norm +
    // set_vector_mask(-1, -1) above; no vector op re-programs it in between).
    // The count form's cRepeat * VECTOR_MAX_BYTESIZE / sizeof(uint32_t) =
    // cRepeat * 64 u32 elements is an exact repeat envelope (64 u32 per 256B
    // repeat), so cRepeat full-mask repeats with the same contiguous strides
    // (blk 1, rep 8 - the pre-swap CCE vector_dup tuple) zero the identical
    // span; isSetMask=false drops the per-call count-mask dance.
    uint64_t fullMask[2] = {(uint64_t)-1, (uint64_t)-1};
    Duplicate<uint32_t, false>(cUb, (uint32_t)0, fullMask, (uint8_t)cRepeat, (uint16_t)1,
                               (uint8_t)8);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);

    // GM bases as raw __gm__ pointers; views are pinned at each use site
    // (GmView).
    __gm__ uint8_t *routingGm = (__gm__ uint8_t *)routing_map;
    __gm__ uint32_t *unpIdxGm = (__gm__ uint32_t *)unp_idx;
    __gm__ uint32_t *countsGm = (__gm__ uint32_t *)counts;
    __gm__ uint32_t *expertLoadGm = (__gm__ uint32_t *)expert_load;  // EPLB

    for (uint32_t token_start = 0; token_start < n_tokens; token_start += max_token_tile) {
        uint32_t token_tile =
            (token_start + max_token_tile > n_tokens) ? n_tokens - token_start : max_token_tile;
        // Block-rounded GM read (32B blocks); the last tile's tail over-read is
        // deliberate.
        DataCopy(
            routingUb, GmView(routingGm + token_start * n_routed_experts / 8),
            DataCopyParams(1, (uint16_t)DIV_ROUND_UP(token_tile * n_routed_experts / 8, BLOCK_SIZE),
                           0, 0));
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        for (uint32_t curr_expert = local_start; curr_expert < local_end; curr_expert++) {
            if (curr_expert < experts_start_idx || curr_expert >= experts_end_idx) {
                continue;
            }

            WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
            for (uint32_t i = 0; i < token_tile; i++) {
                if (bitmapTest(routing, i * n_routed_experts + curr_expert)) {
                    routing_count[i] = c[curr_expert - local_start];
                    c[curr_expert - local_start]++;
                }
            }
            SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
            DataCopyPad(GmView(unpIdxGm + (uint64_t)curr_expert * n_tokens + token_start),
                        routingCountUb,
                        DataCopyExtParams(1, token_tile * sizeof(uint32_t), 0, 0, 0));
            SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        }
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    }

    if (local_end > local_start) {
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        DataCopyPad(GmView(countsGm + local_start), cUb,
                    DataCopyExtParams(1, (local_end - local_start) * sizeof(uint32_t), 0, 0, 0));
        // EPLB expert-load record: expert_load[local_start..local_end) += counts * record_flag.
        // Blocks own disjoint expert slices; the flag is read on device, so captured launches
        // gate the record per step. One byte covers bool/int8 natively and int32 0/1 (vLLM
        // #37234 made should_record_tensor a bool scalar; the frontend binds an int8 view).
        if (expert_load != nullptr) {
            DataCopyPad(loadUb, GmView(expertLoadGm + local_start),
                        DataCopyExtParams(1, (local_end - local_start) * sizeof(uint32_t), 0, 0, 0),
                        DataCopyPadExtParams<uint32_t>());
            SetFlag<HardEvent::MTE2_S>(EVENT_ID1);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
            uint32_t flag = (*record_flag != 0) ? 1u : 0u;
            for (uint32_t i = 0; i < local_end - local_start; i++) {
                load[i] += c[i] * flag;
            }
            SetFlag<HardEvent::S_MTE3>(EVENT_ID1);
            WaitFlag<HardEvent::S_MTE3>(EVENT_ID1);
            DataCopyPad(
                GmView(expertLoadGm + local_start), loadUb,
                DataCopyExtParams(1, (local_end - local_start) * sizeof(uint32_t), 0, 0, 0));
        }
    }

    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void permutation2(GM_ADDR input, GM_ADDR routing_map, GM_ADDR output,
                                    GM_ADDR unp_idx, GM_ADDR counts, uint32_t n_tokens,
                                    uint32_t dim, uint32_t max_expert_sorted,
                                    uint32_t n_routed_experts, uint32_t experts_start_idx,
                                    uint32_t experts_end_idx)
{
    uint32_t sum = 0;
    uint32_t sOff = ROUND_UP(n_routed_experts * sizeof(uint32_t), VECTOR_MAX_BYTESIZE);
    __ubuf__ uint32_t *c = (__ubuf__ uint32_t *)(uintptr_t)0;
    __ubuf__ uint32_t *s = (__ubuf__ uint32_t *)(uintptr_t)sOff;
    __ubuf__ uint32_t *psum = (__ubuf__ uint32_t *)(uintptr_t)(2 * sOff);
    LocalTensor<uint32_t> cUb(TPosition::VECCALC, 0, n_routed_experts);
    LocalTensor<uint32_t> sUb(TPosition::VECCALC, sOff, n_routed_experts);
    LocalTensor<uint32_t> psumUb(TPosition::VECCALC, 2 * sOff, 1);

    __gm__ uint32_t *countsGm = (__gm__ uint32_t *)counts;
    __gm__ uint32_t *unpIdxGm = (__gm__ uint32_t *)unp_idx;

    DataCopy(cUb, GmView(countsGm),
             DataCopyParams(
                 1, (uint16_t)DIV_ROUND_UP(n_routed_experts * sizeof(uint32_t), BLOCK_SIZE), 0, 0));
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

    for (uint32_t i = 0; i < n_routed_experts; i++) {
        uint32_t count = *(c + i);
        *(s + i) = sum;
        sum += count;
    }
    assert(sum <= max_expert_sorted);
    *psum = sum;

    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    DataCopyPad(GmView(unpIdxGm + (uint64_t)n_routed_experts * n_tokens), sUb,
                DataCopyExtParams(1, n_routed_experts * sizeof(uint32_t), 0, 0, 0));
    DataCopyPad(GmView(unpIdxGm), psumUb, DataCopyExtParams(1, sizeof(uint32_t), 0, 0, 0));

    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void permutation3(GM_ADDR input, GM_ADDR routing_map, GM_ADDR output,
                                    GM_ADDR unp_idx, GM_ADDR counts, uint32_t n_tokens,
                                    uint32_t dim, uint32_t max_expert_sorted,
                                    uint32_t n_routed_experts, uint32_t experts_start_idx,
                                    uint32_t experts_end_idx, uint32_t elem_bytes, GM_ADDR scale_in,
                                    GM_ADDR scale_out)
{
    SetAtomicNone();
    set_mask_norm();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);

    // GM bases as raw __gm__ pointers; views are pinned at each use site
    // (GmView). Null bases are never dereferenced: the copies below are
    // guarded by the scale_in / scale_out null checks.
    __gm__ uint8_t *inputGm = (__gm__ uint8_t *)input;
    __gm__ uint8_t *routingGm = (__gm__ uint8_t *)routing_map;
    __gm__ uint8_t *outputGm = (__gm__ uint8_t *)output;
    __gm__ uint32_t *unpIdxGm = (__gm__ uint32_t *)unp_idx;
    __gm__ uint32_t *startsGm =
        (__gm__ uint32_t *)(unp_idx + (uint64_t)n_routed_experts * n_tokens * sizeof(uint32_t));
    __gm__ float *scaleInGm = (__gm__ float *)scale_in;
    __gm__ float *scaleOutGm = (__gm__ float *)scale_out;

    DataCopyParams routingParams(1, (uint16_t)DIV_ROUND_UP(n_routed_experts / 8, BLOCK_SIZE), 0, 0);
    DataCopyParams rowParams(1, (uint16_t)DIV_ROUND_UP(dim * elem_bytes, BLOCK_SIZE), 0, 0);
    uint32_t curr_expert, curr_token;
    int first_iter;
    int curr = 0;

    // s keeps a raw pointer for the scalar reads and routing[] keeps raw
    // pointers for bitmapTest; the token-loop ping-pong arrays (routingUb /
    // rowUb / scaleSlotUb) are raw pointers too - a6d49217 form, views are
    // pinned at each use site (UbView) so the tensor position stays
    // compile-time. sUb keeps the same-address LocalTensor for its MTE call
    // (same-address dual binding).
    uint32_t routingBytes = ROUND_UP(n_routed_experts / 8, BLOCK_SIZE);
    uint32_t rowBytes = ROUND_UP(dim * elem_bytes, BLOCK_SIZE);
    uint32_t routing1Off = n_routed_experts * sizeof(uint32_t);
    uint32_t routing2Off = routing1Off + routingBytes;
    uint32_t row1Off = routing2Off + routingBytes;
    uint32_t row2Off = row1Off + rowBytes;
    uint32_t scaleSlot0Off = row2Off + rowBytes;
    uint32_t scaleSlot1Off = scaleSlot0Off + BLOCK_SIZE;

    __ubuf__ uint32_t *s = (__ubuf__ uint32_t *)(uintptr_t)0;
    __ubuf__ uint64_t *routing[2] = {(__ubuf__ uint64_t *)(uintptr_t)routing1Off,
                                     (__ubuf__ uint64_t *)(uintptr_t)routing2Off};
    LocalTensor<uint32_t> sUb(TPosition::VECCALC, 0, n_routed_experts);
    __ubuf__ uint8_t *routingUb[2] = {(__ubuf__ uint8_t *)(uintptr_t)routing1Off,
                                      (__ubuf__ uint8_t *)(uintptr_t)routing2Off};
    __ubuf__ uint8_t *rowUb[2] = {(__ubuf__ uint8_t *)(uintptr_t)row1Off,
                                  (__ubuf__ uint8_t *)(uintptr_t)row2Off};
    __ubuf__ float *scaleSlotUb[2] = {(__ubuf__ float *)(uintptr_t)scaleSlot0Off,
                                      (__ubuf__ float *)(uintptr_t)scaleSlot1Off};

    DataCopyPad(sUb, GmView(startsGm),
                DataCopyExtParams(1, n_routed_experts * sizeof(uint32_t), 0, 0, 0),
                DataCopyPadExtParams<uint32_t>());
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    for (curr_token = block_idx; curr_token < n_tokens; curr_token += block_num) {
        WaitFlag<HardEvent::MTE3_MTE2>(curr);
        DataCopy(UbView(routingUb[curr], routingBytes),
                 GmView(routingGm + curr_token * n_routed_experts / 8), routingParams);
        SetFlag<HardEvent::MTE2_S>(curr);
        WaitFlag<HardEvent::MTE2_S>(curr);

        first_iter = 1;
        for (curr_expert = experts_start_idx; curr_expert < experts_end_idx; curr_expert++) {
            if (!bitmapTest(routing[curr], curr_expert)) {
                continue;
            }
            if (first_iter) {
                DataCopy(UbView(rowUb[curr], rowBytes),
                         GmView(inputGm + (uint64_t)curr_token * dim * elem_bytes), rowParams);
                if (scale_in != nullptr) {
                    DataCopyPad(UbView(scaleSlotUb[curr], 1), GmView(scaleInGm + curr_token),
                                DataCopyExtParams(1, sizeof(float), 0, 0, 0),
                                DataCopyPadExtParams<float>());
                }
                SetFlag<HardEvent::MTE2_MTE3>(curr);
                WaitFlag<HardEvent::MTE2_MTE3>(curr);
                first_iter = 0;
            }
            uint64_t off_T =
                (uint64_t)curr_expert * n_tokens * sizeof(uint32_t) + curr_token * sizeof(uint32_t);
            uint32_t j = off_T == 0 ? 0 : unpIdxGm[off_T / sizeof(uint32_t)];
            uint64_t rowOff = (uint64_t)(s[curr_expert] + j) * dim * elem_bytes;
            DataCopy(GmView(outputGm + rowOff), UbView(rowUb[curr], rowBytes), rowParams);
            if (scale_out != nullptr) {
                DataCopyPad(GmView(scaleOutGm + (uint64_t)(s[curr_expert] + j)),
                            UbView(scaleSlotUb[curr], 1),
                            DataCopyExtParams(1, sizeof(float), 0, 0, 0));
            }
        }
        SetFlag<HardEvent::MTE3_MTE2>(curr);
        curr = 1 - curr;
    }
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    PipeBarrier<PIPE_ALL>();
}

extern "C" __global__ __aicore__ void permutation(
    GM_ADDR input, GM_ADDR routing_map, GM_ADDR output, GM_ADDR unp_idx, GM_ADDR counts,
    GM_ADDR expert_load, GM_ADDR record_flag, uint32_t n_tokens, uint32_t dim,
    uint32_t max_expert_sorted, uint32_t n_routed_experts, uint32_t experts_start_idx,
    uint32_t experts_end_idx, uint32_t elem_bytes, GM_ADDR scale_in, GM_ADDR scale_out)
{
    // Cross-core phase barrier, flag 0 / mode 0 (same-core-type broadcast): every
    // AIV signals phase completion and waits for the other AIVs before the next
    // permutation stage.
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);

    permutation1(input, routing_map, output, unp_idx, counts, expert_load, record_flag, n_tokens,
                 dim, max_expert_sorted, n_routed_experts, experts_start_idx, experts_end_idx);
    CrossCoreSetFlag<0, PIPE_MTE3>(0);
    CrossCoreWaitFlag(0);

    if (block_idx == 0) {
        permutation2(input, routing_map, output, unp_idx, counts, n_tokens, dim, max_expert_sorted,
                     n_routed_experts, experts_start_idx, experts_end_idx);
    }
    CrossCoreSetFlag<0, PIPE_MTE3>(0);
    CrossCoreWaitFlag(0);

    permutation3(input, routing_map, output, unp_idx, counts, n_tokens, dim, max_expert_sorted,
                 n_routed_experts, experts_start_idx, experts_end_idx, elem_bytes, scale_in,
                 scale_out);
}
#endif
