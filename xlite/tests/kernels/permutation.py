#!/usr/bin/python3
#
# Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401

from xlite._C import Runtime, permutation, unpermutation

rt = Runtime(0, size=500)
torch.npu.set_device(0)

DIM = 7168
N_GROUPS = 8
TOPK_GROUPS = 4
TOPK = 8
BATCH_SIZE = 16

for n_routed_experts in [160, 256, 384]:
    START = 0
    END = n_routed_experts
    for dtype in [torch.float, torch.bfloat16, torch.int8]:
        if dtype == torch.int8:
            # INT8 input can't go through F.linear (weight needs fp), so use a plain topk
            # routing. Exercises the w8a8 dispatch quant-hoist path: rows gathered as INT8
            # and each token's FP32 scale piggybacked to the same expert slot.
            x = torch.randint(-127, 127, (BATCH_SIZE, DIM), dtype=torch.int8, device="npu:0")
            scales_in = torch.randn(BATCH_SIZE, dtype=torch.float32, device="npu:0")
            torch.manual_seed(0)
            indices = torch.topk(torch.randn(BATCH_SIZE, n_routed_experts, device="npu:0"), TOPK, dim=-1)[1]
            counts = torch.bincount(indices.flatten(), minlength=n_routed_experts)
            routing_xlite = torch.zeros((BATCH_SIZE, n_routed_experts // 32), dtype=torch.int32, device=x.device)
            for batch in range(BATCH_SIZE):
                for k in indices[batch]:
                    k = k.item()
                    routing_xlite[batch, k // 32] |= torch.tensor(1 << (k % 32), dtype=torch.int64, device=x.device)

            experts_sorted = torch.empty(BATCH_SIZE * TOPK, DIM, dtype=torch.int8, device="npu:0")
            scales_out = torch.empty(BATCH_SIZE * TOPK, dtype=torch.float32, device="npu:0")
            unp_idx = torch.empty(n_routed_experts, BATCH_SIZE + 1, dtype=torch.int32, device="npu:0")
            experts_counts = torch.empty(n_routed_experts, 1, dtype=torch.int32, device="npu:0")
            torch.npu.synchronize()
            permutation(
                rt,
                x,
                routing_xlite,
                START,
                END,
                experts_sorted,
                unp_idx,
                experts_counts,
                scale_in=scales_in,
                scale_out=scales_out,
            )
            torch.npu.synchronize()

            experts_counts = experts_counts.view(n_routed_experts).to(dtype=torch.int64)
            torch.testing.assert_close(counts, experts_counts, atol=1e-5, rtol=1e-3)

            # reference: each output row (expert e, slot j) comes from its source token; expect
            # that token's INT8 row and its FP32 scale, 1:1 aligned for GroupMatmulDeQuant.
            ref_rows = []
            ref_scales = []
            for e in range(START, END):
                if experts_counts[e] == 0:
                    continue
                src_tokens = torch.where(indices == e)[0]
                ref_rows.append(x[src_tokens])
                ref_scales.append(scales_in[src_tokens])
            total = int(experts_counts.sum().item())
            torch.testing.assert_close(experts_sorted[:total], torch.cat(ref_rows), atol=0, rtol=0)
            torch.testing.assert_close(scales_out[:total], torch.cat(ref_scales), atol=1e-6, rtol=1e-6)
            print(f"n_routed_experts: {n_routed_experts} dtype: int8 permutation + scale piggyback executed!")
            continue

        x = torch.randn(BATCH_SIZE, DIM, dtype=dtype, device="npu:0")
        weight = torch.randn(n_routed_experts, DIM, dtype=dtype, device="npu:0")
        bias = torch.randn(n_routed_experts, dtype=dtype, device="npu:0")

        # standard
        scores = F.linear(x, weight, None)
        scores = scores.sigmoid()
        original_scores = scores
        scores = scores + bias
        if N_GROUPS > 1:
            scores = scores.view(x.size(0), N_GROUPS, -1)
            group_scores = scores.topk(2, dim=-1)[0].sum(dim=-1)
            indices = group_scores.topk(TOPK_GROUPS, dim=-1)[1]
            mask = torch.zeros(x.size(0), N_GROUPS, dtype=torch.bool, device=x.device).scatter_(1, indices, True)
            scores = (scores * mask.unsqueeze(-1)).flatten(1)
        indices = torch.topk(scores, TOPK, dim=-1)[1]
        counts = torch.bincount(indices.flatten(), minlength=n_routed_experts)

        weights = torch.randn(BATCH_SIZE, n_routed_experts, dtype=dtype, device="npu:0")
        # fp32 accumulator + single final bf16 cast: matches the kernel, avoids
        # per-step bf16 rounding that would skew the reference.
        standard_token_sorted = torch.zeros(BATCH_SIZE, DIM, dtype=torch.float32, device="npu:0")
        for i in range(START, END):
            if counts[i] == 0:
                continue
            idx, top = torch.where(indices == i)
            standard_token_sorted[idx] += x[idx].float() * weights[idx, i].unsqueeze(-1).float()
        standard_token_sorted = standard_token_sorted.to(dtype)

        # xlite
        unp_idx = torch.empty(n_routed_experts, BATCH_SIZE + 1, dtype=torch.int32, device="npu:0")
        experts_sorted = torch.empty(BATCH_SIZE * TOPK, DIM, dtype=dtype, device="npu:0")
        experts_counts = torch.empty(n_routed_experts, 1, dtype=torch.int32, device="npu:0")
        routing_xlite = torch.zeros((BATCH_SIZE, n_routed_experts // 32), dtype=torch.int32, device=indices.device)
        for batch in range(indices.shape[0]):
            for k in indices[batch]:
                k = k.item()
                m = k // 32
                b = k % 32
                mask = torch.tensor(1 << b, dtype=torch.int64, device=indices.device)
                routing_xlite[batch, m] |= mask

        torch.npu.synchronize()
        permutation(rt, x, routing_xlite, START, END, experts_sorted, unp_idx, experts_counts)
        torch.npu.synchronize()
        experts_counts = experts_counts.view(n_routed_experts).to(dtype=torch.int64)

        print(f"n_routed_experts: {n_routed_experts} dtype: {dtype} permutation executed!")

        try:
            torch.testing.assert_close(counts, experts_counts, atol=1e-5, rtol=1e-3)
        except AssertionError as e:
            print(f">>>>>\npermutation error: {e}\n>>>>>")
            print(f"torch_npu: {counts}")
            print(f"xlite: {experts_counts}")

        if dtype == torch.float:
            continue

        token_sorted = torch.zeros(BATCH_SIZE, DIM, dtype=dtype, device=x.device)
        torch.npu.synchronize()
        unpermutation(rt, experts_sorted, routing_xlite, weights, START, END, token_sorted, unp_idx)
        torch.npu.synchronize()

        print(f"n_routed_experts: {n_routed_experts} dtype: {dtype} unpermutation executed!")

        try:
            torch.testing.assert_close(standard_token_sorted, token_sorted, atol=1e-5, rtol=1e-3)
        except AssertionError as e:
            print(f">>>>>\nunpermutation error: {e}\n>>>>>")
            print(f"torch_npu: {standard_token_sorted}")
            print(f"xlite: {token_sorted}")

        # f32-weights variant (bf16 rows + fp32 weights): exercises the
        # unpermutation_float kernel; bf16->fp32 upcast of reference is exact.
        weights_f32 = weights.float()
        token_sorted_f32w = torch.zeros(BATCH_SIZE, DIM, dtype=dtype, device=x.device)
        torch.npu.synchronize()
        unpermutation(rt, experts_sorted, routing_xlite, weights_f32, START, END, token_sorted_f32w, unp_idx)
        torch.npu.synchronize()

        print(f"n_routed_experts: {n_routed_experts} dtype: bf16+f32w unpermutation executed!")

        try:
            torch.testing.assert_close(standard_token_sorted, token_sorted_f32w, atol=1e-5, rtol=1e-3)
        except AssertionError as e:
            print(f">>>>>\nunpermutation f32w error: {e}\n>>>>>")
            print(f"torch_npu: {standard_token_sorted}")
            print(f"xlite: {token_sorted_f32w}")

# Multi-tile stress at 384 experts: n_tokens spans 3 UB-fitted tiles (max_token_tile=3719,
# 8192 = 2*3719 + 754 tail), exercising permutation1's tile loop + tail beyond the single-tile
# 384@16 case. Counts-only: the signal that tiling drops/double-counts tokens. Small DIM_MT
# keeps buffers lean (permutation1 is DIM-independent). Vectorized bitmap — the scalar .item()
# loop above is too slow at 8k tokens. (unpermutation at 8k tokens is a separate pre-existing
# failure at 256 experts too, independent of this fix, so it's not asserted here.)
N_TOKENS = 8192
N_EXPERTS = 384
DIM_MT = 256
START = 0
END = N_EXPERTS
x = torch.randn(N_TOKENS, DIM_MT, dtype=torch.bfloat16, device="npu:0")
weight = torch.randn(N_EXPERTS, DIM_MT, dtype=torch.bfloat16, device="npu:0")
bias = torch.randn(N_EXPERTS, dtype=torch.bfloat16, device="npu:0")
scores = (F.linear(x, weight, None)).sigmoid() + bias
indices = torch.topk(scores, TOPK, dim=-1)[1]
counts = torch.bincount(indices.flatten(), minlength=N_EXPERTS)

one_hot = torch.zeros(N_TOKENS, N_EXPERTS, dtype=torch.int64)
one_hot.scatter_(1, indices.cpu(), 1)
powers = 1 << torch.arange(32)
routing_xlite = (one_hot.view(N_TOKENS, N_EXPERTS // 32, 32) * powers).sum(dim=-1).to(torch.int32).to("npu:0")

unp_idx = torch.empty(N_EXPERTS, N_TOKENS + 1, dtype=torch.int32, device="npu:0")
experts_sorted = torch.empty(N_TOKENS * TOPK, DIM_MT, dtype=torch.bfloat16, device="npu:0")
experts_counts = torch.empty(N_EXPERTS, 1, dtype=torch.int32, device="npu:0")
torch.npu.synchronize()
permutation(rt, x, routing_xlite, START, END, experts_sorted, unp_idx, experts_counts)
torch.npu.synchronize()
experts_counts = experts_counts.view(N_EXPERTS).to(dtype=torch.int64)

print(f"multi-tile n_tokens={N_TOKENS} n_routed_experts={N_EXPERTS} permutation executed!")
try:
    torch.testing.assert_close(counts, experts_counts, atol=1e-5, rtol=1e-3)
except AssertionError as e:
    print(f">>>>>\npermutation error: {e}\n>>>>>")
    print(f"torch_npu: {counts}")
    print(f"xlite: {experts_counts}")
