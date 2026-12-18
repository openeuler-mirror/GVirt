#!/usr/bin/python3
#
# Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""xlite softmax_topk vs torch softmax + topk over expert counts and dtypes.

Collected by the default pytest run; also directly executable:
``python tests/kernels/test_softmax_topk.py``.
"""

import sys

import numpy as np
import pytest
import torch
import torch_npu  # noqa: F401

from xlite._C import softmax_topk

XLITE_COVERAGE_KERNEL_PREFIXES = ("softmax_topk_",)

TOPK = 8
N_TOKENS = 8

# SelectTopK pads candidates up to 4*SORT_BLOCK_SIZE (128) and always runs vmrgsort4's
# fixed 4-way merge. 64 is the critical sub-128 case: CalcSoftmax() writes only lanes
# [0,64) (1 repeat), so the [64,128) padding MUST be re-pinned to FLOAT_MIN per token or
# the merge picks up garbage. 96 is not expressible here (int64 bitmap carrier vs the
# kernel's n_routed_experts/32 uint32 stride; test_sqrtsoftplus_hash_topk.py covers it).
# Above 128, the leftover sort blocks must fold into the merge (vmrgsort4 handles at most
# 4*SORT_BLOCK_SIZE per call): 192 = two-block tail, 256 = four-block (without the tail
# loop, top-K comes from the first 128 candidates only). 512 = Qwen3.8-Max.
EXPERT_COUNTS = [64, 128, 192, 256, 512]


def dtype_id(dtype):
    return str(dtype).removeprefix("torch.")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=dtype_id)
@pytest.mark.parametrize("n_routed_experts", EXPERT_COUNTS, ids=lambda x: f"experts{x}")
def test_softmax_topk(runtime, n_routed_experts, dtype):
    # BIT1 routing bitmap, carried on the torch side as int64 (64 experts per word). The
    # kernel strides GM by n_routed_experts/32 uint32 and DMAs n_routed_experts/8 bytes
    # per token — a whole number of int64 words only when n_routed_experts % 64 == 0.
    n_indices_map = int(n_routed_experts / 64)

    scores = torch.randn(N_TOKENS, n_routed_experts, dtype=dtype)
    indices = torch.arange(n_routed_experts, dtype=torch.int32)
    # Zero-initialised on purpose: the bitmap DMA covers only n_routed_experts/8 bytes,
    # so trailing bytes of the last word are never written by the kernel.
    xlite_indices_out = torch.zeros(N_TOKENS, n_indices_map, dtype=torch.int64)
    xlite_weights_out = torch.zeros(N_TOKENS, n_routed_experts, dtype=dtype)

    standard_indices_out = torch.zeros(N_TOKENS, n_indices_map, dtype=torch.int64)
    standard_weights_out = torch.zeros(N_TOKENS, n_routed_experts, dtype=dtype)
    standard_softmax = scores.softmax(dim=-1, dtype=dtype)
    standard_weights, standard_indices = torch.topk(standard_softmax, TOPK, dim=-1)
    standard_weights = standard_weights / standard_weights.sum(dim=-1, keepdim=True)

    standard_indices_cpu = standard_indices.cpu()
    standard_weights_cpu = standard_weights.cpu()
    standard_indices_out_cpu = standard_indices_out.cpu()
    standard_weights_out_cpu = standard_weights_out.cpu()
    for i in range(N_TOKENS):
        for j in range(TOPK):
            elem = np.int64(standard_indices_cpu[i][j])
            idx = int(elem / 64)
            value = np.uint64(standard_indices_out_cpu[i][idx]) | np.uint64(1 << (elem % 64))
            standard_indices_out_cpu[i][idx] = value.view(np.int64)
            standard_weights_out_cpu[i][elem] = standard_weights_cpu[i][j]
    standard_indices_out = standard_indices_out_cpu.to("npu")
    standard_weights_out = standard_weights_out_cpu.to("npu")

    torch.npu.synchronize()
    softmax_topk(runtime, scores, indices, xlite_weights_out, xlite_indices_out, TOPK, True)
    torch.npu.synchronize()

    # The kernel computes softmax in fp32 and rounds once at the output DMA; the
    # reference rounds through `dtype` at every step, so bf16 legitimately diverges
    # ~2 ulp on normalised weights — 1e-5 there would flag rounding, not a defect.
    w_atol = 1e-5 if dtype == torch.float32 else 4e-3
    tag = f"experts={n_routed_experts}, dtype={dtype}"
    torch.testing.assert_close(standard_indices_out, xlite_indices_out, atol=0, rtol=0, msg=f"indices mismatch ({tag})")
    torch.testing.assert_close(
        standard_weights_out, xlite_weights_out, atol=w_atol, rtol=1e-3, msg=f"weights mismatch ({tag})"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
