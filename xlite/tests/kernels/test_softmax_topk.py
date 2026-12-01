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

TOPK = 8
N_TOKENS = 8

# SelectTopK pads the candidate count up to 4 * SORT_BLOCK_SIZE (128) and always runs
# vmrgsort4's fixed 4-way merge, so n_routed_experts below 128 exercises the padded path
# (InitSortTail + PadCalcTail). 64 is the critical case: CalcSoftmax() runs only
# DIV_ROUND_UP(64, VECTOR_MAX_NUM_OF_FP32=64) = 1 repeat, i.e. it writes lanes [0,64) and
# never touches the [64,128) padding, so those lanes MUST be re-pinned to FLOAT_MIN per
# token or vmrgsort4 merges uninitialised garbage into the top-K. (96 would cover its own
# padding -- DIV_ROUND_UP(96,64) = 2 repeats writes all 128 lanes -- but it is not
# expressible here: the routing bitmap is carried as int64, while the kernel strides GM by
# n_routed_experts/32 uint32 = 12 bytes per token. See test_sqrtsoftplus_hash_topk.py, which
# uses an int32 carrier and therefore does cover 96.)
#
# Above 128 candidates SelectTopK() must also fold the leftover sort blocks into the
# merge: vmrgsort4 handles at most 4 * SORT_BLOCK_SIZE candidates per call. 192 exercises
# a two-block tail, 256 a four-block one; without the tail loop the top-K is picked from
# the first 128 candidates only, which silently mis-routes most tokens of a 256-expert
# softmax model (measured: 32/32 tokens wrong at 256, 31/32 at 192). 512 covers the
# Qwen3.8-Max generation (512 experts, same qwen3_5_moe path).
EXPERT_COUNTS = [64, 128, 192, 256, 512]


def dtype_id(dtype):
    return str(dtype).removeprefix("torch.")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=dtype_id)
@pytest.mark.parametrize("n_routed_experts", EXPERT_COUNTS, ids=lambda x: f"experts{x}")
def test_softmax_topk(runtime, n_routed_experts, dtype):
    # BIT1 routing bitmap, carried on the torch side as int64: one bit per expert,
    # 64 experts per word. The kernel strides GM by n_routed_experts/32 uint32 and DMAs
    # exactly n_routed_experts/8 bytes per token, which is a whole number of int64 words
    # precisely when n_routed_experts is a multiple of 64 -- hence EXPERT_COUNTS above.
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

    # The kernel computes softmax entirely in fp32 and only rounds at the output DMA,
    # whereas the reference above rounds through `dtype` at every step. For bf16 that
    # leaves ~2 ulp of legitimate divergence on normalised weights (~0.125 each), so a
    # single 1e-5 tolerance would flag pre-existing rounding rather than a real defect.
    w_atol = 1e-5 if dtype == torch.float32 else 4e-3
    tag = f"experts={n_routed_experts}, dtype={dtype}"
    torch.testing.assert_close(standard_indices_out, xlite_indices_out, atol=0, rtol=0, msg=f"indices mismatch ({tag})")
    torch.testing.assert_close(
        standard_weights_out, xlite_weights_out, atol=w_atol, rtol=1e-3, msg=f"weights mismatch ({tag})"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
