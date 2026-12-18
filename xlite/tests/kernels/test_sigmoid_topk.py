#!/usr/bin/python3
#
# Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""Correctness test for the sigmoid_topk kernel (MoE expert selection).

Covers grouped/ungrouped routing, presence/absence of the correction bias, and
non-64-multiple expert counts. Collected by the default pytest run; also directly
executable: ``python tests/kernels/test_sigmoid_topk.py``.
"""

import math
import sys

import numpy as np
import pytest
import torch
import torch_npu  # noqa: F401

from xlite._C import sigmoid_topk

XLITE_COVERAGE_KERNEL_PREFIXES = ("sigmoid_topk_",)

N_TOKENS = 9
SCALE = 2.5

# (n_routed_experts, n_group, topk_group, topK, has_bias)
MODELS = [
    pytest.param(160, 1, 1, 8, True, id="e160-g1-tg1-k8-bias"),
    pytest.param(256, 8, 4, 8, True, id="e256-g8-tg4-k8-bias"),
    pytest.param(256, 1, 1, 8, True, id="e256-g1-tg1-k8-bias"),
    # GLM-4.7-Flash: 64 routed experts, no expert groups, top-4, sigmoid scoring, no
    # e_score_correction_bias. nScores == 64 < 4 * SORT_BLOCK_SIZE underflowed the
    # merge-sort tail length (vmrgsort4 read/wrote past its UB scratch) and the missing
    # bias made the kernel DMA from a null GM address.
    pytest.param(64, 1, 1, 4, True, id="e64-g1-tg1-k4-bias"),
    pytest.param(64, 1, 1, 4, False, id="e64-g1-tg1-k4-nobias"),
    # 96 routed experts, nGroup=1: a non-64-multiple below 128. CalcGroupScores' vadd
    # spans DIV_ROUND_UP(96, 64) = 2 repeats = 128 lanes and rewrites the [96,128) sort
    # padding every token, so PadScoresTail() must re-pin those lanes to FLOAT_MIN after
    # the V-pipe writes (fenced with PIPE_ALL) or vmrgsort4 merges garbage into the
    # top-K; the int32 bitmap carrier supports non-64-multiple counts (int64 does not).
    pytest.param(96, 1, 1, 8, True, id="e96-g1-tg1-k8-bias"),
]
DTYPES = [torch.bfloat16, torch.float32]


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda x: str(x).removeprefix("torch."))
@pytest.mark.parametrize("n_routed_experts,n_group,topk_group,topK,has_bias", MODELS)
def test_sigmoid_topk(runtime, dtype, n_routed_experts, n_group, topk_group, topK, has_bias):
    n_indices_map = math.ceil(n_routed_experts / 32)
    scores = torch.randn(N_TOKENS, n_routed_experts, dtype=dtype)
    if has_bias:
        bias = torch.randn(n_routed_experts, dtype=torch.float32)
    else:
        # Empty tensor -> XTensor.ptr == nullptr -> device skips the bias DMA and the add.
        bias = torch.empty(0, dtype=torch.float32)
    indices = torch.arange(n_routed_experts, dtype=torch.int32)
    xlite_indices_out = torch.empty(N_TOKENS, n_indices_map, dtype=torch.int32)
    xlite_weights_out = torch.empty(N_TOKENS, n_routed_experts, dtype=dtype)

    # The kernel converts bf16 scores to fp32 (vconv_bf162f32) and computes the whole
    # sigmoid / bias-add / select / normalize chain in fp32, rounding to bf16 only on the
    # way out. A bf16 reference sigmoid introduces a ~1 ULP (0.004 near 0.5) systematic
    # offset, enough to flip the ranking of two experts on the topK boundary — a spurious
    # mismatch that shows up only for bf16 and only on some draws. Match the kernel: fp32
    # throughout, cast at the end.
    scores_sigmoid = scores.float().sigmoid()
    standard_sigmoid = (scores_sigmoid + bias) if has_bias else scores_sigmoid
    group_scores = standard_sigmoid.view(-1, n_group, n_routed_experts // n_group).topk(2, dim=-1)[0].sum(dim=-1)
    group_idx = torch.topk(group_scores, k=topk_group, dim=-1, sorted=False)[1]
    group_mask = torch.zeros_like(group_scores)
    group_mask.scatter_(1, group_idx, 1)
    score_mask = group_mask.unsqueeze(-1).expand(-1, n_group, n_routed_experts // n_group).reshape(-1, n_routed_experts)
    standard_sigmoid = standard_sigmoid.masked_fill(~score_mask.bool(), 0.0)
    standard_indices = torch.topk(standard_sigmoid, k=topK, dim=-1, sorted=False)[1]
    standard_indices, _ = torch.sort(standard_indices, descending=False)
    standard_weights = scores_sigmoid.gather(1, standard_indices)
    standard_weights = standard_weights / standard_weights.sum(dim=-1, keepdim=True)
    standard_weights = standard_weights * SCALE
    standard_weights = standard_weights.to(dtype)

    torch.npu.synchronize()
    sigmoid_topk(
        runtime, scores, indices, bias, SCALE, xlite_weights_out, xlite_indices_out, n_group, topk_group, topK, True
    )
    torch.npu.synchronize()

    # Convert Xlite outputs from bitmaps to lists of indices
    xlite_indices_cpu = xlite_indices_out.cpu()
    xlite_indices = torch.zeros(*standard_indices.shape, dtype=torch.int32)
    for i in range(N_TOKENS):
        bitmap = 0
        for j in reversed(range(xlite_indices_cpu.shape[1])):
            bitmap = (bitmap << 32) | int(np.uint32(xlite_indices_cpu[i][j]))

        for pos in range(n_routed_experts):
            if bitmap & (1 << pos):
                xlite_indices[i][j] = pos
                j += 1

    # Convert Xlite weights from sparse format to a sorted list
    mask = xlite_weights_out != 0
    xlite_weights = torch.masked_select(xlite_weights_out, mask).reshape(standard_weights.shape)

    cfg = (
        f"n_routed_experts={n_routed_experts}, n_group={n_group}, "
        f"topk_group={topk_group}, topK={topK}, has_bias={has_bias}, dtype={dtype}"
    )
    # Compare scores and weights. Score values may become very close after applying sigmoid
    # function. As long as both algorithms select elements with close sigmoid values it does
    # not matter which ones are chosen.
    torch.testing.assert_close(
        standard_indices.to(dtype=torch.int32), xlite_indices, atol=1e-4, rtol=1e-2, msg=f"sigmoid_topk indices {cfg}"
    )
    torch.testing.assert_close(standard_weights, xlite_weights, atol=1e-4, rtol=1e-2, msg=f"sigmoid_topk weights {cfg}")


@pytest.mark.parametrize("topK", [9, 16], ids=["k9", "k16"])
def test_sigmoid_topk_rejects_topk_above_8(runtime, topK):
    """Negative gate: topK > 8 must fail fast at the host (issue #70).

    The kernel's weight-gather idiom computes byte offsets with Muls
    srcBlkStride=0, so only indicesTopK[0..7] ever reach the 64-lane Gather;
    a larger topK would silently duplicate the first 8 experts' weights into
    lanes [8, topK) and poison the ReduceSum(topK) normalization denominator.
    XliteOpSigmoidTopK rejects it before launching (MOE_GATE_MAX_TOPK).
    """
    n_routed_experts = 256
    scores = torch.randn(1, n_routed_experts, dtype=torch.float32)
    bias = torch.randn(n_routed_experts, dtype=torch.float32)
    indices = torch.arange(n_routed_experts, dtype=torch.int32)
    weights_out = torch.empty(1, n_routed_experts, dtype=torch.float32)
    indices_out = torch.empty(1, math.ceil(n_routed_experts / 32), dtype=torch.int32)

    torch.npu.synchronize()
    with pytest.raises(RuntimeError, match=rf"topK={topK} .*topK <= 8"):
        sigmoid_topk(runtime, scores, indices, bias, SCALE, weights_out, indices_out, 1, 1, topK, True)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
