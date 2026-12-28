#!/usr/bin/python3
#
# Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""Single-op test for the MSD W4A8 post-stage kernel `msd_merge_dequant`.

Collected by the default pytest run; also directly executable:
``python tests/kernels/test_msd_dequant.py``.

In the end-to-end MSD pipeline, the Mid-stage INT4×INT4 matmul produces a
row-merged result of shape [2*m, n] interleaved by token: rows (2r, 2r+1) hold
(Y_low, Y_high) for token r. The post-stage op takes this single merged matrix
(no separate y_high/y_low pointers) and computes:

  Y[r] = (Y_high[2r+1] * 16 + Y_low[2r] + scale_bias[col]) * perTokenScale[row]

where
  y_merged      : fp16 [2*m, n]  — interleaved (2r = low, 2r+1 = high)
  scale_bias    : fp32 [n]       — per-column low-nibble -8 offset compensation
  perTokenScale : fp32 [m]       — per-row activation dequant scale
  out           : bf16 [m, n]

pnum_tokens (DP-pad real token count) is passed as nullptr on the C++ side, so
the kernel uses m as the real output row count.
"""

import sys

import pytest
import torch
import torch_npu  # noqa: F401

from tests.models.weight_utils import npu_soc_name
from xlite._C import msd_merge_dequant

XLITE_COVERAGE_KERNEL_PREFIXES = ("msd_merge_dequant_",)

# (m, n) test cases — m output rows, n columns. Small N (n <= the arch cap) stays within
# the kernel's single-row UB layout; [8, cap] pins it. Cap re-derives per arch (issue #47).
_MSD_3510 = (npu_soc_name() or "").startswith("Ascend950")
MSD_MERGE_DEQUANT_MAX_N = 10496 if _MSD_3510 else 8064
CASES = [
    pytest.param(8, 96, id="m8-n96"),
    pytest.param(40, 512, id="m40-n512"),
    pytest.param(200, 2048, id="m200-n2048"),
    pytest.param(1, 2048, id="m1-n2048"),
    pytest.param(8192, 6144, id="m8192-n6144"),
    pytest.param(8, MSD_MERGE_DEQUANT_MAX_N, id="m8-n-max-ub"),
]
# A5 only: n 8192 is the first 128-multiple past the two-row Cast uint8 wrap (the wrapped
# cast skipped the fp16->fp32 conversion entirely). Pins the per-row split cast.
if _MSD_3510:
    CASES.append(pytest.param(8, 8192, id="m8-n8192-castwrap"))

# Multi-expert cases: per-expert scale_bias must be selected by the row's expert
# id (counts prefix sums), including skewed splits that force frequent expert
# switches inside each block's strided row sequence.
MULTI_CASES = [
    pytest.param(200, 4096, 4, [50, 50, 50, 50], id="m200-n4096-e4-even"),
    pytest.param(200, 4096, 8, [80, 40, 20, 18, 15, 12, 10, 5], id="m200-n4096-e8-skewed"),
    pytest.param(8192, 4096, 3, [4096, 3072, 1024], id="m8192-n4096-e3-skewed"),
]

# Determinism cases: bias_buf is reused across an expert's rows and reloaded on
# expert switches, so multi-expert row layouts stress the MTE2-overwrite vs V-read
# interleaving (a single expert never reloads after its first row and cannot expose
# it). RUNS identical launches must produce bit-identical output.
DETERMINISM_RUNS = 10

DETERMINISM_CASES = [
    # (m, n, num_experts, token_counts) — None splits m evenly across experts.
    pytest.param(8, 96, 1, None, id="m8-n96-e1-even"),
    pytest.param(40, 512, 1, None, id="m40-n512-e1-even"),
    pytest.param(200, 2048, 1, None, id="m200-n2048-e1-even"),
    pytest.param(200, 4096, 1, None, id="m200-n4096-e1-even"),
    pytest.param(200, 6144, 1, None, id="m200-n6144-e1-even"),
    pytest.param(200, 4096, 4, None, id="m200-n4096-e4-even"),
    pytest.param(200, 4096, 8, [80, 40, 20, 18, 15, 12, 10, 5], id="m200-n4096-e8-skewed"),
    # Real prefill scale: expertsSorted rows x inter*2, skewed routing counts.
    pytest.param(
        33760,
        4096,
        8,
        [8640, 6800, 5200, 4400, 3200, 2800, 2000, 720],
        id="m33760-n4096-e8-prefill-skewed",
    ),
]


def msd_merge_dequant_ref(y_merged, scale_bias, per_token_scale):
    """Pure-torch reference for the MSD merge + bias + per-token dequant.

    Args:
        y_merged:        fp16 [2*m, n]  (interleaved: rows 2r = low, 2r+1 = high)
        scale_bias:      fp32 [n]
        per_token_scale: fp32 [m]
    Returns:
        bf16 [m, n]
    """
    y_low = y_merged[0::2].float()  # rows 0, 2, 4, ... = low
    y_high = y_merged[1::2].float()  # rows 1, 3, 5, ... = high
    merged = y_high * 16.0 + y_low  # [m, n]
    merged = merged + scale_bias.float().view(1, -1)  # per-column bias
    merged = merged * per_token_scale.float().view(-1, 1)  # per-row scale
    return merged.to(torch.bfloat16)


def msd_merge_dequant_multi_ref(y_merged, scale_biases, counts, per_token_scale):
    """Multi-expert reference: row r's scale_bias is picked by its expert id,
    located via the per-expert token counts (rows are grouped by expert on the
    row axis, in counts order)."""
    num_experts = len(counts)
    y_low = y_merged[0::2].float()
    y_high = y_merged[1::2].float()
    merged = y_high * 16.0 + y_low  # [m, n]
    expert_ids = torch.repeat_interleave(torch.arange(num_experts, device=y_merged.device), counts.to(y_merged.device))
    bias_matrix = torch.cat([b.view(1, -1) for b in scale_biases], dim=0)  # [E, n]
    merged = merged + bias_matrix[expert_ids]  # [m, n]
    merged = merged * per_token_scale.float().view(-1, 1)
    return merged.to(torch.bfloat16)


@pytest.mark.parametrize("m,n", CASES)
def test_msd_merge_dequant(runtime, m, n):
    # Random inputs. Keep magnitudes modest so fp16->fp32->bf16 round-trips
    # cleanly; per_token_scale must be nonzero.
    y_low = torch.randn(m, n, dtype=torch.float16)
    y_high = torch.randn(m, n, dtype=torch.float16)
    # Row-merged [2*m, n] interleaved: rows (2r, 2r+1) = (low, high) for token r.
    y_merged = torch.stack([y_low, y_high], dim=1).reshape(2 * m, n)
    scale_bias = torch.randn(1, n, dtype=torch.float32)
    per_token_scale = torch.randn(m, dtype=torch.float32)
    per_token_scale = torch.where(per_token_scale == 0, torch.ones_like(per_token_scale), per_token_scale)
    out = torch.empty(m, n, dtype=torch.bfloat16)

    # torch reference (compute on NPU in fp32, same as kernel's fp32 chain)
    expected = msd_merge_dequant_ref(y_merged, scale_bias, per_token_scale)

    # New multi-expert signature: scale_biases (per-expert [n] list) + counts.
    # Single-expert case = one expert with counts=[m].
    counts = torch.tensor([m], dtype=torch.int32)
    torch.npu.synchronize()
    msd_merge_dequant(runtime, y_merged, [scale_bias], counts, per_token_scale, out)
    torch.npu.synchronize()

    # bf16 has ~3 decimal digits of precision; atol=1, rtol=1/64 are generous
    # enough for the merge+bias+scale chain while still catching real bugs.
    torch.testing.assert_close(expected, out, atol=1, rtol=1 / 64)


@pytest.mark.parametrize("m,n,num_experts,token_counts", MULTI_CASES)
def test_msd_merge_dequant_multi(runtime, m, n, num_experts, token_counts):
    assert sum(token_counts) == m
    y_low = torch.randn(m, n, dtype=torch.float16)
    y_high = torch.randn(m, n, dtype=torch.float16)
    y_merged = torch.stack([y_low, y_high], dim=1).reshape(2 * m, n)
    scale_biases = [torch.randn(1, n, dtype=torch.float32) for _ in range(num_experts)]
    per_token_scale = torch.randn(m, dtype=torch.float32)
    per_token_scale = torch.where(per_token_scale == 0, torch.ones_like(per_token_scale), per_token_scale)
    counts = torch.tensor(token_counts, dtype=torch.int32)
    out = torch.empty(m, n, dtype=torch.bfloat16)

    expected = msd_merge_dequant_multi_ref(y_merged, scale_biases, counts, per_token_scale)

    torch.npu.synchronize()
    msd_merge_dequant(runtime, y_merged, scale_biases, counts, per_token_scale, out)
    torch.npu.synchronize()

    torch.testing.assert_close(expected, out, atol=1, rtol=1 / 64)


def check_determinism(runtime, m, n, num_experts, token_counts, runs=DETERMINISM_RUNS):
    """Run the kernel `runs` times on identical inputs, asserting bit-identity.

    Any row the kernel fails to write stays detectable via the NaN sentinel
    written into out before each launch."""
    torch.manual_seed(12345)
    y_merged = torch.randn(2 * m, n, dtype=torch.float16)
    per_token_scale = torch.randn(m, dtype=torch.float32)
    per_token_scale = torch.where(per_token_scale == 0, torch.ones_like(per_token_scale), per_token_scale)
    scale_biases = [torch.randn(1, n, dtype=torch.float32) for _ in range(num_experts)]
    if token_counts is not None:
        assert sum(token_counts) == m, f"sum(token_counts)={sum(token_counts)} != m={m}"
        counts = torch.tensor(token_counts, dtype=torch.int32)
    else:
        base = m // num_experts
        rem = m - base * num_experts
        counts_list = [base + (1 if i < rem else 0) for i in range(num_experts)]
        counts = torch.tensor(counts_list, dtype=torch.int32)

    out = torch.empty(m, n, dtype=torch.bfloat16)
    out0 = None
    all_same = True
    max_diff = 0.0
    fail_msgs = []
    for i in range(runs):
        # NaN sentinel: any row the kernel fails to write stays detectable.
        out.fill_(float("nan"))
        torch.npu.synchronize()
        msd_merge_dequant(runtime, y_merged, scale_biases, counts, per_token_scale, out)
        torch.npu.synchronize()
        if i == 0:
            out0 = out.clone()
            continue
        # bit-equality fast path: torch.equal is the same predicate as
        # neq == 0 (NaN positions count as differing on both), and it avoids
        # the full-size fp32 upcast/subtract/abs chain that dominated the
        # case peak across the 10-run loop
        if torch.equal(out0, out):
            continue
        all_same = False
        diff = (out0.float() - out.float()).abs()
        md = diff.max().item()
        max_diff = max(max_diff, md)
        neq = (out0 != out).sum().item()
        idx = torch.where(out0 != out)
        r0, c0 = idx[0][0].item(), idx[1][0].item()
        fail_msgs.append(
            f"run{i} vs run0: {neq} elems differ, max_diff={md:.6f}, "
            f"first at [{r0},{c0}]: run0={out0[r0, c0].item()} "
            f"run{i}={out[r0, c0].item()}"
        )
    assert all_same, f"max_diff={max_diff:.6f}\n" + "\n".join(fail_msgs)


@pytest.mark.parametrize("m,n,num_experts,token_counts", DETERMINISM_CASES)
def test_msd_merge_dequant_determinism(runtime, m, n, num_experts, token_counts):
    check_determinism(runtime, m, n, num_experts, token_counts)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
