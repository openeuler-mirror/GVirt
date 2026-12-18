#!/usr/bin/env python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""Test hc_mean_collapse: weight-free mean over hcMult MHC streams (GLM-5.3 head).

y[m, hidden] = (1/hcMult) * sum_h x[m, h*hidden + j], accumulated in fp32.
Only BF16/FP16 hidden-state dtypes are supported.

Collected by the default pytest run; also directly executable:
``python tests/kernels/test_hc_mean_collapse.py``.
"""

import sys

import pytest
import torch
import torch_npu  # noqa: F401

from xlite._C import hc_mean_collapse

XLITE_COVERAGE_KERNEL_PREFIXES = ("hc_mean_collapse_",)

DTYPES = [torch.bfloat16, torch.float16]

CASES = [
    pytest.param((1, 4, 4096), id="m1-hc4-hidden4096"),
    pytest.param((4, 4, 4096), id="m4-hc4-hidden4096"),
    pytest.param((8, 4, 4096), id="m8-hc4-hidden4096"),
    pytest.param((2, 2, 128), id="m2-hc2-hidden128"),
]

# Fail-closed host guards: the Dtype->fp32 convert runs in 64-element repeats
# (no tail handling) and the fp32 working set must fit the 192KB UB budget.
REJECTION_CASES = [
    pytest.param((2, 4, 100), id="hidden-not-multiple-of-64"),
    pytest.param((2, 4, 24576), id="ub-budget-exceeded"),
]


def torch_hc_mean_collapse(x, m, hc_mult, hidden):
    return x.view(m, hc_mult, hidden).float().mean(dim=1).to(x.dtype)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d).removeprefix("torch."))
def test_hc_mean_collapse(runtime, dtype, case):
    m, hc_mult, hidden = case
    x = torch.randn(m, hc_mult * hidden, dtype=dtype)
    ref = torch_hc_mean_collapse(x, m, hc_mult, hidden)
    out = torch.empty(m, hidden, dtype=dtype)

    torch.npu.synchronize()
    hc_mean_collapse(runtime, x, out, m, hc_mult, hidden)
    torch.npu.synchronize()

    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-3)


@pytest.mark.parametrize("case", REJECTION_CASES)
def test_hc_mean_collapse_rejects_invalid_geometry(runtime, case):
    m, hc_mult, hidden = case
    x = torch.randn(m, hc_mult * hidden, dtype=torch.bfloat16)
    out = torch.empty(m, hidden, dtype=torch.bfloat16)

    with pytest.raises(RuntimeError, match="hidden|UB"):
        torch.npu.synchronize()
        hc_mean_collapse(runtime, x, out, m, hc_mult, hidden)
        torch.npu.synchronize()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
