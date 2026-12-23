#!/usr/bin/python3
#
# Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""xlite dequant vs a torch reference, with and without per-row scales.

Collected by the default pytest run; also directly executable:
``python tests/kernels/test_dequant.py``.
"""

import sys

import pytest
import torch
import torch_npu  # noqa: F401

from xlite._C import dequant

XLITE_COVERAGE_KERNEL_PREFIXES = ("dequant_",)

_STD_CHUNK_ROWS = 4096

cases = [
    [8192, 768],
    [16, 2048],
    [20000, 5120],
    [40, 192],
    [5, 6144],
    [5, 12288],
    [5418, 18432],
    # ---- 2D row-batched path (n % 16 == 0 but n % 64 != 0) ----
    [3, 48],  # minimal: colsPad=128, single-row groups
    [17, 96],  # odd rows, single group per tile
    [8192, 2048],  # m0 aligns to groups of 6 rows: full groups + matrix-tail r=8
    [8192, 2064],  # colsPad=2176 -> 5 rows/group, tail group r=1
    [20000, 8208],  # colsPad=8320 -> 1 row/group, multi-group loop
]


@pytest.mark.parametrize("has_scale", [True, False], ids=lambda x: "scale" + str(int(x)))
@pytest.mark.parametrize("case", cases, ids=lambda x: f"m{x[0]}_n{x[1]}")
def test_dequant(runtime, case, has_scale):
    m, n = case
    inout = torch.randn(m, n, dtype=torch.float16)
    scales = torch.randn(m, dtype=torch.float)

    # torch rounds to nearest, ties to even. Row-chunked: the one-shot form
    # upcasts the full [m, n] to fp32 twice (dominating the case peak); the
    # math is elementwise, so chunking is bit-identical.
    standard = torch.empty(m, n, dtype=torch.bfloat16)
    for rs in range(0, m, _STD_CHUNK_ROWS):
        re_ = min(rs + _STD_CHUNK_ROWS, m)
        if has_scale:
            standard[rs:re_] = (inout[rs:re_].to(torch.float) * scales[rs:re_].unsqueeze(-1)).to(torch.bfloat16)
        else:
            standard[rs:re_] = inout[rs:re_].to(torch.float).to(torch.bfloat16)

    torch.npu.synchronize()
    dequant(runtime, inout, scales, inout, has_scale)

    inout = inout.view(torch.bfloat16)
    torch.testing.assert_close(standard, inout, atol=1e-5, rtol=1e-3)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
