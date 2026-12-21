#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""Test concat_col against torch.cat along the last dimension.

Covers uniform and unaligned column widths, 2D/3D shapes, a single row, a
single input, and a column wider than half of UB (the chunked path).
Collected by the default pytest run; also directly executable:
``python tests/kernels/test_concat_col.py``.
"""

import pytest
import torch
import torch_npu  # noqa: F401

from xlite._C import concat_col

XLITE_COVERAGE_KERNEL_PREFIXES = ("concat_col",)

DTYPES = [torch.bfloat16, torch.float16]

# (leading shape, column widths). The odd widths produce arbitrary byte
# offsets; the last case crosses the half-UB chunk boundary.
CASES = [
    pytest.param(((8, 4096), [2048, 2048, 2048]), id="3d-uniform"),
    pytest.param(((4, 128), [100, 7, 333, 1, 42]), id="3d-odd-widths"),
    pytest.param(((1024,), [512, 256, 768]), id="2d"),
    pytest.param(((1,), [64, 128, 32]), id="single-row"),
    pytest.param(((256,), [1024]), id="single-input"),
    pytest.param(((2,), [60000, 1000]), id="wide"),
]


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d).removeprefix("torch."))
def test_concat_col(runtime, dtype, case):
    shape_rows, widths = case
    inputs = [torch.randn(*shape_rows, w, dtype=dtype) for w in widths]
    out = torch.empty(*shape_rows, sum(widths), dtype=dtype)

    torch.npu.synchronize()
    concat_col(runtime, inputs, out)
    torch.npu.synchronize()

    # Byte-wise copy: the result must be exactly equal.
    assert torch.equal(out, torch.cat(inputs, dim=-1))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
