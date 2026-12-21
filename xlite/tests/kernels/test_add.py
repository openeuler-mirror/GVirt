#!/usr/bin/python3
#
# Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""xlite add vs torch_npu elementwise add.

Collected by the default pytest run; also directly executable:
``python tests/kernels/test_add.py``.
"""

import sys

import pytest
import torch
import torch_npu  # noqa: F401

from xlite._C import add

XLITE_COVERAGE_KERNEL_PREFIXES = ("add_",)

DTYPES = [torch.float16, torch.bfloat16]


@pytest.mark.parametrize("seed", range(20), ids=lambda x: f"seed{x}")
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda x: str(x).removeprefix("torch."))
def test_add(runtime, dtype, seed):
    torch.manual_seed(seed)
    x = torch.randn(8, 2048, dtype=dtype)
    y = torch.randn(8, 2048, dtype=dtype)
    z = torch.empty(8, 2048, dtype=dtype)

    standard = x + y

    torch.npu.synchronize()
    add(runtime, x, y, z)
    torch.npu.synchronize()

    # Identical inputs into the same elementwise op: only a real kernel bug
    # (wrong operand, wrong addressing) can miss this tolerance.
    torch.testing.assert_close(standard, z, atol=1e-5, rtol=1e-3)


@pytest.mark.parametrize(
    "shape",
    [(8, 2080), (3, 96), (5, 2064)],
    ids=lambda x: f"{'x'.join(map(str, x))}",
)
@pytest.mark.parametrize("seed", range(4), ids=lambda x: f"seed{x}")
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda x: str(x).removeprefix("torch."))
def test_add_repeat_envelope_tail(runtime, dtype, seed, shape):
    """Row widths on the 32B DMA grid but off the 64-lane fp32 repeat envelope.

    The kernel computes over the padded repeat envelope (segment slack
    absorbs the tail lanes) while the GM load/store windows stay at the
    32B-rounded row width, so lanes past the row width must never leak into
    the result.
    """
    torch.manual_seed(seed)
    x = torch.randn(shape, dtype=dtype)
    y = torch.randn(shape, dtype=dtype)
    z = torch.empty(shape, dtype=dtype)

    standard = x + y

    torch.npu.synchronize()
    add(runtime, x, y, z)
    torch.npu.synchronize()

    torch.testing.assert_close(standard, z, atol=1e-5, rtol=1e-3)


@pytest.mark.parametrize(
    "shape",
    [(8, 2041), (13, 999), (1, 17)],
    ids=lambda x: f"{'x'.join(map(str, x))}",
)
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda x: str(x).removeprefix("torch."))
def test_add_unaligned_rows_rejected(runtime, dtype, shape):
    """A row width not a multiple of 16 must be rejected by the host.

    The kernel stages whole rows through block-aligned GM/UB DMA windows, so
    such a width misaligns both the GM row addresses and the UB staging
    window — the device faults with 507035 (verified on the legacy build
    too). The host used to let it through; now it fails fast.
    """
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=dtype)
    y = torch.randn(shape, dtype=dtype)
    z = torch.empty(shape, dtype=dtype)

    torch.npu.synchronize()
    with pytest.raises(RuntimeError, match="multiple of 16"):
        add(runtime, x, y, z)


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda x: str(x).removeprefix("torch."))
def test_add_row_width_over_repeat_limit_rejected(runtime, dtype):
    """A row wider than 255 x 64-lane repeats must be rejected by the host.

    The kernel computes each row as a whole 64-lane fp32 repeat envelope with
    a uint8 repeat count: 16336 lanes wrap the count to zero and silently
    corrupt the output (the pre-migration kernel had the same hardware field
    limit). The host used to let it through; now it fails fast.
    """
    torch.manual_seed(0)
    x = torch.randn(2, 16336, dtype=dtype)
    y = torch.randn(2, 16336, dtype=dtype)
    z = torch.empty(2, 16336, dtype=dtype)

    torch.npu.synchronize()
    with pytest.raises(RuntimeError, match="16320"):
        add(runtime, x, y, z)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
