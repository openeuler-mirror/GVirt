#!/usr/bin/python3
#
# Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""silu_and_mul kernel tests (migrated from the legacy loop script).

Collected by the default pytest run; also directly executable:
``python tests/kernels/test_silu_and_mul.py``.
"""

import sys

import pytest
import torch
import torch_npu  # noqa: F401

from xlite._C import silu_and_mul

M = 41  # rows, matches the legacy script and the issue #40 reproduction
DIMS = [2304, 6400]

# fp32 op-order flips the final rounding by 1 output ULP; a 1-ULP bf16 error
# is 2^-7 = 0.78% relative, so bf16 needs an ULP-aware rtol. The clamp output
# magnitude scales ~ L*L, and fp16 silu underflows for gate < -11.09 (error
# <= 1.693e-4 * limit, absorbed by atol).
TOLERANCES = {
    torch.float: (2e-5, 2e-3),
    torch.float16: (2e-5, 2e-3),
    torch.bfloat16: (2e-2, 1e-2),
}
CLAMP_TOLERANCES = {
    torch.float: (2e-5, 2e-3),
    torch.float16: (2e-3, 2e-3),
    torch.bfloat16: (2e-2, 1e-2),
}

# Hidden-size byte budget of one UB piece (SILU_AND_MUL_MAX_HIDDENSIZE_BYTES,
# issue #40): fp16/fp32 slices wider than 38912 bytes hang the tile loop, so
# the host rejects them; bf16 splits wide rows and is exempt — 19520 is
# split-aligned (4 x 4880, 32B segments), unaligned widths (e.g. 19457) drop
# the dim % split tail columns (pre-existing defect, out of scope).
HIDDEN_BUDGET_DIMS = [
    (torch.float, 9728, True),
    (torch.float16, 19456, True),
    (torch.bfloat16, 19520, True),
    (torch.float, 9729, False),  # issue #40 repro
    (torch.float16, 19457, False),
]
HIDDEN_BUDGET_IDS = [
    "fp32-9728",
    "fp16-19456",
    "bf16-19520-split",
    "fp32-9729-rejected",
    "fp16-19457-rejected",
]


def _silu_mul_reference(gate, up, dtype):
    # Single-rounding semantics: silu in fp32, one final round to the dtype.
    return (torch.nn.functional.silu(gate.float()) * up.float()).to(dtype)


@pytest.mark.parametrize("dim", DIMS)
@pytest.mark.parametrize("dtype", TOLERANCES, ids=lambda x: str(x).removeprefix("torch."))
def test_silu_and_mul(runtime, dtype, dim):
    input = torch.randn(M, dim * 2, dtype=dtype)
    output = torch.empty(M, dim, dtype=dtype)
    d = input.shape[-1] // 2
    standard = _silu_mul_reference(input[..., :d], input[..., d:], dtype)

    torch.npu.synchronize()
    silu_and_mul(runtime, input, output)
    torch.npu.synchronize()

    atol, rtol = TOLERANCES[dtype]
    torch.testing.assert_close(standard, output, atol=atol, rtol=rtol)


@pytest.mark.parametrize("swiglu_limit", [2.0, 10.0])
@pytest.mark.parametrize("dim", DIMS)
@pytest.mark.parametrize("dtype", TOLERANCES, ids=lambda x: str(x).removeprefix("torch."))
def test_silu_and_mul_swiglu_limit(runtime, dtype, dim, swiglu_limit):
    """Clamp path: up = clamp(up, -L, L), gate = clamp(gate, max=L)."""
    input = torch.randn(M, dim * 2, dtype=dtype) * 20.0
    output = torch.empty(M, dim, dtype=dtype)
    d = input.shape[-1] // 2
    gate = torch.clamp(input[..., :d], max=swiglu_limit)
    up = torch.clamp(input[..., d:], min=-swiglu_limit, max=swiglu_limit)
    standard = _silu_mul_reference(gate, up, dtype)

    torch.npu.synchronize()
    silu_and_mul(runtime, input, output, swiglu_limit=swiglu_limit)
    torch.npu.synchronize()

    atol, rtol = CLAMP_TOLERANCES[dtype]
    torch.testing.assert_close(standard, output, atol=atol, rtol=rtol)


@pytest.mark.parametrize("dtype,dim,accepted", HIDDEN_BUDGET_DIMS, ids=HIDDEN_BUDGET_IDS)
def test_hidden_budget(runtime, dtype, dim, accepted):
    """At the 38912B hidden-slice budget: compute, or get host-rejected."""
    input = torch.randn(M, dim * 2, dtype=dtype)
    output = torch.empty(M, dim, dtype=dtype)

    if accepted:
        d = input.shape[-1] // 2
        standard = _silu_mul_reference(input[..., :d], input[..., d:], dtype)
        torch.npu.synchronize()
        silu_and_mul(runtime, input, output)
        torch.npu.synchronize()
        atol, rtol = TOLERANCES[dtype]
        torch.testing.assert_close(standard, output, atol=atol, rtol=rtol)
    else:
        torch.npu.synchronize()
        with pytest.raises(RuntimeError, match="must be <= 38912 bytes"):
            silu_and_mul(runtime, input, output)
        torch.npu.synchronize()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
