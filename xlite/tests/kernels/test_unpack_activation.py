#!/usr/bin/python3
#
# Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""Test unpack_activation: split INT8 activations into packed INT4 nibbles.

Each token's low/high 4-bit halves are written to adjacent output rows
([2m, n/2]). Collected by the default pytest run; also directly executable:
``python tests/kernels/test_unpack_activation.py``.
"""

import sys

import pytest
import torch
import torch_npu  # noqa: F401

from xlite._C import unpack_activation

XLITE_COVERAGE_KERNEL_PREFIXES = ("unpack_activation_",)

CASES = [
    pytest.param(20, 64, id="m20-n64"),
    pytest.param(100, 6144, id="m100-n6144"),
    pytest.param(20000, 2048, id="m20000-n2048"),
    pytest.param(33, 512, id="m33-n512-chunk-tail"),
    pytest.param(7, 1024, id="m7-n1024-chunk-tail"),
    pytest.param(5, 256, id="m5-n256-chunk-tail"),
    pytest.param(8, 8192, id="m8-n8192-chunk-r2"),
    pytest.param(64, 192, id="m64-n192-legacy"),
    pytest.param(9, 768, id="m9-n768-legacy"),
    pytest.param(9, 100, id="m9-n100-legacy-khalf50"),
]


def test_unpack_activation_k_ub_reject(runtime):
    """k beyond the UB layout bound fails fast at the host (arch-independent bound)."""
    x = torch.randint(-128, 128, (4, 24576), dtype=torch.int8)
    z = torch.empty(8, 12288, dtype=torch.int8)
    with pytest.raises(RuntimeError, match="UB layout bound"):
        unpack_activation(runtime, x, z)


def pack_int4_to_int8(x):
    if x.dtype != torch.int8:
        raise TypeError(f"dtype of x should be int8, but get: {x.dtype}")
    if x.shape[-1] % 2 != 0:
        raise ValueError(f"last dim should be even, but get: {x.shape}")
    # int8 packing is little-endian here.
    a = x[..., 1::2]
    b = x[..., 0::2]
    b_adjusted = torch.where(b < 0, b + 16, b)

    result = a * 16 + b_adjusted
    return result


def msd_split_activation_int8(activation_int8):
    """Split INT8 activation into high and low 4-bit nibbles (interleaved per token).

    Output layout [2m, k_half] (k_half = n/2): for token r, output row 2r holds the low
    nibbles and row 2r+1 holds the high nibbles, matching the kernel's native
    interleaved-row output directly.
    """
    # High nibble: arithmetic shift = floor(x/16), range [-8, 7]. Must be an integer
    # arithmetic shift, not float division + to(int8) (trunc rounds toward zero; for
    # negatives it breaks the complement identity x = high4*16 + (low4_raw & 0x0F)).
    high4 = (activation_int8.to(torch.int32) >> 4).to(torch.int8)
    # Low nibble: mask to uint8 semantics (drop the sign), range [0, 15].
    low4 = (activation_int8 & 0x0F).to(torch.float16) - 8
    low4 = pack_int4_to_int8(low4.to(torch.int8))
    high4 = pack_int4_to_int8(high4)
    m = activation_int8.shape[0]
    merged = torch.stack([low4, high4], dim=1).reshape(2 * m, -1)
    return merged


@pytest.mark.parametrize("m,n", CASES)
def test_unpack_activation(runtime, m, n):
    x = torch.randint(low=-128, high=128, size=(m, n), dtype=torch.int8)
    # Output is [2m, n/2]: each token's low/high nibbles land in adjacent rows (2r / 2r+1).
    z = torch.empty(2 * m, n // 2, dtype=torch.int8)

    # Compute the reference on CPU: the int32 arithmetic right shift dispatches
    # torch_npu into GraphEngine compilation, whose initialization fails here,
    # before any kernel work happens.
    expected_z = msd_split_activation_int8(x.cpu())

    torch.npu.synchronize()
    unpack_activation(runtime, x, z)
    torch.npu.synchronize()

    torch.testing.assert_close(expected_z, z.cpu(), atol=1, rtol=1 / 128, msg=f"unpack_activation [{m}, {n}]")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
