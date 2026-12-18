#!/usr/bin/python3
#
# Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""xlite dynamic quant vs torch_npu.npu_dynamic_quant over geometry cases.

Collected by the default pytest run; also directly executable:
``python tests/kernels/test_quant_dyn.py``.
"""

import sys

import pytest
import torch
import torch_npu  # noqa: F401

from xlite._C import quant_dynamic

XLITE_COVERAGE_KERNEL_PREFIXES = ("quant_dynamic_",)

DTYPES = [torch.bfloat16]  # add torch.float16 here once fp16 kernel is instantiated

CASES = [
    pytest.param(8192, 2048, id="m8192-n2048"),
    pytest.param(8190, 2048, id="m8190-n2048"),  # engine rows=7, tail group r=2
    pytest.param(8192, 4096, id="m8192-n4096"),  # engine boundary k=4096, rows=3
    pytest.param(40, 96, id="m40-n96"),
    pytest.param(200000, 96, id="m200000-n96"),
    # k > K_TILE_MAX: chunked engine (kLoop > 1).
    pytest.param(8, 12288, id="m8-n12288"),  # GLM-5 inter_dim, small m, large k: engine rows=1 x 2 chunks
    pytest.param(8192, 12288, id="m8192-n12288"),  # large m, large k: engine rows=2 x 2 chunks
    pytest.param(8, 24576, id="m8-n24576"),  # multi-tile (3 tiles), engine rows=1 x 3 chunks
    pytest.param(100, 12288, id="m100-n12288"),  # tileRows=2: engine rows=2 x 2 chunks per tile
    pytest.param(128, 12288, id="m128-n12288"),  # tileRows=3: engine rows=2 with a tail r=1 group
    pytest.param(51, 12288, id="m51-n12288"),  # engine tiles + 1-row tail tile mix at chunked width
    pytest.param(200, 16384, id="m200-n16384"),  # rows=1 plan (kPad=8192): engine rows=1 x 2 chunks
    pytest.param(100, 8224, id="m100-n8224"),  # aligned k, tail chunk 4000 not 128-balanced (kPad-width compute)
    pytest.param(8, 12480, id="m8-n12480"),  # aligned k, tail chunk 6208 not 128-balanced, one-row tiles
    # ---- boundary cases (K_TILE_MAX = 8192) ----
    pytest.param(1, 8192, id="m1-n8192"),  # single row, k == K_TILE (resident chunk, no tail)
    pytest.param(8, 16384, id="m8-n16384"),  # chunked engine, exactly 2 full chunks, no tail
    pytest.param(4096, 8192, id="m4096-n8192"),  # large m, k == K_TILE (chunk-width boundary)
    # ---- m tile boundaries (standalone block_num = min(m, aivNum), aivNum=50) ----
    # tileRows crosses 1 -> 2 at m = aivNum + 1: m <= 50 takes one-row tiles, m > 50
    # multi-row tiles with a ragged tail tile whenever m is odd
    pytest.param(49, 2048, id="m49-n2048"),  # tileRows=1, blocks 0..48 each one row
    pytest.param(50, 2048, id="m50-n2048"),  # tileRows=1 boundary exactly at aivNum
    pytest.param(51, 2048, id="m51-n2048"),  # tileRows=2, tail 1-row tile (rows=1 group)
    pytest.param(99, 2048, id="m99-n2048"),  # tileRows=2, tail 1-row tile at the last block
    pytest.param(100, 2048, id="m100-n2048"),  # tileRows=2, no tail
    pytest.param(101, 2048, id="m101-n2048"),  # tileRows=3, tiles=34 (blocks 34..49 idle)
]

# ---- special-input edge cases ----
# absmax == 0 (all-zero row): scaleRec = 127/0 division edge; the kernel must
# still yield z == 0 / scale == 0, matching torch_npu.npu_dynamic_quant.
ZERO_CASES = [
    pytest.param(8, 8192, id="zero-8x8192-engine-rows1"),
    pytest.param(8192, 2048, id="zero-8192x2048-batched-groups-incl-tail"),
    pytest.param(100, 12288, id="zero-100x12288-chunked-engine"),
]


def check_dynamic_quant(runtime, x):
    """Compare both the int8 output and the per-row float scale against torch_npu."""
    m, n = x.shape
    z = torch.empty(m, n, dtype=torch.int8)
    scale = torch.zeros(m, dtype=torch.float)

    expected_z, expected_scale = torch_npu.npu_dynamic_quant(x)

    torch.npu.synchronize()
    quant_dynamic(runtime, x, scale, z)
    torch.npu.synchronize()

    torch.testing.assert_close(expected_z, z, atol=1, rtol=1 / 128)
    torch.testing.assert_close(expected_scale, scale, atol=1e-5, rtol=1e-3)


@pytest.mark.parametrize("m,n", CASES)
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda x: str(x).removeprefix("torch."))
def test_quant_dynamic(runtime, dtype, m, n):
    check_dynamic_quant(runtime, torch.randn(m, n, dtype=dtype))


@pytest.mark.parametrize("m,n", ZERO_CASES)
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda x: str(x).removeprefix("torch."))
def test_quant_dynamic_zero_input(runtime, dtype, m, n):
    check_dynamic_quant(runtime, torch.zeros(m, n, dtype=dtype))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
