#!/usr/bin/python3
#
# Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""xlite quant vs torch_npu.npu_quantize over geometry cases.

Collected by the default pytest run; also directly executable:
``python tests/kernels/test_quant.py``.
"""

import sys

import pytest
import torch
import torch_npu  # noqa: F401

from xlite._C import quant

XLITE_COVERAGE_KERNEL_PREFIXES = ("quant_static_",)

DTYPES = [torch.bfloat16]  # add torch.float16 here once fp16 kernel is instantiated

# All aligned cases (k % 32 == 0) go through the batched engine via the
# standalone tile dispatch (tileRows = ceil(m / block_num), one tile per block;
# the launch plan comes from tileRows under the actual-k kPad; K_TILE_MAX bounds
# kPad — k above it splits into kLoop chunks).
CASES = [
    # ---- multi-row tiles (rows >= 2) ----
    pytest.param(8192, 2048, id="m8192-n2048"),  # kPad=2048, rows=7, tail group r=2
    pytest.param(20000, 96, id="m20000-n96"),  # kPad=96,  rows=32, tail group r=16
    pytest.param(20000, 12288, id="m20000-n12288"),  # kLoop=2,  kPad=6144, rows=2, tail group r=2
    pytest.param(8190, 2048, id="m8190-n2048"),  # kPad=2048, rows=7, tail tile r=6
    pytest.param(8192, 4096, id="m8192-n4096"),  # kPad=4096, rows=3, full groups
    pytest.param(20003, 96, id="m20003-n96"),  # kPad=96,  rows=32, tail group r=3
    pytest.param(8192, 6144, id="m8192-n6144"),  # kLoop=2,  kPad=3072, rows=5, 2D DMA row stride
    pytest.param(2000, 6272, id="m2000-n6272"),  # kLoop=2,  kPad=3136, rows=4, 50 full tiles
    pytest.param(64, 6144, id="m64-n6144"),  # tileRows=2, kPad=3072, rows=2
    pytest.param(99, 6144, id="m99-n6144"),  # tileRows=2, last tile single row inside a rows=2 plan
    pytest.param(100, 6144, id="m100-n6144"),  # tileRows=2, full 50 tiles
    pytest.param(2048, 6144, id="m2048-n6144"),  # tileRows=41, rows=5, tail tile r=8
    # ---- one-row tiles (rows == 1, kPad > K_TILE_ONE_LINE) ----
    pytest.param(1, 8192, id="m1-n8192"),  # kPad=8192, single chunk, rows=1
    pytest.param(2, 8192, id="m2-n8192"),  # 2 blocks x one-row tiles, single chunk
    pytest.param(1, 9216, id="m1-n9216"),  # kLoop=2, kPad=4608, rows=1
    pytest.param(2, 6912, id="m2-n6912"),  # one-row tiles, kPad=3456, rows=1
    pytest.param(8, 6144, id="m8-n6144"),  # 8 blocks x one-row tiles, 2 chunks each
    pytest.param(8, 8192, id="m8-n8192"),  # 8 blocks x one-row tiles, 2 chunks (4096/4096)
]


@pytest.mark.parametrize("m,n", CASES)
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda x: str(x).removeprefix("torch."))
def test_quant(runtime, dtype, m, n):
    x = torch.rand(m, n, dtype=dtype)
    z = torch.empty(m, n, dtype=torch.int8)
    scale = torch.randn(n, dtype=dtype)
    offset = torch.randn(n, dtype=dtype)

    expected_z = torch_npu.npu_quantize(x, scale, offset, dtype=torch.qint8, div_mode=False)

    torch.npu.synchronize()
    quant(runtime, x, scale, offset, z)
    torch.npu.synchronize()

    torch.testing.assert_close(expected_z, z, atol=0, rtol=0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
