#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""Test the fused linear attention QKV/Z/B/A projection path.

Collected by the default pytest run; also directly executable:
``python tests/kernels/test_linear_att_proj.py``.
"""

import pytest
import torch
import torch_npu  # noqa: F401

from xlite._C import linear_att_proj

XLITE_COVERAGE_KERNEL_PREFIXES = ("concat_col", "matmul_", "split")

DTYPES = [torch.bfloat16, torch.float16]

M, N, V, H, K = 4096, 6144, 2048, 16, 1024


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d).removeprefix("torch."))
def test_linear_att_proj(runtime, dtype):
    x = torch.rand(M, K, dtype=dtype)
    w_qkv = torch.rand(K, N, dtype=dtype)
    w_z = torch.rand(K, V, dtype=dtype)
    w_b = torch.rand(K, H, dtype=dtype)
    w_a = torch.rand(K, H, dtype=dtype)

    torch_qkv = torch.matmul(x, w_qkv)
    torch_z = torch.matmul(x, w_z)
    torch_b = torch.matmul(x, w_b)
    torch_a = torch.matmul(x, w_a)

    mix_qkv = torch.empty(M, N, dtype=dtype)
    z = torch.empty(M, V, dtype=dtype)
    b = torch.empty(M, H, dtype=dtype)
    a = torch.empty(M, H, dtype=dtype)

    torch.npu.synchronize()
    linear_att_proj(runtime, x, w_qkv, w_z, w_b, w_a, mix_qkv, z, b, a, M, N, V, H, K)
    torch.npu.synchronize()

    for actual, expected in [(mix_qkv, torch_qkv), (z, torch_z), (b, torch_b), (a, torch_a)]:
        torch.testing.assert_close(expected, actual, rtol=1e-3, atol=1e-5)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
