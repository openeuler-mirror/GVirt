#!/usr/bin/python3
#
# Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
import sys

import pytest
import torch
import torch_npu  # noqa: F401

from xlite._C import l2norm

XLITE_COVERAGE_KERNEL_PREFIXES = ("norm_",)


def standard_l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    inv_norm = torch.rsqrt(x.pow(2).sum(dim=-1, keepdim=True) + eps)
    return x * inv_norm


DTYPES = [torch.float16, torch.bfloat16]


@pytest.mark.parametrize("dim", [8192, 128], ids=lambda x: f"dim{x}")
@pytest.mark.parametrize("batch_size", [64], ids=lambda x: f"batch_size{x}")
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda x: str(x).removeprefix("torch."))
def test_l2norm(runtime, dtype, batch_size, dim):
    x = torch.randn(batch_size, dim, dtype=dtype)
    y = torch.empty(batch_size, dim, dtype=dtype)

    std_y = standard_l2norm(x)

    torch.npu.synchronize()
    l2norm(runtime, x, y, 1e-6)
    torch.npu.synchronize()

    torch.testing.assert_close(y, std_y, atol=1e-4, rtol=1e-2)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
