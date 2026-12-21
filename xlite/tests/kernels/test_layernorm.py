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
import torch.nn.functional as F
import torch_npu  # noqa: F401

from xlite._C import layernorm

XLITE_COVERAGE_KERNEL_PREFIXES = ("norm_",)


def stand_layernorm(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return F.layer_norm(x, (x.size(-1),), weight, bias, eps)


BATCH_SIZE = 64
DIM = 128
NORMEPS = 1e-6
DTYPES = [torch.float16, torch.bfloat16]


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda x: str(x).removeprefix("torch."))
def test_layernorm(runtime, dtype):
    x = torch.randn(BATCH_SIZE, DIM, dtype=dtype)
    weight = torch.randn(DIM, dtype=dtype)
    bias = torch.randn(DIM, dtype=dtype)
    y = torch.empty(BATCH_SIZE, DIM, dtype=dtype)

    # standard
    standard = stand_layernorm(x, weight, bias, NORMEPS)

    # xlite
    torch.npu.synchronize()
    layernorm(runtime, x, weight, bias, y, NORMEPS, DIM)
    torch.npu.synchronize()

    torch.testing.assert_close(standard, y, atol=1e-5, rtol=1e-3)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
