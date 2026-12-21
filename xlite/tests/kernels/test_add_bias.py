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

from xlite._C import add_bias

XLITE_COVERAGE_KERNEL_PREFIXES = ("add_bias_",)

REAL_M = 1024
HIDDEN_SIZE = 7168
dtype_list = [torch.float32, torch.float16, torch.bfloat16]


@pytest.mark.parametrize("dtype", dtype_list)
def test_add_bias(runtime, dtype):
    z = torch.zeros(REAL_M, HIDDEN_SIZE, dtype=dtype)
    bias = torch.randn(HIDDEN_SIZE, dtype=dtype)

    # standard
    standard = z + bias

    # xlite
    torch.npu.synchronize()
    add_bias(runtime, z, bias, z)
    torch.npu.synchronize()

    torch.testing.assert_close(standard, z, atol=1e-5, rtol=1e-3)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
