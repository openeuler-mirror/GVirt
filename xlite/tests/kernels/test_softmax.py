#!/usr/bin/python3
#
# Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""xlite softmax vs torch.nn.functional.softmax with a masked padded tail.

Collected by the default pytest run; also directly executable:
``python tests/kernels/test_softmax.py``.
"""

import sys

import pytest
import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401

from xlite._C import softmax

XLITE_COVERAGE_KERNEL_PREFIXES = ("softmax_",)

DTYPES = [torch.float16, torch.bfloat16]
TOKENS = 1
SHORT_SIZES = [3, 78, 1035, 10489, 13952]
LONG_SIZES = [
    3,
    78,
    1035,
    10489,
    24322,
    32640,
    48384,
    64525,
    129050,
    145152,
    1056640,
    2064512,
]


def check_softmax(runtime, dtype, size, long_mode):
    x = torch.randn(TOKENS, (size + 127) // 128 * 128, dtype=dtype)
    for m in range(TOKENS):
        x[m][size + m :] = float("-inf")
    y = x.clone()
    standard = F.softmax(x, dim=-1)

    torch.npu.synchronize()
    softmax(runtime, y, size, long_mode)
    torch.npu.synchronize()

    torch.testing.assert_close(standard, y, atol=1e-5, rtol=1e-3)


@pytest.mark.parametrize("size", SHORT_SIZES, ids=lambda x: f"size{x}")
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda x: str(x).removeprefix("torch."))
def test_softmax(runtime, dtype, size):
    check_softmax(runtime, dtype, size, False)


@pytest.mark.parametrize("size", LONG_SIZES, ids=lambda x: f"size{x}")
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda x: str(x).removeprefix("torch."))
def test_softmax_long(runtime, dtype, size):
    check_softmax(runtime, dtype, size, True)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
