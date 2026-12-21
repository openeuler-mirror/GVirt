#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""Test split_col against torch.split along the last dimension.

Collected by the default pytest run; also directly executable:
``python tests/kernels/test_split_col.py``.
"""

import pytest
import torch
import torch_npu  # noqa: F401

from xlite._C import split_col

XLITE_COVERAGE_KERNEL_PREFIXES = ("split",)

DTYPES = [torch.bfloat16, torch.float16]
ROWS = 8
SEQ_LEN = 4096
WIDTH = 2048


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d).removeprefix("torch."))
def test_split_col(runtime, dtype):
    x = torch.randn(ROWS, SEQ_LEN, 3 * WIDTH, dtype=dtype)
    outputs = [torch.empty(ROWS, SEQ_LEN, WIDTH, dtype=dtype) for _ in range(3)]

    torch.npu.synchronize()
    split_col(runtime, x, outputs)
    torch.npu.synchronize()

    for actual, expected in zip(outputs, torch.split(x, WIDTH, dim=2)):
        torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
