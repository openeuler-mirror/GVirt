#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""xlite transpose_1_2 vs Tensor.transpose(1, 2) over batch and sequence length.

Collected by the default pytest run; also directly executable:
``python tests/kernels/test_transpose_1_2.py``.
"""

import sys

import pytest
import torch
import torch_npu  # noqa: F401

from xlite._C import transpose_1_2

XLITE_COVERAGE_KERNEL_PREFIXES = ("transpose_1_2_",)

DTYPES = [torch.bfloat16, torch.float16]
CHANNELS = 6144
SEQ_LENS = [2**i for i in range(13)]


def check_transpose(runtime, dtype, batch, seq_len):
    inp = torch.randn(batch, seq_len, CHANNELS, dtype=dtype)
    output = torch.zeros(batch, CHANNELS, seq_len, dtype=dtype)
    standard = inp.transpose(1, 2)

    torch.npu.synchronize()
    transpose_1_2(runtime, inp, output)
    torch.npu.synchronize()

    torch.testing.assert_close(standard, output)


@pytest.mark.parametrize("seq_len", SEQ_LENS, ids=lambda x: f"seq{x}")
@pytest.mark.parametrize("batch", range(1, 9), ids=lambda x: f"b{x}")
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda x: str(x).removeprefix("torch."))
def test_transpose_1_2(runtime, dtype, batch, seq_len):
    check_transpose(runtime, dtype, batch, seq_len)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
