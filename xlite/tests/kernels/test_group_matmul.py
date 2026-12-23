#!/usr/bin/python3
#
# Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""xlite group_matmul vs per-expert torch.nn.functional.linear.

Collected by the default pytest run; also directly executable:
``python tests/kernels/test_group_matmul.py``.
"""

import sys

import pytest
import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401

from xlite._C import group_matmul

XLITE_COVERAGE_KERNEL_PREFIXES = ("group_matmul_",)

M = 20
IN_DIM = 7168
OUT_DIM = 18432
GROUP_NUM = 8
DTYPES = [torch.float16, torch.bfloat16, torch.float]


def _cases():
    for transpose in (False, True):
        for dtype in DTYPES:
            # no transpose path for fp32
            if transpose and dtype == torch.float:
                continue
            yield pytest.param(dtype, transpose, id=f"{str(dtype).removeprefix('torch.')}-T{int(transpose)}")


def make_counts():
    # Generate random counts that sum to m
    counts = torch.ones(GROUP_NUM, dtype=torch.int32)
    remaining = M - GROUP_NUM
    if remaining > 0:
        random_vals = torch.rand(GROUP_NUM)
        random_vals = (random_vals / random_vals.sum() * remaining).round().int()
        sum_random = random_vals.sum().item()
        if sum_random != remaining:
            diff = remaining - sum_random
            random_vals[0] += diff
        counts += random_vals
    return counts


def check_group_matmul(runtime, dtype, transpose):
    counts = make_counts()
    counts_cpu = counts.cpu().tolist()

    x = torch.randn(M, IN_DIM, dtype=dtype)
    weights = []
    weights_standard = []
    for _ in range(GROUP_NUM):
        if transpose:
            weight = torch.randn(IN_DIM, OUT_DIM, dtype=dtype)
            # transposed view, not a contiguous copy: F.linear receives the
            # [OUT_DIM, IN_DIM] view whose .t() recovers the original contiguous
            # layout, so the matmul math and the kernel-facing weights are
            # unchanged while the GROUP_NUM-fold duplicate disappears
            weight_standard = weight.transpose(0, 1)
        else:
            weight = torch.randn(OUT_DIM, IN_DIM, dtype=dtype)
            weight_standard = weight
        weights.append(weight)
        weights_standard.append(weight_standard)

    # standard
    start = 0
    results = []
    for i in range(GROUP_NUM):
        end = start + counts_cpu[i]
        x_slice = x[start:end, :]
        result = F.linear(x_slice, weights_standard[i], None)
        results.append(result)
        start = end
    result = torch.cat(results, dim=0)

    # xlite
    z = torch.zeros(M, OUT_DIM, dtype=dtype)

    torch.npu.synchronize()
    group_matmul(runtime, x, weights, [], counts, 0, GROUP_NUM, OUT_DIM, IN_DIM, z, False, transpose)
    torch.npu.synchronize()

    # torch_npu and xlite both accumulate in fp32 but split K differently, so
    # results legitimately differ by 1 output ULP (bf16 ULP up to 2^-8 relative)
    # and by ~1e-3 absolute at cancellation-heavy near-zero outputs. Against an
    # fp64 reference both sides have identical RMS error — this tolerance only
    # absorbs accumulation-order noise.
    torch.testing.assert_close(result, z, atol=2e-3, rtol=1e-2)


@pytest.mark.parametrize("dtype,transpose", list(_cases()))
def test_group_matmul(runtime, dtype, transpose):
    check_group_matmul(runtime, dtype, transpose)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
