#!/usr/bin/python3
#
# Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""xlite INT8 group_matmul_dequant vs a per-expert INT32 CPU reference.

Collected by the default pytest run; also directly executable:
``python tests/kernels/test_group_matmul_int8.py``.
"""

import sys

import pytest
import torch
import torch_npu  # noqa: F401

from tests.models.weight_utils import nd2nz_or_skip
from xlite._C import group_matmul

XLITE_COVERAGE_KERNEL_PREFIXES = ("group_matmul_",)

M = 20
IN_DIM = 2048
OUT_DIM = 512
GROUP_NUM = 8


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


@pytest.mark.parametrize("transpose", [False, True], ids=lambda x: f"T{int(x)}")
@pytest.mark.parametrize("weight_nz", [True, False], ids=lambda x: f"nz{int(x)}")
def test_group_matmul_int8(runtime, weight_nz, transpose):
    counts = make_counts()
    counts_cpu = counts.cpu().tolist()

    n = OUT_DIM if not transpose else IN_DIM
    k = IN_DIM if not transpose else OUT_DIM
    dtype = torch.int8
    x = torch.randn(M, k, dtype=dtype)
    weights = []  # kernel input: NZ-tagged NPU tensors when weight_nz
    weights_nd = []  # reference input: the untouched ND originals (never NZ-cast)
    deq_scales = []
    deq_scales_fixpipe = []
    # all experts share the environment, so probe the tag once per case
    # (on the first cast weight) and skip the whole case when it is missing
    nz_tag_ok = True
    for _ in range(GROUP_NUM):
        if transpose:
            weight = torch.randn(k, n, dtype=dtype)
        else:
            weight = torch.randn(n, k, dtype=dtype)
        weights_nd.append(weight)

        if weight_nz:
            if nz_tag_ok:
                # sentinel-protected cast; the first expert reports the
                # environment/cast problem, the remaining ones stay quiet
                weight = nd2nz_or_skip(weight, f"group_matmul_dequant ({dtype}, transpose={transpose}, nz={weight_nz})")
                nz_tag_ok = weight is not None
            # when nz_tag_ok is False the remaining experts share the
            # environment and the case-level skip below drops the case
        if not nz_tag_ok:
            continue
        deq_scale = torch.randn(n, dtype=torch.bfloat16)
        deq_scale = deq_scale.to(torch.float32).contiguous().clone()
        # fixpipe hardware contract: fp32 stored as uint64, high 32 bits zero, low bits the fp32 value.
        scale = torch.zeros(n * 2, dtype=torch.float32)
        scale[0::2] = deq_scale[0::1]
        scale[1::2] = 0
        deq_scales.append(deq_scale)
        deq_scales_fixpipe.append(scale)
        weights.append(weight)

    if weight_nz and not nz_tag_ok:
        pytest.skip("FRACTAL_NZ weight cast unavailable")

    # standard. The reference always uses the untouched ND originals: .t() on the
    # NZ-tagged kernel input would leave a non-contiguous FRACTAL_NZ view whose
    # .to("cpu") format round-trip the aclnn cast path rejects.
    start = 0
    results = []
    for i in range(GROUP_NUM):
        end = start + counts_cpu[i]
        x_slice = x[start:end, :].to("cpu")  # (count, k), int8
        weight = weights_nd[i]  # int8, plain ND on NPU (DeviceContext defaults randn to npu)
        if transpose:
            weight_t = weight.to("cpu")  # (k, n)
        else:
            weight_t = weight.t().to("cpu")  # (k, n); ND view, no NZ tag -> no format round-trip

        result_int32 = torch.matmul(x_slice.to(torch.int32), weight_t.to(torch.int32))  # (count, n), int32
        if len(deq_scales) == GROUP_NUM:
            result_fp32 = result_int32.float() * deq_scales[i].to("cpu")  # (count, n), fp32
        else:
            result_fp32 = result_int32.float()
        result_fp16 = result_fp32.half()  # (count, n), fp16
        results.append(result_fp16)
        start = end
    result = torch.cat(results, dim=0)

    # xlite
    z = torch.zeros(M, n, dtype=torch.float16)

    torch.npu.synchronize()
    group_matmul(runtime, x, weights, deq_scales_fixpipe, counts, 0, GROUP_NUM, n, k, z, weight_nz, transpose)
    torch.npu.synchronize()

    torch.testing.assert_close(result, z.to("cpu"), atol=1e-5, rtol=1e-3)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
