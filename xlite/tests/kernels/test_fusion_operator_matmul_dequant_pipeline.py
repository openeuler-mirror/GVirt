#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""Fused matmul + dequant pipeline vs the serial two-kernel chain.

Collected by the default pytest run; also directly executable:
``python tests/kernels/test_fusion_operator_matmul_dequant_pipeline.py``.
"""

import sys

import pytest
import torch
import torch_npu  # noqa: F401

from tests.models.weight_utils import nd2nz_or_skip
from xlite._C import dequant, fusion_operator_matmul_dequant_pipeline, matmul_dequant

XLITE_COVERAGE_KERNEL_PREFIXES = (
    "dequant_",
    "fusion_operator_matmul_dequant_pipeline_",
    "matmul_",
)

TEST_SIZES = [
    [1, 256, 1024],
    [17, 768, 1024],
    [103, 1024, 2048],
    [512, 1024, 1024],
]

# Long-sequence prefill shapes exercise the default tiling branch (m0=128, n0=256,
# mLoop > 1) where the AIC tile count exceeds the core count (multi-round cross-core
# flag pairing); axes stay small — the full cross product is covered above.
LONG_SEQ_SIZES = [
    # (m, n, k, weight_nz, transpose, has_out_scale)
    [2048, 4096, 4096, False, False, False],
    [2048, 4096, 4096, False, False, True],
    [4096, 4096, 4096, False, False, False],
    [4096, 4096, 4096, False, False, True],
    [8192, 4096, 4096, False, False, True],
    [4096, 4096, 4096, True, False, False],
    [4096, 4096, 4096, False, True, False],
    [4096, 7168, 7168, False, False, True],
    [98304, 4096, 4096, False, False, True],
    [100000, 7168, 7168, False, False, True],
]


def small_params():
    return [pytest.param(m, n, k, id=f"m{m}-n{n}-k{k}") for m, n, k in TEST_SIZES]


def long_params():
    params = []
    for m, n, k, weight_nz, transpose, has_out_scale in LONG_SEQ_SIZES:
        name = f"m{m}-n{n}-k{k}-nz{int(weight_nz)}-T{int(transpose)}-s{int(has_out_scale)}"
        params.append(pytest.param(m, n, k, weight_nz, transpose, has_out_scale, id=name))
    return params


def run_case(runtime, m, n, k, weight_nz, transpose, has_out_scale):
    x = torch.randint(-8, 8, (m, k), dtype=torch.int8)
    weight_ref = torch.randint(-8, 8, (n, k), dtype=torch.int8)
    if transpose:
        y_in = weight_ref.t().contiguous()
    else:
        y_in = weight_ref
    if weight_nz:
        y_in = nd2nz_or_skip(
            y_in,
            f"[{m}, {k}] x [{k}, {n}] weight_nz:{weight_nz} transpose:{transpose} has_out_scale:{has_out_scale}",
        )
        if y_in is None:
            pytest.skip("FRACTAL_NZ weight cast unavailable")

    bias = torch.randint(-64, 64, (n,), dtype=torch.int32)
    # fp32 converted from bf16 is consumed losslessly by fixpipe.
    deq_scale = torch.rand(n, dtype=torch.float32) * 0.015 + 0.001
    deq_scale = deq_scale.to(torch.bfloat16).to(torch.float32)
    # fixpipe hardware contract: fp32 stored as uint64, high 32 bits zero, low bits the fp32 value.
    scale = torch.zeros(n * 2, dtype=torch.float32)
    scale[0::2] = deq_scale

    if has_out_scale:
        out_scale = torch.rand(m, dtype=torch.float32) * 0.25 + 0.75
    else:
        out_scale = torch.empty(0, dtype=torch.float32)
    num = torch.empty(0, dtype=torch.int32)

    # reference: serial path matmul_dequant (FP16) + dequant (BF16).
    # serial_tmp (the fp16 [m, n] scratch) is freed right after dequant, and
    # fused_out is allocated after the serial phase, so the fp16 scratch and
    # the fused output never co-reside with the reference output.
    serial_tmp = torch.empty(m, n, dtype=torch.float16)
    standard = torch.empty(m, n, dtype=torch.bfloat16)

    torch.npu.synchronize()
    matmul_dequant(runtime, x, y_in, bias, scale, serial_tmp, weight_nz=weight_nz, transpose=transpose)
    dequant(runtime, serial_tmp, out_scale, standard, has_out_scale)
    del serial_tmp
    torch.npu.synchronize()

    fused_out = torch.empty(m, n, dtype=torch.bfloat16)
    fusion_operator_matmul_dequant_pipeline(
        runtime, x, y_in, fused_out, bias, scale, weight_nz=weight_nz, transpose=transpose, out_scale=out_scale, num=num
    )
    torch.npu.synchronize()

    torch.testing.assert_close(standard.to("cpu"), fused_out.to("cpu"), atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("has_out_scale", [True, False], ids=lambda x: f"scale{int(x)}")
@pytest.mark.parametrize("transpose", [True, False], ids=lambda x: f"T{int(x)}")
@pytest.mark.parametrize("weight_nz", [True, False], ids=lambda x: f"nz{int(x)}")
@pytest.mark.parametrize("m,n,k", small_params())
def test_fusion_operator_matmul_dequant_pipeline(runtime, m, n, k, weight_nz, transpose, has_out_scale):
    run_case(runtime, m, n, k, weight_nz, transpose, has_out_scale)


@pytest.mark.parametrize("m,n,k,weight_nz,transpose,has_out_scale", long_params())
def test_fusion_operator_matmul_dequant_pipeline_long_seq(runtime, m, n, k, weight_nz, transpose, has_out_scale):
    run_case(runtime, m, n, k, weight_nz, transpose, has_out_scale)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
