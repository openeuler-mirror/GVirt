#!/usr/bin/python3
#
# Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""xlite INT8 matmul_dequant vs an INT32-accumulate CPU reference.

Collected by the default pytest run; also directly executable:
``python tests/kernels/test_matmul_int8.py``.
"""

import sys

import pytest
import torch
import torch_npu  # noqa: F401

from tests.models.weight_utils import nd2nz_or_skip
from xlite._C import matmul_dequant

XLITE_COVERAGE_KERNEL_PREFIXES = ("matmul_",)

CASES = [
    pytest.param(8192, 768, 2048, id="m8192-n768-k2048"),
    pytest.param(5, 6144, 1024, id="m5-n6144-k1024"),
    pytest.param(103, 3072, 4096, id="m103-n3072-k4096"),
]


def npu_quant_matmul_cpu(
    x: torch.Tensor,  # INT8 [M, K]
    weight: torch.Tensor,  # INT8 [N, K] (NPU typically stores it as [N, K])
    deq_scale: torch.Tensor,  # FP32, broadcastable to [M, N]
    bias: torch.Tensor,  # INT32 quantized bias [N]
    output_dtype: torch.dtype = torch.float16,
    debug: bool = False,
) -> torch.Tensor:
    """
    CPU emulation of torch_npu.npu_quant_matmul.
    Formula: output = (matmul(x, weight^T) + bias) * deq_scale
    """
    x_i32 = x.to(torch.int32)
    w_i32 = weight.to(torch.int32)

    if weight.shape[0] == x.shape[-1]:
        acc_i32 = torch.matmul(x_i32, w_i32)
    else:
        acc_i32 = torch.matmul(x_i32, w_i32.t())

    if bias is not None:
        if bias.dim() == 1:
            bias_i32 = bias.to(torch.int32).view(1, -1)
        else:
            bias_i32 = bias.to(torch.int32)
        acc_i32 = acc_i32 + bias_i32

    if deq_scale.dim() == 1 and deq_scale.shape[0] == acc_i32.shape[-1]:
        deq_scale = deq_scale.view(1, -1)

    if debug:
        print(acc_i32)
    output = acc_i32.float() * deq_scale

    return output.to(output_dtype)


@pytest.mark.parametrize("weight_nz", [True, False], ids=lambda x: f"nz{int(x)}")
@pytest.mark.parametrize("transpose", [True, False], ids=lambda x: f"T{int(x)}")
@pytest.mark.parametrize("m,n,k", CASES)
def test_matmul_int8(runtime, m, n, k, transpose, weight_nz):
    dtype = torch.int8

    x = torch.randn(m, k, dtype=dtype)
    y = torch.randn(k, n, dtype=dtype)

    if transpose:
        y_in = y.clone()
    else:
        y_in = y.transpose(0, 1).contiguous().reshape(n, k)

    if weight_nz:
        y_in = nd2nz_or_skip(y_in, f"[{m}, {k}] x [{k}, {n}] {dtype} weight_nz:{weight_nz} transpose:{transpose}")
        if y_in is None:
            pytest.skip("FRACTAL_NZ weight cast unavailable")

    bias = torch.randn(n, dtype=torch.int32)
    # bf16 -> tf32 deqscale conversion is lossless, so the CPU reference of bf16 randoms matches the NPU.
    deqScale = torch.randn(n, dtype=torch.bfloat16).to(torch.float32)
    z = torch.zeros(m, n, dtype=torch.float16)

    standard = npu_quant_matmul_cpu(x.to("cpu"), y.to("cpu"), deqScale.to("cpu"), bias.to("cpu"), torch.float16)

    # fixpipe hardware contract: fp32 stored as uint64, high 32 bits zero, low bits the fp32 value.
    scale = torch.zeros(n * 2, dtype=torch.float32)
    scale[0::2] = deqScale[0::1]
    scale[1::2] = 0

    torch.npu.synchronize()
    matmul_dequant(runtime, x, y_in, bias, scale, z, weight_nz=weight_nz and dtype != torch.float, transpose=transpose)
    torch.npu.synchronize()

    torch.testing.assert_close(standard, z.to("cpu"), atol=1e-5, rtol=1e-3)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
