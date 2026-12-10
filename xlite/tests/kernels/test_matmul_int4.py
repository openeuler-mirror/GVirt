#!/usr/bin/python3
#
# Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""xlite INT4 matmul_dequant vs an INT32-accumulate CPU reference.

Collected by the default pytest run; also directly executable:
``python tests/kernels/test_matmul_int4.py``.
"""

import sys

import pytest
import torch
import torch_npu

from tests.models.weight_utils import int4_matmul_skip_reason, nd2nz_or_skip, require_nz_format
from xlite._C import matmul_dequant

# [M, N, K]; the [64, 64, 2048] geometry appears twice on purpose.
CASES = [
    pytest.param(1078, 512, 1024, id="case00-m1078-n512-k1024"),
    pytest.param(64, 64, 2048, id="case01-m64-n64-k2048"),
    pytest.param(5, 6144, 1024, id="case02-m5-n6144-k1024"),
    pytest.param(64, 256, 1024, id="case03-m64-n256-k1024"),
    pytest.param(64, 64, 2048, id="case04-m64-n64-k2048"),
    pytest.param(64, 2048, 1024, id="case05-m64-n2048-k1024"),
    pytest.param(64, 2048, 2048, id="case06-m64-n2048-k2048"),
    pytest.param(8192, 768, 2048, id="case07-m8192-n768-k2048"),
    pytest.param(64, 2048, 6144, id="case08-m64-n2048-k6144"),
    pytest.param(103, 3072, 4096, id="case09-m103-n3072-k4096"),
    pytest.param(512, 768, 2048, id="case10-m512-n768-k2048"),
]


def npu_quant_matmul_cpu(
    x: torch.Tensor,  # INT8 [M, K]
    weight: torch.Tensor,  # INT8 [N, K] (注意 NPU 通常存储为 [N, K])
    deq_scale: torch.Tensor,  # FP32, shape 可广播到 [M, N]
    bias: torch.Tensor,  # INT32 量化偏置 [N]
    output_dtype: torch.dtype = torch.float16,
    transpose: bool = False,
) -> torch.Tensor:
    """
    模拟 torch_npu.npu_quant_matmul
    公式: output = (matmul(x, weight^T) + bias) * deq_scale
    """
    x_i32 = x.to("cpu").to(torch.int32)
    w_i32 = weight.to("cpu").to(torch.int32)

    if transpose:
        acc_i32 = torch.matmul(x_i32, w_i32)
    else:
        acc_i32 = torch.matmul(x_i32, w_i32.t())

    if bias is not None:
        if bias.dim() == 1:
            bias_i32 = bias.to(torch.int32).to("cpu").view(1, -1)
        else:
            bias_i32 = bias.to(torch.int32).to("cpu")
        acc_i32 = acc_i32 + bias_i32

    if deq_scale.dim() == 1 and deq_scale.shape[0] == acc_i32.shape[-1]:
        deq_scale = deq_scale.to("cpu").view(1, -1)

    output = acc_i32.float() * deq_scale
    return output.to(output_dtype)


@pytest.mark.parametrize("weight_nz", [True, False], ids=lambda x: f"nz{int(x)}")
@pytest.mark.parametrize("transpose", [True, False], ids=lambda x: f"T{int(x)}")
@pytest.mark.parametrize("m,n,k", CASES)
def test_matmul_int4(runtime, m, n, k, transpose, weight_nz):
    # Before any int4pack conversion: A5/Ascend950 fails INT4 requests at the
    # host dispatch, so the whole case (including the int4pack build) is moot.
    reason = int4_matmul_skip_reason()
    if reason:
        pytest.skip(reason)

    x = torch.randint(low=-8, high=8, size=(m, k), dtype=torch.int8)
    x_i32 = x.to(torch.int32)

    # 权重: int32 承载 int4 数据，值必须在 [-8, 7] 范围内
    if transpose:
        weight_int32 = torch.randint(low=-8, high=8, size=(k, n), dtype=torch.int32)
    else:
        weight_int32 = torch.randint(low=-8, high=8, size=(n, k), dtype=torch.int32)

    antiquant_scale = torch.randn(n, dtype=torch.bfloat16)
    scale = torch.zeros(n * 2, dtype=torch.float32)
    scale[0::2] = antiquant_scale.to(torch.float)[0::1]
    scale[1::2] = 0
    bias = torch.randn(n, dtype=torch.int32)

    standard = npu_quant_matmul_cpu(x, weight_int32, deq_scale=antiquant_scale, bias=bias, transpose=transpose)

    if weight_nz:
        # sentinel-protected cast (a GE-less environment raises at the
        # cast before any probe could run); the kernel judges NZ by
        # the tag of the tensor it receives — the int4pack output
        # wrapped through MatmulDeQuant's InitXTensor (csrc/_C.cpp ->
        # xlite.h's InitXTensor, keyword out.nz = IsNpuNzFormat(in)) —
        # so the tag check sits after the pack below
        weight_int32 = nd2nz_or_skip(
            weight_int32, f"[{m}, {k}] x [{k}, {n}](transpose = {transpose}) int4 weight_nz: {weight_nz}"
        )
        if weight_int32 is None:
            pytest.skip("FRACTAL_NZ weight cast unavailable")
        weight_int4pack = torch_npu.npu_convert_weight_to_int4pack(weight_int32)
        # an untagged packed weight would fake ND coverage
        if not require_nz_format(
            weight_int4pack,
            f"[{m}, {k}] x [{k}, {n}](transpose = {transpose}) int4 weight_nz: {weight_nz}",
        ):
            pytest.skip("int4pack weight missing FRACTAL_NZ tag")
    else:
        weight_int4pack = torch_npu.npu_convert_weight_to_int4pack(weight_int32)
    x_int4_pack = torch_npu.npu_convert_weight_to_int4pack(x_i32)
    z = torch.zeros(m, n, dtype=torch.float16)

    torch.npu.synchronize()
    matmul_dequant(runtime, x_int4_pack, weight_int4pack, bias, scale, z, weight_nz=weight_nz, transpose=transpose)
    torch.npu.synchronize()

    torch.testing.assert_close(standard, z.to("cpu"), atol=1, rtol=1e-2)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
