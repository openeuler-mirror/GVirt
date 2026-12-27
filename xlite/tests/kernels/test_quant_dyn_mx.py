#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""quant_dynamic_mx vs fp64 CPU reference (issue #47 T5 Phase B1): CEIL-algorithm
e8m0 per-32-group scales + fp8 codes; skipped on non-A5 SoCs (dav_3510-only).
Also directly executable: ``python tests/kernels/test_quant_dyn_mx.py``."""

import sys

import pytest
import torch
import torch_npu  # noqa: F401

from tests.kernels.fp8_mx_reference import dequant_mx, mx_quant_cpu
from tests.models.weight_utils import fp8_mx_skip_reason
from xlite._C import quant_dynamic_mx

XLITE_COVERAGE_KERNEL_PREFIXES = ("quant_dynamic_mx_",)

E4M3_ULP_RTOL = 0.125  # one e4m3 mantissa ULP is <= 2^-3 relative; covers rounding-mode drift

MS = [1, 8, 32, 128]
KS = [64, 128, 7168]
QUANT_KS = KS + [16384]  # 16384 forces the multi-chunk path (kLoop=2; MLA o_proj k)


@pytest.fixture(scope="module", autouse=True)
def _require_a5():
    reason = fp8_mx_skip_reason()
    if reason is not None:
        pytest.skip(reason)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=lambda d: str(d).split(".")[-1])
@pytest.mark.parametrize("m,k", [(m, k) for m in MS for k in QUANT_KS], ids=lambda v: str(v))
def test_quant_dynamic_mx(runtime, dtype, m, k):
    with torch.device("cpu"):
        x_cpu = torch.randn(m, k, dtype=dtype)
    xq_ref, scale_ref = mx_quant_cpu(x_cpu)

    # CPU-create + hop: the camodel sim has no torch_npu device factories (zeros/randn),
    # and the suite default-device fixture hijacks bare factories too.
    with torch.device("cpu"):
        scale_cpu = torch.zeros(m, k // 32, dtype=torch.uint8)
        z_cpu = torch.zeros(m, k, dtype=torch.uint8)
    x = x_cpu.npu()
    scale = scale_cpu.npu()
    z = z_cpu.npu().view(torch.float8_e4m3fn)

    torch.npu.synchronize()
    quant_dynamic_mx(runtime, x, scale, z)
    torch.npu.synchronize()

    with torch.device("cpu"):
        # Scale bytes are integers: exact match required.
        torch.testing.assert_close(scale_ref, scale.cpu())
        # Codes: dequantized compare at one-e4m3-ULP tolerance (rounding-mode drift
        # only); the z readback rides the uint8 view (fp8 D2H hits torch_npu op
        # paths A5 rejects).
        z_cpu = z.view(torch.uint8).cpu().view(torch.float8_e4m3fn)
        got = dequant_mx(z_cpu, scale_ref)
        ref = dequant_mx(xq_ref, scale_ref)
        torch.testing.assert_close(ref, got, atol=0.0, rtol=E4M3_ULP_RTOL)


def test_quant_dynamic_mx_ragged_k_rejected(runtime):
    """The quant kernel guards the k % 64 invariant host-side."""
    m, k = 8, 96
    with torch.device("cpu"):
        x_cpu = torch.randn(m, k, dtype=torch.float16)
        scale_cpu = torch.zeros(m, k // 32, dtype=torch.uint8)
        z_cpu = torch.zeros(m, k, dtype=torch.uint8)
    x = x_cpu.npu()
    scale = scale_cpu.npu()
    z = z_cpu.npu().view(torch.float8_e4m3fn)

    torch.npu.synchronize()
    with pytest.raises(RuntimeError, match="multiple of 64"):
        quant_dynamic_mx(runtime, x, scale, z)
    torch.npu.synchronize()


def test_quant_dynamic_mx_scale_dtype_rejected(runtime):
    """Scales are e8m0 codes: a non-1-byte dtype fails fast instead of corrupting groups."""
    m, k = 8, 128
    with torch.device("cpu"):
        x_cpu = torch.randn(m, k, dtype=torch.float16)
        scale_cpu = torch.zeros(m, k // 32, dtype=torch.float32)
        z_cpu = torch.zeros(m, k, dtype=torch.uint8)
    x = x_cpu.npu()
    scale = scale_cpu.npu()
    z = z_cpu.npu().view(torch.float8_e4m3fn)

    torch.npu.synchronize()
    with pytest.raises(RuntimeError, match="e8m0"):
        quant_dynamic_mx(runtime, x, scale, z)
    torch.npu.synchronize()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
