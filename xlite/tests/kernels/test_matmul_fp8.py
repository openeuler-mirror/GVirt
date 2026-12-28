#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""xlite fp8 e4m3 matmul vs an fp64 CPU reference (issue #47 T5); skipped on non-A5 SoCs (kernel + host dispatch compile out).
Both sides use identical fp8 inputs so only accumulation/output rounding remains; also directly executable: ``python tests/kernels/test_matmul_fp8.py``."""

import sys

import pytest
import torch
import torch_npu  # noqa: F401

from tests.models.weight_utils import fp8_matmul_skip_reason, nd2nz_or_skip
from xlite._C import matmul, matmul_with_bias

XLITE_COVERAGE_KERNEL_PREFIXES = ("matmul_",)

FP8_E4M3_MAX = 448.0  # e4m3fn finite max; randn tails are clamped before the cast

MS = [1, 8]
NS = [32, 16128]
KS = [32, 128, 7168]

# Explicit pytest.param ids: a callable `ids=` on a multi-name parametrize is
# invoked per-argname here and cannot address the tuple members.
FP8_CASES = [pytest.param(m, n, k, id=f"m{m}-n{n}-k{k}") for m in MS for n in NS for k in KS]

# fp16 out rounding (~2^-11 relative) + fp32 accumulation noise: the same shape
# of error as the fp16 matmul tier in test_matmul's ATOL_RTOL.
ATOL, RTOL = 1e-2, 2e-3


def _rand_fp8(shape):
    """fp8 random on CPU (suite default-device puts factories on the NPU; fp8 device ops are not assumed)."""
    with torch.device("cpu"):
        return torch.randn(shape, dtype=torch.float32).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)


def _to_npu_fp8(t_cpu):
    """fp8 CPU -> NPU via the uint8 view (1 B/elem, metadata-only hop); no torch_npu fp8 device ops assumed."""
    return t_cpu.view(torch.uint8).npu().view(torch.float8_e4m3fn)


def _to_npu_fp8_nz(t_cpu, context):
    """Same hop for the NZ weight: cast in uint8 (the 1-byte Nz fractal layout is
    dtype-agnostic), then re-view as fp8 so InitXTensor sees FP8_E4M3."""
    out = nd2nz_or_skip(t_cpu.view(torch.uint8).npu(), context)
    if out is None:
        return None
    return out.view(torch.float8_e4m3fn)


def _cpu_ref(x_fp8, w_fp8, bias=None):
    """fp64 matmul over the exact dequantized fp8 values, from the CPU originals (an fp8 D2H copy hits torch_npu op paths A5 rejects).
    Runs inside a CPU device context so torch_npu's default-device hijack never routes a CPU op to the NPU."""
    with torch.device("cpu"):
        x64 = x_fp8.to(torch.float64)
        w64 = w_fp8.to(torch.float64)
        ref = x64 @ w64.t()
        if bias is not None:
            ref = ref + bias.to(torch.float64).view(1, -1)
        return ref


@pytest.fixture(scope="module", autouse=True)
def _require_a5():
    reason = fp8_matmul_skip_reason()
    if reason is not None:
        pytest.skip(reason)


@pytest.mark.parametrize("weight_nz", [True, False], ids=lambda x: f"nz{int(x)}")
@pytest.mark.parametrize("m,n,k", FP8_CASES)
def test_matmul_fp8(runtime, m, n, k, weight_nz):
    x_cpu = _rand_fp8((m, k))
    w_cpu = _rand_fp8((n, k))
    x = _to_npu_fp8(x_cpu)
    if weight_nz:
        w = _to_npu_fp8_nz(w_cpu, f"[{m}, {k}] x [{n}, {k}] fp8 nz")
        if w is None:
            pytest.skip("FRACTAL_NZ weight cast unavailable")
    else:
        w = _to_npu_fp8(w_cpu)
    z = torch.zeros(m, n, dtype=torch.float16)

    standard = _cpu_ref(x_cpu, w_cpu)

    torch.npu.synchronize()
    matmul(runtime, x, w, z, weight_nz=weight_nz, transpose=False)
    torch.npu.synchronize()

    with torch.device("cpu"):
        # Upcast the fp16 actual into the fp64 reference domain (assert_close needs matching dtypes, compare on CPU).
        torch.testing.assert_close(standard, z.cpu().to(torch.float64), atol=ATOL, rtol=RTOL)


@pytest.mark.parametrize("weight_nz", [True, False], ids=lambda x: f"nz{int(x)}")
def test_matmul_fp8_with_bias(runtime, weight_nz):
    m, n, k = 8, 16128, 7168
    x_cpu = _rand_fp8((m, k))
    w_cpu = _rand_fp8((n, k))
    # CPU original: default-device would put it on the NPU and _cpu_ref's .to(float64) keeps the source device.
    with torch.device("cpu"):
        bias_cpu = torch.randn(n, dtype=torch.float32)
    x = _to_npu_fp8(x_cpu)
    if weight_nz:
        w = _to_npu_fp8_nz(w_cpu, f"[{m}, {k}] x [{n}, {k}] fp8 nz bias")
        if w is None:
            pytest.skip("FRACTAL_NZ weight cast unavailable")
    else:
        w = _to_npu_fp8(w_cpu)
    z = torch.zeros(m, n, dtype=torch.float16)

    standard = _cpu_ref(x_cpu, w_cpu, bias_cpu)

    torch.npu.synchronize()
    matmul_with_bias(runtime, x, w, z, bias_cpu.npu(), weight_nz=weight_nz)
    torch.npu.synchronize()

    with torch.device("cpu"):
        # Upcast the fp16 actual into the fp64 reference domain (assert_close needs matching dtypes, compare on CPU).
        torch.testing.assert_close(standard, z.cpu().to(torch.float64), atol=ATOL, rtol=RTOL)


def test_matmul_fp8_transpose_rejected(runtime):
    """The transposed-B L1->L0B load (LoadDataWithTranspose) rejects fp8 on
    dav_3510: host dispatch fails fast instead of computing garbage."""
    m, n, k = 8, 64, 128
    x = _to_npu_fp8(_rand_fp8((m, k)))
    w = _to_npu_fp8(_rand_fp8((k, n)))  # transposed-B storage [k, n]
    z = torch.zeros(m, n, dtype=torch.float16)

    torch.npu.synchronize()
    with pytest.raises(RuntimeError, match="not supported"):
        matmul(runtime, x, w, z, weight_nz=False, transpose=True)
    torch.npu.synchronize()


def test_matmul_fp8_bad_bias_rejected(runtime):
    """The fp8 kernel reads bias as fp32 (MatDtype=float): a fp16/bf16 bias
    would be an n*4B read off an n*2B buffer — host dispatch rejects it."""
    m, n, k = 8, 64, 128
    x = _to_npu_fp8(_rand_fp8((m, k)))
    w = _to_npu_fp8(_rand_fp8((n, k)))
    z = torch.zeros(m, n, dtype=torch.float16)

    torch.npu.synchronize()
    with pytest.raises(RuntimeError, match="not supported"):
        matmul_with_bias(runtime, x, w, z, torch.randn(n, dtype=torch.bfloat16), weight_nz=False)
    torch.npu.synchronize()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
