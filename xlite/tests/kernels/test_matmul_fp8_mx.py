#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""matmul_mx (MmadMx, per-32-group e8m0 scales) vs fp64 CPU reference (issue #47
T5 Phase B1); skipped on non-A5 SoCs (dav_3510-only). The quant_dynamic_mx cases
live in test_quant_dyn_mx.py. Also directly executable:
``python tests/kernels/test_matmul_fp8_mx.py``."""

import sys

import pytest
import torch
import torch_npu  # noqa: F401

from tests.kernels.fp8_mx_reference import dequant_mx, mx_quant_cpu
from tests.models.weight_utils import fp8_mx_skip_reason, nd2nz_or_skip
from xlite._C import matmul_mx

XLITE_COVERAGE_KERNEL_PREFIXES = ("matmul_mx_",)

MS = [1, 8, 32, 128]  # 32/128 hit mBlockNum 2/8 (multi-fractal L0A_MX scale windows)
NS = [32, 3200, 4000, 8000, 16128]  # 3200->n0=64, 4000->n0=128, 8000->n0=256, 16128->n0=512 (k0=64)
KS = [64, 128, 7168]  # k % 64: pair-packed e8m0 scales need an even group count

MX_CASES = [pytest.param(m, n, k, id=f"m{m}-n{n}-k{k}") for m in MS for n in NS for k in KS]

# fp16 out rounding (~2^-11 relative) + fp32 accumulation noise, same tier as Phase A.
ATOL, RTOL = 1e-2, 2e-3


def _to_npu_fp8(t_cpu):
    """fp8 CPU -> NPU via the uint8 view (1 B/elem, metadata-only hop)."""
    return t_cpu.view(torch.uint8).npu().view(torch.float8_e4m3fn)


def _to_npu_fp8_nz(t_cpu, context):
    """Same hop for the NZ weight: cast in uint8 (the 1-byte Nz fractal layout is
    dtype-agnostic), then re-view as fp8 so InitXTensor sees FP8_E4M3."""
    out = nd2nz_or_skip(t_cpu.view(torch.uint8).npu(), context)
    if out is None:
        return None
    return out.view(torch.float8_e4m3fn)


@pytest.fixture(scope="module", autouse=True)
def _require_a5():
    reason = fp8_mx_skip_reason()
    if reason is not None:
        pytest.skip(reason)


@pytest.mark.parametrize("weight_nz", [True, False], ids=lambda x: f"nz{int(x)}")
@pytest.mark.parametrize("m,n,k", MX_CASES)
def test_matmul_mx(runtime, m, n, k, weight_nz):
    # Pre-quantized operands on CPU (decouples the matmul from the quant kernel);
    # both sides consume identical codes + scales, so only accumulation/output
    # rounding remains.
    with torch.device("cpu"):
        x_src = torch.randn(m, k, dtype=torch.float32)
        w_src = torch.randn(n, k, dtype=torch.float32)
    xq_cpu, xs_cpu = mx_quant_cpu(x_src)
    wq_cpu, ws_cpu = mx_quant_cpu(w_src)

    x = _to_npu_fp8(xq_cpu)
    xs = xs_cpu.npu()
    ws = ws_cpu.npu()
    if weight_nz:
        w = _to_npu_fp8_nz(wq_cpu, f"[{m}, {k}] x [{n}, {k}] fp8 mx nz")
        if w is None:
            pytest.skip("FRACTAL_NZ weight cast unavailable")
    else:
        w = _to_npu_fp8(wq_cpu)
    with torch.device("cpu"):
        z_cpu = torch.zeros(m, n, dtype=torch.float16)
    z = z_cpu.npu()

    with torch.device("cpu"):
        standard = dequant_mx(xq_cpu, xs_cpu) @ dequant_mx(wq_cpu, ws_cpu).t()

    torch.npu.synchronize()
    matmul_mx(runtime, x, w, z, xs, ws, weight_nz=weight_nz, transpose=False)
    torch.npu.synchronize()

    with torch.device("cpu"):
        torch.testing.assert_close(standard, z.cpu().to(torch.float64), atol=ATOL, rtol=RTOL)


@pytest.mark.parametrize(
    "m,n,k,weight_nz",
    [(8, 16128, 7168, False), (32, 3200, 128, True)],
    ids=["m8-nd", "m32-nz-k128"],
)
def test_matmul_mx_with_bias(runtime, m, n, k, weight_nz):
    with torch.device("cpu"):
        x_src = torch.randn(m, k, dtype=torch.float32)
        w_src = torch.randn(n, k, dtype=torch.float32)
        bias_cpu = torch.randn(n, dtype=torch.float32)
    xq_cpu, xs_cpu = mx_quant_cpu(x_src)
    wq_cpu, ws_cpu = mx_quant_cpu(w_src)
    x = _to_npu_fp8(xq_cpu)
    if weight_nz:
        w = _to_npu_fp8_nz(wq_cpu, f"[{m}, {k}] x [{n}, {k}] fp8 mx nz bias")
        if w is None:
            pytest.skip("FRACTAL_NZ weight cast unavailable")
    else:
        w = _to_npu_fp8(wq_cpu)
    with torch.device("cpu"):
        z_cpu = torch.zeros(m, n, dtype=torch.float16)
    z = z_cpu.npu()

    with torch.device("cpu"):
        standard = dequant_mx(xq_cpu, xs_cpu) @ dequant_mx(wq_cpu, ws_cpu).t() + bias_cpu.to(torch.float64)

    torch.npu.synchronize()
    matmul_mx(runtime, x, w, z, xs_cpu.npu(), ws_cpu.npu(), bias=bias_cpu.npu(), weight_nz=weight_nz)
    torch.npu.synchronize()

    with torch.device("cpu"):
        torch.testing.assert_close(standard, z.cpu().to(torch.float64), atol=ATOL, rtol=RTOL)


def test_matmul_mx_transpose_rejected(runtime):
    """The transposed-B load rejects fp8 on dav_3510: host dispatch fails fast."""
    m, n, k = 8, 64, 128
    with torch.device("cpu"):
        x_src = torch.randn(m, k, dtype=torch.float32)
        w_src = torch.randn(k, n, dtype=torch.float32)  # transposed-B storage
    xq_cpu, xs_cpu = mx_quant_cpu(x_src)
    wq_cpu, ws_cpu = mx_quant_cpu(w_src)
    x = _to_npu_fp8(xq_cpu)
    w = _to_npu_fp8(wq_cpu)
    with torch.device("cpu"):
        z_cpu = torch.zeros(m, n, dtype=torch.float16)
    z = z_cpu.npu()

    torch.npu.synchronize()
    with pytest.raises(RuntimeError, match="not supported"):
        matmul_mx(runtime, x, w, z, xs_cpu.npu(), ws_cpu.npu(), transpose=True)
    torch.npu.synchronize()


def test_matmul_mx_bad_scale_shape_rejected(runtime):
    """Scale shape is load-bearing ([m, k/32] / [n, k/32]): a mismatched scale
    makes the in-cube dequant read garbage — host dispatch rejects it."""
    m, n, k = 8, 64, 128
    with torch.device("cpu"):
        x_src = torch.randn(m, k, dtype=torch.float32)
        w_src = torch.randn(n, k, dtype=torch.float32)
    xq_cpu, xs_cpu = mx_quant_cpu(x_src)
    wq_cpu, ws_cpu = mx_quant_cpu(w_src)
    x = _to_npu_fp8(xq_cpu)
    w = _to_npu_fp8(wq_cpu)
    with torch.device("cpu"):
        z_cpu = torch.zeros(m, n, dtype=torch.float16)
    z = z_cpu.npu()

    torch.npu.synchronize()
    with pytest.raises(RuntimeError, match="scale shape mismatch"):
        matmul_mx(runtime, x, w, z, xs_cpu[:, :-1].npu(), ws_cpu.npu())
    torch.npu.synchronize()


def test_matmul_mx_ragged_k_rejected(runtime):
    """k % 64 breaks the pair-packed scale rows: host dispatch fails fast."""
    m, n, k = 8, 64, 96  # 96 % 64 != 0 but % 32 == 0 — the plain-path k guard passes
    with torch.device("cpu"):
        x_src = torch.randn(m, k, dtype=torch.float32)
        w_src = torch.randn(n, k, dtype=torch.float32)
    xq_cpu, xs_cpu = mx_quant_cpu(x_src)
    wq_cpu, ws_cpu = mx_quant_cpu(w_src)
    x = _to_npu_fp8(xq_cpu)
    w = _to_npu_fp8(wq_cpu)
    with torch.device("cpu"):
        z_cpu = torch.zeros(m, n, dtype=torch.float16)
    z = z_cpu.npu()

    torch.npu.synchronize()
    with pytest.raises(RuntimeError, match="multiple of 64"):
        matmul_mx(runtime, x, w, z, xs_cpu.npu(), ws_cpu.npu())
    torch.npu.synchronize()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
