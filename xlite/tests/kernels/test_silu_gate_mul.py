# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
"""Keep GDN norm in FP32 through the output gate; reuse the MHA gate kernel.

Collected by the default pytest run; also directly executable:
``python tests/kernels/test_silu_gate_mul.py``.
"""

import sys

import pytest
import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401

from xlite._C import rmsnorm, sigmoid_gate_mul, silu_gate_mul

XLITE_COVERAGE_KERNEL_PREFIXES = ("norm_", "sigmoid_gate_mul_", "silu_gate_mul_")

DTYPES = (torch.bfloat16, torch.float16)
SHAPES = ((1, 1), (1, 128), (17, 6144), (129, 64), (2, 2080), (8192, 64))
GATE_KINDS = ("full", "first_col")
SCALES = (1.0, 0.001)


def _gate_inputs(dtype, shape):
    normed = torch.randn(shape, dtype=torch.float32)
    gate = torch.randn(shape, dtype=dtype)
    out = torch.empty_like(gate)
    return normed, gate, out


@pytest.mark.parametrize("shape", SHAPES, ids=lambda x: f"{x[0]}x{x[1]}")
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda x: str(x).removeprefix("torch."))
def test_silu_gate_mul(runtime, dtype, shape):
    normed, gate, out = _gate_inputs(dtype, shape)
    expected = (normed * F.silu(gate.float())).to(dtype)

    torch.npu.synchronize()
    silu_gate_mul(rt=runtime, normed=normed, gate=gate, out=out)
    torch.testing.assert_close(out.cpu(), expected.cpu(), rtol=0.004, atol=0.004)


@pytest.mark.parametrize("gate_kind", GATE_KINDS)
@pytest.mark.parametrize("shape", SHAPES, ids=lambda x: f"{x[0]}x{x[1]}")
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda x: str(x).removeprefix("torch."))
def test_sigmoid_gate_mul(runtime, dtype, shape, gate_kind):
    normed, gate, out = _gate_inputs(dtype, shape)
    attn = normed.to(dtype)
    raw_gate = gate if gate_kind == "full" else gate[:, :1].contiguous()

    # The MHA public entry keeps sigmoid semantics: single rounding (sigmoid in
    # fp32, multiply in fp32, one cast) like the GDN expected above; casting
    # sigmoid to the dtype before the multiply double-rounds and disagrees with
    # the kernel by 1 ULP on a few large-magnitude elements.
    expected_mha = (attn.float() * torch.sigmoid(raw_gate.float())).to(dtype)

    torch.npu.synchronize()
    sigmoid_gate_mul(runtime, attn, raw_gate, out)
    torch.testing.assert_close(out.cpu(), expected_mha.cpu(), rtol=0.004, atol=0.004)


@pytest.mark.parametrize("scale", SCALES, ids=lambda x: f"scale{x}")
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda x: str(x).removeprefix("torch."))
def test_gdn_norm_gate(runtime, dtype, scale):
    x = (torch.randn(17, 48 * 128) * scale).to(dtype)
    weight = torch.randn(128, dtype=dtype)
    gate = torch.randn_like(x)
    normed = torch.empty_like(x, dtype=torch.float32)
    out = torch.empty_like(x)

    xf = x.float().reshape(17, 48, 128)
    expected = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-6) * weight.float()
    expected = (expected.flatten(1) * F.silu(gate.float())).to(dtype)

    torch.npu.synchronize()
    rmsnorm(runtime, x, weight, normed, 1e-6, norm_dim=128, cnt_per_token=48)
    torch.npu.synchronize()
    silu_gate_mul(rt=runtime, normed=normed, gate=gate, out=out)
    torch.testing.assert_close(out.cpu(), expected.cpu(), rtol=0.005, atol=0.005)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
