# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
"""Per-head fused RMSNorm/output-gate correctness, tails and input contracts."""

import pytest
import torch
import torch_npu  # noqa: F401

from xlite._C import rms_norm_sigmoid_gate

XLITE_COVERAGE_KERNEL_PREFIXES = ("rms_norm_sigmoid_gate_",)


def reference(x, gate, weight, head_dim, eps):
    x = x.float().reshape(x.shape[0], -1, head_dim)
    gate = gate.float().reshape_as(x)
    return (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * weight.float() * gate.sigmoid()).flatten(1)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("tokens,heads", [(0, 8), (1, 1), (1, 8), (7, 3), (33, 8), (97, 8), (129, 8), (2049, 8)])
def test_rms_norm_sigmoid_gate(runtime, dtype, head_dim, tokens, heads):
    x = torch.randn(tokens, heads * head_dim, dtype=dtype)
    gate = torch.randn_like(x) * 4
    weight = torch.randn(head_dim, dtype=dtype)
    # Guard both ends of an otherwise contiguous output view, including tail tiles.
    storage = torch.full((x.numel() + 32,), -33333, dtype=dtype)
    out = storage[16:-16].reshape_as(x)
    expected = reference(x.cpu(), gate.cpu(), weight.cpu(), head_dim, 1e-6).to(dtype) if tokens else x.cpu()
    torch.npu.synchronize()
    rms_norm_sigmoid_gate(runtime, x, gate, weight, out, head_dim)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), expected, rtol=1e-2 if dtype == torch.bfloat16 else 2e-3, atol=1e-5)
    assert not (out == -33333).any().item()
    assert (storage[:16] == -33333).all().item()
    assert (storage[-16:] == -33333).all().item()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("zero_input", [False, True])
def test_inplace_and_extreme_gate(runtime, dtype, zero_input):
    x = torch.randn(65, 3 * 128, dtype=dtype)
    if zero_input:
        x.zero_()
    gate = torch.empty_like(x)
    gate[:, ::2] = 30
    gate[:, 1::2] = -30
    weight = torch.randn(128, dtype=dtype)
    expected = reference(x.cpu(), gate.cpu(), weight.cpu(), 128, 1e-3).to(dtype)
    torch.npu.synchronize()
    rms_norm_sigmoid_gate(runtime, x, gate, weight, x, 128, 1e-3)
    torch.npu.synchronize()
    torch.testing.assert_close(x.cpu(), expected, rtol=1e-2 if dtype == torch.bfloat16 else 2e-3, atol=1e-5)


@pytest.mark.parametrize("invalid", ["head_dim", "shape", "weight", "dtype", "stride", "cpu", "eps", "nan_eps"])
def test_invalid_arguments(runtime, invalid):
    x = torch.randn(2, 256, dtype=torch.bfloat16)
    gate = torch.randn_like(x)
    weight = torch.ones(128, dtype=x.dtype)
    out = torch.empty_like(x)
    head_dim, eps = 128, 1e-6
    if invalid == "head_dim":
        head_dim = 32
    elif invalid == "shape":
        gate = gate[:, :128].contiguous()
    elif invalid == "weight":
        weight = weight[:64]
    elif invalid == "dtype":
        gate = gate.half()
    elif invalid == "stride":
        x = torch.randn(2, 512, dtype=x.dtype)[:, ::2]
    elif invalid == "cpu":
        weight = weight.cpu()
    elif invalid == "eps":
        eps = 0
    elif invalid == "nan_eps":
        eps = float("nan")
    torch.npu.synchronize()
    with pytest.raises(RuntimeError):
        rms_norm_sigmoid_gate(runtime, x, gate, weight, out, head_dim, eps)
