#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""Correctness test for the engram_gate kernel: the DeepSeek-V4.1 engram
post-wkv fused gate + residual inject (AIV), C++ counterpart of the triton kernel in
vllm_ascend/ops/triton/engram_gate.py.

For each (token, hc-branch) pair the kernel computes, over DIM:
  rstd = rsqrt(mean(h^2)+eps) * rsqrt(mean(key^2)+eps)
  dot  = sum(h * (qw*kw) * key) * rstd * dim^-0.5
  gate = sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot))
  gate = mask ? gate : 0
  out  = hResid + gate * value

The torch reference mirrors engram_gate.py exactly (un-fused FP32 order), and
serves as the oracle since the triton kernel itself is not available on NPU.

Collected by the default pytest run; also directly executable:
``python tests/kernels/test_engram_gate.py``.
"""

import sys

import pytest
import torch
import torch_npu  # noqa: F401

from tests.models.weight_utils import npu_soc_name
from xlite._C import engram_gate

XLITE_COVERAGE_KERNEL_PREFIXES = ("engram_gate_",)

MASKS = ["all", "partial", "none"]

# V4.1 topology: HC = 4, DIM = 5120 (Flash-1017-w8a8 checkpoint); the kernel loads
# the row whole (no tiling). Cover decode (T=1), prefill (T=8/41), and a small
# DIM=128 for reduce sanity. bf16 only -- V4.1 is a w8a8 bf16 model.
UNROTATED_CASES = [
    pytest.param(1, 4, 128, id="T1-HC4-D128"),
    pytest.param(8, 4, 128, id="T8-HC4-D128"),
    pytest.param(1, 4, 5120, id="T1-HC4-D5120"),
    pytest.param(8, 4, 5120, id="T8-HC4-D5120"),
    pytest.param(41, 4, 5120, id="T41-HC4-D5120"),
]
ROTATED_CASES = [
    pytest.param(1, 4, 128, id="T1-HC4-D128"),
    pytest.param(8, 4, 128, id="T8-HC4-D128"),
    pytest.param(1, 4, 5120, id="T1-HC4-D5120"),
    pytest.param(8, 4, 5120, id="T8-HC4-D5120"),
]


def torch_engram_gate(hidden, kv, q_weight, k_weight, token_mask, eps):
    """Pure-torch oracle matching vllm_ascend/ops/triton/engram_gate.py:34-48.

    Run on CPU: the kernel inputs are bf16 NPU tensors; we compute the reference
    in fp32 on CPU (copysign is not an NPU op, and the oracle need not be fast).
    """
    dev = "cpu"
    h = hidden.to(dev).float()  # [T, HC, DIM]
    T, HC, DIM = h.shape
    key = kv.to(dev).float()[:, : HC * DIM].view(T, HC, DIM)
    value = kv.to(dev).float()[:, HC * DIM :]  # [T, DIM]
    qw = q_weight.to(dev).float()  # [HC, DIM]
    kw = k_weight.to(dev).float()  # [HC, DIM]
    mask = token_mask.to(dev).view(T, 1).float()  # [T, 1]

    # rstd = rsqrt(mean(h^2) + eps) * rsqrt(mean(key^2) + eps)
    rstd_h = torch.rsqrt((h * h).mean(-1) + eps)  # [T, HC]
    rstd_k = torch.rsqrt((key * key).mean(-1) + eps)  # [T, HC]
    rstd = rstd_h * rstd_k  # [T, HC]

    # dot = sum(h * (qw * kw) * key) * rstd * dim^-0.5
    qk = qw * kw  # [HC, DIM]
    dot = (h * qk * key).sum(-1) * rstd * (DIM**-0.5)  # [T, HC]

    # gate = sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot))
    mag = torch.sqrt(torch.clamp(dot.abs(), min=1e-6))
    # copysign: +mag when dot >= 0 (incl. +0), -mag when dot < 0. torch.copysign
    # honors the sign bit; for plain dot == 0 this yields +mag, matching the
    # triton bitcast(&0x80000000) which is 0 for +0.0.
    signed_mag = torch.copysign(mag, dot)
    gate = torch.sigmoid(signed_mag)  # [T, HC]

    # gate = mask ? gate : 0
    gate = gate * mask  # [T, HC]

    # out = h + gate * value
    out = h + gate.unsqueeze(-1) * value.unsqueeze(1)  # [T, HC, DIM]
    return out.to(torch.bfloat16).to(hidden.device)


def run_test(rt, num_tokens, hc_mult, dim, dtype, msg, mask_mode="all"):
    torch.manual_seed(1234 + num_tokens * 7 + hc_mult * 13 + dim)
    hidden = torch.randn(num_tokens, hc_mult, dim, dtype=dtype)
    # kv = [key(HC * DIM) + value(DIM)]; small values keep dot in a sane range.
    kv = torch.randn(num_tokens, (hc_mult + 1) * dim, dtype=dtype) * 0.1
    qw = torch.randn(hc_mult, dim, dtype=dtype) * 0.1
    kw = torch.randn(hc_mult, dim, dtype=dtype) * 0.1

    if mask_mode == "all":
        mask = torch.ones(num_tokens, dtype=torch.int32)
    elif mask_mode == "none":
        mask = torch.zeros(num_tokens, dtype=torch.int32)
    else:  # "partial"
        mask = (torch.arange(num_tokens) % 2 == 0).to(torch.int32)

    standard = torch_engram_gate(hidden, kv, qw, kw, mask, 1e-6)

    out = torch.empty(num_tokens, hc_mult, dim, dtype=dtype)
    torch.npu.synchronize()
    # Unrotated path: hidden_residual aliases hidden's storage (explicit pass).
    engram_gate(
        rt,
        hidden,
        kv=kv,
        q_weight=qw,
        k_weight=kw,
        mask=mask,
        out=out,
        hc_mult=hc_mult,
        dim=dim,
        eps=1e-6,
        hidden_residual=hidden,
    )
    torch.npu.synchronize()
    torch.testing.assert_close(standard, out, rtol=1e-2, atol=1e-3, msg=f"{msg}: output mismatch")

    # Default path: omit hidden_residual (nullopt) -> host aliases hidden. Must
    # match the explicit-pass result above (same unrotated semantics).
    out2 = torch.empty(num_tokens, hc_mult, dim, dtype=dtype)
    torch.npu.synchronize()
    engram_gate(
        rt,
        hidden,
        kv=kv,
        q_weight=qw,
        k_weight=kw,
        mask=mask,
        out=out2,
        hc_mult=hc_mult,
        dim=dim,
        eps=1e-6,
    )
    torch.npu.synchronize()
    torch.testing.assert_close(standard, out2, rtol=1e-2, atol=1e-3, msg=f"{msg}/nullopt: output mismatch")


def torch_engram_gate_rotated(hidden, kv, q_weight, k_weight, token_mask, eps, rotation):
    """Rotated-basis oracle: un-rotate hidden for the gate math (dot/rstd on the
    original basis), then inject onto the rotated residual stream. Mirrors
    vllm_ascend/models/deepseek_v41/engram/common.py:engram_gate.
    rotation: [BS, BS] block applied to each BS-chunk of the last dim."""
    dev = "cpu"
    h = hidden.to(dev).float()  # [T, HC, DIM] rotated
    T, HC, DIM = h.shape
    BS = rotation.shape[0]
    nblk = DIM // BS
    key = kv.to(dev).float()[:, : HC * DIM].view(T, HC, DIM)  # original basis
    value = kv.to(dev).float()[:, HC * DIM :]  # rotated basis
    qw = q_weight.to(dev).float()
    kw = k_weight.to(dev).float()
    mask = token_mask.to(dev).view(T, 1).float()

    # original = hidden @ rotation  (block-diagonal: per BS-chunk matmul)
    h_blk = h.view(T, HC, nblk, BS)
    rot_cpu = rotation.to(dev).float()
    original = (h_blk @ rot_cpu).view(T, HC, DIM)

    rstd_h = torch.rsqrt((original * original).mean(-1) + eps)  # == rstd of h (R orthogonal)
    rstd_k = torch.rsqrt((key * key).mean(-1) + eps)
    rstd = rstd_h * rstd_k
    qk = qw * kw
    dot = (original * qk * key).sum(-1) * rstd * (DIM**-0.5)
    mag = torch.sqrt(torch.clamp(dot.abs(), min=1e-6))
    signed_mag = torch.copysign(mag, dot)
    gate = torch.sigmoid(signed_mag)
    gate = gate * mask
    # inject onto the ROTATED residual stream (h); value is already rotated.
    out = h + gate.unsqueeze(-1) * value.unsqueeze(1)
    return out.to(torch.bfloat16).to(hidden.device)


def run_test_rotated(rt, num_tokens, hc_mult, dim, dtype, msg, mask_mode="all"):
    """Rotated path: pass un-rotated hidden as `hidden` (gate math) and the
    rotated residual as `hidden_residual` (inject). The caller would normally
    derive the un-rotated hidden via matmul(hidden_rotated, R.T); here we
    construct both directly so the kernel under test sees two distinct tensors."""
    torch.manual_seed(4321 + num_tokens * 7 + hc_mult * 13 + dim)
    BS = 32
    assert dim % BS == 0, "rotated test requires dim divisible by 32"
    # rotated residual stream (what lives in the model)
    hidden_rot = torch.randn(num_tokens, hc_mult, dim, dtype=dtype)
    # block-diagonal orthogonal rotation (one [BS, BS] block, identity-diag-ish)
    r = torch.randn(BS, BS, dtype=torch.float32)
    rot, _ = torch.linalg.qr(r)  # orthogonal
    # un-rotated hidden = hidden_rot @ rot (matches common.py's @ rotation.T semantics
    # since rot here is the .T the native code loads)
    hidden_unrot = (hidden_rot.float().view(-1, dim // BS, BS) @ rot).view_as(hidden_rot).to(dtype)

    kv = torch.randn(num_tokens, (hc_mult + 1) * dim, dtype=dtype) * 0.1
    qw = torch.randn(hc_mult, dim, dtype=dtype) * 0.1
    kw = torch.randn(hc_mult, dim, dtype=dtype) * 0.1
    if mask_mode == "all":
        mask = torch.ones(num_tokens, dtype=torch.int32)
    elif mask_mode == "none":
        mask = torch.zeros(num_tokens, dtype=torch.int32)
    else:
        mask = (torch.arange(num_tokens) % 2 == 0).to(torch.int32)

    standard = torch_engram_gate_rotated(hidden_rot, kv, qw, kw, mask, 1e-6, rot)

    out = torch.empty(num_tokens, hc_mult, dim, dtype=dtype)
    torch.npu.synchronize()
    # hidden = un-rotated (gate math), hidden_residual = rotated (inject add)
    engram_gate(
        rt,
        hidden_unrot,
        kv=kv,
        q_weight=qw,
        k_weight=kw,
        mask=mask,
        out=out,
        hc_mult=hc_mult,
        dim=dim,
        eps=1e-6,
        hidden_residual=hidden_rot,
    )
    torch.npu.synchronize()
    torch.testing.assert_close(standard, out, rtol=1e-2, atol=1e-3, msg=f"{msg}: output mismatch")


@pytest.mark.parametrize("mask_mode", MASKS)
@pytest.mark.parametrize("num_tokens,hc_mult,dim", UNROTATED_CASES)
def test_unrotated(runtime, num_tokens, hc_mult, dim, mask_mode):
    msg = f"[unrotated/bf16/T={num_tokens}/HC={hc_mult}/D={dim}/mask={mask_mode}]"
    run_test(runtime, num_tokens, hc_mult, dim, torch.bfloat16, msg, mask_mode=mask_mode)


@pytest.mark.parametrize("mask_mode", MASKS)
@pytest.mark.parametrize("num_tokens,hc_mult,dim", ROTATED_CASES)
def test_rotated(runtime, num_tokens, hc_mult, dim, mask_mode):
    msg = f"[rotated/bf16/T={num_tokens}/HC={hc_mult}/D={dim}/mask={mask_mode}]"
    run_test_rotated(runtime, num_tokens, hc_mult, dim, torch.bfloat16, msg, mask_mode=mask_mode)


# UB-budget negative dim per arch (issue #47): first dim where
# EngramGateUbNeed(dim, 2) + 512 exceeds the arch UB_SIZE.
_UB_NEG_DIM = 7040 if (npu_soc_name() or "").startswith("Ascend950") else 5504

# Negative cases: pin the host-side guards (dim % 64, UB budget, hiddenResidual
# shape/dtype). Removing any guard without a matching expect-throw here would
# silently re-open the kernel to UB corruption / OOB reads.
NEGATIVE_CASES = [
    # dim not a multiple of 64.
    pytest.param("dim must be a multiple of 64", 100, None, id="dim-not-multiple-64"),
    # dim over the UB budget (EngramGateUbNeed(dim, 2) + 512 > UB_SIZE):
    # 5504 on the 192KB C220 UB, 7040 on the 248KB C310 one (issue #47).
    pytest.param("exceeds kernel UB budget", _UB_NEG_DIM, None, id="ub-budget"),
    # hidden_residual shape mismatch.
    pytest.param(
        "hiddenResidual must match hidden shape/dtype",
        128,
        ((2, 4, 64), torch.bfloat16),
        id="hres-shape",
    ),
    # hidden_residual dtype mismatch (fp16 vs bf16) -> same shape/dtype guard.
    pytest.param(
        "hiddenResidual must match hidden shape/dtype",
        128,
        ((2, 4, 128), torch.float16),
        id="hres-dtype",
    ),
]


@pytest.mark.parametrize("msg,dim,hres_spec", NEGATIVE_CASES)
def test_invalid_inputs(runtime, msg, dim, hres_spec):
    # Build a shape-consistent arg set so the target guard (not an earlier
    # shape check) fires: hidden/kv/qw/kw/out all match (T, HC, dim).
    T, HC = 2, 4
    hidden = torch.randn(T, HC, dim, dtype=torch.bfloat16)
    kv = torch.randn(T, (HC + 1) * dim, dtype=torch.bfloat16) * 0.1
    qw = torch.randn(HC, dim, dtype=torch.bfloat16) * 0.1
    kw = torch.randn(HC, dim, dtype=torch.bfloat16) * 0.1
    mask = torch.ones(T, dtype=torch.int32)
    out = torch.empty(T, HC, dim, dtype=torch.bfloat16)
    args = dict(
        rt=runtime, hidden=hidden, kv=kv, q_weight=qw, k_weight=kw, mask=mask, out=out, hc_mult=HC, dim=dim, eps=1e-6
    )
    if hres_spec is not None:
        shape, dtype = hres_spec
        args["hidden_residual"] = torch.randn(shape, dtype=dtype)
    with pytest.raises(RuntimeError) as exc:
        engram_gate(**args)
        torch.npu.synchronize()
    assert msg in str(exc.value), f"{msg}: threw, but wrong message: {exc.value}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
