#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""End-to-end test for ForwardHcPre (DeepSeek-V4 Hyper-Connection pre-activation).

Composes the same host ops as model.cpp (rmsnorm -> matmul -> hc_act) and compares
every intermediate (x_norm, mixes, post, comb, y) against a pure-PyTorch reference.
Step 5 (merge) is folded into hc_act: pre is computed and consumed in-kernel (not
written to GM); y is written instead.

Dtype path (matches model.cpp): x is bf16 (the residual); x_norm is fp32. rmsnorm
does bf16-in -> fp32-out (null weight = no-affine path); matmul then runs fp32-in +
fp32-weight -> fp32-out (transpose=false == F.linear). hc_dim > 6144 exercises the
tiled two-pass rmsnorm path in norm.h.

Collected by the default pytest run; also directly executable:
``python tests/kernels/test_hc_pre.py``.
"""

import sys

import pytest
import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401

from xlite._C import hc_act, matmul, rmsnorm

XLITE_COVERAGE_KERNEL_PREFIXES = ("hc_act_", "matmul_", "norm_")


def hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
    """Pure-PyTorch reference for the DeepSeek-V4 Hyper-Connection gate activation.

    Matches tests/models/deepseek_v4_kernel.py:hc_split_sinkhorn exactly, inlined
    here so this test is self-contained (same design as tests/kernels/test_hc_act.py).

    mixes       [b, s, mix_hc]   mix_hc = (2 + hc_mult) * hc_mult
    hc_scale    [3]              per-segment scale (pre / post / comb)
    hc_base     [mix_hc]         per-segment bias
    returns (pre [b,s,hc_mult], post [b,s,hc_mult], comb [b,s,hc_mult,hc_mult])
    """
    pre = torch.sigmoid(mixes[..., :hc_mult] * hc_scale[0] + hc_base[:hc_mult]) + eps
    post = 2.0 * torch.sigmoid(mixes[..., hc_mult : 2 * hc_mult] * hc_scale[1] + hc_base[hc_mult : 2 * hc_mult])

    comb = mixes[..., 2 * hc_mult :] * hc_scale[2] + hc_base[2 * hc_mult :]
    b, s, _ = comb.shape
    comb = comb.view(b, s, hc_mult, hc_mult)
    comb = comb.softmax(dim=-1) + eps
    col_sum = comb.sum(dim=-2, keepdim=True) + eps
    comb = comb / col_sum
    for _ in range(sinkhorn_iters - 1):
        row_sum = comb.sum(dim=-1, keepdim=True) + eps
        comb = comb / row_sum
        col_sum = comb.sum(dim=-2, keepdim=True) + eps
        comb = comb / col_sum
    return pre, post, comb


HC_MULT = 4
_REF_CHUNK_ROWS = 4096
MIX_HC = (2 + HC_MULT) * HC_MULT  # 24 for hc_mult=4
NORM_EPS = 1e-6
HC_EPS = 1e-6

# (b, s, hidden, sinkhorn_iters). hidden is the per-branch feature dim (D in
# [b,s,hc_mult,D]); the matmul K = hc_mult * hidden.
CASES = [
    (2, 8, 256, 20),
    (1, 4, 512, 20),
    (1, 4, 4096, 20),
    (8, 1024, 4096, 20),
]


def run_case(runtime, b, s, hidden, sinkhorn_iters):
    n = b * s
    hc_dim = HC_MULT * hidden
    torch.manual_seed(1234)
    x_3d = torch.randn(b, s, HC_MULT, hidden, dtype=torch.bfloat16)
    hc_fn = torch.randn(MIX_HC, hc_dim, dtype=torch.float32)  # [outFeatures, hcDim]
    hc_scale = torch.randn(3, dtype=torch.float32)
    hc_base = torch.randn(MIX_HC, dtype=torch.float32)

    # ---- xlite host-op chain (same order as ForwardHcPre) ----
    x_flat = x_3d.reshape(n, hc_dim).contiguous()  # bf16
    x_norm = torch.empty(n, hc_dim, dtype=torch.float32)  # fp32 (rmsnorm bf16-in -> fp32-out)
    mixes = torch.empty(n, MIX_HC, dtype=torch.float32)
    post = torch.empty(n, HC_MULT, dtype=torch.float32)
    comb = torch.empty(n, HC_MULT * HC_MULT, dtype=torch.float32)
    x_residual = x_3d.reshape(n, HC_MULT, hidden).contiguous()  # bf16 [n, hc_mult, hidden]
    y = torch.empty(n, hidden, dtype=torch.bfloat16)
    empty_norm = torch.empty(0, dtype=torch.float32)
    torch.npu.synchronize()

    rmsnorm(runtime, x_flat, empty_norm, x_norm, NORM_EPS, norm_dim=hc_dim, cnt_per_token=1)
    matmul(runtime, x_norm, hc_fn, mixes, weight_nz=False, transpose=False)
    hc_act(runtime, mixes, hc_scale, hc_base, post, comb, HC_MULT, HC_EPS, sinkhorn_iters, x_resid=x_residual, output=y)
    torch.npu.synchronize()

    # ---- chunked fp32 reference + per-chunk compare ----
    # verbatim deepseek_v4.hc_pre: x_ref = flatten(2).float(); rsqrt over the
    # flattened hc_dim; mixes = F.linear(x_ref, hc_fn) * rsqrt; Sinkhorn per
    # token row; y = sum(pre.unsqueeze(-1) * x.view(shape), dim=2). Every step
    # is row-local, so chunking is bit-identical to the one-shot form. The op
    # chain has already run, so each chunk's reference is asserted and
    # released immediately: the peak then holds one chunk's upcast/product
    # pair (~2 x _REF_CHUNK_ROWS x hc_dim fp32) instead of a full-size fp32
    # copy of the input plus full-size reference tensors. The A2 phase probe
    # showed loop locals pin the previous chunk's storage until reassignment
    # (the +256MB in r16), hence the explicit del.
    rows = x_3d.reshape(n, HC_MULT, hidden)
    tag = f"b={b} s={s} hidden={hidden} iters={sinkhorn_iters}"
    # x_norm stays tight; mixes = two independent fp32 GEMMs whose cross-GEMM noise is ~4.4e-4 abs at
    # K=16384 on 910B (cf. test_matmul.py); the sigmoid damping still leaves ~5e-4 abs (dav_c310-measured)
    # on near-zero post where rtol gives no slack: mixes/post (1e-3,1e-3); comb stays tight.
    # y is bf16 out: the mixes noise propagates through sigmoid -> pre and
    # occasionally flips the final fp32->bf16 rounding by 1 ulp; (1e-2, 1e-2)
    # covers any 1-ulp bf16 flip (ulp/|y| <= 2^-8 < 1e-2) with wide margin.
    tol = {"x_norm": (1e-5, 1e-3), "mixes": (1e-3, 1e-3), "post": (1e-3, 1e-3), "comb": (1e-5, 1e-3), "y": (1e-2, 1e-2)}
    for rs in range(0, n, _REF_CHUNK_ROWS):
        re_ = min(rs + _REF_CHUNK_ROWS, n)
        label = f"hc_pre {tag} rows[{rs}:{re_}]"
        x_flat_c = rows[rs:re_].reshape(re_ - rs, hc_dim).float()
        rsqrt_c = torch.rsqrt(x_flat_c.square().mean(-1, keepdim=True) + NORM_EPS)
        mixes_c = F.linear(x_flat_c, hc_fn) * rsqrt_c
        pre_c, post_c, comb_c = hc_split_sinkhorn(
            mixes_c.view(re_ - rs, 1, MIX_HC),
            hc_scale,
            hc_base,
            hc_mult=HC_MULT,
            sinkhorn_iters=sinkhorn_iters,
            eps=HC_EPS,
        )
        pre_c = pre_c.reshape(re_ - rs, HC_MULT)
        y_c = torch.sum(pre_c.unsqueeze(-1) * x_flat_c.view(re_ - rs, HC_MULT, hidden), dim=1).to(torch.bfloat16)
        x_norm_c = x_flat_c * rsqrt_c
        post_c = post_c.reshape(re_ - rs, HC_MULT)
        comb_c = comb_c.reshape(re_ - rs, HC_MULT * HC_MULT)
        torch.testing.assert_close(
            x_norm_c.cpu(), x_norm[rs:re_].cpu(), atol=tol["x_norm"][0], rtol=tol["x_norm"][1], msg=f"{label} x_norm"
        )
        torch.testing.assert_close(
            mixes_c.cpu(), mixes[rs:re_].cpu(), atol=tol["mixes"][0], rtol=tol["mixes"][1], msg=f"{label} mixes"
        )
        torch.testing.assert_close(
            post_c.cpu(), post[rs:re_].cpu(), atol=tol["post"][0], rtol=tol["post"][1], msg=f"{label} post"
        )
        torch.testing.assert_close(
            comb_c.cpu(), comb[rs:re_].cpu(), atol=tol["comb"][0], rtol=tol["comb"][1], msg=f"{label} comb"
        )
        torch.testing.assert_close(y_c.cpu(), y[rs:re_].cpu(), atol=tol["y"][0], rtol=tol["y"][1], msg=f"{label} y")
        del x_flat_c, rsqrt_c, mixes_c, pre_c, post_c, comb_c, y_c, x_norm_c


@pytest.mark.parametrize(
    "b,s,hidden,sinkhorn_iters", CASES, ids=[f"b{b}-s{s}-h{hidden}-it{iters}" for b, s, hidden, iters in CASES]
)
def test_hc_pre(runtime_large, b, s, hidden, sinkhorn_iters):
    run_case(runtime_large, b, s, hidden, sinkhorn_iters)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
