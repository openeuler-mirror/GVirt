#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""End-to-end test for ForwardHcPre in head mode (DeepSeek-V4 hc_head).

hc_head is the final Hyper-Connection head (deepseek_v4.py:725-732). Unlike the attn/ffn
hc_pre, it has no post/comb and no Sinkhorn — only a single pre gate:

    mixes = F.linear(x, hc_fn) * rsqrt              # [b, s, hc_mult]
    pre   = sigmoid(mixes * hc_scale + hc_base) + hc_eps    # hc_scale is [1]
    y     = sum(pre.unsqueeze(-1) * x.view(shape), dim=2)

ForwardHcPre (model.cpp:1487) computes this via the same op chain as attn/ffn hc_pre:
rmsnorm (no-affine) -> matmul -> hc_act(headOnly). The Step-5 pre-merge is folded into
hc_act (pre is consumed in-kernel, not written to GM; y is written instead). The hc_act
kernel auto-detects head mode from hc_base.numel() == hc_mult (the head bias is
[hc_mult], not the attn/ffn [(2+hc_mult)*hc_mult]); see tests/kernels/test_hc_act.py for the
kernel-level A/B.

This test composes the same host ops from Python and compares every observable
intermediate (x_norm, mixes, y) against a pure-PyTorch reference, end-to-end.

Collected by the default pytest run; also directly executable:
``python tests/kernels/test_hc_head.py``.
"""

import sys

import pytest
import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401

from xlite._C import hc_act, matmul, rmsnorm

XLITE_COVERAGE_KERNEL_PREFIXES = ("hc_act_", "matmul_", "norm_")


HC_MULT = 4
NORM_EPS = 1e-6
HC_EPS = 1e-6
_REF_CHUNK_ROWS = 4096

# (b, s, hidden).
CASES = [
    (2, 8, 256),
    (1, 4, 512),
    (1, 4, 4096),
    (8, 4096, 4096),
]


def run_case(runtime, b, s, hidden):
    n = b * s
    hc_dim = HC_MULT * hidden
    torch.manual_seed(4321)
    # x [b, s, hc_mult, hidden] bf16 (residual). hc_fn/scale/base stay fp32.
    x_3d = torch.randn(b, s, HC_MULT, hidden, dtype=torch.bfloat16)
    hc_fn = torch.randn(HC_MULT, hc_dim, dtype=torch.float32)  # [outFeatures=hc_mult, hcDim]
    hc_scale = torch.randn(1, dtype=torch.float32)  # [1] scalar for pre
    hc_base = torch.randn(HC_MULT, dtype=torch.float32)  # [hc_mult] pre bias

    # ---- xlite host-op chain (same order as ForwardHcPre, head path) ----
    x_flat = x_3d.reshape(n, hc_dim).contiguous()  # bf16
    x_norm = torch.empty(n, hc_dim, dtype=torch.float32)  # bf16, as in model.cpp
    mixes = torch.empty(n, HC_MULT, dtype=torch.float32)  # [n, hc_mult]
    post = torch.empty(n, HC_MULT, dtype=torch.float32)
    comb = torch.empty(n, HC_MULT * HC_MULT, dtype=torch.float32)
    y_merge = torch.empty(n, hidden, dtype=torch.bfloat16)
    x_residual = x_3d.reshape(n, HC_MULT, hidden).contiguous()  # bf16 [n, hc_mult, hidden]
    empty_norm = torch.empty(0, dtype=torch.float32)  # no-affine placeholder
    torch.npu.synchronize()

    rmsnorm(runtime, x_flat, empty_norm, x_norm, NORM_EPS, norm_dim=hc_dim, cnt_per_token=1)
    matmul(runtime, x_norm, hc_fn, mixes, weight_nz=False, transpose=False)
    hc_act(runtime, mixes, hc_scale, hc_base, post, comb, HC_MULT, HC_EPS, 20, x_resid=x_residual, output=y_merge)
    torch.npu.synchronize()

    # ---- chunked fp32 reference + compare ----
    # The reference is verbatim deepseek_v4.hc_head (deepseek_v4.py:725-732):
    #   x = x_3d.flatten(2).float(); rsqrt = rsqrt(mean(x^2) + eps)
    #   mixes = F.linear(x, hc_fn) * rsqrt; pre = sigmoid(mixes*scale0 + base) + eps
    #   y = sum(pre.unsqueeze(-1) * x.view(shape), dim=2); x_norm = (x * rsqrt)
    # Every step is row-local, so computing it in row chunks and comparing each
    # chunk against the op outputs is bit-identical to the one-shot version while
    # avoiding full-size fp32 upcasts/products that dominated the case peak.
    tag = f"b={b} s={s} hidden={hidden}"
    # x_norm is elementwise on identical inputs, so it stays tight (1e-5).
    # mixes = two independent fp32 GEMMs; the measured cross-GEMM noise hits ~2.3e-3 (910B, K=16384) and
    # dav_c310 crosses the old 1e-3 atol -> 5e-3 (cf. test_matmul.py); y's 1-ulp bf16 cover: see below.
    # y is bf16 out. The mixes noise propagates through sigmoid -> pre and
    # occasionally flips the final fp32->bf16 rounding by 1 ulp (up to
    # ~0.07% of elements; the hc_act merge itself matches bit-exactly when
    # fed identical mixes, see tests/kernels/test_hc_act.py). (1e-2, 1e-2)
    # covers any 1-ulp bf16 flip (ulp/|y| <= 2^-8 < 1e-2) with wide margin.
    tol = {"x_norm": (1e-5, 1e-3), "mixes": (5e-3, 1e-3), "y": (1e-2, 1e-2)}
    rows = x_3d.reshape(n, HC_MULT, hidden)
    for rs in range(0, n, _REF_CHUNK_ROWS):
        re_ = min(rs + _REF_CHUNK_ROWS, n)
        # x_flat_c mirrors the reference's flatten(2): the rms is computed over
        # the whole flattened hc_dim (= HC_MULT * hidden), not per hidden copy
        x_flat_c = rows[rs:re_].reshape(re_ - rs, hc_dim).float()  # [c, hc_dim] fp32
        rsqrt_c = torch.rsqrt(x_flat_c.square().mean(-1, keepdim=True) + NORM_EPS)
        x_norm_ref_c = x_flat_c * rsqrt_c
        mixes_c = F.linear(x_flat_c, hc_fn) * rsqrt_c
        pre_c = torch.sigmoid(mixes_c * hc_scale[0] + hc_base) + HC_EPS
        x_c = x_flat_c.view(re_ - rs, HC_MULT, hidden)
        y_ref_c = torch.sum(pre_c.unsqueeze(-1) * x_c, dim=1).to(torch.bfloat16).float()
        got_pairs = [
            ("x_norm", x_norm[rs:re_].float(), x_norm_ref_c),
            ("mixes", mixes[rs:re_], mixes_c.reshape(re_ - rs, HC_MULT)),
            ("y", y_merge[rs:re_].float(), y_ref_c),
        ]
        for name, got, want in got_pairs:
            atol, rtol = tol.get(name, (1e-5, 1e-3))
            torch.testing.assert_close(
                want.cpu(), got.cpu(), atol=atol, rtol=rtol, msg=f"hc_head {tag} {name} rows[{rs}:{re_}]"
            )


@pytest.mark.parametrize("b,s,hidden", CASES, ids=[f"b{b}-s{s}-h{hidden}" for b, s, hidden in CASES])
def test_hc_head(runtime, b, s, hidden):
    run_case(runtime, b, s, hidden)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
