#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""Correctness test for the hc_pre_fused kernel (whole ForwardHcPre in one MIX launch).

hc_pre_fused fuses the ``rmsnorm -> matmul -> hc_act gates -> merge`` operator chain
(norm_bfloat16_t / matmul_float / hc_act_float / hc_pre_bfloat16_t) into a single
KERNEL_TYPE_MIX_AIC_1_2 launch; see csrc/kernels/hc_pre_fused.h for the pipeline.

This test composes the SAME host-op chain as model.cpp:ForwardHcPre (mirroring
tests/kernels/test_hc_pre.py) and asserts the fused kernel matches it. m > 32 matches
**bitwise** on every intermediate (the AIC runs the same Matmul class with the same
PickMatmulTiling result — swizzle only reorders tiles — and the AIV norm/act row math
replicates norm.h / hc_act.h instruction-for-instruction). The decode split-K path
(m <= 32, is_split_shape) re-associates the fp32 k-sum, so those cases assert
tolerances instead — keep that split when adding cases.

Dtype path (matches model.cpp): x is bf16 (the residual); x_norm is fp32. rmsnorm does
bf16-in -> fp32-out (null weight = no-affine path); matmul then runs fp32-in +
fp32-weight -> fp32-out (transpose=false == F.linear). hidden=4096 exercises
hc_dim=16384 > 6144 (the tiled two-pass rmsnorm path in norm.h); hidden=256 exercises
hc_dim=1024 <= 6144 (the single-pass norm path, replicated via norm.h's
reduce_sum/duplicate_item).

Collected by the default pytest run; also directly executable:
``python tests/kernels/test_hc_pre_fused.py``.
"""

import sys

import pytest
import torch
import torch_npu  # noqa: F401

from xlite._C import hc_act, hc_pre, hc_pre_fused, hc_split_sinkhorn, matmul, rmsnorm

XLITE_COVERAGE_KERNEL_PREFIXES = ("hc_act_", "hc_pre_", "matmul_", "norm_")


def hc_split_sinkhorn_ref(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
    """Pure-PyTorch reference (tests/kernels/test_hc_pre.py:hc_split_sinkhorn)."""
    pre = torch.sigmoid(mixes[..., :hc_mult] * hc_scale[0] + hc_base[:hc_mult]) + eps
    post = 2.0 * torch.sigmoid(mixes[..., hc_mult : 2 * hc_mult] * hc_scale[1] + hc_base[hc_mult : 2 * hc_mult])

    comb = mixes[..., 2 * hc_mult :] * hc_scale[2] + hc_base[2 * hc_mult :]
    b, s, _ = comb.shape
    comb = comb.view(b, s, hc_mult, hc_mult)
    comb = torch.softmax(comb, dim=-1) + eps
    col_sum = comb.sum(dim=-2, keepdim=True) + eps
    comb = comb / col_sum
    for _ in range(sinkhorn_iters - 1):
        row_sum = comb.sum(dim=-1, keepdim=True) + eps
        comb = comb / row_sum
        col_sum = comb.sum(dim=-2, keepdim=True) + eps
        comb = comb / col_sum
    return pre, post, comb


HC_MULT = 4
MIX_HC = (2 + HC_MULT) * HC_MULT  # 24 for hc_mult=4
NORM_EPS = 1e-6
HC_EPS = 1e-6
SINKHORN_ITERS = 20

# (b, s, hidden). hidden=4096 -> hc_dim=16384 (tiled rmsnorm); hidden=256 -> hc_dim=1024
# (single-pass rmsnorm). m=1 exercises the decode corner (a single row on one flat
# worker); m=1024 exercises many tiles across core groups. n=32/n=33 bracket the
# decode split-K boundary (is_split_shape).
CASES = [
    (2, 8, 4096),
    (1, 1, 4096),
    (2, 1, 4096),
    (8, 128, 4096),
    (2, 8, 256),
    (1, 4, 512),
    (2, 16, 256),  # n=32: the largest split-K shape (m == m0, one m-tile)
    (1, 33, 256),  # n=33: the smallest non-split shape
    # hcDim = hcMult*hidden = 20480: the largest shipped act-UB case (bounded by the
    # xFp32 single-row staging, see hc_act.h).
    (1, 4, 5120),
    (4, 64, 5120),
    # hidden % 64 != 0: the 64-lane conv/Axpy envelope's fill lanes must stay inside
    # the 256B-rounded xFp32/yCalc segments (see hc_act.h mergeFp32Len).
    (1, 40, 96),
]

# Head-mode cases (hc_head: mixes is [n, hc_mult], only pre + merge run).
HEAD_CASES = [
    (2, 8, 4096),
    (1, 1, 4096),
    (2, 8, 256),
]


def assert_bitwise(got, want, msg):
    torch.testing.assert_close(want.cpu(), got.cpu(), atol=0, rtol=0, msg=msg)


def is_split_shape(n):
    """The host enables decode split-K (m <= 32): the k range is sliced across AICs
    and the fp32 partial sums are re-associated, so the fused result differs from the
    chain by fp32 rounding (~1e-6) instead of matching bitwise. The sinkhorn chain can
    amplify that slightly; bf16 y is dominated by its own quantization either way."""
    return n <= 32


def assert_match(got, want, msg, is_split):
    if is_split:
        torch.testing.assert_close(want.cpu(), got.cpu(), atol=1e-4, rtol=1e-3, msg=msg)
    else:
        assert_bitwise(got, want, msg)


def assert_match_y(got, want, msg, is_split):
    if is_split:
        torch.testing.assert_close(want.float().cpu(), got.float().cpu(), atol=2e-2, rtol=2e-2, msg=msg)
    else:
        assert_bitwise(got, want, msg)


def run_chain_norm_matmul(runtime, x_flat, hc_fn, n, hc_dim, mix_hc):
    """The shared rmsnorm -> matmul front of the ForwardHcPre chain (model.cpp order)."""
    x_norm = torch.empty(n, hc_dim, dtype=torch.float32)
    mixes = torch.empty(n, mix_hc, dtype=torch.float32)
    empty_norm = torch.empty(0, dtype=torch.float32)
    rmsnorm(runtime, x_flat, empty_norm, x_norm, NORM_EPS, norm_dim=hc_dim, cnt_per_token=1)
    matmul(runtime, x_norm, hc_fn, mixes, weight_nz=False, transpose=False)
    return x_norm, mixes


def run_case(runtime, b, s, hidden, hc_mult=HC_MULT):
    """merge_mode=1 (V4): fused vs rmsnorm -> matmul -> hc_act(preSum=1)."""
    n = b * s
    mix_hc = (2 + hc_mult) * hc_mult
    hc_dim = hc_mult * hidden
    torch.manual_seed(1234)
    x_3d = torch.randn(b, s, hc_mult, hidden, dtype=torch.bfloat16)
    hc_fn = torch.randn(mix_hc, hc_dim, dtype=torch.float32)
    hc_scale = torch.randn(3, dtype=torch.float32)
    hc_base = torch.randn(mix_hc, dtype=torch.float32)

    x_flat = x_3d.reshape(n, hc_dim).contiguous()
    x_residual = x_3d.reshape(n, hc_mult, hidden).contiguous()

    # ---- chain (same order as ForwardHcPre) ----
    torch.npu.synchronize()
    _, mixes = run_chain_norm_matmul(runtime, x_flat, hc_fn, n, hc_dim, mix_hc)
    post = torch.empty(n, hc_mult, dtype=torch.float32)
    comb = torch.empty(n, hc_mult * hc_mult, dtype=torch.float32)
    y_chain = torch.empty(n, hidden, dtype=torch.bfloat16)
    hc_act(
        runtime,
        mixes,
        hc_scale,
        hc_base,
        post,
        comb,
        hc_mult,
        HC_EPS,
        SINKHORN_ITERS,
        x_resid=x_residual,
        output=y_chain,
    )
    torch.npu.synchronize()

    # ---- fused kernel (whole pipeline, merge_mode=1) ----
    post_f = torch.empty(n, hc_mult, dtype=torch.float32)
    comb_f = torch.empty(n, hc_mult * hc_mult, dtype=torch.float32)
    y_fused = torch.empty(n, hidden, dtype=torch.bfloat16)
    hc_pre_fused(
        runtime,
        x_flat,
        hc_fn,
        hc_scale,
        hc_base,
        post_f,
        comb_f,
        y_fused,
        hc_mult,
        NORM_EPS,
        HC_EPS,
        SINKHORN_ITERS,
        merge_mode=1,
    )
    torch.npu.synchronize()

    # ---- compare (bitwise contract; see the module docstring) ----
    tag = f"[V4] b={b} s={s} hidden={hidden}"
    split = is_split_shape(n)
    assert_match(post_f, post, f"hc_pre_fused {tag} post", split)
    assert_match(comb_f, comb, f"hc_pre_fused {tag} comb", split)
    assert_match_y(y_fused, y_chain, f"hc_pre_fused {tag} y", split)


def run_case_head(runtime, b, s, hidden):
    """Head mode (hc_head): mixes is [n, hc_mult]; only pre + merge run."""
    n = b * s
    hc_dim = HC_MULT * hidden
    torch.manual_seed(4321)
    x_3d = torch.randn(b, s, HC_MULT, hidden, dtype=torch.bfloat16)
    hc_fn = torch.randn(HC_MULT, hc_dim, dtype=torch.float32)
    hc_scale = torch.randn(1, dtype=torch.float32)
    hc_base = torch.randn(HC_MULT, dtype=torch.float32)

    x_flat = x_3d.reshape(n, hc_dim).contiguous()
    x_residual = x_3d.reshape(n, HC_MULT, hidden).contiguous()

    # ---- chain (hc_act auto-detects head from hc_base.numel == hc_mult) ----
    torch.npu.synchronize()
    _, mixes = run_chain_norm_matmul(runtime, x_flat, hc_fn, n, hc_dim, HC_MULT)
    post = torch.empty(n, HC_MULT, dtype=torch.float32)
    comb = torch.empty(n, HC_MULT * HC_MULT, dtype=torch.float32)
    y_chain = torch.empty(n, hidden, dtype=torch.bfloat16)
    hc_act(
        runtime,
        mixes,
        hc_scale,
        hc_base,
        post,
        comb,
        HC_MULT,
        HC_EPS,
        SINKHORN_ITERS,
        x_resid=x_residual,
        output=y_chain,
    )
    torch.npu.synchronize()

    # ---- fused kernel: headOnly derived from hc_fn.shape[0] == hc_mult ----
    post_f = torch.empty(n, HC_MULT, dtype=torch.float32)
    comb_f = torch.empty(n, HC_MULT * HC_MULT, dtype=torch.float32)
    y_fused = torch.empty(n, hidden, dtype=torch.bfloat16)
    hc_pre_fused(
        runtime,
        x_flat,
        hc_fn,
        hc_scale,
        hc_base,
        post_f,
        comb_f,
        y_fused,
        HC_MULT,
        NORM_EPS,
        HC_EPS,
        SINKHORN_ITERS,
        merge_mode=1,
    )
    torch.npu.synchronize()

    tag = f"[head] b={b} s={s} hidden={hidden}"
    assert_match_y(y_fused, y_chain, f"hc_pre_fused {tag} y", is_split_shape(n))


def run_case_split(runtime, b, s, hidden):
    """merge_mode=0: fused vs rmsnorm -> matmul -> hc_split_sinkhorn (pre out, no merge)."""
    n = b * s
    hc_dim = HC_MULT * hidden
    torch.manual_seed(1234)
    x_3d = torch.randn(b, s, HC_MULT, hidden, dtype=torch.bfloat16)
    hc_fn = torch.randn(MIX_HC, hc_dim, dtype=torch.float32)
    hc_scale = torch.randn(3, dtype=torch.float32)
    hc_base = torch.randn(MIX_HC, dtype=torch.float32)

    x_flat = x_3d.reshape(n, hc_dim).contiguous()

    # ---- chain ----
    torch.npu.synchronize()
    _, mixes = run_chain_norm_matmul(runtime, x_flat, hc_fn, n, hc_dim, MIX_HC)
    pre = torch.empty(n, HC_MULT, dtype=torch.float32)
    post = torch.empty(n, HC_MULT, dtype=torch.float32)
    comb = torch.empty(n, HC_MULT * HC_MULT, dtype=torch.float32)
    hc_split_sinkhorn(runtime, mixes, hc_scale, hc_base, pre, post, comb, HC_MULT, HC_EPS, SINKHORN_ITERS)
    torch.npu.synchronize()

    # ---- fused kernel (merge_mode=0: output unused, empty placeholder) ----
    pre_f = torch.empty(n, HC_MULT, dtype=torch.float32)
    post_f = torch.empty(n, HC_MULT, dtype=torch.float32)
    comb_f = torch.empty(n, HC_MULT * HC_MULT, dtype=torch.float32)
    hc_pre_fused(
        runtime,
        x_flat,
        hc_fn,
        hc_scale,
        hc_base,
        post_f,
        comb_f,
        torch.empty(0, dtype=torch.bfloat16),
        HC_MULT,
        NORM_EPS,
        HC_EPS,
        SINKHORN_ITERS,
        merge_mode=0,
        pre=pre_f,
    )
    torch.npu.synchronize()

    tag = f"[split] b={b} s={s} hidden={hidden}"
    split = is_split_shape(n)
    assert_match(pre_f, pre, f"hc_pre_fused {tag} pre", split)
    assert_match(post_f, post, f"hc_pre_fused {tag} post", split)
    assert_match(comb_f, comb, f"hc_pre_fused {tag} comb", split)


def run_case_ext_merge(runtime, b, s, hidden, expect_pre_out=True):
    """merge_mode=2 (V4.1): fused vs hc_split_sinkhorn + hc_pre(pre_mix). With
    expect_pre_out=False the sinkhorn pre goes to the op's internal pooled scratch
    (only post/comb/y stay observable)."""
    n = b * s
    hc_dim = HC_MULT * hidden
    torch.manual_seed(1234)
    x_3d = torch.randn(b, s, HC_MULT, hidden, dtype=torch.bfloat16)
    hc_fn = torch.randn(MIX_HC, hc_dim, dtype=torch.float32)
    hc_scale = torch.randn(3, dtype=torch.float32)
    hc_base = torch.randn(MIX_HC, dtype=torch.float32)
    # External routing weights (V4.1 threads them across layers); independent of the
    # sinkhorn pre so the two merge coefficient sources stay distinguishable.
    pre_mix = torch.randn(n, HC_MULT, dtype=torch.float32)

    x_flat = x_3d.reshape(n, hc_dim).contiguous()
    x_residual = x_3d.reshape(n, HC_MULT, hidden).contiguous()

    # ---- chain ----
    torch.npu.synchronize()
    _, mixes = run_chain_norm_matmul(runtime, x_flat, hc_fn, n, hc_dim, MIX_HC)
    pre = torch.empty(n, HC_MULT, dtype=torch.float32)
    post = torch.empty(n, HC_MULT, dtype=torch.float32)
    comb = torch.empty(n, HC_MULT * HC_MULT, dtype=torch.float32)
    y_chain = torch.empty(n, hidden, dtype=torch.bfloat16)
    hc_split_sinkhorn(runtime, mixes, hc_scale, hc_base, pre, post, comb, HC_MULT, HC_EPS, SINKHORN_ITERS)
    hc_pre(runtime, x_residual, pre_mix, y_chain, n, HC_MULT, hidden)
    torch.npu.synchronize()

    # ---- fused kernel (merge_mode=2: pre written AND merged with pre_mix) ----
    pre_f = torch.empty(n, HC_MULT, dtype=torch.float32)
    post_f = torch.empty(n, HC_MULT, dtype=torch.float32)
    comb_f = torch.empty(n, HC_MULT * HC_MULT, dtype=torch.float32)
    y_fused = torch.empty(n, hidden, dtype=torch.bfloat16)
    hc_pre_fused(
        runtime,
        x_flat,
        hc_fn,
        hc_scale,
        hc_base,
        post_f,
        comb_f,
        y_fused,
        HC_MULT,
        NORM_EPS,
        HC_EPS,
        SINKHORN_ITERS,
        merge_mode=2,
        pre=pre_f if expect_pre_out else None,
        pre_mix=pre_mix,
    )
    torch.npu.synchronize()

    tag = f"[V4.1{'' if expect_pre_out else ' scratch-pre'}] b={b} s={s} hidden={hidden}"
    split = is_split_shape(n)
    if expect_pre_out:
        assert_match(pre_f, pre, f"hc_pre_fused {tag} pre", split)
    assert_match(post_f, post, f"hc_pre_fused {tag} post", split)
    assert_match(comb_f, comb, f"hc_pre_fused {tag} comb", split)
    assert_match_y(y_fused, y_chain, f"hc_pre_fused {tag} y", split)


@pytest.mark.parametrize("b,s,hidden", CASES, ids=[f"b{b}-s{s}-h{h}" for b, s, h in CASES])
def test_hc_pre_fused_v4(runtime_large, b, s, hidden):
    run_case(runtime_large, b, s, hidden)


@pytest.mark.parametrize("b,s,hidden", HEAD_CASES, ids=[f"b{b}-s{s}-h{h}" for b, s, h in HEAD_CASES])
def test_hc_pre_fused_head(runtime_large, b, s, hidden):
    run_case_head(runtime_large, b, s, hidden)


@pytest.mark.parametrize("b,s,hidden", CASES, ids=[f"b{b}-s{s}-h{h}" for b, s, h in CASES])
def test_hc_pre_fused_split(runtime_large, b, s, hidden):
    run_case_split(runtime_large, b, s, hidden)


@pytest.mark.parametrize("b,s,hidden", CASES, ids=[f"b{b}-s{s}-h{h}" for b, s, h in CASES])
def test_hc_pre_fused_ext_merge(runtime_large, b, s, hidden):
    run_case_ext_merge(runtime_large, b, s, hidden)


@pytest.mark.parametrize("hc_mult", [1, 2, 7], ids=["k1", "k2", "k7"])
def test_hc_pre_fused_hc_mult(runtime_large, hc_mult):
    """hc_mult sweep: 1 (1x1 comb corner), 2, and 7 (mix_hc=63 against the n0 floor of
    64 -- the tightest fit the n0 >= mixHc host guard allows). merge_mode=1. On the
    24-cube/48-AIV grid n=520 gives 47/48 AIVs one full HC_BATCH_GROUP group plus a
    3-token tail (the last AIV only tail tokens), so the D1 group-batched Sinkhorn
    derivations (combRepBatch, the G=8 reduce windows, the col-normalize srcGap=K-1)
    are exercised for every hc_mult, not just 4."""
    run_case(runtime_large, 2, 260, 256, hc_mult=hc_mult)


def test_hc_pre_fused_ext_merge_scratch_pre(runtime_large):
    """merge_mode=2 with pre omitted: the sinkhorn pre goes to the op's internal pooled
    scratch (the V4.1 throwaway path); post/comb/y stay observable."""
    run_case_ext_merge(runtime_large, 2, 8, 256, expect_pre_out=False)


def test_hc_pre_fused_rejects_invalid(runtime_large):
    """Validation throws before any launch: hcMult == 8 degenerates the act gathers'
    SetMask to a full mask, hcDim must be a multiple of hcMult, merge_mode only has
    0/1/2, x must be bf16, and merge_mode 0 needs the pre output tensor."""
    n, hidden = 2, 256
    hc_dim = HC_MULT * hidden
    torch.manual_seed(7)
    x = torch.randn(n, hc_dim, dtype=torch.bfloat16)
    hc_fn = torch.randn(MIX_HC, hc_dim, dtype=torch.float32)
    hc_scale = torch.randn(3, dtype=torch.float32)
    hc_base = torch.randn(MIX_HC, dtype=torch.float32)
    post = torch.empty(n, HC_MULT, dtype=torch.float32)
    comb = torch.empty(n, HC_MULT * HC_MULT, dtype=torch.float32)
    out = torch.empty(n, hidden, dtype=torch.bfloat16)

    with pytest.raises(RuntimeError, match="hcMult"):
        hc_pre_fused(
            runtime_large,
            x,
            hc_fn,
            hc_scale,
            hc_base,
            post,
            comb,
            out,
            8,
            NORM_EPS,
            HC_EPS,
            SINKHORN_ITERS,
            merge_mode=1,
        )
    with pytest.raises(RuntimeError, match="mergeMode"):
        hc_pre_fused(
            runtime_large,
            x,
            hc_fn,
            hc_scale,
            hc_base,
            post,
            comb,
            out,
            HC_MULT,
            NORM_EPS,
            HC_EPS,
            SINKHORN_ITERS,
            merge_mode=3,
        )
    with pytest.raises(RuntimeError, match="BF16"):
        hc_pre_fused(
            runtime_large,
            x.float(),
            hc_fn,
            hc_scale,
            hc_base,
            post,
            comb,
            out,
            HC_MULT,
            NORM_EPS,
            HC_EPS,
            SINKHORN_ITERS,
            merge_mode=1,
        )
    with pytest.raises(RuntimeError, match="multiple of hcMult"):
        hc_pre_fused(
            runtime_large,
            x[:, :-1].contiguous(),
            hc_fn,
            hc_scale,
            hc_base,
            post,
            comb,
            out,
            HC_MULT,
            NORM_EPS,
            HC_EPS,
            SINKHORN_ITERS,
            merge_mode=1,
        )
    with pytest.raises(RuntimeError, match="pre output"):
        hc_pre_fused(
            runtime_large,
            x,
            hc_fn,
            hc_scale,
            hc_base,
            post,
            comb,
            out,
            HC_MULT,
            NORM_EPS,
            HC_EPS,
            SINKHORN_ITERS,
            merge_mode=0,
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
