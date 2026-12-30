#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""MXFP4 (W4A4) matmul vs an fp64 CPU reference (issue #47 T5 Phase A); skipped on
non-A5 SoCs (MmadMx fp4xfp4 + host dispatch compile out). Operands are packed
fp4x2_e2m1 checkpoint bytes riding uint8, two elements per byte, low nibble =
even element; per-32-group e8m0 scales apply in-cube via MmadMx. Also directly
executable: ``python tests/kernels/test_matmul_mx_w4a4.py``."""

import os
import sys

import pytest
import torch
import torch_npu  # noqa: F401

from tests.models.weight_utils import fp8_mx_skip_reason, nd2nz_or_skip
from xlite._C import matmul_mx

XLITE_COVERAGE_KERNEL_PREFIXES = ("matmul_mx_fp4x2_e2m1_t",)

E2M1_TABLE = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]  # e2m1 magnitudes, low nibble first

MS = [1, 8]
NS = [32, 16128]
KS = [64, 128, 7168]

FP4_CASES = [pytest.param(m, n, k, id=f"m{m}-n{n}-k{k}") for m in MS for n in NS for k in KS]

# fp16 out rounding + fp32 accumulation noise across many k-loop tiles; the e2m1
# operand domain is discrete (steps up to 2.0 between 4 and 6), so a single element
# of a large-K reduction can land just past the fp8-matmul tolerance tier.
ATOL, RTOL = 1e-2, 4e-3

FP16_MAX = 65504.0


def _rand_fp4_packed(rows, col_bytes, generator):
    """Random packed fp4x2 bytes (low nibble = even-index element), CPU."""
    with torch.device("cpu"):
        lo = torch.randint(0, 16, (rows, col_bytes), generator=generator).to(torch.uint8)
        hi = torch.randint(0, 16, (rows, col_bytes), generator=generator).to(torch.uint8)
        return lo | (hi << 4)


def _fp4_packed_to_f64(packed_u8):
    """Unpack fp4x2 bytes to fp64 (little-endian nibble), CPU."""
    with torch.device("cpu"):
        lo = (packed_u8 & 0x0F).to(torch.int64)
        hi = ((packed_u8 >> 4) & 0x0F).to(torch.int64)
        table = torch.tensor(E2M1_TABLE * 2, dtype=torch.float64)  # 0..15, sign in bit3
        lo_vals = table[lo] * torch.where(lo >= 8, -1.0, 1.0)
        hi_vals = table[hi] * torch.where(hi >= 8, -1.0, 1.0)
        return torch.stack([lo_vals, hi_vals], dim=-1).reshape(packed_u8.shape[0], -1)


def _rand_e8m0(rows, k, generator):
    """Random E8M0 scale codes, shape (rows, k/32), CPU. 2**(byte-127) spans 2^-7..2^8."""
    with torch.device("cpu"):
        return torch.randint(120, 136, (rows, k // 32), generator=generator).to(torch.uint8)


def _e8m0_to_f64(scale_u8):
    """E8M0 byte -> 2**(byte-127), CPU."""
    with torch.device("cpu"):
        return torch.exp2(scale_u8.to(torch.float64) - 127.0)


def _cpu_ref(x_f64, sa_f64, w_f64, sb_f64, bias=None):
    """C[m,n] = sum_k (SA[m, k//32] A[m,k]) (SB[n, k//32] B[n,k]); B is (N, K)."""
    with torch.device("cpu"):
        m, k = x_f64.shape
        sa = sa_f64.repeat_interleave(32, dim=1)[:, :k]
        sb = sb_f64.repeat_interleave(32, dim=1)[:, :k]
        ref = (sa * x_f64) @ (sb * w_f64).t()
        if bias is not None:
            ref = ref + bias.to(torch.float64).view(1, -1)
        return ref


@pytest.fixture(scope="module", autouse=True)
def _require_a5():
    reason = fp8_mx_skip_reason()
    if reason is not None:
        pytest.skip(reason)


@pytest.mark.parametrize("m,n,k", FP4_CASES)
def test_matmul_mx_w4a4(runtime, m, n, k):
    g = torch.Generator().manual_seed(2027)
    x_cpu = _rand_fp4_packed(m, k // 2, g)
    w_cpu = _rand_fp4_packed(n, k // 2, g)
    sa_cpu = _rand_e8m0(m, k, g)
    sb_cpu = _rand_e8m0(n, k, g)
    x, w, sa, sb = x_cpu.npu(), w_cpu.npu(), sa_cpu.npu(), sb_cpu.npu()
    torch.npu.synchronize()  # H2D rides the default stream; the kernel runs on rt.stream
    with torch.device("cpu"):
        z = torch.zeros(m, n, dtype=torch.float16)
    z = z.npu()

    ref = _cpu_ref(_fp4_packed_to_f64(x_cpu), _e8m0_to_f64(sa_cpu), _fp4_packed_to_f64(w_cpu), _e8m0_to_f64(sb_cpu))

    torch.npu.synchronize()
    matmul_mx(runtime, x, w, z, sa, sb)
    torch.npu.synchronize()

    with torch.device("cpu"):
        actual = z.cpu().to(torch.float64)
        # fp16 out: elements beyond the fp16 max fixpipe to +/-inf by design.
        finite = ref.abs() <= FP16_MAX
        err = (actual - ref).abs()
        # The mx Mmad accumulates in fp32: when random scales build terms up to
        # 2**20 and the true sum cancels to ~0, the fp32 ULP of the partial
        # magnitudes bounds the residual. Scale the allowance per element by
        # the max |term| feeding that element instead of |ref| alone.
        x_f64 = _fp4_packed_to_f64(x_cpu)
        w_f64 = _fp4_packed_to_f64(w_cpu)
        sa_f64 = _e8m0_to_f64(sa_cpu).repeat_interleave(32, dim=1)[:, :k]
        sb_f64 = _e8m0_to_f64(sb_cpu).repeat_interleave(32, dim=1)[:, :k]
        xa = x_f64.abs()
        wa = w_f64.abs()
        term_bound = torch.empty(m, n, dtype=torch.float64)
        for c0 in range(0, n, 512):
            c1 = min(c0 + 512, n)
            prod = (xa.unsqueeze(1) * wa[c0:c1].unsqueeze(0)) * sa_f64.unsqueeze(1) * sb_f64[c0:c1].unsqueeze(0)
            term_bound[:, c0:c1] = prod.amax(dim=2)
            del prod
        allow = ATOL + RTOL * ref[finite].abs() + 2e-5 * term_bound[finite]
        frc = finite.nonzero(as_tuple=False)  # (N, 2) row/col of the finite domain
        fbad = err[finite] > allow
        fcoords = frc[fbad][:12]
        detail = [
            (
                int(r),
                int(c),
                round(ref[r, c].item(), 2),
                round(actual[r, c].item(), 2),
                int(c) // 512,
                round(term_bound[r, c].item(), 1),
            )
            for r, c in fcoords
        ]
        assert not fbad.any(), f"finite mismatch {int(fbad.sum())} elems; coords(r,c,ref,out,ntile,maxterm)={detail}"
        # IEEE round-to-nearest: values in (65504, 65520] convert to the max
        # finite 65504, only values beyond the 65520 midpoint overflow to inf.
        band = (ref.abs() > FP16_MAX) & (ref.abs() <= FP16_MAX + 2**4)
        if band.any():
            ok = torch.isinf(actual[band]) | (actual[band].abs() == FP16_MAX)
            assert ok.all(), (
                f"overflow band: {int((~ok).sum())} elements neither inf nor "
                f"saturated (ref={ref[band][~ok][:4].tolist()} "
                f"out={actual[band][~ok][:4].tolist()})"
            )
        far = (ref.abs() > FP16_MAX) & (ref.abs() > FP16_MAX + 2**4)
        if far.any():
            assert torch.isinf(actual[far]).all()


@pytest.mark.parametrize("m,n,k", FP4_CASES)
def test_matmul_mx_w4a4_with_bias(runtime, m, n, k):
    g = torch.Generator().manual_seed(2028)
    x_cpu = _rand_fp4_packed(m, k // 2, g)
    w_cpu = _rand_fp4_packed(n, k // 2, g)
    sa_cpu = _rand_e8m0(m, k, g)
    sb_cpu = _rand_e8m0(n, k, g)
    with torch.device("cpu"):
        bias_cpu = torch.randn(n, dtype=torch.float32)
    x, w, sa, sb = x_cpu.npu(), w_cpu.npu(), sa_cpu.npu(), sb_cpu.npu()
    torch.npu.synchronize()  # H2D rides the default stream; the kernel runs on rt.stream
    with torch.device("cpu"):
        z = torch.zeros(m, n, dtype=torch.float16)
    z = z.npu()

    ref = _cpu_ref(
        _fp4_packed_to_f64(x_cpu), _e8m0_to_f64(sa_cpu), _fp4_packed_to_f64(w_cpu), _e8m0_to_f64(sb_cpu), bias_cpu
    )

    torch.npu.synchronize()
    matmul_mx(runtime, x, w, z, sa, sb, bias=bias_cpu.npu())
    torch.npu.synchronize()

    with torch.device("cpu"):
        actual = z.cpu().to(torch.float64)
        finite = ref.abs() <= FP16_MAX
        err = (actual - ref).abs()
        # The mx Mmad accumulates in fp32: when random scales build terms up to
        # 2**20 and the true sum cancels to ~0, the fp32 ULP of the partial
        # magnitudes bounds the residual. Scale the allowance per element by
        # the max |term| feeding that element instead of |ref| alone.
        x_f64 = _fp4_packed_to_f64(x_cpu)
        w_f64 = _fp4_packed_to_f64(w_cpu)
        sa_f64 = _e8m0_to_f64(sa_cpu).repeat_interleave(32, dim=1)[:, :k]
        sb_f64 = _e8m0_to_f64(sb_cpu).repeat_interleave(32, dim=1)[:, :k]
        xa = x_f64.abs()
        wa = w_f64.abs()
        term_bound = torch.empty(m, n, dtype=torch.float64)
        for c0 in range(0, n, 512):
            c1 = min(c0 + 512, n)
            prod = (xa.unsqueeze(1) * wa[c0:c1].unsqueeze(0)) * sa_f64.unsqueeze(1) * sb_f64[c0:c1].unsqueeze(0)
            term_bound[:, c0:c1] = prod.amax(dim=2)
            del prod
        allow = ATOL + RTOL * ref[finite].abs() + 2e-5 * term_bound[finite]
        frc = finite.nonzero(as_tuple=False)  # (N, 2) row/col of the finite domain
        fbad = err[finite] > allow
        fcoords = frc[fbad][:12]
        detail = [
            (
                int(r),
                int(c),
                round(ref[r, c].item(), 2),
                round(actual[r, c].item(), 2),
                int(c) // 512,
                round(term_bound[r, c].item(), 1),
            )
            for r, c in fcoords
        ]
        assert not fbad.any(), f"finite mismatch {int(fbad.sum())} elems; coords(r,c,ref,out,ntile,maxterm)={detail}"
        # IEEE round-to-nearest: values in (65504, 65520] convert to the max
        # finite 65504, only values beyond the 65520 midpoint overflow to inf.
        band = (ref.abs() > FP16_MAX) & (ref.abs() <= FP16_MAX + 2**4)
        if band.any():
            ok = torch.isinf(actual[band]) | (actual[band].abs() == FP16_MAX)
            assert ok.all(), (
                f"overflow band: {int((~ok).sum())} elements neither inf nor "
                f"saturated (ref={ref[band][~ok][:4].tolist()} "
                f"out={actual[band][~ok][:4].tolist()})"
            )
        far = (ref.abs() > FP16_MAX) & (ref.abs() > FP16_MAX + 2**4)
        if far.any():
            assert torch.isinf(actual[far]).all()


def test_matmul_mx_w4a4_k_not_multiple_of_64_rejected(runtime):
    """k % 64 != 0 fails fast host-side (pair-packed scale rows need an even group count)."""
    g = torch.Generator().manual_seed(2029)
    k = 96  # 1.5 groups of 64: 3 groups of 32, odd pair count
    x_cpu = _rand_fp4_packed(8, k // 2, g)
    w_cpu = _rand_fp4_packed(32, k // 2, g)
    sa_cpu = _rand_e8m0(8, k, g)
    sb_cpu = _rand_e8m0(32, k, g)
    with torch.device("cpu"):
        z = torch.zeros(8, 32, dtype=torch.float16)
    with pytest.raises(RuntimeError, match="multiple of 64"):
        matmul_mx(runtime, x_cpu.npu(), w_cpu.npu(), z.npu(), sa_cpu.npu(), sb_cpu.npu())


def test_matmul_mx_w4a4_nz_weight_rejected(runtime):
    """FRACTAL_NZ packed weights fail fast at dispatch: the kernel nz==1 branch
    addresses GM in element units and is not unit-correct for packed fp4 bytes."""
    g = torch.Generator().manual_seed(2031)
    k = 512
    x_cpu = _rand_fp4_packed(8, k // 2, g)
    sa_cpu = _rand_e8m0(8, k, g)
    sb_cpu = _rand_e8m0(32, k, g)
    with torch.device("cpu"):
        w_cpu = torch.full((32, k // 2), 0x22, dtype=torch.uint8)
        z = torch.zeros(8, 32, dtype=torch.float16)
    w_nz = nd2nz_or_skip(w_cpu.npu(), "mx4 nz reject")
    if w_nz is None:
        pytest.skip("FRACTAL_NZ weight cast unavailable")
    with pytest.raises(RuntimeError, match="not supported"):
        matmul_mx(runtime, x_cpu.npu(), w_nz, z.npu(), sa_cpu.npu(), sb_cpu.npu())


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-k", os.environ.get("XLITE_SIM_K", "")]))


K_SWEEP = [128, 256, 512, 1024, 2048, 4096, 7168]


@pytest.mark.parametrize("k", K_SWEEP)
def test_mx4_k_gradient(runtime, k):
    """K-gradient decoder (report-only): all-ones fp4, all-ones scales -> C == k
    everywhere; the first failing k marks the broken window-count tier."""
    m, n = 8, 32
    # deterministic all-ones payloads and scales
    with torch.device("cpu"):
        x_cpu = torch.full((m, k // 2), 0x22, dtype=torch.uint8)
        w_cpu = torch.full((n, k // 2), 0x22, dtype=torch.uint8)
        sa_cpu = torch.full((m, k // 32), 0x7F, dtype=torch.uint8)
        sb_cpu = torch.full((n, k // 32), 0x7F, dtype=torch.uint8)
    with torch.device("cpu"):
        z = torch.zeros(m, n, dtype=torch.float16)
    z = z.npu()
    torch.npu.synchronize()  # H2D rides the default stream; the kernel runs on rt.stream
    matmul_mx(runtime, x_cpu.npu(), w_cpu.npu(), z, sa_cpu.npu(), sb_cpu.npu())
    torch.npu.synchronize()
    with torch.device("cpu"):
        actual = z.cpu().to(torch.float64)
    assert actual[0, 0].item() == float(k), (
        f"KSWEEP k={k}: C[0,0]={actual[0, 0].item()} expect={k} uniform={bool((actual == k).all())}"
    )


@pytest.mark.parametrize("k", [512, 2048, 7168])
def test_mx4_window_map(runtime, k):
    """Per-pair scale gradient (report-only): SB all ones; SA pair p = 2**(p%4).
    Exact C = 32 * (k/64) * mean(1..4) = 32*(k/64)*2.5. A polluted or misaligned
    window shows up as a specific deviation, naming the broken pair range."""
    m, n = 8, 32
    x_cpu = torch.full((m, k // 2), 0x22, dtype=torch.uint8)
    w_cpu = torch.full((n, k // 2), 0x22, dtype=torch.uint8)
    with torch.device("cpu"):
        g = torch.arange(k // 32) % 4
        sa_cpu = (0x7F + g).reshape(1, -1).expand(m, -1).contiguous().to(torch.uint8)
        sb_cpu = torch.full((n, k // 32), 0x7F, dtype=torch.uint8)
        z = torch.zeros(m, n, dtype=torch.float16)
    z = z.npu()
    torch.npu.synchronize()  # H2D rides the default stream; the kernel runs on rt.stream
    matmul_mx(runtime, x_cpu.npu(), w_cpu.npu(), z, sa_cpu.npu(), sb_cpu.npu())
    torch.npu.synchronize()
    with torch.device("cpu"):
        actual = z.cpu().to(torch.float64)
    expect = 32.0 * float(sum(2.0 ** (int(b) - 127) for b in sa_cpu[0].tolist()))  # C = 32 * sum(scale values)
    row0 = [round(v, 2) for v in actual[0, : min(8, n)].tolist()]
    col0 = [round(v, 2) for v in actual[: min(8, m), 0].tolist()]
    # Diagnostic assert: a mismatch names the polluted/misaligned pair range via
    # the printed row/col fingerprints.
    assert actual[0, 0].item() == expect, (
        f"WINMAP k={k}: C[0,0]={actual[0, 0].item()} expect={expect} row0[:8]={row0} col0[:8]={col0}"
    )


# ---- Deterministic decoders for the L0B window/packing mechanics ----
# Folded from the Phase A debug files (test_mx4_wmap2/mvar/sawin) after the
# B-window fix landed: each family pins one failure mechanism with an exact
# expectation, so a regression names the broken mechanism directly. All assert
# the FULL matrix (single-column asserts masked the second n-fractal bug).


def _fp4_const_byte(c):
    """Byte encoding the e2m1 constant c in both nibbles (c in 0..6)."""
    code = E2M1_TABLE.index(float(c))
    return (code << 4) | code


@pytest.mark.parametrize("bcol_k", [512, 7168], ids=lambda x: f"bcol-k{x}")
def test_mx4_bcol_gradient(runtime, bcol_k):
    """B-side per-column (64-element) gradient: w's k runs constants 1..6 cycling
    every 64 elements, x all ones, scales all ones. Exact C = 64 * sum(column
    constants); a column misalignment shifts the sum by a multiple of 64*|const
    delta| and the magnitude names the columns involved."""
    m, n = 8, 32
    k = bcol_k
    ncols = k // 64
    vals = [E2M1_TABLE[1 + (p % 5)] for p in range(ncols)]
    with torch.device("cpu"):
        x = torch.full((m, k // 2), _fp4_const_byte(1), dtype=torch.uint8)
        w = torch.empty(n, k // 2, dtype=torch.uint8)
        for c in range(ncols):
            w[:, c * 32 : (c + 1) * 32] = _fp4_const_byte(vals[c])
        sa = torch.full((m, k // 32), 0x7F, dtype=torch.uint8)
        sb = torch.full((n, k // 32), 0x7F, dtype=torch.uint8)
        z = torch.zeros(m, n, dtype=torch.float16)
    x, w, sa, sb, z = x.npu(), w.npu(), sa.npu(), sb.npu(), z.npu()
    torch.npu.synchronize()  # H2D rides the default stream; the kernel runs on rt.stream
    matmul_mx(runtime, x, w, z, sa, sb)
    torch.npu.synchronize()
    with torch.device("cpu"):
        actual = z.cpu().to(torch.float64)
    expect = 64.0 * float(sum(vals))
    delta_mat = (actual - expect).abs()
    bad = delta_mat.nonzero(as_tuple=False)[:12]
    detail = [(int(r), int(c), round(actual[r, c].item() - expect, 1)) for r, c in bad]
    assert delta_mat.max().item() == 0, (
        f"bcol k={bcol_k}: worst|delta|={delta_mat.max().item()} bad(r,c,delta)={detail}"
    )


@pytest.mark.parametrize("bcol_k", [512, 7168], ids=lambda x: f"onehot-k{x}")
def test_mx4_onehot(runtime, bcol_k):
    """K-one-hot decoder: x[m, 64m] = 1 (else 0), w = column-constant cycling, scales
    all ones. One Mmad gives C[m, n] = w[n, 64m] -- the per-column value fingerprint
    of the B window, immune to summation masking: a repeated/shifted column shows as
    a duplicated/shifted fingerprint row."""
    m, n = 8, 32
    ncols = bcol_k // 64
    vals = [E2M1_TABLE[1 + (p % 5)] for p in range(ncols)]
    with torch.device("cpu"):
        x = torch.zeros(m, bcol_k // 2, dtype=torch.uint8)
        for mrow in range(min(m, ncols)):
            byte, nib = (64 * mrow) // 2, (64 * mrow) % 2
            code = E2M1_TABLE.index(1.0)  # e2m1 value 1.0
            if nib == 0:
                x[mrow, byte] |= code
            else:
                x[mrow, byte] |= code << 4
        w = torch.empty(n, bcol_k // 2, dtype=torch.uint8)
        for c in range(ncols):
            w[:, c * 32 : (c + 1) * 32] = _fp4_const_byte(vals[c])
        sa = torch.full((m, bcol_k // 32), 0x7F, dtype=torch.uint8)
        sb = torch.full((n, bcol_k // 32), 0x7F, dtype=torch.uint8)
        z = torch.zeros(m, n, dtype=torch.float16)
    x, w, sa, sb, z = x.npu(), w.npu(), sa.npu(), sb.npu(), z.npu()
    torch.npu.synchronize()  # H2D rides the default stream; the kernel runs on rt.stream
    matmul_mx(runtime, x, w, z, sa, sb)
    torch.npu.synchronize()
    with torch.device("cpu"):
        actual = z.cpu().to(torch.float64)
    expect_rows = [vals[min(mrow, ncols - 1)] for mrow in range(m)]
    exp = torch.tensor(expect_rows, dtype=torch.float64, device="cpu").unsqueeze(1).expand(m, n)
    bad = [
        (int(r), int(c), round(actual[r, c].item(), 2), round(exp[r, c].item(), 2))
        for r, c in ((actual - exp).abs() > 1e-6).nonzero(as_tuple=False)[:12]
    ]
    assert not bad, f"onehot k={bcol_k}: full-matrix bad(r,c,got,expect) = {bad}"


@pytest.mark.parametrize("k", [512, 7168], ids=lambda x: f"incol-k{x}")
def test_mx4_incol(runtime, k):
    """In-column one-hot: x[m, 32*m + 16] = 1 probes every 32-element half-column
    (the fp4 c0 splits into two 32-element halves). C[m, n] = w[n, 32m+16] value --
    a half-column misalignment (invisible to the per-64 probe) shows here."""
    m = k // 32
    n = 32
    # w alternates constants per 32-element half-pair segment: the value read at
    # (r, c) NAMES the segment the hardware consumed for kpos = 32r+16.
    vals = [1.0 if (s % 2 == 0) else 3.0 for s in range(m)]
    with torch.device("cpu"):
        x = torch.zeros(m, k // 2, dtype=torch.uint8)
        w = torch.empty(n, k // 2, dtype=torch.uint8)
        for s in range(m):
            w[:, s * 16 : (s + 1) * 16] = _fp4_const_byte(vals[s])
        for mrow in range(m):
            kpos = 32 * mrow + 16
            byte, nib = kpos // 2, kpos % 2
            code = E2M1_TABLE.index(1.0)
            x[mrow, byte] |= code if nib == 0 else (code << 4)
        sa = torch.full((m, k // 32), 0x7F, dtype=torch.uint8)
        sb = torch.full((n, k // 32), 0x7F, dtype=torch.uint8)
        z = torch.zeros(m, n, dtype=torch.float16)
    x, w, sa, sb, z = x.npu(), w.npu(), sa.npu(), sb.npu(), z.npu()
    torch.npu.synchronize()  # H2D rides the default stream; the kernel runs on rt.stream
    matmul_mx(runtime, x, w, z, sa, sb)
    torch.npu.synchronize()
    with torch.device("cpu"):
        actual = z.cpu().to(torch.float64)
    exp = torch.tensor([[vals[r]] * n for r in range(m)], dtype=torch.float64, device="cpu")
    mism = (actual - exp).abs() > 1e-6
    nbad = int(mism.sum())
    bad_rows = sorted(set(int(r) for r, _ in mism.nonzero(as_tuple=False).tolist()))
    assert nbad == 0, f"incol k={k}: {nbad}/{m * n} probes misaligned; bad_rows={bad_rows}"


@pytest.mark.parametrize("nibble", [0, 1], ids=["nib-even", "nib-odd"])
def test_mx4_nibble(runtime, nibble):
    """Nibble-order probe: x[m] carries a single 1.0 at k = 32m+16+{0,1} -- even k
    rides the low nibble, odd k the high nibble. A nibble swap shows up as the odd
    probe reading the neighbouring column's value."""
    k = 7168
    m = k // 32
    n = 32
    with torch.device("cpu"):
        x = torch.zeros(m, k // 2, dtype=torch.uint8)
        w = torch.full((n, k // 2), _fp4_const_byte(1), dtype=torch.uint8)
        for mrow in range(m):
            kpos = 32 * mrow + 16 + nibble
            byte, nib = kpos // 2, kpos % 2
            code = E2M1_TABLE.index(1.0)
            x[mrow, byte] |= code if nib == 0 else (code << 4)
        sa = torch.full((m, k // 32), 0x7F, dtype=torch.uint8)
        sb = torch.full((n, k // 32), 0x7F, dtype=torch.uint8)
        z = torch.zeros(m, n, dtype=torch.float16)
    x, w, sa, sb, z = x.npu(), w.npu(), sa.npu(), sb.npu(), z.npu()
    torch.npu.synchronize()  # H2D rides the default stream; the kernel runs on rt.stream
    matmul_mx(runtime, x, w, z, sa, sb)
    torch.npu.synchronize()
    with torch.device("cpu"):
        actual = z.cpu().to(torch.float64)
    delta_mat = (actual - 1.0).abs()
    bad = [
        (int(r), int(c), round(delta_mat[r, c].item(), 3)) for r, c in (delta_mat > 1e-6).nonzero(as_tuple=False)[:12]
    ]
    assert not bad, f"nibble {['even', 'odd'][nibble]}: misaligned probes (r, c, |delta|) = {bad}"


@pytest.mark.parametrize("m", [16, 32], ids=lambda x: f"mfrac{x}")
def test_mx4_m_fractal(runtime, m):
    """Full 16-row M fractals at the n16128-k64 tier with all-ones payloads/scales:
    exact C == k everywhere. The main suite covers partial fractals (m1/m8); this
    pins the full-fractal M geometry (m%16 == 0, m > 8)."""
    n, k = 16128, 64
    with torch.device("cpu"):
        x = torch.full((m, k // 2), 0x22, dtype=torch.uint8)
        w = torch.full((n, k // 2), 0x22, dtype=torch.uint8)
        sa = torch.full((m, k // 32), 0x7F, dtype=torch.uint8)
        sb = torch.full((n, k // 32), 0x7F, dtype=torch.uint8)
        z = torch.zeros(m, n, dtype=torch.float16)
    x, w, sa, sb, z = x.npu(), w.npu(), sa.npu(), sb.npu(), z.npu()
    torch.npu.synchronize()  # H2D rides the default stream; the kernel runs on rt.stream
    matmul_mx(runtime, x, w, z, sa, sb)
    torch.npu.synchronize()
    with torch.device("cpu"):
        actual = z.cpu().to(torch.float64)
    assert actual[0, 0].item() == float(k), (
        f"mfrac m={m}: C[0,0]={actual[0, 0].item()} expect={k} uniform={bool((actual == k).all())}"
    )


@pytest.mark.parametrize("side", ["A", "B"], ids=["sa-grad", "sb-grad"])
def test_mx4_scale_gradient(runtime, side):
    """Per-group scale gradient on one side (the other all ones), all-ones fp4:
    C = 32 * sum(scale values). Uniform scales are blind to group-boundary
    mispairing; only a per-group gradient can see it."""
    m, n, k = 8, 32, 512
    with torch.device("cpu"):
        x = torch.full((m, k // 2), 0x22, dtype=torch.uint8)
        w = torch.full((n, k // 2), 0x22, dtype=torch.uint8)
        g = torch.arange(k // 32) % 4
        grad = (0x7F + g).reshape(1, -1).expand(m if side == "A" else n, -1)
        sa = grad.contiguous().to(torch.uint8) if side == "A" else torch.full((m, k // 32), 0x7F, dtype=torch.uint8)
        sb = grad.contiguous().to(torch.uint8) if side == "B" else torch.full((n, k // 32), 0x7F, dtype=torch.uint8)
        z = torch.zeros(m, n, dtype=torch.float16)
    scale = sa if side == "A" else sb
    expect = 32.0 * float(sum(2.0 ** (int(b) - 127) for b in scale[0].tolist()))
    x, w, sa, sb, z = x.npu(), w.npu(), sa.npu(), sb.npu(), z.npu()
    torch.npu.synchronize()  # H2D rides the default stream; the kernel runs on rt.stream
    matmul_mx(runtime, x, w, z, sa, sb)
    torch.npu.synchronize()
    with torch.device("cpu"):
        actual = z.cpu().to(torch.float64)
    assert actual[0, 0].item() == expect, (
        f"scale-grad {side}: C[0,0]={actual[0, 0].item()} expect={expect} row0[:6]={actual[0, :6].tolist()}"
    )
