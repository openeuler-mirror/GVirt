#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""MXFP W4A8 (issue #47 T5 Phase B/F): fp4x2_e2m1 weight x MXFP8 activation vs an
fp64 CPU reference, with the torch_npu.npu_quant_matmul official oracle as the
cross-check. Skipped on non-A5 SoCs (MmadMx + host dispatch compile out).

The kernel under test is the single fused MIX kernel: an AIV prologue expands the
packed fp4 checkpoint bytes to fp8 e4m3 in UB and writes the result straight into
L1 (B1 position, no GM round trip), while the AIC side runs the f8xf8 MmadMx on
each l1B window under a CrossCore double-buffer handshake. The e8m0 B scale bytes
are pre-added +6 by the caller (the bit-splice expansion is exact x 2^-6 and
the MmadMx consumes the pre-added bytes as-is), so the GM weight/scale contract
is the raw checkpoint layout.

Also directly executable: ``python tests/kernels/test_matmul_mx_w4a8.py``."""

import os
import sys

import pytest
import torch
import torch_npu  # noqa: F401

from tests.kernels.fp8_mx_reference import mx_quant_cpu
from tests.models.weight_utils import fp8_mx_skip_reason
from xlite._C import matmul_mx

XLITE_COVERAGE_KERNEL_PREFIXES = ("matmul_mx_w4a8_mxfp_t",)

E2M1_TABLE = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]  # e2m1 magnitudes, low nibble first

MS = [1, 8, 32]
NS = [32, 256, 16128]
KS = [64, 128, 7168]

W4A8_CASES = [pytest.param(m, n, k, id=f"m{m}-n{n}-k{k}") for m in MS for n in NS for k in KS]

# Beyond the sweep: m > m0 drives mLoop > 1 (the AIV must re-produce the B
# windows per m-tile — the CrossCore data-ready events are one-shot) and
# multi-fractal L0A_MX scale windows (the fp8-mx sibling's precedent); n not a
# multiple of 16 drives the AIV pad-row zero-fill branch.
W4A8_CASES += [
    pytest.param(128, 256, 128, id="m128-n256-k128-multi-fractal"),
    pytest.param(192, 16128, 128, id="m192-n16128-k128-multi-m-tile"),
    pytest.param(8, 40, 128, id="m8-n40-k128-pad-rows"),
]

# fp16 out rounding + fp32 accumulation noise across many k-loop tiles; same tier
# as the w4a4/fp8-mx suites (the A-side e4m3 operand domain adds its rounding).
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


# The W4A8 kernel's bit-splice expansion is exact e4m3(v x 2^-6) (e2m1 bias 1
# -> e4m3 bias 7); the constant folds losslessly into the B-side e8m0 exponent
# — the caller adds 6 to the weight scale bytes (one torch op) and the kernel
# consumes them as-is. Keep the random range low enough that +6 never passes
# the e8m0 NaN code 255.
SCALE_B_PLUS = 6


def _rand_e8m0(rows, k, generator):
    """Random E8M0 scale codes, shape (rows, k/32), CPU. 2**(byte-127) spans 2^-7..2^8."""
    with torch.device("cpu"):
        return torch.randint(120, 136, (rows, k // 32), generator=generator).to(torch.uint8)


def _e8m0_to_f64(scale_u8):
    """E8M0 byte -> 2**(byte-127), CPU."""
    with torch.device("cpu"):
        return torch.exp2(scale_u8.to(torch.float64) - 127.0)


def _to_npu_fp8(t_cpu):
    """fp8 CPU -> NPU via the uint8 view (1 B/elem, metadata-only hop)."""
    return t_cpu.view(torch.uint8).npu().view(torch.float8_e4m3fn)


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


def _npu_quant_matmul_or_skip(x_fp8, w_packed, sb, sa, out_dtype):
    """Official W4A8 oracle: torch_npu.npu_quant_matmul with the exact kwarg set
    vllm-ascend's AscendW4A8MXFPDynamicLinearMethod.apply() passes (w4a8_mxfp4.py):
    fp4 weight x2 dtype, e8m0 scale dtypes, per-token dynamic scale, group 32.
    Returns None (skip) when this torch_npu build lacks the signature."""
    import inspect

    try:
        sig = inspect.signature(torch_npu.npu_quant_matmul)
        names = set(sig.parameters)
    except (AttributeError, ValueError):
        pytest.skip("npu_quant_matmul unavailable on this torch_npu build")
    required = {"scale_dtype", "pertoken_scale", "pertoken_scale_dtype", "x2_dtype", "group_sizes"}
    if not required <= names:
        pytest.skip(f"npu_quant_matmul lacks the MX kwargs: {sorted(required - names)}")

    n, k = w_packed.shape[0], w_packed.shape[1] * 2
    with torch.device("cpu"):
        sb_t = sb.view(torch.uint8).reshape(n, k // 64, 2).transpose(-3, -2).contiguous().npu()
        sa_t = sa.view(torch.uint8).reshape(x_fp8.shape[0], k // 64, 2).contiguous().npu()
        w = w_packed.npu()
    return torch_npu.npu_quant_matmul(
        x_fp8,
        w,
        sb_t.view(torch_npu.float8_e8m0fnu),
        scale_dtype=torch_npu.float8_e8m0fnu,
        pertoken_scale=sa_t.view(torch_npu.float8_e8m0fnu),
        pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
        bias=None,
        output_dtype=out_dtype,
        x2_dtype=torch_npu.float4_e2m1fn_x2,
        group_sizes=[0, 0, 32],
    )


@pytest.fixture(scope="module", autouse=True)
def _require_a5():
    reason = fp8_mx_skip_reason()
    if reason is not None:
        pytest.skip(reason)


def _assert_close_fp16(actual, ref):
    """Shared assertion: fp16-domain tolerance with IEEE overflow band."""
    with torch.device("cpu"):
        actual = actual.to(torch.float64)
        # NaN outputs silently pass the comparisons below (NaN > allow is
        # False) — reject them explicitly.
        assert not torch.isnan(actual).any(), "kernel output contains NaN"
        finite = ref.abs() <= FP16_MAX
        err = (actual - ref).abs()
        allow = ATOL + RTOL * ref[finite].abs()
        frc = finite.nonzero(as_tuple=False)
        fbad = err[finite] > allow
        fcoords = frc[fbad][:12]
        detail = [(int(r), int(c), round(ref[r, c].item(), 2), round(actual[r, c].item(), 2)) for r, c in fcoords]
        assert not fbad.any(), f"finite mismatch {int(fbad.sum())} elems; (r,c,ref,out)={detail}"
        # IEEE round-to-nearest: (65504, 65520] saturates to 65504; beyond -> inf.
        band = (ref.abs() > FP16_MAX) & (ref.abs() <= FP16_MAX + 2**4)
        if band.any():
            ok = torch.isinf(actual[band]) | (actual[band].abs() == FP16_MAX)
            assert ok.all()
        far = ref.abs() > FP16_MAX + 2**4
        if far.any():
            assert torch.isinf(actual[far]).all()


@pytest.mark.parametrize("m,n,k", W4A8_CASES)
def test_matmul_mx_w4a8(runtime, m, n, k):
    g = torch.Generator().manual_seed(2029)
    # A side: real MXFP8 dynamic quant chain (the e8m0 codes + e4m3 values a
    # vllm-ascend forward would produce), quantized on CPU against fp64 source.
    with torch.device("cpu"):
        x_src = torch.randn(m, k, dtype=torch.float32) * 0.5
    xq_cpu, xs_cpu = mx_quant_cpu(x_src)
    # B side: random packed fp4x2 checkpoint bytes + random e8m0 scale codes.
    w_cpu = _rand_fp4_packed(n, k // 2, g)
    sb_cpu = _rand_e8m0(n, k, g)
    sb_kern = sb_cpu + SCALE_B_PLUS  # fold the x2^-6 expansion factor

    x = _to_npu_fp8(xq_cpu)
    w = w_cpu.npu()
    xs = xs_cpu.npu()
    sb = sb_kern.npu()
    torch.npu.synchronize()  # H2D rides the default stream; the kernel runs on rt.stream
    with torch.device("cpu"):
        z = torch.zeros(m, n, dtype=torch.float16)
    z = z.npu()

    ref = _cpu_ref(xq_cpu.to(torch.float64), _e8m0_to_f64(xs_cpu), _fp4_packed_to_f64(w_cpu), _e8m0_to_f64(sb_cpu))

    torch.npu.synchronize()
    matmul_mx(runtime, x, w, z, xs, sb)
    torch.npu.synchronize()

    _assert_close_fp16(z.cpu(), ref)


@pytest.mark.parametrize(
    "m,n,k",
    [(1, 256, 128), (8, 16128, 7168)],
    ids=["m1-n256-k128", "m8-n16128-k7168"],
)
def test_matmul_mx_w4a8_with_bias(runtime, m, n, k):
    g = torch.Generator().manual_seed(2030)
    with torch.device("cpu"):
        x_src = torch.randn(m, k, dtype=torch.float32) * 0.5
        bias_cpu = torch.randn(n, dtype=torch.float32)
    xq_cpu, xs_cpu = mx_quant_cpu(x_src)
    w_cpu = _rand_fp4_packed(n, k // 2, g)
    sb_cpu = _rand_e8m0(n, k, g)
    sb_kern = sb_cpu + SCALE_B_PLUS  # fold the x2^-6 expansion factor

    x = _to_npu_fp8(xq_cpu)
    w = w_cpu.npu()
    xs = xs_cpu.npu()
    sb = sb_kern.npu()
    bias = bias_cpu.npu()
    torch.npu.synchronize()
    with torch.device("cpu"):
        z = torch.zeros(m, n, dtype=torch.float16)
    z = z.npu()

    ref = _cpu_ref(
        xq_cpu.to(torch.float64),
        _e8m0_to_f64(xs_cpu),
        _fp4_packed_to_f64(w_cpu),
        _e8m0_to_f64(sb_cpu),
        bias_cpu,
    )

    torch.npu.synchronize()
    matmul_mx(runtime, x, w, z, xs, sb, bias=bias)
    torch.npu.synchronize()

    _assert_close_fp16(z.cpu(), ref)


@pytest.mark.parametrize(
    "m,n,k",
    [(1, 256, 128), (8, 16128, 7168)],
    ids=["m1-n256-k128", "m8-n16128-k7168"],
)
def test_matmul_mx_w4a8_official_oracle(runtime, m, n, k):
    """Cross-check against torch_npu.npu_quant_matmul — the exact operator
    vllm-ascend serves W4A8-MXFP linear layers with (skip when unavailable)."""
    g = torch.Generator().manual_seed(2031)
    with torch.device("cpu"):
        x_src = torch.randn(m, k, dtype=torch.float32) * 0.5
    xq_cpu, xs_cpu = mx_quant_cpu(x_src)
    w_cpu = _rand_fp4_packed(n, k // 2, g)
    sb_cpu = _rand_e8m0(n, k, g)
    sb_kern = sb_cpu + SCALE_B_PLUS  # fold the x2^-6 expansion factor

    x = _to_npu_fp8(xq_cpu)
    w = w_cpu.npu()
    xs = xs_cpu.npu()
    sb = sb_kern.npu()
    torch.npu.synchronize()
    with torch.device("cpu"):
        z = torch.zeros(m, n, dtype=torch.float16)
    z = z.npu()

    torch.npu.synchronize()
    matmul_mx(runtime, x, w, z, xs, sb)
    torch.npu.synchronize()
    oracle = _npu_quant_matmul_or_skip(x, w_cpu, sb_cpu, xs_cpu, torch.float16)
    torch.npu.synchronize()

    with torch.device("cpu"):
        actual = z.cpu().to(torch.float64)
        expect = oracle.cpu().to(torch.float64)
    # The oracle accumulates in fp32 like the kernel; both sit within the same
    # tolerance tier of the fp64 truth, so compare them at that tier.
    assert not torch.isnan(actual).any(), "kernel output contains NaN"
    err = (actual - expect).abs()
    allow = ATOL + RTOL * expect.abs()
    bad = err > allow
    assert not bad.any(), (
        f"oracle mismatch {int(bad.sum())} elems; worst err={err[bad].max().item() if bad.any() else 0}"
    )


def test_matmul_mx_w4a8_scale_shape_rejected(runtime):
    m, n, k = 8, 64, 128
    g = torch.Generator().manual_seed(2032)
    with torch.device("cpu"):
        x_src = torch.randn(m, k, dtype=torch.float32)
    xq_cpu, xs_cpu = mx_quant_cpu(x_src)
    x = _to_npu_fp8(xq_cpu)
    w = _rand_fp4_packed(n, k // 2, g).npu()
    xs = xs_cpu.npu()
    with torch.device("cpu"):
        sb = torch.randint(0, 255, (n, k // 16), dtype=torch.uint8)  # wrong group count
        z = torch.zeros(m, n, dtype=torch.float16)
    torch.npu.synchronize()

    with pytest.raises(RuntimeError, match="mx scale shape mismatch"):
        matmul_mx(runtime, x, w, z.npu(), xs, sb.npu())


def test_matmul_mx_w4a8_ragged_k_rejected(runtime):
    m, n, k = 8, 64, 96  # k % 64 != 0
    g = torch.Generator().manual_seed(2033)
    x = _to_npu_fp8(torch.randn(m, k, dtype=torch.float32).to(torch.float8_e4m3fn))
    w = _rand_fp4_packed(n, k // 2, g).npu()
    with torch.device("cpu"):
        xs = torch.randint(120, 136, (m, k // 32), dtype=torch.uint8)
        sb = torch.randint(120, 136, (n, k // 32), dtype=torch.uint8)
        z = torch.zeros(m, n, dtype=torch.float16)
    torch.npu.synchronize()

    with pytest.raises(RuntimeError, match="multiple of 64"):
        matmul_mx(runtime, x, w, z.npu(), xs.npu(), sb.npu())


if __name__ == "__main__":
    if os.getenv("XLITE_DIRECT_RUN", "1") == "1":
        raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
