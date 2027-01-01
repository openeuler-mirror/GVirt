#!/usr/bin/python3
#
# Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""xlite rmsnorm (with optional bias) vs an fp32 torch_npu reference.

Covers whole-row normalization ([batch, hidden]) and the segmented layout
(norm_dim x cnt_per_token slices at in/out column offsets, applied in place).

Collected by the default pytest run; also directly executable:
``python tests/kernels/test_rmsnorm.py``.
"""

import sys

import pytest
import torch
import torch_npu  # noqa: F401

from xlite._C import rmsnorm, rmsnorm_with_bias

XLITE_COVERAGE_KERNEL_PREFIXES = ("norm_",)

DTYPES = [torch.float16, torch.bfloat16]
BATCH = 64
NORM_EPS = 1e-6

# Per-dtype comparison tolerances. The kernel computes RMSNorm (+ bias) fully in
# fp32 and rounds once, but its op order still differs from the reference (variance
# reduction, rsqrt vs div), flipping the final rounding on a few elements — always
# a single output ULP. A 1-ULP fp16 error is at most 2^-10 relative (rtol=1e-3
# absorbs it); a 1-ULP bf16 error reaches 2^-7 = 0.78%, so bf16 needs ULP-aware rtol.
ATOL_RTOL = {
    torch.float16: (1e-5, 1e-3),
    torch.bfloat16: (1e-5, 1e-2),
}


def stand_rmsnorm(x, weight, bias=None, eps=NORM_EPS):
    """fp32 reference honoring the kernel's single-rounding bias contract."""
    input_dtype = x.dtype
    x = x.to(torch.float32)
    variance = x.pow(2).mean(-1, keepdim=True)
    x = x * torch.rsqrt(variance + eps)
    x = weight.float() * x
    if bias is not None:
        # The kernel adds the bias in fp32 and casts to the input dtype once (single
        # rounding, see doc/developer_guide/kernels/norm.md); casting the norm result
        # before adding the bias would double-round and differ by 1 ULP on ~23% of
        # elements.
        x = x + bias.float()
    return x.to(input_dtype)


def run_xlite_rmsnorm(runtime, x, weight, bias, y, **tail):
    """Run the xlite RMSNorm binding, dispatching on the optional bias."""
    if bias is None:
        rmsnorm(runtime, x, weight, y, NORM_EPS, **tail)
    else:
        rmsnorm_with_bias(runtime, x, weight, bias, y, NORM_EPS, **tail)


@pytest.mark.parametrize("has_bias", [False, True], ids=lambda b: "bias" if b else "no_bias")
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d).removeprefix("torch."))
def test_rmsnorm(runtime, dtype, has_bias):
    hidden = 8192
    x = torch.randn(BATCH, hidden, dtype=dtype)
    weight = torch.randn(hidden, dtype=dtype)
    bias = torch.randn(hidden, dtype=dtype) if has_bias else None
    y = torch.empty(BATCH, hidden, dtype=dtype)

    standard = stand_rmsnorm(x, weight, bias)

    torch.npu.synchronize()
    run_xlite_rmsnorm(runtime, x, weight, bias, y)
    torch.npu.synchronize()

    atol, rtol = ATOL_RTOL[dtype]
    torch.testing.assert_close(standard, y, atol=atol, rtol=rtol)


@pytest.mark.parametrize("norm_dim", [1024, 2048], ids=lambda x: f"nd{x}")
@pytest.mark.parametrize("cnt", [2, 4], ids=lambda x: f"cnt{x}")
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda x: str(x).removeprefix("torch."))
def test_rmsnorm_multi_segment(runtime, dtype, norm_dim, cnt):
    # Contiguous norm_dim x cnt_per_token layout (the GDN per-head config). Wide
    # norm_dim scales the lane-0 Adds/Sqrt rep stride: DIV_ROUND_UP(norm_dim * 4,
    # 32) wraps the uint8 field at norm_dim >= 2041 and rows 1..cnt-1 reused row
    # 0's denominator (issue #76); nd1024 exercises the unwrapped repeat form.
    x = torch.randn(BATCH, norm_dim * cnt, dtype=dtype)
    weight = torch.randn(norm_dim, dtype=dtype)
    y = torch.empty(BATCH, norm_dim * cnt, dtype=dtype)

    standard = stand_rmsnorm(x.reshape(-1, norm_dim), weight).reshape(BATCH, norm_dim * cnt)

    torch.npu.synchronize()
    run_xlite_rmsnorm(runtime, x, weight, None, y, norm_dim=norm_dim, cnt_per_token=cnt)
    torch.npu.synchronize()

    atol, rtol = ATOL_RTOL[dtype]
    torch.testing.assert_close(standard, y, atol=atol, rtol=rtol)


def test_rmsnorm_host_guard(runtime):
    # Unsupported row shapes must fail fast on the host (issue #76): the membase
    # repeat envelope is 64 fp32 lanes while the calc buffer pads to 32B only, so
    # rows with norm_dim % 64 != 0 overflow calc1 into the weight slots silently.
    x = torch.randn(BATCH, 8 * 4, dtype=torch.float16)
    weight = torch.randn(8, dtype=torch.float16)
    y = torch.empty_like(x)
    with pytest.raises((RuntimeError, ValueError), match="unsupported norm_dim"):
        run_xlite_rmsnorm(runtime, x, weight, None, y, norm_dim=96, cnt_per_token=2)
    with pytest.raises((RuntimeError, ValueError), match="unsupported norm_dim"):
        run_xlite_rmsnorm(runtime, x, weight, None, y, norm_dim=100, cnt_per_token=4)
    with pytest.raises((RuntimeError, ValueError), match="unsupported norm_dim"):
        run_xlite_rmsnorm(runtime, x, weight, None, y, norm_dim=32, cnt_per_token=4)
    # nd=64 is the smallest legal row: must run and match the reference.
    x64 = torch.randn(BATCH, 64, dtype=torch.float16)
    w64 = torch.randn(64, dtype=torch.float16)
    y64 = torch.empty_like(x64)
    run_xlite_rmsnorm(runtime, x64, w64, None, y64, norm_dim=64, cnt_per_token=1)
    torch.npu.synchronize()
    torch.testing.assert_close(
        stand_rmsnorm(x64, w64), y64, atol=ATOL_RTOL[torch.float16][0], rtol=ATOL_RTOL[torch.float16][1]
    )


# Strided-case geometry for test_rmsnorm_strided; module scope because the
# parametrize below evaluates at collection time.
SEG_DIM = 128
SEG_CNT = 8


@pytest.mark.parametrize(
    "cnt,offset",
    [
        pytest.param(SEG_CNT, 0, id=f"cnt{SEG_CNT}-at0"),
        pytest.param(1, SEG_CNT * SEG_DIM, id=f"cnt1-at{SEG_CNT * SEG_DIM}"),
    ],
)
@pytest.mark.parametrize("has_bias", [False, True], ids=lambda b: "bias" if b else "no_bias")
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d).removeprefix("torch."))
def test_rmsnorm_strided(runtime, dtype, has_bias, cnt, offset):
    # Row of SEG_CNT + 2 segments: cnt of them (SEG_DIM wide) are normalized
    # in place at the column offset; every other column — including the
    # trailing segment — must stay bit-exact.
    x = torch.randn(BATCH, SEG_DIM * (SEG_CNT + 2), dtype=dtype)
    weight = torch.randn(SEG_DIM, dtype=dtype)
    bias = torch.randn(SEG_DIM, dtype=dtype) if has_bias else None
    y = x.clone()

    span = cnt * SEG_DIM
    chunk = x[:, offset : offset + span].reshape(-1, SEG_DIM)
    standard = stand_rmsnorm(chunk, weight, bias).reshape(-1, span)

    torch.npu.synchronize()
    run_xlite_rmsnorm(
        runtime,
        x,
        weight,
        bias,
        y,
        norm_dim=SEG_DIM,
        cnt_per_token=cnt,
        in_start_offset=offset,
        out_start_offset=offset,
    )
    torch.npu.synchronize()

    atol, rtol = ATOL_RTOL[dtype]
    torch.testing.assert_close(standard, y[:, offset : offset + span], atol=atol, rtol=rtol)
    torch.testing.assert_close(x[:, :offset], y[:, :offset], atol=0, rtol=0)
    torch.testing.assert_close(x[:, offset + span :], y[:, offset + span :], atol=0, rtol=0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
