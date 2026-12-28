#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""Fused quant + matmul + dequant vs the serial three-kernel chain.

Collected by the default pytest run; also directly executable:
``python tests/kernels/test_fused_quant_matmul_dequant.py``.
"""

import sys

import pytest
import torch
import torch_npu  # noqa: F401

from tests.models.weight_utils import nd2nz_or_skip
from xlite._C import dequant, fused_quant_matmul_dequant, matmul_dequant, quant, quant_dynamic

XLITE_COVERAGE_KERNEL_PREFIXES = (
    "dequant_",
    "fused_quant_matmul_dequant_",
    "matmul_",
    "quant_dynamic_",
    "quant_static_",
)

# (m, n, k, weight_nz, transpose, dyn_quant)
TEST_SIZES = [
    [1, 256, 1024, False, False, True],
    [1, 256, 1024, False, False, False],
    [17, 768, 1024, False, False, True],
    [17, 768, 1024, False, False, False],
    [17, 768, 1024, True, False, True],
    [17, 768, 1024, False, True, False],
    [103, 1024, 2048, False, False, True],
    [103, 1024, 2048, False, False, False],
    [512, 1024, 1024, False, False, True],
    [512, 1024, 1024, True, True, False],
    # ragged k via the dyn engine's per-row 1D DMA branch (the static
    # stage rejects it on the host); odd k across the K_TILE boundary
    [64, 256, 8192, False, False, False],
    # AIC-ahead-of-AIV race: mLoop=1 with a large nLoop lets one AIC run all n-tiles and
    # retire while its AIVs are still in their last dequant tiles (AIC early-exit: no
    # completion receipt, AIVs must only read C2V-flagged, landed GM data)
    [128, 6144, 768, False, False, True],
    [128, 3072, 768, False, False, True],
    # mLoop=2 boundary: partial tail m-tile through the grid-stride matmul
    # and the lockstep dequant (m > m0 for the first time)
    [200, 256, 1024, False, False, False],
]

# Long-sequence prefill shapes exercise mLoop >> aicNum (multiple midx-first rounds per
# AIC/AIV pair, many cross-core flag-pairing rounds). Capped at m=32768: this host's HBM
# is mostly occupied (bf16 x + fp16 serial tmp + bf16 out x2 + int8 workspaces ≈ 1.3 GB).
LONG_SEQ_SIZES = [
    [2048, 4096, 4096, False, False, True],
    [2048, 4096, 4096, False, False, False],
    [8192, 4096, 4096, False, False, True],
    [4096, 4096, 4096, True, False, False],
    [4096, 4096, 4096, False, True, True],
    [4096, 7168, 7168, False, False, False],
    [32768, 4096, 4096, False, False, True],
    # odd long m: many mLoop rounds plus a partial tail tile (the other long shapes are
    # 128-multiples, so the tail tile never meets multi-round flag pairing)
    [2057, 1024, 2048, False, False, True],
]

# Optional-feature cross: absent bias / absent fixpipe deq_scale / num row-shrink. k=256
# keeps the no-deq_scale fp16 intermediate finite (|acc| <= 127*2*256 < fp16 max; the int32
# accumulator lands in fp16 unscaled when deq_scale is absent). num shrinks only the
# dequant stage: only rows [0, min(num, m)) are dequantized in place and comparable.
# (m, n, k, weight_nz, transpose, dyn_quant, has_bias, has_deq_scale, num)
OPT_SIZES = [
    [64, 512, 256, False, False, True, True, False, None],
    [64, 512, 256, False, False, False, False, False, None],
    [64, 512, 256, False, False, False, False, True, None],
    [64, 512, 256, False, False, True, False, True, None],
    # num token-count shrink: 300 < m (partial), 1000 > m (clamped to m),
    # 0 (dequant writes nothing; only launch/flag balance is exercised)
    [512, 1024, 2048, False, False, True, True, True, 300],
    [512, 1024, 2048, False, False, True, True, True, 1000],
    [512, 1024, 2048, False, False, True, True, True, 0],
    # small n: nActual < n0 boundary inside the fused matmul/dequant tiles
    [64, 64, 1024, False, False, True, True, True, None],
    # L1-residency regression: m and n above the tile size engage cross-tile residency on
    # one core; k=256 (kLoop=2 <= 4) keeps one B load per tile. deqScale staging through
    # L1 aliases the head of l1bBuf[0] and must invalidate buf0's resident B.
    [640, 512, 256, False, False, True, True, True, None],
    [2048, 1024, 256, False, False, True, True, True, None],
]


def case_id(case):
    m, n, k, weight_nz, transpose, dyn_quant = case[:6]
    name = f"m{m}-n{n}-k{k}-nz{int(weight_nz)}-T{int(transpose)}-dyn{int(dyn_quant)}"
    if len(case) > 6:
        has_bias, has_deq_scale, num = case[6:]
        name += f"-b{int(has_bias)}-dq{int(has_deq_scale)}-num{num}"
    return name


def params(sizes):
    return [pytest.param(*case, id=case_id(case)) for case in sizes]


def run_case(runtime, m, n, k, weight_nz, transpose, dyn_quant, has_bias=True, has_deq_scale=True, num=None):
    x = torch.randn(m, k, dtype=torch.bfloat16) * 2.0
    # without fixpipe deq_scale the int32 accumulator lands in fp16 unscaled;
    # narrow the weight so |acc| <= 127 * 2 * k stays finite (see OPT_SIZES)
    w_hi = 8 if has_deq_scale else 2
    weight_ref = torch.randint(-w_hi, w_hi, (n, k), dtype=torch.int8)
    if transpose:
        y_in = weight_ref.t().contiguous()
    else:
        y_in = weight_ref
    if weight_nz:
        y_in = nd2nz_or_skip(y_in, f"[{m}, {k}] x [{k}, {n}] weight_nz:{weight_nz} transpose:{transpose}")
        if y_in is None:
            pytest.skip("FRACTAL_NZ weight cast unavailable")

    if has_bias:
        bias = torch.randint(-64, 64, (n,), dtype=torch.int32)
    else:
        # the standalone matmul_dequant binding takes bias positionally; an
        # empty tensor carries a null ptr = "no bias" for the serial golden
        bias = torch.empty(0, dtype=torch.int32)
    if has_deq_scale:
        # deqscale must be bf16-representable to be losslessly consumed by fixpipe
        deq_scale = torch.rand(n, dtype=torch.float32) * 0.015 + 0.001
        deq_scale = deq_scale.to(torch.bfloat16).to(torch.float32)
        # fixpipe layout: uint64 slot holding fp32 in the low 32 bits
        scale = torch.zeros(n * 2, dtype=torch.float32)
        scale[0::2] = deq_scale
    else:
        scale = torch.empty(0, dtype=torch.float32)

    if not dyn_quant:
        quant_scale_rec = torch.rand(k, dtype=torch.bfloat16) * 0.05 + 0.01
        quant_offset = torch.randn(k, dtype=torch.bfloat16) * 0.5

    # reference: serial three-kernel chain quant -> matmul_dequant -> dequant
    serial_xq = torch.empty(m, k, dtype=torch.int8)
    serial_tmp = torch.empty(m, n, dtype=torch.float16)
    standard = torch.empty(m, n, dtype=torch.bfloat16)
    fused_out = torch.empty(m, n, dtype=torch.bfloat16)
    x_quant = torch.empty(m, k, dtype=torch.int8)
    if dyn_quant:
        out_scale = torch.empty(m, dtype=torch.float32)
        serial_scale = torch.empty(m, dtype=torch.float32)
    else:
        # the standalone dequant binding still needs a (possibly empty) scale
        serial_scale = torch.empty(0, dtype=torch.float32)

    torch.npu.synchronize()
    if dyn_quant:
        quant_dynamic(runtime, x, serial_scale, serial_xq)
    else:
        quant(runtime, x, quant_scale_rec, quant_offset, serial_xq)
    matmul_dequant(runtime, serial_xq, y_in, bias, scale, serial_tmp, weight_nz=weight_nz, transpose=transpose)
    del serial_xq  # consumed by matmul_dequant; frees [m, k] int8 before the fused launch
    dequant(runtime, serial_tmp, serial_scale, standard, dyn_quant)
    del serial_tmp  # consumed by dequant; frees the [m, n] fp16 scratch
    torch.npu.synchronize()

    # optional args are passed only when the feature is present; absent ones
    # default to None on the binding side
    fused_opt = {}
    if dyn_quant:
        fused_opt["out_scale"] = out_scale
    else:
        fused_opt["quant_scale_rec"] = quant_scale_rec
        fused_opt["quant_offset"] = quant_offset
    if has_bias:
        fused_opt["bias"] = bias
    if has_deq_scale:
        fused_opt["deq_scale"] = scale
    if num is not None:
        fused_opt["num"] = torch.tensor([num], dtype=torch.int32)
    fused_quant_matmul_dequant(
        runtime,
        x,
        weight=y_in,
        out=fused_out,
        x_quant=x_quant,
        dyn_quant=dyn_quant,
        weight_nz=weight_nz,
        transpose=transpose,
        **fused_opt,
    )
    torch.npu.synchronize()

    # num shrinks only the dequant stage (rows [0, min(num, m)) written); num == 0 skips
    # the comparison — the case only guards launch / cross-core flag balance on an empty range
    rows = m if num is None else min(num, m)
    if rows == 0:
        return
    torch.testing.assert_close(standard[:rows].to("cpu"), fused_out[:rows].to("cpu"), atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("m,n,k,weight_nz,transpose,dyn_quant", params(TEST_SIZES))
def test_fused_quant_matmul_dequant(runtime, m, n, k, weight_nz, transpose, dyn_quant):
    run_case(runtime, m, n, k, weight_nz, transpose, dyn_quant)


@pytest.mark.parametrize("m,n,k,weight_nz,transpose,dyn_quant", params(LONG_SEQ_SIZES))
def test_fused_quant_matmul_dequant_long_seq(runtime, m, n, k, weight_nz, transpose, dyn_quant):
    run_case(runtime, m, n, k, weight_nz, transpose, dyn_quant)


@pytest.mark.parametrize("m,n,k,weight_nz,transpose,dyn_quant,has_bias,has_deq_scale,num", params(OPT_SIZES))
def test_fused_quant_matmul_dequant_options(
    runtime, m, n, k, weight_nz, transpose, dyn_quant, has_bias, has_deq_scale, num
):
    run_case(runtime, m, n, k, weight_nz, transpose, dyn_quant, has_bias, has_deq_scale, num)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
