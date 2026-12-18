#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""quant_q_c8 query quantization and fused scaled-weights tests.

Collected by the default pytest run; also directly executable:
``python tests/kernels/test_quant_q_c8.py``.
"""

import math

import pytest
import torch
import torch_npu  # noqa: F401

from xlite._C import quant_q_c8

XLITE_COVERAGE_KERNEL_PREFIXES = ("quant_q_c8_",)

QUANT_MAX = 127
Q8_FILL = -101
SW_FILL = -17
SEED = 9128

# Row dims exercise calcRepeat/quantRepeat combinations (64: 1x1, 128: 2x1,
# 192: 3x2); row counts cross the 32-block launch stride.
DIMS = [64, 128, 192]
TOKEN_COUNTS = [0, 1, 17, 129, 257]
# 1/sqrt(128) is the V4 rotate_activation factor; 1.0 is pure quantization.
ROTATE_SCALES = [
    pytest.param(1.0, id="no-rotate"),
    pytest.param(1.0 / math.sqrt(128.0), id="rotate"),
]


def make_random_inputs(tokens, dim):
    generator = torch.Generator().manual_seed(SEED)
    rows = torch.randn(tokens, dim, generator=generator, device="cpu").bfloat16()
    head_weight = torch.randn(tokens, generator=generator, device="cpu").bfloat16()
    return rows, head_weight


def make_edge_inputs():
    rows, head_weight = make_random_inputs(17, 128)
    rows[3] = 0
    rows[5] = 4
    rows[7, 0] = 1024
    head_weight[2] = 0
    head_weight[4] = -8.5
    head_weight[9] = 100
    return rows, head_weight


def check_values(q8, scaled_weights, rows, head_weight, rotate_scale, name):
    # Quantization uses the FP32 absmax of the un-rotated row; the rotate factor is
    # folded into scaled_weights only. Match the kernel's fp32 op order (c/127 rounded
    # once, then two fp32 multiplies) so the fp16 fused weights compare exactly.
    rows_f = rows.float()
    amax = rows_f.abs().amax(-1)
    c = torch.tensor(rotate_scale, dtype=torch.float32, device="cpu")
    scale = amax * (c / torch.tensor(float(QUANT_MAX), dtype=torch.float32, device="cpu"))
    expected_sw = (head_weight.float() * scale).half()
    torch.testing.assert_close(scaled_weights, expected_sw, rtol=0, atol=0)

    quant_scale = amax * (1.0 / QUANT_MAX)
    normalized = rows_f * torch.where(quant_scale == 0, 0, quant_scale.reciprocal())[:, None]
    expected_q8 = normalized.round().to(torch.int8)
    torch.testing.assert_close(q8, expected_q8, atol=1, rtol=1 / 128)
    assert bool(((q8 >= -QUANT_MAX) & (q8 <= QUANT_MAX)).all()), name


def run_test(runtime, name, rows, head_weight, rotate_scale, out_offset=0):
    tokens, dim = rows.shape
    q8_base = torch.full((tokens * dim + 2 * out_offset,), Q8_FILL, dtype=torch.int8)
    sw_base = torch.full((tokens + 2 * out_offset,), SW_FILL, dtype=torch.float16)
    q8 = q8_base[out_offset : out_offset + tokens * dim].view(tokens, dim)
    scaled_weights = sw_base[out_offset : out_offset + tokens]

    device_rows = rows.to("npu")
    device_hw = head_weight.to("npu")
    torch.npu.synchronize()
    quant_q_c8(runtime, device_rows, device_hw, q8, scaled_weights, rotate_scale)
    torch.npu.synchronize()

    assert torch.equal(device_rows.cpu(), rows), (name, "input mutated")
    assert torch.equal(device_hw.cpu(), head_weight), (name, "head_weight mutated")

    q8_base, sw_base = q8_base.cpu(), sw_base.cpu()
    q8 = q8_base[out_offset : out_offset + tokens * dim].view(tokens, dim)
    scaled_weights = sw_base[out_offset : out_offset + tokens]
    if tokens:
        check_values(q8, scaled_weights, rows, head_weight, rotate_scale, name)
    if out_offset:
        assert bool((q8_base[[0, -1]] == Q8_FILL).all()), (name, "q8 guard")
        assert bool((sw_base[[0, -1]] == SW_FILL).all()), (name, "sw guard")


@pytest.mark.parametrize("rotate_scale", ROTATE_SCALES)
@pytest.mark.parametrize("tokens", TOKEN_COUNTS, ids=lambda t: f"rows{t}")
@pytest.mark.parametrize("dim", DIMS, ids=lambda d: f"dim{d}")
def test_quant_q_c8(runtime, dim, tokens, rotate_scale):
    rows, head_weight = make_random_inputs(tokens, dim)
    run_test(runtime, f"random-dim{dim}-{tokens}", rows, head_weight, rotate_scale)


@pytest.mark.parametrize("rotate_scale", ROTATE_SCALES)
def test_quant_q_c8_edge_rows(runtime, rotate_scale):
    # Zero/constant/outlier rows and zero/negative/large head weights.
    rows, head_weight = make_edge_inputs()
    run_test(runtime, "edge-rows", rows, head_weight, rotate_scale)


def test_quant_q_c8_offset_views(runtime):
    # Guard both ends of the output views: the 2-byte fused-weight store takes
    # the b16 path, while q8 rows stay 32B-aligned (dim is a multiple of 64).
    rows, head_weight = make_edge_inputs()
    run_test(runtime, "offset-views", rows, head_weight, 1.0 / math.sqrt(128.0), out_offset=1)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
