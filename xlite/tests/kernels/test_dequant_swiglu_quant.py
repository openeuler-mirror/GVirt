#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
import pytest
import torch
import torch_npu  # noqa: F401

from tests.models.weight_utils import nd2nz_or_skip
from xlite import _C

XLITE_COVERAGE_KERNEL_PREFIXES = (
    "dequant_float16_t",
    "dequant_swiglu_quant_",
    "quant_dynamic_",
    "silu_and_mul_",
)


@pytest.mark.parametrize(
    "m,d,active,limit",
    [
        (1, 2048, 1, 10.0),
        (8, 2048, 8, 10.0),
        (128, 2048, 31, 10.0),
        (128, 2048, 41, 10.0),
        (128, 2048, 67, 10.0),
        (128, 2048, 128, 10.0),
        (513, 2048, 513, 10.0),
        (2049, 2048, 2049, 10.0),
        (107, 2080, 83, 2.0),
        (8, 2048, 0, 10.0),
        (71, 2048, 67, 0.0),
        (3, 8192, 2, 10.0),
        (2, 32, 2, 10.0),
    ],
)
def test_matches_serial_chain(runtime, m, d, active, limit):
    x = torch.randn(m, 2 * d, dtype=torch.float16) * 12
    if m > 1:
        x[0].zero_()
    row_scale = torch.rand(m, dtype=torch.float32) * 1.5
    valid_rows = torch.tensor([] if active == m else [active], dtype=torch.int32)
    bf16 = torch.empty_like(x, dtype=torch.bfloat16)
    h2 = torch.empty(m, d, dtype=torch.bfloat16)
    expected = torch.zeros(m, d, dtype=torch.int8)
    expected_scale = torch.zeros_like(row_scale)
    actual = torch.empty_like(expected)
    actual_scale = torch.empty_like(expected_scale)

    def baseline():
        _C.dequant(runtime, x[:active], row_scale[:active], bf16[:active], True)
        _C.silu_and_mul(runtime, bf16[:active], h2[:active], swiglu_limit=limit)
        _C.quant_dynamic(runtime, h2[:active], expected_scale[:active], expected[:active])

    def candidate():
        _C.dequant_swiglu_quant(runtime, x, row_scale, actual, actual_scale, valid_rows, limit)

    torch.npu.synchronize()
    if active:
        baseline()
        gate, up = (x[:active].float() * row_scale[:active, None]).bfloat16().float().chunk(2, dim=1)
        if limit > 0:
            gate = gate.clamp(max=limit)
            up = up.clamp(-limit, limit)
        ref = (torch.nn.functional.silu(gate) * up).bfloat16().float()
        ref_max = ref.abs().amax(dim=1)
        ref_scale = ref_max / 127
        inverse_scale = torch.where(ref_max > 0, 127 / ref_max, 0)
        ref_q = (ref * inverse_scale[:, None]).round().clamp(-127, 127)
        ref_recovered = ref_q * ref_scale[:, None]
    row_counts = (active, -1, 0, active) if valid_rows.numel() else (active,)
    for rows in row_counts:
        if valid_rows.numel():
            valid_rows.fill_(rows)
        rows = max(rows, 0)
        actual.fill_(-128)
        actual_scale.fill_(-1)
        # The binding launches on the Xlite runtime stream.
        torch.npu.synchronize()
        candidate()
        torch.testing.assert_close(actual[:rows], expected[:rows], atol=0, rtol=0)
        torch.testing.assert_close(actual_scale[:rows], expected_scale[:rows], atol=0, rtol=0)
        assert torch.all(actual[rows:] == -128).item()
        assert torch.all(actual_scale[rows:] == -1).item()
    if active:
        reconstructed = actual[:active].float() * actual_scale[:active, None]
        error = (reconstructed - ref_recovered).norm() / ref_recovered.norm().clamp_min(1e-12)
        assert error.item() < 1e-3


def test_rejects_nz(runtime):
    m, d = 32, 128
    x = torch.randn(m, 2 * d, dtype=torch.float16)
    nz_x = nd2nz_or_skip(x, "dequant_swiglu_quant input layout")
    if nz_x is None:
        pytest.skip("FRACTAL_NZ conversion is unavailable")
    in_scale = torch.ones(m, dtype=torch.float32)
    out = torch.full((m, d), -128, dtype=torch.int8)
    out_scale = torch.full_like(in_scale, -1)
    num = torch.empty(0, dtype=torch.int32)
    with pytest.raises((ValueError, RuntimeError), match="ND storage"):
        _C.dequant_swiglu_quant(runtime, nz_x, in_scale, out, out_scale, num)
    assert (out == -128).all().item()
    assert (out_scale == -1).all().item()


@pytest.mark.parametrize("index", range(5), ids=["in", "in_scale", "out", "out_scale", "num"])
def test_rejects_cpu_tensor(runtime, index):
    tensors = [
        torch.zeros((1, 64), dtype=torch.float16),
        torch.ones(1, dtype=torch.float32),
        torch.full((1, 32), -128, dtype=torch.int8),
        torch.full((1,), -1, dtype=torch.float32),
        torch.ones(1, dtype=torch.int32),
    ]
    tensors[index] = tensors[index].cpu()
    with pytest.raises(RuntimeError, match="dequant_swiglu_quant tensors must be on the runtime NPU"):
        _C.dequant_swiglu_quant(runtime, *tensors)
    assert (tensors[2] == -128).all().item()
    assert (tensors[3] == -1).all().item()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
