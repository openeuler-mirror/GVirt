#!/usr/bin/env python3
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
"""Native VK decode: grouped heads, recurrent updates, nulls, offsets and guards.

Collected by pytest; also directly executable:
``python tests/kernels/test_recurrent_gated_delta_rule_paged.py``.
"""

import math
import sys

import pytest
import torch
import torch_npu  # noqa: F401

from xlite._C import recurrent_gated_delta_rule_paged

XLITE_COVERAGE_KERNEL_PREFIXES = ("recurrent_gated_delta_rule_paged_",)


def _dtype_id(dtype):
    return str(dtype).removeprefix("torch.")


DTYPE_PAIRS = [
    pytest.param(dtype, state_dtype, id=f"{_dtype_id(dtype)}-{_dtype_id(state_dtype)}")
    for dtype in (torch.bfloat16, torch.float16, torch.float32)
    for state_dtype in dict.fromkeys((dtype, torch.float32))
]
MODES = ["legacy", "none", "align"]
CASES = [
    pytest.param(batch, kh, vh, kd, vd, id=f"b{batch}-h{kh}/{vh}-k{kd}v{vd}")
    for batch, kh, vh, kd, vd in [(3, 2, 6, kd, 64 if kd % 32 else 128) for kd in range(16, 129, 16)]
    + [(1, 16, 48, 128, 128), (4, 16, 48, 128, 128), (16, 16, 48, 128, 128)]
]


def check_case(runtime, dtype, state_dtype, batch, kh, vh, kd, vd, mode="legacy"):
    pages, offset = batch + 4, 32
    logical = vh * vd * kd
    stride = logical + 128
    raw = (torch.randn(offset + pages * stride + 32, device="cpu") * 0.05).to("npu", state_dtype)
    state = raw.as_strided((pages, vh, vd, kd), (stride, vd * kd, kd, 1), offset)
    reference = raw.cpu()
    ref_state = reference.as_strided(state.shape, state.stride(), offset)
    before = reference.clone()
    tolerance = {
        torch.bfloat16: (0.025, 6e-4),
        torch.float16: (0.004, 1e-4),
        torch.float32: (1e-4, 2e-6),
    }[dtype]
    state_tolerance = {
        torch.bfloat16: (0.025, 1e-3),
        torch.float16: (0.004, 2e-4),
        torch.float32: (1e-4, 2e-6),
    }[state_dtype]
    for step in range(3):
        order = list(range(2, batch + 2))
        if step % 2:
            order.reverse()
        if batch >= 3:
            order[-1] = 0 if step % 2 == 0 else -1
        indices = torch.tensor(order, dtype=torch.int32, device="npu")
        metadata = {}
        if mode != "legacy":
            cached = torch.tensor(([63, 64, 128] * batch)[:batch], dtype=torch.int32, device="cpu")
            if batch >= 3:
                cached[-1] = 0
            columns = cached // 64 if mode == "align" else torch.zeros_like(cached)
            table = torch.full((batch, 3), pages - 1, dtype=torch.int32, device="cpu")
            table[torch.arange(batch, device="cpu"), columns.long()] = torch.tensor(
                order, dtype=torch.int32, device="cpu"
            )
            if batch >= 3:
                # Padding must ignore a stale positive page in the raw table.
                table[-1, 0] = pages - 1
            storage = torch.full((32 + batch * 7 + 32,), -1, dtype=torch.int32, device="npu")
            indices = storage.as_strided((batch, 3), (7, 1), 32)
            indices.copy_(table)
            metadata = {
                "cached_lens": cached.to("npu"),
                "state_block_size": 64,
                "aligned": mode == "align",
            }
        q_cpu = torch.nn.functional.normalize(torch.randn(batch, kh, kd, device="cpu"), dim=-1).to(dtype)
        k_cpu = torch.nn.functional.normalize(torch.randn(batch, kh, kd, device="cpu"), dim=-1).to(dtype)
        v_cpu = (torch.randn(batch, vh, vd, device="cpu") * 0.1).to(dtype)
        beta_cpu = torch.rand(batch, vh, device="cpu").to(dtype)
        g_cpu = (-torch.rand(batch, vh, device="cpu")).to(dtype)
        q = q_cpu.flatten(1).to("npu")
        k = k_cpu.flatten(1).to("npu")
        v = v_cpu.flatten(1).to("npu")
        beta, g = beta_cpu.to("npu"), g_cpu.to("npu")
        out = torch.full_like(v, float("nan"))
        expected = torch.zeros_like(v_cpu)
        g_exp = g_cpu.float().exp()
        k_rep = k_cpu.float().repeat_interleave(vh // kh, dim=1)
        q_rep = q_cpu.float().repeat_interleave(vh // kh, dim=1) / math.sqrt(kd)
        for b, page in enumerate(order):
            if page <= 0:
                continue
            old = ref_state[page].float() * g_exp[b][:, None, None]
            kk = k_rep[b]
            qq = q_rep[b]
            delta = (v_cpu[b].float() - (old * kk[:, None, :]).sum(-1)) * beta_cpu[b].float()[:, None]
            updated = old + delta[:, :, None] * kk[:, None, :]
            expected[b] = (updated * qq[:, None, :]).sum(-1).to(dtype)
            ref_state[page].copy_(updated.to(state_dtype))
        torch.npu.synchronize()
        recurrent_gated_delta_rule_paged(runtime, q, k, v, beta, g, state, out, indices, kh, vh, kd, vd, **metadata)
        actual = raw.cpu()
        torch.testing.assert_close(out.cpu(), expected.flatten(1), rtol=tolerance[0], atol=tolerance[1])
        torch.testing.assert_close(actual, reference, rtol=state_tolerance[0], atol=state_tolerance[1])
        modified = torch.zeros_like(before, dtype=torch.bool)
        for page in order:
            if page > 0:
                modified[offset + page * stride : offset + page * stride + logical] = True
        assert torch.equal(actual[~modified], before[~modified]), "unselected page/padding/guard changed"
        for b, page in enumerate(order):
            if page <= 0:
                assert torch.count_nonzero(out[b]).item() == 0, "null output must be exactly zero"
        before = actual


_DESCRIPTOR_REJECTIONS = [
    pytest.param(9, lambda args: 4, id="kh4"),
    pytest.param(11, lambda args: 120, id="kd120"),
    pytest.param(12, lambda args: 32, id="vd32"),
    pytest.param(8, lambda args: args[8].long(), id="indices-long"),
    pytest.param(6, lambda args: args[6].transpose(-1, -2), id="state-transposed"),
    pytest.param(6, lambda args: args[6].float().to(torch.float16), id="state-fp16"),
    pytest.param(1, lambda args: args[1][:, ::2], id="q-strided"),
    pytest.param(7, lambda args: args[7][:, ::2], id="out-strided"),
]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("dtype,state_dtype", DTYPE_PAIRS)
@pytest.mark.parametrize("batch,kh,vh,kd,vd", CASES)
def test_recurrent_gated_delta_rule_paged(runtime, dtype, state_dtype, batch, kh, vh, kd, vd, mode):
    check_case(runtime, dtype, state_dtype, batch, kh, vh, kd, vd, mode=mode)


@pytest.mark.parametrize("index,bad_value", _DESCRIPTOR_REJECTIONS)
def test_descriptor_rejections(runtime, index, bad_value):
    q = torch.zeros(2, 2 * 128, dtype=torch.bfloat16)
    v = torch.zeros(2, 6 * 128, dtype=torch.bfloat16)
    beta = torch.zeros(2, 6, dtype=torch.bfloat16)
    state = torch.zeros(4, 6, 128, 128, dtype=torch.bfloat16)
    indices = torch.tensor([1, 2], dtype=torch.int32)
    args = [runtime, q, q, v, beta, beta, state, v.clone(), indices, 2, 6, 128, 128]
    args[index] = bad_value(args)
    with pytest.raises((RuntimeError, ValueError)):
        recurrent_gated_delta_rule_paged(*args)


@pytest.mark.parametrize("name", ["cached_lens", "state_indices"], ids=["cpu_cached_lens", "cpu_state_indices"])
def test_raw_metadata_device_rejections(runtime, name):
    q = torch.zeros(2, 2 * 128, dtype=torch.bfloat16)
    v = torch.zeros(2, 6 * 128, dtype=torch.bfloat16)
    beta = torch.zeros(2, 6, dtype=torch.bfloat16)
    state = torch.zeros(4, 6, 128, 128, dtype=torch.bfloat16)
    indices = torch.tensor([1, 2], dtype=torch.int32)
    args = [runtime, q, q, v, beta, beta, state, v.clone(), indices, 2, 6, 128, 128]
    table = indices[:, None]
    cached = torch.tensor([63, 64], dtype=torch.int32)
    raw_args = args.copy()
    raw_args[8] = table
    metadata = {"cached_lens": cached, "state_block_size": 64, "aligned": True}
    if name == "cached_lens":
        metadata[name] = cached.cpu()
    else:
        raw_args[8] = table.cpu()
    before = state.clone()
    with pytest.raises(RuntimeError) as error:
        recurrent_gated_delta_rule_paged(*raw_args, **metadata)
    assert "runtime NPU" in str(error.value), str(error.value)
    assert torch.equal(state, before), "rejected call changed state"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
