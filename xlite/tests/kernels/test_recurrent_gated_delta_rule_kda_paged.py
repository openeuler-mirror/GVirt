#!/usr/bin/env python3
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
"""GLM-5.3-Flash KDA paged recurrent: in-kernel sigmoid gate/beta, per-k decay,
q/k L2-norm, native [P, Hv, V, K] pages, nulls and guards.

Collected by pytest; also directly executable:
``python tests/kernels/test_recurrent_gated_delta_rule_kda_paged.py``.
"""

import math
import sys

import pytest
import torch
import torch_npu  # noqa: F401

from xlite._C import recurrent_gated_delta_rule_kda_paged, recurrent_gated_delta_rule_kda_prefill_paged

XLITE_COVERAGE_KERNEL_PREFIXES = (
    "recurrent_gated_delta_rule_kda_paged_",
    "recurrent_gated_delta_rule_kda_prefill_paged_",
)

NORM_EPS = 1e-6


def _dtype_id(dtype):
    return str(dtype).removeprefix("torch.")


DTYPE_PAIRS = [
    pytest.param(dtype, state_dtype, id=f"{_dtype_id(dtype)}-{_dtype_id(state_dtype)}")
    for dtype in (torch.bfloat16, torch.float16, torch.float32)
    for state_dtype in dict.fromkeys((dtype, torch.float32))
]
# GLM-5.3-Flash KDA: kh == vh (same head count), kd == vd == head_dim.
# Grouped vHeads > kHeads: kernel maps kh = h / (vHeads / kHeads).
CASES = [
    pytest.param(batch, kh, vh, kd, vd, id=f"b{batch}-h{kh}/{vh}-k{kd}v{vd}")
    for batch, kh, vh, kd, vd in [(3, 2, 2, kd, 64 if kd % 32 else 128) for kd in range(16, 129, 16)]
    + [(1, 16, 16, 128, 128), (4, 16, 16, 128, 128)]
    + [(3, 2, 4, 64, 64), (2, 4, 8, 64, 128)]
]
# The 1/sqrt(128) entries deliberately override the scale with a value that
# differs from 1/sqrt(kd) of the geometry under test (decode sweeps kd down to
# 16, prefill uses kd=64), proving the kernel honors the caller-passed scale.
DECODE_BOUNDS = [
    pytest.param(-5.0, 1.0, id="lb-5-scale1"),
    pytest.param(0.5, 1.0 / math.sqrt(128), id="lb0.5-scale-inv-sqrt128"),
]
PREFILL_BOUNDS = [
    pytest.param(-5.0, 1.0 / math.sqrt(64), id="lb-5-scale-inv-sqrt64"),
    pytest.param(0.5, 1.0 / math.sqrt(128), id="lb0.5-scale-inv-sqrt128"),
]
# The lb=0.5 special cases below sweep the kd=64 default scale and the
# overridden one.
PREFILL_SCALES = [
    pytest.param(1.0 / math.sqrt(64), id="scale-inv-sqrt64"),
    pytest.param(1.0 / math.sqrt(128), id="scale-inv-sqrt128"),
]


def l2norm(x):
    # fla l2norm: x * rsqrt(sum(x^2) + eps) along the last dim, fp32.
    return x.float() * torch.rsqrt((x.float() ** 2).sum(-1, keepdim=True) + NORM_EPS)


def torch_ref_refactored(
    b, page, ref_state, kh, vh, kd, vd, k_b, q_b, v_b, beta_b, g1_b, a_log_cpu, dt_bias_cpu, lower_bound, scale, dtype
):
    # In-kernel fp32 math: beta = sigmoid(b); per-k decay (per head h a [kd] row):
    #   g = lowerBound * sigmoid(exp(aLog[h]) * (g1[h] + dtBias[h])); state[h,k,:] *= exp(g)
    # beta_b: [vh] raw; g1_b: [kh, kd] raw gate row group. Kernel reads bf16/fp16-
    # rounded activations from GM; mirror that rounding.
    old = ref_state[page].float()  # [vh, vd, kd]
    decay = lower_bound * torch.sigmoid(
        a_log_cpu.float().exp()[:, None] * (g1_b.to(dtype).float() + dt_bias_cpu.float())
    )  # [kh, kd]
    old = old * decay.exp().repeat_interleave(vh // kh, dim=0)[:, None, :]
    beta = torch.sigmoid(beta_b.to(dtype).float())[:, None]  # [vh, 1]
    kk = l2norm(k_b.to(dtype).float()).repeat_interleave(vh // kh, dim=0)  # [vh, kd]
    qq = (l2norm(q_b.to(dtype).float()) * scale).repeat_interleave(vh // kh, dim=0)
    delta = (v_b.to(dtype).float() - (old * kk[:, None, :]).sum(-1)) * beta
    updated = old + delta[:, :, None] * kk[:, None, :]
    return (updated * qq[:, None, :]).sum(-1), updated


def check_case(runtime, dtype, state_dtype, batch, kh, vh, kd, vd, lower_bound, scale):
    pages, offset = batch + 4, 32
    logical = vh * vd * kd
    stride = logical + 128
    raw = (torch.randn(offset + pages * stride + 32, device="cpu") * 0.05).to("npu", state_dtype)
    state = raw.as_strided((pages, vh, vd, kd), (stride, vd * kd, kd, 1), offset)
    reference = raw.cpu().clone()
    ref_state = reference.as_strided(state.shape, state.stride(), offset)
    tolerance = {
        torch.bfloat16: (0.03, 8e-4),
        torch.float16: (0.006, 2e-4),
        torch.float32: (1e-4, 2e-6),
    }[dtype]
    state_tolerance = {
        torch.bfloat16: (0.03, 2e-3),
        torch.float16: (0.006, 4e-4),
        torch.float32: (1e-4, 2e-6),
    }[state_dtype]
    for step in range(3):
        order = list(range(2, batch + 2))
        if step % 2:
            order.reverse()
        if batch >= 3:
            order[-1] = 0 if step % 2 == 0 else -1
        indices = torch.tensor(order, dtype=torch.int32, device="npu")
        q_cpu = torch.randn(batch, kh, kd, device="cpu")
        k_cpu = torch.randn(batch, kh, kd, device="cpu")
        v_cpu = torch.randn(batch, vh, vd, device="cpu") * 0.1
        beta_cpu = torch.randn(batch, vh, device="cpu") * 2  # raw, sigmoid in-kernel
        g1_cpu = torch.randn(batch, kh, kd, device="cpu") * 2  # raw gate, [T, Hk*K]
        a_log_cpu = torch.randn(kh, device="cpu") * 0.5  # fp32 parameter
        dt_bias_cpu = torch.randn(kh, kd, device="cpu") * 0.5  # fp32 parameter
        q = q_cpu.to(dtype).flatten(1).to("npu")  # raw; kernel L2-norms in fp32
        k = k_cpu.to(dtype).flatten(1).to("npu")  # raw; kernel L2-norms in fp32
        v = v_cpu.to(dtype).flatten(1).to("npu")
        beta = beta_cpu.to(dtype).to("npu")
        g1 = g1_cpu.to(dtype).flatten(1).to("npu")
        a_log = a_log_cpu.to("npu", torch.float32)
        dt_bias = dt_bias_cpu.reshape(-1).to("npu", torch.float32)  # [Hk*K] contiguous
        out = torch.full_like(v, float("nan"))
        expected = torch.zeros(v_cpu.shape, dtype=dtype, device="cpu")  # container matches kernel out dtype
        for b, page in enumerate(order):
            if page <= 0:
                continue
            # Kernel L2-norms q/k itself; feed unnormalized fp32 to the ref.
            out_ref, updated = torch_ref_refactored(
                b,
                page,
                ref_state,
                kh,
                vh,
                kd,
                vd,
                k_cpu[b],
                q_cpu[b],
                v_cpu[b],
                beta_cpu[b],
                g1_cpu[b],
                a_log_cpu,
                dt_bias_cpu,
                lower_bound,
                scale,
                dtype,
            )
            expected[b] = out_ref.to(dtype)
            ref_state[page].copy_(updated.to(state_dtype))
        before = raw.cpu().clone()
        torch.npu.synchronize()
        recurrent_gated_delta_rule_kda_paged(
            runtime,
            q,
            k,
            v,
            beta,
            g1,
            a_log,
            dt_bias,
            state,
            out,
            indices,
            kh,
            vh,
            kd,
            vd,
            scale,
            lower_bound,
            NORM_EPS,
        )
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


def _kda_token_step(cur, k_cpu, q_cpu, v_cpu, beta_b, g1_b, a_log_cpu, dt_bias_cpu, lower_bound, scale, dtype):
    # Same fp32 in-kernel math as torch_ref_refactored, but stepping an explicit
    # running state. KDA supports vHeads = repeat * kHeads; expand q/k/decay by
    # the group factor before broadcasting against the vHead state.
    kh, vh = k_cpu.shape[-2], cur.shape[0]
    repeat = vh // kh
    decay = lower_bound * torch.sigmoid(
        a_log_cpu.float().exp()[:, None] * (g1_b.to(dtype).float() + dt_bias_cpu.float())
    )  # [kh, kd]
    decay = decay.repeat_interleave(repeat, dim=0)
    cur = cur * decay.exp()[:, None, :]
    beta = torch.sigmoid(beta_b.to(dtype).float())[:, None]  # [vh, 1]
    kk = l2norm(k_cpu.to(dtype).float()).repeat_interleave(repeat, dim=0)  # [vh, kd]
    qq = (l2norm(q_cpu.to(dtype).float()) * scale).repeat_interleave(repeat, dim=0)
    delta = (v_cpu.to(dtype).float() - (cur * kk[:, None, :]).sum(-1)) * beta
    cur = cur + delta[:, :, None] * kk[:, None, :]
    out = (cur * qq[:, None, :]).sum(-1)
    return out, cur


def check_prefill_case(
    runtime, dtype, state_dtype, seg_lens, kh, vh, kd, vd, lower_bound, scale, null_page=False, widened=False
):
    tokens = sum(seg_lens)
    pages, offset = len(seg_lens) + 4, 32
    logical = vh * vd * kd
    stride = logical + 128
    raw = (torch.randn(offset + pages * stride + 32, device="cpu") * 0.05).to("npu", state_dtype)
    state = raw.as_strided((pages, vh, vd, kd), (stride, vd * kd, kd, 1), offset)
    reference = raw.cpu().clone()
    ref_state = reference.as_strided(state.shape, state.stride(), offset)
    tolerance = {
        torch.bfloat16: (0.03, 8e-4),
        torch.float16: (0.006, 2e-4),
        torch.float32: (1e-4, 2e-6),
    }[dtype]
    state_tolerance = {
        torch.bfloat16: (0.03, 2e-3),
        torch.float16: (0.006, 4e-4),
        torch.float32: (1e-4, 2e-6),
    }[state_dtype]
    order = list(range(2, len(seg_lens) + 2))
    if null_page:
        order[0] = 0
    indices = torch.tensor(order, dtype=torch.int32, device="npu")
    if widened:
        # Non-spec C=6 row: col0 and col1 alias the live page, col2 stays
        # null, and the conv tail follows readRow=0/writeRows=K-1.
        indices = torch.zeros(1, 6, dtype=torch.int32, device="npu")
        indices[0, [0, 1, 3]] = order[0]
        indices[0, 5] = 3
    starts = torch.tensor(
        [0] + list(torch.cumsum(torch.tensor(seg_lens, device="cpu"), 0)), dtype=torch.int32, device="npu"
    )
    # Alternate fresh (initial=0: zero start, page overwritten at commit) and
    # continue (initial=1: keep and update the page's existing content).
    initial = torch.tensor([i % 2 for i in range(len(seg_lens))], dtype=torch.int32, device="npu")
    q_cpu = torch.randn(tokens, kh, kd, device="cpu")
    k_cpu = torch.randn(tokens, kh, kd, device="cpu")
    v_cpu = torch.randn(tokens, vh, vd, device="cpu") * 0.1
    beta_cpu = torch.randn(tokens, vh, device="cpu") * 2  # raw, sigmoid in-kernel
    g1_cpu = torch.randn(tokens, kh, kd, device="cpu") * 2  # raw gate, [T, Hk*K]
    a_log_cpu = torch.randn(kh, device="cpu") * 0.5
    dt_bias_cpu = torch.randn(kh, kd, device="cpu") * 0.5
    q = q_cpu.to(dtype).flatten(1).to("npu")
    k = k_cpu.to(dtype).flatten(1).to("npu")
    v = v_cpu.to(dtype).flatten(1).to("npu")
    beta = beta_cpu.to(dtype).to("npu")
    g1 = g1_cpu.to(dtype).flatten(1).to("npu")
    a_log = a_log_cpu.to("npu", torch.float32)
    dt_bias = dt_bias_cpu.reshape(-1).to("npu", torch.float32)
    out = torch.full((tokens, vh * vd), float("nan"), dtype=dtype, device="npu")
    expected = torch.zeros(tokens, vh, vd, dtype=dtype, device="cpu")
    t = 0
    for r, seg in enumerate(seg_lens):
        page = order[r]
        if seg == 0:
            continue  # empty segment leaves the page untouched
        if page <= 0:
            t += seg  # null page: output stays zero and state is untouched
            continue
        cur = torch.zeros(vh, vd, kd, device="cpu") if initial[r] == 0 else ref_state[page].float().clone()
        for _ in range(seg):
            out_ref, cur = _kda_token_step(
                cur,
                k_cpu[t],
                q_cpu[t],
                v_cpu[t],
                beta_cpu[t],
                g1_cpu[t],
                a_log_cpu,
                dt_bias_cpu,
                lower_bound,
                scale,
                dtype,
            )
            expected[t] = out_ref.to(dtype)
            t += 1
        ref_state[page].copy_(cur.to(state_dtype))
    torch.npu.synchronize()
    recurrent_gated_delta_rule_kda_prefill_paged(
        runtime,
        q,
        k,
        v,
        beta,
        g1,
        a_log,
        dt_bias,
        state,
        out,
        indices,
        starts,
        initial,
        kh,
        vh,
        kd,
        vd,
        scale,
        lower_bound,
        NORM_EPS,
    )
    torch.testing.assert_close(out.cpu(), expected.flatten(1), rtol=tolerance[0], atol=tolerance[1])
    torch.testing.assert_close(raw.cpu(), reference, rtol=state_tolerance[0], atol=state_tolerance[1])
    if widened:
        # Continue through the same C=6 table without cached_lens. The SSM
        # decode must select col 0, so it starts from the rounded live state.
        page = order[0]
        q_d = torch.randn(1, kh, kd, device="cpu")
        k_d = torch.randn(1, kh, kd, device="cpu")
        v_d = torch.randn(1, vh, vd, device="cpu") * 0.1
        beta_d = torch.randn(1, vh, device="cpu") * 2
        g1_d = torch.randn(1, kh, kd, device="cpu") * 2
        expected_d, next_state = _kda_token_step(
            ref_state[page].float().clone(),
            k_d[0],
            q_d[0],
            v_d[0],
            beta_d[0],
            g1_d[0],
            a_log_cpu,
            dt_bias_cpu,
            lower_bound,
            scale,
            dtype,
        )
        out_d = torch.full((1, vh * vd), float("nan"), dtype=dtype, device="npu")
        torch.npu.synchronize()
        recurrent_gated_delta_rule_kda_paged(
            runtime,
            q_d.to(dtype).flatten(1).to("npu"),
            k_d.to(dtype).flatten(1).to("npu"),
            v_d.to(dtype).flatten(1).to("npu"),
            beta_d.to(dtype).to("npu"),
            g1_d.to(dtype).flatten(1).to("npu"),
            a_log,
            dt_bias,
            state,
            out_d,
            indices,
            kh,
            vh,
            kd,
            vd,
            scale,
            lower_bound,
            NORM_EPS,
        )
        torch.testing.assert_close(
            out_d.cpu(), expected_d.to(dtype).flatten().unsqueeze(0), rtol=tolerance[0], atol=tolerance[1]
        )
        ref_state[page].copy_(next_state.to(state_dtype))
        torch.testing.assert_close(raw.cpu(), reference, rtol=state_tolerance[0], atol=state_tolerance[1])


@pytest.mark.parametrize("lower_bound,scale", DECODE_BOUNDS)
@pytest.mark.parametrize("dtype,state_dtype", DTYPE_PAIRS)
@pytest.mark.parametrize("batch,kh,vh,kd,vd", CASES)
def test_kda_paged(runtime, dtype, state_dtype, batch, kh, vh, kd, vd, lower_bound, scale):
    check_case(runtime, dtype, state_dtype, batch, kh, vh, kd, vd, lower_bound, scale)


# Prefill: packed ragged segments (incl. an empty one) at one geometry,
# across the dtype/state matrix; kh == vh == 2, kd == vd == 64.
@pytest.mark.parametrize("lower_bound,scale", PREFILL_BOUNDS)
@pytest.mark.parametrize("dtype,state_dtype", DTYPE_PAIRS)
def test_kda_prefill(runtime, dtype, state_dtype, lower_bound, scale):
    check_prefill_case(runtime, dtype, state_dtype, [3, 1, 5, 2], 2, 2, 64, 64, lower_bound, scale)


@pytest.mark.parametrize("scale", PREFILL_SCALES)
def test_kda_prefill_empty_segment(runtime, scale):
    check_prefill_case(runtime, torch.bfloat16, torch.float32, [4, 0, 2], 2, 2, 64, 64, 0.5, scale)


@pytest.mark.parametrize("scale", PREFILL_SCALES)
def test_kda_prefill_grouped_heads(runtime, scale):
    check_prefill_case(runtime, torch.bfloat16, torch.float32, [3, 1, 5, 2], 2, 4, 64, 128, 0.5, scale)


@pytest.mark.parametrize("scale", PREFILL_SCALES)
def test_kda_prefill_null_page(runtime, scale):
    check_prefill_case(runtime, torch.bfloat16, torch.float32, [2, 3], 2, 2, 64, 64, 0.5, scale, null_page=True)


# C=6 non-spec spans 1/2/3: span 2 targets null col2, span 3 exceeds
# snapshot capacity, and span 1 keeps the live-page alias. Each then
# decodes through the same widened table without cached_lens.
@pytest.mark.parametrize("scale", PREFILL_SCALES)
@pytest.mark.parametrize("span", [1, 2, 3], ids=lambda s: f"span{s}")
def test_kda_prefill_widened(runtime, span, scale):
    check_prefill_case(runtime, torch.bfloat16, torch.float32, [span], 2, 2, 64, 64, 0.5, scale, widened=True)


def test_kda_widened_cached_lens_reject(runtime):
    batch, kh, vh, kd, vd = 1, 2, 2, 64, 64
    q = torch.randn(batch, kh * kd, dtype=torch.bfloat16, device="npu")
    k = torch.randn(batch, kh * kd, dtype=torch.bfloat16, device="npu")
    v = torch.randn(batch, vh * vd, dtype=torch.bfloat16, device="npu")
    beta = torch.randn(batch, vh, dtype=torch.bfloat16, device="npu")
    gate = torch.randn(batch, kh * kd, dtype=torch.bfloat16, device="npu")
    a_log = torch.zeros(kh, dtype=torch.float32, device="npu")
    dt_bias = torch.zeros(kh * kd, dtype=torch.float32, device="npu")
    state = torch.zeros(4, vh, vd, kd, dtype=torch.float32, device="npu")
    out = torch.empty(batch, vh * vd, dtype=torch.bfloat16, device="npu")
    indices = torch.ones(batch, 5, dtype=torch.int32, device="npu")
    cached = torch.full((batch,), 64, dtype=torch.int32, device="npu")
    before = state.clone()
    with pytest.raises(RuntimeError, match="unsupported for widened MTP tables"):
        recurrent_gated_delta_rule_kda_paged(
            runtime,
            q,
            k,
            v,
            beta,
            gate,
            a_log,
            dt_bias,
            state,
            out,
            indices,
            kh,
            vh,
            kd,
            vd,
            1.0 / math.sqrt(kd),
            0.5,
            NORM_EPS,
            cached_lens=cached,
            state_block_size=64,
        )
    assert torch.equal(state, before), "rejected KDA call changed state"


@pytest.mark.parametrize(
    "fn",
    [recurrent_gated_delta_rule_kda_paged, recurrent_gated_delta_rule_kda_prefill_paged],
    ids=["decode", "prefill"],
)
def test_gate_dtype_reject(runtime, fn):
    batch, kh, vh, kd, vd = 1, 2, 2, 64, 64
    q = torch.randn(batch, kh * kd, dtype=torch.bfloat16)
    k = torch.randn(batch, kh * kd, dtype=torch.bfloat16)
    v = torch.randn(batch, vh * vd, dtype=torch.bfloat16)
    beta = torch.randn(batch, vh, dtype=torch.bfloat16)
    gate = torch.randn(batch, kh * kd, dtype=torch.float16)
    a_log = torch.zeros(kh, dtype=torch.float32)
    dt_bias = torch.zeros(kh * kd, dtype=torch.float32)
    state = torch.zeros(4, vh, vd, kd, dtype=torch.float32)
    out = torch.empty(batch, vh * vd, dtype=torch.bfloat16)
    indices = torch.tensor([2], dtype=torch.int32)
    starts = torch.tensor([0, 1], dtype=torch.int32)
    initial = torch.tensor([1], dtype=torch.int32)
    scale = 1.0 / math.sqrt(kd)
    args = [runtime, q, k, v, beta, gate, a_log, dt_bias, state, out, indices]
    if fn is recurrent_gated_delta_rule_kda_prefill_paged:
        args += [starts, initial]
    args += [kh, vh, kd, vd, scale, 0.5, NORM_EPS]
    with pytest.raises(RuntimeError) as error:
        fn(*args)
    assert "gate dtype" in str(error.value), str(error.value)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
