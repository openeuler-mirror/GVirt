#!/usr/bin/env python3
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
"""Packed native-page prefill: initial/reset state, nulls, padding, chunks and decode handoff.

Collected by pytest; also directly executable:
``python tests/kernels/test_gdn_prefill_paged.py``.
"""

import math
import sys

import pytest
import torch
import torch_npu  # noqa: F401

from xlite._C import (
    conv1d_and_silu_prefill_paged,
    linear_att_conv_and_silu_paged,
    recurrent_gated_delta_rule_paged,
    recurrent_gated_delta_rule_prefill_paged,
)

XLITE_COVERAGE_KERNEL_PREFIXES = (
    "conv1d_and_silu_paged_",
    "conv1d_and_silu_prefill_paged_",
    "recurrent_gated_delta_rule_paged_",
    "recurrent_gated_delta_rule_prefill_paged_",
)


def _dtype_id(dtype):
    return str(dtype).removeprefix("torch.")


def _dtype_pairs():
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        for state_dtype in dict.fromkeys((dtype, torch.float32)):
            yield pytest.param(dtype, state_dtype, id=f"{_dtype_id(dtype)}-{_dtype_id(state_dtype)}")


DTYPE_PAIRS = list(_dtype_pairs())
GEOMETRIES = [pytest.param(kd, vd, id=f"k{kd}v{vd}") for kd, vd in ((16, 64), (64, 128), (128, 128))]
# Span 1 writes the live-page alias; span C-3 exceeds snapshot capacity and
# exercises the final column-0 fallback.
WIDENED_SSM_CASES = [
    pytest.param(dtype, columns, span, id=f"{_dtype_id(dtype)}-C{columns}-span{span}")
    for dtype in (torch.bfloat16, torch.float16, torch.float32)
    for columns in (6, 7)
    for span in (1, *range(2, columns - 3), columns - 3)
]
VERIFY_LAYOUT2_CASES = [
    pytest.param(dtype, span, 2, id=f"{_dtype_id(dtype)}-span{span}")
    for dtype, span in (
        *[(d, 3) for d in (torch.bfloat16, torch.float16, torch.float32)],
        (torch.float32, 67),
        (torch.float32, 1),
        (torch.bfloat16, 1),
    )
]


def page_tensor(shape, dtype):
    logical = math.prod(shape[1:])
    stride, offset = logical + 128, 32
    raw = (torch.randn(offset + shape[0] * stride + 32, device="cpu") * 0.05).to("npu", dtype)
    inner = torch.empty(shape[1:], device="cpu").stride()
    state = raw.as_strided(shape, (stride, *inner), offset)
    reference = raw.cpu().clone()
    return raw, state, reference, reference.as_strided(shape, state.stride(), offset)


def check_case(runtime, dtype, state_dtype, lengths, kh=2, vh=6, kd=128, vd=128, fp32_gates=False):
    batch, tokens = len(lengths), sum(lengths)
    bounds = [0]
    for length in lengths:
        bounds.append(bounds[-1] + length)
    pages = [3, 1, 4, 0, -1][:batch]
    flags = [0, 1, 1, 0, 1][:batch]
    indices, starts, initial = [torch.tensor(x, dtype=torch.int32, device="npu") for x in (pages, bounds, flags)]
    # Widened [B, C=3] conv table: col 0 page, col C-2 readRow, col C-1 writeRows.
    locs = torch.tensor([[p, 0, 3] for p in pages], dtype=torch.int32, device="npu")
    raw, state, ref_raw, ref_state = page_tensor((batch + 4, vh, vd, kd), state_dtype)
    channels, width = 2 * kh * kd + vh * vd, 4
    cr, conv, ref_cr, ref_conv = page_tensor((batch + 4, width - 1, channels), dtype)
    for step in range(2):
        q = torch.nn.functional.normalize(torch.randn(tokens, kh, kd, device="cpu"), dim=-1).to(dtype)
        k = torch.nn.functional.normalize(torch.randn(tokens, kh, kd, device="cpu"), dim=-1).to(dtype)
        v = (torch.randn(tokens, vh, vd, device="cpu") * 0.1).to(dtype)
        beta = torch.rand(tokens, vh, device="cpu").to(dtype)
        g = (-torch.rand(tokens, vh, device="cpu") * 0.5).to(torch.float32 if fp32_gates else dtype)
        expected = torch.zeros_like(v)
        x, w = (
            (torch.randn(tokens, channels, device="cpu") * 0.2).to(dtype),
            torch.randn(channels, width, device="cpu").to(dtype),
        )
        cy = torch.zeros_like(x)
        k_rep = k.float().repeat_interleave(vh // kh, dim=1)
        q_rep = q.float().repeat_interleave(vh // kh, dim=1) / math.sqrt(kd)
        g_exp = g.float().exp()
        v_f = v.float()
        beta_f = beta.float()
        x_f = x.float()
        w_t = w.float().T
        for b, page in enumerate(pages):
            if page <= 0 or lengths[b] == 0:
                continue
            st = ref_state[page].float().clone() if flags[b] else torch.zeros_like(ref_state[page]).float()
            history = ref_conv[page].float().clone() if flags[b] else torch.zeros_like(ref_conv[page]).float()
            lo, hi = bounds[b], bounds[b + 1]
            seq = torch.cat((history, x_f[lo:hi]))
            for j, t in enumerate(range(lo, hi)):
                kk = k_rep[t]
                qq = q_rep[t]
                st *= g_exp[t][:, None, None]
                delta = (v_f[t] - (st * kk[:, None]).sum(-1)) * beta_f[t][:, None]
                st += delta[:, :, None] * kk[:, None]
                expected[t] = (st * qq[:, None]).sum(-1).to(dtype)
                window = seq[j : j + width]
                cy[t] = torch.nn.functional.silu((window * w_t).sum(0).to(dtype).float()).to(dtype)
            history = seq[hi - lo :]
            ref_state[page].copy_(st.to(state_dtype))
            ref_conv[page].copy_(history.to(dtype))
        inputs = [t.to("npu") for t in (q.flatten(1), k.flatten(1), v.flatten(1), beta, g, x, w)]
        qn, kn, vn, bn, gn, xn, wn = inputs
        out, co = torch.full_like(vn, float("nan")), torch.full_like(xn, float("nan"))
        torch.npu.synchronize()
        recurrent_gated_delta_rule_prefill_paged(
            rt=runtime,
            query=qn,
            key=kn,
            value=vn,
            beta=bn,
            g=gn,
            state=state,
            out=out,
            indices=indices,
            starts=starts,
            initial=initial,
            num_key_heads=kh,
            num_value_heads=vh,
            k_dim=kd,
            v_dim=vd,
        )
        conv1d_and_silu_prefill_paged(
            rt=runtime, input=xn, state=conv, weight=wn, output=co, indices=locs, starts=starts, initial=initial
        )
        raw_cpu, cr_cpu = raw.cpu(), cr.cpu()
        torch.testing.assert_close(out.cpu(), expected.flatten(1), rtol=0.025, atol=0.001)
        torch.testing.assert_close(raw_cpu, ref_raw, rtol=0.025, atol=0.001)
        torch.testing.assert_close(co.cpu(), cy, rtol=0.025, atol=0.004)
        torch.testing.assert_close(cr_cpu, ref_cr, rtol=0, atol=0)
        # Check all unowned pages, null page, padding and storage guards exactly.
        for actual, reference, tensor in ((raw_cpu, ref_raw, state), (cr_cpu, ref_cr, conv)):
            mask = torch.zeros_like(reference, dtype=torch.bool)
            for b, page in enumerate(pages):
                if page > 0 and lengths[b]:
                    offset = tensor.storage_offset() + page * tensor.stride(0)
                    mask[offset : offset + math.prod(tensor.shape[1:])] = True
            assert torch.equal(actual[~mask], reference[~mask])
        flags = [1] * batch
        initial.fill_(1)
    # Decode directly from the same pages after prefill, without a cache conversion.
    ids = torch.tensor([3, 1], dtype=torch.int32, device="npu")
    qd = torch.nn.functional.normalize(torch.randn(2, kh, kd, device="cpu"), dim=-1).to("npu", dtype)
    kd_t = torch.nn.functional.normalize(torch.randn(2, kh, kd, device="cpu"), dim=-1).to("npu", dtype)
    vd_t = (torch.randn(2, vh, vd, device="cpu") * 0.1).to("npu", dtype)
    bd = torch.rand(2, vh, device="cpu").to("npu", dtype)
    gd = (-torch.rand(2, vh, device="cpu")).to("npu", torch.float32 if fp32_gates else dtype)
    output = torch.empty_like(vd_t)
    expected = torch.empty_like(output, device="cpu")
    gd_f = gd.cpu().float()
    kd_f = kd_t.cpu().float()
    qd_f = qd.cpu().float()
    vd_f = vd_t.cpu().float()
    bd_f = bd.cpu().float()
    for b, page in enumerate([3, 1]):
        st = ref_state[page].float() * gd_f[b].exp()[:, None, None]
        kk = kd_f[b].repeat_interleave(vh // kh, dim=0)
        qq = qd_f[b].repeat_interleave(vh // kh, dim=0) / math.sqrt(kd)
        delta = (vd_f[b] - (st * kk[:, None]).sum(-1)) * bd_f[b][:, None]
        st += delta[:, :, None] * kk[:, None]
        expected[b] = (st * qq[:, None]).sum(-1).to(dtype)
        ref_state[page].copy_(st.to(state_dtype))
    recurrent_gated_delta_rule_paged(
        runtime, qd.flatten(1), kd_t.flatten(1), vd_t.flatten(1), bd, gd, state, output.flatten(1), ids, kh, vh, kd, vd
    )
    torch.testing.assert_close(output.cpu(), expected, rtol=0.025, atol=0.001)
    torch.testing.assert_close(raw.cpu(), ref_raw, rtol=0.025, atol=0.001)
    # Conv Decode keeps its fused FP32 SiLU contract after Prefill's rounded
    # conv1d->SiLU path and consumes the very same padded history pages.
    xd = (torch.randn(2, channels, device="cpu") * 0.2).to(dtype)
    yd_ref = torch.empty_like(xd)
    for b, page in enumerate([3, 1]):
        window = torch.cat((ref_conv[page].float(), xd[b : b + 1].float()))
        yd_ref[b] = torch.nn.functional.silu((window * w.float().T).sum(0)).to(dtype)
        ref_conv[page].copy_(window[1:].to(dtype))
    xd_npu = xd.to("npu")
    yd = torch.empty_like(xd_npu)
    linear_att_conv_and_silu_paged(runtime, xd_npu, conv, wn, yd, ids)
    torch.testing.assert_close(yd.cpu(), yd_ref, rtol=0.025, atol=0.004)
    torch.testing.assert_close(cr.cpu(), ref_cr, rtol=0, atol=0)


def check_case_layout2(runtime, dtype, kh=2, vh=6, kd=128, vd=128):
    # vLLM SD pool interleaves q|k|v per row in one shared page: each stream maps to
    # state_layout=2 with its own chan_offset and must match a standalone convolution.
    batch, width = 2, 4
    lengths = [3, 5]
    bounds = [0, 3, 8]
    pages, flags = [3, 1], [1, 0]
    tokens, channels = sum(lengths), 2 * kh * kd + vh * vd
    indices, starts, initial = [torch.tensor(x, dtype=torch.int32, device="npu") for x in (pages, bounds, flags)]
    # Widened [B, C=3] conv table: col 0 page, col C-2 readRow, col C-1 writeRows.
    locs = torch.tensor([[p, 0, width - 1] for p in pages], dtype=torch.int32, device="npu")
    cr2, conv2, ref_cr2, ref_conv2 = page_tensor((batch + 2, width - 1, 3 * channels), dtype)
    streams = [
        (
            (torch.randn(tokens, channels, device="cpu") * 0.2).to(dtype),
            torch.randn(channels, width, device="cpu").to(dtype),
        )
        for _ in range(3)
    ]
    expected = [torch.zeros(tokens, channels, dtype=dtype, device="cpu") for _ in range(3)]
    for b, page in enumerate(pages):
        history = [
            ref_conv2[page, :, s * channels : (s + 1) * channels].float().clone()
            if flags[b]
            else torch.zeros(width - 1, channels, device="cpu")
            for s in range(3)
        ]
        for t in range(bounds[b], bounds[b + 1]):
            for s in range(3):
                x_s, w_s = streams[s]
                window = torch.cat((history[s], x_s[t : t + 1].float()))
                expected[s][t] = torch.nn.functional.silu((window * w_s.float().T).sum(0).to(dtype).float()).to(dtype)
                history[s] = window[1:]
        for s in range(3):
            ref_conv2[page, :, s * channels : (s + 1) * channels] = history[s].to(dtype)
    cos = []
    for s, (x_s, w_s) in enumerate(streams):
        x_npu = x_s.to("npu")
        co = torch.full_like(x_npu, float("nan"))
        conv1d_and_silu_prefill_paged(
            rt=runtime,
            input=x_npu,
            state=conv2,
            weight=w_s.to("npu"),
            output=co,
            indices=locs,
            starts=starts,
            initial=initial,
            state_layout=2,
            chan_offset=s * channels,
        )
        cos.append(co.cpu())
    torch.npu.synchronize()
    for s in range(3):
        torch.testing.assert_close(cos[s], expected[s], rtol=0.025, atol=0.004)
    torch.testing.assert_close(cr2.cpu(), ref_cr2, rtol=0, atol=0)
    # Decode handoff uses the complete C=6 table, as runtime does. Column zero
    # stays null so a legacy col0 read fails; nonzero readRow values distinguish
    # the explicit Conv acceptance window and overlap the shifted destination.
    decode_raw, decode_conv, ref_decode_raw, ref_decode_conv = page_tensor((batch + 2, width + 1, 3 * channels), dtype)
    ids = torch.tensor([3, 1], dtype=torch.int32, device="npu")
    read_rows = [1, 2]
    for b, page in enumerate(pages):
        read_row = read_rows[b]
        decode_conv[page, read_row : read_row + width - 1].copy_(conv2[page])
        ref_decode_conv[page, read_row : read_row + width - 1].copy_(ref_conv2[page])
    table = torch.zeros(2, 6, dtype=torch.int32, device="npu")
    table[:, 3] = ids
    table[:, 4] = torch.tensor(read_rows, dtype=torch.int32, device="npu")
    table[:, 5] = width - 1
    for s, (x_s, w_s) in enumerate(streams):
        xd = (torch.randn(2, channels, device="cpu") * 0.2).to(dtype)
        yd_ref = torch.empty_like(xd)
        for b, page in enumerate(pages):
            read_row = read_rows[b]
            channel_slice = slice(s * channels, (s + 1) * channels)
            history = ref_decode_conv[page, read_row : read_row + width - 1, channel_slice].float().clone()
            window = torch.cat((history, xd[b : b + 1].float()))
            yd_ref[b] = torch.nn.functional.silu((window * w_s.float().T).sum(0)).to(dtype)
            ref_decode_conv[page, : width - 1, channel_slice] = window[1:].to(dtype)
        xd_npu = xd.to("npu")
        yd = torch.empty_like(xd_npu)
        torch.npu.synchronize()
        linear_att_conv_and_silu_paged(
            runtime, xd_npu, decode_conv, w_s.to("npu"), yd, table, state_layout=2, chan_offset=s * channels
        )
        torch.testing.assert_close(yd.cpu(), yd_ref, rtol=0.025, atol=0.004)
    torch.testing.assert_close(decode_raw.cpu(), ref_decode_raw, rtol=0, atol=0)


def check_compact_conv_prefill(runtime, dtype):
    """Compact C=4 descriptor: col 0 page, col 2 readRow, col 3 writeRows."""
    width, channels, span, read_row, pages = 4, 128, 2, 1, 3
    raw, state, reference, ref_state = page_tensor((pages, width, channels), dtype)
    starts = torch.tensor([0, span], dtype=torch.int32, device="npu")
    initial = torch.ones(1, dtype=torch.int32, device="npu")
    indices = torch.tensor([[1, 0, read_row, width - 1]], dtype=torch.int32, device="npu")
    x = (torch.randn(span, channels, device="cpu") * 0.2).to(dtype)
    weight = torch.randn(channels, width, device="cpu").to(dtype)
    history = ref_state[1, read_row : read_row + width - 1].float().clone()
    staged = torch.cat((history, x.float()))
    expected = torch.stack(
        [
            torch.nn.functional.silu((staged[t : t + width] * weight.float().T).sum(0).to(dtype).float()).to(dtype)
            for t in range(span)
        ]
    )
    # Non-spec strips writeRows=W-1 rows, so the final state is the last
    # W-1 staged rows, not the shifted speculative tail.
    ref_state[1, : width - 1] = staged[-(width - 1) :].to(dtype)
    output = torch.empty_like(x, device="npu")
    torch.npu.synchronize()
    conv1d_and_silu_prefill_paged(
        rt=runtime,
        input=x.to("npu"),
        state=state,
        weight=weight.to("npu"),
        output=output,
        indices=indices,
        starts=starts,
        initial=initial,
    )
    torch.testing.assert_close(output.cpu(), expected, rtol=0.025, atol=0.004)
    torch.testing.assert_close(raw.cpu(), reference, rtol=0, atol=0)


def check_verify_span(runtime):
    """Read the accepted snapshot; write every token and shifted conv history."""
    span, rows, channels, dim = 3, 3, 192, 64
    starts = torch.tensor([0, span], dtype=torch.int32, device="npu")
    initial = torch.ones(1, dtype=torch.int32, device="npu")
    # Widened [B, C=6] row: col 0 = read page, cols 1..2 = snapshot pages for tokens
    # 0..1 (the span-final token commits to col 0, mirrored at col 3), col C-3 = conv
    # page, cols C-2/C-1 = conv readRow/writeRows (unused by the SSM op, kept zero).
    indices = torch.tensor([[3, 1, 2, 3, 0, 0]], dtype=torch.int32, device="npu")
    state = (torch.randn(5, 1, dim, dim) * 0.01).to("npu")
    before = state.cpu().clone()
    q, k, v = [torch.randn(span, dim, device="cpu") * 0.05 for _ in range(3)]
    beta = torch.rand(span, 1, device="cpu")
    g = -torch.rand(span, 1, device="cpu")
    snapshots, expected = [], []
    current = before[3, 0].clone()
    for t in range(span):
        current *= g[t].exp()
        delta = (v[t] - current @ k[t]) * beta[t]
        current += delta[:, None] * k[t][None, :]
        snapshots.append(current.clone())
        expected.append(current @ q[t] / math.sqrt(dim))
    qn, kn, vn, bn, gn = [x.to("npu") for x in (q, k, v, beta, g)]
    out = torch.empty_like(vn)
    recurrent_gated_delta_rule_prefill_paged(
        rt=runtime,
        query=qn,
        key=kn,
        value=vn,
        beta=bn,
        g=gn,
        state=state,
        out=out,
        indices=indices,
        starts=starts,
        initial=initial,
        num_key_heads=1,
        num_value_heads=1,
        k_dim=dim,
        v_dim=dim,
    )
    torch.testing.assert_close(out.cpu(), torch.stack(expected), rtol=0.001, atol=1e-6)
    torch.testing.assert_close(state[1:4, 0].cpu(), torch.stack(snapshots), rtol=0.001, atol=1e-6)
    assert torch.equal(state[0].cpu(), before[0])
    assert torch.equal(state[4].cpu(), before[4])

    conv = torch.randn(5, rows + span - 1, channels, device="npu")
    before_conv = conv.cpu().clone()
    x, w = torch.randn(span, channels, device="cpu"), torch.randn(channels, rows + 1, device="cpu")
    staged = torch.cat((before_conv[1, 2 : 2 + rows], x))
    expected_conv = torch.stack(
        [torch.nn.functional.silu((staged[t : t + rows + 1] * w.T).sum(0)) for t in range(span)]
    )
    locs = torch.tensor([[1, 2, rows + span - 1]], dtype=torch.int32, device="npu")
    output = torch.empty_like(x, device="npu")
    conv1d_and_silu_prefill_paged(
        rt=runtime,
        input=x.to("npu"),
        state=conv,
        weight=w.to("npu"),
        output=output,
        indices=locs,
        starts=starts,
        initial=initial,
    )
    torch.testing.assert_close(output.cpu(), expected_conv, rtol=0.001, atol=1e-5)
    torch.testing.assert_close(conv[1].cpu(), staged[1:], rtol=0, atol=0)
    assert torch.equal(conv[[0, 2, 3, 4]].cpu(), before_conv[[0, 2, 3, 4]])


def check_non_spec_widened_ssm(runtime, dtype, columns, span):
    """Exercise non-spec live-page spans and widened-table decode."""
    dim, page = 64, 3
    starts = torch.tensor([0, span], dtype=torch.int32, device="npu")
    initial = torch.ones(1, dtype=torch.int32, device="npu")
    # Non-spec widened row: col 0 and the first snapshot column both name the
    # live page, unused snapshot columns stay null, and the conv tail follows
    # the usual readRow=0/writeRows=K-1 contract. The SSM op ignores that tail.
    table = torch.zeros(1, columns, dtype=torch.int32)
    table[0, [0, 1, columns - 3]] = page
    table[0, columns - 1] = 3
    indices = table.to("npu")
    state = (torch.randn(5, 1, dim, dim) * 0.01).to("npu", dtype)
    before = state.cpu().clone()
    q = torch.nn.functional.normalize(torch.randn(span, dim, device="cpu"), dim=-1).to(dtype)
    k = torch.nn.functional.normalize(torch.randn(span, dim, device="cpu"), dim=-1).to(dtype)
    v = (torch.randn(span, dim, device="cpu") * 0.1).to(dtype)
    beta = torch.rand(span, 1, device="cpu").to(dtype)
    g = (-torch.rand(span, 1, device="cpu")).to(dtype)
    q_f, k_f, v_f, beta_f, g_f = (x.float() for x in (q, k, v, beta, g))
    current = before[page, 0].float().clone()
    expected = []
    for t in range(span):
        current *= g_f[t].exp()
        delta = (v_f[t] - current @ k_f[t]) * beta_f[t]
        current += delta[:, None] * k_f[t][None, :]
        expected.append((current @ q_f[t] / math.sqrt(dim)).to(dtype))
    # Only col 1 aliases the live page; later snapshot columns are null, so the
    # span-final token must fall back to col 0 and persist the final state.
    qn, kn, vn, bn, gn = (x.to("npu") for x in (q, k, v, beta, g))
    out = torch.empty_like(vn)
    torch.npu.synchronize()
    recurrent_gated_delta_rule_prefill_paged(
        rt=runtime,
        query=qn,
        key=kn,
        value=vn,
        beta=bn,
        g=gn,
        state=state,
        out=out,
        indices=indices,
        starts=starts,
        initial=initial,
        num_key_heads=1,
        num_value_heads=1,
        k_dim=dim,
        v_dim=dim,
    )
    rtol, atol = {
        torch.bfloat16: (0.025, 0.001),
        torch.float16: (0.004, 0.0002),
        torch.float32: (0.0001, 0.000002),
    }[dtype]
    torch.testing.assert_close(out.cpu(), torch.stack(expected), rtol=rtol, atol=atol)
    torch.testing.assert_close(state[page, 0].cpu(), current.to(dtype), rtol=rtol, atol=atol)
    assert torch.equal(state[[0, 1, 2, 4]].cpu(), before[[0, 1, 2, 4]])

    # Decode through the same C>=5 table without cached_lens, continuing from
    # the rounded live state produced by the non-spec span above.
    qd = torch.nn.functional.normalize(torch.randn(1, dim, device="cpu"), dim=-1).to(dtype)
    kd = torch.nn.functional.normalize(torch.randn(1, dim, device="cpu"), dim=-1).to(dtype)
    vd = (torch.randn(1, dim, device="cpu") * 0.1).to(dtype)
    bd = torch.rand(1, 1, device="cpu").to(dtype)
    gd = (-torch.rand(1, 1, device="cpu")).to(dtype)
    qd_f, kd_f, vd_f, bd_f, gd_f = (x.float() for x in (qd, kd, vd, bd, gd))
    current = state[page, 0].cpu().float()
    current *= gd_f[0].exp()
    delta = (vd_f[0] - current @ kd_f[0]) * bd_f[0]
    current += delta[:, None] * kd_f[0][None, :]
    expected_decode = (current @ qd_f[0] / math.sqrt(dim)).to(dtype).unsqueeze(0)
    qdn, kdn, vdn, bdn, gdn = (x.to("npu") for x in (qd, kd, vd, bd, gd))
    output_decode = torch.empty_like(vdn)
    torch.npu.synchronize()
    recurrent_gated_delta_rule_paged(runtime, qdn, kdn, vdn, bdn, gdn, state, output_decode, indices, 1, 1, dim, dim)
    torch.testing.assert_close(output_decode.cpu(), expected_decode, rtol=rtol, atol=atol)
    torch.testing.assert_close(state[page, 0].cpu(), current.to(dtype), rtol=rtol, atol=atol)
    assert torch.equal(state[[0, 1, 2, 4]].cpu(), before[[0, 1, 2, 4]])


def check_verify_layout2(runtime, dtype, span, offset):
    """Interleaved MTP history, mixed spans, null pages and per-stream guards."""
    rows, channels = 3, 64
    capacity = rows + max(span - 1, offset)
    lengths = [span, 2, 1]
    bounds = [0, span, span + 2, span + 3]
    raw, conv, reference, ref_conv = page_tensor((5, capacity, 3 * channels), dtype)
    # Widened [B, C=6] rows: col 0 = SSM read page, cols 1..2 = SSM snapshot
    # pages (unused by conv), col C-3 = conv page, col C-2 = readRow,
    # col C-1 = writeRows.
    locs = torch.tensor(
        [[1, 0, 0, 1, offset, rows + span - 1], [2, 0, 0, 2, 0, rows], [0, 0, 0, 0, 0, rows]],
        dtype=torch.int32,
        device="npu",
    )
    starts = torch.tensor(bounds, dtype=torch.int32, device="npu")
    initial = torch.ones(3, dtype=torch.int32, device="npu")
    for stream in range(3):
        channel_slice = slice(stream * channels, (stream + 1) * channels)
        x = (torch.randn(sum(lengths), channels, device="cpu") * 0.2).to(dtype)
        weight = torch.randn(channels, rows + 1, device="cpu").to(dtype)
        expected = torch.zeros_like(x)
        for req, page in enumerate((1, 2)):
            start, end = bounds[req : req + 2]
            read_row = offset if req == 0 else 0
            history = ref_conv[page, read_row : read_row + rows, channel_slice].float().clone()
            staged = torch.cat((history, x[start:end].float()))
            for t in range(end - start):
                expected[start + t] = torch.nn.functional.silu(
                    (staged[t : t + rows + 1] * weight.float().T).sum(0).to(dtype).float()
                ).to(dtype)
            saved = staged[1:] if req == 0 else staged[-rows:]
            ref_conv[page, : len(saved), channel_slice] = saved.to(dtype)
        output = torch.empty_like(x, device="npu")
        conv1d_and_silu_prefill_paged(
            rt=runtime,
            input=x.to("npu"),
            state=conv,
            weight=weight.to("npu"),
            output=output,
            indices=locs,
            starts=starts,
            initial=initial,
            state_layout=2,
            chan_offset=stream * channels,
        )
        torch.testing.assert_close(output.cpu(), expected, rtol=0.025, atol=0.004)
        # This compares other streams, untouched pages, row slack and storage guards too.
        torch.testing.assert_close(raw.cpu(), reference, rtol=0, atol=0)


# The bindings are keyword-only; the bad tensor is swapped by parameter name so
# the invalid descriptor still reaches kernel validation (RuntimeError), not a
# binding-layer TypeError.
_REJECTION_CASES = [
    pytest.param(conv1d_and_silu_prefill_paged, "starts", lambda value: value.long(), False, id="conv-starts-long"),
    pytest.param(conv1d_and_silu_prefill_paged, "initial", lambda value: value.float(), False, id="conv-initial-float"),
    pytest.param(conv1d_and_silu_prefill_paged, "indices", lambda value: value.cpu(), False, id="conv-indices-cpu"),
    pytest.param(conv1d_and_silu_prefill_paged, "output", lambda value: value.T, False, id="conv-output-transposed"),
    pytest.param(conv1d_and_silu_prefill_paged, "state_layout", lambda _: 2, False, id="conv-state-layout"),
    pytest.param(conv1d_and_silu_prefill_paged, "chan_offset", lambda _: 1, False, id="conv-chan-offset"),
    pytest.param(linear_att_conv_and_silu_paged, "state_layout", lambda _: 2, False, id="decode-state-layout"),
    pytest.param(linear_att_conv_and_silu_paged, "chan_offset", lambda _: 1, False, id="decode-chan-offset"),
    pytest.param(
        conv1d_and_silu_prefill_paged, "chan_offset", lambda _: 576, True, id="merged-conv-chan-offset-overflow"
    ),
    pytest.param(
        conv1d_and_silu_prefill_paged, "chan_offset", lambda _: 1, True, id="merged-conv-chan-offset-misaligned"
    ),
    pytest.param(
        linear_att_conv_and_silu_paged, "chan_offset", lambda _: 576, True, id="merged-decode-chan-offset-overflow"
    ),
    pytest.param(
        linear_att_conv_and_silu_paged, "chan_offset", lambda _: 1, True, id="merged-decode-chan-offset-misaligned"
    ),
    pytest.param(
        recurrent_gated_delta_rule_prefill_paged, "starts", lambda value: value.long(), False, id="ssm-starts-long"
    ),
    pytest.param(
        recurrent_gated_delta_rule_prefill_paged, "initial", lambda value: value.float(), False, id="ssm-initial-float"
    ),
    pytest.param(
        recurrent_gated_delta_rule_prefill_paged, "indices", lambda value: value.cpu(), False, id="ssm-indices-cpu"
    ),
    pytest.param(
        recurrent_gated_delta_rule_prefill_paged, "starts", lambda value: value[:1], False, id="ssm-starts-short"
    ),
    pytest.param(
        recurrent_gated_delta_rule_prefill_paged, "num_value_heads", lambda _: 4097, False, id="ssm-num-value-heads"
    ),
    pytest.param(
        recurrent_gated_delta_rule_prefill_paged,
        "indices",
        lambda _: torch.ones(1, 2, dtype=torch.int32, device="npu"),
        False,
        id="ssm-indices-narrow",
    ),
    pytest.param(
        recurrent_gated_delta_rule_prefill_paged,
        "indices",
        lambda _: torch.ones(1, 4, dtype=torch.int32, device="npu").expand(2, 4),
        False,
        id="ssm-indices-expanded",
    ),
    # C=6 width with a padded row stride. Keep two rows so the view is
    # non-contiguous; prefill requires an exact {C,1} row stride.
    pytest.param(
        recurrent_gated_delta_rule_prefill_paged,
        "indices",
        lambda _: torch.zeros(2, 7, dtype=torch.int32, device="npu").as_strided((2, 6), (7, 1)),
        False,
        id="ssm-indices-padded-stride",
    ),
]


@pytest.mark.parametrize("dtype,state_dtype", DTYPE_PAIRS)
@pytest.mark.parametrize("kd,vd", GEOMETRIES)
def test_prefill(runtime, dtype, state_dtype, kd, vd):
    check_case(runtime, dtype, state_dtype, [1, 0, 65, 3, 7], kd=kd, vd=vd)


@pytest.mark.parametrize("length", [512, 1024, 4096], ids=lambda x: f"len{x}")
def test_prefill_long(runtime, length):
    check_case(runtime, torch.bfloat16, torch.float32, [length, 1], kh=1, vh=3)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32], ids=_dtype_id)
def test_prefill_layout2(runtime, dtype):
    check_case_layout2(runtime, dtype, kd=16, vd=64)


def test_verify_span(runtime):
    check_verify_span(runtime)


@pytest.mark.parametrize("dtype,columns,span", WIDENED_SSM_CASES)
def test_non_spec_widened_ssm(runtime, dtype, columns, span):
    check_non_spec_widened_ssm(runtime, dtype, columns, span)


@pytest.mark.parametrize("dtype,span,offset", VERIFY_LAYOUT2_CASES)
def test_verify_layout2(runtime, dtype, span, offset):
    check_verify_layout2(runtime, dtype, span, offset)


def test_compact_conv_prefill(runtime):
    check_compact_conv_prefill(runtime, torch.bfloat16)


def test_prefill_fp32_gates(runtime):
    check_case(runtime, torch.bfloat16, torch.float32, [1, 0, 65, 3, 7], fp32_gates=True)


@pytest.mark.parametrize("function,name,bad_value,merged", _REJECTION_CASES)
def test_descriptor_rejections(runtime, function, name, bad_value, merged):
    x = torch.zeros(2, 192, dtype=torch.bfloat16, device="npu")
    conv = torch.ones(3, 3, 192, dtype=x.dtype, device="npu")
    weight = torch.ones(192, 4, dtype=x.dtype, device="npu")
    q = torch.zeros(2, 64, dtype=x.dtype, device="npu")
    gates = torch.zeros(2, 1, dtype=x.dtype, device="npu")
    state = torch.ones(3, 1, 64, 64, dtype=torch.float32, device="npu")
    ids = torch.ones(1, dtype=torch.int32, device="npu")
    starts = torch.tensor([0, 2], dtype=torch.int32, device="npu")
    initial = torch.zeros(1, dtype=torch.int32, device="npu")
    # Widened [B, C=3] conv table; conv prefill takes 2D indices only.
    locs = torch.tensor([[1, 0, 3]], dtype=torch.int32, device="npu")
    conv_args = dict(
        rt=runtime,
        input=x,
        state=conv,
        weight=weight,
        output=torch.empty_like(x),
        indices=locs,
        starts=starts,
        initial=initial,
    )
    decode_args = dict(
        rt=runtime,
        mix_qkv=x,
        conv_state=conv,
        weight=weight,
        output=torch.empty_like(x),
        state_indices=ids,
    )
    ssm_args = dict(
        rt=runtime,
        query=q,
        key=q,
        value=q,
        beta=gates,
        g=gates,
        state=state,
        out=torch.empty_like(q),
        indices=ids,
        starts=starts,
        initial=initial,
        num_key_heads=1,
        num_value_heads=1,
        k_dim=64,
        v_dim=64,
    )
    # Interleaved [3, 3, 3*192] SD pool: valid layout-2 descriptor whose
    # chan_offset bounds/misalignment are still rejectable in both paths.
    merged_pool = torch.ones(3, 3, 576, dtype=x.dtype, device="npu")
    kwargs_by_function = {
        conv1d_and_silu_prefill_paged: conv_args,
        linear_att_conv_and_silu_paged: decode_args,
        recurrent_gated_delta_rule_prefill_paged: ssm_args,
    }
    kwargs = dict(kwargs_by_function[function])
    if merged and function is conv1d_and_silu_prefill_paged:
        kwargs = dict(kwargs, state=merged_pool, state_layout=2)
    elif merged:
        kwargs = dict(kwargs, conv_state=merged_pool, state_layout=2)
    kwargs[name] = bad_value(kwargs.get(name))
    before_conv, before_state = conv.clone(), state.clone()
    before_merged = merged_pool.clone()
    with pytest.raises((RuntimeError, ValueError)):
        function(**kwargs)
    assert torch.equal(conv, before_conv), "rejected call changed Conv state"
    assert torch.equal(state, before_state), "rejected call changed SSM state"
    assert torch.equal(merged_pool, before_merged), "rejected call changed interleaved state"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
