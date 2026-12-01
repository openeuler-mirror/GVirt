#!/usr/bin/env python3
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
"""GLM-5.3-Flash KDA paged recurrent: in-kernel sigmoid gate/beta, per-k decay,
q/k L2-norm, native [P, Hv, V, K] pages, nulls and guards."""

import argparse
import math

import torch
import torch_npu  # noqa: F401

from xlite._C import Runtime, recurrent_gated_delta_rule_kda_paged, recurrent_gated_delta_rule_kda_prefill_paged

NORM_EPS = 1e-6


def l2norm(x):
    # fla l2norm: x * rsqrt(sum(x^2) + eps) along the last dim, fp32.
    return x.float() * torch.rsqrt((x.float() ** 2).sum(-1, keepdim=True) + NORM_EPS)


def torch_ref_refactored(
    b, page, ref_state, kh, vh, kd, vd, k_b, q_b, v_b, beta_b, g1_b, a_log_cpu, dt_bias_cpu, lower_bound, scale, dtype
):
    # In-kernel fp32 math: beta = sigmoid(b); per-k decay (per head h a [kd] row):
    #   g = lowerBound * sigmoid(exp(aLog[h]) * (g1[h] + dtBias[h])); state[h,k,:] *= exp(g)
    # beta_b: [vh] raw; g1_b: [kh, kd] raw gate row group.
    # Kernel reads bf16/fp16-rounded activations from GM; mirror that rounding.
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


def check_case(rt, dtype, state_dtype, batch, kh, vh, kd, vd, lower_bound, scale):
    pages, offset = batch + 4, 32
    logical = vh * vd * kd
    stride = logical + 128
    raw = (torch.randn(offset + pages * stride + 32) * 0.05).to("npu", state_dtype)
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
        q_cpu = torch.randn(batch, kh, kd)
        k_cpu = torch.randn(batch, kh, kd)
        v_cpu = torch.randn(batch, vh, vd) * 0.1
        beta_cpu = torch.randn(batch, vh) * 2  # raw, sigmoid in-kernel
        g1_cpu = torch.randn(batch, kh, kd) * 2  # raw gate, [T, Hk*K]
        a_log_cpu = torch.randn(kh) * 0.5  # fp32 parameter
        dt_bias_cpu = torch.randn(kh, kd) * 0.5  # fp32 parameter
        q = q_cpu.to(dtype).flatten(1).to("npu")  # raw; kernel L2-norms in fp32
        k = k_cpu.to(dtype).flatten(1).to("npu")  # raw; kernel L2-norms in fp32
        v = v_cpu.to(dtype).flatten(1).to("npu")
        beta = beta_cpu.to(dtype).to("npu")
        g1 = g1_cpu.to(dtype).flatten(1).to("npu")
        a_log = a_log_cpu.to("npu", torch.float32)
        dt_bias = dt_bias_cpu.reshape(-1).to("npu", torch.float32)  # [Hk*K] contiguous
        out = torch.full_like(v, float("nan"))
        expected = torch.zeros(v_cpu.shape, dtype=dtype)  # container matches kernel out dtype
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
            rt,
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
        err_page = (actual.float() - reference.float()).abs()
        for b in range(batch):
            page = order[b]
            if page > 0:
                seg = err_page[offset + page * stride : offset + page * stride + logical]
                print(
                    f"  diag b={b} page={page} state err={seg.max().item():.3e} "
                    f"out err={(out.cpu().float()[b] - expected.float()[b].flatten()).abs().max().item():.3e}",
                    flush=True,
                )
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
    print(
        f"PASS {dtype}/{state_dtype}: B={batch} Hk/Hv={kh}/{vh} K/V={kd}/{vd} lb={lower_bound}",
        flush=True,
    )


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
    rt, dtype, state_dtype, seg_lens, kh, vh, kd, vd, lower_bound, scale, null_page=False, widened=False
):
    tokens = sum(seg_lens)
    pages, offset = len(seg_lens) + 4, 32
    logical = vh * vd * kd
    stride = logical + 128
    raw = (torch.randn(offset + pages * stride + 32) * 0.05).to("npu", state_dtype)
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
    starts = torch.tensor([0] + list(torch.cumsum(torch.tensor(seg_lens), 0)), dtype=torch.int32, device="npu")
    # Alternate fresh (initial=0: zero start, page overwritten at commit) and
    # continue (initial=1: keep and update the page's existing content).
    initial = torch.tensor([i % 2 for i in range(len(seg_lens))], dtype=torch.int32, device="npu")
    q_cpu = torch.randn(tokens, kh, kd)
    k_cpu = torch.randn(tokens, kh, kd)
    v_cpu = torch.randn(tokens, vh, vd) * 0.1
    beta_cpu = torch.randn(tokens, vh) * 2  # raw, sigmoid in-kernel
    g1_cpu = torch.randn(tokens, kh, kd) * 2  # raw gate, [T, Hk*K]
    a_log_cpu = torch.randn(kh) * 0.5
    dt_bias_cpu = torch.randn(kh, kd) * 0.5
    q = q_cpu.to(dtype).flatten(1).to("npu")
    k = k_cpu.to(dtype).flatten(1).to("npu")
    v = v_cpu.to(dtype).flatten(1).to("npu")
    beta = beta_cpu.to(dtype).to("npu")
    g1 = g1_cpu.to(dtype).flatten(1).to("npu")
    a_log = a_log_cpu.to("npu", torch.float32)
    dt_bias = dt_bias_cpu.reshape(-1).to("npu", torch.float32)
    out = torch.full((tokens, vh * vd), float("nan"), dtype=dtype, device="npu")
    expected = torch.zeros(tokens, vh, vd, dtype=dtype)
    t = 0
    for r, seg in enumerate(seg_lens):
        page = order[r]
        if seg == 0:
            continue  # empty segment leaves the page untouched
        if page <= 0:
            t += seg  # null page: output stays zero and state is untouched
            continue
        cur = torch.zeros(vh, vd, kd) if initial[r] == 0 else ref_state[page].float().clone()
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
        rt,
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
        q_d = torch.randn(1, kh, kd)
        k_d = torch.randn(1, kh, kd)
        v_d = torch.randn(1, vh, vd) * 0.1
        beta_d = torch.randn(1, vh) * 2
        g1_d = torch.randn(1, kh, kd) * 2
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
            rt,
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
    print(
        f"PASS prefill{' + widened decode' if widened else ''} {dtype}/{state_dtype}: "
        f"segs={seg_lens} Hk/Hv={kh}/{vh} K/V={kd}/{vd}",
        flush=True,
    )


def check_gate_dtype_reject(rt):
    dev = "npu"
    batch, kh, vh, kd, vd = 1, 2, 2, 64, 64
    q = torch.randn(batch, kh * kd, dtype=torch.bfloat16, device=dev)
    k = torch.randn(batch, kh * kd, dtype=torch.bfloat16, device=dev)
    v = torch.randn(batch, vh * vd, dtype=torch.bfloat16, device=dev)
    beta = torch.randn(batch, vh, dtype=torch.bfloat16, device=dev)
    gate = torch.randn(batch, kh * kd, dtype=torch.float16, device=dev)
    a_log = torch.zeros(kh, dtype=torch.float32, device=dev)
    dt_bias = torch.zeros(kh * kd, dtype=torch.float32, device=dev)
    state = torch.zeros(4, vh, vd, kd, dtype=torch.float32, device=dev)
    out = torch.empty(batch, vh * vd, dtype=torch.bfloat16, device=dev)
    indices = torch.tensor([2], dtype=torch.int32, device=dev)
    starts = torch.tensor([0, 1], dtype=torch.int32, device=dev)
    initial = torch.tensor([1], dtype=torch.int32, device=dev)
    scale = 1.0 / math.sqrt(kd)
    for fn, args in (
        (
            recurrent_gated_delta_rule_kda_paged,
            (rt, q, k, v, beta, gate, a_log, dt_bias, state, out, indices, kh, vh, kd, vd, scale, 0.5, NORM_EPS),
        ),
        (
            recurrent_gated_delta_rule_kda_prefill_paged,
            (
                rt,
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
                starts,
                initial,
                kh,
                vh,
                kd,
                vd,
                scale,
                0.5,
                NORM_EPS,
            ),
        ),
    ):
        try:
            fn(*args)
        except RuntimeError as exc:
            assert "gate dtype" in str(exc), str(exc)
        else:
            raise AssertionError(f"{fn.__name__}: gate dtype mismatch was not rejected")
    print("PASS KDA gate dtype rejection", flush=True)


def check_widened_cached_lens_reject(rt):
    dev = "npu"
    batch, kh, vh, kd, vd = 1, 2, 2, 64, 64
    q = torch.randn(batch, kh * kd, dtype=torch.bfloat16, device=dev)
    k = torch.randn(batch, kh * kd, dtype=torch.bfloat16, device=dev)
    v = torch.randn(batch, vh * vd, dtype=torch.bfloat16, device=dev)
    beta = torch.randn(batch, vh, dtype=torch.bfloat16, device=dev)
    gate = torch.randn(batch, kh * kd, dtype=torch.bfloat16, device=dev)
    a_log = torch.zeros(kh, dtype=torch.float32, device=dev)
    dt_bias = torch.zeros(kh * kd, dtype=torch.float32, device=dev)
    state = torch.zeros(4, vh, vd, kd, dtype=torch.float32, device=dev)
    out = torch.empty(batch, vh * vd, dtype=torch.bfloat16, device=dev)
    indices = torch.ones(batch, 5, dtype=torch.int32, device=dev)
    cached = torch.full((batch,), 64, dtype=torch.int32, device=dev)
    before = state.clone()
    try:
        recurrent_gated_delta_rule_kda_paged(
            rt,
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
    except RuntimeError as error:
        assert "unsupported for widened MTP tables" in str(error), str(error)
    else:
        raise AssertionError("KDA widened MTP cached_lens was accepted")
    assert torch.equal(state, before), "rejected KDA call changed state"
    print("PASS KDA widened MTP cached_lens rejection", flush=True)


def run(device):
    torch.npu.set_device(device)
    torch.manual_seed(73)
    rt = Runtime(device, size=64)
    # GLM-5.3-Flash KDA: kh == vh (same head count), kd == vd == head_dim.
    cases = [(3, 2, 2, kd, 64 if kd % 32 else 128) for kd in range(16, 129, 16)]
    cases += [(1, 16, 16, 128, 128), (4, 16, 16, 128, 128)]
    # Grouped vHeads > kHeads: kernel maps kh = h / (vHeads / kHeads).
    cases += [(3, 2, 4, 64, 64), (2, 4, 8, 64, 128)]
    bounds = [(-5.0, None), (0.5, 1.0 / math.sqrt(128))]
    for lower_bound, scale in bounds:
        eff_scale = scale if scale is not None else 1.0
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            for state_dtype in dict.fromkeys((dtype, torch.float32)):
                for case in cases:
                    check_case(rt, dtype, state_dtype, *case, lower_bound, eff_scale)
    # Prefill: packed ragged segments (incl. an empty one) at one geometry,
    # across the dtype/state matrix; kh == vh == 2, kd == vd == 64.
    for lower_bound, scale in bounds:
        eff_scale = scale if scale is not None else 1.0 / math.sqrt(64)
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            for state_dtype in dict.fromkeys((dtype, torch.float32)):
                check_prefill_case(rt, dtype, state_dtype, [3, 1, 5, 2], 2, 2, 64, 64, lower_bound, eff_scale)
        check_prefill_case(rt, torch.bfloat16, torch.float32, [4, 0, 2], 2, 2, 64, 64, 0.5, eff_scale)
        check_prefill_case(rt, torch.bfloat16, torch.float32, [3, 1, 5, 2], 2, 4, 64, 128, 0.5, eff_scale)
        check_prefill_case(rt, torch.bfloat16, torch.float32, [2, 3], 2, 2, 64, 64, 0.5, eff_scale, null_page=True)
        # C=6 non-spec spans 1/2/3: span 2 targets null col2, span 3 exceeds
        # snapshot capacity, and span 1 keeps the live-page alias. Each then
        # decodes through the same widened table without cached_lens.
        for span in (1, 2, 3):
            check_prefill_case(rt, torch.bfloat16, torch.float32, [span], 2, 2, 64, 64, 0.5, eff_scale, widened=True)
    check_gate_dtype_reject(rt)
    check_widened_cached_lens_reject(rt)
    print("PASS KDA safe-gate paged recurrent: all cases", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    run(args.device)
