#!/usr/bin/env python3
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
"""Optional vllm-ascend integration: native GLM prefill -> xlite decode.

Run in the serving environment with both packages on PYTHONPATH. This checks
real FLA-produced state, not a state manufactured by an xlite reference kernel.
It does not load model weights or establish full-model correctness.

The native causal_conv1d update treats its activation argument as an in/out
buffer (fla_npu overwrites it with the result), so every reference call gets a
clone and the original rows stay available for the xlite side of the check.
"""

import argparse
from types import SimpleNamespace

import torch
import torch_npu  # noqa: F401

from xlite._C import (
    Runtime,
    conv1d_and_silu_prefill_paged,
    linear_att_conv_and_silu_paged,
    recurrent_gated_delta_rule_kda_paged,
    recurrent_gated_delta_rule_kda_prefill_paged,
)


def random_input(*shape):
    return torch.randn(shape, device="npu", dtype=torch.bfloat16) * 0.1


def check_handoff(rt, heads, state_dtype, rows):
    # Import the optional native reference only after device/context selection.
    from vllm_ascend.models.glm5next.ops.causal_conv1d import causal_conv1d
    from vllm_ascend.models.glm5next.ops.kda import chunk_kda, recurrent_kda

    torch.manual_seed(42)
    dim, tokens, pages = 128, 72, 5
    channels = heads * dim
    ids = torch.tensor([3, 1], device="npu", dtype=torch.int32)
    starts = torch.tensor([0, 65, tokens], device="npu", dtype=torch.int32)
    bounds = torch.tensor([0, 1, 2], device="npu", dtype=torch.int32)
    pitch = heads * dim * dim + 128
    raw = torch.zeros(pages * pitch, device="npu", dtype=state_dtype)
    state = raw.as_strided((pages, heads, dim, dim), (pitch, dim * dim, dim, 1))
    a_log = torch.zeros(heads, device="npu")
    dt_bias = torch.zeros(channels, device="npu")
    metadata = SimpleNamespace(
        keep_meta=None,
        cu_seqlens_host=(0, 65, tokens),
        cu_seqlens_kern=None,
        chunk_indices_chunk64_host=(0, 0, 0, 1, 1, 0),
    )
    q, k, v = [random_input(1, tokens, heads, dim) for _ in range(3)]
    prefill = chunk_kda(
        q,
        k,
        v,
        random_input(1, tokens, heads, dim),
        random_input(1, tokens, heads),
        state,
        ids,
        torch.zeros(2, device="npu", dtype=torch.bool),
        metadata,
        a_log,
        dt_bias,
        -5.0,
    )
    torch.npu.synchronize()
    assert torch.isfinite(prefill).all()
    saved = raw.cpu().clone()
    expected_state = state.clone()
    q, k, v = [random_input(1, 2, heads, dim) for _ in range(3)]
    gate, beta = random_input(1, 2, heads, dim), random_input(1, 2, heads)
    expected = recurrent_kda(
        q,
        k,
        v,
        gate,
        beta,
        expected_state,
        bounds,
        ids[:, None],
        a_log,
        dt_bias,
        -5.0,
    )
    output = torch.empty(2, channels, device="npu", dtype=q.dtype)
    torch.npu.synchronize()
    recurrent_gated_delta_rule_kda_paged(
        rt,
        q.reshape(2, channels),
        k.reshape(2, channels),
        v.reshape(2, channels),
        beta[0],
        gate[0].reshape(2, channels),
        a_log,
        dt_bias,
        state,
        output,
        ids,
        heads,
        heads,
        dim,
        dim,
        dim**-0.5,
        -5.0,
        1e-6,
    )
    torch.testing.assert_close(output.cpu(), expected.reshape(2, channels).cpu(), rtol=0.035, atol=0.002)
    # Bound state error separately from BF16 output error. A failure here is a
    # diagnostic finding, not proof that any particular rounding step caused it.
    actual, reference = state.cpu().float(), expected_state.cpu().float()
    error = actual - reference
    print(
        "STATE ERROR",
        heads,
        state_dtype,
        rows,
        "max",
        error.abs().max().item(),
        "rms_ratio",
        (error.square().mean().sqrt() / reference.square().mean().sqrt().clamp_min(1e-8)).item(),
        flush=True,
    )
    assert error.square().mean().sqrt() <= 0.01 * reference.square().mean().sqrt() + 1e-6
    assert error.abs().max() <= 0.005
    saved_state = saved.as_strided(state.shape, state.stride())
    torch.testing.assert_close(state[[0, 2, 4]].cpu(), saved_state[[0, 2, 4]], rtol=0, atol=0)
    for page in range(pages):
        torch.testing.assert_close(
            raw[page * pitch + heads * dim * dim : (page + 1) * pitch].cpu(),
            saved[page * pitch + heads * dim * dim : (page + 1) * pitch],
            rtol=0,
            atol=0,
        )

    # Verify two tokens per request directly after the native prefill. Read
    # column zero and publish both snapshots, including the draft column.
    state.copy_(saved_state.to(device="npu"))
    expected_state = state.clone()
    q, k, v = [random_input(1, 4, heads, dim) for _ in range(3)]
    gate, beta = random_input(1, 4, heads, dim), random_input(1, 4, heads)
    verify_starts = torch.tensor([0, 2, 4], device="npu", dtype=torch.int32)
    slots = torch.tensor([[3, 4], [1, 2]], device="npu", dtype=torch.int32)
    accepted = torch.ones(2, device="npu", dtype=torch.int32)
    expected = recurrent_kda(
        q,
        k,
        v,
        gate,
        beta,
        expected_state,
        verify_starts,
        slots,
        a_log,
        dt_bias,
        -5.0,
        accepted,
    )
    output = torch.empty(4, channels, device="npu", dtype=q.dtype)
    # Widened [B, C=6] rows: col 0 = read page, cols 1..2 = the two verify
    # snapshots per request, col C-3 = conv page (mirrors col 0), cols
    # C-2/C-1 = conv window (unused here).
    table = torch.zeros(2, 6, dtype=torch.int32, device="npu")
    table[:, 0], table[:, 1], table[:, 2] = ids, slots[:, 0], slots[:, 1]
    table[:, 3] = ids
    initial = torch.ones(2, device="npu", dtype=torch.int32)
    torch.npu.synchronize()
    recurrent_gated_delta_rule_kda_prefill_paged(
        rt,
        q.reshape(4, channels),
        k.reshape(4, channels),
        v.reshape(4, channels),
        beta[0],
        gate[0].reshape(4, channels),
        a_log,
        dt_bias,
        state,
        output,
        table,
        verify_starts,
        initial,
        heads,
        heads,
        dim,
        dim,
        dim**-0.5,
        -5.0,
        1e-6,
    )
    torch.testing.assert_close(output.cpu(), expected.reshape(4, channels).cpu(), rtol=0.035, atol=0.002)
    actual, reference = state.cpu().float(), expected_state.cpu().float()
    error = actual - reference
    print(
        "STATE ERROR",
        heads,
        state_dtype,
        rows,
        "max",
        error.abs().max().item(),
        "rms_ratio",
        (error.square().mean().sqrt() / reference.square().mean().sqrt().clamp_min(1e-8)).item(),
        flush=True,
    )
    assert error.square().mean().sqrt() <= 0.01 * reference.square().mean().sqrt() + 1e-6
    assert error.abs().max() <= 0.005
    assert torch.count_nonzero(state[0]) == 0

    conv_pitch = rows * 3 * channels + 128
    storage = torch.zeros(pages * conv_pitch, device="npu", dtype=torch.bfloat16)
    conv = storage.as_strided((pages, rows, 3 * channels), (conv_pitch, 3 * channels, 1))
    weight = random_input(4, 3 * channels)
    prefill = causal_conv1d(
        random_input(tokens, 3 * channels),
        weight,
        conv,
        starts,
        ids,
        run_mode=0,
        initial_state_mode=torch.zeros(2, device="npu", dtype=torch.int32),
    )
    torch.npu.synchronize()
    assert torch.isfinite(prefill).all()
    before = storage.cpu().clone()
    reference_conv = conv.clone()
    x = random_input(2, 3 * channels)
    # The native update overwrites its x argument with the result; pass a clone.
    expected = causal_conv1d(x.clone(), weight, reference_conv, bounds, ids, run_mode=1)
    for stream in range(3):
        channel_slice = slice(stream * channels, (stream + 1) * channels)
        xs = x[:, channel_slice].contiguous()
        ws = weight[:, channel_slice].T.contiguous()
        out = torch.empty_like(xs)
        # Runtime owns a separate stream. Finish preparing copies before launch.
        torch.npu.synchronize()
        linear_att_conv_and_silu_paged(
            rt,
            xs,
            conv,
            ws,
            out,
            ids,
            state_layout=2,
            chan_offset=stream * channels,
        )
        torch.testing.assert_close(out.cpu(), expected[:, channel_slice].cpu(), rtol=0.035, atol=0.002)
    torch.testing.assert_close(conv.cpu(), reference_conv.cpu(), rtol=0, atol=0)
    expected_storage = before.clone()
    expected_storage.as_strided(conv.shape, conv.stride()).copy_(reference_conv.cpu())
    torch.testing.assert_close(storage.cpu(), expected_storage, rtol=0, atol=0)
    if rows == 4:
        storage.copy_(before.to(device="npu"))
        reference_conv = conv.clone()
        x = random_input(4, 3 * channels)
        # Same in/out contract as above: pass a clone, keep the original rows.
        expected = causal_conv1d(
            x.clone(),
            weight,
            reference_conv,
            verify_starts,
            ids,
            run_mode=1,
            num_accepted_tokens=accepted,
        )
        locs = torch.tensor([[3, 0, 0, 3, 0, 4], [1, 0, 0, 1, 0, 4]], device="npu", dtype=torch.int32)
        for stream in range(3):
            channel_slice = slice(stream * channels, (stream + 1) * channels)
            xs = x[:, channel_slice].contiguous()
            ws = weight[:, channel_slice].T.contiguous()
            out = torch.empty_like(xs)
            torch.npu.synchronize()
            conv1d_and_silu_prefill_paged(
                rt=rt,
                input=xs,
                state=conv,
                weight=ws,
                output=out,
                indices=locs,
                starts=verify_starts,
                initial=initial,
                state_layout=2,
                chan_offset=stream * channels,
            )
            torch.testing.assert_close(out.cpu(), expected[:, channel_slice].cpu(), rtol=0.035, atol=0.002)
        expected_storage = before.clone()
        expected_storage.as_strided(conv.shape, conv.stride()).copy_(reference_conv.cpu())
        torch.testing.assert_close(storage.cpu(), expected_storage, rtol=0, atol=0)
    print(
        f"PASS native -> xlite: heads={heads}, state={state_dtype}, conv_rows={rows}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--heads", type=int, nargs="+", default=[8, 32, 64])
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    # xlite context must precede every NPU tensor allocation.
    rt = Runtime(args.device, size=64)
    for heads in args.heads:
        for dtype in (torch.float32, torch.bfloat16):
            for rows in (3, 4):
                check_handoff(rt, heads, dtype, rows)


if __name__ == "__main__":
    main()
