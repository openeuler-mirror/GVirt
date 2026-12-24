#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is free software: you can hope it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ==============================================================================
"""Perf bench for the GDN/KDA paged recurrent outer-product chain, meant to be
run under msprof:

    msprof python tests/perf/recurrent_gated_delta_rule.py -T 10

All inputs are built up front (random data, no accuracy reference), then the
script sleeps past the msprof delay so only recurrent kernel launches land
inside the capture window. No checks, no syncs, no prints between launches.

The work set is single-head-centric: decode cases span one head / one token up
to a many-token step, prefill cases use long spans so the per-token state
update (the delta^k outer product + accumulate) dominates each task. The GDN
and KDA variants are both covered (the outer-product Mul/Add pair is shared
skeleton), in decode and prefill.

For before/after comparisons, run this script on the baseline and the changed
tree with identical flags, export both timelines, and compare the
recurrent_gated_* kernel AIV Task Durations per shape.
"""

import argparse
import time

import torch
import torch_npu  # noqa: F401

from xlite._C import (
    Runtime,
    recurrent_gated_delta_rule_kda_paged,
    recurrent_gated_delta_rule_kda_prefill_paged,
    recurrent_gated_delta_rule_paged,
    recurrent_gated_delta_rule_prefill_paged,
)

SCRIPT_START_TIME = time.time()

NORM_EPS = 1e-6
LOWER_BOUND = -5.0

# Decode work set: (batch, kh, vh, kd, vd). batch = tokens in the decode step;
# single-head rows keep one task per token so the whole per-token chain
# (decay, matvec, outer product, matvec) is serial in one AIV block.
DECODE_WORK = [
    (1, 1, 1, 128, 128),  # single head, single token: pure per-token chain
    (64, 1, 1, 128, 128),  # single head, 64 tokens: chain x64 across blocks
    (8, 8, 8, 128, 128),  # GLM-ish TP shard geometry
    (4, 2, 4, 64, 128),  # grouped heads, short-k row stride
]

# Prefill work set: (tokens, kh, vh, kd, vd). One long segment per page so each
# (head, v-tile) task iterates the whole span: the outer-product pair runs
# tokens x (kd/64) x (vd/64) times inside one task.
PREFILL_WORK = [
    (512, 1, 1, 128, 128),  # single head: 512 outer-product iterations x4
    (2048, 1, 1, 128, 128),  # long span, single head
    (512, 2, 2, 128, 128),
    (512, 1, 1, 64, 64),  # kDim=64: row stride degenerates to contiguous
]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "-T",
        "--time",
        type=int,
        default=10,
        help="Time in seconds to wait for before firing the kernel calls; should match msprof --delay "
        "(a 0.5s margin is added on top). Default: 10",
    )
    parser.add_argument(
        "-N", "--num-duplicates", type=int, default=3, help="Number of times to duplicate the work set (default: 3)"
    )
    parser.add_argument(
        "--decode-work",
        type=int,
        nargs="*",
        default=None,
        help="Flat decode work set: groups of 5 (batch, kh, vh, kd, vd). Default: the built-in decode work set",
    )
    parser.add_argument(
        "--prefill-work",
        type=int,
        nargs="*",
        default=None,
        help="Flat prefill work set: groups of 5 (tokens, kh, vh, kd, vd). Default: the built-in prefill work set",
    )
    args = parser.parse_args()

    def to_work(flat, name):
        if flat is None:
            return None
        if len(flat) % 5 != 0 or any(v <= 0 for v in flat):
            raise SystemExit(f"[FATAL] --{name}-work needs positive values in groups of 5")
        return [tuple(flat[i : i + 5]) for i in range(0, len(flat), 5)]

    args.decode = to_work(args.decode_work, "decode") or list(DECODE_WORK)
    args.prefill = to_work(args.prefill_work, "prefill") or list(PREFILL_WORK)
    return args


def build_state(num_pages, vh, vd, kd):
    # Plain contiguous [P, Hv, V, K] fp32 state (the tests use the same layout
    # via a plain tensor for the non-strided contract).
    return torch.randn(num_pages, vh, vd, kd, dtype=torch.float32, device="npu") * 0.05


def build_kda_decode(batch, kh, vh, kd, vd, rt):
    q = torch.randn(batch, kh * kd, dtype=torch.bfloat16, device="npu")
    k = torch.randn(batch, kh * kd, dtype=torch.bfloat16, device="npu")
    v = (torch.randn(batch, vh * vd, device="cpu") * 0.1).to("npu", torch.bfloat16)
    beta = (torch.randn(batch, vh, device="cpu") * 2).to("npu", torch.bfloat16)
    gate = (torch.randn(batch, kh * kd, device="cpu") * 2).to("npu", torch.bfloat16)
    a_log = (torch.randn(kh, device="cpu") * 0.5).to("npu", torch.float32)
    dt_bias = (torch.randn(kh * kd, device="cpu") * 0.5).to("npu", torch.float32)
    state = build_state(4, vh, vd, kd)
    out = torch.empty(batch, vh * vd, dtype=torch.bfloat16, device="npu")
    indices = torch.tensor([1] * batch, dtype=torch.int32, device="npu")
    scale = 1.0 / (kd**0.5)

    def fire():
        recurrent_gated_delta_rule_kda_paged(
            rt, q, k, v, beta, gate, a_log, dt_bias, state, out, indices, kh, vh, kd, vd, scale, LOWER_BOUND, NORM_EPS
        )

    return fire


def build_kda_prefill(tokens, kh, vh, kd, vd, rt):
    q = torch.randn(tokens, kh * kd, dtype=torch.bfloat16, device="npu")
    k = torch.randn(tokens, kh * kd, dtype=torch.bfloat16, device="npu")
    v = (torch.randn(tokens, vh * vd, device="cpu") * 0.1).to("npu", torch.bfloat16)
    beta = (torch.randn(tokens, vh, device="cpu") * 2).to("npu", torch.bfloat16)
    gate = (torch.randn(tokens, kh * kd, device="cpu") * 2).to("npu", torch.bfloat16)
    a_log = (torch.randn(kh, device="cpu") * 0.5).to("npu", torch.float32)
    dt_bias = (torch.randn(kh * kd, device="cpu") * 0.5).to("npu", torch.float32)
    state = build_state(4, vh, vd, kd)
    out = torch.empty(tokens, vh * vd, dtype=torch.bfloat16, device="npu")
    indices = torch.tensor([1], dtype=torch.int32, device="npu")
    starts = torch.tensor([0, tokens], dtype=torch.int32, device="npu")
    initial = torch.tensor([0], dtype=torch.int32, device="npu")
    scale = 1.0 / (kd**0.5)

    def fire():
        recurrent_gated_delta_rule_kda_prefill_paged(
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
            LOWER_BOUND,
            NORM_EPS,
        )

    return fire


def build_gdn_decode(batch, kh, vh, kd, vd, rt):
    q = torch.randn(batch, kh * kd, dtype=torch.bfloat16, device="npu")
    k = torch.randn(batch, kh * kd, dtype=torch.bfloat16, device="npu")
    v = (torch.randn(batch, vh * vd, device="cpu") * 0.1).to("npu", torch.bfloat16)
    # GDN takes preprocessed gates: beta in (0, 1), g = negative log decay.
    beta = torch.rand(batch, vh, device="cpu").to("npu", torch.bfloat16)
    g = (-torch.rand(batch, vh, device="cpu")).to("npu", torch.bfloat16)
    state = build_state(4, vh, vd, kd)
    out = torch.empty(batch, vh * vd, dtype=torch.bfloat16, device="npu")
    indices = torch.tensor([1] * batch, dtype=torch.int32, device="npu")

    def fire():
        recurrent_gated_delta_rule_paged(rt, q, k, v, beta, g, state, out, indices, kh, vh, kd, vd)

    return fire


def build_gdn_prefill(tokens, kh, vh, kd, vd, rt):
    q = torch.randn(tokens, kh * kd, dtype=torch.bfloat16, device="npu")
    k = torch.randn(tokens, kh * kd, dtype=torch.bfloat16, device="npu")
    v = (torch.randn(tokens, vh * vd, device="cpu") * 0.1).to("npu", torch.bfloat16)
    beta = torch.rand(tokens, vh, device="cpu").to("npu", torch.bfloat16)
    g = (-torch.rand(tokens, vh, device="cpu")).to("npu", torch.bfloat16)
    state = build_state(4, vh, vd, kd)
    out = torch.empty(tokens, vh * vd, dtype=torch.bfloat16, device="npu")
    indices = torch.tensor([1], dtype=torch.int32, device="npu")
    starts = torch.tensor([0, tokens], dtype=torch.int32, device="npu")
    initial = torch.tensor([0], dtype=torch.int32, device="npu")

    def fire():
        recurrent_gated_delta_rule_prefill_paged(
            rt=rt,
            query=q,
            key=k,
            value=v,
            beta=beta,
            g=g,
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

    return fire


def main(wait_time, decode_work, prefill_work, num_duplicates):
    cases = []
    for batch, kh, vh, kd, vd in decode_work:
        cases.append(build_kda_decode(batch, kh, vh, kd, vd, RT))
        cases.append(build_gdn_decode(batch, kh, vh, kd, vd, RT))
    for tokens, kh, vh, kd, vd in prefill_work:
        cases.append(build_kda_prefill(tokens, kh, vh, kd, vd, RT))
        cases.append(build_gdn_prefill(tokens, kh, vh, kd, vd, RT))

    time_delta = wait_time + 0.5 - (time.time() - SCRIPT_START_TIME)
    if time_delta > 0:
        time.sleep(time_delta)

    print(f"[INFO] Firing {len(cases)} recurrent kernel calls (kda/gdn x decode/prefill, x{num_duplicates})...")
    t0 = time.time_ns()
    for fire in cases:
        for _ in range(num_duplicates):
            fire()
    torch.npu.synchronize()
    t1 = time.time_ns()
    print(f"[INFO] Done. Total time: {(t1 - t0) / 1000:.3f} us")


if __name__ == "__main__":
    args = parse_args()
    RT = Runtime(0, size=500)
    torch.npu.set_device(0)
    main(wait_time=args.time, decode_work=args.decode, prefill_work=args.prefill, num_duplicates=args.num_duplicates)
