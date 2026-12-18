#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is free software: you can hope it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ==============================================================================
"""Perf bench for the hc_act NPU kernel, meant to be run under msprof:

    msprof --delay=8 --duration=5 python tests/perf/hc_act.py -T 10

All inputs are built up front (random data, no accuracy reference), then the
script sleeps past the msprof delay so only hc_act kernel launches land inside
the capture window. No checks, no syncs, no prints between launches.

The default work set spans hc_act's regimes: gate-only token counts around the
8-AIV grid and far above it (single-pass vs grid-stride ping-pong), the merge
hidden dims (256 small, 4096 the model config at the UB boundary), and the head
mode (pre-only). The gate (preSum=0 via hc_split_sinkhorn) and merge (preSum=1
via hc_act) entry points are both covered.

For the dav_c310 VF-chain before/after (issue #47 T4): run this script on the
baseline (membase chain) tree and on the VF tree with identical flags, export
both timelines (msprof.py export timeline -dir=<PROF>), and compare the
hc_act_float kernel durations and veccore busy time per shape.

Examples:

    # defaults (gate + merge + head, full default work set)
    msprof --delay=8 --duration=5 python tests/perf/hc_act.py

    # custom shapes: token counts paired with hidden dims (merge I/O)
    msprof --delay=8 --duration=5 python tests/perf/hc_act.py -M 2 8 16384 -H 256 4096 4096

    # gate-only (preSum=0, hc_split_sinkhorn entry)
    msprof --delay=8 --duration=5 python tests/perf/hc_act.py --gate-only

    # head mode (pre-only sigmoid + merge)
    msprof --delay=8 --duration=5 python tests/perf/hc_act.py --head-only
"""

import argparse
import time

import torch
import torch_npu  # noqa: F401

from xlite._C import Runtime, hc_act, hc_split_sinkhorn

SCRIPT_START_TIME = time.time()

HC_MULT = 4
MIX_HC = (2 + HC_MULT) * HC_MULT  # 24
SINKHORN_ITERS = 20
EPS = 1e-6

# (num_tokens, hidden): merge I/O dims paired with token counts. hidden=256 is
# the small-merge regime, 4096 the DeepSeek-V4 model config at the UB boundary
# (169.5KB of 192KB per AIV block); token counts span single-pass (<=8 blocks)
# and grid-stride ping-pong territory (16384 tokens / 8 AIV = 2048 iterations).
DEFAULT_WORK = [
    (2, 256),  # tiny: single VF chain per block, ping-pong across curr
    (8, 256),  # one token per AIV block (single-pass grid)
    (64, 256),  # grid-stride ping-pong
    (16384, 256),  # many tokens: gate chain repeated 2048x per block
    (2, 4096),  # real merge hidden, few tokens
    (8, 4096),  # one token per AIV block at the model config
    (256, 4096),  # merge + grid-stride ping-pong
    (4096, 4096),  # full model-serving regime (b*s in a decode batch)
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
        "-M",
        "--num-tokens",
        type=int,
        nargs="*",
        default=None,
        help="Token count(s); zipped pairwise with --hidden-dims to form the work set "
        "(both must be given, with equal lengths). Default: the built-in work set",
    )
    parser.add_argument(
        "-H",
        "--hidden-dims",
        type=int,
        nargs="*",
        default=None,
        help="Hidden dim(s); zipped pairwise with --num-tokens (see above)",
    )
    parser.add_argument(
        "--gate-only",
        action="store_true",
        help="Bench the preSum=0 split path (hc_split_sinkhorn: gate chain only, no merge I/O)",
    )
    parser.add_argument(
        "--head-only",
        action="store_true",
        help="Bench the head mode (hc_head: pre-only sigmoid chain + merge, no post/comb/Sinkhorn)",
    )
    parser.add_argument(
        "-N", "--num-duplicates", type=int, default=3, help="Number of times to duplicate the work set (default: 3)"
    )
    args = parser.parse_args()

    if (args.num_tokens is None) != (args.hidden_dims is None):
        raise SystemExit("[FATAL] --num-tokens and --hidden-dims must be specified together")
    if args.num_tokens is not None:
        if len(args.num_tokens) != len(args.hidden_dims):
            raise SystemExit(
                f"[FATAL] --num-tokens ({len(args.num_tokens)} entries) and "
                f"--hidden-dims ({len(args.hidden_dims)} entries) must have the same length"
            )
        if any(m <= 0 for m in args.num_tokens) or any(h <= 0 for h in args.hidden_dims):
            raise SystemExit("[FATAL] token counts and hidden dims must be positive")
        args.work = list(zip(args.num_tokens, args.hidden_dims))
    else:
        args.work = list(DEFAULT_WORK)
    return args


def build_case(num_tokens, hidden, mode):
    """Build one (entry_fn, args) bench case.

    mode: "merge" (hc_act, preSum=1), "gate" (hc_split_sinkhorn, preSum=0,
    hidden ignored), or "head" (hc_act with hcBase.numel()==hcMult head
    detection, mixes [n, hcMult]).
    """
    if mode == "gate":
        mixes = (torch.randn(num_tokens, MIX_HC, dtype=torch.float32) * 20.0).npu()
        hc_scale = torch.randn(3, dtype=torch.float32).npu()
        hc_base = torch.randn(MIX_HC, dtype=torch.float32).npu()
        pre = torch.empty(num_tokens, HC_MULT, dtype=torch.float32).npu()
        post = torch.empty(num_tokens, HC_MULT, dtype=torch.float32).npu()
        comb = torch.empty(num_tokens, HC_MULT * HC_MULT, dtype=torch.float32).npu()

        def fire():
            hc_split_sinkhorn(rt, mixes, hc_scale, hc_base, pre, post, comb, HC_MULT, EPS, SINKHORN_ITERS)

        return fire
    if mode == "head":
        mixes = (torch.randn(num_tokens, HC_MULT, dtype=torch.float32) * 20.0).npu()
        hc_scale = torch.randn(1, dtype=torch.float32).npu()
        hc_base = torch.randn(HC_MULT, dtype=torch.float32).npu()  # numel == hcMult -> head
    else:
        mixes = (torch.randn(num_tokens, MIX_HC, dtype=torch.float32) * 20.0).npu()
        hc_scale = torch.randn(3, dtype=torch.float32).npu()
        hc_base = torch.randn(MIX_HC, dtype=torch.float32).npu()
    post = torch.empty(num_tokens, HC_MULT, dtype=torch.float32).npu() if mode != "head" else None
    comb = torch.empty(num_tokens, HC_MULT * HC_MULT, dtype=torch.float32).npu() if mode != "head" else None
    # post/comb must be real tensors in head mode too (pybind signature), the
    # kernel skips them.
    if mode == "head":
        post = torch.empty(num_tokens, HC_MULT, dtype=torch.float32).npu()
        comb = torch.empty(num_tokens, HC_MULT * HC_MULT, dtype=torch.float32).npu()
    x_resid = (torch.randn(num_tokens, HC_MULT, hidden, dtype=torch.bfloat16) * 10.0).npu()
    y_out = torch.empty(num_tokens, hidden, dtype=torch.bfloat16).npu()

    def fire():
        hc_act(rt, mixes, hc_scale, hc_base, post, comb, HC_MULT, EPS, SINKHORN_ITERS, x_resid=x_resid, output=y_out)

    return fire


def main(wait_time, work, mode, num_duplicates):
    if mode == "gate":
        cases = [build_case(num_tokens, hidden, "gate") for num_tokens, hidden in work]
    elif mode == "head":
        cases = [build_case(num_tokens, hidden, "head") for num_tokens, hidden in work]
    else:
        cases = [build_case(num_tokens, hidden, "merge") for num_tokens, hidden in work]

    time_delta = wait_time + 0.5 - (time.time() - SCRIPT_START_TIME)
    if time_delta > 0:
        time.sleep(time_delta)

    print(f"[INFO] Firing {len(cases)} hc_act kernel calls (mode={mode}, x{num_duplicates})...")
    t0 = time.time_ns()
    for fire in cases:
        for _ in range(num_duplicates):
            fire()
    torch.npu.synchronize()
    t1 = time.time_ns()
    print(f"[INFO] Done. Total time: {(t1 - t0) / 1000:.3f} us")


if __name__ == "__main__":
    args = parse_args()
    mode = "gate" if args.gate_only else ("head" if args.head_only else "merge")
    rt = Runtime(0, size=500)
    torch.npu.set_device(0)
    main(wait_time=args.time, work=args.work, mode=mode, num_duplicates=args.num_duplicates)
