#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""Perf bench for the engram_gate NPU kernel, meant to be run under msprof:

    msprof --delay=8 --duration=5 python tests/perf/engram_gate.py -T 10

All inputs are built up front (random data, no accuracy reference), then the
script sleeps past the msprof delay so only engram_gate kernel launches land
inside the capture window. No checks, no syncs, no prints between launches.

The default work set spans the kernel's regimes on bf16 (V4.1 is a w8a8 bf16
model): decode (T=1), prefill (T=8/41), a large decode-ish batch (T=410), and
the V4.1 topology dims (D=5120 with HC=4, plus a small D=128 reduce sanity
shape). Every dim is a multiple of 64 (host contract). The rotated path (a
distinct hidden_residual) is exercised on the D=5120 shapes.

For the dav_c310 VF-chain before/after (issue #47 T4): run this script on the
baseline (membase chain) tree and on the VF tree with identical flags, export
both timelines (msprof.py export timeline -dir=<PROF>), and compare the
engram_gate_bfloat16_t kernel durations and veccore busy time per shape.

Examples:

    # defaults (bf16, full default work set)
    msprof --delay=8 --duration=5 python tests/perf/engram_gate.py

    # custom shapes: token counts paired with (hc_mult, dim) triples
    msprof --delay=8 --duration=5 python tests/perf/engram_gate.py -T 41 -M 1 41 -C 4 4 -H 128 5120
"""

import argparse
import time

import torch
import torch_npu  # noqa: F401

from xlite._C import Runtime, engram_gate

SCRIPT_START_TIME = time.time()

# (num_tokens, hc_mult, dim): one work item per (token, branch) pair, so the
# kernel's grid = num_tokens * hc_mult. Kept small enough that every case's
# inputs fit in device memory at once, built before the delay.
DEFAULT_WORK = [
    (1, 4, 128),  # single token, small reduce-sanity dim
    (8, 4, 128),
    (1, 4, 5120),  # decode, V4.1 hidden
    (8, 4, 5120),  # small prefill
    (41, 4, 5120),  # prefill batch
    (410, 4, 5120),  # large batch (grid 1640)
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
        "-R",
        "--rotated",
        action="store_true",
        help="Pass a distinct hidden_residual (rotated-basis path) instead of aliasing hidden",
    )
    parser.add_argument(
        "-M",
        "--num-tokens",
        type=int,
        nargs="*",
        default=None,
        help="Token count(s); zipped with --hc-mults and --hidden-dims to form the work set "
        "(all three must be given, with equal lengths). Default: the built-in work set",
    )
    parser.add_argument(
        "-C",
        "--hc-mults",
        type=int,
        nargs="*",
        default=None,
        help="hc_mult value(s); zipped with --num-tokens and --hidden-dims (see above)",
    )
    parser.add_argument(
        "-H",
        "--hidden-dims",
        type=int,
        nargs="*",
        default=None,
        help="Hidden dim(s); zipped with --num-tokens and --hc-mults (see above)",
    )
    parser.add_argument(
        "-N", "--num-duplicates", type=int, default=3, help="Number of duplicates per shape (default: 3)"
    )
    args = parser.parse_args()

    counts = (args.num_tokens, args.hc_mults, args.hidden_dims)
    if any(c is None for c in counts):
        if any(c is not None for c in counts):
            raise SystemExit("[FATAL] --num-tokens, --hc-mults and --hidden-dims must be specified together")
        args.work = list(DEFAULT_WORK)
    else:
        if len({len(c) for c in counts}) != 1:
            raise SystemExit(
                "[FATAL] --num-tokens, --hc-mults and --hidden-dims must have the same length "
                f"(got {len(args.num_tokens)}/{len(args.hc_mults)}/{len(args.hidden_dims)})"
            )
        if (
            any(m <= 0 for m in args.num_tokens)
            or any(c <= 0 for c in args.hc_mults)
            or any(h <= 0 for h in args.hidden_dims)
        ):
            raise SystemExit("[FATAL] token counts, hc_mults and hidden dims must be positive")
        if any(h % 64 != 0 for h in args.hidden_dims):
            raise SystemExit("[FATAL] hidden dims must be multiples of 64 (host contract)")
        args.work = list(zip(args.num_tokens, args.hc_mults, args.hidden_dims))
    return args


def build_case(num_tokens, hc_mult, dim, rotated):
    # Small values keep dot in a sane range (mirrors the correctness test).
    hidden = torch.randn(num_tokens, hc_mult, dim, dtype=torch.bfloat16).npu() * 20.0
    kv = torch.randn(num_tokens, (hc_mult + 1) * dim, dtype=torch.bfloat16).npu() * 0.1
    qw = torch.randn(hc_mult, dim, dtype=torch.bfloat16).npu() * 0.1
    kw = torch.randn(hc_mult, dim, dtype=torch.bfloat16).npu() * 0.1
    mask = torch.ones(num_tokens, dtype=torch.int32).npu()
    out = torch.empty(num_tokens, hc_mult, dim, dtype=torch.bfloat16).npu()
    hidden_residual = None
    if rotated:
        hidden_residual = torch.randn(num_tokens, hc_mult, dim, dtype=torch.bfloat16).npu() * 20.0
    return (hidden, kv, qw, kw, mask, out, hidden_residual)


def main(wait_time, work, rotated, num_duplicates):
    cases = [build_case(num_tokens, hc_mult, dim, rotated) for num_tokens, hc_mult, dim in work]

    time_delta = wait_time + 0.5 - (time.time() - SCRIPT_START_TIME)
    if time_delta > 0:
        time.sleep(time_delta)

    mode = "rotated (distinct hidden_residual)" if rotated else "unrotated (hidden_residual aliases hidden)"
    print(f"[INFO] Firing {len(cases)} engram_gate kernel calls ({mode}, {num_duplicates} duplicates each)...")
    t0 = time.time_ns()
    for hidden, kv, qw, kw, mask, out, hidden_residual in cases:
        for _ in range(num_duplicates):
            engram_gate(
                rt,
                hidden,
                kv=kv,
                q_weight=qw,
                k_weight=kw,
                mask=mask,
                out=out,
                hc_mult=hidden.shape[1],
                dim=hidden.shape[2],
                eps=1e-6,
                hidden_residual=hidden_residual,
            )
    torch.npu.synchronize()
    t1 = time.time_ns()
    print(f"[INFO] Done. Total time: {(t1 - t0) / 1000:.3f} us")


if __name__ == "__main__":
    args = parse_args()
    rt = Runtime(0, size=500)
    torch.npu.set_device(0)
    main(wait_time=args.time, work=args.work, rotated=args.rotated, num_duplicates=args.num_duplicates)
