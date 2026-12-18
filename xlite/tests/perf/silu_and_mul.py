#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""Perf bench for the silu_and_mul NPU kernel, meant to be run under msprof:

    msprof --delay=8 --duration=5 python tests/perf/silu_and_mul.py -T 10

All inputs are built up front (random data, no accuracy reference), then the
script sleeps past the msprof delay so only silu_and_mul kernel launches land
inside the capture window. No checks, no syncs, no prints between launches.

The default work set spans the kernel's regimes on every dtype: small/large
token counts, the fp16/fp32 row-alignment contract dims (issue #38), the bf16
single-segment vs row-split widths (dim 6400 vs 19520, issues #39/#55), and the
hidden-slice budget edge. On fp16/fp32 the bf16-only 19520 split widths are
replaced by the dtype's budget-edge width (19456/9728, issue #40). Use -L to
exercise the SwiGLU clamp arm.

For the dav_c310 VF-chain before/after (issue #47 T4): run this script on the
baseline (membase chain) tree and on the VF tree with identical flags, export
both timelines (msprof.py export timeline -dir=<PROF>), and compare the
silu_and_mul_* kernel durations and veccore busy time per shape.

Examples:

    # defaults (bf16, full default work set)
    msprof --delay=8 --duration=5 python tests/perf/silu_and_mul.py

    # fp16 shapes
    msprof --delay=8 --duration=5 python tests/perf/silu_and_mul.py -D fp16

    # custom shapes: token counts paired with hidden dims
    msprof --delay=8 --duration=5 python tests/perf/silu_and_mul.py -M 1 410 -H 2304 6400

    # clamp arm (swiglu_limit 7.0)
    msprof --delay=8 --duration=5 python tests/perf/silu_and_mul.py -L 7.0
"""

import argparse
import time

import torch
import torch_npu  # noqa: F401

from xlite._C import Runtime, silu_and_mul

SCRIPT_START_TIME = time.time()

# (num_tokens, dim): token counts paired with hidden sizes. Kept small enough
# that every case's input fits in device memory at once, built before the delay.
# The 19520-wide rows are the bf16 kernel-split regime; on fp16/fp32 they are
# replaced by the dtype's hidden-slice budget edge (see budget_edge_work).
DEFAULT_WORK = [
    (1, 2304),  # single token, narrow row
    (1, 6400),
    (1, 19520),  # bf16: multi-segment row (issue #39 split regime)
    (41, 2304),  # moderate batch
    (41, 6400),
    (41, 19520),  # multi-segment, many rows
    (410, 2304),  # multi-tile regime for fp16/fp32 (issue #40 edge shape)
    (410, 6400),
    (19456, 2304),  # hidden-slice budget edge (38912B / 2 per fp16 row)
]

# Mirror of SILU_AND_MUL_MAX_HIDDENSIZE_BYTES (csrc/kernels/kernel_param.h):
# the fp16/fp32 template's per-slice hidden budget (issue #40 host guard).
MAX_HIDDEN_SLICE_BYTES = 38912

DTYPES = {
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    "fp16": torch.float16,
    "float16": torch.float16,
    "fp32": torch.float,
    "float": torch.float,
}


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
        "-D",
        "--dtype",
        type=str,
        default="bf16",
        help="Kernel input dtype: bf16 (default), fp16 or fp32",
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
        "-L",
        "--swiglu-limit",
        type=float,
        default=0.0,
        help="SwiGLU clamp limit L (up = clamp(up, -L, L), gate = clamp(gate, max=L)); "
        "0.0 (default) disables the clamp arm",
    )
    parser.add_argument(
        "-N", "--num-duplicates", type=int, default=3, help="Number of times to duplicate the work set (default: 3)"
    )
    args = parser.parse_args()

    dtype_key = args.dtype.lower()
    if dtype_key not in DTYPES:
        raise SystemExit(f"[FATAL] Unsupported dtype: {args.dtype} (expected one of {sorted(set(DTYPES))})")
    args.dtype = DTYPES[dtype_key]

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
        if args.swiglu_limit < 0.0:
            raise SystemExit("[FATAL] --swiglu-limit must be >= 0")
        args.work = list(zip(args.num_tokens, args.hidden_dims))
    else:
        args.work = budget_edge_work(args.dtype)
    return args


def budget_edge_work(test_dtype):
    """Default work set adapted to the dtype's hidden-slice budget.

    The default set's 19520-wide rows are the bf16 kernel-split regime (issues
    #39/#55): the bf16 variant splits rows in-kernel and has no host width cap,
    but the fp16/fp32 template stages one row per hidden slice and the host
    rejects dim * sizeof(dtype) > SILU_AND_MUL_MAX_HIDDENSIZE_BYTES (issue #40:
    wider dims would leave tokens_per_tile == 0 and hang the tile loop). For
    fp16/fp32 the bf16-only split widths are replaced by the dtype's budget-edge
    width (19456 fp16 / 9728 fp32) so every default shape runs.
    """
    if test_dtype == torch.bfloat16:
        return list(DEFAULT_WORK)
    elem = torch.empty(0, dtype=test_dtype).element_size()
    cap = MAX_HIDDEN_SLICE_BYTES // elem
    work = []
    for num_tokens, dim in DEFAULT_WORK:
        if dim > cap:
            print(
                f"[INFO] {str(test_dtype).removeprefix('torch.')}: dim {dim} exceeds the hidden-slice budget "
                f"(bf16-only split shape); using the budget-edge dim {cap} instead"
            )
            dim = cap
        work.append((num_tokens, dim))
    return work


def build_case(test_dtype, num_tokens, dim):
    # fp16/fp32 rows must keep the host contracts the bench feeds aligned widths
    # for: the 32B row alignment (issue #38: fp16 dim%16==0, fp32 dim%8==0) and
    # the hidden-slice budget (issue #40: fp16 dim<=19456, fp32 dim<=9728; the
    # bf16 variant splits rows in-kernel and is exempt).
    elem = torch.empty(0, dtype=test_dtype).element_size()
    if dim % (32 // elem) != 0:
        raise SystemExit(f"[FATAL] dim {dim} violates the 32B row-alignment contract for {test_dtype}")
    if test_dtype != torch.bfloat16 and dim * elem > MAX_HIDDEN_SLICE_BYTES:
        raise SystemExit(
            f"[FATAL] dim {dim} exceeds the fp16/fp32 hidden-slice budget ({MAX_HIDDEN_SLICE_BYTES} B, "
            f"dim <= {MAX_HIDDEN_SLICE_BYTES // elem} for {test_dtype}); the host guard rejects the launch "
            "(issue #40) — the bf16-only split shapes need -D bf16"
        )
    x = torch.randn(num_tokens, dim * 2, dtype=test_dtype).npu() * 20.0
    y = torch.empty(num_tokens, dim, dtype=test_dtype).npu()
    return (x, y)


def main(wait_time, test_dtype, work, swiglu_limit):
    cases = [build_case(test_dtype, num_tokens, dim) for num_tokens, dim in work]

    time_delta = wait_time + 0.5 - (time.time() - SCRIPT_START_TIME)
    if time_delta > 0:
        time.sleep(time_delta)

    print(f"[INFO] Firing {len(cases)} silu_and_mul kernel calls (swiglu_limit={swiglu_limit})...")
    t0 = time.time_ns()
    for x, y in cases:
        for _ in range(args.num_duplicates):
            silu_and_mul(rt, x, y, swiglu_limit=swiglu_limit)
    torch.npu.synchronize()
    t1 = time.time_ns()
    print(f"[INFO] Done. Total time: {(t1 - t0) / 1000:.3f} us")


if __name__ == "__main__":
    args = parse_args()
    rt = Runtime(0, size=500)
    torch.npu.set_device(0)
    main(wait_time=args.time, test_dtype=args.dtype, work=args.work, swiglu_limit=args.swiglu_limit)
