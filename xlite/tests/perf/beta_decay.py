#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""Perf bench for the beta_decay NPU kernel, meant to be run under msprof:

    msprof --delay=8 --duration=5 python tests/perf/beta_decay.py -T 10

All inputs are built up front (random data, no accuracy reference), then the
script sleeps past the msprof delay so only beta_decay kernel launches land
inside the capture window. No checks, no syncs, no prints between launches.

The default work set spans the kernel's regimes on every dtype: the
in-service RWKV v-head width (16), the second Cast repeat window boundary
(heads=64/192, issue #69), and a multi-row decode-ish shape. num_v_heads is
capped at BETA_DECAY_MAX_V_HEADS (5120, the host envelope guard).

For the dav_c310 VF-chain before/after (issue #47 T4): run this script on the
baseline (membase chain) tree and on the VF tree with identical flags, export
both timelines (msprof.py export timeline -dir=<PROF>), and compare the
beta_decay_* kernel durations and veccore busy time per shape.

Examples:

    # defaults (fp16, full default work set)
    msprof --delay=8 --duration=5 python tests/perf/beta_decay.py

    # bf16 shapes
    msprof --delay=8 --duration=5 python tests/perf/beta_decay.py -D bf16

    # custom shapes: head counts paired with row counts
    msprof --delay=8 --duration=5 python tests/perf/beta_decay.py -V 16 192 640 -M 1 2 8
"""

import argparse
import time

import torch
import torch_npu  # noqa: F401

from xlite._C import Runtime, beta_decay

SCRIPT_START_TIME = time.time()

# (num_v_heads, rows): head-count regime paired with bsz*seqlen row counts.
# Kept small enough that every case's input fits in device memory at once,
# built before the delay.
DEFAULT_WORK = [
    (16, 1),  # in-service RWKV width, single row
    (16, 8),  # in-service width, multi-row
    (64, 1),  # first Cast repeat window boundary (issue #69)
    (192, 1),  # second repeat window: repeat>1 in the VF loop
    (192, 8),  # multi-row repeat>1
    (640, 1),  # 10 repeats
]

# Mirror of BETA_DECAY_MAX_V_HEADS (csrc/kernels/kernel_param.h): the host
# envelope guard (issue #69) rejects anything wider.
BETA_DECAY_MAX_V_HEADS = 5120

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
        default="fp16",
        help="Kernel input dtype: fp16 (default), bf16 or fp32",
    )
    parser.add_argument(
        "-V",
        "--num-v-heads",
        type=int,
        nargs="*",
        default=None,
        help="v head count(s); zipped pairwise with --rows to form the work set (both must be given, "
        "with equal lengths). Default: the built-in work set",
    )
    parser.add_argument(
        "-M",
        "--rows",
        type=int,
        nargs="*",
        default=None,
        help="Row count(s) (bsz*seqlen; the model side passes flattened tokens as m, seqlen=1); "
        "zipped pairwise with --num-v-heads (see above)",
    )
    parser.add_argument(
        "-N", "--num-duplicates", type=int, default=3, help="Number of times to duplicate the work set (default: 3)"
    )
    args = parser.parse_args()

    dtype_key = args.dtype.lower()
    if dtype_key not in DTYPES:
        raise SystemExit(f"[FATAL] Unsupported dtype: {args.dtype} (expected one of {sorted(set(DTYPES))})")
    args.dtype = DTYPES[dtype_key]

    if (args.num_v_heads is None) != (args.rows is None):
        raise SystemExit("[FATAL] --num-v-heads and --rows must be specified together")
    if args.num_v_heads is not None:
        if len(args.num_v_heads) != len(args.rows):
            raise SystemExit(
                f"[FATAL] --num-v-heads ({len(args.num_v_heads)} entries) and "
                f"--rows ({len(args.rows)} entries) must have the same length"
            )
        if any(v <= 0 for v in args.num_v_heads) or any(m <= 0 for m in args.rows):
            raise SystemExit("[FATAL] head counts and row counts must be positive")
        args.work = list(zip(args.num_v_heads, args.rows))
    else:
        args.work = list(DEFAULT_WORK)
    return args


def build_case(test_dtype, heads, rows):
    if heads > BETA_DECAY_MAX_V_HEADS:
        raise SystemExit(
            f"[FATAL] num_v_heads {heads} exceeds the host envelope "
            f"(num_v_heads <= {BETA_DECAY_MAX_V_HEADS}, issue #69); the launch would throw"
        )
    b = torch.randn(rows, heads, dtype=test_dtype).npu() * 2.0
    a = torch.randn(rows, heads, dtype=test_dtype).npu() * 2.0
    A_log = torch.randn(heads, dtype=test_dtype).npu() * 0.5
    dt_bias = torch.randn(heads, dtype=test_dtype).npu()
    beta = torch.empty(rows, heads, dtype=test_dtype).npu()
    g = torch.empty(rows, heads, dtype=test_dtype).npu()
    # rows are fed to the kernel as bsz=rows, seqlen=1 (the model side
    # flattens tokens; any bsz*seqlen factorization of the row count works).
    return (b, a, A_log, dt_bias, beta, g, rows)


def main(wait_time, test_dtype, work, num_duplicates):
    cases = [build_case(test_dtype, heads, rows) for heads, rows in work]

    time_delta = wait_time + 0.5 - (time.time() - SCRIPT_START_TIME)
    if time_delta > 0:
        time.sleep(time_delta)

    print(f"[INFO] Firing {len(cases)} beta_decay kernel calls ({test_dtype})...")
    t0 = time.time_ns()
    for b, a, A_log, dt_bias, beta, g, rows in cases:
        for _ in range(num_duplicates):
            beta_decay(rt, b, a, A_log, dt_bias, beta, g, rows, 1, b.shape[1])
    torch.npu.synchronize()
    t1 = time.time_ns()
    print(f"[INFO] Done. Total time: {(t1 - t0) / 1000:.3f} us")


if __name__ == "__main__":
    args = parse_args()
    rt = Runtime(0, size=500)
    torch.npu.set_device(0)
    main(wait_time=args.time, test_dtype=args.dtype, work=args.work, num_duplicates=args.num_duplicates)
