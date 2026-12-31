#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is free software: you can hope it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ==============================================================================
"""Perf bench for the hc_mean_collapse NPU kernel, meant to be run under msprof:

    msprof python tests/perf/hc_mean_collapse.py -T 10

All inputs are built up front (random data, no accuracy reference), then the
script sleeps past the msprof delay so only hc_mean_collapse launches land
inside the capture window. On dav_c310 hosts run WITHOUT --delay/--duration
(window flags are a device zero-capture poison there): capture the whole
process and filter hc_mean_collapse_* rows in the parse.

The default work set mirrors the kernel test shapes (m, hcMult, hidden) plus
the decode-batch regime; every shape fires a warmup launch then
--num-duplicates timed launches for each hidden-state dtype (bf16 first, then
fp16), so per-launch rows group as (1 + duplicates) launches alternating
dtypes per shape in work order.

Examples:

    msprof python tests/perf/hc_mean_collapse.py

    # custom shapes: m:hcMult:hidden triples
    msprof python tests/perf/hc_mean_collapse.py -S 4:4:4096 8:4:4096
"""

import argparse
import time

import torch
import torch_npu  # noqa: F401

from xlite._C import Runtime, hc_mean_collapse

SCRIPT_START_TIME = time.time()

# (m, hcMult, hidden): the GLM-5.3 head configs (hcMult=4, hidden=4096) at
# m=1/4/8, one decode-batch grid regime, and the small hcMult=2 test shape.
DEFAULT_WORK = [
    (1, 4, 4096),
    (4, 4, 4096),
    (8, 4, 4096),
    (32, 4, 4096),
    (2, 2, 128),
]

DTYPES = [torch.bfloat16, torch.float16]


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
        "-S",
        "--shapes",
        type=str,
        nargs="*",
        default=None,
        help="Work set as m:hcMult:hidden triples (each a multiple-of-64 hidden). Default: the built-in work set",
    )
    parser.add_argument(
        "-N", "--num-duplicates", type=int, default=3, help="Timed launches per shape and dtype (default: 3)"
    )
    args = parser.parse_args()
    if args.shapes is not None:
        work = []
        for spec in args.shapes:
            parts = spec.split(":")
            if len(parts) != 3 or any(not p.isdigit() or int(p) <= 0 for p in parts):
                raise SystemExit(f"[FATAL] bad shape spec {spec!r} (want m:hcMult:hidden)")
            work.append(tuple(int(p) for p in parts))
        args.work = work
    else:
        args.work = list(DEFAULT_WORK)
    for m, hc_mult, hidden in args.work:
        if hidden % 64 != 0:
            raise SystemExit(f"[FATAL] hidden must be a multiple of 64, got {hidden}")
    return args


def build_case(m, hc_mult, hidden, dtype, rt):
    x = torch.randn(m, hc_mult * hidden, dtype=dtype).npu()
    out = torch.empty(m, hidden, dtype=dtype).npu()

    def fire():
        hc_mean_collapse(rt, x, out, m, hc_mult, hidden)

    return fire


def main(wait_time, work, num_duplicates):
    rt = Runtime(0, size=500)
    cases = []
    for m, hc_mult, hidden in work:
        for dtype in DTYPES:
            cases.append((f"{m}:{hc_mult}:{hidden}", dtype, build_case(m, hc_mult, hidden, dtype, rt)))

    time_delta = wait_time + 0.5 - (time.time() - SCRIPT_START_TIME)
    if time_delta > 0:
        time.sleep(time_delta)

    # Launch plan for the op_summary parse: (warmup + duplicates) launches per
    # (shape, dtype) group, bf16 group then fp16 group, shapes in work order.
    print(f"PLAN|{num_duplicates}|{';'.join(f'{m}:{h}:{w}' for m, h, w in work)}")
    print(f"[INFO] Firing {len(cases) * (num_duplicates + 1)} hc_mean_collapse launches (x{num_duplicates})...")
    for _, _, fire in cases:
        fire()  # warmup
        for _ in range(num_duplicates):
            fire()
    torch.npu.synchronize()
    print("[INFO] Done.")


if __name__ == "__main__":
    torch.npu.set_device(0)
    args = parse_args()
    main(wait_time=args.time, work=args.work, num_duplicates=args.num_duplicates)
