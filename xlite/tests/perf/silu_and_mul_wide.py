#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even implied warranties of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""Perf bench for the silu_and_mul hidden-size budget boundary (issue #47 T4),
meant to be run under msprof:

    msprof --delay=8 --duration=5 python tests/perf/silu_and_mul_wide.py -T 10

All inputs are built up front, then the script sleeps past the msprof delay so
only the silu kernel's launches land inside the capture window. Each case
fires `-N` launches; per-launch rows of the exported op_summary CSV (column
`Task Duration(us)`) map back onto the case plan by launch order.

Boundary load for SILU_AND_MUL_MAX_HIDDENSIZE_BYTES (kernel_param.h): the
fp16/fp32 five-segment piece budget is 38912B on the 192KB C220 UB
(5*38912 + 2048 headroom = 196608 exact) and 50176B on the 248KB C310 one.
Cases pin the old corner (fp32 9728 / fp16 19456, legal on both archs), the
widened corner (fp32 12544 / fp16 25088, Ascend950-only — the C220 host
rejects it), a production width (4096) and the bf16 split path at 19520 for
reference.
"""

import argparse
import time

import torch
import torch_npu  # noqa: F401

from xlite._C import Runtime, silu_and_mul

SCRIPT_START_TIME = time.time()

ROWS = 512
C220_BUDGET = 38912


def _is_a5():
    """Ascend950* (dav_c310 / 3510): the 50176B piece budget applies."""
    try:
        return torch_npu.npu.get_device_name(0).startswith("Ascend950")
    except Exception as reason:  # deviceless container: stay on the C220 corner
        print(f"[WARN] SoC probe failed ({reason}); staying at the 192KB corner")
        return False


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "-T",
        "--time",
        type=int,
        default=10,
        help="Seconds to wait before firing the kernel calls; should match msprof "
        "--delay (a 0.5s margin is added on top). Default: 10",
    )
    parser.add_argument("-N", "--num-duplicates", type=int, default=3, help="Number of launches per case (default: 3)")
    return parser.parse_args()


def make_case(rows, dim, dtype):
    with torch.device("npu"):
        x = torch.randn(rows, dim * 2, dtype=dtype)
        y = torch.empty(rows, dim, dtype=dtype)
    return x, y


def main():
    args = parse_args()

    rt = Runtime(0, size=500)
    torch.npu.set_device(0)

    a5 = _is_a5()
    budget = 50176 if a5 else C220_BUDGET
    plan = [
        (torch.bfloat16, 4096),  # production width
        (torch.float, C220_BUDGET // 4),  # old corner (fp32 9728)
        (torch.float16, C220_BUDGET // 2),  # old corner (fp16 19456)
        (torch.bfloat16, 19520),  # bf16 split path (issue #39 shape)
    ]
    if a5:
        plan += [
            (torch.float, budget // 4),  # widened corner (fp32 12544)
            (torch.float16, budget // 2),  # widened corner (fp16 25088)
        ]
    cases = [(f"{str(dtype).removeprefix('torch.')}-{dim}", *make_case(ROWS, dim, dtype)) for dtype, dim in plan]

    time_delta = args.time + 0.5 - (time.time() - SCRIPT_START_TIME)
    if time_delta > 0:
        time.sleep(time_delta)

    print(f"[INFO] Firing {len(cases)} silu_and_mul budget cases x{args.num_duplicates}...")
    t0 = time.time_ns()
    for tag, x, y in cases:
        for _ in range(args.num_duplicates):
            # A baseline 192KB-cap build host-rejects the widened corner; the
            # rejection itself is the baseline-side A/B datapoint.
            try:
                silu_and_mul(rt, x, y)
            except RuntimeError as reason:
                print(f"[CASE] {tag}: host-rejected ({str(reason).splitlines()[0]})")
                break
    torch.npu.synchronize()
    t1 = time.time_ns()
    print(f"[INFO] Done. Total time: {(t1 - t0) / 1000:.3f} us")


if __name__ == "__main__":
    main()
