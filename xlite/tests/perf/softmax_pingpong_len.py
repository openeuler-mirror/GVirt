#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even implied warranties of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""Perf bench for the softmax PingPong-vs-Long row-boundary (issue #47 T4),
meant to be run under msprof:

    msprof --delay=8 --duration=5 python tests/perf/softmax_pingpong_len.py -T 10

All inputs are built up front, then the script sleeps past the msprof delay so
only softmax kernel launches land inside the capture window. Each case fires
`-N` launches; per-launch rows of the exported op_summary CSV (column
`Task Duration(us)`) map back onto the case plan by launch order.

Boundary load for MAX_SOFTMAX_PINGPONG_LEN (kernel_param.h): row lengths at
the 10496 (192KB C220) old cap, the 14592 (248KB C310) widened cap, and mid
widths. Each length fires both kernel paths — is_long=True
(RunAivSoftmaxLong, the baseline slow path a row past the cap is forced
onto) and is_long=False (RunAivSoftmaxPingPong, legal up to the arch cap).
On the widened A5 build the pingpong pairs past 10496 measure the win
directly against their long-path twins; on C220 the pingpong cases stop at
the 10496 cap (the standalone op has no host guard — the macro-guaranteed
zone is the only safe one to fire).
"""

import argparse
import time

import torch
import torch_npu  # noqa: F401

from xlite._C import Runtime, softmax

SCRIPT_START_TIME = time.time()

ROWS = 64
LENS = [8192, 10496, 12000, 13824, 14592]


def _pingpong_cap():
    """MAX_SOFTMAX_PINGPONG_LEN of this arch: 10496 at 192KB, 14592 at 248KB."""
    try:
        is_a5 = torch_npu.npu.get_device_name(0).startswith("Ascend950")
    except Exception as reason:  # deviceless container: stay at the C220 cap
        print(f"[WARN] SoC probe failed ({reason}); capping pingpong at 10496")
        return 10496
    return 14592 if is_a5 else 10496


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
    parser.add_argument("-L", "--lens", type=int, nargs="*", default=None, help=f"Row lengths; default: {LENS}")
    return parser.parse_args()


def main():
    args = parse_args()
    lens = args.lens if args.lens else LENS
    cap = _pingpong_cap()

    rt = Runtime(0, size=500)
    torch.npu.set_device(0)
    torch.set_default_dtype(torch.bfloat16)

    cases = []  # (tag, x, calc_len, is_long)
    for length in lens:
        with torch.device("npu"):
            x = torch.randn(ROWS, length)
        if length <= cap:  # pingpong only inside the arch-guaranteed zone
            cases.append((f"len{length}-pingpong", x, length, False))
        cases.append((f"len{length}-long", x, length, True))

    time_delta = args.time + 0.5 - (time.time() - SCRIPT_START_TIME)
    if time_delta > 0:
        time.sleep(time_delta)

    print(f"[INFO] Firing {len(cases)} softmax boundary cases x{args.num_duplicates} (pingpong cap {cap})...")
    t0 = time.time_ns()
    for tag, x, calc_len, is_long in cases:
        for _ in range(args.num_duplicates):
            softmax(rt, x, calc_len, is_long)
    torch.npu.synchronize()
    t1 = time.time_ns()
    print(f"[INFO] Done. Total time: {(t1 - t0) / 1000:.3f} us")


if __name__ == "__main__":
    main()
