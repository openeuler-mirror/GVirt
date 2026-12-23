#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even implied warranties of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""Perf bench for the msd_merge_dequant UB row-boundary (issue #47 T4), meant
to be run under msprof:

    msprof --delay=8 --duration=5 python tests/perf/msd_merge_dequant.py -T 10

All inputs are built up front, then the script sleeps past the msprof delay so
only the merge kernel's launches land inside the capture window. Each case
fires `-N` launches; per-launch rows of the exported op_summary CSV (column
`Task Duration(us)`) map back onto the case plan by launch order.

Boundary load for MSD_MERGE_DEQUANT_MAX_N (kernel_param.h): the single-row
layout is 24B/elem on n_pad with no N-tiling, so the cap is the widest
128-multiple under the arch UB — 8064 on the 192KB C220 budget, 10496 on the
248KB C310 one. Cases pin both the old C220 corner (legal on both archs) and
the widened arch corner so per-element throughput at 10496 columns is
comparable against the old corner on the same machine; a production shape
(8192 rows x 4096 cols) anchors the common regime.
"""

import argparse
import time

import torch
import torch_npu  # noqa: F401

from xlite._C import Runtime, msd_merge_dequant

SCRIPT_START_TIME = time.time()

ROWS = 8
C220_MAX_N = 8064
# (m, n) plan: the old corner, the widened arch corner, a production shape.
BASE_CASES = [(ROWS, 512), (8192, 4096)]


def _is_a5():
    """Ascend950* (dav_c310 / 3510): the 10496-column widened corner applies."""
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


def make_case(m, n):
    with torch.device("npu"):
        y_merged = torch.randn(2 * m, n, dtype=torch.float16)
        counts = torch.tensor([m], dtype=torch.int32)
        scale_biases = [torch.randn(n, dtype=torch.float32)]
        per_token_scale = torch.rand(m, dtype=torch.float32)
        out = torch.empty(m, n, dtype=torch.bfloat16)
    return dict(y_merged=y_merged, counts=counts, scale_biases=scale_biases, per_token_scale=per_token_scale, out=out)


def main():
    args = parse_args()

    rt = Runtime(0, size=500)
    torch.npu.set_device(0)

    plan = BASE_CASES + [(ROWS, C220_MAX_N)] + ([(ROWS, 10496)] if _is_a5() else [])
    cases = [(f"m{m}-n{n}", make_case(m, n)) for m, n in plan]

    time_delta = args.time + 0.5 - (time.time() - SCRIPT_START_TIME)
    if time_delta > 0:
        time.sleep(time_delta)

    print(f"[INFO] Firing {len(cases)} msd_merge_dequant cases x{args.num_duplicates}...")
    t0 = time.time_ns()
    for tag, case in cases:
        for _ in range(args.num_duplicates):
            # A baseline 192KB-cap build host-rejects the widened corner; the
            # rejection itself is the baseline-side A/B datapoint.
            try:
                msd_merge_dequant(
                    rt,
                    case["y_merged"],
                    case["scale_biases"],
                    case["counts"],
                    case["per_token_scale"],
                    case["out"],
                )
            except RuntimeError as reason:
                print(f"[CASE] {tag}: host-rejected ({str(reason).splitlines()[0]})")
                break
    torch.npu.synchronize()
    t1 = time.time_ns()
    print(f"[INFO] Done. Total time: {(t1 - t0) / 1000:.3f} us")


if __name__ == "__main__":
    main()
