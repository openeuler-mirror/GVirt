#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even implied warranties of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""Perf bench for the multi-head Q-RoPE path of rope_complex (issue #47 T4), meant
to be run under msprof:

    msprof --delay=8 --duration=5 python tests/perf/rope_complex_qpath.py -T 10

All inputs are built up front, then the script sleeps past the msprof delay so
only rope kernel launches land inside the capture window. Each case fires
`-N` launches; per-launch rows of the exported op_summary CSV (column
`Task Duration(us)`) map back onto the case plan by launch order.

Boundary A/B for ROPE_COMPLEX_MAX_ELEMENTS_PER_TOKEN (4096 on the 192KB C220
UB / 5504 on the 248KB C310 one): the head counts sit at the tiling corners.
- "single<H>" fires one rope_complex call over all H heads (the widened
  single-pass row, legal at 86 heads only on the 3510 cap).
- "split<H>" fires the two-call tiling (64 heads + H-64 heads) the old 4096
  cap forces on model.cpp's headsPerTile — the baseline shape for H > 64.

On a 192KB-C220 device the over-4096 single-pass rows would overflow UB
(XliteOpRopeComplex has no host guard), so the 86-head single case is
Ascend950-only, mirroring the SoC-aware skips of the kernel tests.
"""

import argparse
import time

import torch
import torch_npu  # noqa: F401

from xlite._C import Runtime, rope_complex

SCRIPT_START_TIME = time.time()

ROPE_THETA = 10000.0
MAX_SEQ_LEN = 16384
ROPE_DIM = 64
STEP_DIM = 64  # rope-only head: the Q-RoPE budget's anchor shape
TOKEN_COUNTS = [1, 512, 4096]
OLD_CAP_HEADS = 64  # 4096 elements / ropeDim 64 at the 192KB budget


def _is_a5():
    """Ascend950* (dav_c310 / 3510): the 5504-element single-pass corner is UB-legal."""
    try:
        return torch_npu.npu.get_device_name(0).startswith("Ascend950")
    except Exception as reason:  # deviceless container: stay on the C220-safe plan
        print(f"[WARN] SoC probe failed ({reason}); staying at the 192KB-safe head counts")
        return False


HEAD_COUNTS = [32, 64] + ([86] if _is_a5() else [])  # 86 = 5504 / 64, the 248KB corner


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
    parser.add_argument(
        "-B", "--batches", type=int, nargs="*", default=None, help=f"Token counts to exercise; default: {TOKEN_COUNTS}"
    )
    return parser.parse_args()


def precompute_freqs_cis(dim, end, theta):
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32)[: (dim // 2)] / dim))
    t = torch.arange(end)
    freqs = torch.outer(t, freqs).float()
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
    return freqs_cis.to("npu")  # the op takes device-resident freqs (test harness convention)


def fire(rt, heads, q, freqs, position, out, out_interleaved):
    rope_complex(
        rt,
        heads,
        STEP_DIM,
        ROPE_DIM,
        q,
        freqs,
        position,
        out,
        inverse=False,
        out_interleaved=out_interleaved,
        do_rotate=False,
    )


def main():
    args = parse_args()
    token_counts = args.batches if args.batches else TOKEN_COUNTS

    rt = Runtime(0, size=500)
    torch.npu.set_device(0)
    torch.set_default_dtype(torch.bfloat16)

    freqs_cis_full = precompute_freqs_cis(ROPE_DIM, MAX_SEQ_LEN, ROPE_THETA)

    cases = []  # (tag, heads, tokens, q, freqs, position, out[, split half])
    for heads in HEAD_COUNTS:
        for num_tokens in token_counts:
            with torch.device("npu"):
                q = torch.randn(num_tokens, heads * STEP_DIM)
                position = torch.arange(num_tokens, dtype=torch.int64)
                freqs_cis = freqs_cis_full[:num_tokens]
                out = torch.empty(num_tokens, heads * ROPE_DIM)
            cases.append((f"single{heads}", heads, num_tokens, q, freqs_cis, position, out, None))
            if heads > OLD_CAP_HEADS:  # the two-call tiling the old 4096 cap forces
                split = heads - OLD_CAP_HEADS
                with torch.device("npu"):
                    q_hi = torch.randn(num_tokens, split * STEP_DIM)
                    out_hi = torch.empty(num_tokens, split * ROPE_DIM)
                cases.append((f"split{heads}", heads, num_tokens, q, freqs_cis, position, out, (q_hi, out_hi)))

    time_delta = args.time + 0.5 - (time.time() - SCRIPT_START_TIME)
    if time_delta > 0:
        time.sleep(time_delta)

    print(f"[INFO] Firing {len(cases)} rope_complex Q-path cases x{args.num_duplicates}...")
    t0 = time.time_ns()
    for tag, heads, num_tokens, q, freqs, position, out, split_half in cases:
        for _ in range(args.num_duplicates):
            # out_interleaved=True is the budget corner (flat vgather table, 4B per rope
            # element); False is model.cpp's Q-RoPE default. Host-rejected shapes print and skip.
            try:
                if split_half is None:
                    fire(rt, heads, q, freqs, position, out, out_interleaved=True)
                else:  # baseline tiling: one 64-head pass + one (H-64)-head pass
                    q_hi, out_hi = split_half
                    fire(rt, OLD_CAP_HEADS, q, freqs, position, out, out_interleaved=True)
                    fire(rt, heads - OLD_CAP_HEADS, q_hi, freqs, position, out_hi, out_interleaved=True)
            except RuntimeError as reason:
                print(f"[CASE] {tag}: host-rejected ({str(reason).splitlines()[0]})")
                break
    torch.npu.synchronize()
    t1 = time.time_ns()
    print(f"[INFO] Done. Total time: {(t1 - t0) / 1000:.3f} us")


if __name__ == "__main__":
    main()
