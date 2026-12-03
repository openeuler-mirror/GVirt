#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""Perf bench for the rope_complex_and_cache NPU kernel, meant to be run under msprof:

    msprof --delay=8 --duration=5 python tests/perf/rope_complex_and_cache.py -T 10

All inputs are built up front, then the script sleeps past the msprof delay so
only rope kernel launches land inside the capture window. Each case fires
`-N` launches; per-launch rows of the exported op_summary CSV (column
`Task Duration(us)` / AIV cycles) map back onto the case plan by launch order.

Cases cover the real serving shapes: decode batches (1-3 tokens) and prefill
batches (512-8192 tokens) for both cache layouts (CXA full-head tail rope, and
MLA-style rope-only heads), bf16 like serving.
"""

import argparse
import time

import torch
import torch_npu  # noqa: F401

from xlite._C import Runtime, rope_complex_and_cache

SCRIPT_START_TIME = time.time()

ROPE_THETA = 10000.0
MAX_SEQ_LEN = 16384
ROPE_DIM = 64

# (tag, head_dim, offset) triples: CXA stores the full head with the rope
# region at the tail; MLA-style stores the rope-only head (offset=0).
LAYOUTS = [
    ("cxa512", 512, 512 - ROPE_DIM),
    ("mla64", 64, 0),
]
TOKEN_COUNTS = [1, 3, 512, 4096, 8192]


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


def main():
    args = parse_args()
    token_counts = args.batches if args.batches else TOKEN_COUNTS

    rt = Runtime(0, size=500)
    torch.npu.set_device(0)
    torch.set_default_dtype(torch.bfloat16)

    freqs_cis_full = precompute_freqs_cis(ROPE_DIM, MAX_SEQ_LEN, ROPE_THETA)

    cases = []
    for tag, head_dim, offset in LAYOUTS:
        n_local_heads = 1  # cache path asserts nLocalHeads == 1
        vdim = head_dim  # vCache stores a full head per slot (matches CXA swaKv shape)
        block_size = 16
        for num_tokens in token_counts:
            with torch.device("npu"):
                kv = torch.randn(num_tokens, n_local_heads, head_dim)
                position = torch.arange(num_tokens, dtype=torch.int64)
                freqs_cis = freqs_cis_full[:num_tokens]
                num_blocks = (num_tokens + block_size - 1) // block_size
                v_cache = torch.zeros(num_blocks, block_size, n_local_heads, vdim)
                slot_mapping = torch.arange(num_tokens, dtype=torch.int32)
            cases.append((tag, num_tokens, kv, freqs_cis, position, block_size, v_cache, slot_mapping, offset, vdim))

    time_delta = args.time + 0.5 - (time.time() - SCRIPT_START_TIME)
    if time_delta > 0:
        time.sleep(time_delta)

    print(f"[INFO] Firing {len(cases)} rope_complex_and_cache cases x{args.num_duplicates}...")
    t0 = time.time_ns()
    for tag, num_tokens, kv, freqs_cis, position, block_size, v_cache, slot_mapping, offset, vdim in cases:
        for _ in range(args.num_duplicates):
            rope_complex_and_cache(
                rt,
                1,
                kv.shape[2],
                ROPE_DIM,
                offset,
                vdim,
                kv,
                freqs_cis,
                position,
                block_size,
                v_cache,
                slot_mapping,
                out_interleaved=False,
                do_rotate=False,
            )
    torch.npu.synchronize()
    t1 = time.time_ns()
    print(f"[INFO] Done. Total time: {(t1 - t0) / 1000:.3f} us")


if __name__ == "__main__":
    main()
