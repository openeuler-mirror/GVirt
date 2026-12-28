#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even implied warranties of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""Perf bench for the mla_prepare_c8 / mla_cache_c8 UB-envelope corners (issue
#47 T4), meant to be run under msprof:

    msprof --delay=8 --duration=5 python tests/perf/mla_c8_corner.py -T 10

All inputs are built up front, then the script sleeps past the msprof delay so
only the two kernels' launches land inside the capture window. Each case fires
`-N` launches; per-launch rows of the exported op_summary CSV (column
`Task Duration(us)`) map back onto the case plan by launch order.

Boundary load for the latent-dim caps (kernel_param.h): the C8 envelope
corners are (prepare latent, cache latent, ropeDim) = (6784, 10624, 256) at
the 192KB C220 UB and (8960, 13824, 256) at the 248KB C310 one. Cases pin the
arch corner plus the old C220 corner (legal on both archs) so per-element
throughput at the widened widths can be compared against the old corner on
the same machine.
"""

import argparse
import time

import torch
import torch_npu  # noqa: F401

from xlite._C import Runtime, mla_cache_c8, mla_prepare

SCRIPT_START_TIME = time.time()

ROPE_DIM = 256
Q_RANK = 2048
BLOCK_SIZE = 128
TOKEN_COUNTS = [1, 129]
C220_PREPARE_LATENT = 6784
C220_CACHE_LATENT = 10624


def _is_a5():
    """Ascend950* (dav_c310 / 3510): the widened C8 envelope corners apply."""
    try:
        return torch_npu.npu.get_device_name(0).startswith("Ascend950")
    except Exception as reason:  # deviceless container: stay on the C220 corners
        print(f"[WARN] SoC probe failed ({reason}); staying at the 192KB corners")
        return False


A5 = _is_a5()
PREPARE_LATENTS = [C220_PREPARE_LATENT] + ([8960] if A5 else [])
CACHE_LATENTS = [C220_CACHE_LATENT] + ([13824] if A5 else [])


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


def packed_width(latent_dim, rope_dim):
    return latent_dim + 2 * rope_dim + 4 * (latent_dim // 128)


def make_prepare_case(num_tokens, latent_dim):
    total = Q_RANK + latent_dim + ROPE_DIM
    with torch.device("npu"):
        x = torch.randn(num_tokens, total, dtype=torch.bfloat16)
        qw = torch.randn(Q_RANK, dtype=torch.bfloat16)
        qb = torch.randn_like(qw) / 10
        kw = torch.randn(latent_dim, dtype=torch.bfloat16)
        kb = torch.randn_like(kw) / 10
        q0 = torch.empty(num_tokens, Q_RANK, dtype=torch.bfloat16)
        k0 = torch.empty(num_tokens, latent_dim, dtype=torch.bfloat16)
        pos = torch.arange(num_tokens, dtype=torch.int64)
        blocks = (num_tokens + BLOCK_SIZE - 1) // BLOCK_SIZE
        cache = torch.zeros(blocks, BLOCK_SIZE, 1, packed_width(latent_dim, ROPE_DIM), dtype=torch.int8)
        slots = torch.randperm(blocks * BLOCK_SIZE)[:num_tokens].int()
    angles = torch.outer(torch.arange(num_tokens).float(), 1e6 ** (-torch.arange(0, ROPE_DIM, 2).float() / ROPE_DIM))
    freqs = torch.polar(torch.ones_like(angles), angles).npu()
    return dict(x=x, qw=qw, qb=qb, q0=q0, kw=kw, kb=kb, k0=k0, freqs=freqs, pos=pos, cache=cache, slots=slots)


def make_cache_case(num_tokens, latent_dim):
    with torch.device("npu"):
        latent = torch.randn(num_tokens, latent_dim, dtype=torch.bfloat16)
        pe = torch.randn(num_tokens, ROPE_DIM, dtype=torch.bfloat16)
        blocks = (num_tokens + BLOCK_SIZE - 1) // BLOCK_SIZE
        cache = torch.zeros(blocks, BLOCK_SIZE, 1, packed_width(latent_dim, ROPE_DIM), dtype=torch.int8)
        slots = torch.randperm(blocks * BLOCK_SIZE)[:num_tokens].int()
    return dict(latent=latent, pe=pe, cache=cache, slots=slots)


def main():
    args = parse_args()
    token_counts = args.batches if args.batches else TOKEN_COUNTS

    rt = Runtime(0, size=500)
    torch.npu.set_device(0)
    torch.set_default_dtype(torch.bfloat16)

    empty = torch.empty(0, dtype=torch.bfloat16)
    prepare_cases = []
    cache_cases = []
    for latent_dim in PREPARE_LATENTS:
        for num_tokens in token_counts:
            prepare_cases.append((f"prepare{latent_dim}", num_tokens, make_prepare_case(num_tokens, latent_dim)))
    for latent_dim in CACHE_LATENTS:
        for num_tokens in token_counts:
            cache_cases.append((f"cache{latent_dim}", num_tokens, make_cache_case(num_tokens, latent_dim)))

    time_delta = args.time + 0.5 - (time.time() - SCRIPT_START_TIME)
    if time_delta > 0:
        time.sleep(time_delta)

    # Host-rejected shapes (a baseline 192KB-cap build) print and skip, so the same
    # plan runs on both builds and the rejection itself is the baseline-side datapoint.
    def fire_prepare(case):
        # int8 k_cache routes mla_prepare to the mla_prepare_c8 kernel (test-harness
        # convention); the real q0/k0 outputs match the serving call shape.
        mla_prepare(
            rt,
            case["x"],
            case["qw"],
            case["qb"],
            case["q0"],
            case["kw"],
            case["kb"],
            case["k0"],
            case["freqs"],
            case["pos"],
            Q_RANK,
            case["x"].shape[1] - Q_RANK - ROPE_DIM,
            ROPE_DIM,
            BLOCK_SIZE,
            case["cache"],
            empty,
            case["slots"],
            1e-5,
        )

    print(f"[INFO] Firing {len(prepare_cases) + len(cache_cases)} mla_c8 corner cases x{args.num_duplicates}...")
    t0 = time.time_ns()
    for tag, num_tokens, case in prepare_cases:
        for _ in range(args.num_duplicates):
            try:
                fire_prepare(case)
            except RuntimeError as reason:
                print(f"[CASE] {tag}: host-rejected ({str(reason).splitlines()[0]})")
                break
    for tag, num_tokens, case in cache_cases:
        for _ in range(args.num_duplicates):
            try:
                mla_cache_c8(rt, case["latent"], case["pe"], case["slots"], case["cache"])
            except RuntimeError as reason:
                print(f"[CASE] {tag}: host-rejected ({str(reason).splitlines()[0]})")
                break
    torch.npu.synchronize()
    t1 = time.time_ns()
    print(f"[INFO] Done. Total time: {(t1 - t0) / 1000:.3f} us")


if __name__ == "__main__":
    main()
