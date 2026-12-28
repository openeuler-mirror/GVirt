#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""Perf bench for the conv1d_and_silu_paged NPU kernels (decode + prefill),
meant to be run under msprof:

    msprof --delay=8 --duration=5 python tests/perf/conv1d_and_silu_paged.py -T 10

All inputs are built up front (random data, no accuracy reference), then the
script sleeps past the msprof delay so only conv kernel launches land inside
the capture window. No checks, no syncs, no prints between launches.

The work set spans both entry points of the kernel family: the decode regime
(single-token rows through linear_att_conv_and_silu_paged, batch 1..64) and
the prefill regime (packed multi-token spans through
conv1d_and_silu_prefill_paged, from a single 64-token time-axis block up to
long chunked-prefill spans). Use -M to pick one entry and -B/-S to override
the batch/span list.

For the dav_c310 VF-chain before/after (issue #47 T4): run this script on the
baseline (membase chain) tree and on the VF tree with identical flags, export
both timelines (msprof.py export timeline -dir=<PROF>), and compare the
conv1d_and_silu_prefill_paged_* kernel durations and veccore busy time per
shape (the decode entry keeps its membase silu window on both trees; see the
kernel doc's dav_c310 section).

Examples:

    # defaults (bf16, both entries, full default work set)
    msprof --delay=8 --duration=5 python tests/perf/conv1d_and_silu_paged.py

    # fp16 shapes
    msprof --delay=8 --duration=5 python tests/perf/conv1d_and_silu_paged.py -D fp16

    # prefill entry only, custom spans
    msprof --delay=8 --duration=5 python tests/perf/conv1d_and_silu_paged.py -M prefill -S 64 640 2080

    # decode entry only, custom batches
    msprof --delay=8 --duration=5 python tests/perf/conv1d_and_silu_paged.py -M decode -B 1 32 64
"""

import argparse
import time

import torch
import torch_npu  # noqa: F401

from xlite._C import Runtime, conv1d_and_silu_prefill_paged, linear_att_conv_and_silu_paged

SCRIPT_START_TIME = time.time()

# Decode batches: single-token rows per request, the serving decode regime.
DECODE_BATCHES = [1, 32, 64]
# Prefill spans (tokens per request, single request unless -B given): 64 is one
# full time-axis block (kPrefillT), 640/2080 are multi-block chunked-prefill
# spans where the batched silu chain dominates the vector work.
PREFILL_SPANS = [64, 640, 2080]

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
        "--mode",
        type=str,
        default="both",
        choices=("both", "decode", "prefill"),
        help="Entry point(s) to exercise: decode (linear_att_conv_and_silu_paged), prefill "
        "(conv1d_and_silu_prefill_paged) or both (default)",
    )
    parser.add_argument(
        "-B",
        "--batches",
        type=int,
        nargs="*",
        default=None,
        help="Decode batch sizes / prefill request counts; replaces the built-in list of the "
        "selected entry (default: decode [1, 32, 64])",
    )
    parser.add_argument(
        "-S",
        "--spans",
        type=int,
        nargs="*",
        default=None,
        help="Prefill tokens per request; replaces the built-in span list (default: [64, 640, 2080])",
    )
    parser.add_argument(
        "-C",
        "--channels",
        type=int,
        default=8192,
        help="Channel count, a positive multiple of 64 (default: 8192, the GLM-5.2 short-conv config)",
    )
    parser.add_argument(
        "-W",
        "--width",
        type=int,
        default=4,
        help="Conv kernel width in 2..4 (default: 4)",
    )
    parser.add_argument(
        "-N", "--num-duplicates", type=int, default=3, help="Number of times to duplicate the work set (default: 3)"
    )
    args = parser.parse_args()

    dtype_key = args.dtype.lower()
    if dtype_key not in DTYPES:
        raise SystemExit(f"[FATAL] Unsupported dtype: {args.dtype} (expected one of {sorted(set(DTYPES))})")
    args.dtype = DTYPES[dtype_key]

    if args.channels <= 0 or args.channels % 64 != 0:
        raise SystemExit(f"[FATAL] channels must be a positive multiple of 64 (got {args.channels})")
    if not 2 <= args.width <= 4:
        raise SystemExit(f"[FATAL] width must be in 2..4 (got {args.width})")
    if args.batches is not None and any(b <= 0 for b in args.batches):
        raise SystemExit("[FATAL] batch sizes must be positive")
    if args.spans is not None and any(s <= 0 for s in args.spans):
        raise SystemExit("[FATAL] spans must be positive")
    return args


def build_case(runtime, test_dtype, mode, batch, span, channels, width):
    """Build one (callable, name) work item; all tensors are device-resident
    before the delay so only kernel launches land in the capture window."""
    # One fresh random page pool per case (state is updated in place).
    pages = batch + 4
    state = (torch.randn(pages, width - 1, channels, dtype=test_dtype) * 0.05).npu()
    weight = (torch.randn(channels, width, dtype=test_dtype) * 0.2).npu()
    if mode == "decode":
        mix = (torch.randn(batch, channels, dtype=test_dtype) * 0.2).npu()
        out = torch.empty(batch, channels, dtype=test_dtype).npu()
        # Resolved 1D indices: distinct positive pages, one token per request.
        ids = torch.arange(1, batch + 1, dtype=torch.int32).npu()
        name = f"decode-b{batch}"
        return (lambda: linear_att_conv_and_silu_paged(runtime, mix, state, weight, out, ids)), name
    tokens = batch * span
    inp = (torch.randn(tokens, channels, dtype=test_dtype) * 0.2).npu()
    out = torch.empty(tokens, channels, dtype=test_dtype).npu()
    # [B, 3] table: col 0 live page, col 1 readRow, col 2 writeRows (final commit).
    locs = torch.tensor([[p, 0, width - 1] for p in range(1, batch + 1)], dtype=torch.int32).npu()
    bounds = [i * span for i in range(batch + 1)]
    starts = torch.tensor(bounds, dtype=torch.int32).npu()
    initial = torch.ones(batch, dtype=torch.int32).npu()  # continuation: history loads run
    name = f"prefill-b{batch}-s{span}"
    return (
        lambda: conv1d_and_silu_prefill_paged(
            rt=runtime,
            input=inp,
            state=state,
            weight=weight,
            output=out,
            indices=locs,
            starts=starts,
            initial=initial,
        )
    ), name


def main(args):
    modes = ("decode", "prefill") if args.mode == "both" else (args.mode,)
    cases = []
    for mode in modes:
        if mode == "decode":
            batches = args.batches if args.batches is not None else DECODE_BATCHES
            for batch in batches:
                cases.append(build_case(rt, args.dtype, mode, batch, 1, args.channels, args.width))
        else:
            spans = args.spans if args.spans is not None else PREFILL_SPANS
            batch = args.batches[0] if args.batches is not None else 1
            for span in spans:
                cases.append(build_case(rt, args.dtype, mode, batch, span, args.channels, args.width))

    time_delta = args.time + 0.5 - (time.time() - SCRIPT_START_TIME)
    if time_delta > 0:
        time.sleep(time_delta)

    print(
        f"[INFO] Firing {len(cases)} conv1d_and_silu kernel calls x{args.num_duplicates} "
        f"(channels={args.channels}, width={args.width}, dtype={args.dtype})..."
    )
    names = ", ".join(name for _, name in cases)
    print(f"[INFO] Work set: {names}")
    t0 = time.time_ns()
    for call, _ in cases:
        for _ in range(args.num_duplicates):
            call()
    torch.npu.synchronize()
    t1 = time.time_ns()
    print(f"[INFO] Done. Total time: {(t1 - t0) / 1000:.3f} us")


if __name__ == "__main__":
    args = parse_args()
    rt = Runtime(0, size=500)
    torch.npu.set_device(0)
    main(args)
