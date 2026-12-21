#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""Perf bench comparing hc_pre_fused (one MIX launch) against the ForwardHcPre
operator chain it replaces:

  chain V4   (3 launches): rmsnorm -> matmul -> hc_act(preSum=1)
  chain V4.1 (4 launches): rmsnorm -> matmul -> hc_split_sinkhorn -> hc_pre
  fused      (1 launch):   hc_pre_fused(merge_mode=1|2)

Wall-clock timing over `--iters` back-to-back launches per variant (one sync per
variant, not per launch, so launch pipelining is measured the way serving issues
it). Shapes cover decode batches (1-64 tokens, launch-bound) and prefill batches
(512-4096 tokens, bandwidth-bound) at the production hidden=4096 / hc_mult=4.

Also runnable under msprof (per-kernel Task Duration rows):
    msprof --delay=8 --duration=15 python tests/perf/hc_pre_fused.py -T 10
"""

import argparse
import time

import torch
import torch_npu  # noqa: F401

from xlite._C import Runtime, hc_act, hc_pre, hc_pre_fused, hc_split_sinkhorn, matmul, rmsnorm

HC_MULT = 4
MIX_HC = (2 + HC_MULT) * HC_MULT
NORM_EPS = 1e-6
HC_EPS = 1e-6
SINKHORN_ITERS = 20
HIDDEN = 4096
HC_DIM = HC_MULT * HIDDEN


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "-T", "--time", type=int, default=10, help="Seconds to sleep before the timed loop (msprof margin)"
    )
    parser.add_argument("-M", "--tokens", type=int, nargs="*", default=[1, 8, 64, 512, 2048], help="Token counts")
    parser.add_argument("-I", "--iters", type=int, default=200, help="Timed launches per variant")
    parser.add_argument("-W", "--warmup", type=int, default=20, help="Warmup launches per variant")
    parser.add_argument("-P", "--pool-mb", type=int, default=4096, help="Runtime pool MB")
    return parser.parse_args()


def make_inputs(n):
    torch.manual_seed(1234)
    x = torch.randn(n, HC_MULT, HIDDEN, dtype=torch.bfloat16, device="npu")
    x_flat = x.reshape(n, HC_DIM).contiguous()
    hc_fn = torch.randn(MIX_HC, HC_DIM, dtype=torch.float32, device="npu") * 0.02
    hc_scale = torch.randn(3, dtype=torch.float32, device="npu")
    hc_base = torch.randn(MIX_HC, dtype=torch.float32, device="npu") * 0.1
    pre_mix = torch.randn(n, HC_MULT, dtype=torch.float32, device="npu")
    post = torch.empty(n, HC_MULT, dtype=torch.float32, device="npu")
    comb = torch.empty(n, HC_MULT * HC_MULT, dtype=torch.float32, device="npu")
    y = torch.empty(n, HIDDEN, dtype=torch.bfloat16, device="npu")
    x_norm = torch.empty(n, HC_DIM, dtype=torch.float32, device="npu")
    mixes = torch.empty(n, MIX_HC, dtype=torch.float32, device="npu")
    pre = torch.empty(n, HC_MULT, dtype=torch.float32, device="npu")
    return x, x_flat, hc_fn, hc_scale, hc_base, pre_mix, post, comb, y, x_norm, mixes, pre


def bench(runtime, label, fn, warmup, iters):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.npu.synchronize()
    elapsed = (time.perf_counter() - t0) / iters * 1e6
    print(f"  {label:<28} {elapsed:10.2f} us/launch")
    return elapsed


T0 = time.time()


def main():
    args = parse_args()
    # Deterministic pre-fire wait: msprof's capture window is [delay, delay+duration]
    # and the first launch must land at ~T+0.5s inside it, so the wait must be exactly
    # T -- any drift pushes the fire outside the capture window.
    time.sleep(args.time)
    runtime = Runtime(0, size=args.pool_mb)
    empty_norm = torch.empty(0, dtype=torch.float32, device="npu")
    print(f"hidden={HIDDEN} hc_mult={HC_MULT} iters={args.iters} (us/launch, sync-per-variant)")
    print(
        f"[fire] launches start at t={time.time() - T0:.1f}s (must fall inside msprof's "
        f"[--delay, --delay+--duration] window)"
    )
    for n in args.tokens:
        x, x_flat, hc_fn, hc_scale, hc_base, pre_mix, post, comb, y, x_norm, mixes, pre = make_inputs(n)
        print(f"m={n}:")

        def chain_v4(
            x=x,
            x_flat=x_flat,
            x_norm=x_norm,
            hc_fn=hc_fn,
            mixes=mixes,
            hc_scale=hc_scale,
            hc_base=hc_base,
            post=post,
            comb=comb,
            y=y,
        ):
            rmsnorm(runtime, x_flat, empty_norm, x_norm, NORM_EPS, norm_dim=HC_DIM, cnt_per_token=1)
            matmul(runtime, x_norm, hc_fn, mixes, weight_nz=False, transpose=False)
            hc_act(runtime, mixes, hc_scale, hc_base, post, comb, HC_MULT, HC_EPS, SINKHORN_ITERS, x_resid=x, output=y)

        def chain_v41(
            x=x,
            pre_mix=pre_mix,
            x_flat=x_flat,
            x_norm=x_norm,
            hc_fn=hc_fn,
            mixes=mixes,
            hc_scale=hc_scale,
            hc_base=hc_base,
            pre=pre,
            post=post,
            comb=comb,
            y=y,
            n=n,
        ):
            rmsnorm(runtime, x_flat, empty_norm, x_norm, NORM_EPS, norm_dim=HC_DIM, cnt_per_token=1)
            matmul(runtime, x_norm, hc_fn, mixes, weight_nz=False, transpose=False)
            hc_split_sinkhorn(runtime, mixes, hc_scale, hc_base, pre, post, comb, HC_MULT, HC_EPS, SINKHORN_ITERS)
            hc_pre(runtime, x, pre_mix, y, n, HC_MULT, HIDDEN)

        def fused_v4(
            x_flat=x_flat,
            hc_fn=hc_fn,
            hc_scale=hc_scale,
            hc_base=hc_base,
            post=post,
            comb=comb,
            y=y,
        ):
            hc_pre_fused(
                runtime,
                x_flat,
                hc_fn,
                hc_scale,
                hc_base,
                post,
                comb,
                y,
                HC_MULT,
                NORM_EPS,
                HC_EPS,
                SINKHORN_ITERS,
                merge_mode=1,
            )

        def fused_v41(
            x_flat=x_flat,
            hc_fn=hc_fn,
            hc_scale=hc_scale,
            hc_base=hc_base,
            pre=pre,
            post=post,
            comb=comb,
            y=y,
            pre_mix=pre_mix,
        ):
            hc_pre_fused(
                runtime,
                x_flat,
                hc_fn,
                hc_scale,
                hc_base,
                post,
                comb,
                y,
                HC_MULT,
                NORM_EPS,
                HC_EPS,
                SINKHORN_ITERS,
                merge_mode=2,
                pre=pre,
                pre_mix=pre_mix,
            )

        bench(runtime, "chain V4 (3 launches)", chain_v4, args.warmup, args.iters)
        bench(runtime, "fused V4 (1 launch)", fused_v4, args.warmup, args.iters)
        bench(runtime, "chain V4.1 (4 launches)", chain_v41, args.warmup, args.iters)
        bench(runtime, "fused V4.1 (1 launch)", fused_v41, args.warmup, args.iters)

    # Stay alive past msprof's --delay+--duration capture window: the profiler only
    # parses a session whose target process outlives the whole window, so the exit
    # sleep must cover delay+duration minus the (short) bench phase. 2T+10 covers
    # the usual delay≈T, duration≤2T.
    if args.time:
        time.sleep(args.time * 2 + 10)


if __name__ == "__main__":
    main()
