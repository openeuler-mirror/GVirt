#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""Correctness tests for the experts_counts_sum kernel.

The kernel reduces the per-DP-rank per-expert token count matrix
``experts_counts_input`` (shape [ep_size, n_routed_experts]) two ways:
``tokens_per_epgroup[dp, ep]`` sums each DP rank's counts inside EP group
``ep`` (Phase 1, rows partitioned across blocks), and
``experts_counts_output[e]`` sums each expert's counts over all DP ranks
(Phase 2, a single block). Phase 2 lands on the first idle block when one
exists (ep_size < GetBlockNum()); otherwise it lands on block 0, which also
ran Phase 1 — the same-block regime of issue #45. The kernel closes the
cross-phase overlap by isolating the phases' UB regions (Phase 2 stages past
the whole Phase 1 window, no fence needed), while the Phase 1 loop keeps its
MTE3 -> V fence: each row iteration's Duplicate re-zeroes epCountsLocal while
the previous iteration's write-out may still be reading it, a race that only
multi-row blocks (ep_size > block count) expose.
Single-node deployments (ep_size <= 8) never leave the idle-block path, so
these tests probe the launch block count and target both regimes, including
the ep_size >= block-count boundary that production never reaches.

Also directly executable: ``python tests/kernels/test_experts_counts_sum.py``.
"""

import sys

import pytest
import torch
import torch_npu  # noqa: F401

from xlite._C import bench_empty, experts_counts_sum

XLITE_COVERAGE_KERNEL_PREFIXES = ("bench_aiv", "experts_counts_sum")

# Cross-block shapes (ep_size below the block count): the production
# single-node regime, plus a 384-expert ep16 scenario.
CROSS_BLOCK_SHAPES = [(160, 8), (160, 16), (256, 8), (256, 16), (384, 16)]

# The shape envelope XliteOpExpertsCountsSum enforces at the host (issue #45):
# component bounds from csrc/kernels/kernel_param.h, duplicated here because the
# constants live in C++ (the envelope_reject cases pin them too).
ENVELOPE_MAX_EXPERTS = 384
ENVELOPE_MAX_EP_SIZE = 120

STRESS_ITERS = 200


def _block_count(runtime):
    """AIV block count experts_counts_sum is launched with (rt.aivNum)."""
    return bench_empty(runtime, "aiv")


def _same_block_shapes(blocks):
    """Shapes whose Phase 2 must land on block 0 (ep_size >= block count).

    ep_size == blocks is the exact boundary (ep_size < GetBlockNum() is
    false at equality, so phase2Block picks block 0); ep_size above it is
    the issue #45 regime, sized to at least 64 as in the issue report.
    Every n_routed_experts keeps the kernel's divisibility contract
    (n_routed_experts % ep_size == 0). The launch block count is
    per-architecture (48 on 910B, 72 on the 950PR A5), so each derived
    component is clamped into the host envelope n_routed_experts <=
    ENVELOPE_MAX_EXPERTS and ep_size <= ENVELOPE_MAX_EP_SIZE (issue #47:
    the raw multiplier of 5 derived 400 experts from the A5's 72 blocks
    and tripped the host fail-fast instead of the kernel): a multiplier
    degrades to the largest factor that keeps the shape inside the
    envelope, and ep_hi saturates at the bound. The clamps are no-ops
    wherever the raw derivation already fits — 910B's 48 blocks keep
    (240, 48) and (256, 64) — while the fixed 120-rank shape keeps
    carrying the envelope-corner coverage regardless of the block count:
    three-row blocks (two consecutive loop-carried handoffs per block)
    and the highest tested occupancy of the isolated layout (~176KB of
    the 192KB budget). With more than ENVELOPE_MAX_EP_SIZE blocks the
    same-block regime is unreachable inside the envelope at all (its
    ep_size >= blocks would exceed the bound), so this skips instead of
    deriving an out-of-envelope shape.
    """
    if blocks > ENVELOPE_MAX_EP_SIZE:
        pytest.skip(
            f"same-block regime unreachable inside the envelope: its "
            f"ep_size >= blocks={blocks} would exceed ep_size <= {ENVELOPE_MAX_EP_SIZE}"
        )
    ep_hi = min(max(64, blocks + 8), ENVELOPE_MAX_EP_SIZE)
    n_hi = 256 if 256 % ep_hi == 0 else ep_hi * min(5, ENVELOPE_MAX_EXPERTS // ep_hi)
    n_edge = blocks * min(5, ENVELOPE_MAX_EXPERTS // blocks)
    return [(n_edge, blocks), (n_hi, ep_hi), (360, ENVELOPE_MAX_EP_SIZE)]


def _run_once(runtime, n_routed_experts, ep_size):
    """One launch plus an exact comparison against the CPU reference."""
    experts_ep_group = n_routed_experts // ep_size

    experts_counts_input = torch.randint(0, 20, (ep_size, n_routed_experts), dtype=torch.int32)
    # Poison the outputs: every element must be overwritten by the kernel.
    tokens_per_epgroup = torch.full((ep_size, ep_size), -1, dtype=torch.int32)
    experts_counts_output = torch.full((n_routed_experts,), -1, dtype=torch.int32)

    torch.npu.synchronize()
    experts_counts_sum(runtime, experts_counts_input, tokens_per_epgroup, experts_counts_output, n_routed_experts)
    torch.npu.synchronize()

    inp = experts_counts_input.cpu()
    ref_epg = inp.reshape(ep_size, ep_size, experts_ep_group).sum(-1)
    ref_out = inp.sum(0)
    assert torch.equal(tokens_per_epgroup.cpu(), ref_epg)
    assert torch.equal(experts_counts_output.cpu(), ref_out)


@pytest.mark.parametrize("n_routed_experts, ep_size", CROSS_BLOCK_SHAPES, ids=lambda x: str(x))
def test_experts_counts_sum_cross_block(runtime, n_routed_experts, ep_size):
    """Idle-block Phase 2: the production single-node regime."""
    _run_once(runtime, n_routed_experts, ep_size)


def test_experts_counts_sum_same_block(runtime):
    """Phase 2 on block 0 right after that block's Phase 1 run.

    With ep_size at or above the launch block count, block 0 runs both
    phases back to back: Phase 2 stages its buffers past the Phase 1 UB
    window (the disjoint layout that replaced the MTE3 -> MTE2 handoff
    fence), and blocks holding several rows keep firing the Phase 1
    loop-carried MTE3 -> V fence (issue #45). Both paths are unreached in
    production, so this is their first functional validation on hardware.
    """
    for n_routed_experts, ep_size in _same_block_shapes(_block_count(runtime)):
        _run_once(runtime, n_routed_experts, ep_size)


@pytest.mark.parametrize("n_routed_experts, ep_size", [(512, 16), (256, 128)], ids=lambda x: str(x))
def test_experts_counts_sum_envelope_reject(runtime, n_routed_experts, ep_size):
    """Out-of-envelope shapes fail fast at the host instead of reaching the kernel.

    The host enforces the component bounds n_routed_experts <= 384 and
    ep_size <= 120 (the envelope whose UB corner is compile-time checked in
    csrc/kernels/experts_counts_sum.cpp); the layout math itself stays in
    the kernel (r2 review). Both shapes keep the divisibility contract, so
    the rejection is purely the envelope: 512 experts trips the expert
    bound, 128 ranks trips the ep_size bound — the pre-fix kernel would
    have overflowed UB silently on such scales.
    """
    experts_counts_input = torch.randint(0, 20, (ep_size, n_routed_experts), dtype=torch.int32)
    tokens_per_epgroup = torch.full((ep_size, ep_size), -1, dtype=torch.int32)
    experts_counts_output = torch.full((n_routed_experts,), -1, dtype=torch.int32)

    torch.npu.synchronize()
    with pytest.raises(
        RuntimeError,
        match=r"exceeds the supported envelope \(n_routed_experts <= 384, "
        r"ep_size <= 120\)",
    ):
        experts_counts_sum(runtime, experts_counts_input, tokens_per_epgroup, experts_counts_output, n_routed_experts)
    torch.npu.synchronize()


def test_experts_counts_sum_same_block_stress(runtime):
    """High-frequency same-block loop: the race window under repeat fire.

    The Phase 1 write-out / next-iteration Duplicate overlap the loop-carried
    fence closes is probabilistic, so deterministic reproduction is not
    possible; a soak of back-to-back launches is the observable stability
    proxy (it also guards the cross-phase disjoint layout, whose pre-fix
    reuse form corrupted rows at a similar rate).
    """
    blocks = _block_count(runtime)
    _, (n_routed_experts, ep_size), _ = _same_block_shapes(blocks)
    experts_ep_group = n_routed_experts // ep_size

    torch.manual_seed(45)
    experts_counts_input = torch.randint(0, 20, (ep_size, n_routed_experts), dtype=torch.int32)
    ref_epg = experts_counts_input.cpu().reshape(ep_size, ep_size, experts_ep_group).sum(-1)
    ref_out = experts_counts_input.cpu().sum(0)
    tokens_per_epgroup = torch.full((ep_size, ep_size), -1, dtype=torch.int32)
    experts_counts_output = torch.full((n_routed_experts,), -1, dtype=torch.int32)

    torch.npu.synchronize()
    for _ in range(STRESS_ITERS):
        experts_counts_sum(runtime, experts_counts_input, tokens_per_epgroup, experts_counts_output, n_routed_experts)
        torch.npu.synchronize()
        assert torch.equal(tokens_per_epgroup.cpu(), ref_epg)
        assert torch.equal(experts_counts_output.cpu(), ref_out)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
