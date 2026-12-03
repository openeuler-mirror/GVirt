#!/usr/bin/python3
#
# Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""silu_and_mul kernel tests (migrated from the legacy loop script).

Collected by the default pytest run; also directly executable:
``python tests/kernels/test_silu_and_mul.py``.

bf16 width contract (issues #39/#40/#38): the bf16 variant stages each row
segment in a 30-bytes-per-padded-column UB layout, so its single-segment
maximum is ROUND_DOWN(UB_SIZE / 30, 64) = 6528 on C220 (issue #39; the old
raw-column bound 6554 overran UB by 1152B for dim_split in (6528, 6554]).
Wider rows halve into more segments and keep working with no host-side cap.
Split-segment GM copies are block-rounded to 32B: segment widths that are
not 16-element multiples make the writes drift across segment/row boundaries
(racy boundary columns), odd tail columns are dropped, and on C220 residues
below 8 elements escalate to an MTE trap — all pre-existing defect behavior
tracked by issue #38: this suite asserts completion/capacity for such widths,
not their output values. Widths whose block-rounded copies also overrun the
tensor end by 16B (6544/13088/26176 — newly reachable once the bound is
tightened; pre-fix their GM copies were exact and only UB overflowed, and
the overrun's collateral can zero later tensors of the same process) run in
subprocess isolation with completion-only assertions until issue #38 lands
an aligned split.
"""

import subprocess
import sys

import pytest
import torch
import torch_npu  # noqa: F401

from xlite._C import silu_and_mul

M = 41  # rows, matches the legacy script and the issue #40 reproduction
DIMS = [2304, 6400]

# fp32 op-order flips the final rounding by 1 output ULP; a 1-ULP bf16 error
# is 2^-7 = 0.78% relative, so bf16 needs an ULP-aware rtol. The clamp output
# magnitude scales ~ L*L, and fp16 silu underflows for gate < -11.09 (error
# <= 1.693e-4 * limit, absorbed by atol).
TOLERANCES = {
    torch.float: (2e-5, 2e-3),
    torch.float16: (2e-5, 2e-3),
    torch.bfloat16: (2e-2, 1e-2),
}
CLAMP_TOLERANCES = {
    torch.float: (2e-5, 2e-3),
    torch.float16: (2e-3, 2e-3),
    torch.bfloat16: (2e-2, 1e-2),
}

# Hidden-size byte budget of one UB piece (SILU_AND_MUL_MAX_HIDDENSIZE_BYTES,
# issue #40): fp16/fp32 slices wider than 38912 bytes hang the tile loop, so
# the host rejects them; bf16 splits wide rows and is exempt — 19520 is
# split-aligned (4 x 4880, 32B segments), unaligned widths (e.g. 19457) drop
# the dim % split tail columns (pre-existing defect, out of scope).
HIDDEN_BUDGET_DIMS = [
    (torch.float, 9728, True),
    (torch.float16, 19456, True),
    (torch.bfloat16, 19520, True),
    (torch.float, 9729, False),  # issue #40 repro
    (torch.float16, 19457, False),
]
HIDDEN_BUDGET_IDS = [
    "fp32-9728",
    "fp16-19456",
    "bf16-19520-split",
    "fp32-9729-rejected",
    "fp16-19457-rejected",
]

# bf16 single-segment UB capacity (issue #39): the six staging buffers cost
# 30 bytes per *padded* column (5 fp32 + 5 bf16 views; padded_dim =
# ROUND_UP(dim_split, 64)), so the widest single segment is
# ROUND_DOWN(UB_SIZE / 30, 64) = 6528 on C220. The old raw-column bound 6554
# staged 30 * ROUND_UP(6554, 64) = 197760B, 1152B past the 196608B UB.
# 6528 is the new single-segment maximum; 13024 splits with padded_dim = 6528
# (the tightest layout that occurs); 13056 splits with dim_split = 6528
# exactly. All three are 32B-aligned segment widths with full coverage.
BF16_SPLIT_CAP_DIMS = [6528, 13024, 13056]
BF16_SPLIT_CAP_IDS = ["single-6528", "split-padded6528-13024", "split-dimsplit6528-13056"]

# Widths whose halving chain used to land dim_split in (6528, 6554] — the
# danger bands [6529*2^k, 6554*2^k + 2^k - 1] (issue #39) — faulted the vector
# core (aclError 507035, hard device wedge) or silently overran UB; post-fix
# they halve once more and complete with the layout at half the budget.
# 6529/13058 halve onto the 16-element-aligned segment width 3264, so their
# GM copies are exact 32B multiples: only the dim % split tail columns stay
# uncovered (issue #38, out of scope) and the covered prefix
# [0, split * dim_split) is deterministic and value-asserted in the test.
BF16_BAND_COMPLETION_DIMS = [6529, 13058]
BF16_BAND_COMPLETION_IDS = ["band-k0-6529", "band-k1-13058"]

# 6544/13088/26176 halve onto the segment width 3272, which is NOT a
# 16-element multiple: the block-rounded GM copies race across segment
# boundaries and overrun the tensor end by 8 elements (16B) on the last
# row's last segment — a GM overrun only reachable once the bound is
# tightened (pre-fix these widths staged exact-copy 6544-wide segments
# that overflowed UB instead), and its collateral extends well past the
# overrun itself (measured: later tensors in the same process lost whole
# row ranges in about half the runs, layout-dependent). Root cause is the
# segment-width alignment defect tracked by issue #38 (out of scope);
# until it lands an aligned split, these widths run in a subprocess that
# asserts completion only — never in the pytest process (PR #769 review).
BF16_BAND_ISOLATED_DIMS = [6544, 13088, 26176]
BF16_BAND_ISOLATED_IDS = ["band-k0-6544", "band-k1-13088", "band-k2-26176"]


def _silu_mul_reference(gate, up, dtype):
    # Single-rounding semantics: silu in fp32, one final round to the dtype.
    return (torch.nn.functional.silu(gate.float()) * up.float()).to(dtype)


@pytest.mark.parametrize("dim", DIMS)
@pytest.mark.parametrize("dtype", TOLERANCES, ids=lambda x: str(x).removeprefix("torch."))
def test_silu_and_mul(runtime, dtype, dim):
    input = torch.randn(M, dim * 2, dtype=dtype)
    output = torch.empty(M, dim, dtype=dtype)
    d = input.shape[-1] // 2
    standard = _silu_mul_reference(input[..., :d], input[..., d:], dtype)

    torch.npu.synchronize()
    silu_and_mul(runtime, input, output)
    torch.npu.synchronize()

    atol, rtol = TOLERANCES[dtype]
    torch.testing.assert_close(standard, output, atol=atol, rtol=rtol)


@pytest.mark.parametrize("swiglu_limit", [2.0, 10.0])
@pytest.mark.parametrize("dim", DIMS)
@pytest.mark.parametrize("dtype", TOLERANCES, ids=lambda x: str(x).removeprefix("torch."))
def test_silu_and_mul_swiglu_limit(runtime, dtype, dim, swiglu_limit):
    """Clamp path: up = clamp(up, -L, L), gate = clamp(gate, max=L)."""
    input = torch.randn(M, dim * 2, dtype=dtype) * 20.0
    output = torch.empty(M, dim, dtype=dtype)
    d = input.shape[-1] // 2
    gate = torch.clamp(input[..., :d], max=swiglu_limit)
    up = torch.clamp(input[..., d:], min=-swiglu_limit, max=swiglu_limit)
    standard = _silu_mul_reference(gate, up, dtype)

    torch.npu.synchronize()
    silu_and_mul(runtime, input, output, swiglu_limit=swiglu_limit)
    torch.npu.synchronize()

    atol, rtol = CLAMP_TOLERANCES[dtype]
    torch.testing.assert_close(standard, output, atol=atol, rtol=rtol)


@pytest.mark.parametrize("dtype,dim,accepted", HIDDEN_BUDGET_DIMS, ids=HIDDEN_BUDGET_IDS)
def test_hidden_budget(runtime, dtype, dim, accepted):
    """At the 38912B hidden-slice budget: compute, or get host-rejected."""
    input = torch.randn(M, dim * 2, dtype=dtype)
    output = torch.empty(M, dim, dtype=dtype)

    if accepted:
        d = input.shape[-1] // 2
        standard = _silu_mul_reference(input[..., :d], input[..., d:], dtype)
        torch.npu.synchronize()
        silu_and_mul(runtime, input, output)
        torch.npu.synchronize()
        atol, rtol = TOLERANCES[dtype]
        torch.testing.assert_close(standard, output, atol=atol, rtol=rtol)
    else:
        torch.npu.synchronize()
        with pytest.raises(RuntimeError, match="must be <= 38912 bytes"):
            silu_and_mul(runtime, input, output)
        torch.npu.synchronize()


@pytest.mark.parametrize("dim", BF16_SPLIT_CAP_DIMS, ids=BF16_SPLIT_CAP_IDS)
def test_bf16_split_capacity(runtime, dim):
    """bf16 boundary widths around the issue #39 single-segment maximum.

    6528 (the new max, layout 30*6528 = 195840B, the tightest that fits UB),
    13024 (split, padded_dim == 6528) and 13056 (split, dim_split == 6528)
    must compute exactly: all segments are 32B-aligned with full coverage.
    """
    input = torch.randn(M, dim * 2, dtype=torch.bfloat16)
    output = torch.empty(M, dim, dtype=torch.bfloat16)
    d = input.shape[-1] // 2
    standard = _silu_mul_reference(input[..., :d], input[..., d:], torch.bfloat16)

    torch.npu.synchronize()
    silu_and_mul(runtime, input, output)
    torch.npu.synchronize()

    atol, rtol = TOLERANCES[torch.bfloat16]
    torch.testing.assert_close(standard, output, atol=atol, rtol=rtol)


@pytest.mark.parametrize("dim", BF16_BAND_COMPLETION_DIMS, ids=BF16_BAND_COMPLETION_IDS)
def test_bf16_band_widths_complete(runtime, dim):
    """issue #39 danger-band widths complete post-fix (they faulted before).

    The exact-burst band widths 6529/13058: pre-fix they faulted the vector
    core (aclError 507035) whenever the ping-pong second buffer got used
    (n_tokens * split > aivNum), or silently overran UB; post-fix they halve
    onto dim_split = 3264 and the padded layout is 30*3264 = 97920B, half the
    budget. Halving lands on a 16-element multiple, so every GM copy is an
    exact 32B multiple with no overrun: the covered prefix
    [0, split * dim_split) IS deterministic (6529 -> 2x3264 covers 6528,
    13058 -> 4x3264 covers 13056) and value-asserted; the dropped dim % split
    tail is issue #38 dirt (see the module-level notes). A clean-width canary
    afterwards proves the stream stayed usable. The block-overrun band widths
    (6544/13088/26176) are covered by the isolated test below.
    """
    input = torch.randn(M, dim * 2, dtype=torch.bfloat16)
    output = torch.empty(M, dim, dtype=torch.bfloat16)
    d = input.shape[-1] // 2
    standard = _silu_mul_reference(input[..., :d], input[..., d:], torch.bfloat16)

    torch.npu.synchronize()
    silu_and_mul(runtime, input, output)
    torch.npu.synchronize()

    # Exact-burst widths (halving lands on 3264 = 16-aligned, so every GM
    # copy is an exact 32B multiple with no overrun): assert the covered
    # prefix. 6529 -> 2 x 3264 covers 6528; 13058 -> 4 x 3264 covers 13056.
    covered = {6529: 6528, 13058: 13056}.get(dim)
    if covered is not None:
        atol, rtol = TOLERANCES[torch.bfloat16]
        torch.testing.assert_close(standard[:, :covered], output[:, :covered], atol=atol, rtol=rtol)

    canary_in = torch.randn(M, 2304 * 2, dtype=torch.bfloat16)
    canary_out = torch.empty(M, 2304, dtype=torch.bfloat16)
    canary_ref = _silu_mul_reference(canary_in[..., :2304], canary_in[..., 2304:], torch.bfloat16)
    silu_and_mul(runtime, canary_in, canary_out)
    torch.npu.synchronize()
    atol, rtol = TOLERANCES[torch.bfloat16]
    torch.testing.assert_close(canary_ref, canary_out, atol=atol, rtol=rtol)


@pytest.mark.parametrize("dim", BF16_BAND_ISOLATED_DIMS, ids=BF16_BAND_ISOLATED_IDS)
def test_bf16_band_widths_isolated(dim):
    """issue #39 band widths whose block-rounded GM copies overrun (isolated).

    6544/13088/26176 halve onto dim_split = 3272, which is not a 16-element
    multiple: burst_copy rounds the 3272 * 2B segment up to 205 * 32B, so the
    last row's last segment writes 8 elements past the output tensor end (the
    up-half read overruns the input the same way) and adjacent segments of a
    row overlap by 8 racy columns. Pre-fix these widths staged exact-copy
    6544-wide segments that only overflowed UB; the tightened bound makes the
    16B GM overrun newly reachable, and its collateral is not confined to 16B:
    measured, a plain run of dim=6544 followed by fresh tensor allocations
    zeroed the tail 31 of 41 rows of a later tensor in about half the runs,
    layout-dependent. So the width must not run in the pytest process at all,
    and even inside the child only completion is asserted — the op must
    finish, and a clean-width canary op on the same stream must finish too
    (the pre-fix UB overrun wedged the stream with 507035), but no value is
    checked because the overrun dirties the child's own later tensors as
    well. Root cause is issue #38 (out of scope); the widths can return to
    in-process value assertions once it lands an aligned split.
    """
    child = (
        "import torch, torch_npu; "
        "from xlite._C import Runtime, silu_and_mul; "
        f"torch.manual_seed({4321 + dim}); "
        "rt = Runtime(0, size=512); "
        f"x = torch.randn(41, {dim} * 2, dtype=torch.bfloat16, device='npu'); "
        f"y = torch.empty(41, {dim}, dtype=torch.bfloat16, device='npu'); "
        "silu_and_mul(rt, x, y); "
        "torch.npu.synchronize(); "
        "cx = torch.randn(41, 2304 * 2, dtype=torch.bfloat16, device='npu'); "
        "cy = torch.empty(41, 2304, dtype=torch.bfloat16, device='npu'); "
        "silu_and_mul(rt, cx, cy); "
        "torch.npu.synchronize()"
    )
    proc = subprocess.run(
        [sys.executable, "-c", child],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, proc.stderr[-500:]


@pytest.mark.broken
def test_bf16_issue39_literal_repro_6554():
    """Issue #39 literal repro dim=6554 — UB capacity fixed, correctness is #38's.

    Post-fix the staging layout for this width is 30*ROUND_UP(3277, 64) =
    99840B, far inside the 196608B UB — the capacity claim of issue #39 holds.
    The call itself still cannot serve this width reliably: the split segment
    width 3277 is not a 32B multiple, so the block-rounded GM copies hit the
    pre-existing defect tracked by issue #38; on C220 hardware this residue
    escalates from silent drift to an MTE trap (aclError 507035, vector-core
    exception) that wedges the device until process exit. The op is therefore
    run in a subprocess: it must never hang, and its failure must surface as
    a normal Python RuntimeError (fail loud, not silent corruption). Tracked
    as broken until #38 is fixed; opt in with ``pytest -m broken``.
    """
    child = (
        "import torch, torch_npu; "
        "from xlite._C import Runtime, silu_and_mul; "
        "torch.manual_seed(4321); "
        "rt = Runtime(0, size=512); "
        "x = torch.randn(41, 6554 * 2, dtype=torch.bfloat16, device='npu'); "
        "y = torch.empty(41, 6554, dtype=torch.bfloat16, device='npu'); "
        "silu_and_mul(rt, x, y); "
        "torch.npu.synchronize()"
    )
    proc = subprocess.run(
        [sys.executable, "-c", child],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode in (0, 1), proc.stderr[-500:]
    if proc.returncode == 1:
        assert "RuntimeError" in proc.stderr, proc.stderr[-500:]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
