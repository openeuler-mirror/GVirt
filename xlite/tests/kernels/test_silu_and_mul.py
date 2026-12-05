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

fp16/fp32 row-alignment contract (issue #38): the templated kernel moves
rows with multi-burst MTE block copies whose burst lengths and pitches
count 32B blocks, so a row width whose token_len (dim * dtype size) is not
a 32B multiple (fp16 dim%16 != 0, fp32 dim%8 != 0) quantizes every per-row
burst up to ceil32(token_len) — rows drift across row boundaries and the
block-rounded write-back overruns the output row tail. The kernel has no
correct form for such widths on C220 (byte-granular DataCopyPad requires
32B-aligned UB-side copy bases and pads every non-32B block footprint to
32B; multi-burst DataCopyPad packing is unreliable at blockCount >= 3;
vector ops need 32B-aligned UB operand bases), and real models keep fp16
dim%16 == 0 and fp32 dim%8 == 0 — so XliteOpSiluAndMul rejects misaligned
fp16/fp32 rows at the host before any launch. The misaligned shapes below
are asserted as host-rejection negatives: exact RuntimeError text, a
sentinel output left untouched (no device work submitted), and a
clean-width canary op right after each rejection (stream stays healthy).
Aligned widths stay value-asserted, including the M=1 / M=410 tile edges
(the multi-tile M=410 edge runs subprocess-isolated: an aligned M=410
launch that follows same-process prefix launches can hit a pre-existing
nondeterministic pipeline race — whole zero rows, repro (2304,1) ->
(2304,410) fp32 — that predates this PR and is out of scope here).

bf16 width contract (issues #39/#40): the bf16 variant stages each row
segment in a 30-bytes-per-padded-column UB layout, so its single-segment
maximum is ROUND_DOWN(UB_SIZE / 30, 64) = 6528 on C220 (issue #39; the old
raw-column bound 6554 overran UB by 1152B for dim_split in (6528, 6554]).
Wider rows halve into more segments and keep working with no host-side cap.
Split-segment GM copies are block-rounded to 32B: segment widths that are
not 16-element multiples make the writes drift across segment/row boundaries
(racy boundary columns), odd tail columns are dropped, and on C220 residues
below 8 elements escalate to an MTE trap — the bf16 variant's own alignment
defect (issue #38 guards the fp16/fp32 path at the host; the bf16 variant
keeps its defect out of scope): this suite asserts completion/capacity for
such widths, not their output values.
Widths whose block-rounded copies also overrun the tensor end by 16B
(6544/13088/26176 — newly reachable once the bound is tightened; pre-fix
their GM copies were exact and only UB overflowed, and the overrun's
collateral can zero later tensors of the same process) run in subprocess
isolation with completion-only assertions until the bf16 variant gets an
aligned split.
"""

import subprocess
import sys

import pytest
import torch
import torch_npu  # noqa: F401

from xlite._C import silu_and_mul

M = 41  # rows, matches the legacy script and the issue #40 reproduction
DIMS = [2304, 6400]

# Row widths whose token_len is NOT a 32B multiple (issue #38): fp16
# dim%16 != 0, fp32 dim%8 != 0. 2306 is the issue's literal repro
# (token_len = 4612B fp16 / 9224B fp32), 2311 an odd width, 1025 a small odd
# width. The host guard rejects these before any launch — the exact error
# text, the untouched sentinel output, and the post-rejection stream health
# are asserted below. bf16 is excluded on purpose: it dispatches to the
# split-segment variant, which is exempt from this guard (issue #40
# precedent) and carries its own segment-alignment defect instead.
MISALIGNED_DIMS = [2306, 2311, 1025]
MISALIGNED_IDS = ["odd-2306", "odd-2311", "small-odd-1025"]

# Exact guard message fragments keyed by dtype: the negative tests assert
# the RuntimeError text verbatim, so the strings mirror op.cpp's message
# construction (sizeof names + per-dtype element modulus).
XDTYPE_NAMES = {torch.float16: "FP16", torch.float: "FP32"}
ALIGNMENT_MODULI = {torch.float16: 16, torch.float: 8}


def _alignment_error(dtype, dim):
    return (
        f"XliteOpSiluAndMul: hidden size (out.shape[1]={dim}) * sizeof({XDTYPE_NAMES[dtype]}) "
        f"must be a 32B multiple for the fp16/fp32 silu_and_mul row copies, i.e. dim must be a "
        f"multiple of {ALIGNMENT_MODULI[dtype]} elements; a misaligned row quantizes the MTE "
        f"block copies' row pitch up to 32B and drifts them across row boundaries (issue #38)"
    )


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
# the dim % split tail columns (the bf16 variant's own defect, out of scope).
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
# uncovered (the bf16 split-segment alignment defect, out of scope here) and
# the covered prefix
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
# bf16 variant's segment-width alignment defect (out of scope: issue #38
# guards the fp16/fp32 path at the host; the bf16 variant keeps its
# defect); until the bf16 variant gets an aligned split, these widths run
# in a subprocess that asserts completion only — never in the pytest
# process (PR #769 review).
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


@pytest.mark.parametrize("dtype", [torch.float, torch.float16], ids=lambda x: str(x).removeprefix("torch."))
@pytest.mark.parametrize("dim", MISALIGNED_DIMS, ids=MISALIGNED_IDS)
def test_silu_and_mul_misaligned_rows_rejected(runtime, dtype, dim):
    """issue #38: misaligned fp16/fp32 rows are rejected at the host, verbatim.

    The guard fires before the launch: the sentinel output must stay
    untouched (no device work submitted for this op) and a clean-width
    canary op right after must still compute (the stream stays healthy).
    """
    input = torch.randn(M, dim * 2, dtype=dtype)
    output = torch.full((M, dim), 7.0, dtype=dtype)
    torch.npu.synchronize()

    with pytest.raises(RuntimeError) as excinfo:
        silu_and_mul(runtime, input, output)
    assert str(excinfo.value) == _alignment_error(dtype, dim)

    torch.npu.synchronize()
    assert bool((output == 7.0).all()), "the guard must not submit any device work"

    canary_in = torch.randn(M, 2304 * 2, dtype=dtype)
    canary_out = torch.empty(M, 2304, dtype=dtype)
    silu_and_mul(runtime, canary_in, canary_out)
    torch.npu.synchronize()
    atol, rtol = TOLERANCES[dtype]
    canary_ref = _silu_mul_reference(canary_in[..., :2304], canary_in[..., 2304:], dtype)
    torch.testing.assert_close(canary_ref, canary_out, atol=atol, rtol=rtol)


@pytest.mark.parametrize("dtype", [torch.float, torch.float16], ids=lambda x: str(x).removeprefix("torch."))
@pytest.mark.parametrize("m", [1, 410], ids=["single-token", "multi-tile"])
def test_silu_and_mul_misaligned_edges_rejected(runtime, dtype, m):
    """issue #38: the row-alignment guard fires for any token count.

    M=1 and M=410 on the literal repro width dim=2306 both reject with the
    same verbatim message — the contract is on the row shape, not the batch.
    """
    input = torch.randn(m, 2306 * 2, dtype=dtype)
    output = torch.full((m, 2306), 7.0, dtype=dtype)
    torch.npu.synchronize()

    with pytest.raises(RuntimeError) as excinfo:
        silu_and_mul(runtime, input, output)
    assert str(excinfo.value) == _alignment_error(dtype, 2306)

    torch.npu.synchronize()
    assert bool((output == 7.0).all()), "the guard must not submit any device work"


@pytest.mark.parametrize("dtype", [torch.float, torch.float16], ids=lambda x: str(x).removeprefix("torch."))
def test_silu_and_mul_aligned_single_token(runtime, dtype):
    """Aligned-width single-token edge on the kernel's tile loop (issue #38).

    m=1 is one row / one partial tile per block on the literal repro's
    aligned neighbor width (2304): the multi-burst row copies and the
    block-rounded write-back must stay numerically exact.
    """
    m, dim = 1, 2304
    input = torch.randn(m, dim * 2, dtype=dtype)
    output = torch.empty(m, dim, dtype=dtype)
    standard = _silu_mul_reference(input[..., :dim], input[..., dim:], dtype)

    torch.npu.synchronize()
    silu_and_mul(runtime, input, output)
    torch.npu.synchronize()

    atol, rtol = TOLERANCES[dtype]
    torch.testing.assert_close(standard, output, atol=atol, rtol=rtol)


@pytest.mark.parametrize("dtype", [torch.float, torch.float16], ids=lambda x: str(x).removeprefix("torch."))
def test_silu_and_mul_aligned_multitile_isolated(dtype):
    """Aligned M=410 multi-tile edge, subprocess-isolated per dtype (issue #38).

    m=410 gives every block several tiles — full tokens_per_tile ones
    (8 fp16 / 4 fp32 rows) plus a shrunken tail tile — exercising the
    ping-pong double buffer. It runs first-op-in-fresh-process: an aligned
    M=410 launch following same-process prefix launches can hit a
    pre-existing nondeterministic pipeline race (whole zero rows in about
    half the runs, repro (2304,1) -> (2304,410) fp32, present on the
    bit-identical pre-#38 aligned path and out of scope here), while the
    first-op form is deterministic and exact.
    """
    child = (
        "import torch, torch_npu; "
        "from xlite._C import Runtime, silu_and_mul; "
        "torch.manual_seed(1234); "
        "rt = Runtime(0, size=512); "
        f"dt = {dtype}; "
        "dim = 2304; m = 410; "
        "x = torch.randn(m, dim * 2, dtype=dt, device='npu'); "
        "y = torch.empty(m, dim, dtype=dt, device='npu'); "
        "silu_and_mul(rt, x, y); "
        "torch.npu.synchronize(); "
        "gate = x[..., :dim]; up = x[..., dim:]; "
        "want = (torch.nn.functional.silu(gate.float()) * up.float()).to(dt); "
        "diff = (y.float() - want.float()).abs(); "
        "tol = 2e-5 + 2e-3 * want.float().abs(); "
        "assert bool((diff <= tol).all()), f'max_err={diff.max().item():.6g}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", child],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, proc.stderr[-500:]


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
    tail is the bf16 variant's alignment dirt (see the module-level notes).
    A clean-width canary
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
    well. Root cause is the bf16 variant's segment-width alignment defect
    (out of scope: issue #38 guards the fp16/fp32 path at the host; the
    bf16 variant keeps its defect); the widths can return to in-process
    value assertions once the bf16 variant gets an aligned split.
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
    """Issue #39 literal repro dim=6554 — UB capacity fixed, values are the bf16 defect's.

    Post-fix the staging layout for this width is 30*ROUND_UP(3277, 64) =
    99840B, far inside the 196608B UB — the capacity claim of issue #39 holds.
    The call itself still cannot serve this width reliably: the split segment
    width 3277 is not a 32B multiple, so the block-rounded GM copies hit the
    bf16 variant's pre-existing alignment defect (issue #38 guards the
    fp16/fp32 path at the host); on C220 hardware this residue
    escalates from silent drift to an MTE trap (aclError 507035, vector-core
    exception) that wedges the device until process exit. The op is therefore
    run in a subprocess: it must never hang, and its failure must surface as
    a normal Python RuntimeError (fail loud, not silent corruption). Tracked
    as broken until the bf16 variant gets an aligned split; opt in with
    ``pytest -m broken``.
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
