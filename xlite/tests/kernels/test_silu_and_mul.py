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
Aligned widths stay value-asserted, including the M=1 / M=410 tile edges;
the multi-tile M=410 edge runs after same-process prefix launches (issue
#56's repro sequence (2304,1) -> (2304,410) fp32) — the op runs on the
XRuntime's private stream, so torch-side callers must synchronize the
current NPU stream before each call (the documented cross-stream input
contract); with that sync, in-process back-to-back launches are exact.

bf16 width contract (issues #39/#40/#55): the bf16 variant stages each row
segment in a 30-bytes-per-padded-column UB layout, so its single-segment
maximum is ROUND_DOWN(UB_SIZE / 30, 64) = 6528 on C220 (issue #39); wider
rows halve into more segments with no host-side cap. Since issue #55 every
segment width is a 16-element multiple and the row's last (shorter) segment
covers the tail columns, so every per-segment MTE copy is an exact 32B block
count: no drift across segment/row boundaries, no overrun past the tensor
tail. Rows that are not 16-element multiples cannot get an exact tail
segment — pre-fix they dropped tail columns silently (dim=19521), drifted
racy zeros across boundaries, overran the tail by 16B, and halved widths
below an 8-element residue faulted the vector core (aclError 507035,
dim=6554/78) — so the host rejects them (issue #55), mirroring the fp16/fp32
guard of issue #38.

The first xlite launch of a process has a caller-side ordering artifact
(issue #55 defect 4, observed as "bf16 dim=19520 M=4 writes no output"):
without a device sync after the tensor fills, torch's first-use op compile
can delay the fills past the kernel on the runtime's stream and the late
fill overwrites the result. It hits every dtype equally and disappears
behind a pre-call sync — which is also the cross-stream calling contract
(issue #56: the op runs on the runtime's private ACL stream, unordered
against the torch current stream), so every test syncs via
_sync_before_call() before silu_and_mul (fresh-process probe: M=4/19520
untouched without the sync, exact with it).
"""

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
# the host rejects them; bf16 splits wide rows (19520 = 4 x 4880, issue #55),
# unaligned widths (e.g. 19457) by the alignment guard below.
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

# bf16 rows that are not 16-element multiples (issue #55), host-rejected:
# 19521/19457 dropped tail columns, 6529/13058 band tails, 6554/78 faulted 507035.
BF16_MISALIGNED_DIMS = [19521, 19457, 6529, 13058, 6554, 78]
BF16_MISALIGNED_IDS = [
    "issue55-19521",
    "issue55-19457",
    "band-k0-6529",
    "band-k1-13058",
    "issue39-6554",
    "small-78",
]


def _bf16_alignment_error(dim):
    return (
        f"XliteOpSiluAndMul: hidden size (out.shape[1]={dim}) * sizeof(BF16) "
        f"must be a 32B multiple for the bf16 silu_and_mul split-segment copies, i.e. dim must "
        f"be a multiple of 16 elements; a misaligned row leaves a tail segment whose "
        f"block-rounded copies drift across row boundaries and past the tensor tail "
        f"(issue #55)"
    )


# Aligned widths whose last segment is shorter and covers the tail columns
# exactly (6544 = 2 x 3264 + 16 ... 78176 = 16 x 4880 + 96; issue #55).
BF16_TAIL_SEGMENT_DIMS = [6544, 9776, 13088, 13104, 26176, 78176]
BF16_TAIL_SEGMENT_IDS = [
    "tail16-6544",
    "tail16-9776",
    "tail32-13088",
    "tail48-13104",
    "tail64-26176",
    "tail96-78176",
]


def _silu_mul_reference(gate, up, dtype):
    # Single-rounding semantics: silu in fp32, one final round to the dtype.
    return (torch.nn.functional.silu(gate.float()) * up.float()).to(dtype)


def _sync_before_call():
    # silu_and_mul runs on the runtime's private ACL stream, unordered against
    # the torch current stream (issue #56): sync before the call so the input
    # fills are on device, else a late fill overwrites the output.
    torch.npu.synchronize()


@pytest.mark.parametrize("dim", DIMS)
@pytest.mark.parametrize("dtype", TOLERANCES, ids=lambda x: str(x).removeprefix("torch."))
def test_silu_and_mul(runtime, dtype, dim):
    input = torch.randn(M, dim * 2, dtype=dtype)
    output = torch.empty(M, dim, dtype=dtype)
    d = input.shape[-1] // 2
    standard = _silu_mul_reference(input[..., :d], input[..., d:], dtype)

    _sync_before_call()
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
    _sync_before_call()

    with pytest.raises(RuntimeError) as excinfo:
        silu_and_mul(runtime, input, output)
    assert str(excinfo.value) == _alignment_error(dtype, dim)

    torch.npu.synchronize()
    assert bool((output == 7.0).all()), "the guard must not submit any device work"

    canary_in = torch.randn(M, 2304 * 2, dtype=dtype)
    canary_out = torch.empty(M, 2304, dtype=dtype)
    _sync_before_call()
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
    _sync_before_call()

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

    _sync_before_call()
    silu_and_mul(runtime, input, output)
    torch.npu.synchronize()

    atol, rtol = TOLERANCES[dtype]
    torch.testing.assert_close(standard, output, atol=atol, rtol=rtol)


@pytest.mark.parametrize("dtype", [torch.float, torch.float16], ids=lambda x: str(x).removeprefix("torch."))
def test_silu_and_mul_aligned_multitile_inprocess(runtime, dtype):
    """Aligned M=410 multi-tile edge after same-process prefix launches (issue #56).

    The literal repro sequence — an aligned M=1 launch first, then M=410 —
    both value-asserted in process, each call preceded by
    torch.npu.synchronize() per the documented cross-stream input contract.
    m=410 gives every block several tiles — full tokens_per_tile ones
    (8 fp16 / 4 fp32 rows) plus a shrunken tail tile — exercising the
    ping-pong double buffer.

    Why the per-call sync: the kernel executes on the XRuntime's private
    stream while the input-producing kernels (torch.randn) run on torch's
    current NPU stream, and nothing orders the two (issue #56). The first
    launch in a process is accidentally serialized by the kernel-module
    load, but later launches race the input producer and can read
    not-yet-written pages — fresh device pages read as zero, so whole rows
    come out exactly 0 (silu(0) * 0) and the zeroed region tracks the
    producer's write frontier at the tensor tail (a known cross-stream
    behavior, not a kernel bug; ~25% of unsynced repro runs, 5-23 rows).
    With inputs stable, back-to-back launches are bit-exact — the
    EVENT_ID0/1 MTE3_MTE2 ping-pong handshake is self-contained across
    launches. The sequence repeats twice: by the second round the
    module-load serialization is long gone, so the contract sync, not
    accidental serialization, is what keeps the values exact.
    """
    dim = 2304
    for _ in range(2):
        results = []
        for m in (1, 410):
            input = torch.randn(m, dim * 2, dtype=dtype)
            output = torch.empty(m, dim, dtype=dtype)
            standard = _silu_mul_reference(input[..., :dim], input[..., dim:], dtype)
            _sync_before_call()
            silu_and_mul(runtime, input, output)
            results.append((standard, output))
        torch.npu.synchronize()
        atol, rtol = TOLERANCES[dtype]
        for standard, output in results:
            torch.testing.assert_close(standard, output, atol=atol, rtol=rtol)


@pytest.mark.parametrize("dtype", [torch.float, torch.float16], ids=lambda x: str(x).removeprefix("torch."))
def test_silu_and_mul_launch_chain(runtime, dtype):
    """Same-process launch chain, every launch value-asserted (issue #56).

    [1, 410, 410, 1] on the repro width keeps both the small-M prefix (the
    literal repro's poisoner) and a multi-tile launch in each role — prefix
    and warm follower — with fresh inputs per launch and the documented
    per-call sync contract. The kernel's EVENT_ID0/1 MTE3_MTE2 ping-pong
    handshake is self-contained across launches (measured: back-to-back
    launches with stable inputs are bit-exact), so this chain asserts the
    contract discipline end to end: every launch, in every role, computes
    exactly.
    """
    dim = 2304
    results = []
    for m in (1, 410, 410, 1):
        input = torch.randn(m, dim * 2, dtype=dtype)
        output = torch.empty(m, dim, dtype=dtype)
        standard = _silu_mul_reference(input[..., :dim], input[..., dim:], dtype)
        _sync_before_call()
        silu_and_mul(runtime, input, output)
        results.append((standard, output))
    torch.npu.synchronize()
    atol, rtol = TOLERANCES[dtype]
    for standard, output in results:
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

    _sync_before_call()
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
        _sync_before_call()
        silu_and_mul(runtime, input, output)
        torch.npu.synchronize()
        atol, rtol = TOLERANCES[dtype]
        torch.testing.assert_close(standard, output, atol=atol, rtol=rtol)
    else:
        _sync_before_call()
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

    _sync_before_call()
    silu_and_mul(runtime, input, output)
    torch.npu.synchronize()

    atol, rtol = TOLERANCES[torch.bfloat16]
    torch.testing.assert_close(standard, output, atol=atol, rtol=rtol)


@pytest.mark.parametrize("dim", BF16_MISALIGNED_DIMS, ids=BF16_MISALIGNED_IDS)
def test_bf16_misaligned_rows_rejected(runtime, dim):
    """issue #55: misaligned bf16 rows are host-rejected, verbatim, with an untouched sentinel and a post-rejection canary."""
    input = torch.randn(M, dim * 2, dtype=torch.bfloat16)
    output = torch.full((M, dim), 7.0, dtype=torch.bfloat16)
    _sync_before_call()

    with pytest.raises(RuntimeError) as excinfo:
        silu_and_mul(runtime, input, output)
    assert str(excinfo.value) == _bf16_alignment_error(dim)

    torch.npu.synchronize()
    assert bool((output == 7.0).all()), "the guard must not submit any device work"

    canary_in = torch.randn(M, 2304 * 2, dtype=torch.bfloat16)
    canary_out = torch.empty(M, 2304, dtype=torch.bfloat16)
    _sync_before_call()
    silu_and_mul(runtime, canary_in, canary_out)
    torch.npu.synchronize()
    atol, rtol = TOLERANCES[torch.bfloat16]
    canary_ref = _silu_mul_reference(canary_in[..., :2304], canary_in[..., 2304:], torch.bfloat16)
    torch.testing.assert_close(canary_ref, canary_out, atol=atol, rtol=rtol)


@pytest.mark.parametrize("m", [1, 4, 410], ids=["single-token", "m4", "multi-tile"])
def test_bf16_misaligned_edges_rejected(runtime, m):
    """issue #55: the bf16 alignment guard fires for any token count (M=1/4/410 on dim=19521)."""
    input = torch.randn(m, 19521 * 2, dtype=torch.bfloat16)
    output = torch.full((m, 19521), 7.0, dtype=torch.bfloat16)
    _sync_before_call()

    with pytest.raises(RuntimeError) as excinfo:
        silu_and_mul(runtime, input, output)
    assert str(excinfo.value) == _bf16_alignment_error(19521)

    torch.npu.synchronize()
    assert bool((output == 7.0).all()), "the guard must not submit any device work"


@pytest.mark.parametrize("dim", BF16_TAIL_SEGMENT_DIMS, ids=BF16_TAIL_SEGMENT_IDS)
def test_bf16_aligned_split_tail_segments(runtime, dim):
    """issue #55: the aligned split covers the tail columns exactly, in-process (the 6544 class used to need isolation)."""
    input = torch.randn(M, dim * 2, dtype=torch.bfloat16)
    output = torch.empty(M, dim, dtype=torch.bfloat16)
    d = input.shape[-1] // 2
    standard = _silu_mul_reference(input[..., :d], input[..., d:], torch.bfloat16)

    _sync_before_call()
    silu_and_mul(runtime, input, output)
    torch.npu.synchronize()

    atol, rtol = TOLERANCES[torch.bfloat16]
    torch.testing.assert_close(standard, output, atol=atol, rtol=rtol)


@pytest.mark.parametrize("dim", [19520, 6544], ids=["issue40-19520", "issue55-6544"])
@pytest.mark.parametrize("m", [1, 4, 41, 410], ids=["single-token", "m4-observed", "m41", "multi-tile"])
def test_bf16_aligned_m_edges(runtime, dim, m):
    """issue #55 defect 4 / #56 contract: M=4/19520 is exact behind a pre-call sync; the kernel is exact at every M edge."""
    input = torch.randn(m, dim * 2, dtype=torch.bfloat16)
    output = torch.empty(m, dim, dtype=torch.bfloat16)
    d = input.shape[-1] // 2
    standard = _silu_mul_reference(input[..., :d], input[..., d:], torch.bfloat16)

    _sync_before_call()
    silu_and_mul(runtime, input, output)
    torch.npu.synchronize()

    atol, rtol = TOLERANCES[torch.bfloat16]
    torch.testing.assert_close(standard, output, atol=atol, rtol=rtol)


@pytest.mark.parametrize("swiglu_limit", [2.0, 10.0])
@pytest.mark.parametrize("dim", [6544, 19520], ids=["issue55-6544", "issue40-19520"])
def test_bf16_aligned_split_clamp(runtime, dim, swiglu_limit):
    """Clamp path on the issue #55 shapes, including the shorter tail segment."""
    input = torch.randn(M, dim * 2, dtype=torch.bfloat16) * 20.0
    output = torch.empty(M, dim, dtype=torch.bfloat16)
    d = input.shape[-1] // 2
    gate = torch.clamp(input[..., :d], max=swiglu_limit)
    up = torch.clamp(input[..., d:], min=-swiglu_limit, max=swiglu_limit)
    standard = _silu_mul_reference(gate, up, torch.bfloat16)

    _sync_before_call()
    silu_and_mul(runtime, input, output, swiglu_limit=swiglu_limit)
    torch.npu.synchronize()

    atol, rtol = CLAMP_TOLERANCES[torch.bfloat16]
    torch.testing.assert_close(standard, output, atol=atol, rtol=rtol)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
