#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""EPLB fused-remap correctness: the MoE gate ops (softmax / sigmoid / sqrtsoftplus_hash)
scatter each token row t through table[t % num_rows] (the upstream expert_replica_routing_table,
per-token-row replica rotation baked in), and the permutation op records per-physical-expert
dispatch counts into the bound load view gated by the device-side flag.

The table is built exactly like vllm-ascend's build_expert_replica_routing_table:
    table[row][L] = logical_to_physical[L][(row + ep_rank + L) % replica_count[L]]
so consecutive tokens alternate between a duplicated expert's replicas — the tie-splitting
strategy instead of pinning one replica per logical expert.

Collected by the default pytest run; also directly executable:
``python tests/kernels/test_eplb_gate_topk.py``.
"""

import sys

import numpy as np
import pytest
import torch
import torch_npu  # noqa: F401

from xlite._C import permutation, sigmoid_topk, softmax_topk, sqrtsoftplus_hash_topk

XLITE_COVERAGE_KERNEL_PREFIXES = (
    "permutation",
    "sigmoid_topk_",
    "softmax_topk_",
    "sqrtsoftplus_hash_topk_",
)

N_LOGICAL = 64
NUM_REDUNDANT = 16
N_OUT = N_LOGICAL + NUM_REDUNDANT
NUM_ROWS = 8  # < n_tokens, exercises the t % num_rows wraparound
EP_RANK = 1  # non-zero rank term: rank 0 and 1 de-phase replica rotation
TOPK = 8
N_TOKENS = 40  # > NUM_ROWS: 5 full wraparound cycles over the 8 rows

DTYPES = [torch.bfloat16, torch.float32]
DTYPE_IDS = [str(d).removeprefix("torch.") for d in DTYPES]


def build_table():
    """Upstream build_expert_replica_routing_table, numpy reimplementation.

    Redundant slots host duplicates of the first NUM_REDUNDANT logical experts: expert i<16
    exists on physical i and 64+i (i.e. on rank 0's and rank 1's local slices at EP=2).
    """
    l2p = []
    for i in range(N_LOGICAL):
        l2p.append([i, N_LOGICAL + i] if i < NUM_REDUNDANT else [i])
    rows = np.arange(NUM_ROWS, dtype=np.int64)[:, None]
    table = np.zeros((NUM_ROWS, N_LOGICAL), dtype=np.int64)
    for logical in range(N_LOGICAL):
        count = len(l2p[logical])
        idx = (rows + EP_RANK + logical) % count
        table[:, logical] = np.asarray(l2p[logical])[idx[:, 0]]
    return table.astype(np.int32), l2p


def remap_reference(ref_w, ref_idx):
    """Scatter the dense [tokens, top_k] outputs through table[t % num_rows] to physical slots."""
    table, _ = build_table()
    ref_w = np.asarray(ref_w)
    ref_idx = np.asarray(ref_idx)
    out_sparse = np.zeros((N_TOKENS, N_OUT), dtype=np.float32)
    out_bitmap = np.zeros((N_TOKENS, (N_OUT + 7) // 8), dtype=np.uint8)
    for t in range(N_TOKENS):
        row = table[t % NUM_ROWS]
        for k in range(ref_idx.shape[1]):
            phy = row[ref_idx[t, k]]
            out_sparse[t, phy] = ref_w[t, k]
            out_bitmap[t, phy // 8] |= 1 << (phy % 8)
    return out_sparse, out_bitmap


def bitmap_slots(row):
    return set(np.where(np.unpackbits(row, bitorder="little")[:N_OUT])[0].tolist())


def softmax_ref(scores):
    probs = scores.softmax(dim=-1)
    w, idx = torch.topk(probs, TOPK, dim=-1)
    w = w / w.sum(dim=-1, keepdim=True)
    return w.numpy(), idx.numpy()


def sigmoid_ref(scores):
    act = scores.sigmoid()
    biased = act + 0.3
    _, idx = torch.topk(biased, TOPK, dim=-1)
    w = act.gather(1, idx)
    w = w / w.sum(dim=-1, keepdim=True)
    w = w * 2.5
    return w.numpy(), idx.numpy()


def sqrtsoftplus_ref(scores):
    original = torch.nn.functional.softplus(scores).sqrt()
    biased = original + 0.2
    _, idx = torch.topk(biased, TOPK, dim=-1)
    w = original.gather(1, idx)
    w = w / w.sum(dim=-1, keepdim=True)
    w = w * 1.5
    return w.numpy(), idx.numpy()


def sqrtsoftplus_hash_ref(scores, tid2eid, top_k):
    original = torch.nn.functional.softplus(scores).sqrt()
    idx = tid2eid[:N_TOKENS]
    w = original.gather(1, idx)
    w = w / w.sum(dim=-1, keepdim=True)
    w = w * 1.5
    return w.numpy(), idx.numpy()


def assert_gate_outputs(out_weights, out_routing, exp_sparse, dtype, tag):
    """Tie-tolerant gate comparison.

    bf16 tiers like the per-op kernel tests: the kernel rounds to bf16 only at the output DMA
    while the reference rounds through dtype at every step (~1-2 ULP of legitimate divergence).
    Slot sets must match except a <=2-slot boundary flip of two near-tie experts (the kernel's
    fp32 exp/div chain can rank two equal-within-noise experts differently than torch; anything
    beyond that — e.g. a wrong table row — is a real defect).
    """
    w_atol = 1e-5 if dtype == torch.float32 else 4e-3
    x_sparse = out_weights.float().cpu().numpy()
    x_bitmap = out_routing.cpu().numpy().view(np.uint8)
    for t in range(N_TOKENS):
        xnz = np.nonzero(x_sparse[t])[0]
        enz = np.nonzero(exp_sparse[t])[0]
        assert len(xnz) == TOPK, f"{tag} (dtype={dtype}): token {t} selected {len(xnz)} slots"
        # Weight multiset must match regardless of slot order (a rank swap keeps the weights).
        assert np.allclose(np.sort(x_sparse[t][xnz]), np.sort(exp_sparse[t][enz]), atol=w_atol, rtol=1e-2), (
            f"{tag} (dtype={dtype}): token {t} weights mismatch\nkernel={x_sparse[t][xnz]}\nexpected={exp_sparse[t][enz]}"
        )
        assert bitmap_slots(x_bitmap[t]) == set(xnz.tolist()), (
            f"{tag} (dtype={dtype}): token {t} bitmap slots != weight slots"
        )
        xslots, eslots = set(xnz.tolist()), set(enz.tolist())
        if xslots != eslots:
            sym = sorted(xslots ^ eslots)
            assert len(sym) <= 2, f"{tag} (dtype={dtype}): token {t} slot sets differ: {sym}"
            wa = x_sparse[t][sym[0]] if sym[0] in xslots else exp_sparse[t][sym[0]]
            wb = x_sparse[t][sym[1]] if sym[1] in xslots else exp_sparse[t][sym[1]]
            assert abs(wa - wb) <= 1e-2, (
                f"{tag} (dtype={dtype}): token {t} non-tie slot flip (|{wa:.4f}-{wb:.4f}| > 1e-2): {sym}"
            )


def call_gate(runtime, gate, scores, indices_helper, out_weights, out_routing, replica_table):
    if gate == "softmax":
        softmax_topk(runtime, scores, indices_helper, out_weights, out_routing, TOPK, True, replica_table)
    elif gate == "sigmoid":
        # Constant bias so the kernel and the pure-torch reference see identical values.
        bias = torch.full((N_LOGICAL,), 0.3, dtype=torch.float32, device="cpu").npu()
        sigmoid_topk(
            runtime, scores, indices_helper, bias, 2.5, out_weights, out_routing, 1, 1, TOPK, True, replica_table
        )
    else:
        bias = torch.full((N_LOGICAL,), 0.2, dtype=torch.float32, device="cpu").npu()
        empty_ids = torch.empty(0, dtype=torch.int32, device="npu:0")
        empty_t2e = torch.empty(0, 0, dtype=torch.int32, device="npu:0")
        sqrtsoftplus_hash_topk(
            runtime,
            scores,
            indices_helper,
            bias,
            empty_ids,
            empty_t2e,
            out_weights,
            out_routing,
            1.5,
            TOPK,
            False,
            replica_table,
        )


GATE_REFS = {"softmax": softmax_ref, "sigmoid": sigmoid_ref, "sqrtsoftplus": sqrtsoftplus_ref}


@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.parametrize("gate", GATE_REFS, ids=str)
def test_gate_eplb_remap(runtime, gate, dtype):
    # RNG on CPU then .npu(): NPU randn can yield ~0/all-zero after prior ops.
    scores = torch.randn(N_TOKENS, N_LOGICAL, dtype=dtype, device="cpu").npu()
    indices_helper = torch.arange(N_LOGICAL, dtype=torch.int32, device="cpu").npu()
    # BIT1 carrier: one int8 byte per (n_out+7)/8 bytes — the kernel's exact row stride.
    out_weights = torch.zeros(N_TOKENS, N_OUT, dtype=dtype, device="npu:0")
    out_routing = torch.zeros(N_TOKENS, (N_OUT + 7) // 8, dtype=torch.int8, device="npu:0")
    table, _ = build_table()
    replica_table = torch.from_numpy(table).npu()

    ref_w, ref_idx = GATE_REFS[gate](scores.float().cpu())
    exp_sparse, exp_bitmap = remap_reference(ref_w, ref_idx)

    # The op runs on rt's stream while torch.zeros/arange land on the default stream: without a
    # device sync the async zeroing can retire after the kernel and wipe its output.
    torch.npu.synchronize()
    call_gate(runtime, gate, scores, indices_helper, out_weights, out_routing, replica_table)
    torch.npu.synchronize()

    assert_gate_outputs(out_weights, out_routing, exp_sparse, dtype, gate)


@pytest.mark.parametrize("gate", GATE_REFS, ids=str)
def test_gate_eplb_carrier_too_small(runtime, gate):
    """Undersized int8 routing carrier is rejected before any kernel write."""
    scores = torch.randn(4, N_LOGICAL, dtype=torch.float32, device="cpu").npu()
    indices_helper = torch.arange(N_LOGICAL, dtype=torch.int32, device="cpu").npu()
    out_weights = torch.zeros(4, N_OUT, dtype=torch.float32, device="npu:0")
    out_routing = torch.zeros(4, (N_OUT + 7) // 8 - 1, dtype=torch.int8, device="npu:0")
    table, _ = build_table()
    torch.npu.synchronize()
    with pytest.raises(RuntimeError):
        call_gate(runtime, gate, scores, indices_helper, out_weights, out_routing, torch.from_numpy(table).npu())


@pytest.mark.parametrize("gate", GATE_REFS, ids=str)
def test_gate_eplb_width_not_multiple_of_8(runtime, gate):
    """nOut not a multiple of 8 is rejected: byte-granular rows vs flat-bit reads."""
    n_out = N_OUT + 1
    scores = torch.randn(4, N_LOGICAL, dtype=torch.float32, device="cpu").npu()
    indices_helper = torch.arange(N_LOGICAL, dtype=torch.int32, device="cpu").npu()
    out_weights = torch.zeros(4, n_out, dtype=torch.float32, device="npu:0")
    out_routing = torch.zeros(4, (n_out + 7) // 8, dtype=torch.int8, device="npu:0")
    table, _ = build_table()
    torch.npu.synchronize()
    with pytest.raises(RuntimeError):
        call_gate(runtime, gate, scores, indices_helper, out_weights, out_routing, torch.from_numpy(table).npu())


@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
def test_sqrtsoftplus_hash_eplb(runtime, dtype):
    """hash=True: tid2eid returns LOGICAL ids that must remap through the table too."""
    top_k = 6
    vocab_size = 1024
    scores = torch.randn(N_TOKENS, N_LOGICAL, dtype=dtype, device="cpu").npu()
    indices_helper = torch.arange(N_LOGICAL, dtype=torch.int32, device="cpu").npu()
    bias = torch.empty(0, dtype=torch.float32, device="npu:0")
    input_ids = torch.arange(N_TOKENS, dtype=torch.int32, device="cpu").npu()
    tid2eid = torch.randint(0, N_LOGICAL, (vocab_size, top_k), dtype=torch.int32, device="cpu").npu()
    out_weights = torch.zeros(N_TOKENS, N_OUT, dtype=dtype, device="npu:0")
    out_routing = torch.zeros(N_TOKENS, (N_OUT + 7) // 8, dtype=torch.int8, device="npu:0")
    table, _ = build_table()
    replica_table = torch.from_numpy(table).npu()

    ref_w, ref_idx = sqrtsoftplus_hash_ref(scores.float().cpu(), tid2eid.cpu(), top_k)
    exp_sparse, exp_bitmap = remap_reference(ref_w, ref_idx)

    torch.npu.synchronize()
    sqrtsoftplus_hash_topk(
        runtime,
        scores,
        indices_helper,
        bias,
        input_ids,
        tid2eid,
        out_weights,
        out_routing,
        1.5,
        top_k,
        True,
        replica_table,
    )
    torch.npu.synchronize()

    w_atol = 1e-5 if dtype == torch.float32 else 4e-3
    np.testing.assert_allclose(out_weights.float().cpu().numpy(), exp_sparse, atol=w_atol, rtol=1e-3)
    np.testing.assert_array_equal(out_routing.cpu().numpy().view(np.uint8), exp_bitmap)


def test_replica_rotation():
    """A duplicated expert's tokens must alternate between replicas (upstream tie-splitting):
    (row + ep_rank + L) % replica_count flips phase every token row and every expert."""
    table, l2p = build_table()
    for logical in range(NUM_REDUNDANT):
        col = table[:, logical]
        assert sorted(set(col.tolist())) == sorted(l2p[logical]), (
            f"expert {logical}: table rows must cover both replicas"
        )
        for row in range(NUM_ROWS - 1):
            assert col[row] != col[row + 1], (
                f"expert {logical}: consecutive tokens pin replica {col[row]} — no rotation"
            )
    # Rank de-phasing: the same (row, L) picks different replicas on rank 0 vs rank 1.
    l2p0 = [[i, N_LOGICAL + i] if i < NUM_REDUNDANT else [i] for i in range(N_LOGICAL)]
    rank0_pick = l2p0[0][(0 + 0 + 0) % 2]
    rank1_pick = l2p0[0][(0 + EP_RANK + 0) % 2]
    assert rank0_pick != rank1_pick, "ranks with a common expert must de-phase replica choice"


def run_permutation_record(runtime, n_out, n_tokens, record_flag, expert_load=None):
    """Drive one permutation launch with the fused record enabled; returns (counts, load).

    Routing is drawn over physical ids directly: the record path lives downstream of the gate
    remap, so no table is involved here. Pass a previous run's load view back in to accumulate
    across launches (graph-replay parity).
    """
    hidden = 512
    routing_np = np.zeros((n_tokens, (n_out + 7) // 8), dtype=np.uint8)
    rng = np.random.default_rng(7)
    for t in range(n_tokens):
        for e in rng.choice(n_out, TOPK, replace=False):
            routing_np[t, e // 8] |= 1 << (e % 8)
    bits = np.unpackbits(routing_np, axis=1, bitorder="little")[:, :n_out]
    ref_counts = bits.sum(axis=0).astype(np.int64)

    tokens = torch.randn(n_tokens, hidden, dtype=torch.bfloat16, device="cpu").npu()
    routing = torch.from_numpy(routing_np.copy()).view(torch.int8).npu()
    counts = torch.zeros(n_out, dtype=torch.int32, device="npu:0")
    unp_idx = torch.zeros(n_out, n_tokens + 1, dtype=torch.int32, device="npu:0")
    perm_out = torch.zeros(n_tokens * TOPK, hidden, dtype=torch.bfloat16, device="npu:0")
    if expert_load is None:
        expert_load = (torch.arange(n_out, dtype=torch.int32, device="cpu") % 7).npu()

    torch.npu.synchronize()
    permutation(
        runtime, tokens, routing, 0, n_out, perm_out, unp_idx, counts, expert_load=expert_load, record_flag=record_flag
    )
    torch.npu.synchronize()
    return ref_counts, counts, expert_load


def test_record_flag_int32(runtime):
    """flag=0 leaves the load view untouched and counts stay exact; flag=1 accumulates, and
    two enabled runs double the increment (graph-replay parity)."""
    record_flag = torch.zeros(1, dtype=torch.int32, device="npu:0")
    ref_counts, counts, expert_load = run_permutation_record(runtime, N_OUT, 37, record_flag)
    prior = (np.arange(N_OUT) % 7).astype(np.int64)

    assert np.array_equal(expert_load.cpu().numpy(), prior.astype(np.int32)), (
        "record_flag=0 must not change expert_load"
    )
    assert np.array_equal(counts.cpu().numpy(), ref_counts.astype(np.int32)), "counts mismatch"

    record_flag.fill_(1)
    torch.npu.synchronize()
    for _ in range(2):
        ref_counts, counts, expert_load = run_permutation_record(runtime, N_OUT, 37, record_flag, expert_load)
    expected = prior + 2 * ref_counts
    assert np.array_equal(expert_load.cpu().numpy(), expected.astype(np.int32)), (
        "record_flag=1 must accumulate counts per enabled run"
    )


def test_record_flag_bool_view(runtime):
    """Upstream's should_record_tensor is a 0-dim bool scalar (vLLM #37234); the frontend binds
    it as a zero-copy int8 view reshaped to [1] (the XTensor bridge requires a non-empty
    shape). The kernel reads one byte, so the view's in-place fill_ must gate the record
    exactly like the int32 storage."""
    flag_bool = torch.zeros((), dtype=torch.bool, device="npu:0")
    record_flag = flag_bool.view(torch.int8).reshape(1)
    ref_counts, counts, expert_load = run_permutation_record(runtime, N_OUT, 37, record_flag)
    prior = (np.arange(N_OUT) % 7).astype(np.int64)

    assert np.array_equal(expert_load.cpu().numpy(), prior.astype(np.int32)), (
        "bool view flag=0 must not change expert_load"
    )
    assert np.array_equal(counts.cpu().numpy(), ref_counts.astype(np.int32)), "counts mismatch"

    flag_bool.fill_(1)
    torch.npu.synchronize()
    ref_counts, counts, expert_load = run_permutation_record(runtime, N_OUT, 37, record_flag)
    expected = prior + ref_counts
    assert np.array_equal(expert_load.cpu().numpy(), expected.astype(np.int32)), (
        "bool view flag=1 must accumulate counts"
    )


def test_record_large_expert_count(runtime):
    """V4-class widths: 416 physical experts shrink permutation1's UB-fitted token tile (the
    EPLB staging buffer reserves a second n*4 region), forcing the multi-tile path with the
    record fused in. 4096 tokens > the shrunk tile bound, crossing several tiles."""
    n_out = 416  # 384 logical + 32 redundant, % 8 == 0 per the Model.init constraint
    n_tokens = 4096
    record_flag = torch.ones(1, dtype=torch.int32, device="npu:0")
    ref_counts, counts, expert_load = run_permutation_record(runtime, n_out, n_tokens, record_flag)
    prior = (np.arange(n_out) % 7).astype(np.int64)

    assert np.array_equal(counts.cpu().numpy(), ref_counts.astype(np.int32)), "counts mismatch"
    expected = prior + ref_counts
    assert np.array_equal(expert_load.cpu().numpy(), expected.astype(np.int32)), (
        "multi-tile record must accumulate counts exactly"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
