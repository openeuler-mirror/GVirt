#!/usr/bin/python3
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
"""kpool tail compress + spill chain vs the production CANN reference.

Collected by pytest; also directly executable:
``python tests/kernels/test_kpool_tail_compress_chain.py``.
"""

import sys
from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401

from xlite._C import kpool_tail_compress_and_spill

XLITE_COVERAGE_KERNEL_PREFIXES = ("kpool_tail_compress_", "kpool_tail_spill_")

POOL, D, NUM_SPEC = 4, 128, 1
CAP = POOL + NUM_SPEC
IBS = 32
MAIN_BS = 128
NB_IDX = 4
CAP_B = POOL + NUM_SPEC
# Production tail views are dim-0 pitched: as_strided over page-padded storage
# (live shape [B, CAP, 2*D] with stride [PAGE_ROWS*2*D, 2*D, 1], PAGE_ROWS=40).
PITCH_ROWS = 40

DTYPES = [torch.bfloat16, torch.float16, torch.float32]


def _dtype_id(dtype):
    return str(dtype).removeprefix("torch.")


def _scenario_a_data():
    seq_lens = [9, 6]
    positions64 = torch.cat([torch.arange(s) for s in seq_lens])
    T = positions64.shape[0]
    req_id = torch.cat([torch.full((s,), r) for r, s in enumerate(seq_lens)])
    query_start_loc = torch.cat(
        [torch.zeros(1, dtype=torch.int32), torch.cumsum(torch.tensor(seq_lens), 0).to(torch.int32)]
    )
    seq_lens_t = torch.tensor(seq_lens, dtype=torch.int32)
    k32 = torch.randn(T, D, dtype=torch.float32)
    gate32 = torch.randn(T, D, dtype=torch.float32)
    ape = torch.randn(POOL, D, dtype=torch.float32)

    main_slot = (req_id * MAIN_BS + positions64 % MAIN_BS).to(torch.int32)
    idx_slot = torch.where(
        (positions64 + 1) % POOL == 0,
        main_slot // POOL,
        torch.tensor(-1),
    ).to(torch.int32)
    tail_block_table = torch.arange(len(seq_lens), dtype=torch.int32).unsqueeze(1)
    tail_slot = (req_id * CAP + positions64 % CAP).to(torch.int32)
    cached_lens_t = torch.zeros(len(seq_lens), dtype=torch.int32)

    indexer_cache0 = torch.zeros(NB_IDX, IBS, 1, D, dtype=torch.bfloat16)
    tail_cache0 = torch.zeros(2, CAP, 2 * D, dtype=torch.float32)
    return SimpleNamespace(
        seq_lens=seq_lens,
        positions64=positions64,
        T=T,
        query_start_loc=query_start_loc,
        seq_lens_t=seq_lens_t,
        k32=k32,
        gate32=gate32,
        ape=ape,
        main_slot=main_slot,
        idx_slot=idx_slot,
        tail_block_table=tail_block_table,
        tail_slot=tail_slot,
        cached_lens_t=cached_lens_t,
        indexer_cache0=indexer_cache0,
        tail_cache0=tail_cache0,
    )


def make_pitched_tail():
    storage = torch.zeros(2, PITCH_ROWS, 2 * D, dtype=torch.float32)
    return storage.as_strided((2, CAP, 2 * D), (PITCH_ROWS * 2 * D, 2 * D, 1))


def make_pitched_indexer(dtype):
    storage = torch.zeros(NB_IDX, 2, IBS, 1, D, dtype=dtype)
    return storage.as_strided((NB_IDX, IBS, 1, D), (2 * IBS * D, D, D, 1))


def torch_ref_a(tail0, data):
    # Reference = the production CANN path semantics (indexer_kpool.py
    # _forward_cann): the tail pool is the runner's paged view
    # [blocks, cap, 2*head_dim] fp32, each row one pool slot's [k | gate] pair,
    # read/written row-major.
    q_ends = data.query_start_loc.tolist()
    tail_new = tail0.clone()
    comp = {}
    q_prev = 0
    for r, s in enumerate(data.seq_lens):
        q_end = q_ends[r + 1]
        for t in range(q_prev, q_end):
            pos = int(data.positions64[t])
            slot = int(data.idx_slot[t])
            if slot < 0 or (pos + 1) % POOL:
                continue
            pool_pos = [pos - (POOL - 1 - j) for j in range(POOL)]
            pk = torch.zeros(POOL, D, dtype=torch.float32)
            pg = torch.zeros(POOL, D, dtype=torch.float32)
            for j, pp in enumerate(pool_pos):
                eff = max(pp, 0)
                in_win = (pp >= 0) and (pp < s)
                if in_win:
                    pk[j] = data.k32[q_prev + pp]
                    pg[j] = data.gate32[q_prev + pp]
                elif pp >= 0:
                    off = eff % CAP
                    pk[j] = tail0[r, off, :D]
                    pg[j] = tail0[r, off, D:]
            w = torch.softmax(pg + data.ape, dim=0)
            comp[slot] = (w * pk).sum(0)
        for off in range(CAP):
            row = q_end - 1 - off
            if row < q_prev or row < 0:
                continue
            slot = int(data.tail_slot[row])
            if slot < 0:
                continue
            b, o = slot // CAP, slot % CAP
            tail_new[b, o, :D] = data.k32[row]
            tail_new[b, o, D:] = data.gate32[row]
        q_prev = q_end
    return comp, tail_new


def assert_scenario(name, idx_got, tail_got, comp_ref, tail_ref, dtype):
    tol_idx = 1e-2 if dtype == torch.float32 else 2e-2
    tol_tail = 1e-5 if dtype == torch.float32 else 2e-2
    err_idx, n_cmp = 0.0, 0
    for slot, ref in comp_ref.items():
        got = idx_got[slot // IBS, slot % IBS, 0].float()
        err_idx = max(err_idx, (got - ref).abs().max().item())
        n_cmp += 1
    err_tail = (tail_got - tail_ref).abs().max().item()
    assert err_idx < tol_idx, f"[{name}] {n_cmp} slots, indexer err={err_idx:.3e} >= {tol_idx}"
    assert err_tail < tol_tail, f"[{name}] tail err={err_tail:.3e} >= {tol_tail}"


def check_scenario_a(runtime, dtype, pitched=False):
    # dtype = indexerCache store width; k/gate stay FP32 (native contract).
    # pitched=True exercises both dim-0 page-pitch strides: tailCache with the
    # production 40-row page, indexerCache with a 2x block pitch (scale_dim layout).
    data = _scenario_a_data()
    tail0 = make_pitched_tail() if pitched else data.tail_cache0
    comp_ref, tail_ref = torch_ref_a(tail0, data)
    idx_c = make_pitched_indexer(dtype) if pitched else torch.zeros(NB_IDX, IBS, 1, D, dtype=dtype)
    tail_c = make_pitched_tail() if pitched else tail0.clone()
    torch.npu.synchronize()
    kpool_tail_compress_and_spill(
        runtime,
        tail_c,
        idx_c,
        data.k32,
        data.gate32,
        data.ape,
        data.positions64,
        data.query_start_loc,
        data.seq_lens_t,
        data.cached_lens_t,
        data.main_slot,
        data.tail_block_table,
        D,
        POOL,
        MAIN_BS,
    )
    assert_scenario(f"S3A{'-PITCHED' if pitched else ''}/{dtype}", idx_c, tail_c, comp_ref, tail_ref, dtype)


def _scenario_b_data():
    pos_b64 = torch.tensor([6, 7])
    q_start_loc_b = torch.tensor([0, 2], dtype=torch.int32)
    lens_b = torch.tensor([2], dtype=torch.int32)
    cached_b = torch.tensor([6], dtype=torch.int32)
    k_b32 = torch.randn(2, D, dtype=torch.float32)
    gate_b32 = torch.randn(2, D, dtype=torch.float32)
    tail_block_b = torch.zeros(1, 1, dtype=torch.int32)
    idx_slot_b = torch.tensor([-1, 1], dtype=torch.int32)
    tail_slot_b = (pos_b64 % CAP_B).to(torch.int32)
    k_hist = torch.randn(CAP_B, D, dtype=torch.float32)
    g_hist = torch.randn(CAP_B, D, dtype=torch.float32)
    tail0_b = torch.zeros(1, CAP_B, 2 * D, dtype=torch.float32)
    tail0_b[0, :, :D] = k_hist
    tail0_b[0, :, D:] = g_hist
    return SimpleNamespace(
        pos_b64=pos_b64,
        q_start_loc_b=q_start_loc_b,
        lens_b=lens_b,
        cached_b=cached_b,
        k_b32=k_b32,
        gate_b32=gate_b32,
        tail_block_b=tail_block_b,
        idx_slot_b=idx_slot_b,
        tail_slot_b=tail_slot_b,
        tail0_b=tail0_b,
        ape=torch.randn(POOL, D, dtype=torch.float32),
    )


def torch_ref_b(data):
    pk = torch.zeros(POOL, D, dtype=torch.float32)
    pg = torch.zeros(POOL, D, dtype=torch.float32)
    for j, pp in enumerate([4, 5, 6, 7]):
        if pp < 6:
            off = pp % CAP_B
            pk[j] = data.tail0_b[0, off, :D]
            pg[j] = data.tail0_b[0, off, D:]
        else:
            pk[j] = data.k_b32[pp - 6]
            pg[j] = data.gate_b32[pp - 6]
    w = torch.softmax(pg + data.ape, dim=0)
    compB = (w * pk).sum(0)
    tailB = data.tail0_b.clone()
    for r in range(2):
        off = int(data.tail_slot_b[r])
        tailB[0, off, :D] = data.k_b32[r]
        tailB[0, off, D:] = data.gate_b32[r]
    return compB, tailB


def check_scenario_b(runtime, dtype):
    # dtype = indexerCache store width; k/gate stay FP32 (native contract).
    data = _scenario_b_data()
    compB_ref, tailB_ref = torch_ref_b(data)
    idx_c = torch.zeros(NB_IDX, IBS, 1, D, dtype=dtype)
    tail_c = data.tail0_b.clone()
    torch.npu.synchronize()
    kpool_tail_compress_and_spill(
        runtime,
        tail_c,
        idx_c,
        data.k_b32,
        data.gate_b32,
        data.ape,
        data.pos_b64,
        data.q_start_loc_b,
        data.lens_b,
        data.cached_b,
        data.pos_b64.to(torch.int32),
        data.tail_block_b,
        D,
        POOL,
        MAIN_BS,
    )
    e_c = (idx_c[0, 1, 0].float() - compB_ref).abs().max().item()
    et_c = (tail_c - tailB_ref).abs().max().item()
    tol_idx = 1e-2 if dtype == torch.float32 else 2e-2
    tol_tail = 1e-5 if dtype == torch.float32 else 2e-2
    assert e_c < tol_idx, f"[S3B/{dtype}] indexer err={e_c:.3e} >= {tol_idx}"
    assert et_c < tol_tail, f"[S3B/{dtype}] tail err={et_c:.3e} >= {tol_tail}"


def check_head_dim_256(runtime, dtype):
    dim, cap, pool, seq = 256, 4, 4, 9
    pos = torch.arange(seq, dtype=torch.int64)
    q_start = torch.tensor([0, seq], dtype=torch.int32)
    lens = torch.tensor([seq], dtype=torch.int32)
    cached = torch.zeros(1, dtype=torch.int32)
    k = torch.randn(seq, dim, dtype=torch.float32)
    gate = torch.randn(seq, dim, dtype=torch.float32)
    ape256 = torch.randn(pool, dim, dtype=torch.float32)
    tail = torch.zeros(1, cap, 2 * dim, dtype=torch.float32)
    idx = torch.zeros(NB_IDX, IBS, 1, dim, dtype=dtype)
    main_slot = pos.to(torch.int32)
    idx_slot = torch.where(
        (pos + 1) % pool == 0,
        main_slot // pool,
        torch.tensor(-1, dtype=torch.int32),
    )
    tail_slot = pos.to(torch.int32) % cap
    tail_block = torch.zeros(1, 1, dtype=torch.int32)

    comp, tail_ref = {}, tail.clone()
    for p in range(seq):
        slot = int(idx_slot[p])
        if slot < 0 or (p + 1) % pool:
            continue
        pk = torch.zeros(pool, dim, dtype=torch.float32)
        pg = torch.zeros(pool, dim, dtype=torch.float32)
        for j in range(pool):
            pp = p - (pool - 1 - j)
            if pp >= 0:
                pk[j], pg[j] = k[pp], gate[pp]
        comp[slot] = (torch.softmax(pg + ape256, dim=0) * pk).sum(0)
    for off in range(cap):
        row = seq - 1 - off
        tail_ref[0, int(tail_slot[row])] = torch.cat([k[row], gate[row]])

    torch.npu.synchronize()
    kpool_tail_compress_and_spill(
        runtime,
        tail,
        idx,
        k,
        gate,
        ape256,
        pos,
        q_start,
        lens,
        cached,
        main_slot,
        tail_block,
        dim,
        pool,
        MAIN_BS,
    )
    assert_scenario(f"S3A-D256/{dtype}", idx, tail, comp, tail_ref, dtype)


@pytest.mark.parametrize("dtype", DTYPES, ids=_dtype_id)
@pytest.mark.parametrize("pitched", [False, True], ids=["contiguous", "pitched"])
def test_scenario_a(runtime, dtype, pitched):
    check_scenario_a(runtime, dtype, pitched=pitched)


@pytest.mark.parametrize("dtype", DTYPES, ids=_dtype_id)
def test_scenario_b(runtime, dtype):
    check_scenario_b(runtime, dtype)


@pytest.mark.parametrize("dtype", DTYPES, ids=_dtype_id)
def test_head_dim_256(runtime, dtype):
    check_head_dim_256(runtime, dtype)


def test_head_dim_reject(runtime):
    data = _scenario_a_data()
    with pytest.raises(RuntimeError) as error:
        kpool_tail_compress_and_spill(
            runtime,
            data.tail_cache0.clone(),
            data.indexer_cache0.clone(),
            data.k32,
            data.gate32,
            data.ape,
            data.positions64,
            data.query_start_loc,
            data.seq_lens_t,
            data.cached_lens_t,
            data.main_slot,
            data.tail_block_table,
            96,
            POOL,
            MAIN_BS,
        )
    assert "multiple of 64" in str(error.value), str(error.value)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
