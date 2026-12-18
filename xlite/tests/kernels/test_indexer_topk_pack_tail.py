#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""Indexer Top-K packTail tests against a self-contained pool reference.

Covers the dense template, causal tail patching, pool-blocked decode/prefill,
the GLM53 production geometry through both partitioning modes, and the
topK-pool sweep. Collected by the default pytest run; also directly executable:
``python tests/kernels/test_indexer_topk_pack_tail.py``.
"""

import os
import sys
from collections import Counter

import pytest
import torch
import torch_npu  # noqa: F401

from xlite._C import indexer_topk

XLITE_COVERAGE_KERNEL_PREFIXES = ("indexer_topk_",)

DTYPES = [torch.bfloat16, torch.float16]


def local_ref_pack_tail(query, cache, weights, block_table, positions, lens, pool_lens, max_pool, kpool, topk_pool):
    """Self-contained packTail reference: select pools, expand, then patch the causal tail.

    Runs on the host: dav_c310 torch_npu corrupts on-device reference scores
    call-state-dependently (every on-device reference form disagrees with the fp64
    ground truth; the kernel matches it), and every packTail shape is tiny, so the
    host round-trip is free.
    """
    query = query.detach().cpu()
    cache = cache.detach().cpu()
    weights = weights.detach().cpu()
    block_table = block_table.detach().cpu()
    positions = positions.detach().cpu()
    lens = lens.detach().cpu()
    pool_lens = pool_lens.detach().cpu()
    T = query.shape[0]
    blocks_per_req = block_table.shape[1]
    req = torch.repeat_interleave(torch.arange(lens.numel(), device=query.device), lens)
    pools = torch.arange(max_pool, device=query.device)
    pages = (pools // cache.shape[1]).clamp(0, blocks_per_req - 1)
    blocks = block_table[req][:, pages].clamp(0, cache.shape[0] - 1)
    rows = pools % cache.shape[1]
    k = cache[blocks, rows, 0, :].float()
    per_head = torch.einsum("thd,tpd->thp", query.float(), k).to(query.dtype).float()
    scores = torch.einsum("thp,th->tp", per_head, weights.float())
    visible = torch.minimum((positions + 1) // kpool, pool_lens[req])
    scores = scores.masked_fill(pools.unsqueeze(0) >= visible.unsqueeze(1), torch.finfo(torch.float32).min)

    selected = min(topk_pool, max_pool)
    # Tie order by ascending pool index (the kernel's vmrgsort4 contract;
    # torch.topk ties are platform-dependent, issue #47) so the causal-tail
    # patch lands on the kernel's pools.
    order = torch.sort(scores.cpu().neg(), dim=1, stable=True).indices[:, :selected]
    pool_ids = order.to(device=scores.device, dtype=torch.int32)
    width = topk_pool * kpool + kpool - 1
    out = torch.full((T, width), -1, dtype=torch.int32, device=query.device)
    slot = torch.arange(kpool, device=query.device, dtype=torch.int32)
    for rank in range(selected):
        out[:, rank * kpool : (rank + 1) * kpool] = pool_ids[:, rank : rank + 1] * kpool + slot

    tail_start = ((positions + 1) // kpool) * kpool
    tail_col = torch.minimum(tail_start, torch.full_like(tail_start, topk_pool * kpool))
    tail_count = positions + 1 - tail_start
    row = torch.arange(T, device=query.device)
    for tail_offset in range(kpool - 1):
        col = tail_col + tail_offset
        mask = col < width
        value = torch.where(tail_offset < tail_count, tail_start + tail_offset, torch.full_like(tail_start, -1))
        out[row[mask], col[mask]] = value[mask].to(torch.int32)
    return out, per_head, scores


def run_case(
    runtime,
    name,
    query,
    cache,
    weights,
    q_start_loc,
    lens,
    cached_lens,
    block_table,
    positions,
    topk_pool,
    kpool,
    kv_split=0,
):
    # indexer_topk works in pool space: topK = number of compressed rows; the
    # output width after packTail expansion is topk_pool*kpool + kpool - 1,
    # matching the local reference called with token-space index_topk.
    T = query.shape[0]
    width = topk_pool * kpool + kpool - 1
    # rows are padded to a 128-slot stride; the kernel writes the full stride
    # (padding = -1) and the caller reads the first `width` columns
    stride = (width + 127) // 128 * 128
    got = torch.full((T, stride), -12345, dtype=torch.int32)
    torch.npu.synchronize()
    indexer_topk(
        runtime,
        query,
        cache,
        weights,
        got,
        q_start_loc,
        lens,
        cached_lens,
        block_table,
        query.shape[1],
        query.shape[2],
        cache.shape[1],
        len(lens),
        topk_pool,
        compress_ratio=kpool,
        kv_split=kv_split,
        pack_tail=1,
        out_stride=stride,
        relu_qk=0,
    )
    torch.npu.synchronize()
    snap1 = got.clone()
    total = int(lens.sum() + cached_lens.sum())
    pool_lens = (cached_lens + lens) // kpool
    max_pool = max((total + kpool - 1) // kpool, topk_pool)
    if block_table.ndim == 1:
        block_table = block_table.reshape(len(lens), -1)
    ref, per_head, scores = local_ref_pack_tail(
        query, cache, weights, block_table, positions, lens, pool_lens, max_pool, kpool, topk_pool
    )
    torch.npu.synchronize()
    snap2 = got.clone()
    chg = snap1 != snap2
    if bool(chg.any()):
        rows = chg.any(dim=1).nonzero().flatten().tolist()
        print(f"  [SNAP] got changed after reference: rows={rows[:8]}")
        t0 = rows[0]
        cols = chg[t0].nonzero().flatten().tolist()
        print(f"  [SNAP] row{t0} cols={cols[:20]} before={snap1[t0][cols[0]].item()} after={snap2[t0][cols[0]].item()}")
    # Compare on the host: dav_c310 torch_npu corrupts on-device reference scores
    # call-state-dependently (see local_ref_pack_tail).
    got = got.cpu()
    positions = positions.cpu()
    weights = weights.cpu()
    # Set semantics: SFA ignores slot order, but the kernel emits main slots in
    # index order while the reference emits score order. Normalize future/invalid
    # entries to -1, then compare per-row sorted multisets (slot-order agnostic).
    causal = positions.unsqueeze(1)

    def norm(x):
        return x.masked_fill((x < 0) | (x > causal), -1)

    # The reference mirrors the kernel's two-stage per-head rounding; pool picks
    # may still differ inside that envelope, but template/tail lanes are strict.
    mant = 7 if query.dtype == torch.bfloat16 else 10

    def ulp(x):
        return torch.exp2(torch.floor(torch.log2(x.abs().clamp(min=1e-30))) - mant)

    env = torch.einsum("thp,th->tp", ulp(per_head), weights.float().abs()) + ulp(scores)

    pad_bad = int((got[:, width:] != -1).sum())
    if pad_bad:
        print(f"  [PAD] {pad_bad} non -1 lanes beyond width={width} (stride={stride})")

    got = got[:, :width]
    got_n = norm(got)
    ref_n = norm(ref)
    got_sorted = torch.sort(got_n, dim=1).values
    ref_sorted = torch.sort(ref_n, dim=1).values
    n_mismatch = int((got_sorted != ref_sorted).sum())
    ok = n_mismatch == 0 and pad_bad == 0
    if not ok:
        tail_lo = topk_pool * kpool
        template_row = ((positions + 1) // kpool - 1) < topk_pool

        def row_ok(t):
            # Template rows and tail/sentinel lanes must match exactly; only
            # sparse-row main slots may swap pools inside the rounding envelope.
            if template_row[t]:
                return False
            if not torch.equal(got_n[t, tail_lo:], ref_n[t, tail_lo:]):
                return False
            pg = Counter(v // kpool for v in got_n[t][:tail_lo].tolist() if v >= 0)
            pr = Counter(v // kpool for v in ref_n[t][:tail_lo].tolist() if v >= 0)
            if pg == pr:
                return True
            extra_g = pg - pr
            extra_r = pr - pg
            if sum(extra_g.values()) != sum(extra_r.values()):
                return False
            for pool, need in extra_r.items():
                for gp in [g for g in extra_g if extra_g[g] > 0]:
                    gap = abs(float(scores[t, gp]) - float(scores[t, pool]))
                    if gap <= float(env[t, gp] + env[t, pool]):
                        take = min(need, extra_g[gp])
                        extra_g[gp] -= take
                        need -= take
                        if need == 0:
                            break
                if need > 0:
                    return False
            return True

        per_row = (got_sorted != ref_sorted).sum(dim=1)
        bad = (per_row > 0).nonzero().flatten().tolist()
        real = []
        for t in bad:
            if row_ok(t):
                print(f"  t={t}: pool swap within rounding envelope -> excused")
            else:
                real.append(t)
        ok = not real and pad_bad == 0
        for t in real:
            g = got_n[t]
            r = ref_n[t]
            extra = sorted(set(g.tolist()) - set(r.tolist()))[:12]
            missing = sorted(set(r.tolist()) - set(g.tolist()))[:12]
            print(f"  t={t}: got[:12]={got[t].tolist()[:12]}")
            print(f"        ref[:12]={ref[t].tolist()[:12]}")
            print(f"        got-only(extra)={extra}")
            print(f"        ref-only(missing)={missing}")
    print(f"[{name}] kv_split={kv_split}: mismatch={n_mismatch} -> {'PASS' if ok else 'FAIL'}")

    save = os.environ.get("XLITE_SAVE_CASE")
    worker_id = os.environ.get("PYTEST_XDIST_WORKER")
    if save and worker_id:
        save = f"{save}.{worker_id}"
    if save:
        # per-row pool-level sets for offline diff against kernel dumps
        pools_got = sorted(set(int(v) for v in got[got <= (int(causal.max()) // 4) * 4 - 1] // 4))
        pools_ref = sorted(set(int(v) for v in ref[ref <= (int(causal.max()) // 4) * 4 - 1] // 4))
        with open(save, "a", encoding="utf-8") as fh:
            fh.write(f"CASE {name} kv_split={kv_split}\n")
            for t in range(got.shape[0]):
                ng = norm(got)[t].tolist()
                nr = norm(ref)[t].tolist()
                # dump raw rows: sorted-multiset diff must cover -1 padding and duplicates
                fh.write(f"RAW {t} got={'[' + ','.join(str(int(v)) for v in ng) + ']'}\n")
                fh.write(f"RAW {t} ref={'[' + ','.join(str(int(v)) for v in nr) + ']'}\n")
        print(f"  saved token sets to {save} (pools got={len(pools_got)} ref={len(pools_ref)})")
    assert ok, f"[{name}] kv_split={kv_split}: mismatch={n_mismatch}, pad_bad={pad_bad}"


def flat_block_table(seq_lens, cached_lens, kpool, ibs=32):
    # batch-major flat table: each request owns ceil(visible_pools/ibs) pool
    # blocks, ids contiguous across requests over one shared cache.
    blocks_per_req = [max(1, (cl + ln + kpool - 1) // kpool // ibs) for cl, ln in zip(cached_lens, seq_lens)]
    blocks = max(blocks_per_req)
    table = []
    nxt = 0
    for bpr in blocks_per_req:
        row = list(range(nxt, nxt + bpr)) + [0] * (blocks - bpr)
        nxt += bpr
        table.append(row)
    return torch.tensor(table, dtype=torch.int32), blocks


def scenario_a(runtime, dtype):
    # small multi-request prefill; both rows take the dense template (fewer
    # visible pools than topK) plus the causal tail.
    D, NH, TOPK_POOL, KPOOL = 32, 16, 4, 4
    seq_lens = [9, 6]
    cached = [0, 0]
    positions = torch.cat([torch.arange(c, c + s) for c, s in zip(cached, seq_lens)])
    T = positions.shape[0]
    q_start_loc = torch.cat(
        [torch.zeros(1, dtype=torch.int32), torch.cumsum(torch.tensor(seq_lens), 0).to(torch.int32)]
    )
    lens = torch.tensor(seq_lens, dtype=torch.int32)
    cached_lens = torch.tensor(cached, dtype=torch.int32)
    query = torch.randn(T, NH, D, dtype=torch.bfloat16).to(dtype)
    weights = torch.randn(T, NH, dtype=torch.bfloat16).to(dtype)
    ibs = 32
    nblocks = 8
    cache = torch.randn(nblocks, ibs, 1, D, dtype=torch.bfloat16).to(dtype)
    table, _ = flat_block_table(seq_lens, cached, KPOOL, ibs)
    run_case(
        runtime,
        f"S1-prefill/{dtype}",
        query,
        cache,
        weights,
        q_start_loc,
        lens,
        cached_lens,
        table,
        positions,
        TOPK_POOL,
        KPOOL,
    )


def scenario_b(runtime, dtype, cached_extra):
    # decode shape: 1 query token over a long cached history; covers a
    # tail-full row (cached multiple of kpool) and a tail-partial row.
    D, NH, TOPK_POOL, KPOOL, IBS = 64, 16, 16, 4, 32
    cached = 97 + cached_extra
    query = torch.randn(1, NH, D, dtype=torch.bfloat16).to(dtype)
    weights = torch.randn(1, NH, dtype=torch.bfloat16).to(dtype)
    pool_len = (cached + 1 + KPOOL - 1) // KPOOL
    nblocks = max(1, (pool_len + IBS - 1) // IBS)
    cache = torch.randn(nblocks, IBS, 1, D, dtype=torch.bfloat16).to(dtype)
    table = torch.arange(nblocks, dtype=torch.int32).unsqueeze(0)
    lens = torch.tensor([1], dtype=torch.int32)
    cached_lens = torch.tensor([cached], dtype=torch.int32)
    q_start_loc = torch.tensor([0, 1], dtype=torch.int32)
    positions = torch.arange(cached, cached + 1)
    run_case(
        runtime,
        f"S2-decode-tail{cached % KPOOL}/{dtype}",
        query,
        cache,
        weights,
        q_start_loc,
        lens,
        cached_lens,
        table,
        positions,
        TOPK_POOL,
        KPOOL,
    )


def scenario_c(runtime, dtype):
    # long single-request prefill spanning several pool blocks.
    D, NH, TOPK_POOL, KPOOL, IBS = 64, 16, 16, 4, 32
    seq = 400
    positions = torch.arange(seq)
    q_start_loc = torch.tensor([0, seq], dtype=torch.int32)
    lens = torch.tensor([seq], dtype=torch.int32)
    cached_lens = torch.zeros(1, dtype=torch.int32)
    query = torch.randn(seq, NH, D, dtype=torch.bfloat16).to(dtype)
    weights = torch.randn(seq, NH, dtype=torch.bfloat16).to(dtype)
    nblocks = (seq + KPOOL * IBS - 1) // (KPOOL * IBS)
    cache = torch.randn(nblocks, IBS, 1, D, dtype=torch.bfloat16).to(dtype)
    table = torch.arange(nblocks, dtype=torch.int32).unsqueeze(0)
    run_case(
        runtime,
        f"S3-longprefill/{dtype}",
        query,
        cache,
        weights,
        q_start_loc,
        lens,
        cached_lens,
        table,
        positions,
        TOPK_POOL,
        KPOOL,
    )


def scenario_d(runtime, topk_pool=512, tag="S4-glm53-8k/bf16", kv_split=0):
    # GLM53 production geometry (bf16): 8k cached tokens + 4 query tokens,
    # 4096 pools = 128 pool blocks, topK = 512 pools = 2048 token slots.
    D, NH, TOPK_POOL, KPOOL, IBS = 32, 32, topk_pool, 4, 32
    cached, qlen = 8192, 4
    query = torch.randn(qlen, NH, D, dtype=torch.bfloat16)
    weights = torch.randn(qlen, NH, dtype=torch.bfloat16)
    pool_len = (cached + qlen) // KPOOL
    nblocks = (pool_len + IBS - 1) // IBS
    cache = torch.randn(nblocks, IBS, 1, D, dtype=torch.bfloat16)
    table = torch.arange(nblocks, dtype=torch.int32).unsqueeze(0)
    lens = torch.tensor([qlen], dtype=torch.int32)
    cached_lens = torch.tensor([cached], dtype=torch.int32)
    q_start_loc = torch.tensor([0, qlen], dtype=torch.int32)
    positions = torch.arange(cached, cached + qlen)
    name = tag if kv_split == 0 else tag.replace("/bf16", "-kvsplit/bf16")
    run_case(
        runtime,
        name,
        query,
        cache,
        weights,
        q_start_loc,
        lens,
        cached_lens,
        table,
        positions,
        TOPK_POOL,
        KPOOL,
        kv_split=kv_split,
    )


def scenario_e(runtime, dtype, seq):
    # boundary rows: query token exactly on a pool boundary (tail count 0 ->
    # all tail slots sentinel) and a sub-kpool first chunk (tail count < kpool).
    D, NH, TOPK_POOL, KPOOL, IBS = 32, 16, 4, 4, 32
    positions = torch.arange(seq)
    q_start_loc = torch.tensor([0, seq], dtype=torch.int32)
    lens = torch.tensor([seq], dtype=torch.int32)
    cached_lens = torch.zeros(1, dtype=torch.int32)
    query = torch.randn(seq, NH, D, dtype=torch.bfloat16).to(dtype)
    weights = torch.randn(seq, NH, dtype=torch.bfloat16).to(dtype)
    cache = torch.randn(2, IBS, 1, D, dtype=torch.bfloat16).to(dtype)
    table = torch.arange(2, dtype=torch.int32).unsqueeze(0)
    run_case(
        runtime,
        f"S5-boundary-len{seq}/{dtype}",
        query,
        cache,
        weights,
        q_start_loc,
        lens,
        cached_lens,
        table,
        positions,
        TOPK_POOL,
        KPOOL,
    )


def scenario_f(runtime, dtype):
    # multi-request mixed lens with packed layout (both cached and cold starts).
    D, NH, TOPK_POOL, KPOOL, IBS = 32, 16, 8, 4, 32
    seq_lens = [5, 17, 3]
    cached = [64, 0, 33]
    positions = torch.cat([torch.arange(c, c + s) for c, s in zip(cached, seq_lens)])
    T = positions.shape[0]
    q_start_loc = torch.cat(
        [torch.zeros(1, dtype=torch.int32), torch.cumsum(torch.tensor(seq_lens), 0).to(torch.int32)]
    )
    lens = torch.tensor(seq_lens, dtype=torch.int32)
    cached_lens = torch.tensor(cached, dtype=torch.int32)
    query = torch.randn(T, NH, D, dtype=torch.bfloat16).to(dtype)
    weights = torch.randn(T, NH, dtype=torch.bfloat16).to(dtype)
    nblocks = 32
    cache = torch.randn(nblocks, IBS, 1, D, dtype=torch.bfloat16).to(dtype)
    table, _ = flat_block_table(seq_lens, cached, KPOOL, IBS)
    run_case(
        runtime,
        f"S6-packed/{dtype}",
        query,
        cache,
        weights,
        q_start_loc,
        lens,
        cached_lens,
        table,
        positions,
        TOPK_POOL,
        KPOOL,
    )


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda x: str(x).removeprefix("torch."))
def test_scenario_a(runtime, dtype):
    torch.manual_seed(0)
    scenario_a(runtime, dtype)


@pytest.mark.parametrize("cached_extra", [0, 2], ids=lambda x: f"tail{x}")
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda x: str(x).removeprefix("torch."))
def test_scenario_b(runtime, dtype, cached_extra):
    torch.manual_seed(0)
    scenario_b(runtime, dtype, cached_extra)


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda x: str(x).removeprefix("torch."))
def test_scenario_c(runtime, dtype):
    torch.manual_seed(0)
    scenario_c(runtime, dtype)


@pytest.mark.parametrize(
    "topk_pool,tag,kv_split",
    [
        pytest.param(512, "S4-glm53-8k/bf16", 0, id="S4-glm53-8k"),
        pytest.param(512, "S4-glm53-8k/bf16", 1, id="S4b-glm53-8k-kvsplit"),
        pytest.param(64, "S4c-topk64/bf16", 0, id="S4c-topk64"),
        pytest.param(100, "S4c-topk100/bf16", 0, id="S4c-topk100"),
        pytest.param(128, "S4c-topk128/bf16", 0, id="S4c-topk128"),
        pytest.param(256, "S4c-topk256/bf16", 0, id="S4c-topk256"),
    ],
)
def test_scenario_d(runtime, topk_pool, tag, kv_split):
    torch.manual_seed(0)
    scenario_d(runtime, topk_pool, tag, kv_split)


@pytest.mark.parametrize("seq", [4, 3, 1], ids=lambda x: f"len{x}")
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda x: str(x).removeprefix("torch."))
def test_scenario_e(runtime, dtype, seq):
    torch.manual_seed(0)
    scenario_e(runtime, dtype, seq)


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda x: str(x).removeprefix("torch."))
def test_scenario_f(runtime, dtype):
    torch.manual_seed(0)
    scenario_f(runtime, dtype)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
