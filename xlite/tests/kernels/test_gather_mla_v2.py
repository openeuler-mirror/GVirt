#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""
Bit-exact A/B test for the fused gather_mla_v2 kernel.

Golden: mla_v2(..., dense=True) (the two-op serial route); test:
gather_mla_v2 (FUSED-ONLY binding -- every batch reaches the tile kernel;
the serial routing lives in the model call site). Both arms take identical
inputs and the per-row math is identical, so outputs must match bit-exactly
(zero tolerance).

Coverage: decode / small prefill / mixed rows / pitched caches / batch 1..16;
large prefill (thousands of query rows: nGroupRows > 1, phase rotation across
tile batches, large firstIdx) -- the direct golden fits the pool only up to
GOLDEN_DIRECT_BYTES, so the largest shapes run the golden row-block-wise
(one serial call per GOLDEN_BLOCK_ROWS rows, cached_lens shifted by the
block offset; per-row softmax independence); pool-reuse poison locking the
zero-fill contracts of both routes.

Collected by the default pytest run; also directly executable:
``python tests/kernels/test_gather_mla_v2.py``.
"""

import sys
import zlib
from collections.abc import Iterable

import pytest
import torch
import torch_npu

from tests.models.weight_utils import nd2nz_or_skip
from xlite._C import (
    gather_mla_fused_pays,
    gather_mla_large_prefill_walk_max,
    gather_mla_v2,
    gather_mla_v2_fused_eligible,
    mla_v2,
)

XLITE_COVERAGE_KERNEL_PREFIXES = (
    "einsum_mht_htd_mhd_",
    "flash_mla_v2_",
    "gather_",
    "mla_v2_",
)

BLOCK_SIZE = 128
# One golden row block for the large-prefill A/B: [rows, topk, rank+rope] of
# dense workspace per serial call -- 256 rows keeps even topk=2048 at ~604MB,
# inside the runtime_large pool.
GOLDEN_BLOCK_ROWS = 256
# Direct-golden budget: the serial route materializes the whole [total_q, topk,
# rank+rope] dense cache; shapes above it run the row-blocked test instead.
GOLDEN_DIRECT_BYTES = 1300 * 1024 * 1024

# (name, n_heads, rope_head_dim, nope_head_dim, v_head_dim, kv_lora_rank, dtype).
# kv_lora_rank >= rope_head_dim: the fused kernel binds K/PE positionally (no host channel
# swap, unlike the serial route); the "base" toy config (kv_lora=16 < rope=64) is excluded.
MODELS = [
    # head counts follow the perf benches: glm5=16, ds_v3=8
    ("deepseek_v3", 8, 64, 128, 128, 512, torch.bfloat16),
    ("glm5", 16, 64, 192, 256, 512, torch.bfloat16),
]

# Work: (batch, cached_lens, query_lens, [pitched]). The topk clamp (min(topk, max(cached+query)))
# must preserve the op's %16 DMA alignment: clamp-engaging entries (max < 128) are 16-aligned,
# above 128 never clamps; near-empty decode rows clamp to width 1, so short cached starts at 16.
WORK = [
    (1, [111], [1]),  # decode, short cached
    (1, [4096], [1]),  # decode, mid cached
    (1, [16384], [1]),  # decode, long cached (sparse gather)
    (2, [4000] * 2, [1] * 2),  # multi-batch decode
    (5, [8, 13, 63, 11, 5], [1] * 5),  # mixed short cached (dense template rows)
    (3, [2047, 8191, 45841], [1] * 3),  # mixed dense/sparse rows
    (1, [127], [1]),  # exactly-full row boundary (valid == topk == 128)
    (1, [0], [16]),  # small prefill, empty cache
    (1, [8191], [5]),  # small prefill, long cached
    (2, [8191, 127], [3, 3]),  # mixed prefill
    (3, [99, 8191, 45841], [4, 3, 2]),  # mixed prefill + mixed sparse
    (1, [127], [1], True),  # pitched cache
    (2, [4000] * 2, [1] * 2, True),  # pitched multi-batch
    (3, [2047, 100, 8191], [1, 0, 1]),  # zero-query batch (cursor skips, startLoc slot kept)
    # Large-batch decode through the tile kernel (the binding is fused-only: every case
    # above also reaches the same fused kernel in the test arm).
    (12, [2047] * 12, [1] * 12),
    (16, [4000] * 16, [1] * 16),  # large-batch decode
    (14, [8191, 127] * 7, [3] * 14),  # large batch + small prefill, mixed sparse/dense rows
    (16, [4000] * 16, [1] * 16, True),  # pitched paged caches through the tile kernel
    # fused-route twin of the zero-query case above: a queryLen=0 row inside a
    # larger batch -- the fused shell's Run() must skip it on both halves
    # (nGroupRows = 0) while the startLoc slot stays reserved for addressing.
    (12, [2047] * 11 + [100], [1] * 11 + [0]),
    # moderate large prefill: multi-row groups / tile-batch phase rotation at
    # widths the direct golden still affords (the 8192-row chunk at topk=128
    # also runs here; the row-blocked test cross-validates at topk=1024/2048).
    (1, [2047], [512]),  # all three topk widths incl. 2048
    (2, [8191, 127], [4096, 16]),  # mixed large/small rows, large firstIdx
    (1, [8191], [8192]),  # scaled production chunk (16k ctx), direct golden
]

TOPK_VALUES = (128, 1024, 2048)

# Large-prefill shapes (thousands of query rows): (work_cfg, topk_list). The row-blocked
# golden keeps the serial workspace at GOLDEN_BLOCK_ROWS rows per call, so topk=2048 is
# affordable at full 8k-row scale; every over-budget combo above has a twin here.
LARGE_WORK = [
    ((1, [8191], [8192]), (1024, 2048)),
    ((1, [2047], [2048]), (1024, 2048)),
    ((2, [8191, 127], [4096, 16]), (1024, 2048)),
]


def max_blocks(query_lens: Iterable[int], cached_lens: Iterable[int], block_size: int) -> int:
    query_lens = list(query_lens)
    cached_lens = list(cached_lens)
    max_sum = max(a + b for a, b in zip(query_lens, cached_lens))
    return (max_sum + block_size - 1) // block_size


def rms_norm_last_dim(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    rms = x.pow(2).mean(dim=-1, keepdim=True).add(eps).sqrt()
    return x / rms


def build_ab_inputs(model_cfg, work_cfg, topk, block_size=BLOCK_SIZE):
    """Shared fixture for golden (mla_v2 dense) vs fused (gather_mla_v2) A/B.

    Both arms consume the exact same tensors (returned in the dict), so any
    output divergence isolates to the tile-level fusion. Weights are cast to
    the production 3-D per-head FRACTAL_NZ layout; the cast entries are None
    when NZ is unavailable on the container (the caller skips the case -- the
    kernels detect NZ solely by the format tag, so an untagged weight would
    fake ND coverage instead).
    """
    name, n_heads, rope_head_dim, nope_head_dim, v_head_dim, kv_lora_rank, test_dtype = model_cfg
    scale = (nope_head_dim + rope_head_dim) ** -0.5
    batch, cached_lens_list, query_len_list = work_cfg[:3]
    pitched = len(work_cfg) > 3 and bool(work_cfg[3])
    total_query_len = sum(query_len_list)
    max_num_blocks = max_blocks(query_len_list, cached_lens_list, block_size)
    label = (
        f"gather_mla_v2 {name} (batch={batch}, cached={cached_lens_list}, "
        f"query={query_len_list}, pitched={pitched}) topk={topk}"
    )
    # conftest already seeds per test; this per-label seed additionally pins the fixture
    # data so a failing case reruns identically even when invoked in isolation.
    torch.manual_seed(zlib.crc32(label.encode()))

    q_with_qr = torch.randn(total_query_len, n_heads, nope_head_dim + rope_head_dim, dtype=test_dtype)
    q_with_qr = rms_norm_last_dim(q_with_qr)
    k_cache = torch.randn(batch, max_num_blocks * block_size, kv_lora_rank, dtype=test_dtype).clamp(0.2, 1)
    k_cache = rms_norm_last_dim(k_cache)
    pe_cache = torch.randn(batch, max_num_blocks * block_size, rope_head_dim, dtype=test_dtype)
    pe_cache = rms_norm_last_dim(pe_cache)
    wkvb = torch.randn(n_heads * (nope_head_dim + v_head_dim), kv_lora_rank, dtype=test_dtype).clamp(0.2, 1)
    wkvb = wkvb.view(n_heads, nope_head_dim + v_head_dim, kv_lora_rank)

    query_lens = torch.tensor(query_len_list, dtype=torch.int32).flatten()
    cached_lens = torch.tensor(cached_lens_list, dtype=torch.int32).flatten()
    query_start_loc = (query_lens.cumsum(0) - query_lens).int()
    block_tables = (torch.arange(batch)[:, None] * max_num_blocks + torch.arange(max_num_blocks)).to(dtype=torch.int32)

    kvcache_block_num = batch * max_num_blocks
    if pitched:
        k_cache_xlite = torch.zeros(kvcache_block_num * 2, block_size, kv_lora_rank, dtype=test_dtype)[::2]
        pe_cache_xlite = torch.zeros(kvcache_block_num * 2, block_size, rope_head_dim, dtype=test_dtype)[::2]
    else:
        # identity block tables: the paged layout is a pure reshape of the
        # standard cache, so share its storage instead of a second copy
        k_cache_xlite = k_cache.view(kvcache_block_num, block_size, kv_lora_rank)
        pe_cache_xlite = pe_cache.view(kvcache_block_num, block_size, rope_head_dim)

    wukT_xlite = wkvb[:, :nope_head_dim].reshape(n_heads, nope_head_dim, kv_lora_rank).contiguous()
    wuv_xlite = wkvb[:, -v_head_dim:].transpose(1, 2).contiguous()
    # Cast the 3-D (h,t,d) view, not a 2-D reshape: only 3-D yields per-head NZ fractals in
    # head order (einsum's per-head RebindGm; 2-D matches only n_heads == 1). Both arms must
    # use this production layout, else the A/B compares two identically-mislaid weights.
    wukT_xlite = nd2nz_or_skip(wukT_xlite, f"{label} wukT")
    wuv_xlite = nd2nz_or_skip(wuv_xlite, f"{label} wuv")

    # qr split shared by both arms (the bindings do the absorb einsum internally)
    qr_xlite = q_with_qr[..., nope_head_dim:].contiguous()

    # pitched caches need the block-wise copy; non-pitched caches share storage
    # with the standard cache under the identity block tables (pure self-copy,
    # skipped)
    if pitched:
        for i in range(batch):
            qlen = int(query_lens[i].item())
            clen = int(cached_lens[i].item())
            current_k = k_cache[i : i + 1, : qlen + clen]
            current_pe = pe_cache[i : i + 1, : qlen + clen]
            sample_cache_start = i * max_num_blocks
            total_len = clen + qlen
            num_blocks_needed = (total_len + block_size - 1) // block_size
            for block_idx in range(num_blocks_needed):
                seq_start = block_idx * block_size
                seq_end = min((block_idx + 1) * block_size, total_len)
                current_seq_len = seq_end - seq_start
                k_cache_xlite[sample_cache_start + block_idx, :current_seq_len] = current_k[:, seq_start:seq_end]
                pe_cache_xlite[sample_cache_start + block_idx, :current_seq_len] = current_pe[:, seq_start:seq_end]

    # generate topk_indices per query position (causal: valid_len = clen + q_idx + 1)
    topk_rows = []
    for i in range(batch):
        qlen = query_len_list[i]
        clen = cached_lens_list[i]
        for q_idx in range(qlen):
            valid_len = clen + q_idx + 1
            perm = torch.randperm(valid_len)
            if valid_len < topk:
                # dense row: pad with the out-of-range position valid_len --
                # the dummy slots must not be read (locked by the [127] cases)
                perm = torch.cat([perm, perm.new_full((topk - valid_len,), valid_len)])
            else:
                perm = perm[:topk]
            topk_rows.append(perm)
    topk_indices = torch.stack(topk_rows)
    topk_indices, _ = torch.sort(topk_indices, dim=-1)
    topk_indices = topk_indices.to(dtype=torch.int32)

    # cross-stream: default-stream fills must retire before xlite computes on runtime stream
    torch.npu.synchronize()

    return {
        "q": q_with_qr.contiguous(),
        "qr": qr_xlite,
        "k_cache": k_cache_xlite,
        "pe_cache": pe_cache_xlite,
        "wukT": wukT_xlite,
        "wuv": wuv_xlite,
        "query_start_loc": query_start_loc,
        "query_lens": query_lens,
        "cached_lens": cached_lens,
        "block_tables": block_tables,
        "block_size": block_size,
        "topk_indices": topk_indices,
        "label": label,
        "scale": scale,
        "topk": topk,
        "nz": wukT_xlite is not None,
        "n_heads": n_heads,
        "rope_head_dim": rope_head_dim,
        "nope_head_dim": nope_head_dim,
        "v_head_dim": v_head_dim,
        "kv_lora_rank": kv_lora_rank,
        "test_dtype": test_dtype,
        "batch": batch,
        "total_query_len": total_query_len,
    }


def call_golden(rt, inp, output, *, batch=0, rows=None):
    """mla_v2(..., dense=True) over the full fixture, or a narrowed row block.

    A row block (sample `batch`, global query rows [rows[0], rows[1])) runs as
    a standalone single-sample call: per-row causal length is preserved by
    shifting cached_lens by the block's row offset, and the topk indices stay
    absolute (they address the shared paged cache). Per-row softmax
    independence makes the block-by-block concatenation equal to the full
    golden."""
    if rows is None:
        q, qr, qsl = inp["q"], inp["qr"], inp["query_start_loc"]
        lens, cached, bt, ti = inp["query_lens"], inp["cached_lens"], inp["block_tables"], inp["topk_indices"]
    else:
        lo, hi = rows
        start = int(inp["query_start_loc"][batch].item())
        clen = int(inp["cached_lens"][batch].item())
        q = inp["q"][start + lo : start + hi]
        qr = inp["qr"][start + lo : start + hi]
        ti = inp["topk_indices"][start + lo : start + hi]
        qsl = torch.tensor([0], dtype=torch.int32)
        lens = torch.tensor([hi - lo], dtype=torch.int32)
        cached = torch.tensor([clen + lo], dtype=torch.int32)
        bt = inp["block_tables"][batch : batch + 1]
    mla_v2(
        rt,
        q,
        qr,
        inp["k_cache"],
        inp["pe_cache"],
        inp["wukT"],
        inp["wuv"],
        output,
        qsl,
        lens,
        cached,
        bt,
        inp["n_heads"],
        inp["rope_head_dim"],
        inp["nope_head_dim"],
        inp["v_head_dim"],
        inp["kv_lora_rank"],
        inp["block_size"],
        1 if rows is not None else inp["batch"],
        inp["scale"],
        ti,
        top_k=inp["topk"],
        nz=inp["nz"],
        enable_flash_attention=False,
        tile_size_of_cached_kv=8192,
        dense=True,
    )


def call_fused(rt, inp, output):
    gather_mla_v2(
        rt,
        inp["q"],
        inp["qr"],
        inp["k_cache"],
        inp["pe_cache"],
        inp["wukT"],
        inp["wuv"],
        output,
        inp["query_start_loc"],
        inp["query_lens"],
        inp["cached_lens"],
        inp["block_tables"],
        inp["topk_indices"],
        inp["n_heads"],
        inp["rope_head_dim"],
        inp["nope_head_dim"],
        inp["v_head_dim"],
        inp["kv_lora_rank"],
        inp["block_size"],
        inp["batch"],
        inp["scale"],
        inp["topk"],
    )


def gather_mla_cases():
    """One case per (model, work, effective topk).

    The topk clamp mirrors the test protocol: topk = min(topk, max(cached +
    query)); duplicates are deduped. Every WORK entry's max(cached+query) is
    16-aligned so the fused op's %16 DMA-alignment precondition survives the
    clamp."""
    for model in MODELS:
        name = model[0]
        for i, work_cfg in enumerate(WORK):
            batch, cached_lens_list, query_len_list = work_cfg[:3]
            max_sum = max(c + q for c, q in zip(cached_lens_list, query_len_list))
            work_id = f"b{batch}-q{sum(query_len_list)}-k{max(cached_lens_list)}"
            for topk in sorted({min(t, max_sum) for t in TOPK_VALUES}):
                yield pytest.param(model, work_cfg, topk, id=f"{name}-w{i:02d}-{work_id}-topk{topk}")


@pytest.mark.parametrize("model,work_cfg,topk", gather_mla_cases())
def test_gather_mla_v2_dense_ab(runtime_large, model, work_cfg, topk):
    """Bit-exact A/B: fused tile kernel vs the serial two-op dense route."""
    batch, cached_lens_list, query_len_list = work_cfg[:3]
    ws_bytes = sum(query_len_list) * topk * (model[5] + model[2]) * model[6].itemsize
    if ws_bytes > GOLDEN_DIRECT_BYTES:
        pytest.skip(
            f"golden dense workspace {ws_bytes >> 20}MiB exceeds the direct-golden budget "
            f"({GOLDEN_DIRECT_BYTES >> 20}MiB) -- the row-blocked large-prefill test covers this shape"
        )
    check_dense_ab(runtime_large, build_ab_inputs(model, work_cfg, topk))


@pytest.mark.parametrize("block_size", [16, BLOCK_SIZE])
def test_gather_mla_v2_c8(runtime_large, block_size):
    # A partial dense chunk and enough sparse rows to wrap the three workspace phases.
    inp = build_ab_inputs(MODELS[1], (2, [14, 4096], [3, 97]), 2048, block_size)
    k, pe = inp["k_cache"], inp["pe_cache"]
    q, scale = torch_npu.npu_dynamic_block_quant(
        torch.randn_like(k).view(-1, 1, k.shape[-1]), dst_type=torch.int8, row_block_size=1, col_block_size=128
    )
    scale = scale.reshape(*k.shape[:-1], -1).float()
    inp["k_cache"] = torch.cat((q.view_as(k), pe.view(torch.int8), scale.view(torch.int8)), dim=-1)
    inp["pe_cache"] = pe.new_empty(0)
    check_dense_ab(runtime_large, inp)


def check_dense_ab(runtime_large, inp):
    if not inp["nz"]:
        pytest.skip("FRACTAL_NZ tag unavailable (wukT)")
    if inp["wuv"] is None:
        pytest.skip("FRACTAL_NZ tag unavailable (wuv)")

    output_golden = torch.zeros(inp["total_query_len"], inp["n_heads"], inp["v_head_dim"], dtype=inp["test_dtype"])
    torch.npu.synchronize()
    call_golden(runtime_large, inp, output_golden)
    output_fused = torch.zeros(inp["total_query_len"], inp["n_heads"], inp["v_head_dim"], dtype=inp["test_dtype"])
    torch.npu.synchronize()
    call_fused(runtime_large, inp, output_fused)
    torch.npu.synchronize()
    # Zero tolerance: the two paths run the same deterministic kernels on the
    # same inputs (per-row QK/softmax/SV), so any mismatch is a real fusion
    # bug, not precision noise.
    torch.testing.assert_close(output_fused, output_golden, atol=0.0, rtol=0.0, msg=inp["label"])


def large_prefill_cases():
    for model in MODELS:
        for work_cfg, topks in LARGE_WORK:
            batch, cached_lens_list, query_len_list = work_cfg[:3]
            for topk in topks:
                yield pytest.param(
                    model,
                    work_cfg,
                    topk,
                    id=f"{model[0]}-b{batch}-q{sum(query_len_list)}-k{max(cached_lens_list)}-topk{topk}",
                )


@pytest.mark.parametrize("model,work_cfg,topk", large_prefill_cases())
def test_gather_mla_v2_large_prefill_ab(runtime_large, model, work_cfg, topk):
    """Large-prefill A/B at chunked-prefill scale (thousands of query rows).

    The fused arm runs ONE launch over the whole batch -- the row-group /
    tile-batch machinery (nGroupRows > 1, phase rotation across tile batches,
    large firstIdx) only engages at this scale. The golden runs row-block-wise
    (see call_golden) because the full-batch serial workspace would not fit
    the runtime pool at these shapes."""
    inp = build_ab_inputs(model, work_cfg, topk)
    if not inp["nz"]:
        pytest.skip("FRACTAL_NZ tag unavailable (wukT)")
    if inp["wuv"] is None:
        pytest.skip("FRACTAL_NZ tag unavailable (wuv)")

    output_fused = torch.zeros(inp["total_query_len"], inp["n_heads"], inp["v_head_dim"], dtype=inp["test_dtype"])
    torch.npu.synchronize()
    call_fused(runtime_large, inp, output_fused)
    torch.npu.synchronize()

    for i in range(inp["batch"]):
        qlen = int(inp["query_lens"][i].item())
        for lo in range(0, qlen, GOLDEN_BLOCK_ROWS):
            hi = min(lo + GOLDEN_BLOCK_ROWS, qlen)
            output_block = torch.zeros(hi - lo, inp["n_heads"], inp["v_head_dim"], dtype=inp["test_dtype"])
            torch.npu.synchronize()
            call_golden(runtime_large, inp, output_block, batch=i, rows=(lo, hi))
            torch.npu.synchronize()
            start = int(inp["query_start_loc"][i].item())
            torch.testing.assert_close(
                output_block,
                output_fused[start + lo : start + hi],
                atol=0.0,
                rtol=0.0,
                msg=f"{inp['label']} golden row block [{lo},{hi}) of sample {i}",
            )


# ---------------------------------------------------------------------------
# Determinism poison (A -> P -> A pool reuse): the poison run's larger calcLen
# writes the lanes the victim leaves unwritten with x100 values; the victim's
# outputs must stay bit-exact (read ⊆ write + softmax ROUND_UP(calcLen, 4*svk0)
# zero-fill writeback, never workspace zeroing). batch=1 victims the serial
# dense/flash paths, batch=16 the fused tile ring — a reuse window the clean-
# workspace A/B does not lock (mutation-tested: dropping the outN padding
# reddens the fused victim, max_abs 608; shrinking the gather write bound stays
# A/B's territory).
# ---------------------------------------------------------------------------

POISON_MAG = 100.0
# (batch, cached_victim, qlen, topk, cached_poison, poison_via)
POISON_CONFIGS = [
    (1, 5, 8, 72, 205, "dense"),
    (1, 5, 8, 72, 4096, "flash"),
    (16, 5, 6, 128, 205, "fused"),
]


def poison_case(model_cfg, batch, cached, q_len, topk, mag):
    # Same reproducibility contract as build_ab_inputs: seed by the case's
    # geometry so reruns see identical poison/victim data.
    torch.manual_seed(zlib.crc32(f"{model_cfg[0]}-b{batch}-c{cached}-q{q_len}-k{topk}".encode()))
    total_q = batch * q_len
    total_len = cached + q_len
    max_num_blocks = (total_len + BLOCK_SIZE - 1) // BLOCK_SIZE
    name, n_heads, rope_head_dim, nope_head_dim, v_head_dim, kv_lora_rank, test_dtype = model_cfg
    scale = (nope_head_dim + rope_head_dim) ** -0.5
    q = torch.randn(total_q, n_heads, nope_head_dim + rope_head_dim, dtype=test_dtype)
    qr = q[..., nope_head_dim:].contiguous()
    wkvb = torch.randn(n_heads * (nope_head_dim + v_head_dim), kv_lora_rank, dtype=test_dtype).clamp(0.2, 1)
    wkvb = wkvb.view(n_heads, nope_head_dim + v_head_dim, kv_lora_rank)
    k = torch.randn(batch * max_num_blocks, BLOCK_SIZE, kv_lora_rank, dtype=test_dtype).clamp(0.2, 1) * mag
    pe = torch.randn(batch * max_num_blocks, BLOCK_SIZE, rope_head_dim, dtype=test_dtype) * mag
    wukT = wkvb[:, :nope_head_dim].reshape(n_heads, nope_head_dim, kv_lora_rank).contiguous()
    wuv = wkvb[:, -v_head_dim:].transpose(1, 2).contiguous()

    ql = torch.full((batch,), q_len, dtype=torch.int32)
    cl = torch.full((batch,), cached, dtype=torch.int32)
    qsl = torch.arange(batch, dtype=torch.int32) * q_len
    bt = torch.zeros(batch, max_num_blocks, dtype=torch.int32)
    for i in range(batch):
        bt[i] = torch.arange(i * max_num_blocks, (i + 1) * max_num_blocks)
    rows = []
    for _ in range(batch):
        for _q in range(q_len):
            pool = torch.randperm(total_len)
            if total_len < topk:
                perm = torch.cat([pool[:total_len], pool.new_full((topk - total_len,), total_len - 1)])
            else:
                perm = pool[:topk]
            rows.append(torch.sort(perm)[0])
    ti = torch.stack(rows).to(torch.int32)
    out = torch.zeros(total_q, n_heads, v_head_dim, dtype=test_dtype)
    torch.npu.synchronize()
    return {
        "q": q,
        "qr": qr,
        "k": k,
        "pe": pe,
        "wukT": wukT,
        "wuv": wuv,
        "out": out,
        "qsl": qsl,
        "ql": ql,
        "cl": cl,
        "bt": bt,
        "ti": ti,
        "batch": batch,
        "topk": topk,
        "n_heads": n_heads,
        "rope_head_dim": rope_head_dim,
        "nope_head_dim": nope_head_dim,
        "v_head_dim": v_head_dim,
        "kv_lora_rank": kv_lora_rank,
        "scale": scale,
    }


def poison_run(rt, via, c):
    if via == "fused":
        # Victim and poison both traverse the fused kernel (binding is fused-only): the
        # poison's larger calcLen saturates topk and writes lanes the victim leaves unwritten.
        gather_mla_v2(
            rt,
            c["q"],
            c["qr"],
            c["k"],
            c["pe"],
            c["wukT"],
            c["wuv"],
            c["out"],
            c["qsl"],
            c["ql"],
            c["cl"],
            c["bt"],
            c["ti"],
            c["n_heads"],
            c["rope_head_dim"],
            c["nope_head_dim"],
            c["v_head_dim"],
            c["kv_lora_rank"],
            BLOCK_SIZE,
            c["batch"],
            c["scale"],
            c["topk"],
        )
    elif via == "dense":
        mla_v2(
            rt,
            c["q"],
            c["qr"],
            c["k"],
            c["pe"],
            c["wukT"],
            c["wuv"],
            c["out"],
            c["qsl"],
            c["ql"],
            c["cl"],
            c["bt"],
            c["n_heads"],
            c["rope_head_dim"],
            c["nope_head_dim"],
            c["v_head_dim"],
            c["kv_lora_rank"],
            BLOCK_SIZE,
            c["batch"],
            c["scale"],
            c["ti"],
            top_k=c["topk"],
            nz=False,
            enable_flash_attention=False,
            tile_size_of_cached_kv=8192,
            dense=True,
        )
    else:
        empty = torch.zeros(0, dtype=torch.int32)
        mla_v2(
            rt,
            c["q"],
            c["qr"],
            c["k"],
            c["pe"],
            c["wukT"],
            c["wuv"],
            c["out"],
            c["qsl"],
            c["ql"],
            c["cl"],
            c["bt"],
            c["n_heads"],
            c["rope_head_dim"],
            c["nope_head_dim"],
            c["v_head_dim"],
            c["kv_lora_rank"],
            BLOCK_SIZE,
            c["batch"],
            c["scale"],
            empty,
            top_k=0,
            nz=False,
            enable_flash_attention=True,
            tile_size_of_cached_kv=c["topk"],
            dense=False,
        )
    torch.npu.synchronize()


@pytest.mark.parametrize("model", MODELS, ids=[m[0] for m in MODELS])
@pytest.mark.parametrize(
    "poison_cfg",
    POISON_CONFIGS,
    ids=[f"b{b}-q{q}-k{k}-p{p}-{v}" for b, _, q, k, p, v in POISON_CONFIGS],
)
def test_gather_mla_v2_poison_determinism(runtime_large, model, poison_cfg):
    batch, cached_victim, q_len, topk, cached_poison, via = poison_cfg
    victim = poison_case(model, batch, cached_victim, q_len, topk, mag=1.0)
    poison = poison_case(model, batch, cached_poison, q_len, topk, mag=POISON_MAG)
    # The victim runs its OWN route (fused configs victimize the fused kernel; dense/flash
    # the serial path), so A and A' bracket the poison on the exact reuse window.
    victim_via = "fused" if via == "fused" else "dense"
    poison_run(runtime_large, victim_via, victim)
    out_a = victim["out"].clone()
    poison_run(runtime_large, via, poison)
    poison_run(runtime_large, victim_via, victim)
    dmax = (victim["out"] - out_a).abs().max().item()
    assert dmax == 0, (
        f"stale-lane leak: {model[0]} b={batch} cached={cached_victim} q={q_len} topk={topk} "
        f"poison={cached_poison}/{via}: A'-A max_abs={dmax}"
    )


@pytest.mark.parametrize(
    "case_id,n_heads,rope,nope,kv_lora_rank,topk,msg",
    [
        ("zero-topk", 8, 64, 128, 512, 0, "indexTopK must be > 0"),
        ("topk-over-max", 8, 64, 128, 512, 4096, "should be less than or equal to"),
        ("topk-unaligned", 8, 64, 128, 512, 100, "must be a multiple of 16"),
        ("heads-geometry", 126, 64, 192, 512, 128, "no softmax scratch parking room"),
        ("rank-lt-rope", 8, 128, 128, 64, 128, "cannot swap channels host-side"),
        ("rank-unaligned", 8, 64, 128, 520, 128, "channel rank should be a multiple of 16"),
    ],
)
def test_gather_mla_v2_host_guards(runtime_large, case_id, n_heads, rope, nope, kv_lora_rank, topk, msg):
    """The fused op's fail-loud host guards (XliteOpGatherMLAV2, op.cpp):
    each violating geometry/width throws before the launch."""
    cached = 16
    total_q = 1
    v_head_dim = 128
    max_num_blocks = (cached + total_q + BLOCK_SIZE - 1) // BLOCK_SIZE
    q = torch.randn(total_q, n_heads, nope + rope, dtype=torch.bfloat16)
    qr = q[..., nope:].contiguous()
    k = torch.randn(max_num_blocks, BLOCK_SIZE, kv_lora_rank, dtype=torch.bfloat16)
    pe = torch.randn(max_num_blocks, BLOCK_SIZE, rope, dtype=torch.bfloat16)
    wukT = torch.randn(n_heads, nope, kv_lora_rank, dtype=torch.bfloat16)
    wuv = torch.randn(n_heads, kv_lora_rank, v_head_dim, dtype=torch.bfloat16)
    out = torch.zeros(total_q, n_heads, v_head_dim, dtype=torch.bfloat16)
    qsl = torch.tensor([0], dtype=torch.int32)
    ql = torch.tensor([total_q], dtype=torch.int32)
    cl = torch.tensor([cached], dtype=torch.int32)
    bt = torch.zeros(1, max_num_blocks, dtype=torch.int32)
    bt[0] = torch.arange(max_num_blocks)
    # shape only matters up to the guard; indexTopK is checked before use
    ti = torch.zeros(total_q, max(topk, 16), dtype=torch.int32)
    torch.npu.synchronize()
    with pytest.raises(RuntimeError, match=msg):
        gather_mla_v2(
            runtime_large,
            q,
            qr,
            k,
            pe,
            wukT,
            wuv,
            out,
            qsl,
            ql,
            cl,
            bt,
            ti,
            n_heads,
            rope,
            nope,
            v_head_dim,
            kv_lora_rank,
            BLOCK_SIZE,
            1,
            (nope + rope) ** -0.5,
            topk,
        )


class TestGatherMlaFusedPaysPinning:
    """Pin the large-prefill cost-model flip points (host predicate, no NPU work).

    The cost model (GatherMlaLargePrefillFusedPays) gates the fused routing via the
    part-specific WALK_EQUIV (soc_name: only 910B4 splits by step composition --
    pure large-prefill steps = 78, mixed decode+chunk steps = 200; every other part
    = 40 for both). These cases pin the calibrated boundaries -- L* = 10240 at the
    GLM calibration point (topk 2048 / 8 local heads) -- so any change to the model
    shows up here instead of as a serving regression. Derivation and the full
    calibration grids: doc/developer_guide/kernels/gather_mla_v2.md.
    """

    # GLM per-card geometry, default part: L* = WALK_EQUIV(40) * 2048 / 8 = 10240.
    TOPK, HEADS = 2048, 8

    def pay(self, q, c, topk=TOPK, heads=HEADS, soc="Ascend910_9382", mixed=False):
        return gather_mla_fused_pays(soc, q, c, topk, heads, mixed)

    def test_boundary_strict_inequality(self):
        # walk = c + q//2 must EXCEED L* (strict >): equality stays flash.
        assert not self.pay(q=16384, c=2048)  # 8192 + 2048 = 10240 == L*
        assert self.pay(q=16384, c=2049)  # 10241 > L*
        assert not self.pay(q=16384, c=2047)  # 10239 < L*

    def test_single_step_flip(self):
        # c=0 crossover sits between 16k (walk 8192, flash) and 32k (walk
        # 16384, fused) -- the op-level calibration anchor.
        assert not self.pay(q=16384, c=0)
        assert self.pay(q=32768, c=0)

    def test_chunked_flip(self):
        # q=8192 chunks flip at chunk-2: cached 8192 (walk 12288) is the
        # first fused point; cached 4096 (walk 8192) stays flash.
        assert not self.pay(q=8192, c=4096)
        assert self.pay(q=8192, c=8192)

    def test_th_scaling(self):
        # L* = WALK_EQUIV * topk / heads halves under topk/2 or heads*2: a walk that
        # ties L* at the calibration point flips once L* halves.
        assert not self.pay(q=16384, c=2048)  # walk 10240 == L*(10240)
        assert self.pay(q=16384, c=2048, topk=1024)  # L* = 5120 < walk 10240
        assert self.pay(q=8192, c=2048, topk=1024)  # walk 6144 > L*(5120)
        assert self.pay(q=8192, c=2048, heads=16)  # L* = 5120 < walk 6144

    def test_part_flip(self):
        # 910B4 ("Ascend910B4", the ~0.8T part) splits by step composition.
        # PURE large-prefill steps resolve to WALK_EQUIV = 78 (L* = 19968): the
        # offline 32k prefill anchor (fused chunk-3 won 1.57x there) -- 8k/16k/32k
        # single-step flash (the -29% shape stays excluded), chunk-3+ fused.
        assert not self.pay(q=16384, c=0, soc="Ascend910B4")
        assert not self.pay(q=32768, c=0, soc="Ascend910B4")  # walk 16384 < L* (the daily -29% shape stays excluded)
        assert not self.pay(q=8192, c=8192, soc="Ascend910B4")  # walk 12288 < L*
        assert self.pay(q=8192, c=16384, soc="Ascend910B4")  # walk 20480 > L*
        # MIXED decode+chunk steps resolve to WALK_EQUIV = 200 (L* = 51200,
        # recalibrated 26.12.18 on per-entry walks): the fused route also serves
        # the co-batched decode entries and measured slower than flash across the
        # chunk-3/4 band (walks 20480/28672), while the 60k chunk-7 design win
        # (walk 53248) stays fused.
        assert not self.pay(q=32768, c=0, soc="Ascend910B4", mixed=True)
        assert not self.pay(q=49152, c=0, soc="Ascend910B4", mixed=True)  # walk 24576 < L*
        assert not self.pay(q=8192, c=8192, soc="Ascend910B4", mixed=True)
        assert not self.pay(q=8192, c=16384, soc="Ascend910B4", mixed=True)
        assert not self.pay(q=8192, c=24576, soc="Ascend910B4", mixed=True)  # walk 28672 < L*
        assert self.pay(q=8192, c=49152, soc="Ascend910B4", mixed=True)  # walk 53248 > L*
        # Every other part -- 910B3 (same 20 cores, 1.6T), the 93xx
        # generation, an unknown name -- keeps the default 40 for both contexts.
        assert self.pay(q=32768, c=0, soc="Ascend910B3")
        assert self.pay(q=32768, c=0, soc="Ascend910_9382")
        assert self.pay(q=32768, c=0, soc="")
        assert self.pay(q=32768, c=0, soc="Ascend910B3", mixed=True)
        assert self.pay(q=32768, c=0, soc="Ascend910_9382", mixed=True)
        assert self.pay(q=32768, c=0, soc="", mixed=True)

    def test_910b4_boundary_strict_inequality(self):
        # The 910B4 mirrors of test_boundary_strict_inequality: both L* values
        # must be EXACT -- pure 78 * 2048 / 8 = 19968 and mixed 200 * 2048 / 8
        # = 51200 -- so equality stays flash and +1 flips; any W other than
        # 78/200 fails one of these.
        assert not self.pay(q=32768, c=3584, soc="Ascend910B4")  # 16384+3584 = 19968 == L*
        assert self.pay(q=32768, c=3585, soc="Ascend910B4")  # 19969 > L*
        assert not self.pay(q=32768, c=3583, soc="Ascend910B4")  # 19967 < L*
        assert not self.pay(q=8192, c=47104, soc="Ascend910B4", mixed=True)  # +4096 = 51200
        assert self.pay(q=8192, c=47105, soc="Ascend910B4", mixed=True)  # 51201 > L*
        assert not self.pay(q=8192, c=47103, soc="Ascend910B4", mixed=True)  # 51199 < L*

    def test_invalid_head_config_fails_safe(self):
        # nLocalHeads == 0 (defTpSize > nHeads / non-divisible TP) must not
        # SIGFPE the host; it fails safe to the flash baseline.
        assert not self.pay(q=32768, c=49152, heads=0)


class TestGatherMlaLargePrefillWalkMaxPinning:
    """Pin the per-entry walk aggregation (host probe, no NPU work).

    The large-prefill cost model consumes the PER-ENTRY walk argmax, not the
    batch maxima: in mixed decode+chunk steps the old batch-maxima pairing
    (a decoder's cached + a chunker's query) forms a fictional walk that
    over-fused chunks whose real walk is tiny -- the 16k/32k regression root
    cause (26.12.18). These pins hold the aggregation contract: decode rows
    (q <= 6) are excluded, the argmax large-prefill entry wins, single-entry
    pure prefill steps match the old batch maxima exactly, and pure-decode
    steps return (0, 0) (the family gate's small branch decides without the
    cost model). The mixed/pure WALK_EQUIV split itself is pinned in
    TestGatherMlaFusedPaysPinning above via mixed=True/False.
    """

    def walk(self, lens, cached, threshold=6):
        # explicit device="cpu": torch_npu's import retargets the default device,
        # and this probe is a pure host predicate (see the pyi docstring).
        out = gather_mla_large_prefill_walk_max(
            torch.tensor(lens, dtype=torch.int64, device="cpu"),
            torch.tensor(cached, dtype=torch.int64, device="cpu"),
            len(lens),
            threshold,
        )
        return int(out[0]), int(out[1])

    def test_decode_entry_excluded(self):
        # The 26.12.18 diag2 mixed step: the q=1 decode entry's cached (16469)
        # must not leak into the walk -- the chunk's own geometry decides.
        assert self.walk([1, 1411, 6780], [16469, 0, 8107]) == (6780, 8107)

    def test_mtp_entry_counts_as_large_prefill_today(self):
        # q=85 MTP entries pass the q > 6 filter, so their walk participates.
        # Known residual: harmless while cached + q/2 stays below L*; if a
        # long-context MTP entry ever over-fuses a low-walk chunk, the planned
        # extension excludes decode-style entries by a cached/q ratio test.
        assert self.walk([85, 8107], [16384, 0]) == (85, 16384)

    def test_single_entry_pure_prefill(self):
        # Single geometry: per-entry == the old batch maxima (offline parity).
        assert self.walk([32768], [0]) == (32768, 0)
        assert self.walk([8192], [16384]) == (8192, 16384)

    def test_multi_entry_takes_argmax(self):
        # Two chunks: the larger walk (cached + q/2) wins, not the first entry.
        assert self.walk([6780, 1411], [8107, 0]) == (6780, 8107)

    def test_no_large_entry_returns_zero(self):
        # Pure decode step: no large-prefill entry -> (0, 0); the family gate's
        # small branch decides without consulting the cost model.
        assert self.walk([1, 1], [5000, 6000]) == (0, 0)

    def test_threshold_respected(self):
        # small_prefill_threshold flips inclusion: q=50 counts as large at the
        # production threshold (6) but is skipped at 100, demoting the argmax
        # to the remaining chunk.
        assert self.walk([50, 8107], [20000, 0]) == (50, 20000)
        assert self.walk([50, 8107], [20000, 0], threshold=100) == (8107, 0)


class TestGatherMlaV2FusedEligiblePinning:
    """Pin the fused-kernel geometry predicate (host, no NPU work).

    GatherMlaV2FusedEligible (op.h) mirrors the throw set of
    XliteOpGatherMLAV2 so both routers (model.cpp's family fold, op.cpp's
    internal dispatch) degrade to the serial two-op path instead of
    throwing. These cases pin each geometry branch at the GLM calibration
    geometry (topk 2048 / 8 heads / kv 512 / rope 64 / block 128), so a
    predicate/throw-set drift shows up here instead of as a route
    flip-flop. The companion fail-loud surface is pinned by
    test_gather_mla_v2_host_guards.
    """

    TOPK, HEADS, RANK, ROPE, BLOCK = 2048, 8, 512, 64, 128

    def eligible(self, topk=TOPK, heads=HEADS, rank=RANK, rope=ROPE, block=BLOCK):
        return gather_mla_v2_fused_eligible(topk, heads, rank, rope, block)

    def test_glm_geometry_eligible(self):
        assert self.eligible()

    def test_topk_ceiling_and_alignment(self):
        assert not self.eligible(topk=4096)  # over MAX_TOPK_NUM(2048)
        assert not self.eligible(topk=100)  # 100 % 16 != 0
        assert self.eligible(topk=16)  # smallest aligned width

    def test_m0_row_budget(self):
        # ROW_TILE(1) * heads + 4 <= XLITE_MAX_M0(128): 124 exactly fits,
        # 125 overflows (the host-guards case uses 126).
        assert self.eligible(heads=124)
        assert not self.eligible(heads=125)

    def test_rank_relation_and_alignment(self):
        assert not self.eligible(rank=64, rope=128)  # kvLoraRank < ropeHeadDim
        assert not self.eligible(rank=520)  # 520 % 16 != 0
        assert not self.eligible(rope=100)  # 100 % 16 != 0

    def test_block_size_multiple(self):
        assert not self.eligible(block=100)  # 100 % 32 != 0
        assert self.eligible(block=96)  # 96 % 32 == 0

    def test_zero_topk_passes_predicate_throws_in_op(self):
        # The one deliberate predicate/throw-set divergence: 0 clears the ceiling and
        # 16-alignment, so the predicate passes but the op still throws ("indexTopK
        # must be > 0") — a zero-width gather is a caller bug, kept fail-loud.
        assert self.eligible(topk=0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
