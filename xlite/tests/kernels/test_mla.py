#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""
mla kernel test (unified).

Each (model, work, topk) case runs the `mla_v2` interface against a standard
reference implementation. The standard loop computes:

    q_absorb  = q_nope @ WUK[:, :nope_head_dim]            # host-side absorb
    scores    = (q_absorb @ k_cache + q_rope @ pe_cache) * scale + mask
    o_absorb  = softmax(scores) @ k_cache                  # shape (t, h, kv_lora_rank)
    output    = o_absorb @ WUV                             # shape (t, h, v_head_dim)

- `mla_v2`: three-kernel path — wuk einsum + mla_v2 attention kernel + wuv
  einsum — takes qWithQr + qr + wuk_t + wuv, output is the projected tensor
  (v_head_dim), compared against `output`.

`pe_cache` here is the RoPE'd key slice (shape (batch, max_seq, rope_head_dim)),
semantically identical to the mla_v2 op's `pe_cache`.

Collected by the default pytest run; also directly executable:
``python tests/kernels/test_mla.py``.
"""

import math
import sys
from collections.abc import Iterable

import pytest
import torch
import torch_npu  # noqa: F401

from tests.models.weight_utils import nd2nz_or_skip
from xlite._C import mla_v2

XLITE_COVERAGE_KERNEL_PREFIXES = (
    "dsa_cp_gather_metadata",
    "einsum_mht_htd_mhd_",
    "flash_mla_v2_",
    "gather_sparse_kv_cache_",
    "mla_v2_",
)

weight_nz = True
enable_flash = True
tile_size = 8192

BLOCK_SIZE = 128
MAX_SOFTMAX_PINGPONG_LEN = 10496
# dense (gather) path supports decode and small prefill; mirrors the model's
# XLITE_SMALL_PREFILL_THRESHOLD gating (csrc/model.cpp).
MAX_DENSE_QUERY_LEN = 6

# model configurations: name, n_heads, rope_head_dim, nope_head_dim, v_head_dim, kv_lora_rank, dtype
MODELS = [
    ("base", 1, 64, 128, 128, 16, torch.bfloat16),
    ("deepseek_v3", 16, 64, 128, 128, 512, torch.bfloat16),
    ("glm5", 8, 64, 192, 256, 512, torch.bfloat16),
    # GLM-5.3-Flash NoPE sparse MLA: no rope plane at all (rope_head_dim=0, empty pe slot).
    ("glm5flash_nope", 8, 0, 192, 256, 512, torch.bfloat16),
]

# work configurations: batch, cached_lens, query_lens, [pitched].
# pitched=True: caches as buf[::2] views (double dim-0 stride) — exercises stride-aware addressing.
WORK = [
    (1, [0], [1]),
    (1, [0], [30]),
    (1, [0], [77]),
    (1, [0], [128]),
    (1, [0], [256]),
    (1, [0], [1600]),
    (1, [0], [2528]),
    (1, [100], [30]),
    (8, [0] * 8, [789, 65, 13, 6545, 24, 190, 2432, 124]),
    (2, [4000] * 2, [1] * 2),
    (2, [6000] * 2, [1] * 2),
    (2, [131071] * 2, [1] * 2),
    (5, [8, 13, 65, 11, 5], [1] * 5),
    (1, [128], [128]),
    (1, [16384], [1]),
    (3, [32751] * 3, [1] * 3),
    (3, [2047, 8191, 45841], [1] * 3),
    (4, [2047] * 4, [1] * 4),
    (1, [131071], [1]),
    (1, [127], [1]),
    (1, [4096], [1]),
    (1, [0], [30], True),
    (1, [127], [1], True),
    (2, [4000] * 2, [1] * 2, True),
    # small-prefill (MTP) cases: long cached + query_len <= MAX_DENSE_QUERY_LEN,
    # exercising the per-query-token dense gather path. Mixed dense/sparse rows
    # (short cached stays dense, long cached goes sparse) within one batch.
    (1, [8191], [5]),
    (2, [8191, 127], [3, 3]),
    (3, [99, 8191, 45841], [4, 3, 2]),
    (2, [4096, 4097], [2, 6]),
]


def max_blocks(query_lens: Iterable[int], cached_lens: Iterable[int], BLOCK_SIZE: int) -> int:
    """Number of BLOCK_SIZE blocks covering max(query_lens[i] + cached_lens[i])."""
    query_lens = list(query_lens)
    cached_lens = list(cached_lens)
    max_sum = max(a + b for a, b in zip(query_lens, cached_lens))
    return (max_sum + BLOCK_SIZE - 1) // BLOCK_SIZE


_RMS_CHUNK_ROWS = 2048
# ~64MB of bf16 score rows per chunk: bounds the [chunk, h, clen+qlen]
# temporaries that dominate the reference-side peak on long-KV cases
_SCORE_CHUNK_ELEMS = 32 * 1024 * 1024


def rms_norm_last_dim(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    # In-place, row-chunked: per-row math is identical to the one-shot
    # ``x / rms`` (mean/sqrt/div are row-local), but the pow(2) temporary is
    # bounded to _RMS_CHUNK_ROWS rows instead of a full cache-sized fp/bf
    # copy, which otherwise dominates the case's peak allocation.
    if x.numel() == 0:
        return x  # e.g. pe_cache with rope_head_dim == 0: reshape(-1, 0) is ambiguous
    rows = x.reshape(-1, x.shape[-1])
    for s in range(0, rows.shape[0], _RMS_CHUNK_ROWS):
        c = rows[s : s + _RMS_CHUNK_ROWS]
        c.div_(c.pow(2).mean(dim=-1, keepdim=True).add(eps).sqrt())
    return x


# (heads, cached_lens, query_lens, top_k, [pitched_blocks])
DSA_CP_CASES = [
    pytest.param((64, [0], [19], 2048), id="h64-c0-q19-k2048"),
    pytest.param((64, [2030], [39], 2048), id="h64-c2030-q39-k2048"),
    pytest.param((64, [32768], [64], 2048), id="h64-c32768-q64-k2048"),
    pytest.param((64, [4096, 0, 131000, 16], [13, 0, 33, 3], 2048), id="h64-mixed-k2048"),
    pytest.param((128, [4096, 1], [1, 2], 128), id="h128-c4096-1-k128"),
    pytest.param((2, [8192], [3], 128), id="h2-c8192-k128"),
    pytest.param((1, [127], [1], 128), id="h1-c127-k128"),
    pytest.param((64, [0, 0], [0, 0], 2048), id="h64-empty-k2048"),
    pytest.param((64, [2176, 17, 4096], [11, 29, 27], 2048), id="h64-three-q-k2048"),
    # Multiple two-query-per-core groups on A3, including short-history
    # rows, a request boundary and an incomplete final group.
    pytest.param((64, [4096, 17, 8192], [31, 17, 81], 2048), id="h64-a3-groups-k2048"),
    # Gather chunk/padding boundaries and different original page tables.
    pytest.param((64, [0, 30, 31, 32, 126, 127, 128, 2048], [1] * 8, 128), id="h64-boundaries-k128"),
    # Persistent blockTables retain extra rows and the original row pitch
    # after the runtime narrows columns to this step's context length.
    pytest.param((64, [4096, 17, 8192], [31, 17, 81], 2048, True), id="h64-a3-groups-k2048-pitched"),
]


@pytest.mark.parametrize("case", DSA_CP_CASES)
def test_dsa_cp_gather_mla(runtime_large, case):
    from xlite._C import dsa_cp_gather_mla

    torch.manual_seed(42)
    heads, histories, lengths, top_k = case[:4]
    pitched_blocks = len(case) > 4 and case[4]
    total_queries = sum(lengths)
    contexts = [history + length for history, length in zip(histories, lengths)]
    pages = [(length + BLOCK_SIZE - 1) // BLOCK_SIZE for length in contexts]
    num_pages = max(1, sum(pages))
    max_pages = max(1, max(pages))
    q = torch.randn(total_queries, heads, 512, dtype=torch.bfloat16)
    qr = torch.randn(total_queries, heads, 64, dtype=torch.bfloat16)
    out = torch.full_like(q, float("nan"))
    expected = torch.zeros_like(q)
    # Different block pitches for K and RoPE; untouched rows are NaNs,
    # so reading unselected KV in SV is observable even at zero probability.
    k_cache = torch.full((num_pages * 2, BLOCK_SIZE, 512), float("nan"), dtype=torch.bfloat16)[::2]
    pe_cache = torch.full((num_pages * 3, BLOCK_SIZE, 64), float("nan"), dtype=torch.bfloat16)[::3]
    if pitched_blocks:
        blocks = torch.full((len(lengths) + 2, max_pages + 8), -1, dtype=torch.int32)[:, :max_pages]
    else:
        blocks = torch.full((len(lengths), max_pages), -1, dtype=torch.int32)
    physical_pages = torch.randperm(num_pages)
    topk = torch.full((total_queries, top_k), -1, dtype=torch.int32)
    lens = torch.tensor(lengths, dtype=torch.int32)
    cached = torch.tensor(histories, dtype=torch.int32)
    starts = torch.cumsum(lens, 0, dtype=torch.int32) - lens
    query_offset, page_offset = 0, 0
    for request, (history, length, context, page_count) in enumerate(zip(histories, lengths, contexts, pages)):
        blocks[request, :page_count] = physical_pages[page_offset : page_offset + page_count]
        page_offset += page_count
        logical_k = torch.randn(context, 512, dtype=torch.bfloat16)
        logical_pe = torch.randn(context, 64, dtype=torch.bfloat16)
        needed = []
        for local_query in range(length):
            row = query_offset + local_query
            causal = history + local_query + 1
            if causal <= top_k:
                selected = torch.arange(causal)
            else:
                indices = torch.randperm(causal)[:top_k]
                if row % 2 == 0:
                    indices = indices.sort().values
                # Long rows follow the existing indexer/gather contract:
                # top_k distinct, valid causal positions in arbitrary order.
                if row % 3 == 0:
                    indices = indices.sort(descending=True).values
                topk[row] = indices.to(torch.int32)
                selected = indices
            needed.append(selected)
            if selected.numel():
                keys, positions = logical_k[selected], logical_pe[selected]
                # Match the kernel's BF16 QK and probability round trips.
                scores = (q[row].float() @ keys.float().T + qr[row].float() @ positions.float().T).to(torch.bfloat16)
                probability = (scores.float() * 256**-0.5).softmax(-1).to(torch.bfloat16)
                expected[row] = (probability.float() @ keys.float()).to(torch.bfloat16)
        if needed:
            selected = torch.unique(torch.cat(needed))
            physical = blocks[request, selected // BLOCK_SIZE].long()
            within_page = selected % BLOCK_SIZE
            k_cache[physical, within_page] = logical_k[selected]
            pe_cache[physical, within_page] = logical_pe[selected]
        query_offset += length
    torch.npu.synchronize()
    dsa_cp_gather_mla(runtime_large, q, qr, k_cache, pe_cache, out, starts, lens, cached, blocks, topk, 256**-0.5)
    torch.testing.assert_close(
        out,
        expected,
        rtol=5e-2,
        atol=5e-3,
        msg=f"DSA-CP gather + dense MLA heads={heads} cached={histories} queries={lengths} top_k={top_k}",
    )


def mla_cases():
    """One case per (model, work, effective topk); topk duplicates are deduped."""
    for model in MODELS:
        name, n_heads, rope_head_dim, nope_head_dim, v_head_dim, kv_lora_rank, test_dtype = model
        for i, work_cfg in enumerate(WORK):
            batch, cached_lens_list, query_len_list = work_cfg[:3]
            max_seq_len = max_blocks(query_len_list, cached_lens_list, BLOCK_SIZE) * BLOCK_SIZE
            topk_values = sorted({min(t, max_seq_len) for t in (128, 1024, 2048)})
            work_id = f"b{batch}-q{sum(query_len_list)}-k{max(cached_lens_list)}"
            for topk in topk_values:
                yield pytest.param(
                    name,
                    n_heads,
                    rope_head_dim,
                    nope_head_dim,
                    v_head_dim,
                    kv_lora_rank,
                    test_dtype,
                    work_cfg,
                    topk,
                    id=f"{name}-w{i:02d}-{work_id}-topk{topk}",
                )


def check_mla(
    runtime,
    name,
    n_heads,
    rope_head_dim,
    nope_head_dim,
    v_head_dim,
    kv_lora_rank,
    test_dtype,
    work_cfg,
    topk,
):
    scale = (nope_head_dim + rope_head_dim) ** -0.5
    batch, cached_lens_list, query_len_list = work_cfg[:3]
    pitched = len(work_cfg) > 3 and bool(work_cfg[3])
    max_num_blocks = max_blocks(query_len_list, cached_lens_list, BLOCK_SIZE)
    max_seq_len = max_num_blocks * BLOCK_SIZE
    total_query_len = sum(query_len_list)
    label = (
        f"{name} work (batch={batch}, cached_lens={cached_lens_list}, query_lens={query_len_list}, "
        f"pitched={pitched}, topk={topk})"
    )

    # standard
    qWithQr_standard = torch.randn(total_query_len, n_heads, nope_head_dim + rope_head_dim, dtype=test_dtype)
    qWithQr_standard = rms_norm_last_dim(qWithQr_standard)
    k_cache = torch.randn(batch, max_seq_len, kv_lora_rank, dtype=test_dtype).clamp(0.2, 1)
    k_cache = rms_norm_last_dim(k_cache)
    pe_cache = torch.randn(batch, max_seq_len, rope_head_dim, dtype=test_dtype)
    pe_cache = rms_norm_last_dim(pe_cache)
    # WUK stays zero-mean (fan-in scaled): positive-clamped WUK gives all keys a huge offset
    # whose bf16 ulp (~2.3 after scale, bigger than the top-score spread) flips softmax ties
    # against the kernel's fused dot; WUV stays positive so rtol stays meaningful.
    wuk = torch.randn(n_heads, nope_head_dim, kv_lora_rank, dtype=test_dtype) / math.sqrt(nope_head_dim)
    wuv = torch.randn(n_heads, v_head_dim, kv_lora_rank, dtype=test_dtype).clamp(0.2, 1)
    wkvb = torch.cat([wuk, wuv], dim=1).reshape(n_heads * (nope_head_dim + v_head_dim), kv_lora_rank)
    wkvb = wkvb.view(n_heads, nope_head_dim + v_head_dim, kv_lora_rank)

    # causal masks are built per score chunk inside the reference loops below
    # (the pre-built per-sample list alone held ~batch * qlen * (clen+qlen)
    # live bytes at the case peak)

    # xlite
    # the op only reads q from this tensor; sharing the standard storage
    # avoids a full-size clone (the reference never mutates q)
    qWithQr_xlite = qWithQr_standard

    kvcache_block_num = max_num_blocks * batch
    if pitched:
        k_cache_xlite = torch.zeros(kvcache_block_num * 2, BLOCK_SIZE, kv_lora_rank, dtype=test_dtype)[::2]
        pe_cache_xlite = torch.zeros(kvcache_block_num * 2, BLOCK_SIZE, rope_head_dim, dtype=test_dtype)[::2]
    else:
        # identity block tables: the paged layout is a pure reshape of the
        # standard cache, so share its storage instead of a second copy (the
        # fill loop below is a no-op for the non-pitched branch)
        k_cache_xlite = k_cache.view(kvcache_block_num, BLOCK_SIZE, kv_lora_rank)
        pe_cache_xlite = pe_cache.view(kvcache_block_num, BLOCK_SIZE, rope_head_dim)

    query_lens = torch.tensor(query_len_list, dtype=torch.int32).flatten()
    cached_lens = torch.tensor(cached_lens_list, dtype=torch.int32).flatten()
    query_start_loc = (query_lens.cumsum(0) - query_lens).int()

    block_tables = (torch.arange(batch)[:, None] * max_num_blocks + torch.arange(max_num_blocks)).to(dtype=torch.int32)

    # mla_v2 inputs: pre-absorbed q_absorb + split qr (built after standard loop)
    q_absorb_xlite = torch.empty(total_query_len, n_heads, kv_lora_rank, dtype=test_dtype)
    qr_xlite = torch.empty(total_query_len, n_heads, rope_head_dim, dtype=test_dtype)
    # empty topk_indices placeholder for the top_k=0 path
    topk_indices_empty = torch.zeros(0, dtype=torch.int32)

    # mla_v2 runs wuk einsum + attention + wuv einsum in one call; split weights:
    # wukT (n_heads, nope_head_dim, kv_lora_rank), wuv (n_heads, kv_lora_rank, v_head_dim).
    wukT_xlite = wkvb[:, :nope_head_dim].reshape(n_heads, nope_head_dim, kv_lora_rank).contiguous()
    wuv_xlite = wkvb[:, -v_head_dim:].transpose(1, 2).contiguous()
    # Cast the 3-D (h,t,d) view, not a 2-D reshape: only 3-D yields per-head NZ fractals in
    # head order (einsum's per-head RebindGm; 2-D matches only n_heads == 1). If the NZ tag
    # is unavailable, skip — the kernels detect NZ solely by the format tag.
    wukT_xlite = nd2nz_or_skip(wukT_xlite, f"mla_v2 {label} wukT")
    if wukT_xlite is None:
        pytest.skip("FRACTAL_NZ tag unavailable (wukT)")
    # second weight only attempted when the first landed (at most one skip reason per case)
    wuv_xlite = nd2nz_or_skip(wuv_xlite, f"mla_v2 {label} wuv")
    if wuv_xlite is None:
        pytest.skip("FRACTAL_NZ tag unavailable (wuv)")
    output_xlite_v2 = torch.zeros(total_query_len, n_heads, v_head_dim, dtype=test_dtype)

    # standard MLA forward; q_absorb_list is reused as mla_v2 kernel input (no recomputed einsum).
    # Score einsums run in row chunks: every op involved (einsum contraction over
    # c/t, softmax over the last dim) is row-local, so chunking is bit-identical
    # while bounding the [chunk, h, clen+qlen] score temporaries that otherwise
    # dominate the case peak. The topk loop below recomputes qkc/qkr per chunk
    # instead of caching full-size per-sample score tensors.
    outputs = []
    q_absorb_list = []
    offset = 0
    for i in range(batch):
        qlen = query_len_list[i]
        clen = cached_lens_list[i]

        qWithQr_chunk = qWithQr_standard[offset : offset + qlen].unsqueeze(0)
        offset += qlen

        q_nope, q_rope = qWithQr_chunk.split([nope_head_dim, rope_head_dim], dim=-1)

        q_absorb = torch.einsum("bshd,hdc->bshc", q_nope, wkvb[:, :nope_head_dim])
        q_absorb_list.append(q_absorb.squeeze(0))

        keys_slice = k_cache[i : i + 1, : clen + qlen]
        pe_slice = pe_cache[i : i + 1, : clen + qlen]
        chunk = max(1, min(qlen, _SCORE_CHUNK_ELEMS // (n_heads * (clen + qlen))))
        for rs in range(0, qlen, chunk):
            re = min(rs + chunk, qlen)
            qkc = torch.einsum("bshc,btc->bsht", q_absorb[:, rs:re], keys_slice)
            # KR is pe_cache (the RoPE'd key slice); rope_head_dim == 0 yields
            # an all-zero bsht tensor from the empty contraction (unchanged)
            qkr = torch.einsum("bshr,btr->bsht", q_rope[:, rs:re], pe_slice)

            scores = qkc + qkr
            scores = scores * scale

            # causal mask rows for this chunk: -inf where col > clen + row
            cols = torch.arange(clen + qlen, device=scores.device).unsqueeze(0)
            rows = torch.arange(rs, re, device=scores.device).unsqueeze(1)
            mask_chunk = torch.where(cols > clen + rows, float("-inf"), 0.0).to(test_dtype)
            scores = scores + mask_chunk.unsqueeze(0).unsqueeze(1).permute(0, 2, 1, 3)

            scores = torch.softmax(scores, dim=-1)

            o_absorb = torch.einsum("bsht,btc->bshc", scores, keys_slice)
            x = torch.einsum("bshc,hdc->bshd", o_absorb, wkvb[:, -v_head_dim:])
            outputs.append(x.squeeze(0))

    output_standard = torch.cat(outputs, dim=0)

    # build mla_v2 inputs from the shared q_absorb_list (no extra einsum)
    offset = 0
    for i in range(batch):
        qlen = query_len_list[i]
        qWithQr_chunk = qWithQr_standard[offset : offset + qlen].unsqueeze(0)
        offset += qlen
        _, q_rope = qWithQr_chunk.split([nope_head_dim, rope_head_dim], dim=-1)
        q_absorb_xlite[offset - qlen : offset] = q_absorb_list[i]
        qr_xlite[offset - qlen : offset] = q_rope.squeeze(0)

    # xlite: write per-sample KV into block cache. The non-pitched caches share
    # storage with the standard cache (identity block tables), so their content
    # is already in place; only the pitched layout needs the block-wise copy.
    if pitched:
        for i in range(batch):
            qlen = query_len_list[i]
            clen = cached_lens_list[i]

            current_k = k_cache[i : i + 1, : qlen + clen]
            current_pe = pe_cache[i : i + 1, : qlen + clen]

            total_len = clen + qlen
            num_blocks_needed = (total_len + BLOCK_SIZE - 1) // BLOCK_SIZE
            sample_cache_start = i * max_num_blocks
            for block_idx in range(num_blocks_needed):
                seq_start = block_idx * BLOCK_SIZE
                seq_end = min((block_idx + 1) * BLOCK_SIZE, total_len)
                k_cache_xlite[sample_cache_start + block_idx, : seq_end - seq_start] = current_k[:, seq_start:seq_end]
                pe_cache_xlite[sample_cache_start + block_idx, : seq_end - seq_start] = current_pe[:, seq_start:seq_end]

    # ----- mla_v2 kernel (wuk einsum + mla_v2 + wuv einsum) -----
    torch.npu.synchronize()
    mla_v2(
        runtime,
        qWithQr_xlite,
        qr_xlite,
        k_cache_xlite,
        pe_cache_xlite,
        wukT_xlite,
        wuv_xlite,
        output_xlite_v2,
        query_start_loc,
        query_lens,
        cached_lens,
        block_tables,
        n_heads,
        rope_head_dim,
        nope_head_dim,
        v_head_dim,
        kv_lora_rank,
        BLOCK_SIZE,
        batch,
        scale,
        topk_indices_empty,
        top_k=0,
        nz=weight_nz,
        enable_flash_attention=enable_flash,
        tile_size_of_cached_kv=tile_size,
    )
    torch.testing.assert_close(
        output_xlite_v2, output_standard, atol=1e-5, rtol=5e-02, msg=f"mla_v2 dense standard: {label}"
    )

    # topkIndices must match the -inf-mask-before-softmax standard. The sparse path
    # needs flash for long sequences (non-flash rejects topK > 0 when max_seq_len >
    # MAX_SOFTMAX_PINGPONG_LEN); the dense path has no length limit.
    run_sparse_topk = enable_flash or max_seq_len <= MAX_SOFTMAX_PINGPONG_LEN
    if not run_sparse_topk:
        pytest.skip(f"non-flash kernel rejects topk > 0 when max_seq_len > {MAX_SOFTMAX_PINGPONG_LEN}: {label}")

    # random topk_indices per query, simulating the indexer's top-k selection
    topk_indices_list = []
    for i in range(batch):
        qlen = query_len_list[i]
        clen = cached_lens_list[i]
        # each q_idx attends only to [0, clen + q_idx] (causal)
        for q_idx in range(qlen):
            valid_len = clen + q_idx + 1  # +1: q_idx attends to itself
            perm = torch.randperm(valid_len)
            if valid_len < topk:
                # pad with -1 (kernel's topk padding contract): padding with valid_len
                # would be out of range for the last token and non-causal otherwise
                pad = perm.new_full((topk - valid_len,), -1)
                perm = torch.cat([perm, pad])
            else:
                perm = perm[:topk]
            topk_indices_list.append(perm)

    topk_indices_tensor = torch.stack(topk_indices_list)  # (total_query_len, topk)
    topk_indices_tensor, _ = torch.sort(topk_indices_tensor, dim=-1)
    topk_indices_tensor = topk_indices_tensor.to(dtype=torch.int32)

    outputs_with_topk = []
    indices_offset = 0
    global_offset = 0
    for i in range(batch):
        qlen = query_len_list[i]
        clen = cached_lens_list[i]

        # recompute qkc/qkr per chunk instead of caching full-size per-sample
        # score tensors between the two loops (same row-local math, bit-identical)
        keys_slice = k_cache[i : i + 1, : clen + qlen]
        pe_slice = pe_cache[i : i + 1, : clen + qlen]

        total_len = clen + qlen
        sample_indices = torch.stack(topk_indices_list[indices_offset : indices_offset + qlen])  # (qlen, topk)
        indices_offset += qlen

        chunk = max(1, min(qlen, _SCORE_CHUNK_ELEMS // (n_heads * total_len)))
        for rs in range(0, qlen, chunk):
            re = min(rs + chunk, qlen)
            q_absorb_c = q_absorb_list[i][rs:re].unsqueeze(0)
            q_rope_c = (
                qWithQr_standard[global_offset + rs : global_offset + re]
                .unsqueeze(0)
                .split([nope_head_dim, rope_head_dim], dim=-1)[1]
            )
            qkc = torch.einsum("bshc,btc->bsht", q_absorb_c, keys_slice)
            qkr = torch.einsum("bshr,btr->bsht", q_rope_c, pe_slice)
            scores = qkc + qkr
            scores = scores * scale

            # unmask only real positions: -1 pads stay masked (kernel contract;
            # indexing rejects negatives); index_mask built per chunk
            index_mask = torch.full((re - rs, total_len), float("-inf"), dtype=test_dtype)
            keep = sample_indices[rs:re] >= 0
            q_rows = torch.arange(re - rs).unsqueeze(1).expand_as(sample_indices[rs:re])
            index_mask[q_rows[keep], sample_indices[rs:re][keep]] = 0

            # causal mask rows for this chunk: -inf where col > clen + row
            cols = torch.arange(total_len, device=scores.device).unsqueeze(0)
            rows = torch.arange(rs, re, device=scores.device).unsqueeze(1)
            mask_chunk = torch.where(cols > clen + rows, float("-inf"), 0.0).to(test_dtype)

            scores = scores + mask_chunk.unsqueeze(0).unsqueeze(1).permute(0, 2, 1, 3)
            scores = scores + index_mask.unsqueeze(0).unsqueeze(2)

            scores = torch.softmax(scores, dim=-1)
            o_absorb = torch.einsum("bsht,btc->bshc", scores, keys_slice)
            x = torch.einsum("bshc,hdc->bshd", o_absorb, wkvb[:, -v_head_dim:])
            outputs_with_topk.append(x.squeeze(0))
        global_offset += qlen

    output_standard_with_topk = torch.cat(outputs_with_topk, dim=0)

    # ----- xlite sparse path: mla_v2 with topkIndices (paged KV cache,
    # -inf mask applied inside the kernel's softmax) -----
    output_xlite_with_topk_v2 = torch.zeros(total_query_len, n_heads, v_head_dim, dtype=test_dtype)
    torch.npu.synchronize()
    mla_v2(
        runtime,
        qWithQr_xlite,
        qr_xlite,
        k_cache_xlite,
        pe_cache_xlite,
        wukT_xlite,
        wuv_xlite,
        output_xlite_with_topk_v2,
        query_start_loc,
        query_lens,
        cached_lens,
        block_tables,
        n_heads,
        rope_head_dim,
        nope_head_dim,
        v_head_dim,
        kv_lora_rank,
        BLOCK_SIZE,
        batch,
        scale,
        topk_indices_tensor,
        top_k=topk,
        nz=weight_nz,
        enable_flash_attention=enable_flash,
        tile_size_of_cached_kv=tile_size,
    )
    torch.testing.assert_close(
        output_xlite_with_topk_v2,
        output_standard_with_topk,
        atol=1e-5,
        rtol=5e-02,
        msg=f"mla_v2 with topkIndices: {label}",
    )

    # ----- xlite dense mode: gather the same topk_indices into a contiguous per-
    # query-token dense cache; decode and small prefill only (each token owns its
    # dense row and its topk_indices row, generated above with the causal offset). -----
    max_qlen = max(query_len_list)
    if max_qlen > MAX_DENSE_QUERY_LEN:
        # dense mode requires max query_len <= MAX_DENSE_QUERY_LEN; the sparse
        # topkIndices path above still covers this case.
        return

    output_xlite_dense = torch.zeros(total_query_len, n_heads, v_head_dim, dtype=test_dtype)
    torch.npu.synchronize()
    mla_v2(
        runtime,
        qWithQr_xlite,
        qr_xlite,
        k_cache_xlite,
        pe_cache_xlite,
        wukT_xlite,
        wuv_xlite,
        output_xlite_dense,
        query_start_loc,
        query_lens,
        cached_lens,
        block_tables,
        n_heads,
        rope_head_dim,
        nope_head_dim,
        v_head_dim,
        kv_lora_rank,
        BLOCK_SIZE,
        batch,
        scale,
        topk_indices_tensor,
        top_k=topk,
        nz=weight_nz,
        enable_flash_attention=enable_flash,
        tile_size_of_cached_kv=tile_size,
        dense=True,
    )
    torch.testing.assert_close(
        output_xlite_dense,
        output_standard_with_topk,
        atol=1e-5,
        rtol=5e-02,
        msg=f"mla_v2 dense: {label}",
    )


@pytest.mark.parametrize(
    "name,n_heads,rope_head_dim,nope_head_dim,v_head_dim,kv_lora_rank,test_dtype,work_cfg,topk",
    list(mla_cases()),
)
def test_mla(
    runtime_large, name, n_heads, rope_head_dim, nope_head_dim, v_head_dim, kv_lora_rank, test_dtype, work_cfg, topk
):
    check_mla(
        runtime_large,
        name,
        n_heads,
        rope_head_dim,
        nope_head_dim,
        v_head_dim,
        kv_lora_rank,
        test_dtype,
        work_cfg,
        topk,
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
