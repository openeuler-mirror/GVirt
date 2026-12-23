#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""cxa kernel test (unified).

Each (model, work) case runs the `cxa` interface against the reference
implementation `sparse_attn` in tests/models/deepseek_v4_kernel.py.

CXA (C4A and C128A) fuses a sliding-window (SWA) segment and a
compressed sparse segment into one softmax. The reference `sparse_attn` models
the same thing as a single gather+softmax over a concatenated
``[window_size + compressed_kv_len]`` KV matrix:

    kv          : [b, window_size + compressed_kv_len, d]   (SWA | compress)
    topk_idxs   : [b, s, topk] int32   (-1 = masked-out position)
    attn_sink   : [h] fp32, learnable sink bias folded into softmax denominator
    o           : [b, s, h, d] bf16

The xlite `cxa` op splits that KV matrix across two paged caches
(`swa_k_cache` + `compress_k_cache`), each with its own block table, and feeds
the per-query top-k indices (``-1`` masked) into `topk_indices`.

Equivalence is established by making **both sides read the same token data**:
the SWA tokens laid out in `swa_k_cache` (expanded via `swa_block_tables`)
equal the leading `window_size` columns of `sparse_attn`'s `kv`, and the
compressed tokens in `compress_k_cache` (expanded via
`compress_block_tables`) equal the trailing columns. That way the kernel's
internal layout / wrap-around convention for the SWA cache does not matter --
both sides attend over the same per-query KV, so outputs are directly
comparable.

Collected by pytest; also directly executable:
``python tests/kernels/test_cxa.py``.
"""

import sys
import zlib

import numpy as np
import pytest
import torch
import torch_npu  # noqa: F401

from tests.models.deepseek_v4_kernel import sparse_attn
from tests.models.weight_utils import npu_soc_name
from xlite._C import cxa

XLITE_COVERAGE_KERNEL_PREFIXES = ("cxa_", "flash_cxa_", "gather_sparse_kv_cache_")

# kernel_param.h MAX_SOFTMAX_PINGPONG_LEN: RunAivSoftmaxPingPong's row bound —
# 10496 on the 192KB C220 UB / 14592 on the 248KB C310 one (issue #47).
MAX_SOFTMAX_PINGPONG_LEN = 14592 if (npu_soc_name() or "").startswith("Ascend950") else 10496

# flash path: tiles the KV-len dimension; rows exceeding MAX_SOFTMAX_PINGPONG_LEN run
# via flash instead of being skipped.
enable_flash = True
tile_size = 8192

# per-cache block sizes (the cxa op takes them separately)
swa_block_size = 64
compress_block_size = 128

# dense (gather) path mirrors the model's gate (csrc/model.cpp: ForwardAttnCXA):
# decode (query_len == 1) or small prefill (query_len <= MAX_DENSE_QUERY_LEN), AND the
# numCandidates guard (max(clen + qlen) // compress_ratio <= index_topk) — identity gather.
MAX_DENSE_QUERY_LEN = 6

# model configurations:
#   name, n_heads, head_dim, window_size, compress_ratio, index_topk, dtype
MODELS = [
    ("base-swa", 1, 512, 128, 0, 0, torch.bfloat16),
    ("swa", 16, 512, 128, 0, 0, torch.bfloat16),
    ("c128a", 16, 512, 128, 128, 0, torch.bfloat16),
    ("c4a-ntok", 16, 512, 128, 4, 0, torch.bfloat16),
    ("c4a-topk", 16, 512, 128, 4, 512, torch.bfloat16),
]

# work configurations: batch, cached_lens, query_lens
WORK = [
    (1, [0], [1]),
    (1, [0], [30]),
    (1, [0], [77]),
    (1, [0], [128]),
    (1, [0], [129]),
    (1, [0], [256]),
    (1, [0], [1600]),
    (8, [0] * 8, [789, 65, 13, 6545, 24, 190, 2432, 124]),
    (2, [4000] * 2, [1] * 2),
    (2, [6000] * 2, [1] * 2),
    (2, [131071] * 2, [1] * 2),
    (5, [8, 13, 65, 11, 5], [1] * 5),
    (1, [8192], [1024]),
    (1, [128], [128]),
    (1, [129], [129]),
    (1, [143], [1]),
    # long prefill: compressTotalLen > tile_size -> multi-tile merge path (kvNum >= 2).
    (1, [131071], [257]),
    (1, [32768], [256]),
    # small-prefill (MTP) dense cases: per-query-token dense gather. Mixed cached
    # lengths; (1, [2045], [6]) sits at the guard boundary (2045+6=2051 -> 512 == topk).
    (1, [0], [6]),
    (1, [1024], [6]),
    (1, [2045], [6]),
    (2, [512, 2045], [6, 4]),
    (3, [100, 1024, 2045], [6, 5, 4]),
]


def work_id(work):
    batch, cached_lens, query_lens = work
    return f"b{batch}-cl{'-'.join(map(str, cached_lens))}-ql{'-'.join(map(str, query_lens))}"


def pitched_cache_view(cache):
    """Dim-0 pitched copy: same logical rows, one guard row of padding per block."""
    blocks, block, dim = cache.shape
    pitch = (block + 1) * dim
    view = torch.zeros(blocks * pitch, dtype=cache.dtype).as_strided((blocks, block, dim), (pitch, dim, 1))
    view.copy_(cache)
    return view


def build_swa_topk(window_size, total_len, q_len):
    """Window-segment top-k indices for one sample.

    Mirrors get_window_topk_idxs(start_pos=total_len-q_len) semantics: for a
    query at row r (0..q_len-1), the absolute position is (total_len - q_len +
    r). The visible window is [max(0, pos - window_size + 1), pos]. Positions
    that have not been generated yet (beyond total_len) are masked with -1.

    Returns: (q_len, window_size) int32, indices into the SWA segment
    [0, window_size) of the concatenated KV.
    """
    base_pos = total_len - q_len  # absolute position of query row 0
    rows = torch.arange(q_len).unsqueeze(1)  # (q_len, 1)
    pos = base_pos + rows  # (q_len, 1) abs pos
    win_start = (pos - window_size + 1).clamp(min=0)  # (q_len, 1)
    # columns: offsets 0..window_size-1 relative to win_start
    cols = torch.arange(window_size).unsqueeze(0)  # (1, window_size)
    abs_idx = win_start + cols  # (q_len, window_size)
    invalid = (abs_idx >= total_len) | (abs_idx < 0) | (abs_idx > pos)
    abs_idx = abs_idx.clamp(min=0)
    return torch.where(invalid, torch.full_like(abs_idx, -1), abs_idx).to(torch.int32)


def build_compress_topk(compress_ratio, compressed_kv_len, total_len, q_len, window_size):
    """Compress-segment top-k indices for one sample.

    Mirrors get_compress_topk_idxs(start_pos=total_len-q_len) semantics: a
    query at row r can attend to compressed tokens with global index <
    (abs_pos + 1) // compress_ratio, where abs_pos = total_len - q_len + r.
    Indices are offset by total_len so they land in the compress segment of
    the concatenated KV ([SWA(total_len rows) | compress]) that sparse_attn
    gathers from. (deepseek_v4 uses offset = kv.size(1) == seqlen on prefill.)

    The returned count is min(index_topk, compressed_kv_len); padding to
    index_topk (with -1) happens at the caller.
    """
    base_pos = total_len - q_len
    rows = torch.arange(q_len).unsqueeze(1)  # (q_len, 1)
    abs_pos = base_pos + rows  # (q_len, 1)
    # number of compressed tokens visible to row r (causal)
    n_visible = (abs_pos + 1) // compress_ratio  # (q_len, 1)
    n_visible = n_visible.clamp(min=0)
    max_k = compressed_kv_len
    # build a (q_len, max_k) matrix of compressed-token indices
    cols = torch.arange(max_k).unsqueeze(0)  # (1, max_k)
    comp_idx = cols  # global compressed idx
    invalid = cols >= n_visible  # (q_len, max_k)
    comp_idx = comp_idx.clamp(min=0)
    # offset into the concatenated KV: compress segment starts at total_len
    comp_idx = comp_idx + total_len
    return torch.where(invalid, torch.full_like(comp_idx, -1), comp_idx).to(torch.int32)


@pytest.mark.parametrize("work", WORK, ids=work_id)
@pytest.mark.parametrize("model", MODELS, ids=lambda m: m[0])
def test_cxa(runtime_large, request, model, work):
    # The reference picks a random compress-token subset for sparse top-k rows;
    # seed numpy as well as torch (reproducible_rng) so failures replay exactly.
    np.random.seed(zlib.crc32(request.node.nodeid.encode()))
    name, n_heads, head_dim, window_size, compress_ratio, index_topk, test_dtype = model
    batch, cached_lens_list, query_len_list = work
    scale = head_dim**-0.5
    total_lens = [cl + ql for cl, ql in zip(cached_lens_list, query_len_list)]
    max_total_len = max(total_lens)

    skip_nonflash_topk = False
    if index_topk > 0 and compress_ratio > 0:
        swa_seg_width = 0 if window_size == 0 else window_size + 128 + 16
        max_row = max(swa_seg_width + -(-(tl // compress_ratio) // 256) * 256 for tl in total_lens)
        max_row = max(max_row, index_topk + swa_seg_width)
        if max_row > MAX_SOFTMAX_PINGPONG_LEN:
            # enable_flash is on, so rows wider than the non-flash PingPong UB
            # budget run via flash instead of being dropped.
            skip_nonflash_topk = True

    # compressed KV length per sample (== total_len // compress_ratio).
    if compress_ratio > 0:
        compressed_kv_lens = [tl // compress_ratio for tl in total_lens]
        kv_size = max_total_len // compress_ratio
    else:
        compressed_kv_lens = [0] * batch
        kv_size = 0
    total_query_len = sum(query_len_list)

    swa_num_blocks_per_sample = (max_total_len + swa_block_size - 1) // swa_block_size
    swa_max_num_blocks = swa_num_blocks_per_sample
    compress_num_blocks_per_sample = (kv_size + compress_block_size - 1) // compress_block_size if kv_size > 0 else 0
    compress_max_num_blocks = compress_num_blocks_per_sample

    # ---- reference: build sparse_attn inputs per sample ----
    q_standard = torch.randn(total_query_len, n_heads, head_dim, dtype=test_dtype)
    # attn_sink: [n_heads] fp32. Scaled up for compress models to expose the per-tile
    # sink-fold bug; small for pure-SWA (never hits multi-tile merge).
    sink_scale = 2.0 if compress_ratio > 0 else 0.1
    attn_sink = torch.randn(n_heads, dtype=torch.float32) * sink_scale

    # per-sample KV: [b, window_size + compressed_kv_len_b, head_dim]
    kv_list = []
    for i in range(batch):
        n_compress = compressed_kv_lens[i]
        swa_full = torch.randn(total_lens[i], head_dim, dtype=test_dtype)
        if n_compress > 0:
            comp_part = torch.randn(n_compress, head_dim, dtype=test_dtype)
            kv_i = torch.cat([swa_full, comp_part], dim=0)
        else:
            kv_i = swa_full
        kv_list.append(kv_i)

    # ---- topk indices per sample (two segments) ----
    topk_indices_list = []
    for i in range(batch):
        tl = total_lens[i]
        ql = query_len_list[i]
        swa_topk = build_swa_topk(window_size, tl, ql)  # (ql, window_size)
        if compress_ratio > 0 and kv_size > 0:
            n_comp = compressed_kv_lens[i]
            # rows with > index_topk visible compress tokens pick a random subset
            # (shared by ref and kernel) so gather/scatter spans the segment.
            if index_topk > 0:
                base_pos = tl - ql
                n_visible_np = (np.arange(ql) + base_pos + 1) // compress_ratio
                n_visible_np = np.clip(n_visible_np, 0, n_comp)
                calc_len_np = base_pos + np.arange(ql) + 1  # causal kv len per row
                sel_np = np.full((ql, index_topk), -1, dtype=np.int64)
                for r in range(ql):
                    nv = int(n_visible_np[r])
                    if nv > index_topk and int(calc_len_np[r]) > index_topk:
                        chosen = np.sort(np.random.choice(nv, index_topk, replace=False))
                    else:
                        chosen = np.arange(min(nv, index_topk))
                    sel_np[r, : len(chosen)] = chosen
                # offset into the concatenated KV [SWA(total_len) | compress]
                sel_np[sel_np >= 0] += tl
                comp_topk = torch.from_numpy(sel_np).to(dtype=torch.int32, device=swa_topk.device)
            else:
                comp_topk = build_compress_topk(compress_ratio, n_comp, tl, ql, window_size)
            sample_topk = torch.cat([swa_topk, comp_topk], dim=1)
        else:
            # no compress segment; pad compress part with -1 so total width matches
            comp_pad = torch.full((ql, index_topk), -1, dtype=torch.int32)
            sample_topk = torch.cat([swa_topk, comp_pad], dim=1)
        topk_indices_list.append(sample_topk)

    # ---- run reference sparse_attn per sample ----
    ref_outputs = []
    q_offset = 0
    for i in range(batch):
        ql = query_len_list[i]
        q_chunk = q_standard[q_offset : q_offset + ql].unsqueeze(0)  # (1, ql, h, d)
        q_offset += ql
        # sparse_attn expects [b, s, h, d]; kv [b, n, d]; topk [b, s, topk]
        o = sparse_attn(
            q_chunk.float(),
            kv_list[i].unsqueeze(0).float(),
            attn_sink,
            topk_indices_list[i].unsqueeze(0),
            scale,
        ).to(test_dtype)
        ref_outputs.append(o.squeeze(0))  # (ql, h, d)
    output_standard = torch.cat(ref_outputs, dim=0)  # (total_query_len, h, d)

    # ---- xlite side: build paged caches reading the SAME token data ----
    # SWA paged cache
    swa_cache_block_num = swa_max_num_blocks * batch
    swa_k_cache = torch.zeros(swa_cache_block_num, swa_block_size, head_dim, dtype=test_dtype)
    # compress paged cache
    if kv_size > 0:
        compress_cache_block_num = compress_max_num_blocks * batch
        compress_k_cache = torch.zeros(compress_cache_block_num, compress_block_size, head_dim, dtype=test_dtype)
    else:
        compress_k_cache = torch.zeros(1, compress_block_size, head_dim, dtype=test_dtype)  # dummy, unused

    swa_abs_blocks = (max_total_len + swa_block_size - 1) // swa_block_size
    batch_indices_swa = torch.arange(batch, dtype=torch.int32).reshape(-1, 1)
    abs_indices_swa = torch.arange(swa_abs_blocks, dtype=torch.int32).reshape(1, -1)
    swa_block_tables = batch_indices_swa * swa_max_num_blocks + abs_indices_swa

    if kv_size > 0:
        batch_indices_comp = torch.arange(batch, dtype=torch.int32).reshape(-1, 1)
        block_indices_comp = torch.arange(compress_max_num_blocks, dtype=torch.int32)
        compress_block_tables = batch_indices_comp * compress_max_num_blocks + block_indices_comp
    else:
        compress_block_tables = torch.zeros(1, batch, dtype=torch.int32)

    for i in range(batch):
        tl = total_lens[i]
        swa_full = kv_list[i][:tl]  # absolute positions [0, tl)
        sample_block_start = i * swa_max_num_blocks
        nb = (tl + swa_block_size - 1) // swa_block_size
        swa_k_cache[sample_block_start : sample_block_start + nb].reshape(-1, head_dim)[:tl].copy_(swa_full)

    for i in range(batch):
        n_compress = compressed_kv_lens[i]
        if n_compress == 0:
            continue
        tl = total_lens[i]
        comp_content = kv_list[i][tl : tl + n_compress]
        sample_block_start = i * compress_max_num_blocks
        nb = (n_compress + compress_block_size - 1) // compress_block_size
        compress_k_cache[sample_block_start : sample_block_start + nb].reshape(-1, head_dim)[:n_compress].copy_(
            comp_content
        )

    # The SWA cache is paged in every mode; the compress cache is paged for
    # sparse/flash and the gathered contiguous tensor for dense.
    swa_k_cache = pitched_cache_view(swa_k_cache)
    compress_k_cache_paged = pitched_cache_view(compress_k_cache)

    # ---- query/cached length tensors ----
    query_lens = torch.tensor(query_len_list, dtype=torch.int32).flatten()
    cached_lens = torch.tensor(cached_lens_list, dtype=torch.int32).flatten()
    query_lens_np = np.array(query_len_list)
    query_start_loc_np = np.cumsum(query_lens_np) - query_lens_np
    query_start_loc = torch.tensor(query_start_loc_np.tolist(), dtype=torch.int32).flatten()

    # ---- build topk_indices tensor for the op ----
    op_topk_width = index_topk
    op_topk_list = []
    if op_topk_width == 0:
        # full-causal path never reads topk_indices; empty placeholder
        topk_indices_op = torch.zeros(total_query_len, 0, dtype=torch.int32)
    for i in range(batch):
        ql = query_len_list[i]
        tl = total_lens[i]
        # Convert coordinates for the op: the reference's compress indices are absolute
        # (total_len + comp_idx) into [SWA | compress]; the op expects compress-relative
        # coordinates (kernel places token j at column swaSegWidth + j). -1 stays -1.
        comp_part = topk_indices_list[i][:, window_size:]  # (ql, comp_topk_len)
        mask_neg = comp_part < 0
        comp_part = comp_part - tl
        comp_part = torch.where(mask_neg, torch.full_like(comp_part, -1), comp_part)
        if comp_part.shape[1] < op_topk_width:
            pad = torch.full((ql, op_topk_width - comp_part.shape[1]), -1, dtype=torch.int32)
            comp_part = torch.cat([comp_part, pad], dim=1)
        op_topk_list.append(comp_part)
    if op_topk_width > 0:
        topk_indices_op = torch.cat(op_topk_list, dim=0).to(torch.int32)  # (total_q, index_topk)
        assert topk_indices_op.shape[1] == op_topk_width

    case_desc = (
        f"cxa {name} ({n_heads} heads, {head_dim} head_dim, {test_dtype}) "
        f"work ({batch} batch, cached_lens={cached_lens_list}, "
        f"query_lens={query_len_list}, window={window_size}, ratio={compress_ratio}, "
        f"kv_size={kv_size}, index_topk={index_topk})"
    )

    # ---- non-flash (single-pass) sparse path ----
    if not skip_nonflash_topk:
        output_xlite = torch.zeros(total_query_len, n_heads, head_dim, dtype=test_dtype)
        torch.npu.synchronize()
        cxa(
            runtime_large,
            q_standard,
            swa_k_cache,
            compress_k_cache_paged,
            swa_block_tables,
            compress_block_tables,
            swa_block_size,
            compress_block_size,
            attn_sink,
            output_xlite,
            batch,
            query_start_loc,
            query_lens,
            cached_lens,
            n_heads,
            head_dim,
            scale,
            window_size,
            compress_ratio,
            index_topk,
            topk_indices_op,
        )
        torch.npu.synchronize()
        # The kernel rounds QK scores and softmax probabilities to bf16 in the scores
        # workspace and emits bf16 outputs, while the reference computes in fp32 end to
        # end; the output carries a few bf16 ULP of rounding noise (max |diff| ~1.6e-2
        # = 1 bf16 ULP at [2, 4), ~2-3% of elements at small |ref|). Same tolerance
        # rationale as attention_native_tail.
        torch.testing.assert_close(output_xlite, output_standard, atol=2e-2, rtol=5e-2, msg=f"{case_desc} sparse")

    # ---- flash (online-softmax, KV-len tiled) sparse path ----
    if enable_flash:
        output_xlite_flash = torch.zeros(total_query_len, n_heads, head_dim, dtype=test_dtype)
        torch.npu.synchronize()
        cxa(
            runtime_large,
            q_standard,
            swa_k_cache,
            compress_k_cache_paged,
            swa_block_tables,
            compress_block_tables,
            swa_block_size,
            compress_block_size,
            attn_sink,
            output_xlite_flash,
            batch,
            query_start_loc,
            query_lens,
            cached_lens,
            n_heads,
            head_dim,
            scale,
            window_size,
            compress_ratio,
            index_topk,
            topk_indices_op,
            enable_flash_attention=True,
            tile_size_of_cached_kv=tile_size,
        )
        torch.npu.synchronize()
        # Same bf16-attention tolerance as the non-flash path.
        torch.testing.assert_close(
            output_xlite_flash, output_standard, atol=2e-2, rtol=5e-2, msg=f"{case_desc} [flash, tile={tile_size}]"
        )

    # ----- xlite dense mode: gather the per-query-token compress selection into a contiguous
    # dense cache ([q*index_topk, (q+1)*index_topk) per token); no block table or top-k masking
    # inside the kernel, SWA stays paged; the reference reuses topk_indices verbatim (identity).
    if compress_ratio == 0 or index_topk == 0:
        return
    max_total = max(cl + ql for cl, ql in zip(cached_lens_list, query_len_list))
    guard_ok = max_total // compress_ratio <= index_topk
    ql_ok = max(query_len_list) <= MAX_DENSE_QUERY_LEN
    if not (guard_ok and ql_ok):
        return  # dense gate: ql > MAX_DENSE_QUERY_LEN or numCandidates > index_topk

    # Dense rows are identity gathers, so output_standard is also the dense reference.
    output_xlite_dense = torch.zeros(total_query_len, n_heads, head_dim, dtype=test_dtype)
    torch.npu.synchronize()
    cxa(
        runtime_large,
        q_standard,
        swa_k_cache,
        compress_k_cache,
        swa_block_tables,
        compress_block_tables,
        swa_block_size,
        compress_block_size,
        attn_sink,
        output_xlite_dense,
        batch,
        query_start_loc,
        query_lens,
        cached_lens,
        n_heads,
        head_dim,
        scale,
        window_size,
        compress_ratio,
        index_topk,
        topk_indices_op,
        dense=True,
    )
    torch.npu.synchronize()
    torch.testing.assert_close(output_xlite_dense, output_standard, atol=2e-2, rtol=5e-2, msg=f"{case_desc} dense")


# ---- long-softmax sink row capacity (issue #36) ----
# RunAivSoftmaxLong's 192KB UB fits 127 compute sub-blocks, but the sink slot leaves
# no room at 127, so the sink path caps at 126 sub-blocks (126 x 16256 = 2048256,
# host-guarded in XliteOpCXA via runtime SoftmaxLongSinkMaxN); every arch also caps
# sub-blocks at 128 (one
# maxFlag[] slot each), so C310 (248KB UB) clamps to 128 / n <= 2080768. c4a-ntok is
# the only family reaching this path with a sink; the no-sink 127 bound is covered
# by test_softmax.py's 2064512 long case.
_, SINK_HEADS, SINK_DIM, SINK_WINDOW, SINK_RATIO, _, SINK_DTYPE = next(m for m in MODELS if m[0] == "c4a-ntok")
SINK_SCALE = SINK_DIM**-0.5
# swaSegWidth = windowSize + XLITE_MAX_M0 + K_BLOCK_SIZE_2B (cxa.h Init).
SINK_SWA_SEG_WIDTH = SINK_WINDOW + 128 + 16
# Sink row bound (kernel_param.h SoftmaxLongSinkMaxN): 126 sub-blocks on C220 (the
# test hardware); C310 clamps to 128 sub-blocks / 2080768 via the maxFlag capacity.
SINK_MAX_N = 2048256


def run_sink_capacity_case(runtime, total_len, query_len, attn_sink=None, ref_sink=None, **cxa_kwargs):
    """Run one c4a-ntok (index_topk=0, sink) case; return (output, reference).

    attn_sink overrides the kernel-side sink (contract tests inject broken
    sinks); ref_sink overrides the reference-side sink (the no-sink contract
    test passes -inf, whose sink term is exactly zero). cxa_kwargs forward to
    the cxa op (the flash entry adds enable_flash_attention / tile size).
    """
    n_compress = total_len // SINK_RATIO

    q = torch.randn(query_len, SINK_HEADS, SINK_DIM, dtype=SINK_DTYPE)
    if attn_sink is None:
        # scaled up like the compress models above to expose sink-fold bugs
        attn_sink = torch.randn(SINK_HEADS, dtype=torch.float32) * 2.0
    if ref_sink is None:
        ref_sink = attn_sink

    # Reference: sparse_attn over the concatenated [SWA | compress] KV.
    swa_full = torch.randn(total_len, SINK_DIM, dtype=SINK_DTYPE)
    comp_part = torch.randn(n_compress, SINK_DIM, dtype=SINK_DTYPE)
    kv = torch.cat([swa_full, comp_part], dim=0)
    topk = torch.cat(
        [
            build_swa_topk(SINK_WINDOW, total_len, query_len),
            build_compress_topk(SINK_RATIO, n_compress, total_len, query_len, SINK_WINDOW),
        ],
        dim=1,
    )
    reference = (
        sparse_attn(q.unsqueeze(0).float(), kv.unsqueeze(0).float(), ref_sink, topk.unsqueeze(0), SINK_SCALE)
        .to(SINK_DTYPE)
        .squeeze(0)
    )

    # xlite side: paged caches reading the same token data.
    swa_blocks = (total_len + swa_block_size - 1) // swa_block_size
    compress_blocks = (n_compress + compress_block_size - 1) // compress_block_size
    swa_k_cache = torch.zeros(swa_blocks, swa_block_size, SINK_DIM, dtype=SINK_DTYPE)
    compress_k_cache = torch.zeros(compress_blocks, compress_block_size, SINK_DIM, dtype=SINK_DTYPE)
    swa_k_cache.reshape(-1, SINK_DIM)[:total_len].copy_(swa_full)
    compress_k_cache.reshape(-1, SINK_DIM)[:n_compress].copy_(comp_part)
    swa_k_cache = pitched_cache_view(swa_k_cache)
    compress_k_cache = pitched_cache_view(compress_k_cache)
    swa_block_tables = torch.arange(swa_blocks, dtype=torch.int32).unsqueeze(0)
    compress_block_tables = torch.arange(compress_blocks, dtype=torch.int32).unsqueeze(0)

    query_start_loc = torch.zeros(1, dtype=torch.int32)
    query_lens = torch.tensor([query_len], dtype=torch.int32)
    cached_lens = torch.tensor([total_len - query_len], dtype=torch.int32)
    topk_indices = torch.zeros(query_len, 0, dtype=torch.int32)
    output = torch.zeros(query_len, SINK_HEADS, SINK_DIM, dtype=SINK_DTYPE)

    torch.npu.synchronize()
    cxa(
        runtime,
        q,
        swa_k_cache,
        compress_k_cache,
        swa_block_tables,
        compress_block_tables,
        swa_block_size,
        compress_block_size,
        attn_sink,
        output,
        1,
        query_start_loc,
        query_lens,
        cached_lens,
        SINK_HEADS,
        SINK_DIM,
        SINK_SCALE,
        SINK_WINDOW,
        SINK_RATIO,
        0,
        topk_indices,
        **cxa_kwargs,
    )
    torch.npu.synchronize()
    return output, reference


# Within-bound sink rows: subBlockNum 1 (total_len 4096) and 3 (160000, incl. the
# multi-sub-block sink fold). Row width = swaSegWidth + round_up(total_len /
# compress_ratio, 256) — the quantity the host guard bounds.
@pytest.mark.parametrize("total_len,sub_block_num", [(4096, 1), (160000, 3)], ids=["subBlockNum1", "subBlockNum3"])
def test_cxa_sink_capacity_within_bound(runtime_large, total_len, sub_block_num):
    n_compress = total_len // SINK_RATIO
    row_width = SINK_SWA_SEG_WIDTH + -(-n_compress // 256) * 256
    assert row_width <= SINK_MAX_N, (
        f"cxa sink-capacity (total_len={total_len}, subBlockNum={sub_block_num}) misconfigured: "
        f"row width {row_width} > SoftmaxLongSinkMaxN"
    )
    output, reference = run_sink_capacity_case(runtime_large, total_len, query_len=1)
    torch.testing.assert_close(output, reference, atol=2e-2, rtol=5e-2)


def test_cxa_sink_capacity_over_bound(runtime_large):
    # Over-bound sink row: total_len 8322048 gives row width 2080784, the smallest
    # 256-aligned width exceeding the sink row bound on both arches. The host
    # guard fires after the scores workspace alloc (aicNum*256 rows x row width) but
    # before any launch, so dummy one-block caches suffice; at full core count that
    # workspace busts the 3000MB tensor pool (a pool error would preempt the guard),
    # so shrink cores to aicNum=1 (one ~1GB slab) for this call, then restore.
    total_len = 4 * 2080512
    q = torch.randn(1, SINK_HEADS, SINK_DIM, dtype=SINK_DTYPE)
    attn_sink = torch.randn(SINK_HEADS, dtype=torch.float32)
    swa_k_cache = torch.zeros(1, swa_block_size, SINK_DIM, dtype=SINK_DTYPE)
    compress_k_cache = torch.zeros(1, compress_block_size, SINK_DIM, dtype=SINK_DTYPE)
    swa_block_tables = torch.zeros(1, 1, dtype=torch.int32)
    compress_block_tables = torch.zeros(1, 1, dtype=torch.int32)
    query_start_loc = torch.zeros(1, dtype=torch.int32)
    query_lens = torch.tensor([1], dtype=torch.int32)
    cached_lens = torch.tensor([total_len - 1], dtype=torch.int32)
    topk_indices = torch.zeros(1, 0, dtype=torch.int32)
    output = torch.zeros(1, SINK_HEADS, SINK_DIM, dtype=SINK_DTYPE)

    cube_core_num = torch.npu.get_device_properties(0).cube_core_num
    assert cube_core_num > 0, "cube_core_num must be queryable to shrink the runtime core count"
    runtime_large.update_core_num(1 / cube_core_num)
    try:
        with pytest.raises(RuntimeError, match="SoftmaxLongSinkMaxN"):
            cxa(
                runtime_large,
                q,
                swa_k_cache,
                compress_k_cache,
                swa_block_tables,
                compress_block_tables,
                swa_block_size,
                compress_block_size,
                attn_sink,
                output,
                1,
                query_start_loc,
                query_lens,
                cached_lens,
                SINK_HEADS,
                SINK_DIM,
                SINK_SCALE,
                SINK_WINDOW,
                SINK_RATIO,
                0,
                topk_indices,
            )
            torch.npu.synchronize()
    finally:
        runtime_large.update_core_num(1.0)

    # Stream health after the rejected call: a within-bound cxa on the same
    # runtime (and stream) still runs and matches its reference.
    output, reference = run_sink_capacity_case(runtime_large, 4096, query_len=1)
    torch.testing.assert_close(output, reference, atol=2e-2, rtol=5e-2)


# ---- attn_sink numel contract (issue #52) ----
# The softmax kernels read attnSink.GetValue(headIdx) for headIdx in [0, nHeads):
# an under-length sink reads past its allocation into the softmax denominator
# (silent numeric pollution). NormalizeAttnSink (csrc/op.cpp) normalizes an empty
# sink to the no-sink path and rejects 0 < numel < nHeads at both sink-carrying
# entries (non-flash and flash; dense shares XliteOpCXA). torch 2.10 gives
# zero-numel tensors data_ptr == 0, so the empty-sink branch is unreachable from
# torch; the numel == 0 case pins the observable contract (no error, no-sink).
SINK_CONTRACT_ENTRIES = [
    pytest.param({}, id="non-flash"),
    pytest.param({"enable_flash_attention": True, "tile_size_of_cached_kv": 8192}, id="flash"),
]


# Under-length sink (numel=1 < n_heads=16, data_ptr non-null): rejected before the
# launch with the expected/actual numel in the message; stream stays usable.
@pytest.mark.parametrize("cxa_kwargs", SINK_CONTRACT_ENTRIES)
def test_cxa_sink_numel_under_length(runtime_large, cxa_kwargs):
    under_sink = torch.randn(1, dtype=torch.float32)
    assert under_sink.data_ptr() != 0, "under-length sink must carry a non-null data_ptr"
    with pytest.raises(RuntimeError, match=rf"attnSink numel \({under_sink.numel()}\) < nHeads \({SINK_HEADS}\)"):
        run_sink_capacity_case(runtime_large, 4096, query_len=1, attn_sink=under_sink, **cxa_kwargs)

    # Stream health after the contract guard: a valid sink case still matches.
    output, reference = run_sink_capacity_case(runtime_large, 4096, query_len=1)
    torch.testing.assert_close(output, reference, atol=2e-2, rtol=5e-2)


# Non-fp32 sink: the kernels read the GM pointer as `__gm__ float *`, so a
# bf16/fp16 buffer would be silently reinterpreted instead of rejected. Both
# sink-carrying entries must reject it on the host before the launch; the
# reference side still gets a valid fp32 sink so only the kernel-side dtype is
# under test. Stream stays usable afterwards.
@pytest.mark.parametrize("cxa_kwargs", SINK_CONTRACT_ENTRIES)
def test_cxa_sink_dtype_rejects_bf16(runtime_large, cxa_kwargs):
    bf16_sink = torch.randn(SINK_HEADS, dtype=torch.bfloat16)
    fp32_ref_sink = torch.randn(SINK_HEADS, dtype=torch.float32)
    with pytest.raises(RuntimeError, match=r"attnSink dtype \(BF16\) must be FP32"):
        run_sink_capacity_case(
            runtime_large, 4096, query_len=1, attn_sink=bf16_sink, ref_sink=fp32_ref_sink, **cxa_kwargs
        )

    # Stream health after the contract guard: a valid fp32 sink case still matches.
    output, reference = run_sink_capacity_case(runtime_large, 4096, query_len=1)
    torch.testing.assert_close(output, reference, atol=2e-2, rtol=5e-2)


# Empty sink (numel=0): treated as absent — output matches the no-sink reference
# (sink term exactly zero via a -inf sink).
@pytest.mark.parametrize("cxa_kwargs", SINK_CONTRACT_ENTRIES)
def test_cxa_sink_numel_empty(runtime_large, cxa_kwargs):
    empty_sink = torch.zeros(0, dtype=torch.float32)
    no_sink_ref_sink = torch.full((SINK_HEADS,), float("-inf"), dtype=torch.float32)
    output, reference = run_sink_capacity_case(
        runtime_large, 4096, query_len=1, attn_sink=empty_sink, ref_sink=no_sink_ref_sink, **cxa_kwargs
    )
    torch.testing.assert_close(output, reference, atol=2e-2, rtol=5e-2)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
