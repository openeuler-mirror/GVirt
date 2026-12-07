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

"""

import logging
import math
import os
import re

import numpy as np
import torch
import torch_npu  # noqa: F401

from tests.models.deepseek_v4_kernel import sparse_attn
from xlite._C import Runtime, cxa
from xlite._C import print as xlite_print

logging.getLogger().setLevel(logging.INFO)

rt = Runtime(0, size=3000)
torch.npu.set_device(0)
torch.npu.config.allow_internal_format = True
MAX_SOFTMAX_PINGPONG_LEN = 10496

# flash path: tiles the KV-len dimension, mirroring flash_mla_v2. Long rows that
# exceed MAX_SOFTMAX_PINGPONG_LEN run via flash instead of being skipped.
enable_flash = True
tile_size = 8192

# block sizes (per-cache, per the CXA 5-tuple; here we pick)
swa_block_size = 64
compress_block_size = 128

# dense (gather) path mirrors the model's gate (csrc/model.cpp: ForwardAttnCXA):
# decode (query_len == 1) or small prefill (query_len <= MAX_DENSE_QUERY_LEN), AND the
# numCandidates guard (max(clen + qlen) // compress_ratio <= index_topk) so every row is a
# dense row (identity gather;
MAX_DENSE_QUERY_LEN = 6

# model configurations:
#   name, n_heads, head_dim, window_size, compress_ratio, index_topk, dtype
models = [
    ("base-swa", 1, 512, 128, 0, 0, torch.bfloat16),
    ("swa", 16, 512, 128, 0, 0, torch.bfloat16),
    ("c128a", 16, 512, 128, 128, 0, torch.bfloat16),
    ("c4a-ntok", 16, 512, 128, 4, 0, torch.bfloat16),
    ("c4a-topk", 16, 512, 128, 4, 512, torch.bfloat16),
]

# work configurations: batch, cached_lens, query_lens
work = [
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
    # small-prefill (MTP) dense cases: query_len <= MAX_DENSE_QUERY_LEN with
    # numCandidates <= index_topk (max(clen + qlen) // compress_ratio <= index_topk),
    # exercising the per-query-token dense gather path. Mixed cached lengths within a
    # batch; (1, [2045], [6]) sits at the guard boundary (2045+6=2051 -> 512 == index_topk).
    (1, [0], [6]),
    (1, [1024], [6]),
    (1, [2045], [6]),
    (2, [512, 2045], [6, 4]),
    (3, [100, 1024, 2045], [6, 5, 4]),
]


def max_blocks(lengths, block_size):
    """Number of blocks needed to hold max(lengths) tokens."""
    max_len = max(lengths)
    return (max_len + block_size - 1) // block_size


def pitched_cache_view(cache):
    """Dim-0 pitched copy: same logical rows, one guard row of padding per block."""
    blocks, block, dim = cache.shape
    pitch = (block + 1) * dim
    view = torch.zeros(blocks * pitch, dtype=cache.dtype).as_strided((blocks, block, dim), (pitch, dim, 1))
    view.copy_(cache)
    return view


def build_swa_topk(window_size, total_len, q_len, device):
    """Window-segment top-k indices for one sample.

    Mirrors get_window_topk_idxs(start_pos=total_len-q_len) semantics: for a
    query at row r (0..q_len-1), the absolute position is (total_len - q_len +
    r). The visible window is [max(0, pos - window_size + 1), pos]. Positions
    that have not been generated yet (beyond total_len) are masked with -1.

    Returns: (q_len, window_size) int32, indices into the SWA segment
    [0, window_size) of the concatenated KV.
    """
    base_pos = total_len - q_len  # absolute position of query row 0
    rows = torch.arange(q_len, device=device).unsqueeze(1)  # (q_len, 1)
    pos = base_pos + rows  # (q_len, 1) abs pos
    # visible window start for each row
    win_start = (pos - window_size + 1).clamp(min=0)  # (q_len, 1)
    # columns: offsets 0..window_size-1 relative to win_start
    cols = torch.arange(window_size, device=device).unsqueeze(0)  # (1, window_size)
    abs_idx = win_start + cols  # (q_len, window_size)
    invalid = (abs_idx >= total_len) | (abs_idx < 0) | (abs_idx > pos)
    abs_idx = abs_idx.clamp(min=0)
    return torch.where(invalid, torch.full_like(abs_idx, -1), abs_idx).to(torch.int32)


def build_compress_topk(compress_ratio, compressed_kv_len, total_len, q_len, window_size, device):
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
    rows = torch.arange(q_len, device=device).unsqueeze(1)  # (q_len, 1)
    abs_pos = base_pos + rows  # (q_len, 1)
    # number of compressed tokens visible to row r (causal)
    n_visible = (abs_pos + 1) // compress_ratio  # (q_len, 1)
    n_visible = n_visible.clamp(min=0)
    max_k = compressed_kv_len
    # build a (q_len, max_k) matrix of compressed-token indices
    cols = torch.arange(max_k, device=device).unsqueeze(0)  # (1, max_k)
    comp_idx = cols  # global compressed idx
    invalid = cols >= n_visible  # (q_len, max_k)
    comp_idx = comp_idx.clamp(min=0)
    # offset into the concatenated KV: compress segment starts at total_len
    comp_idx = comp_idx + total_len
    return torch.where(invalid, torch.full_like(comp_idx, -1), comp_idx).to(torch.int32)


for name, n_heads, head_dim, window_size, compress_ratio, index_topk, test_dtype in models:
    scale = head_dim**-0.5
    for batch, cached_lens_list, query_len_list in work:
        total_lens = [cl + ql for cl, ql in zip(cached_lens_list, query_len_list)]
        max_total_len = max(total_lens)

        skip_nonflash_topk = False
        if index_topk > 0 and compress_ratio > 0:
            swa_seg_width = 0 if window_size == 0 else window_size + 128 + 16
            max_row = max(swa_seg_width + -(-(tl // compress_ratio) // 256) * 256 for tl in total_lens)
            max_row = max(max_row, index_topk + swa_seg_width)
            if max_row > MAX_SOFTMAX_PINGPONG_LEN:
                if not enable_flash:
                    logging.info(
                        "cxa %s SKIP work (batch %d, cached_lens=%s, query_lens=%s): "
                        "topk path row width %d exceeds PingPong UB budget "
                        "MAX_SOFTMAX_PINGPONG_LEN and flash is disabled",
                        name,
                        batch,
                        cached_lens_list,
                        query_len_list,
                        max_row,
                    )
                    continue
                skip_nonflash_topk = True
                logging.info(
                    "cxa %s non-flash topk path skipped (row width %d > "
                    "MAX_SOFTMAX_PINGPONG_LEN); flash path will run instead",
                    name,
                    max_row,
                )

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
        compress_num_blocks_per_sample = (
            (kv_size + compress_block_size - 1) // compress_block_size if kv_size > 0 else 0
        )
        compress_max_num_blocks = compress_num_blocks_per_sample

        torch.set_default_dtype(test_dtype)
        with torch.device("npu"):
            # ---- reference: build sparse_attn inputs per sample ----
            # q_standard: [total_query_len, n_heads, head_dim]
            q_standard = torch.randn(total_query_len, n_heads, head_dim)
            # attn_sink: [n_heads] fp32. Scaled up for compress models to expose the per-tile
            # sink-fold bug; small for pure-SWA (never hits multi-tile merge).
            sink_scale = 2.0 if compress_ratio > 0 else 0.1
            attn_sink = torch.randn(n_heads, dtype=torch.float32) * sink_scale

            # per-sample KV: [b, window_size + compressed_kv_len_b, head_dim]
            kv_list = []
            for i in range(batch):
                n_compress = compressed_kv_lens[i]
                swa_full = torch.randn(total_lens[i], head_dim)
                # compress segment: n_compress compressed tokens
                if n_compress > 0:
                    comp_part = torch.randn(n_compress, head_dim)
                    kv_i = torch.cat([swa_full, comp_part], dim=0)
                else:
                    kv_i = swa_full
                kv_list.append(kv_i)

            # ---- topk indices per sample (two segments) ----
            topk_indices_list = []
            for i in range(batch):
                tl = total_lens[i]
                ql = query_len_list[i]
                swa_topk = build_swa_topk(window_size, tl, ql, "npu")  # (ql, window_size)
                if compress_ratio > 0 and kv_size > 0:
                    # number of compress indices this sample contributes
                    n_comp = compressed_kv_lens[i]
                    # Sparse top-k path: rows with > index_topk visible compress tokens pick a
                    # random subset (shared by ref and kernel) so gather/scatter spans the segment.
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
                        comp_topk = torch.from_numpy(sel_np).to(torch.int32).to("npu")
                    else:
                        comp_topk = build_compress_topk(
                            compress_ratio, n_comp, tl, ql, window_size, "npu"
                        )  # (ql, n_comp)
                        comp_topk_len = n_comp  # full causal, no padding needed
                    sample_topk = torch.cat([swa_topk, comp_topk], dim=1)  # (ql, window_size + comp_topk_len)
                else:
                    # no compress segment; pad compress part with -1 so total width matches
                    comp_pad = torch.full((ql, index_topk), -1, dtype=torch.int32, device="npu")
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
            # SWA paged cache: swa_num_blocks_per_sample blocks, each swa_block_size.
            swa_cache_block_num = swa_max_num_blocks * batch
            swa_k_cache = torch.zeros(swa_cache_block_num, swa_block_size, head_dim)
            # compress paged cache
            if kv_size > 0:
                compress_cache_block_num = compress_max_num_blocks * batch
                compress_k_cache = torch.zeros(compress_cache_block_num, compress_block_size, head_dim)
            else:
                compress_k_cache = torch.zeros(1, compress_block_size, head_dim)  # dummy, unused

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
                # compress content is kv_list[i][total_len:total_len+n_compress]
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
                # Convert coordinates for the op: the reference's compress indices are
                # absolute (total_len + comp_idx) into [SWA(total_len) | compress], while
                # the op expects compress-relative coordinates (compressed token j ->
                # index j; the kernel places it at score column swaSegWidth + j, and the
                # dense-mode gather resolves it through compress_block_tables). -1 stays -1.
                comp_part = topk_indices_list[i][:, window_size:]  # (ql, comp_topk_len)
                mask_neg = comp_part < 0
                comp_part = comp_part - tl
                comp_part = torch.where(mask_neg, torch.full_like(comp_part, -1), comp_part)
                if comp_part.shape[1] < op_topk_width:
                    pad = torch.full((ql, op_topk_width - comp_part.shape[1]), -1, dtype=torch.int32, device="npu")
                    comp_part = torch.cat([comp_part, pad], dim=1)
                op_topk_list.append(comp_part)
            if op_topk_width > 0:
                topk_indices_op = torch.cat(op_topk_list, dim=0).to(torch.int32)  # (total_q, index_topk)
                assert topk_indices_op.shape[1] == op_topk_width

            # output buffer
            output_xlite = torch.zeros(total_query_len, n_heads, head_dim)

        # ----- run cxa kernel -----
        case_desc = (
            f"cxa {name} ({n_heads} heads, {head_dim} head_dim, {test_dtype}) "
            f"work ({batch} batch, cached_lens={cached_lens_list}, "
            f"query_lens={query_len_list}, window={window_size}, ratio={compress_ratio}, "
            f"kv_size={kv_size}, index_topk={index_topk})"
        )

        # ---- non-flash (single-pass) sparse path ----
        if not skip_nonflash_topk:
            try:
                torch.npu.synchronize()
                cxa(
                    rt,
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
            except Exception as e:
                logging.error(f"{case_desc} KERNEL FAILED: {e}")
                continue

            logging.info("%s executed!", case_desc)

            try:
                # The kernel rounds QK scores and softmax probabilities to bf16 in
                # the scores workspace and emits bf16 outputs, while the reference
                # computes in fp32 end to end; the output therefore carries a few
                # bf16 ULP of rounding noise (observed max |diff| ~1.6e-2 = 1 bf16
                # ULP at [2, 4), hitting ~2-3% of elements at small |ref|).
                # Same bf16-attention tolerance rationale as attention_native_tail.
                torch.testing.assert_close(output_xlite, output_standard, atol=2e-2, rtol=5e-02)
            except AssertionError as e:
                logging.error(f"cxa mismatch: {e}")
                logging.error(f"sparse_attn ref: {output_standard}")
                logging.error(f"xlite cxa:        {output_xlite}")

        # ---- flash (online-softmax, KV-len tiled) sparse path ----
        if enable_flash:
            output_xlite_flash = torch.zeros(total_query_len, n_heads, head_dim, device="npu")
            flash_desc = case_desc + f" [flash, tile_size={tile_size}]"
            try:
                torch.npu.synchronize()
                cxa(
                    rt,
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
            except Exception as e:
                logging.error(f"{flash_desc} KERNEL FAILED: {e}")
            else:
                logging.info("%s executed!", flash_desc)
                try:
                    torch.testing.assert_close(output_xlite_flash, output_standard, atol=2e-2, rtol=5e-02)
                except AssertionError as e:
                    logging.error(f"cxa flash mismatch: {e}")
                    logging.error(f"sparse_attn ref: {output_standard}")
                    logging.error(f"xlite cxa flash:   {output_xlite_flash}")

        # ----- xlite dense mode: gather the per-query-token compress selection into a
        # contiguous dense cache (query token q holds index_topk compressed tokens at
        # [q * index_topk, (q + 1) * index_topk)), then run cxa in dense mode -- no
        # block table inside the kernel, no top-k masking, the compress segment is
        # attended causally and clamped to index_topk. SWA stays paged (unchanged).
        # Mirrors the model's ForwardAttnCXA gate: decode (query_len == 1) or small
        # prefill (query_len <= MAX_DENSE_QUERY_LEN), AND the numCandidates guard
        # (max(clen + qlen) // compress_ratio <= index_topk) so every row is a dense
        # row (identity gather. The reference reuses topk_indices_list[i] verbatim
        # (identity for dense rows), so both sides attend the identical token set.
        if compress_ratio == 0 or index_topk == 0:
            continue
        max_total = max(cl + ql for cl, ql in zip(cached_lens_list, query_len_list))
        guard_ok = max_total // compress_ratio <= index_topk
        ql_ok = max(query_len_list) <= MAX_DENSE_QUERY_LEN
        if not (guard_ok and ql_ok):
            logging.info(
                "%s dense skipped: %s (mirror ForwardAttnCXA gate)",
                case_desc,
                "ql > MAX_DENSE_QUERY_LEN" if not ql_ok else "numCandidates > index_topk",
            )
            continue

        # reference with the same sampled compress selection the kernel gathers
        dense_ref_outputs = []
        q_offset = 0
        for i in range(batch):
            ql = query_len_list[i]
            q_chunk = q_standard[q_offset : q_offset + ql].unsqueeze(0)
            q_offset += ql
            o = sparse_attn(
                q_chunk.float(), kv_list[i].unsqueeze(0).float(), attn_sink, topk_indices_list[i].unsqueeze(0), scale
            ).to(test_dtype)
            dense_ref_outputs.append(o.squeeze(0))
        output_dense_standard = torch.cat(dense_ref_outputs, dim=0)

        output_xlite_dense = torch.zeros(total_query_len, n_heads, head_dim, device="npu")

        try:
            torch.npu.synchronize()
            cxa(
                rt,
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
        except Exception as e:
            logging.error(f"{case_desc} DENSE KERNEL FAILED: {e}")
            continue

        logging.info("%s dense executed!", case_desc)

        try:
            torch.testing.assert_close(output_xlite_dense, output_dense_standard, atol=2e-2, rtol=5e-02)
        except AssertionError as e:
            logging.error(f"cxa dense mismatch: {e}")
            logging.error(f"sparse_attn dense ref: {output_dense_standard}")
            logging.error(f"xlite cxa dense:        {output_xlite_dense}")

# ---- long-softmax sink row capacity (issue #36) ----
# RunAivSoftmaxLong fills its 192KB UB exactly at 127 compute sub-blocks; the
# sink slot reserved when attn_sink is non-null leaves no room at 127, so the
# sink path caps the row at 126 sub-blocks (kernel_param.h
# SOFTMAX_LONG_SINK_MAX_N = 2048256), and the host guard in XliteOpCXA
# (csrc/op.cpp) rejects wider sink rows before the launch. The
# sub-block count is additionally capped at SOFTMAX_LONG_MAX_SUB_BLOCK_NUM
# (128) on every arch — RunAivSoftmaxLong's stage1/stage2 merge flags
# (maxFlag[]) hold one slot per sub-block — so on C310 (248KB UB), whose raw
# UB derivation would allow 238 sink sub-blocks, the bound clamps to 128
# sub-blocks / n <= 2080768. The c4a-ntok model above is the only caller
# family that reaches RunAivSoftmaxLong with a non-null attnSink, so its
# geometry is reused: within-bound sink rows (subBlockNum 1 and 3, incl. the
# multi-sub-block sink fold) must match the sparse_attn reference, an
# over-bound sink row (wider than both arches' bounds) must be rejected at
# the XliteOpCXA entry — after the scores workspace is allocated in the cxa
# op entry, before any kernel launch — and the stream must stay healthy
# afterwards (a follow-up within-bound cxa still matches). The no-sink
# 127-sub-block bound stays covered by test_softmax.py's 2064512 long case.
_, sink_heads, sink_dim, sink_window, sink_ratio, _, sink_dtype = next(
    model for model in models if model[0] == "c4a-ntok"
)
sink_scale = sink_dim**-0.5
# swaSegWidth = windowSize + XLITE_MAX_M0 + K_BLOCK_SIZE_2B (cxa.h Init).
sink_swa_seg_width = sink_window + 128 + 16
# SOFTMAX_LONG_SINK_MAX_N (kernel_param.h): 126 sub-blocks on C220 (the test
# hardware); C310 clamps to 128 sub-blocks / 2080768 via the maxFlag capacity.
SINK_MAX_N = 2048256


def run_sink_capacity_case(total_len, query_len, attn_sink=None, ref_sink=None, **cxa_kwargs):
    """Run one c4a-ntok (index_topk=0, sink) case; return (output, reference).

    attn_sink overrides the kernel-side sink (contract tests inject broken
    sinks); ref_sink overrides the reference-side sink (the no-sink contract
    test passes -inf, whose sink term is exactly zero). cxa_kwargs forward to
    the cxa op (the flash entry adds enable_flash_attention / tile size).
    """
    n_compress = total_len // sink_ratio

    with torch.device("npu"):
        q = torch.randn(query_len, sink_heads, sink_dim, dtype=sink_dtype)
        if attn_sink is None:
            # scaled up like the compress models above to expose sink-fold bugs
            attn_sink = torch.randn(sink_heads, dtype=torch.float32) * 2.0
        if ref_sink is None:
            ref_sink = attn_sink

        # Reference: sparse_attn over the concatenated [SWA | compress] KV.
        swa_full = torch.randn(total_len, sink_dim, dtype=sink_dtype)
        comp_part = torch.randn(n_compress, sink_dim, dtype=sink_dtype)
        kv = torch.cat([swa_full, comp_part], dim=0)
        topk = torch.cat(
            [
                build_swa_topk(sink_window, total_len, query_len, "npu"),
                build_compress_topk(sink_ratio, n_compress, total_len, query_len, sink_window, "npu"),
            ],
            dim=1,
        )
        reference = (
            sparse_attn(q.unsqueeze(0).float(), kv.unsqueeze(0).float(), ref_sink, topk.unsqueeze(0), sink_scale)
            .to(sink_dtype)
            .squeeze(0)
        )

        # xlite side: paged caches reading the same token data (mirrors the loop above).
        swa_blocks = (total_len + swa_block_size - 1) // swa_block_size
        compress_blocks = (n_compress + compress_block_size - 1) // compress_block_size
        swa_k_cache = torch.zeros(swa_blocks, swa_block_size, sink_dim, dtype=sink_dtype)
        compress_k_cache = torch.zeros(compress_blocks, compress_block_size, sink_dim, dtype=sink_dtype)
        swa_k_cache.reshape(-1, sink_dim)[:total_len].copy_(swa_full)
        compress_k_cache.reshape(-1, sink_dim)[:n_compress].copy_(comp_part)
        swa_k_cache = pitched_cache_view(swa_k_cache)
        compress_k_cache = pitched_cache_view(compress_k_cache)
        swa_block_tables = torch.arange(swa_blocks, dtype=torch.int32).unsqueeze(0)
        compress_block_tables = torch.arange(compress_blocks, dtype=torch.int32).unsqueeze(0)

        query_start_loc = torch.zeros(1, dtype=torch.int32)
        query_lens = torch.tensor([query_len], dtype=torch.int32)
        cached_lens = torch.tensor([total_len - query_len], dtype=torch.int32)
        topk_indices = torch.zeros(query_len, 0, dtype=torch.int32)
        output = torch.zeros(query_len, sink_heads, sink_dim, dtype=sink_dtype)

    torch.npu.synchronize()
    cxa(
        rt,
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
        sink_heads,
        sink_dim,
        sink_scale,
        sink_window,
        sink_ratio,
        0,
        topk_indices,
        **cxa_kwargs,
    )
    torch.npu.synchronize()
    return output, reference


# Within-bound sink rows: subBlockNum 1 (total_len 4096) and 3 (total_len
# 160000, incl. the multi-sub-block sink fold). Row width = swaSegWidth +
# round_up(total_len / compress_ratio, 256), the quantity the host guard
# bounds.
for total_len, sub_block_num in ((4096, 1), (160000, 3)):
    n_compress = total_len // sink_ratio
    row_width = sink_swa_seg_width + -(-n_compress // 256) * 256
    case_desc = f"cxa sink-capacity (total_len={total_len}, subBlockNum={sub_block_num})"
    if row_width > SINK_MAX_N:
        logging.error(f"{case_desc} misconfigured: row width {row_width} > SOFTMAX_LONG_SINK_MAX_N")
        continue
    output, reference = run_sink_capacity_case(total_len, query_len=1)
    try:
        torch.testing.assert_close(output, reference, atol=2e-2, rtol=5e-02)
    except AssertionError as e:
        logging.error(f"{case_desc} mismatch: {e}")
        logging.error(f"sparse_attn ref: {reference}")
        logging.error(f"xlite cxa:        {output}")
    else:
        logging.info("%s executed and matches the reference!", case_desc)

# Over-bound sink row: total_len 8322048 -> row width 272 + 2080512 = 2080784,
# the smallest 256-aligned width exceeding SOFTMAX_LONG_SINK_MAX_N on both
# arches (C220 2048256 = 126 sub-blocks; C310 2080768 = 128 sub-blocks after
# the maxFlag clamp): the sink slot leaves no UB room at 127 sub-blocks on
# C220, and the clamped bound rejects it on C310 too. The row is rejected by
# the guard inside XliteOpCXA, which runs after the cxa op entry allocated
# the scores workspace (aicNum*256 rows x row width) but before any kernel
# launch, so dummy one-block caches suffice. At full core count that
# workspace is far larger than the 3000MB tensor pool, which would fail the
# call with an unrelated pool error before the guard is reached — shrink the
# runtime core count for this one call (update_core_num: aicNum =
# round(origin * util) = 1, one 256-row workspace slab ~1GB fits the pool),
# then restore it.
total_len = 4 * 2080512
with torch.device("npu"):
    q = torch.randn(1, sink_heads, sink_dim, dtype=sink_dtype)
    attn_sink = torch.randn(sink_heads, dtype=torch.float32)
    swa_k_cache = torch.zeros(1, swa_block_size, sink_dim, dtype=sink_dtype)
    compress_k_cache = torch.zeros(1, compress_block_size, sink_dim, dtype=sink_dtype)
    swa_block_tables = torch.zeros(1, 1, dtype=torch.int32)
    compress_block_tables = torch.zeros(1, 1, dtype=torch.int32)
    query_start_loc = torch.zeros(1, dtype=torch.int32)
    query_lens = torch.tensor([1], dtype=torch.int32)
    cached_lens = torch.tensor([total_len - 1], dtype=torch.int32)
    topk_indices = torch.zeros(1, 0, dtype=torch.int32)
    output = torch.zeros(1, sink_heads, sink_dim, dtype=sink_dtype)

case_desc = f"cxa sink-capacity over-bound (total_len={total_len})"
cube_core_num = torch.npu.get_device_properties(0).cube_core_num
assert cube_core_num > 0, "cube_core_num must be queryable to shrink the runtime core count"
rt.update_core_num(1 / cube_core_num)
try:
    torch.npu.synchronize()
    cxa(
        rt,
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
        sink_heads,
        sink_dim,
        sink_scale,
        sink_window,
        sink_ratio,
        0,
        topk_indices,
    )
    torch.npu.synchronize()
except RuntimeError as e:
    if "SOFTMAX_LONG_SINK_MAX_N" in str(e):
        logging.info(f"{case_desc} rejected by the host guard as expected: {e}")
    else:
        logging.error(f"{case_desc} failed with an unexpected error: {e}")
else:
    logging.error(f"{case_desc} was NOT rejected by the host guard")
finally:
    rt.update_core_num(1.0)

# Stream health after the rejected call: a subsequent within-bound cxa on
# the same runtime (and stream), at the restored full core count, still runs
# and matches its reference.
output, reference = run_sink_capacity_case(4096, query_len=1)
try:
    torch.testing.assert_close(output, reference, atol=2e-2, rtol=5e-02)
except AssertionError as e:
    logging.error(f"{case_desc} left the stream unhealthy (follow-up within-bound mismatch): {e}")
    logging.error(f"sparse_attn ref: {reference}")
    logging.error(f"xlite cxa:        {output}")
else:
    logging.info(f"{case_desc} stream healthy: follow-up within-bound case matches the reference")

# ---- attn_sink numel contract (issue #52) ----
# The softmax kernels gate the sink path on a non-null GM pointer and read
# attnSink.GetValue(headIdx) for headIdx in [0, nHeads) (softmax_attn_aiv.h),
# so an under-length sink with non-null storage reads past its allocation
# into the softmax denominator -- silent numeric pollution, no error. The host
# guard in XliteOpCXA / XliteOpFlashCXA (csrc/op.cpp NormalizeAttnSink)
# normalizes an empty sink to the no-sink path and rejects 0 < numel < nHeads
# before the launch, at both sink-carrying op entries (non-flash and flash;
# the dense entry shares XliteOpCXA). The c4a-ntok geometry above is reused.
#
# torch 2.10 (CPU and NPU) returns data_ptr == 0 for every zero-numel
# construction (incl. slices), so the empty-sink normalization branch is not
# reachable from a torch tensor here; the numel == 0 case below pins the
# observable contract (no error, no-sink semantics) whatever the allocator
# does, and the normalization itself covers other torch versions/allocators.
sink_numel_desc = f"cxa sink-numel contract ({sink_heads} heads)"

# under-length sink (numel=1 < n_heads=16, data_ptr non-null): both entries
# must reject it before the launch with the expected/actual numel in the
# message, and the stream must stay usable afterwards.
under_sink = torch.randn(1, dtype=torch.float32, device="npu")
assert under_sink.data_ptr() != 0, "under-length sink must carry a non-null data_ptr"
for entry, cxa_kwargs in (
    ("non-flash", {}),
    ("flash", dict(enable_flash_attention=True, tile_size_of_cached_kv=8192)),
):
    case_desc = f"{sink_numel_desc} under-length sink, {entry} entry"
    try:
        run_sink_capacity_case(4096, query_len=1, attn_sink=under_sink, **cxa_kwargs)
    except RuntimeError as e:
        if f"attnSink numel ({under_sink.numel()}) < nHeads ({sink_heads})" in str(e):
            logging.info(f"{case_desc} rejected by the host guard as expected: {e}")
        else:
            logging.error(f"{case_desc} failed with an unexpected error: {e}")
    else:
        logging.error(f"{case_desc} was NOT rejected by the host guard")

# empty sink (numel=0): treated as absent -- no error, and the output matches
# the no-sink reference (sink term exactly zero via a -inf sink).
empty_sink = torch.zeros(0, dtype=torch.float32, device="npu")
no_sink_ref_sink = torch.full((sink_heads,), float("-inf"), dtype=torch.float32, device="npu")
for entry, cxa_kwargs in (
    ("non-flash", {}),
    ("flash", dict(enable_flash_attention=True, tile_size_of_cached_kv=8192)),
):
    case_desc = f"{sink_numel_desc} empty sink, {entry} entry"
    try:
        output, reference = run_sink_capacity_case(
            4096, query_len=1, attn_sink=empty_sink, ref_sink=no_sink_ref_sink, **cxa_kwargs
        )
    except Exception as e:
        logging.error(f"{case_desc} failed: {e}")
        continue
    try:
        torch.testing.assert_close(output, reference, atol=2e-2, rtol=5e-02)
    except AssertionError as e:
        logging.error(f"{case_desc} mismatch (must equal the no-sink reference): {e}")
        logging.error(f"no-sink ref: {reference}")
        logging.error(f"xlite cxa:    {output}")
    else:
        logging.info(f"{case_desc} executed and matches the no-sink reference")

# Stream health after the contract guards: a valid sink case still matches.
output, reference = run_sink_capacity_case(4096, query_len=1)
try:
    torch.testing.assert_close(output, reference, atol=2e-2, rtol=5e-02)
except AssertionError as e:
    logging.error(f"{sink_numel_desc} left the stream unhealthy (follow-up mismatch): {e}")
else:
    logging.info(f"{sink_numel_desc} stream healthy: follow-up valid-sink case matches the reference")
