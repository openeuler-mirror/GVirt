#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY of even the implied warranty of MERCHANTABILITY or
# FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""Unit test for ``csrc/kernels/compressor.h`` (fused DeepSeek-V4 KV Compressor).

Covers prefill (overlap_transform + softmax-weighted-sum + RMSNorm + rotary +
compress_kv cache write) and decode (streaming state machine), against a
per-request torch reference mirroring ``Compressor.forward``. Items flagged
``c8_quant`` additionally verify the C8 path: a second launch with
``compress_kv=None`` ropes ``weightedSum`` in place, and ``quant_cache_c8``
scatters the rows into int8 + fp16 caches.

Collected by the default pytest run; also directly executable:
``python tests/kernels/test_compressor.py``.
"""

import os
import sys

import pytest
import torch
import torch_npu  # noqa: F401

from xlite._C import compressor, quant_cache_c8

XLITE_COVERAGE_KERNEL_PREFIXES = ("compressor_", "quant_cache_c8_")

HEAD_DIM = 512
ROPE_HEAD_DIM = 64
NORM_EPS = 1e-6
ROPE_THETA = 160000.0
BLOCK_SIZE = 128
QUANT_MAX_C8 = 127
K8_FILL = -101
K16_FILL = -17
# state cache paged with its own block size; keep == BLOCK_SIZE here.
STATE_BLOCK_SIZE = 128
# bf16/fp16 round-trips through fp32 softmax/pool/norm/rope; the kernel's accumulation
# order differs from torch's, so results diverge at the BF16/FP16 ULP level
# (compress_kv max ~1.56e-2 = 1 BF16 ULP at |v|~3, spill state ~1e-3). Use the loose
# bounds for compress_kv/weightedSum (accumulated outputs); STRICT for state writes
# (kv/score+ape copies, which are bit-exact up to the dtype round).
STRICT_ATOL = 1e-5
STRICT_RTOL = 1e-3
ATOL = 1e-2
RTOL = 1e-2
# fp32 rows carry no dtype round-trip (accumulation-order ULP noise only); check_close tightens to these.
FP32_ATOL = 1e-4
FP32_RTOL = 1e-3

# MODELS = the orthogonal model config (ratio, overlap, dtype); WORK = per-category
# workload, ratio-relative so the SAME item runs under every ratio.

# (name, ratio, overlap, dtype).
# fp32 rows run the compressor_float instantiation end-to-end (issue #42):
# weighted_sum/compress_kv/norm all fp32, writing head_dim*4B rows.
MODELS = [
    ("ratio2", 2, 0, torch.bfloat16),
    ("ratio2", 2, 0, torch.float16),
    ("ratio4_overlap", 4, 1, torch.bfloat16),
    ("ratio4_overlap", 4, 1, torch.float16),
    ("ratio128", 128, 0, torch.bfloat16),
    ("ratio128", 128, 0, torch.float16),
    ("ratio2", 2, 0, torch.float32),
    ("ratio4_overlap", 4, 1, torch.float32),
    ("ratio128", 128, 0, torch.float32),
]

# (category, suffix, spec_builder, flags). spec_builder: (ratio) -> list[(qlen, cached)];
# run_batch classifies: qlen>1,cached==0 -> fresh prefill; qlen>1,cached>0 -> cont
# chunk; qlen==1,cached>0 -> decode (cached=decode_pos=ratio*k-1, so (pos+1)%ratio==0).
WORK = [
    # ── PREFILL (single launch) ──
    ("prefill", "single_block", lambda r: [(r, 0)], {}),
    ("prefill", "block_spill", lambda r: [(r + 1, 0)], {}),
    ("prefill", "two_blocks", lambda r: [(2 * r, 0)], {"c8_quant": True}),
    ("prefill", "mid8", lambda r: [(8 * r, 0)], {}),
    ("prefill", "long16", lambda r: [(16 * r, 0)], {}),
    # ratio-relative: N blocks for every ratio (ratio128 stresses the tiled col-slice path).
    ("prefill", "long32", lambda r: [(32 * r, 0)], {}),
    ("prefill", "long64", lambda r: [(64 * r, 0)], {}),
    # absolute-token sequences (ratio-independent); qlen>=ratio holds for all models (max r=128).
    ("prefill", "tok1024", lambda r: [(1024, 0)], {"c8_quant": True}),
    ("prefill", "tok2048", lambda r: [(2048, 0)], {}),
    ("prefill", "tok4096", lambda r: [(4096, 0)], {}),
    ("prefill", "tok8192", lambda r: [(8192, 0)], {}),
    # short segments (qlen<ratio): nTotalBlocks=0 — spill only, no compress block
    # (ratio128 hits it; ratio2/4 run normal prefill through the same path).
    ("prefill", "tok64", lambda r: [(64, 0)], {}),
    ("prefill", "tok96", lambda r: [(96, 0)], {"c8_quant": True}),
    ("prefill", "remainder3", lambda r: [(8 * r + 3, 0)], {}),
    ("prefill", "batch2_div", lambda r: [(8 * r, 0), (4 * r, 0)], {"c8_quant": True}),
    ("prefill", "batch2_mixdiv", lambda r: [(8 * r, 0), (8 * r + 2, 0)], {}),
    ("prefill", "batch3_varrem", lambda r: [(8 * r, 0), (8 * r + 2, 0), (8 * r + 4, 0)], {}),
    # single-launch continuation chunk (cached>0); C∈{r,r+2,4r} all ≥ratio.
    ("prefill", "chunk_div", lambda r: [(r, r)], {"c8_quant": True}),  # head=0
    ("prefill", "chunk_nondiv", lambda r: [(r, r + 2)], {}),  # head=2
    ("prefill", "chunk_long", lambda r: [(2 * r, 4 * r)], {}),
    ("prefill", "chunk_long8", lambda r: [(8 * r, 4 * r)], {}),
    # longer continuation chunks (cached>=ratio holds).
    ("prefill", "chunk_long16", lambda r: [(16 * r, 8 * r)], {}),
    ("prefill", "chunk_long32", lambda r: [(32 * r, 16 * r)], {}),
    # cont-chunk tail: qlen<ratio -> no completed ratio window -> nTotalBlocks=0
    # (ratio128 hits it; ratio2/4 run a normal cont-chunk).
    ("prefill", "chunk_tail64", lambda r: [(64, 4 * r)], {}),
    ("prefill", "chunk_plus_pure", lambda r: [(r, r), (2 * r, 0)], {}),
    ("prefill", "rotate", lambda r: [(8 * r, 0)], {"do_rotate": True}),
    ("prefill", "norope", lambda r: [(8 * r, 0)], {"freqs_none": True}),
    ("prefill", "norope_noape", lambda r: [(8 * r, 0)], {"freqs_none": True, "ape_enabled": False}),
    ("prefill", "noape", lambda r: [(8 * r, 0)], {"ape_enabled": False}),
    # ── MIX (single launch: prefill req(s) + decode req(s)) ──
    ("mix", "pure_dec1", lambda r: [(4 * r, 0), (1, 6 * r - 1)], {"c8_quant": True}),
    ("mix", "pure_dec2", lambda r: [(4 * r, 0), (1, 6 * r - 1), (1, 8 * r - 1)], {}),
    ("mix", "multi_pf_dec3", lambda r: [(8 * r, 0), (4 * r, 0), (1, 6 * r - 1), (1, 8 * r - 1), (1, 10 * r - 1)], {}),
    ("mix", "short_pf_dec2", lambda r: [(r, 0), (1, 4 * r - 1), (1, 6 * r - 1)], {}),
    ("mix", "chunk_pure_dec", lambda r: [(r, r), (2 * r, 0), (1, 6 * r - 1)], {}),
    ("mix", "chunk_dec", lambda r: [(r, r), (1, 6 * r - 1)], {}),
    ("mix", "long_pf_dec1", lambda r: [(64 * r, 0), (1, 6 * r - 1)], {}),
    ("mix", "long_pf_dec2", lambda r: [(64 * r, 0), (1, 6 * r - 1), (1, 8 * r - 1)], {}),
    ("mix", "chunk_long_dec", lambda r: [(8 * r, 4 * r), (1, 6 * r - 1)], {}),
    ("mix", "tok2048_dec", lambda r: [(2048, 0), (1, 6 * r - 1)], {}),
    ("mix", "tok4096_dec", lambda r: [(4096, 0), (1, 6 * r - 1)], {}),
    ("mix", "tok8192_dec", lambda r: [(8192, 0), (1, 6 * r - 1)], {}),
    # short prefill (qlen<ratio -> nTotalBlocks=0) + decode step.
    ("mix", "short_pf_dec", lambda r: [(64, 0), (1, 6 * r - 1)], {}),
    ("mix", "noape", lambda r: [(4 * r, 0), (1, 6 * r - 1)], {"ape_enabled": False}),
    # ── DECODE (multi-launch state machine -> run_decode_test) ──
    ("decode", "basic", lambda r: [], {}),
    ("decode", "long3", lambda r: [], {"n_compress": 3}),
    ("decode", "long8", lambda r: [], {"n_compress": 8}),
    ("decode", "long16", lambda r: [], {"n_compress": 16}),
    ("decode", "multi2", lambda r: [], {"n_decode_reqs": 2}),
    ("decode", "multi2_long3", lambda r: [], {"n_compress": 3, "n_decode_reqs": 2}),
    ("decode", "noape", lambda r: [], {"ape_enabled": False}),
    ("decode", "firstwin", lambda r: [], {"first_window": True}),  # overlap-only
]


def _case_id(name, dtype):
    return f"{name}-{str(dtype).removeprefix('torch.')}"


def _batch_cases():
    """Fresh-prefill / continuation / mixed single-launch work items."""
    for mname, ratio, overlap, dtype in MODELS:
        for category, suffix, spec_builder, flags in WORK:
            if category not in ("prefill", "mix"):
                continue
            name = f"{category}_{suffix}_{mname}"
            yield pytest.param(name, ratio, overlap, dtype, spec_builder(ratio), flags, id=_case_id(name, dtype))


def _decode_cases():
    """Multi-launch streaming state-machine work items."""
    for mname, ratio, overlap, dtype in MODELS:
        for category, suffix, spec_builder, flags in WORK:
            if category != "decode":
                continue
            name = f"{category}_{suffix}_{mname}"
            if flags.get("first_window") and not overlap:
                # First-window compress is overlap-only (needs a front/back split).
                continue
            yield pytest.param(name, ratio, overlap, dtype, flags, id=_case_id(name, dtype))


def precompute_freqs_cis(dim: int, end: int, theta: float = ROPE_THETA):
    """Complex freqs_cis of shape ``[end, dim // 2]`` on NPU (TTTWWW layout)."""
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32, device="cpu")[: (dim // 2)] / dim))
    t = torch.arange(end, device=freqs.device)
    freqs = torch.outer(t, freqs).float()
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
    return freqs_cis.to("npu")


def apply_rotary_emb(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    """Interleaved (GPT-J) RoPE over the last ``rope_dim`` of ``x``.

    Output is interleaved [r0,i0,r1,i1,...] (view_as_real(...).flatten(-2)),
    matching the kernel's outInterleaved=true rope output.
    """
    dtype = x.dtype
    *lead, rope_dim = x.shape
    x = torch.view_as_complex(x.float().reshape(*lead, rope_dim // 2, 2))
    if freqs_cis.dim() < x.dim():
        freqs_cis = freqs_cis.unsqueeze(-2)
    freqs_cis = freqs_cis.expand_as(x).to(x.dtype)
    y = torch.view_as_real(x * freqs_cis).flatten(-2)
    return y.to(dtype)


def overlap_transform(tensor: torch.Tensor, ratio: int, head_dim: int, value=0):
    """``[1, nBlocks, ratio, coff*head_dim]`` -> ``[1, nBlocks, 2*ratio, head_dim]``.

    Front half = previous block's [:head_dim] left-shifted (block 0 padded with
    ``value``), back half = current block's [head_dim:].
    """
    _, s, _, _ = tensor.size()
    new_tensor = tensor.new_full((1, s, 2 * ratio, head_dim), value)
    new_tensor[:, :, ratio:] = tensor[:, :, :, head_dim:]
    new_tensor[:, 1:, :ratio] = tensor[:, :-1, :, :head_dim]
    return new_tensor


def reference_one_request(
    kv_req,
    score_req,
    ape,
    norm_w,
    freqs_cis,
    ratio,
    overlap,
    head_dim,
    rope_head_dim,
    norm_eps,
    test_dtype,
    do_rotate=False,
):
    """Pure-torch reference for ONE request's prefill.

    kv_req/score_req: ``[qlen, coff*head_dim]`` fp32. Returns
    ``(blocks, state_rows)``: ``blocks`` is ``[nBlocks, head_dim]`` (post
    weighted-sum + RMSNorm + rotary); ``state_rows`` is ``[2*ratio, 2*full_dim]``
    holding spilled [kv|score] rows — slots [0,ratio)=last full window (overlap
    only), slots [offset, offset+remainder)=tail remainder.
    """
    qlen = kv_req.shape[0]
    remainder = qlen % ratio
    cutoff = qlen - remainder
    offset = ratio if overlap else 0
    full_dim = kv_req.shape[1]
    n_blocks = cutoff // ratio
    # spill state (raw GEMM kv/score, score+ape). One row per slot: [kv|score].
    state_rows = torch.zeros(2 * ratio, 2 * full_dim, dtype=torch.float32, device=kv_req.device)
    if overlap and cutoff >= ratio:
        last_win_kv = kv_req[cutoff - ratio : cutoff]  # [ratio, full_dim]
        last_win_sc = score_req[cutoff - ratio : cutoff]
        if ape is not None:
            last_win_sc = last_win_sc + ape
        state_rows[:ratio, :full_dim] = last_win_kv
        state_rows[:ratio, full_dim:] = last_win_sc
    if remainder > 0:
        tail_kv = kv_req[cutoff : cutoff + remainder]  # [rem, full_dim]
        tail_sc = score_req[cutoff : cutoff + remainder]
        if ape is not None:
            tail_sc = tail_sc + ape[:remainder]
        state_rows[offset : offset + remainder, :full_dim] = tail_kv
        state_rows[offset : offset + remainder, full_dim:] = tail_sc
    kv = kv_req[:cutoff].unsqueeze(0).unflatten(1, (-1, ratio))
    score = score_req[:cutoff].unsqueeze(0).unflatten(1, (-1, ratio))
    if ape is not None:
        score = score + ape  # +ape per row
    if overlap:
        kv = overlap_transform(kv, ratio, head_dim, 0)
        score = overlap_transform(score, ratio, head_dim, float("-inf"))
    kv = (kv * score.softmax(dim=2)).sum(dim=2)  # [1, nBlocks, head_dim]
    # Mirror the kernel's bf16 round before norm (else norm sees extra precision, drifting 1-2 ulp).
    kv = kv.to(test_dtype).float()
    var = kv.pow(2).mean(-1, keepdim=True)
    kv = kv * torch.rsqrt(var + norm_eps)
    if norm_w is not None:
        kv = kv * norm_w.float()
    kv = kv.to(test_dtype)  # [1, nBlocks, head_dim]
    # rotary on last rope_head_dim dims; position = block j's rope pos j*ratio.
    block_positions = torch.arange(n_blocks, device=kv.device) * ratio
    rope_in = kv[..., -rope_head_dim:]
    # aclnnIndex does not support complex64: index the real view, then rebuild.
    freqs = torch.view_as_complex(
        torch.view_as_real(freqs_cis)[block_positions].contiguous()
    )  # [n_blocks, rope_head_dim//2]
    rope_out = apply_rotary_emb(rope_in.float(), freqs.unsqueeze(0))
    kv = torch.cat([kv[..., :-rope_head_dim].float(), rope_out], dim=-1).to(test_dtype)
    if do_rotate:
        kv = kv * (head_dim**-0.5)
    return kv.squeeze(0), state_rows  # [n_blocks, head_dim], [2*ratio, 2*full_dim]


def reference_one_request_norope(kv_req, score_req, ape, norm_w, ratio, overlap, head_dim, norm_eps, test_dtype):
    """Reference for ONE request's prefill with RoPE disabled: pooled latent
    after RMSNorm only (no rotary, no cache write). Mirrors the kernel's
    ``freqs=None`` (hasRope=false) output — the pre-RoPE latent the indexer
    consumes. ``ape=None`` exercises the kernel's ``ape == nullptr`` path.

    Returns ``[nBlocks, head_dim]`` in ``test_dtype``.
    """
    qlen = kv_req.shape[0]
    cutoff = qlen - (qlen % ratio)
    kv = kv_req[:cutoff].unsqueeze(0).unflatten(1, (-1, ratio))
    score = score_req[:cutoff].unsqueeze(0).unflatten(1, (-1, ratio))
    if ape is not None:
        score = score + ape
    if overlap:
        kv = overlap_transform(kv, ratio, head_dim, 0)
        score = overlap_transform(score, ratio, head_dim, float("-inf"))
    kv = (kv * score.softmax(dim=2)).sum(dim=2)  # [1, nBlocks, head_dim]
    kv = kv.to(test_dtype).float()
    var = kv.pow(2).mean(-1, keepdim=True)
    kv = kv * torch.rsqrt(var + norm_eps)
    if norm_w is not None:
        kv = kv * norm_w.float()
    return kv.to(test_dtype).squeeze(0)  # [n_blocks, head_dim]


def build_paged_state(full_dim, batch, max_pos, tokens_total, query_lens, ratio, overlap):
    """Allocate the paged streaming ``state`` cache + 1-based ``state_block_table`` and
    build the PREFILL ``state_slot_mapping`` (the only spill rule that is identical
    across run_batch's fresh-prefill path / run_decode_test-prefill).

    Spill rule (per request, keyed by ABSOLUTE token position):
      - overlap & cutoff>=ratio: last full window [cutoff-ratio, cutoff) -> abs pos.
      - remainder>0:             tail           [cutoff,      cutoff+rem) -> abs pos.
    Physical block 0 is reserved (1-based table sentinel; kernel writes skipped).
    Returns ``(state, state_block_table, state_slot_mapping)``.

    NOTE: ``query_lens`` must be the PREFILL requests only. Decode-token slot mappings
    (run_mixed_batch) and per-chunk ssm (run_chunked_prefill) use different rules and
    stay inline at their call sites — do NOT force them through this helper.
    """
    state_blocks_per_req = max(1, (max_pos + STATE_BLOCK_SIZE - 1) // STATE_BLOCK_SIZE)
    n_state_blocks = 1 + batch * state_blocks_per_req
    state = torch.zeros(n_state_blocks, STATE_BLOCK_SIZE, 1, 2 * full_dim, dtype=torch.float32)
    state_block_table = (1 + torch.arange(batch * state_blocks_per_req, dtype=torch.int32)).reshape(
        batch, state_blocks_per_req
    )
    state_slot_mapping = torch.zeros(tokens_total, dtype=torch.int32)
    off = 0
    for ql in query_lens:
        remainder = ql % ratio
        cutoff = ql - remainder
        if overlap and cutoff >= ratio:
            win_start = off + cutoff - ratio
            state_slot_mapping[win_start : win_start + ratio] = torch.arange(cutoff - ratio, cutoff, dtype=torch.int32)
        if remainder > 0:
            tail_start = off + cutoff
            state_slot_mapping[tail_start : tail_start + remainder] = torch.arange(
                cutoff, cutoff + remainder, dtype=torch.int32
            )
        off += ql
    return state, state_block_table, state_slot_mapping


def grid_tolerances(test_dtype):
    """Tolerances for a grid-dtype comparison: fp32 rows carry no 2B
    round-trip (accumulation-order noise only), 2B rows keep the loose
    bounds. The decode references return ``.float()`` regardless of the grid
    dtype and their comparison sites upcast the kernel output to match, so
    check_close's output-dtype heuristic cannot see the grid dtype there —
    those sites resolve explicitly via this helper."""
    if test_dtype == torch.float32:
        return FP32_ATOL, FP32_RTOL
    return ATOL, RTOL


def check_close(name, ref, out, conf, atol=None, rtol=None):
    """Assert a comparison with the case identity in the failure message.

    Tolerances resolve by ``out.dtype`` when left default (the kernel-side
    dtype carries the round-trip; the decode references return `.float()`
    regardless of the grid dtype, so keying on ref alone would tighten the 2B
    decode comparisons): fp32 outputs skip the 2B round-trip and only carry
    accumulation-order noise, so they get the tighter FP32_* bounds.
    Failures propagate to pytest; no swallowed AssertionError -> PASS.
    """
    if atol is None or rtol is None:
        if out.dtype == torch.float32:
            atol, rtol = FP32_ATOL, FP32_RTOL
        else:
            atol, rtol = ATOL, RTOL
    torch.testing.assert_close(ref, out, atol=atol, rtol=rtol, msg=f"{name}: {conf}")


def run_batch(runtime, name, ratio, overlap, test_dtype, request_specs, flags=None):
    """Unified single-launch body for the models×work cross-product. Classifies
    each request spec (qlen, cached):
      qlen>1, cached==0  -> fresh prefill        (reference_one_request)
      qlen>1, cached>0   -> single-launch continuation chunk (front window from
                            pre-filled state + tail from gmKv; ref over
                            cat([pred,chunk]) sliced at cached//ratio)
      qlen==1, cached>0  -> decode compress       (reference_decode_compress,
                            cached = decode_pos; state window pre-filled)

    Flags: ape_enabled, do_rotate (prefill only), freqs_none (prefill only ->
    hasRope=false, compares weightedSum not compress_kv, no state check).
    """
    flags = flags or {}
    ape_enabled = flags.get("ape_enabled", True)
    do_rotate = flags.get("do_rotate", False)
    freqs_none = flags.get("freqs_none", False)

    coff = 1 + overlap
    full_dim = coff * HEAD_DIM
    merge_size = (1 + overlap) * ratio

    # 1. classify + reorder: fresh prefill, then continuation chunks, then decode.
    fresh = [(b, ql, 0) for b, (ql, c) in enumerate(request_specs) if ql > 1 and c == 0]
    cont = [(b, ql, c) for b, (ql, c) in enumerate(request_specs) if ql > 1 and c > 0]
    dec = [(b, 1, c) for b, (ql, c) in enumerate(request_specs) if ql == 1 and c > 0]
    ordered = fresh + cont + dec
    batch = len(ordered)
    if batch == 0:
        return
    query_lens = [ql for _, ql, _ in ordered]
    cached_lens = [c for _, _, c in ordered]
    for orig, ql, c in ordered:
        if ql > 1:  # prefill / continuation chunk
            # overlap==1 requires ql>=ratio (the bStart-ratio front window would underflow);
            # overlap==0 allows ql<ratio: nTotalBlocks=0, spill-only (chunked-prefill tails).
            if overlap:
                assert ql >= ratio, f"overlap query len {ql} must be >= ratio {ratio}"
            if c > 0:
                assert c >= ratio, f"continuation cached {c} must be >= ratio {ratio} (overlap underflow)"
        # decode (ql==1) is unconstrained by ratio (single-token compress step).

    # 2. build gmKv/score stream + per-request reference inputs.
    #    fresh: ql tokens; cont: ql tokens + c pred rows (ref concatenates); decode: 1.
    torch.set_default_dtype(test_dtype)
    torch.manual_seed(11)
    chunk_kv, chunk_score, pred_kv, pred_score = [], [], [], []
    for oi, (orig, ql, c) in enumerate(ordered):
        if ql > 1 and c == 0:  # fresh prefill
            chunk_kv.append((torch.randn(ql, full_dim, dtype=torch.float32) / 10).contiguous())
            chunk_score.append((torch.randn(ql, full_dim, dtype=torch.float32) / 10).contiguous())
            pred_kv.append(None)
            pred_score.append(None)
        elif ql > 1 and c > 0:  # continuation chunk
            pk = (torch.randn(c, full_dim, dtype=torch.float32) / 10).contiguous()
            ps = (torch.randn(c, full_dim, dtype=torch.float32) / 10).contiguous()
            pred_kv.append(pk)
            pred_score.append(ps)
            ck = (torch.randn(ql, full_dim, dtype=torch.float32) / 10).contiguous()
            cs = (torch.randn(ql, full_dim, dtype=torch.float32) / 10).contiguous()
            chunk_kv.append(ck)
            chunk_score.append(cs)
        else:  # decode (ql==1, c>0)
            chunk_kv.append((torch.randn(1, full_dim, dtype=torch.float32) / 10).contiguous())
            chunk_score.append((torch.randn(1, full_dim, dtype=torch.float32) / 10).contiguous())
            pred_kv.append(None)
            pred_score.append(None)
    kv = torch.cat(chunk_kv, dim=0)  # [batchedTokens, full_dim]
    score = torch.cat(chunk_score, dim=0)
    ape = (torch.randn(ratio, full_dim, dtype=torch.float32) / 10) if ape_enabled else None
    norm_w = torch.randn(HEAD_DIM, dtype=test_dtype) / 10

    query_start_loc = torch.zeros(batch, dtype=torch.int32)
    acc = 0
    for b in range(batch):
        query_start_loc[b] = acc
        acc += query_lens[b]
    query_lens_t = torch.tensor(query_lens, dtype=torch.int32)
    cached_lens_t = torch.tensor(cached_lens, dtype=torch.int32)

    # 3. compress tables (fresh blocks, then cont blocks, then decode blocks).
    n_blocks_per_req = []
    block_offset = 0
    compress_slot_mapping_l, compress_positions_l = [], []
    for oi, (orig, ql, c) in enumerate(ordered):
        if ql > 1:  # prefill (fresh or cont)
            n_b = ((c + ql) // ratio) - (c // ratio)  # cont includes cross-boundary block
            for j in range(n_b):
                compress_slot_mapping_l.append(block_offset + j)
                compress_positions_l.append((c // ratio + j) * ratio)  # abs block first-token pos
        else:  # decode
            n_b = 1 if (c + 1) % ratio == 0 else 0
            for j in range(n_b):
                compress_slot_mapping_l.append(block_offset + j)
                compress_positions_l.append(c + 1 - ratio)
        n_blocks_per_req.append(n_b)
        block_offset += n_b
    n_total_blocks = sum(n_blocks_per_req)
    batched_tokens = sum(query_lens)
    max_blocks = max(n_total_blocks, BLOCK_SIZE)

    # 4. state allocation + ssm (inline; build_paged_state's ssm only knows fresh prefill).
    max_state_pos = 0
    for oi, (orig, ql, c) in enumerate(ordered):
        max_state_pos = max(max_state_pos, c + ql)
    state_blocks_per_req = max(1, (max_state_pos + STATE_BLOCK_SIZE - 1) // STATE_BLOCK_SIZE)
    n_state_blocks = 1 + batch * state_blocks_per_req
    compress_slot_mapping = torch.tensor(compress_slot_mapping_l, dtype=torch.int32)
    compress_positions = torch.tensor(compress_positions_l, dtype=torch.int64)
    state = torch.zeros(n_state_blocks, STATE_BLOCK_SIZE, 1, 2 * full_dim, dtype=torch.float32)
    state_block_table = (1 + torch.arange(batch * state_blocks_per_req, dtype=torch.int32)).reshape(
        batch, state_blocks_per_req
    )
    weightedSum = torch.zeros(n_total_blocks, HEAD_DIM, dtype=test_dtype)
    # freqs must span the largest compress_position: max(c+ql) bounds prefill/cont,
    # max(cached)+2 bounds decode, batched_tokens covers fresh prefill.
    freqs_end = max(batched_tokens, max(c + ql for _, ql, c in ordered), max(cached_lens) + 2)
    freqs_cis = precompute_freqs_cis(ROPE_HEAD_DIM, freqs_end, ROPE_THETA)

    def state_phys(b, p):
        blk = 1 + b * state_blocks_per_req + p // STATE_BLOCK_SIZE
        return blk * STATE_BLOCK_SIZE + p % STATE_BLOCK_SIZE

    state_flat = state.view(-1, 2 * full_dim)

    # 5. state pre-fill for cont chunks + decode reqs (fresh prefill spills via ssm).
    cont_ref_blocks = {}  # oi -> ref_blocks over cat([pred,chunk])
    for oi, (orig, ql, c) in enumerate(ordered):
        if ql > 1 and c > 0:  # continuation chunk
            kv_full = torch.cat([pred_kv[oi], chunk_kv[oi]], dim=0)
            sc_full = torch.cat([pred_score[oi], chunk_score[oi]], dim=0)
            rb, _ = reference_one_request(
                kv_full,
                sc_full,
                ape,
                norm_w,
                freqs_cis,
                ratio,
                overlap,
                HEAD_DIM,
                ROPE_HEAD_DIM,
                NORM_EPS,
                test_dtype,
                do_rotate=False,
            )
            cont_ref_blocks[oi] = rb
            # Pre-fill the READ window, not the spill rows (those go to the NEXT chunk):
            # fill [fill_lo, c) with the predecessor's RAW per-token [kv | score+ape] —
            # the kernel's hasStateRows path assumes state rows already carry ape.
            bStart_first = (c // ratio) * ratio
            fill_lo = max(0, bStart_first - ratio) if overlap else bStart_first
            for ap in range(fill_lo, c):
                row = state_flat[state_phys(oi, ap)]
                row[:full_dim] = pred_kv[oi][ap]
                if ape is not None:
                    row[full_dim:] = pred_score[oi][ap] + ape[ap % ratio]
                else:
                    row[full_dim:] = pred_score[oi][ap]
        elif ql == 1 and c > 0:  # decode
            p = c
            win0 = p + 1 - merge_size
            for k in range(merge_size):
                posk = win0 + k
                if posk == p:  # decode token itself
                    tk = chunk_kv[oi][0]
                    ts = chunk_score[oi][0] + (ape[p % ratio] if ape is not None else 0)
                else:  # synthetic history (NPU: added to ape[...])
                    tk = torch.randn(full_dim, dtype=torch.float32) / 10
                    ts = torch.randn(full_dim, dtype=torch.float32) / 10
                    if ape is not None:
                        ts = ts + ape[posk % ratio]
                row = state_flat[state_phys(oi, posk)]
                row[:full_dim] = tk
                row[full_dim:] = ts

    # 6. state_slot_mapping (gmKv row -> request-local abs pos). MUST be an NPU tensor:
    #    a CPU tensor faults (507057) at the compressor() launch.
    state_slot_mapping = torch.zeros(batched_tokens, dtype=torch.int32)
    off = 0
    for oi, (orig, ql, c) in enumerate(ordered):
        if ql > 1 and c == 0:  # fresh prefill spill rule
            remainder = ql % ratio
            cutoff = ql - remainder
            if overlap and cutoff >= ratio:
                state_slot_mapping[off + cutoff - ratio : off + cutoff] = torch.arange(
                    cutoff - ratio, cutoff, dtype=torch.int32
                )
            if remainder > 0:
                state_slot_mapping[off + cutoff : off + cutoff + remainder] = torch.arange(
                    cutoff, cutoff + remainder, dtype=torch.int32
                )
        elif ql > 1 and c > 0:  # cont chunk spill
            abs_end = c + ql
            cutoff = abs_end // ratio * ratio
            spill_begin = cutoff
            if overlap and cutoff >= ratio + c:
                spill_begin = cutoff - ratio
            if spill_begin < c:
                spill_begin = c
            for k in range(ql):
                abs_pos = c + k
                if abs_pos >= spill_begin:
                    state_slot_mapping[off + k] = abs_pos
        else:  # decode single token
            state_slot_mapping[off] = c
        off += ql

    # 7. the ONE compressor() launch. Sync first: ssm/state are built on the default
    #    stream, compressor reads on runtime.stream. compress_kv is a dim-0 pitched view
    #    (one guard row per block); comparisons below gather rows from it directly.
    compress_kv_pitch = BLOCK_SIZE * HEAD_DIM + HEAD_DIM
    compress_kv_kernel = torch.zeros(max_blocks * compress_kv_pitch, dtype=test_dtype).as_strided(
        (max_blocks, BLOCK_SIZE, 1, HEAD_DIM), (compress_kv_pitch, HEAD_DIM, HEAD_DIM, 1)
    )
    torch.npu.synchronize()
    freqs_arg = None if freqs_none else freqs_cis
    compressor(
        runtime,
        kv,
        score,
        ape=ape,
        norm=norm_w,
        freqs=freqs_arg,
        weighted_sum=weightedSum,
        query_start_loc=query_start_loc,
        query_lens=query_lens_t,
        cached_lens=cached_lens_t,
        batch=batch,
        n_total_blocks=n_total_blocks,
        ratio=ratio,
        overlap=overlap,
        head_dim=HEAD_DIM,
        rope_head_dim=ROPE_HEAD_DIM,
        norm_eps=NORM_EPS,
        compress_kv=compress_kv_kernel,
        compress_positions=compress_positions,
        compress_slot_mapping=compress_slot_mapping,
        compress_block_size=BLOCK_SIZE,
        state=state,
        state_slot_mapping=state_slot_mapping,
        state_block_table=state_block_table,
        state_block_size=STATE_BLOCK_SIZE,
        do_rotate=do_rotate,
    )
    torch.npu.synchronize()

    # 8. per-request reference + compare.
    # slot = flat row id (block*BLOCK_SIZE + offsetInBlock): physical row (slot//BLOCK_SIZE)*(BLOCK_SIZE+1)
    # + slot%BLOCK_SIZE in the pitched flat view. Host-built (NPU int arithmetic emits a warning).
    slot_rows = torch.tensor(
        [(s // BLOCK_SIZE) * (BLOCK_SIZE + 1) + s % BLOCK_SIZE for s in compress_slot_mapping_l],
        dtype=torch.int64,
    )
    out_all = compress_kv_kernel.as_strided((max_blocks * (BLOCK_SIZE + 1), HEAD_DIM), (HEAD_DIM, 1)).index_select(
        0, slot_rows
    )

    ws_out = weightedSum  # norope compares this
    block_base = 0
    off = 0
    for oi, (orig, ql, c) in enumerate(ordered):
        n_b = n_blocks_per_req[oi]
        cmp_conf = f"ratio={ratio} overlap={overlap} dtype={test_dtype} req={oi} qlen={ql} cached={c}"
        if ql > 1 and c == 0:  # fresh prefill
            if freqs_none:
                ref = reference_one_request_norope(
                    chunk_kv[oi], chunk_score[oi], ape, norm_w, ratio, overlap, HEAD_DIM, NORM_EPS, test_dtype
                )
                out = ws_out[block_base : block_base + n_b].to(ref.dtype)
                check_close(
                    f"weightedSum_norope ({name})", ref, out, f"kernel weightedSum (freqs=None) vs ref; {cmp_conf}"
                )
            else:
                rb, st_rows = reference_one_request(
                    chunk_kv[oi],
                    chunk_score[oi],
                    ape,
                    norm_w,
                    freqs_cis,
                    ratio,
                    overlap,
                    HEAD_DIM,
                    ROPE_HEAD_DIM,
                    NORM_EPS,
                    test_dtype,
                    do_rotate,
                )
                out = out_all[block_base : block_base + n_b].to(rb.dtype)
                check_close(
                    f"compress_kv ({name})", rb, out, f"kernel compress_kv vs ref (norm+rope+cache); {cmp_conf}"
                )
                # verify state spill (STRICT — bit-exact kv/score+ape copies).
                remainder = ql % ratio
                cutoff = ql - remainder
                offset = ratio if overlap else 0
                spilled = []
                if overlap and cutoff >= ratio:
                    for k in range(ratio):
                        spilled.append((off + cutoff - ratio + k, k))
                if remainder > 0:
                    for k in range(remainder):
                        spilled.append((off + cutoff + k, offset + k))
                if spilled:
                    ref_slot_ids = torch.tensor([s for _, s in spilled], dtype=torch.int64)
                    ssm = state_slot_mapping.cpu().tolist()
                    phys = torch.tensor([state_phys(oi, ssm[t]) for t, _ in spilled], dtype=torch.int64)
                    got = state_flat[phys].to(torch.float32)
                    exp = st_rows[ref_slot_ids].to(torch.float32)
                    check_close(
                        f"state ({name}) req={oi} slots={len(spilled)}",
                        exp,
                        got,
                        f"kernel state[table-resolved] vs ref state_rows; {cmp_conf}",
                        atol=STRICT_ATOL,
                        rtol=STRICT_RTOL,
                    )
        elif ql > 1 and c > 0:  # continuation chunk
            rb = cont_ref_blocks[oi]
            ref_slice = rb[c // ratio : c // ratio + n_b]
            out = out_all[block_base : block_base + n_b].to(ref_slice.dtype)
            check_close(
                f"compress_kv_cont ({name})",
                ref_slice,
                out,
                f"kernel cont-chunk compress_kv vs ref[c//ratio:]; {cmp_conf}",
            )
        else:  # decode
            p = c
            # host-built index (NPU int arithmetic emits a torch_npu warning)
            phys = torch.tensor([state_phys(oi, pp) for pp in range(p + 1)], dtype=torch.int64)
            sr = state_flat[phys]
            ref = reference_decode_compress(
                sr, norm_w, freqs_cis, ratio, overlap, HEAD_DIM, ROPE_HEAD_DIM, NORM_EPS, test_dtype, p
            )
            if n_b >= 1:  # compress position: 1 block written
                out = out_all[block_base].to(ref.dtype)  # [head_dim], 1-D (matches ref)
                # ref is always .float() here (see grid_tolerances) — resolve bounds by grid dtype.
                dec_atol, dec_rtol = grid_tolerances(test_dtype)
                check_close(
                    f"compress_kv_decode ({name})",
                    ref,
                    out,
                    f"kernel decode compress_kv vs ref; {cmp_conf}",
                    atol=dec_atol,
                    rtol=dec_rtol,
                )
        block_base += n_b
        off += ql

    # Optional debug dump (XLITE_DUMP_CKV) for post-mortem comparison; unconditional
    # because pytest reports mismatches itself.
    ckv_dump = os.environ.get("XLITE_DUMP_CKV")
    if ckv_dump:
        compress_kv = torch.zeros(max_blocks, BLOCK_SIZE, 1, HEAD_DIM, dtype=test_dtype)
        compress_kv.copy_(compress_kv_kernel)
        torch.save({"compress_kv": compress_kv.cpu(), "state": state.cpu(), "weightedSum": weightedSum.cpu()}, ckv_dump)

    # 9. C8-mode equivalence (bf16 only): re-run with compress_kv=None (the rope tail
    #    writes weightedSum in place) + quant_cache_c8 into int8/fp16 caches. In-place
    #    rows must equal the paged rows bit-exactly; do_rotate excluded (c8 drops the scale).
    if flags.get("c8_quant") and test_dtype == torch.bfloat16 and not do_rotate and not freqs_none:
        capacity = max(n_total_blocks, 1)
        ws_c8 = torch.zeros(n_total_blocks, HEAD_DIM, dtype=torch.bfloat16)
        k8_pool = torch.full((capacity * HEAD_DIM,), K8_FILL, dtype=torch.int8)
        k16_pool = torch.full((capacity,), K16_FILL, dtype=torch.float16)
        torch.npu.synchronize()
        compressor(
            runtime,
            kv,
            score,
            ape=ape,
            norm=norm_w,
            freqs=freqs_cis,
            weighted_sum=ws_c8,
            query_start_loc=query_start_loc,
            query_lens=query_lens_t,
            cached_lens=cached_lens_t,
            batch=batch,
            n_total_blocks=n_total_blocks,
            ratio=ratio,
            overlap=overlap,
            head_dim=HEAD_DIM,
            rope_head_dim=ROPE_HEAD_DIM,
            norm_eps=NORM_EPS,
            compress_kv=None,
            compress_positions=compress_positions,
            compress_slot_mapping=compress_slot_mapping,
            compress_block_size=BLOCK_SIZE,
            state=state,
            state_slot_mapping=state_slot_mapping,
            state_block_table=state_block_table,
            state_block_size=STATE_BLOCK_SIZE,
        )
        torch.npu.synchronize()
        # One block covering the whole pool keeps the dense flat addressing.
        quant_cache_c8(runtime, ws_c8, compress_slot_mapping, k8_pool, k16_pool, capacity)
        torch.npu.synchronize()

        # The c8 launch re-runs the spill with identical inputs, so state is unchanged.
        torch.testing.assert_close(
            ws_c8,
            out_all,
            rtol=0,
            atol=0,
            msg=f"c8 weightedSum ({name}): in-place rope rows == paged rows",
        )

        # CPU-side index (pools are pulled to CPU; NPU indices are invalid on CPU tensors).
        written = compress_slot_mapping.cpu().to(torch.int64)
        k8_pool_cpu = k8_pool.cpu()
        k16_pool_cpu = k16_pool.cpu()
        untouched = torch.ones(capacity, dtype=torch.bool, device="cpu")
        untouched[written] = False
        assert bool((k8_pool_cpu.view(-1, HEAD_DIM)[untouched] == K8_FILL).all()), (name, "c8 k8 canary")
        assert bool((k16_pool_cpu[untouched] == K16_FILL).all()), (name, "c8 k16 canary")
        rows = out_all.float().cpu()
        amax = rows.abs().amax(-1)
        scale = amax * (1.0 / QUANT_MAX_C8)
        normalized = rows * torch.where(scale == 0, 0, scale.reciprocal())[:, None]
        expected_k8 = normalized.round().to(torch.int8)
        torch.testing.assert_close(k16_pool_cpu[written], scale.half(), rtol=0, atol=0, msg=f"c8 fp16 scale ({name})")
        torch.testing.assert_close(
            k8_pool_cpu.view(-1, HEAD_DIM)[written],
            expected_k8,
            atol=1,
            rtol=1 / 128,
            msg=f"c8 int8 rows ({name})",
        )


def run_decode_test(runtime, name, ratio, overlap, test_dtype, ape_enabled=True, n_compress=1, n_decode_reqs=1):
    """Decode branch: a prefill fills the streaming state window, then per-step
    decode launches (qLen==1) accumulate tokens; the step where
    (pos+1)%ratio==0 compresses the window (weighted-sum + norm + rope + cache).
    Both non-compress and compress steps verified. State rows are addressed by
    ABSOLUTE token position, so nothing is slid: the window a compress step
    assembles is the state rows [T-mergeSize, T), T = pos+1, read in place.
    ratio=128 (overlap==0) exercises the kernel's channel-sliced tiled path.

    ``ape_enabled=False`` passes ``ape=None``, exercising the ``ape == nullptr``
    decode paths (raw score staged via copy instead of vadd).

    ``n_compress`` (default 1): each decode request runs ``n_compress*ratio``
    decode steps, triggering ``n_compress`` compress points. n_compress>1
    exercises repeated window slides + repeated compress_kv writes on the same
    request (long decode stream).

    ``n_decode_reqs`` (default 1): multiple decode requests (batch =
    n_decode_reqs) share one compressor() per step. Each request starts from a
    distinct cached_len offset so their compress points interleave. Exercises the
    cross-core barrier (KERNEL_TASK_TYPE_DEFAULT + ffts_cross_core_sync) under
    multiple concurrent decode requests — the multi-decode-req stability path.
    """
    coff = 1 + overlap
    full_dim = coff * HEAD_DIM
    n_steps = n_compress * ratio
    batch = n_decode_reqs
    torch.set_default_dtype(test_dtype)
    torch.manual_seed(7)
    # ql_b = ratio*(4+b): a multiple of ratio, so the overlap spill window [ql_b-ratio,
    # ql_b) aligns with the first decode compress's front half and prefill runs clean
    # with cached_lens=0 (prefill overlap underflows when cachedLens%ratio!=0).
    ql_b = [ratio * (4 + b) for b in range(batch)]
    n_pf_blocks = sum(q // ratio for q in ql_b)  # prefill compressed blocks
    kv_list = [(torch.randn(q, full_dim, dtype=torch.float32) / 10).contiguous() for q in ql_b]
    score_list = [(torch.randn(q, full_dim, dtype=torch.float32) / 10).contiguous() for q in ql_b]
    kv = torch.cat(kv_list, dim=0)
    score = torch.cat(score_list, dim=0)
    ape = (torch.randn(ratio, full_dim, dtype=torch.float32) / 10) if ape_enabled else None
    norm_w = torch.randn(HEAD_DIM, dtype=test_dtype) / 10
    # cached_lens=0 for prefill; decode steps advance it via cl_d (nonzero, handled).
    cached_lens = torch.zeros(batch, dtype=torch.int32)
    query_start_loc = torch.zeros(batch, dtype=torch.int32)
    acc = 0
    for b in range(batch):
        query_start_loc[b] = acc
        acc += ql_b[b]
    query_lens_t = torch.tensor(ql_b, dtype=torch.int32)
    # compress_kv covers prefill blocks + each req's n_compress compress rows.
    max_compress_slots = n_pf_blocks + batch * n_compress
    compress_kv = torch.zeros(max(max_compress_slots, BLOCK_SIZE), BLOCK_SIZE, 1, HEAD_DIM, dtype=test_dtype)
    # prefill compress tables: contiguous slots, request-local rope pos j*ratio.
    compress_slot_mapping = torch.zeros(n_pf_blocks, dtype=torch.int32)
    compress_positions = torch.zeros(n_pf_blocks, dtype=torch.int64)
    g = 0
    for b in range(batch):
        nb_b = ql_b[b] // ratio
        for j in range(nb_b):
            compress_slot_mapping[g] = g
            compress_positions[g] = j * ratio
            g += 1
    max_ql = max(ql_b)
    freqs_cis = precompute_freqs_cis(ROPE_HEAD_DIM, max_ql + n_steps + ratio, ROPE_THETA)
    weightedSum = torch.zeros(n_pf_blocks, HEAD_DIM, dtype=test_dtype)
    # state rows are indexed by ABSOLUTE token position; block 0 is reserved (sentinel).
    # build_paged_state fills the prefill spill mapping (prefill reqs only); decode-step
    # token rows are addressed by absolute pos, not slot mapping.
    max_pos = max_ql + n_steps + ratio
    state_blocks_per_req = max(1, (max_pos + STATE_BLOCK_SIZE - 1) // STATE_BLOCK_SIZE)
    state, state_block_table, state_slot_mapping = build_paged_state(
        full_dim, batch, max_pos, sum(ql_b), ql_b, ratio, overlap
    )
    torch.npu.synchronize()
    compressor(
        runtime,
        kv,
        score,
        ape=ape,
        norm=norm_w,
        freqs=freqs_cis,
        weighted_sum=weightedSum,
        query_start_loc=query_start_loc,
        query_lens=query_lens_t,
        cached_lens=cached_lens,
        batch=batch,
        n_total_blocks=n_pf_blocks,
        ratio=ratio,
        overlap=overlap,
        head_dim=HEAD_DIM,
        rope_head_dim=ROPE_HEAD_DIM,
        norm_eps=NORM_EPS,
        compress_kv=compress_kv,
        compress_positions=compress_positions,
        compress_slot_mapping=compress_slot_mapping,
        compress_block_size=BLOCK_SIZE,
        state=state,
        state_slot_mapping=state_slot_mapping,
        state_block_table=state_block_table,
        state_block_size=STATE_BLOCK_SIZE,
    )
    torch.npu.synchronize()

    ape_cpu = ape.cpu() if ape is not None else None

    def dstate_row(req, p):
        """Physical row index of absolute position ``p`` for request ``req``:
        column p // STATE_BLOCK_SIZE, row p % STATE_BLOCK_SIZE (via the req's
        block-table row)."""
        blk = 1 + req * state_blocks_per_req + p // STATE_BLOCK_SIZE
        return blk * STATE_BLOCK_SIZE + p % STATE_BLOCK_SIZE

    # each request owns a DISTINCT compress_kv slot range so concurrent compresses in
    # one launch (cross-core barrier) land in separate slots.
    cur_cached = list(ql_b)  # post-prefill: cached = ql_b
    next_compress_row = [n_pf_blocks + b * n_compress for b in range(batch)]
    # Each step writes every request's token row at its (request-local) pos;
    # the compress step reads that request's window [T-mergeSize, T).
    for step in range(n_steps):
        tok_kv = (torch.randn(1, full_dim, dtype=torch.float32) / 10).contiguous()
        tok_sc = (torch.randn(1, full_dim, dtype=torch.float32) / 10).contiguous()
        # pos = the absolute position this step WRITES (= cachedLens passed to the
        # kernel; kernel writes the token at state row `pos`, compresses when
        # (pos+1)%ratio==0). Shared token stream: correctness is per-request.
        pos_list = [cur_cached[b] for b in range(batch)]
        compress_flags = [(p + 1) % ratio == 0 for p in pos_list]
        n_compress_this = sum(compress_flags)
        nb = n_compress_this
        if n_compress_this > 0:
            cs_d = torch.tensor([next_compress_row[b] for b in range(batch) if compress_flags[b]], dtype=torch.int32)
            cp_d = torch.tensor([pos_list[b] + 1 - ratio for b in range(batch) if compress_flags[b]], dtype=torch.int64)
        else:
            cs_d = torch.zeros(0, dtype=torch.int32)
            cp_d = torch.zeros(0, dtype=torch.int64)
        ws_d = torch.zeros(nb, HEAD_DIM, dtype=test_dtype)
        # shared single decode token at gmKv row 0; every request reads it.
        qsl_d = torch.zeros(batch, dtype=torch.int32)
        qlt_d = torch.ones(batch, dtype=torch.int32)
        cl_d = torch.tensor(pos_list, dtype=torch.int32)
        # decode ignores stateSlotMapping (rows come from absolute positions).
        ssm_d = torch.zeros(batch, dtype=torch.int32)
        torch.npu.synchronize()
        compressor(
            runtime,
            tok_kv,
            tok_sc,
            ape=ape,
            norm=norm_w,
            freqs=freqs_cis,
            weighted_sum=ws_d,
            query_start_loc=qsl_d,
            query_lens=qlt_d,
            cached_lens=cl_d,
            batch=batch,
            n_total_blocks=nb,
            ratio=ratio,
            overlap=overlap,
            head_dim=HEAD_DIM,
            rope_head_dim=ROPE_HEAD_DIM,
            norm_eps=NORM_EPS,
            compress_kv=compress_kv,
            compress_positions=cp_d,
            compress_slot_mapping=cs_d,
            compress_block_size=BLOCK_SIZE,
            state=state,
            state_slot_mapping=ssm_d,
            state_block_table=state_block_table,
            state_block_size=STATE_BLOCK_SIZE,
        )
        torch.npu.synchronize()

        state_cpu = state.cpu().view(-1, 2 * full_dim)
        tok_kv_cpu = tok_kv.cpu()[0]
        tok_sc_cpu = tok_sc.cpu()[0]
        for b in range(batch):
            pos = pos_list[b]
            compressing = compress_flags[b]
            row = pos % ratio
            sc_ape = tok_sc_cpu + (ape_cpu[row] if ape_cpu is not None else 0)
            if not compressing:
                got = state_cpu[dstate_row(b, pos)]
                check_close(
                    f"decode state kv ({name}) req={b} pos={pos}",
                    tok_kv_cpu,
                    got[:full_dim],
                    f"state row [{pos}] kv; ratio={ratio} overlap={overlap} dtype={test_dtype}",
                    atol=STRICT_ATOL,
                    rtol=STRICT_RTOL,
                )
                check_close(
                    f"decode state score ({name}) req={b} pos={pos}",
                    sc_ape,
                    got[full_dim:],
                    f"state row [{pos}] == score+ape[{row}]; ratio={ratio} overlap={overlap} dtype={test_dtype}",
                    atol=STRICT_ATOL,
                    rtol=STRICT_RTOL,
                )
            else:
                # reference_decode_compress handles has_history both ways; the bStart=0
                # first-window case is covered by run_decode_first_window_test.
                st_now = state.view(-1, 2 * full_dim)
                # host-built index (NPU int arithmetic emits a torch_npu warning)
                phys = torch.tensor([dstate_row(b, pp) for pp in range(pos + 1)], dtype=torch.int64)
                sr = st_now[phys]
                ref = reference_decode_compress(
                    sr, norm_w, freqs_cis, ratio, overlap, HEAD_DIM, ROPE_HEAD_DIM, NORM_EPS, test_dtype, pos
                )
                slot = next_compress_row[b]
                got = compress_kv.view(-1, HEAD_DIM)[slot].float()
                # ref is always .float() (see grid_tolerances); 2B rows keep the loose bounds.
                dec_atol, dec_rtol = grid_tolerances(test_dtype)
                check_close(
                    f"decode compress ({name}) req={b} pos={pos}",
                    ref,
                    got,
                    f"compress_kv[slot={slot}] == weighted-sum+norm+rope of assembled "
                    f"window; ratio={ratio} overlap={overlap} dtype={test_dtype}",
                    atol=dec_atol,
                    rtol=dec_rtol,
                )
                next_compress_row[b] += 1
            cur_cached[b] = pos + 1  # advance to next position to write
    ckv_dump = os.environ.get("XLITE_DUMP_CKV")
    if ckv_dump:
        torch.save({"compress_kv": compress_kv.cpu(), "state": state.cpu(), "weightedSum": weightedSum.cpu()}, ckv_dump)


def reference_decode_compress(
    state_rows, norm_w, freqs_cis, ratio, overlap, head_dim, rope_head_dim, norm_eps, test_dtype, pos
):
    """Pure-torch reference for ONE decode compress step at absolute position
    ``pos`` ((pos+1) % ratio == 0). ``state_rows[p]`` holds [kv|score+ape] for
    absolute position p (pre-filled by prior steps, ape already baked into the
    score half — no ``ape`` arg). Returns ``[head_dim]`` post weighted-sum +
    RMSNorm + rotary (mirrors the unified compressor compress path).
    """
    full_dim = (1 + overlap) * head_dim
    win_base = pos + 1 - ratio  # window start T-ratio
    has_history = (pos + 1) >= 2 * ratio
    if overlap:
        # front [0,ratio) = prev window's [:head_dim] (first window padded 0/-inf),
        # back [ratio,2*ratio) = this window's [head_dim:].
        back = state_rows[win_base : win_base + ratio]
        if has_history:
            front = state_rows[win_base - ratio : win_base]
            kv_rows = torch.cat([front[:, :head_dim], back[:, head_dim:full_dim]], dim=0)
            sc_rows = torch.cat([front[:, full_dim : full_dim + head_dim], back[:, full_dim + head_dim :]], dim=0)
        else:
            kv_rows = torch.cat([torch.zeros(ratio, head_dim, dtype=torch.float32), back[:, head_dim:full_dim]], dim=0)
            sc_rows = torch.cat(
                [torch.full((ratio, head_dim), float("-inf"), dtype=torch.float32), back[:, full_dim + head_dim :]],
                dim=0,
            )
    else:
        win = state_rows[win_base : win_base + ratio]
        kv_rows = win[:, :full_dim]  # [merge_size, head_dim]
        sc_rows = win[:, full_dim:]  # [merge_size, head_dim]
    w = (kv_rows * sc_rows.softmax(dim=0)).sum(dim=0)
    # mirror the kernel's bf16 round of the weighted sum before norm.
    w = w.to(test_dtype).float()
    var = w.pow(2).mean()
    wn = (w * torch.rsqrt(var + norm_eps)) * norm_w.float()
    # interleaved rope (matches apply_rotary_emb), pos = pos + 1 - ratio.
    xc = torch.view_as_complex(wn[-rope_head_dim:].unflatten(-1, (-1, 2)))
    fc_row = freqs_cis[pos + 1 - ratio]
    yr = torch.view_as_real(xc * fc_row)
    ref = wn.clone()
    ref[-rope_head_dim:] = yr.flatten(-2).flatten()
    return ref.to(test_dtype).float()


def run_decode_first_window_test(runtime, name, ratio, overlap, test_dtype, ape_enabled=True):
    """Regression: decode compress at the FIRST-EVER window (no predecessor).

    A short prefill (qlen = ratio-1 < ratio) compresses NOTHING and spills
    `ratio-1` tokens to state. Then decode steps run in sequence:

    1. pos = ratio-1   — first compress point (bStart = 0, noPredecessor = true,
       cachedLen = ratio-1 ∈ (0, ratio)): the front half is padded, not loaded.
       Reference uses reference_decode_compress (has_history=false → front
       padded 0/-inf).
    2. pos = ratio, ratio+1, ..., 2*ratio-2 — non-compress decode steps that fill
       the SECOND compress window's back half [ratio, 2*ratio) with real tokens.
       (A gap here leaves zero state rows in the window — an unrealistic scenario
       that perturbs the ape softmax weights and can masquerade as a divergence.)
    3. pos = 2*ratio-1 — second compress point (bStart = ratio, has_history=true);
       front half read from the previous window's state rows (NOT padded), back
       half fully populated by step 2.

    The prefill spill (state[0..ratio-2] == [kv|score+ape]) is verified BEFORE the
    decode compress, so a wrong spill cannot make ref and got agree on garbage
    (false PASS). Each decode step's token-state write is verified too.

    Only meaningful for overlap (front/back split): ratio=4 overlap=1.
    """
    coff = 1 + overlap
    full_dim = coff * HEAD_DIM
    batch = 1
    ql_b = ratio - 1  # < ratio: prefill produces 0 blocks
    torch.set_default_dtype(test_dtype)
    torch.manual_seed(7)
    kv = (torch.randn(ql_b, full_dim, dtype=torch.float32) / 10).contiguous()
    score = (torch.randn(ql_b, full_dim, dtype=torch.float32) / 10).contiguous()
    ape = (torch.randn(ratio, full_dim, dtype=torch.float32) / 10) if ape_enabled else None
    norm_w = torch.randn(HEAD_DIM, dtype=test_dtype) / 10
    cached_lens = torch.zeros(batch, dtype=torch.int32)
    query_start_loc = torch.zeros(batch, dtype=torch.int32)
    query_lens_t = torch.tensor([ql_b], dtype=torch.int32)
    compress_kv = torch.zeros(BLOCK_SIZE, BLOCK_SIZE, 1, HEAD_DIM, dtype=test_dtype)
    compress_slot_mapping = torch.zeros(0, dtype=torch.int32)  # prefill: 0 blocks
    compress_positions = torch.zeros(0, dtype=torch.int64)  # prefill: 0 blocks
    freqs_cis = precompute_freqs_cis(ROPE_HEAD_DIM, 2 * ratio, ROPE_THETA)
    weightedSum = torch.zeros(0, HEAD_DIM, dtype=test_dtype)
    # ql_b=ratio-1 < ratio so cutoff=0: only the remainder [0, ql_b) spills to abs pos
    # 0..ql_b-1 — build_paged_state reproduces this.
    max_pos = 2 * ratio
    state_blocks_per_req = max(1, (max_pos + STATE_BLOCK_SIZE - 1) // STATE_BLOCK_SIZE)
    state, state_block_table, state_slot_mapping = build_paged_state(
        full_dim, batch, max_pos, ql_b, [ql_b], ratio, overlap
    )
    # control tensors are built on the default NPU stream; compressor launches on
    # runtime.stream. Without a sync the kernel reads stale/unmapped rows (collapse to
    # slot 0, a false "spill bug") or the vector core faults (507035).
    torch.npu.synchronize()
    compressor(
        runtime,
        kv,
        score,
        ape=ape,
        norm=norm_w,
        freqs=freqs_cis,
        weighted_sum=weightedSum,
        query_start_loc=query_start_loc,
        query_lens=query_lens_t,
        cached_lens=cached_lens,
        batch=batch,
        n_total_blocks=0,
        ratio=ratio,
        overlap=overlap,
        head_dim=HEAD_DIM,
        rope_head_dim=ROPE_HEAD_DIM,
        norm_eps=NORM_EPS,
        compress_kv=compress_kv,
        compress_positions=compress_positions,
        compress_slot_mapping=compress_slot_mapping,
        compress_block_size=BLOCK_SIZE,
        state=state,
        state_slot_mapping=state_slot_mapping,
        state_block_table=state_block_table,
        state_block_size=STATE_BLOCK_SIZE,
    )
    torch.npu.synchronize()

    def dstate_row(req, p):
        blk = 1 + req * state_blocks_per_req + p // STATE_BLOCK_SIZE
        return blk * STATE_BLOCK_SIZE + p % STATE_BLOCK_SIZE

    st = state.view(-1, 2 * full_dim)

    def check_token_state(pos, tok_kv, tok_sc):
        row = pos % ratio
        exp_kv = tok_kv[0]
        exp_sc = tok_sc[0] + (ape[row] if ape is not None else 0)
        got = st[dstate_row(0, pos)]
        check_close(
            f"first-window decode state kv ({name}) pos={pos}",
            exp_kv,
            got[:full_dim],
            f"state[{pos}] kv; ratio={ratio} overlap={overlap} dtype={test_dtype}",
            atol=STRICT_ATOL,
            rtol=STRICT_RTOL,
        )
        check_close(
            f"first-window decode state score ({name}) pos={pos}",
            exp_sc,
            got[full_dim:],
            f"state[{pos}] == score+ape[{row}]; ratio={ratio} overlap={overlap} dtype={test_dtype}",
            atol=STRICT_ATOL,
            rtol=STRICT_RTOL,
        )

    def decode_step(pos, compress, slot):
        tok_kv = (torch.randn(1, full_dim, dtype=torch.float32) / 10).contiguous()
        tok_sc = (torch.randn(1, full_dim, dtype=torch.float32) / 10).contiguous()
        nb = 1 if compress else 0
        cs_d = torch.tensor([slot], dtype=torch.int32) if compress else torch.zeros(0, dtype=torch.int32)
        cp_d = torch.tensor([pos + 1 - ratio], dtype=torch.int64) if compress else torch.zeros(0, dtype=torch.int64)
        ws_d = torch.zeros(nb, HEAD_DIM, dtype=test_dtype)
        qsl_d = torch.zeros(batch, dtype=torch.int32)
        qlt_d = torch.ones(batch, dtype=torch.int32)
        cl_d = torch.tensor([pos], dtype=torch.int32)
        ssm_d = torch.zeros(batch, dtype=torch.int32)
        torch.npu.synchronize()
        compressor(
            runtime,
            tok_kv,
            tok_sc,
            ape=ape,
            norm=norm_w,
            freqs=freqs_cis,
            weighted_sum=ws_d,
            query_start_loc=qsl_d,
            query_lens=qlt_d,
            cached_lens=cl_d,
            batch=batch,
            n_total_blocks=nb,
            ratio=ratio,
            overlap=overlap,
            head_dim=HEAD_DIM,
            rope_head_dim=ROPE_HEAD_DIM,
            norm_eps=NORM_EPS,
            compress_kv=compress_kv,
            compress_positions=cp_d,
            compress_slot_mapping=cs_d,
            compress_block_size=BLOCK_SIZE,
            state=state,
            state_slot_mapping=ssm_d,
            state_block_table=state_block_table,
            state_block_size=STATE_BLOCK_SIZE,
        )
        torch.npu.synchronize()
        check_token_state(pos, tok_kv, tok_sc)
        if not compress:
            return
        # state now includes the decode token at pos (written in this launch).
        sr = torch.stack([st[dstate_row(0, p)] for p in range(pos + 1)])
        ref = reference_decode_compress(
            sr, norm_w, freqs_cis, ratio, overlap, HEAD_DIM, ROPE_HEAD_DIM, NORM_EPS, test_dtype, pos
        )
        got = compress_kv.view(-1, HEAD_DIM)[slot].float()
        has_history = (pos + 1) >= 2 * ratio
        tag = "second" if has_history else "first-window"
        front = "prev window" if has_history else "padded 0/-inf"
        # ref is always .float() here (see grid_tolerances).
        fw_atol, fw_rtol = grid_tolerances(test_dtype)
        check_close(
            f"{tag} decode compress ({name}) pos={pos}",
            ref,
            got,
            f"compress_kv[{slot}] == reference (front {front}); ratio={ratio} overlap={overlap} dtype={test_dtype}",
            atol=fw_atol,
            rtol=fw_rtol,
        )

    # verify the prefill spill BEFORE any decode: a wrong spill would make ref and got
    # agree on garbage downstream (false PASS).
    for k in range(ql_b):
        exp_kv = kv[k]
        exp_sc = score[k] + (ape[k] if ape is not None else 0)
        got = st[dstate_row(0, k)]
        check_close(
            f"first-window prefill spill kv ({name}) abs_pos={k}",
            exp_kv,
            got[:full_dim],
            "state abs_pos kv",
            atol=STRICT_ATOL,
            rtol=STRICT_RTOL,
        )
        check_close(
            f"first-window prefill spill score ({name}) abs_pos={k}",
            exp_sc,
            got[full_dim:],
            "state abs_pos score+ape",
            atol=STRICT_ATOL,
            rtol=STRICT_RTOL,
        )

    # ---- step 1: first compress, pos=ratio-1 (bStart=0, noPredecessor) ----
    decode_step(ratio - 1, compress=True, slot=0)
    # ---- step 2: fill the second window's back half [ratio, 2*ratio) with real tokens ----
    for fill_pos in range(ratio, 2 * ratio - 1):
        decode_step(fill_pos, compress=False, slot=0)
    # ---- step 3: second compress, pos=2*ratio-1 (bStart=ratio, has_history) ----
    decode_step(2 * ratio - 1, compress=True, slot=1)


def run_ring_state_wrap_test(runtime, name, ratio, overlap, test_dtype):
    """Ring state cache (maxStateBlocks==1, one page per request) + decode at
    pos >= STATE_BLOCK_SIZE: covers the state_block_id wraparound fix.

    With a single page per request, a slot/stateBlockSize column past the page
    end indexes into the next request's (OOB). batch=2 makes
    a cross-request write detectable: pre-fill each page with a distinct
    sentinel, decode both requests at pos=128 (the block-size boundary), and
    assert each token lands in its OWN page (row 0) — not the neighbor's.
    Pure decode (qLen==1), non-compress step (n_total_blocks==0): spill skips
    qLen==1, so only compressor_decode_token_state writes (at absolute pos).
    """
    full_dim = (1 + overlap) * HEAD_DIM
    batch = 2
    pos = STATE_BLOCK_SIZE  # 128: wraparound boundary (slot >= stateBlockSize)
    torch.set_default_dtype(test_dtype)
    torch.manual_seed(31)
    kv = (torch.randn(batch, full_dim, dtype=torch.float32) / 10).contiguous()
    score = (torch.randn(batch, full_dim, dtype=torch.float32) / 10).contiguous()
    norm_w = torch.randn(HEAD_DIM, dtype=test_dtype) / 10
    freqs_cis = precompute_freqs_cis(ROPE_HEAD_DIM, pos + ratio, ROPE_THETA)
    # ring state: [batch, 1] table (maxStateBlocks==1); block 0 reserved sentinel.
    n_blocks = 1 + batch
    state = torch.zeros(n_blocks, STATE_BLOCK_SIZE, 1, 2 * full_dim, dtype=torch.float32)
    # distinct sentinel per (block, row): row r of block b = b*1000 + r
    idx = torch.arange(STATE_BLOCK_SIZE, dtype=torch.float32).unsqueeze(-1)
    for blk in range(1, n_blocks):
        state[blk, :, 0, :] = (blk * 1000.0) + idx
    state_block_table = torch.tensor([[1], [2]], dtype=torch.int32)
    query_start_loc = torch.tensor([0, 1], dtype=torch.int32)
    query_lens = torch.ones(batch, dtype=torch.int32)
    cached_lens = torch.tensor([pos, pos], dtype=torch.int32)
    compress_kv = torch.zeros(BLOCK_SIZE, BLOCK_SIZE, 1, HEAD_DIM, dtype=test_dtype)
    compress_positions = torch.zeros(0, dtype=torch.int64)
    compress_slot_mapping = torch.zeros(0, dtype=torch.int32)
    weighted_sum = torch.zeros(0, HEAD_DIM, dtype=test_dtype)
    state_slot_mapping = torch.zeros(batch, dtype=torch.int32)  # unused (spill skips qLen==1)
    torch.npu.synchronize()
    compressor(
        runtime,
        kv,
        score,
        ape=None,
        norm=norm_w,
        freqs=freqs_cis,
        weighted_sum=weighted_sum,
        query_start_loc=query_start_loc,
        query_lens=query_lens,
        cached_lens=cached_lens,
        batch=batch,
        n_total_blocks=0,
        ratio=ratio,
        overlap=overlap,
        head_dim=HEAD_DIM,
        rope_head_dim=ROPE_HEAD_DIM,
        norm_eps=NORM_EPS,
        compress_kv=compress_kv,
        compress_positions=compress_positions,
        compress_slot_mapping=compress_slot_mapping,
        compress_block_size=BLOCK_SIZE,
        state=state,
        state_slot_mapping=state_slot_mapping,
        state_block_table=state_block_table,
        state_block_size=STATE_BLOCK_SIZE,
    )
    torch.npu.synchronize()

    st = state.view(n_blocks * STATE_BLOCK_SIZE, 2 * full_dim)
    b1r0 = 1 * STATE_BLOCK_SIZE  # block 1, row 0 (req0's own page)
    b2r0 = 2 * STATE_BLOCK_SIZE  # block 2, row 0 (req1's own page)
    exp0 = torch.cat([kv[0], score[0]])  # req0's [kv | score]
    exp1 = torch.cat([kv[1], score[1]])  # req1's [kv | score]
    check_close(
        f"ring-wrap ({name}) req0",
        exp0,
        st[b1r0],
        "token in own page (block1 row0)",
        atol=STRICT_ATOL,
        rtol=STRICT_RTOL,
    )
    check_close(
        f"ring-wrap ({name}) req1",
        exp1,
        st[b2r0],
        "token in own page (block2 row0)",
        atol=STRICT_ATOL,
        rtol=STRICT_RTOL,
    )
    # cross-contamination: req0's token must NOT appear in req1's page.
    assert not torch.allclose(st[b2r0], exp0, atol=STRICT_ATOL, rtol=STRICT_RTOL), (
        f"ring-wrap ({name}) cross-contamination: req0 token clobbered req1's page"
    )
    # sentinel row 1 unchanged (only row 0 written); distinct per page, so cross-page
    # miswrites are detectable here too.
    torch.testing.assert_close(
        st[b1r0 + 1].cpu(),
        torch.full((2 * full_dim,), 1001.0, dtype=torch.float32, device="cpu"),
        atol=STRICT_ATOL,
        rtol=STRICT_RTOL,
        msg=f"ring-wrap ({name}) req0 sentinel: non-target row clobbered",
    )
    torch.testing.assert_close(
        st[b2r0 + 1].cpu(),
        torch.full((2 * full_dim,), 2001.0, dtype=torch.float32, device="cpu"),
        atol=STRICT_ATOL,
        rtol=STRICT_RTOL,
        msg=f"ring-wrap ({name}) req1 sentinel: non-target row clobbered",
    )


def test_compressor_compresskv_fp32_contract(runtime):
    """fp32 compress_kv end-to-end + pairing contract (issue #42).

    The kernel instantiation follows compress_kv.dtype and its write side
    (dtype conversion + the head_dim*sizeof(Dtype) row write-back) treats BOTH
    weighted_sum and compress_kv as that dtype; a 4B write-back crossing 2B
    weighted_sum rows silently corrupts them, so mismatched pairings must be
    rejected at the host.

    Case 1 (positive): one ratio-2 fresh-prefill block (n_total_blocks=1) run
    fully in fp32, compared against the torch reference (weighted-sum + RMSNorm
    + rotary).
    Case 2 (negative): fp32 or fp16 compress_kv + bf16 weighted_sum rejected
    before any launch (no device touch; the stream stays usable).
    """
    ratio, overlap = 2, 0
    full_dim = (1 + overlap) * HEAD_DIM
    torch.manual_seed(42)
    with torch.device("npu"):
        kv = (torch.randn(ratio, full_dim, dtype=torch.float32) / 10).contiguous()
        score = (torch.randn(ratio, full_dim, dtype=torch.float32) / 10).contiguous()
        ape = (torch.randn(ratio, full_dim, dtype=torch.float32) / 10).contiguous()
        norm_w = torch.randn(HEAD_DIM, dtype=torch.float32) / 10
        weighted_sum = torch.zeros(1, HEAD_DIM, dtype=torch.float32)
        query_start_loc = torch.zeros(1, dtype=torch.int32)
        query_lens = torch.tensor([ratio], dtype=torch.int32)
        # cached_lens must be a real tensor (zeros = fresh prefill): the compress pass
        # reads cachedLens[b] unconditionally, so None faults (GM read at address 0).
        cached_lens = torch.zeros(1, dtype=torch.int32)
        compress_positions = torch.zeros(1, dtype=torch.int64)
        compress_slot_mapping = torch.zeros(1, dtype=torch.int32)
        compress_kv_fp32 = torch.zeros(BLOCK_SIZE, BLOCK_SIZE, 1, HEAD_DIM, dtype=torch.float32)
        weighted_sum_bf16 = torch.zeros(1, HEAD_DIM, dtype=torch.bfloat16)
        compress_kv_fp16 = torch.zeros(BLOCK_SIZE, BLOCK_SIZE, 1, HEAD_DIM, dtype=torch.float16)
        freqs_cis = precompute_freqs_cis(ROPE_HEAD_DIM, 2 * ratio, ROPE_THETA)

    common = dict(
        weighted_sum=weighted_sum,
        query_start_loc=query_start_loc,
        query_lens=query_lens,
        cached_lens=cached_lens,
        batch=1,
        n_total_blocks=1,
        ratio=ratio,
        overlap=overlap,
        head_dim=HEAD_DIM,
        rope_head_dim=ROPE_HEAD_DIM,
        norm_eps=NORM_EPS,
        compress_positions=compress_positions,
        compress_slot_mapping=compress_slot_mapping,
        compress_block_size=BLOCK_SIZE,
        state_block_size=STATE_BLOCK_SIZE,
    )

    # Case 1: the positive fp32 launch (fp32 compress_kv + fp32 weighted_sum).
    compressor(
        runtime,
        kv,
        score,
        ape=ape,
        norm=norm_w,
        freqs=freqs_cis,
        compress_kv=compress_kv_fp32,
        **common,
    )
    torch.npu.synchronize()
    ref_blocks, _ = reference_one_request(
        kv.cpu(),
        score.cpu(),
        ape.cpu(),
        norm_w.cpu(),
        freqs_cis.cpu(),
        ratio,
        overlap,
        HEAD_DIM,
        ROPE_HEAD_DIM,
        NORM_EPS,
        torch.float32,
    )
    out_row = compress_kv_fp32.view(-1, HEAD_DIM)[int(compress_slot_mapping[0])]
    check_close(
        f"compress_kv fp32 contract ({torch.float32})",
        ref_blocks[0],
        out_row.cpu(),
        "kernel fp32 compress_kv vs torch reference (weighted-sum+norm+rope); ratio=2 n_blocks=1",
    )

    # Case 2: mismatched pairings must be rejected at the host (no launch).
    for bad in (
        dict(compress_kv=compress_kv_fp32, weighted_sum=weighted_sum_bf16),
        dict(compress_kv=compress_kv_fp16, weighted_sum=weighted_sum_bf16),
    ):
        with pytest.raises(
            RuntimeError,
            match=r"weightedSum must be \[nTotalBlocks, headDim\] with dtype matching compressKv",
        ):
            compressor(runtime, kv, score, ape=ape, norm=norm_w, freqs=freqs_cis, **{**common, **bad})

    # Stream health after the contract guards (they throw host-side, before any launch).
    compressor(
        runtime,
        kv,
        score,
        ape=ape,
        norm=norm_w,
        freqs=freqs_cis,
        compress_kv=compress_kv_fp32,
        **common,
    )
    torch.npu.synchronize()


@pytest.mark.parametrize("name,ratio,overlap,dtype,specs,flags", list(_batch_cases()))
def test_compressor_batch(runtime, name, ratio, overlap, dtype, specs, flags):
    """Fresh prefill, continuation chunk and mixed prefill/decode single launches."""
    run_batch(runtime, name, ratio, overlap, dtype, specs, flags)


@pytest.mark.parametrize("name,ratio,overlap,dtype,flags", list(_decode_cases()))
def test_compressor_decode(runtime, name, ratio, overlap, dtype, flags):
    """Multi-launch decode state machine, including the first-window regression."""
    ape_enabled = flags.get("ape_enabled", True)
    if flags.get("first_window"):
        run_decode_first_window_test(runtime, name, ratio, overlap, dtype, ape_enabled=ape_enabled)
    else:
        run_decode_test(
            runtime,
            name,
            ratio,
            overlap,
            dtype,
            ape_enabled=ape_enabled,
            n_compress=flags.get("n_compress", 1),
            n_decode_reqs=flags.get("n_decode_reqs", 1),
        )


# Ring-state wraparound (state_block_id maxStateBlocks==1 fix): ratio-independent,
# so two configs suffice — ratio4_overlap (V4.1-like) and ratio128 (large window).
RING_CASES = [
    pytest.param("ring_wrap_ratio4_overlap", 4, 1, torch.bfloat16, id="ring_wrap_ratio4_overlap-bfloat16"),
    pytest.param("ring_wrap_ratio128", 128, 0, torch.bfloat16, id="ring_wrap_ratio128-bfloat16"),
]


@pytest.mark.parametrize("name,ratio,overlap,dtype", RING_CASES)
def test_compressor_ring_state_wrap(runtime, name, ratio, overlap, dtype):
    run_ring_state_wrap_test(runtime, name, ratio, overlap, dtype)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
