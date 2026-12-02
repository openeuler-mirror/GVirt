#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""Pytest suite for ``csrc/kernels/indexer_prepare.h``.

Collected by the default pytest run (the stable gate); also directly
executable: ``python tests/kernels/test_indexer_prepare.py``.

Migrated from the legacy loop script ``indexer_prepare.py`` after the
round-2 review of PR #736: the deterministic 507035 regression was exposed
by this coverage but stayed out of the pytest gate (the CI ran green while
the device crashed), so the 104 scenarios now run as first-class cases.

Fused DSA indexer prepare kernel (``norm_ropex_cache_muls``):
  * LayerNorm over ``kw[:, :index_head_dim]`` (in place).
  * Interleaved (GPT-J) RoPE on the ``rope_head_dim`` prefix of ``kw`` and
    scatter of the post-LN ``index_head_dim`` slice into a paged
    ``index_k_cache`` (skipped when ``block_size == 0``).
  * When ``is_long`` (``op.cpp`` forwards ``topK`` to the kernel as ``top_k``):
      - Interleaved RoPE on the ``rope_head_dim`` prefix of each of the
        ``index_n_heads`` heads of ``q`` (in place), skipped for tokens whose
        position is below ``topK`` (dense attention needs no RoPE).
      - ``muls`` on ``kw[:, index_head_dim:index_head_dim + index_n_heads]``
        by ``scale`` (in place), only for tokens at or beyond ``topK``.

The reference is computed with plain torch (LayerNorm + complex-pair RoPE).
"""

import math
import sys

import pytest
import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401

from xlite._C import indexer_prepare

BLOCK_SIZE = 128
NORM_EPS = 1e-6
ROPE_THETA = 10000.0
# Must exceed the largest position id exercised by `work` (max cached+query
# ≈ 13542). Sized to the next power of two for a tidy freqs table.
MAX_SEQ_LEN = 16384

# model configurations: name, index_head_dim, index_n_heads, rope_head_dim, dtype
# The 32-head shape matches the GLM-5.2 w8a8 per-rank indexer (TP16); 64 heads exceed
# the UB budget for the flat single-vgather interleave and exercise its fallback.
models = [
    ("indexer_128_32", 128, 32, 64, torch.bfloat16),
    ("indexer_128_32_fp16", 128, 32, 64, torch.float16),
    ("indexer_128_64", 128, 64, 64, torch.bfloat16),
    ("indexer_128_64_fp16", 128, 64, 64, torch.float16),
]

# work configurations: batch_size, cached_lens, query_lens (mirrors indexer_topk)
work = [
    (1, [0], [1]),
    (1, [0], [4]),
    (1, [0], [30]),
    (1, [0], [128]),
    (1, [2049], [1]),
    (1, [3542], [1]),
    (1, [0], [8124]),
    (1, [9728], [1]),
    (1, [0], [13542]),
    (1, [10], [4000]),
    (2, [0] * 2, [4, 8]),
    (2, [8123, 0], [1, 8231]),
    (4, [5012, 127, 2189, 500], [4, 2, 6, 8]),
]

# topK values to exercise (must be <= 2048). On the long path both the
# ``muls`` tail gate (``ipos >= top_k``) and the q-RoPE skip gate key on
# ``topK``: tokens at or beyond ``topK`` get muls + q-RoPE, lower
# positions are left untouched.
topk_values = [512, 2048]

# absolute/relative tolerances for torch.testing.assert_close. bf16 has ~3
# digits of precision; the fused norm+rope path accumulates FP32 round-trips,
# so we keep the bounds loose but tight enough to catch real regressions.
ATOL = 2e-2
RTOL = 1.5e-2


def precompute_freqs_cis(dim: int, end: int, theta: float = ROPE_THETA):
    """Return complex freqs_cis of shape ``[end, dim // 2]`` on NPU.

    The kernel consumes an interleaved (GPT-J) freqs table laid out as
    ``[cos(t,0), cos(t,2), ... | sin(t,0), sin(t,2), ...]`` (TTTWWW) per
    token. ``torch.polar`` produces exactly this when the pairs are treated
    as complex numbers, so a single complex tensor is what both the kernel's
    ``vreducev2`` cos/sin split and this reference expect.
    """
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32, device="cpu")[: (dim // 2)] / dim))
    t = torch.arange(end, device=freqs.device)
    freqs = torch.outer(t, freqs).float()
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
    return freqs_cis.to("npu")


def apply_rotary_emb(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    """Interleaved (GPT-J) RoPE.

    ``x``: ``[..., rope_dim]`` with adjacent pairs ``(x0, x1), (x2, x3), ...``
    ``freqs_cis``: ``[...]`` or ``[..., rope_dim // 2]`` complex, broadcastable.
    Returns ``[..., rope_dim]`` in the same interleaved layout.
    """
    dtype = x.dtype
    *lead, rope_dim = x.shape
    x = torch.view_as_complex(x.float().reshape(*lead, rope_dim // 2, 2))
    if freqs_cis.dim() < x.dim():
        freqs_cis = freqs_cis.unsqueeze(-2)
    freqs_cis = freqs_cis.expand_as(x).to(x.dtype)
    y = torch.view_as_real(x * freqs_cis)
    y = y.reshape(*y.shape[:-2], -1)
    return y.to(dtype)


def run_case(
    runtime,
    index_head_dim,
    index_n_heads,
    rope_head_dim,
    test_dtype,
    batch,
    cached_lens_list,
    query_len_list,
    topK,
):
    num_tokens = sum(query_len_list)
    total_dim = index_head_dim + index_n_heads
    scale = 1.0 / math.sqrt(index_n_heads * index_head_dim)

    # is_long mirrors model.cpp: when the worst-case paged length exceeds
    # topK, the long path (q-RoPE + muls) is taken.
    max_num_blocks = max((cl + ql + BLOCK_SIZE - 1) // BLOCK_SIZE for cl, ql in zip(cached_lens_list, query_len_list))
    is_long = (max_num_blocks * BLOCK_SIZE) > topK

    torch.set_default_dtype(test_dtype)
    with torch.device("npu"):
        kw = torch.randn(num_tokens, total_dim) / 10
        kw_ref = kw.clone()

        k_norm = torch.randn(index_head_dim, dtype=torch.float32) / 10
        k_norm_bias = torch.randn(index_head_dim, dtype=torch.float32) / 10

        # positions: per-token absolute sequence position within each sample.
        # Sample i's tokens occupy positions [cached_lens[i], cached+qlen).
        pos_list = []
        for cl, ql in zip(cached_lens_list, query_len_list):
            pos_list.extend(range(cl, cl + ql))
        position = torch.tensor(pos_list, dtype=torch.int64)

        freqs_cis = precompute_freqs_cis(rope_head_dim, MAX_SEQ_LEN, ROPE_THETA)

        # paged indexer k-cache: one block row per token (slot_mapping maps
        # token -> flat slot; with BLOCK_SIZE rows we pack tokens across
        # blocks). block_size=0 disables caching, so keep BLOCK_SIZE>0.
        block_num = (num_tokens + BLOCK_SIZE - 1) // BLOCK_SIZE
        index_k_cache = torch.zeros(block_num, BLOCK_SIZE, index_head_dim, dtype=test_dtype)
        # slot = block_idx * BLOCK_SIZE + in_block_offset; the per-token
        # scatter in the reference uses the same flat slot arithmetic.
        slot_mapping = torch.arange(num_tokens, dtype=torch.int32)

        if is_long:
            q = torch.randn(num_tokens, index_n_heads * index_head_dim) / 10
            q_ref = q.clone()
        else:
            q = torch.zeros(num_tokens, index_n_heads * index_head_dim, dtype=test_dtype, device="npu")

    # ---------------- reference ----------------
    # When block_size>0 the kernel writes the LayerNorm+RoPE result into the
    # paged index_k_cache (output_norm_gm = kcache + (slot//block_size)*stride0
    # + (slot%block_size)*norm_dim) and does NOT modify kw in place.
    # kw[:, :index_head_dim] is read as the norm input
    # and is otherwise left untouched. Build the cache reference accordingly.
    freqs_per_token = torch.view_as_complex(torch.view_as_real(freqs_cis)[position])

    # 1) LayerNorm over kw[:, :index_head_dim].
    ln_slice = F.layer_norm(kw_ref[:, :index_head_dim], (index_head_dim,), k_norm, k_norm_bias, NORM_EPS)

    # 2) RoPE on the rope_head_dim prefix of the LN result.
    pe_rot = apply_rotary_emb(
        ln_slice[:, :rope_head_dim].reshape(num_tokens, rope_head_dim).contiguous(), freqs_per_token
    )
    ln_rot = ln_slice.clone()
    ln_rot[:, :rope_head_dim] = pe_rot

    # 3) Scatter the post-LN (post-rope) index_head_dim slice into the cache.
    index_k_cache_ref = torch.zeros(block_num, BLOCK_SIZE, index_head_dim, dtype=test_dtype, device="npu")
    index_k_cache_ref.view(-1, index_head_dim)[:num_tokens] = ln_rot

    # 4) Long path: muls on the kw tail and q-RoPE both gate on position >=
    #    topK. Select per row up front -- ``q_heads`` is a view of ``q_ref``,
    #    so writing RoPE in place before the select would clobber the un-rope'd
    #    rows.
    if is_long:
        pos_gt_topK = position >= topK
        tail = kw_ref[:, index_head_dim : index_head_dim + index_n_heads]
        scaled = (tail.float() * scale).to(test_dtype)
        kw_ref[:, index_head_dim : index_head_dim + index_n_heads] = torch.where(
            pos_gt_topK.view(num_tokens, 1), scaled, tail
        )

        q_heads = q_ref.reshape(num_tokens, index_n_heads, index_head_dim)
        q_rot_slice = apply_rotary_emb(q_heads[..., :rope_head_dim].contiguous(), freqs_per_token)
        q_heads[..., :rope_head_dim] = torch.where(
            pos_gt_topK.view(num_tokens, 1, 1), q_rot_slice, q_heads[..., :rope_head_dim].clone()
        )
        q_ref = q_heads.reshape(num_tokens, index_n_heads * index_head_dim)

    # ---------------- xlite ----------------
    torch.npu.synchronize()
    indexer_prepare(
        runtime,
        kw,
        k_norm,
        k_norm_bias,
        freqs_cis,
        position,
        index_head_dim,
        index_n_heads,
        rope_head_dim,
        BLOCK_SIZE,
        index_k_cache,
        slot_mapping,
        NORM_EPS,
        q,
        scale,
        topK,
        is_long,
    )
    torch.npu.synchronize()

    # kw is read-only input when caching is on; it must be unchanged.
    torch.testing.assert_close(kw, kw_ref, atol=ATOL, rtol=RTOL)
    # index_k_cache: the rows we actually wrote must match the reference.
    torch.testing.assert_close(index_k_cache, index_k_cache_ref, atol=ATOL, rtol=RTOL)
    if is_long:
        torch.testing.assert_close(q, q_ref, atol=ATOL, rtol=RTOL)


def _model_id(model):
    return model[0]


def _work_id(work_cfg):
    batch, cached, query = work_cfg
    return f"b{batch}c{max(cached)}q{max(query)}"


@pytest.mark.parametrize("topK", topk_values, ids=lambda x: f"tp{x}")
@pytest.mark.parametrize("work_cfg", work, ids=_work_id)
@pytest.mark.parametrize("model", models, ids=_model_id)
def test_indexer_prepare(runtime, model, work_cfg, topK):
    name, index_head_dim, index_n_heads, rope_head_dim, test_dtype = model
    batch, cached_lens_list, query_len_list = work_cfg
    assert len(cached_lens_list) == batch
    assert len(query_len_list) == batch
    run_case(
        runtime,
        index_head_dim,
        index_n_heads,
        rope_head_dim,
        test_dtype,
        batch,
        cached_lens_list,
        query_len_list,
        topK,
    )


# kw row widths (index_head_dim, index_n_heads) that are not 16-element
# multiples: head tail misaligned, dim misaligned, and an odd width.
UNALIGNED_DIMS = [(128, 30), (120, 32), (128, 1)]


def _rejection_inputs(num_tokens, index_head_dim, index_n_heads, rope_head_dim, dtype):
    """Minimal input set for a rejection test; the op throws before any launch."""
    total_dim = index_head_dim + index_n_heads
    with torch.device("npu"):
        kw = torch.zeros(num_tokens, total_dim, dtype=dtype)
        k_norm = torch.ones(index_head_dim, dtype=torch.float32)
        k_norm_bias = torch.zeros(index_head_dim, dtype=torch.float32)
        freqs_cis = precompute_freqs_cis(rope_head_dim, 8)
        position = torch.arange(num_tokens, dtype=torch.int64)
        index_k_cache = torch.zeros(1, BLOCK_SIZE, 1, index_head_dim, dtype=dtype)
        slot_mapping = torch.arange(num_tokens, dtype=torch.int32)
        q = torch.zeros(num_tokens, index_n_heads * index_head_dim, dtype=dtype)
    return kw, k_norm, k_norm_bias, freqs_cis, position, index_k_cache, slot_mapping, q


@pytest.mark.parametrize("dims", UNALIGNED_DIMS, ids=lambda d: f"h{d[0]}n{d[1]}")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=lambda x: str(x).removeprefix("torch."))
def test_indexer_prepare_unaligned_rows_rejected(runtime, dims, dtype):
    """A kw row width not a multiple of 16 (32B) must be rejected by the host.

    The float path stages whole rows through 32B-aligned DMA windows; a
    non-multiple width misaligns the row addresses and reads past the row
    end (device 507035).
    """
    index_head_dim, index_n_heads = dims
    assert (index_head_dim + index_n_heads) % 16 != 0
    kw, k_norm, k_norm_bias, freqs_cis, position, index_k_cache, slot_mapping, q = _rejection_inputs(
        4, index_head_dim, index_n_heads, 64, dtype
    )
    with pytest.raises(RuntimeError, match="multiple of 16"):
        indexer_prepare(
            runtime,
            kw,
            k_norm,
            k_norm_bias,
            freqs_cis,
            position,
            index_head_dim,
            index_n_heads,
            64,
            BLOCK_SIZE,
            index_k_cache,
            slot_mapping,
            NORM_EPS,
            q,
            1.0,
            2048,
            False,
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
