#!/usr/bin/python3
#
# Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""xlite attention vs a torch GQA reference over model/work configurations.

Collected by the default pytest run; also directly executable:
``python tests/kernels/test_attention.py``.
"""

import sys
from collections.abc import Iterable

import pytest
import torch
import torch_npu  # noqa: F401

from xlite._C import attention

XLITE_COVERAGE_KERNEL_PREFIXES = ("attention_", "flash_attention_")

BLOCK_SIZE = 128

# model configurations: name, n_heads, n_kv_heads, head_dim, dtype
MODELS = [
    ("base", 1, 1, 64, torch.float16),
    ("base64", 1, 1, 64, torch.bfloat16),
    ("base128", 1, 1, 128, torch.bfloat16),
    ("qwen2.5_0.5B_TP1", 14, 2, 64, torch.bfloat16),
    ("qwen2_32B_TP8", 5, 1, 128, torch.bfloat16),
    ("qwen3_32B_TP8", 8, 1, 128, torch.bfloat16),
    ("qwen3_moe_30B_TP8", 4, 1, 128, torch.bfloat16),
    ("llama_7B_TP1", 32, 32, 128, torch.float16),
    ("llama_13B_TP2", 20, 20, 128, torch.float16),
    ("codellama_34B_TP8", 8, 1, 128, torch.bfloat16),
]

# work configurations: batch_size, cached_lens, query_lens
WORK = [
    (1, [0], [1]),
    (1, [0], [30]),
    (1, [0], [77]),
    (1, [0], [1800]),
    (1, [0], [24322]),
    (1, [0], [32769]),
    (8, [0] * 8, [789, 65, 13, 6545, 24, 190, 2432, 124]),
    (2, [4000] * 2, [1] * 2),
    (2, [6000] * 2, [1] * 2),
    (2, [16000] * 2, [1] * 2),
    (2, [24000] * 2, [1] * 2),
    (2, [33000] * 2, [1] * 2),
    (2, [60000] * 2, [1] * 2),
    (2, [131071] * 2, [1] * 2),
    (1, [1800], [1]),
    (5, [8, 13, 65, 11, 5], [1] * 5),
    (1, [1 * BLOCK_SIZE], [1800]),
]

# Per-dtype (atol, rtol) for the assert_close below.
#
# QK/SV GEMMs accumulate in fp32 but round scores, probabilities, and the output to the
# test dtype, so xlite's MMAD accumulation order and torch's matmul can round a dominant
# QK score to adjacent values; one flip rescales that token's softmax weights by up to
# exp(1 ULP of the score) (~1.28 for a bf16 score in [32, 64), where unscaled RMS-normed
# inputs put long-context top scores), moving the whole row by O(0.1). Against an fp64
# reference the two implementations are statistically indistinguishable, so elementwise
# bit-agreement is not well-posed; size the tolerance to the score-rounding noise
# (measured mutual diffs stay below ~0.12 bf16 / ~0.002 fp16; decode matches bitwise).
ATTENTION_TOLERANCE = {
    torch.float16: (1e-2, 1e-2),
    torch.bfloat16: (0.25, 0.25),
}


def max_blocks(query_lens: Iterable[int], cached_lens: Iterable[int], BLOCK_SIZE: int) -> int:
    """Number of BLOCK_SIZE blocks covering max(query_lens[i] + cached_lens[i])."""
    query_lens = list(query_lens)
    cached_lens = list(cached_lens)
    max_sum = max(a + b for a, b in zip(query_lens, cached_lens))
    return (max_sum + BLOCK_SIZE - 1) // BLOCK_SIZE


_RMS_CHUNK_ROWS = 2048
# ~64MB of score rows per chunk: bounds the [h, chunk, clen+qlen] reference
# score temporaries on long-KV / long-query cases
_SCORE_CHUNK_ELEMS = 32 * 1024 * 1024


def rms_norm_last_dim(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    # In-place, row-chunked: per-row math is identical to the one-shot
    # ``x / rms`` (mean/sqrt/div are row-local), but the pow(2) temporary is
    # bounded to _RMS_CHUNK_ROWS rows instead of a full cache-sized copy.
    if x.numel() == 0:
        return x  # e.g. pe_cache with rope_head_dim == 0: reshape(-1, 0) is ambiguous
    rows = x.reshape(-1, x.shape[-1])
    for s in range(0, rows.shape[0], _RMS_CHUNK_ROWS):
        c = rows[s : s + _RMS_CHUNK_ROWS]
        c.div_(c.pow(2).mean(dim=-1, keepdim=True).add(eps).sqrt())
    return x


def check_attention(
    runtime, name, n_heads, n_kv_heads, head_dim, test_dtype, batch, cached_lens_list, query_len_list, flash
):
    max_num_blocks = max_blocks(query_len_list, cached_lens_list, BLOCK_SIZE)
    max_seq_len = max_num_blocks * BLOCK_SIZE
    total_query_len = sum(query_len_list)

    # Skip very large total_query_len (device memory would exceed the pool).
    if total_query_len >= 24322 and (batch != 1 or n_heads != 1 or n_kv_heads != 1):
        pytest.skip(
            f"attention {name}: total_query_len={total_query_len} >=24322 and "
            f"(batch={batch} != 1 or n_heads={n_heads} != 1 or n_kv_heads={n_kv_heads} != 1)"
        )

    out_features = (n_heads + 2 * n_kv_heads) * head_dim
    # standard
    qkv_standard = torch.randn(total_query_len, (n_heads + 2 * n_kv_heads), head_dim, dtype=test_dtype)
    k_cache = torch.randn(batch, max_seq_len, n_kv_heads, head_dim, dtype=test_dtype)
    v_cache = torch.randn(batch, max_seq_len, n_kv_heads, head_dim, dtype=test_dtype)

    # RMS-norm all inputs so score magnitudes stay in the range the tolerances assume
    qkv_standard = rms_norm_last_dim(qkv_standard).view(total_query_len, out_features)
    k_cache = rms_norm_last_dim(k_cache)
    v_cache = rms_norm_last_dim(v_cache)

    # xlite
    qkv_xlite = qkv_standard.clone()
    output_xlite = torch.zeros(total_query_len, n_heads * head_dim, dtype=test_dtype)

    # identity block tables make the paged layout a pure reshape of the standard
    # cache: share its storage instead of a second full-size copy (the reference
    # loop below writes the new tokens straight into k_cache/v_cache, so both
    # sides always observe identical content; the fill loop becomes a no-op)
    kvcache_block_num = max_num_blocks * batch
    k_cache_xlite = k_cache.view(kvcache_block_num, BLOCK_SIZE, n_kv_heads, head_dim)
    v_cache_xlite = v_cache.view(kvcache_block_num, BLOCK_SIZE, n_kv_heads, head_dim)

    query_lens = torch.tensor(query_len_list, dtype=torch.int32).flatten()
    cached_lens = torch.tensor(cached_lens_list, dtype=torch.int32).flatten()
    query_start_loc = (query_lens.cumsum(0) - query_lens).int()

    # persistent buffer with stale trails (the op narrows to the
    # lens-derived width, pitch unchanged)
    valid = torch.arange(batch)[:, None] * max_num_blocks + torch.arange(max_num_blocks)
    padded = torch.zeros(batch, max_num_blocks + 3, dtype=torch.int32)
    padded[:, :max_num_blocks] = valid
    block_tables = padded

    # standard GQA forward: process each sample with its own query_len and
    # cached_len. The GQA expansion is a group-batched view (matmul broadcasts
    # the repeat factor over the [n_kv, rep] head grid) instead of a
    # repeat_interleave copy of the full cache, and score rows are chunked so
    # the [n_heads, chunk, clen+qlen] temporaries stay bounded. Every op here
    # is row-local (contraction over head_dim / softmax over the last dim), so
    # the outputs are bit-identical to the one-shot repeat_interleave form.
    rep = n_heads // n_kv_heads
    outputs = []
    offset = 0
    for i in range(batch):
        qlen = query_len_list[i]
        clen = cached_lens_list[i]

        qkv_chunk = qkv_standard[offset : offset + qlen]
        offset += qlen

        q_chunk, k_chunk, v_chunk = qkv_chunk.split(
            [n_heads * head_dim, n_kv_heads * head_dim, n_kv_heads * head_dim], dim=1
        )

        q_chunk = q_chunk.view(1, qlen, n_heads, head_dim)
        k_chunk = k_chunk.view(1, qlen, n_kv_heads, head_dim)
        v_chunk = v_chunk.view(1, qlen, n_kv_heads, head_dim)

        k_cache[i : i + 1, clen : clen + qlen] = k_chunk
        v_cache[i : i + 1, clen : clen + qlen] = v_chunk

        if rep == 1:
            # MHA fast path: the original repeat_interleave(1) was a pure copy;
            # plain 4-D matmul on the permuted views skips both that copy and
            # the 5-D broadcast-GEMM slowdown of the grouped form below
            keys = k_cache[i : i + 1, : clen + qlen].permute(0, 2, 3, 1)  # [1, h, head_dim, kv]
            values = v_cache[i : i + 1, : clen + qlen].permute(0, 2, 1, 3)  # [1, h, kv, head_dim]
            q_mat = q_chunk.transpose(1, 2)  # [1, h, ql, head_dim]
        else:
            # GQA: unsqueeze(2) gives the matmul batch dims [1, n_kv, 1] so the
            # rep dim of the grouped q broadcasts (stride-0 batched GEMM, no
            # copy); without it matmul left-pads [1, n_kv] to [1, 1, n_kv] and
            # crosses the n_kv dims. Head index = kv_idx * rep + rep_idx,
            # matching repeat_interleave's consecutive-duplicate head order.
            keys = k_cache[i : i + 1, : clen + qlen].permute(0, 2, 3, 1).unsqueeze(2)  # [1, n_kv, 1, head_dim, kv]
            values = v_cache[i : i + 1, : clen + qlen].permute(0, 2, 1, 3).unsqueeze(2)  # [1, n_kv, 1, kv, head_dim]
            q_grouped = q_chunk.view(1, qlen, n_kv_heads, rep, head_dim).permute(0, 2, 3, 1, 4)

        chunk = max(1, min(qlen, _SCORE_CHUNK_ELEMS // (n_heads * (clen + qlen))))
        for rs in range(0, qlen, chunk):
            re = min(rs + chunk, qlen)
            # scores [..., chunk, kv]: [1, h, chunk, kv] for rep == 1, else
            # [1, n_kv, rep, chunk, kv]
            if rep == 1:
                scores = torch.matmul(q_mat[:, :, rs:re, :], keys)
            else:
                scores = torch.matmul(q_grouped[:, :, :, rs:re, :], keys)

            # causal mask: -inf where col > cached_len + row
            cols = torch.arange(clen + qlen, device=scores.device).unsqueeze(0)
            rows = torch.arange(rs, re, device=scores.device).unsqueeze(1)
            mask_chunk = torch.where(cols > clen + rows, float("-inf"), 0.0).to(test_dtype)
            scores = scores + mask_chunk

            probs = torch.softmax(scores, dim=-1)
            out_c = torch.matmul(probs, values)
            if rep == 1:
                out_c = out_c.transpose(1, 2).reshape(re - rs, n_heads * head_dim)
            else:
                out_c = out_c.permute(0, 3, 1, 2, 4).reshape(re - rs, n_heads * head_dim)
            outputs.append(out_c)

    output_standard = torch.cat(outputs, dim=0)

    # The paged caches share storage with the standard caches (identity block
    # tables), and the reference loop already staged the new tokens into
    # k_cache/v_cache, so both sides observe identical content and the old
    # block-wise fill pass is gone. qkv_xlite stays a separate clone because
    # it is the op's q input.

    torch.npu.synchronize()
    attention(
        runtime,
        qkv_xlite,
        k_cache_xlite,
        v_cache_xlite,
        output_xlite,
        query_start_loc,
        query_lens,
        cached_lens,
        block_tables,
        n_heads,
        n_kv_heads,
        head_dim,
        BLOCK_SIZE,
        batch,
        enable_flash_attention=flash,
    )
    torch.npu.synchronize()

    atol, rtol = ATTENTION_TOLERANCE[test_dtype]
    torch.testing.assert_close(
        output_standard,
        output_xlite,
        atol=atol,
        rtol=rtol,
        msg=f"attention {name}: batch={batch}, cached_lens={cached_lens_list}, "
        f"query_lens={query_len_list}, flash={flash}",
    )


WORK_IDS = [f"w{i:02d}-b{batch}-q{sum(queries)}-k{max(cached)}" for i, (batch, cached, queries) in enumerate(WORK)]


@pytest.mark.parametrize("flash", [False, True], ids=lambda x: "flash" if x else "eager")
@pytest.mark.parametrize("work_cfg", WORK, ids=WORK_IDS)
@pytest.mark.parametrize("model", MODELS, ids=[m[0] for m in MODELS])
def test_attention(runtime_large, model, work_cfg, flash):
    name, n_heads, n_kv_heads, head_dim, test_dtype = model
    batch, cached_lens_list, query_len_list = work_cfg
    check_attention(
        runtime_large, name, n_heads, n_kv_heads, head_dim, test_dtype, batch, cached_lens_list, query_len_list, flash
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
