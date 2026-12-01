#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""Test the indexer_scores kernel against a per-sample torch reference.

The reference keeps the kernel's paged KV layout in mind: each sample's KV is
scattered into its own contiguous block range and the score tensor is narrowed
to the lens-derived width. Collected by the default pytest run; also directly
executable: ``python tests/kernels/test_indexer_scores.py``.
"""

import sys

import pytest
import torch
import torch_npu  # noqa: F401

from xlite._C import indexer_scores

BLOCK_SIZE = 128

# model configurations: name, n_heads, head_dim, dtype
MODELS = [
    ("indexer_64", 64, 128, torch.bfloat16),
]

# work configurations: batch_size, cached_lens, query_lens
WORK = [
    (1, [0], [1]),
    (1, [0], [4]),
    (1, [0], [30]),
    (1, [0], [128]),
    (1, [10], [4]),
    (1, [100], [30]),
    (2, [0] * 2, [4, 8]),
    (4, [50, 127, 89, 500], [4, 2, 6, 8]),
]


def max_blocks(query_lens: list[int], cached_lens: list[int], block_size: int) -> int:
    """Largest per-sample (query + cached) length, rounded up to whole blocks."""
    max_sum = max(a + b for a, b in zip(query_lens, cached_lens))
    return (max_sum + block_size - 1) // block_size


def run_case(runtime, name, n_heads, head_dim, test_dtype, batch, cached_lens_list, query_len_list):
    max_num_blocks = max_blocks(query_len_list, cached_lens_list, BLOCK_SIZE)
    max_seq_len = max_num_blocks * BLOCK_SIZE
    total_query_len = sum(query_len_list)

    # standard
    q_standard = torch.randn(total_query_len, n_heads * head_dim, dtype=test_dtype)
    k_cache = torch.randn(batch, max_seq_len, head_dim, dtype=test_dtype)
    weight_standard = torch.randn(total_query_len, head_dim + n_heads, dtype=test_dtype)

    # xlite
    q_xlite = q_standard.clone()
    weight_xlite = weight_standard.clone()

    kvcache_block_num = max_num_blocks * batch
    k_cache_xlite = torch.randn(kvcache_block_num, BLOCK_SIZE, head_dim, dtype=test_dtype)

    scores_xlite = torch.zeros(total_query_len, max_num_blocks * BLOCK_SIZE, dtype=test_dtype)

    query_lens = torch.tensor(query_len_list, dtype=torch.int32).flatten()
    cached_lens = torch.tensor(cached_lens_list, dtype=torch.int32).flatten()
    query_start_loc = (query_lens.cumsum(0) - query_lens).int()

    # persistent buffer with stale trails (the op narrows to the
    # lens-derived width, pitch unchanged)
    valid = torch.arange(batch)[:, None] * max_num_blocks + torch.arange(max_num_blocks)
    padded = torch.zeros(batch, max_num_blocks + 3, dtype=torch.int32)
    padded[:, :max_num_blocks] = valid
    block_tables = padded

    # standard indexer_scores forward: process each sample with its own query_len and cached_len
    index_scores_standard_list = []
    offset = 0
    for i in range(batch):
        qlen = query_len_list[i]
        clen = cached_lens_list[i]

        # slice this sample's flat q from concatenated q_standard
        q_chunk = q_standard[offset : offset + qlen]
        weight_chunk = weight_standard[offset : offset + qlen, head_dim : head_dim + n_heads]
        offset += qlen

        # reshape to [query_len, n_heads, head_dim]
        q_chunk = q_chunk.view(qlen, n_heads, head_dim)

        # scores = q * k_cache^T, result: [query_len, n_heads, cached_len + query_len]
        k_cache_slice = k_cache[i : i + 1, : clen + qlen]  # shape: [1, t, head_dim]
        scores = torch.einsum("bshd,btd->bsht", q_chunk.unsqueeze(0), k_cache_slice)  # [1, query_len, n_heads, t]
        # index_score = scores * weight, result: [query_len, cached_len + query_len]
        scores = torch.relu(scores.squeeze(0))  # [query_len, n_heads, t]
        index_score = torch.einsum("sht,sh->st", scores, weight_chunk)
        index_scores_standard_list.append(index_score)

    # xlite: write per-sample KV into block cache
    for i in range(batch):
        qlen = query_len_list[i]
        clen = cached_lens_list[i]

        # extract this sample's k
        current_k = k_cache[i : i + 1, : qlen + clen]

        total_len = clen + qlen
        num_blocks_needed = (total_len + BLOCK_SIZE - 1) // BLOCK_SIZE
        sample_cache_start = i * max_num_blocks
        dst = k_cache_xlite[sample_cache_start : sample_cache_start + num_blocks_needed].view(-1, head_dim)
        dst[:total_len] = current_k.flatten(0, 1)

    torch.npu.synchronize()
    indexer_scores(
        runtime,
        q_xlite,
        k_cache_xlite,
        weight_xlite,
        scores_xlite,
        query_start_loc,
        query_lens,
        cached_lens,
        block_tables,
        n_heads,
        head_dim,
        BLOCK_SIZE,
        batch,
    )
    torch.npu.synchronize()

    # Compare per batch since samples may have different output shapes.
    for i in range(batch):
        qlen = query_len_list[i]
        clen = cached_lens_list[i]
        total_len = clen + qlen

        sample_standard = index_scores_standard_list[i]
        sample_offset = query_start_loc[i].item()
        sample_xlite = scores_xlite[sample_offset : sample_offset + qlen, :total_len]

        torch.testing.assert_close(
            sample_standard,
            sample_xlite,
            atol=1e-5,
            rtol=5e-02,
            msg=f"{name} sample {i} (cached={clen}, query={qlen}) mismatch",
        )


def cases():
    params = []
    for name, n_heads, head_dim, test_dtype in MODELS:
        for work_index, (batch, cached_lens_list, query_len_list) in enumerate(WORK):
            params.append(
                pytest.param(
                    name,
                    n_heads,
                    head_dim,
                    test_dtype,
                    batch,
                    cached_lens_list,
                    query_len_list,
                    id=f"{name}-w{work_index}-b{batch}",
                )
            )
    return params


@pytest.mark.parametrize(
    "name,n_heads,head_dim,test_dtype,batch,cached_lens_list,query_len_list",
    cases(),
)
def test_indexer_scores(runtime, name, n_heads, head_dim, test_dtype, batch, cached_lens_list, query_len_list):
    run_case(runtime, name, n_heads, head_dim, test_dtype, batch, cached_lens_list, query_len_list)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
