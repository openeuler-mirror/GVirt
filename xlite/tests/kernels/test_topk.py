#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""Test the topk kernel against torch.topk on variable-length sequences.

Collected by the default pytest run; also directly executable:
``python tests/kernels/test_topk.py``.
"""

import sys

import pytest
import torch
import torch_npu  # noqa: F401

from xlite._C import topk as xlite_topk

K = 2048
MAX_SEQ_LEN = 131072

# Dtype order matches the legacy script's reversed([float32, bfloat16]).
DTYPES = [torch.bfloat16, torch.float32]

# Work configurations: batch_size, cached_lens, query_lens.
WORK_CONFIGS = [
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
]
WORK_IDS = [
    f"b{batch}_{i}_c{cached_lens[0]}_q{query_lens[0]}"
    for i, (batch, cached_lens, query_lens) in enumerate(WORK_CONFIGS)
]


def build_xlite_input(scores, dtype):
    res = torch.zeros(len(scores), MAX_SEQ_LEN, dtype=dtype)
    for i, s in enumerate(scores):
        res[i, : len(s)] = s
    return res


def generate_sequences(cached_lens, query_lens, dtype):
    standard_scores = []
    standard_indices = []

    for c, q in zip(cached_lens, query_lens):
        n_tokens = c + q
        for _ in range(q):
            t = torch.randn(n_tokens, dtype=dtype)
            standard_scores.append(t)
            if n_tokens >= K:
                standard_indices.append(t.topk(K)[1])
            else:
                standard_indices.append(t.topk(n_tokens)[1])
                padding = torch.zeros(K - n_tokens, dtype=torch.int32)
                standard_indices[-1] = torch.cat([standard_indices[-1], padding])

    standard_indices = torch.stack(standard_indices)
    return standard_scores, standard_indices.to(dtype=torch.int32)


def check_topk(runtime, cached_lens, query_lens, dtype):
    standard_scores, standard_indices = generate_sequences(cached_lens, query_lens, dtype)

    scores = build_xlite_input(standard_scores, dtype)
    indices = torch.arange(MAX_SEQ_LEN, dtype=torch.int32)
    xlite_indices = torch.empty(sum(query_lens), K, dtype=torch.int32)

    query_lens_t = torch.tensor(query_lens, dtype=torch.int32)
    cached_lens_t = torch.tensor(cached_lens, dtype=torch.int32)

    torch.npu.synchronize()
    xlite_topk(runtime, scores, indices, xlite_indices, query_lens_t, cached_lens_t, K)
    torch.npu.synchronize()

    assert_topk_indices(scores, standard_indices, xlite_indices)


def assert_topk_indices(scores, ref_indices, got_indices):
    """Tie-tolerant per-rank score comparison: both sides emit descending
    selections, so equal gathered scores at every rank pin the value cut
    (tie order is undefined on either side, issue #47)."""
    assert ref_indices.shape == got_indices.shape, "top-K output shape mismatch"
    ref_vals = torch.gather(scores, 1, ref_indices.long())
    got_vals = torch.gather(scores, 1, got_indices.long())
    assert torch.equal(ref_vals, got_vals), (
        f"top-K selection differs from torch.topk:\nref scores: {ref_vals[:2]}\ngot scores: {got_vals[:2]}"
    )


@pytest.mark.parametrize("work", WORK_CONFIGS, ids=WORK_IDS)
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda x: str(x).removeprefix("torch."))
def test_topk(runtime, work, dtype):
    batch, cached_lens, query_lens = work
    assert len(cached_lens) == len(query_lens) == batch
    check_topk(runtime, cached_lens, query_lens, dtype)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
