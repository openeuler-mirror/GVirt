#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""Test SFA-C8 sparse KV gather against a dequantized reference.

Coverage: sparse rows built from strictly descending indices, a burst_copy_size
below one token's cache bytes (degenerates the burst copy-in to token-by-token,
exact-compare branch), block sizes 16/128, latent/rope shapes 128/32..512/128,
variable query lengths, and sequential mode (empty topk_indices: each batch's
whole causal cache expands into one output row, rows == batch).

Collected by pytest; also directly executable:
``python tests/kernels/test_gather_sparse_kv_cache_c8.py``.
"""

import sys

import pytest
import torch
import torch_npu

from xlite._C import gather_sparse_kv_cache

XLITE_COVERAGE_KERNEL_PREFIXES = ("gather_sparse_kv_and_dequant_",)


def quantize(latent, pe):
    latent_dim = latent.shape[-1]
    q, scale = torch_npu.npu_dynamic_block_quant(
        latent.view(-1, 1, latent_dim), dst_type=torch.int8, row_block_size=1, col_block_size=128
    )
    return q.reshape(-1, latent_dim), pe, scale.reshape(-1, latent_dim // 128)


def dequantize(cache):
    q, pe, scale = cache
    return (q.float() * scale.repeat_interleave(128, -1)).bfloat16(), pe


@torch.inference_mode()
def check_gather(
    runtime,
    block_size,
    lengths,
    topk,
    latent_dim=512,
    rope_dim=64,
    query_lens=None,
    burst_copy_size=16 * 1024,
    sequential=False,
):
    batch = len(lengths)
    if query_lens is None:
        query_lens = [1] * batch
    tokens = sum(query_lens)
    width = (max(lengths) + block_size - 1) // block_size
    count = batch * width * block_size
    latent = torch.randn(count, latent_dim, dtype=torch.bfloat16)
    pe = torch.randn(count, rope_dim, dtype=torch.bfloat16)
    cache_bytes = latent_dim + rope_dim * 2 + (latent_dim // 128) * 4
    cache = quantize(latent, pe)
    decoded, pe = dequantize(cache)
    packed = torch.cat([t.view(torch.int8) for t in cache], dim=-1).view(-1, block_size, 1, cache_bytes)
    table = torch.randperm(batch * width).view(batch, width).int()
    if sequential:
        indices = torch.empty(0, dtype=torch.int32)
    else:
        indices = torch.full((tokens, topk), -1, dtype=torch.int32)
    rows = batch if sequential else tokens
    k_out = torch.ones(rows, topk, latent_dim, dtype=torch.bfloat16)
    pe_out = torch.ones(rows, topk, rope_dim, dtype=torch.bfloat16)
    expected_k = k_out.clone()
    expected_pe = pe_out.clone()
    sparse_rows = []
    offset = 0
    for b, (length, qlen) in enumerate(zip(lengths, query_lens)):
        for q in range(1 if sequential else qlen):
            row = b if sequential else offset + q
            visible = length if sequential else length - qlen + q + 1
            sparse = not sequential and visible > topk
            sparse_rows.append(sparse)
            if sparse:
                ids = torch.arange(visible - 1, visible - topk - 1, -1)
                indices[row] = ids.int()
            else:
                ids = torch.arange(min(visible, topk))
            slots = table[b, ids // block_size].long() * block_size + ids % block_size
            expected_k[row, : len(ids)] = decoded[slots]
            expected_pe[row, : len(ids)] = pe[slots]
        offset += qlen
    lens = torch.tensor(query_lens, dtype=torch.int32)
    starts = (lens.cumsum(0) - lens).int()
    cached_lens = torch.tensor(lengths, dtype=torch.int32) - lens
    torch.npu.synchronize()
    gather_sparse_kv_cache(
        runtime,
        packed,
        torch.empty(0, dtype=torch.bfloat16),
        table,
        indices,
        starts,
        lens,
        cached_lens,
        k_out,
        pe_out,
        batch,
        topk,
        block_size,
        latent_dim,
        rope_dim,
        kv_heads=1,
        burst_copy_size=burst_copy_size,
    )
    actual = torch.cat((k_out, pe_out), dim=-1).cpu()
    expected = torch.cat((expected_k, expected_pe), dim=-1).cpu()
    for row, sparse in enumerate(sparse_rows):
        if sparse and burst_copy_size > cache_bytes:
            a = sorted(r.view(torch.uint8).numpy().tobytes() for r in actual[row])
            b = sorted(r.view(torch.uint8).numpy().tobytes() for r in expected[row])
            assert a == b, ("gathered KV rows", row)
        else:
            torch.testing.assert_close(actual[row], expected[row], rtol=0, atol=0)


_CASES = [
    pytest.param(16, [47, 129, 2049], 2048, 512, 64, None, 16 * 1024, False, id="bs16"),
    pytest.param(128, [47, 129, 2049], 2048, 512, 64, None, 16 * 1024, False, id="bs128"),
    pytest.param(128, [47, 129, 2049], 2048, 512, 64, None, 512, False, id="burst512"),
    pytest.param(128, [47, 129, 2051], 2048, 512, 64, [3, 1, 4], 16 * 1024, False, id="varlen"),
    pytest.param(16, [47, 130], 129, 128, 32, None, 16 * 1024, False, id="dim128x32"),
    pytest.param(16, [47, 130], 129, 256, 64, None, 16 * 1024, False, id="dim256x64"),
    pytest.param(16, [47, 130], 129, 384, 64, None, 16 * 1024, False, id="dim384x64"),
    pytest.param(16, [47, 130], 129, 512, 128, None, 16 * 1024, False, id="dim512x128"),
    pytest.param(128, [47, 129, 2051], 2048, 512, 64, [3, 1, 4], 16 * 1024, True, id="sequential"),
]


@pytest.mark.parametrize("block_size,lengths,topk,latent_dim,rope_dim,query_lens,burst_copy_size,sequential", _CASES)
def test_gather_c8(runtime, block_size, lengths, topk, latent_dim, rope_dim, query_lens, burst_copy_size, sequential):
    check_gather(
        runtime,
        block_size,
        lengths,
        topk,
        latent_dim,
        rope_dim,
        query_lens,
        burst_copy_size,
        sequential,
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
