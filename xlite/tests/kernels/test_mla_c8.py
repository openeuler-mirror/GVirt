#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""SFA-C8 attention compared with the same dequantized BF16 cache.

Collected by the default pytest run; also directly executable:
``python tests/kernels/test_mla_c8.py``.
"""

import sys

import pytest
import torch
import torch_npu  # noqa: F401

from tests.models.weight_utils import npu_soc_name
from xlite._C import mla_v2

XLITE_COVERAGE_KERNEL_PREFIXES = (
    "einsum_mht_htd_mhd_",
    "flash_mla_v2_",
    "gather_sparse_kv_and_dequant_",
    "gather_sparse_kv_cache_",
    "mla_v2_",
)

tile_size = 8192

# kernel_param.h MAX_SOFTMAX_PINGPONG_LEN: RunAivSoftmaxPingPong's row bound —
# 10496 on the 192KB C220 UB / 14592 on the 248KB C310 one (issue #47).
MAX_SOFTMAX_PINGPONG_LEN = 14592 if (npu_soc_name() or "").startswith("Ascend950") else 10496
MAX_DENSE_QUERY_LEN = 6
# The dense reference re-gathers the dequantized BF16 cache through the non-C8
# gather kernel, whose chunk width is 32 (GATHER_SPARSE_KV_CACHE_CNT_ONE_LOOP) —
# narrower blocks have no dense-mode coverage; the C8 chunk is 16, so a 16-wide
# block still exercises the pingpong/flash paths below.
MIN_DENSE_BLOCK_SIZE = 32


# SFA-C8 helper math shared with test_gather_sparse_kv_cache_c8.py.
def quantize(latent, pe):
    latent_dim = latent.shape[-1]
    q, scale = torch_npu.npu_dynamic_block_quant(
        latent.view(-1, 1, latent_dim), dst_type=torch.int8, row_block_size=1, col_block_size=128
    )
    return q.reshape(-1, latent_dim), pe, scale.reshape(-1, latent_dim // 128)


_DQ_CHUNK_ROWS = 32768  # token rows; 32768 x 512 fp32 temps ~= 64MB per op


def dequantize(cache):
    # row-chunked: the one-shot form materializes three full-size fp32
    # temporaries (upcast, scale repeat, product) at once; every op is
    # elementwise per token row, so chunking is bit-identical. The caches
    # arrive as 4D [blocks, block_size, 1, dim] views of the 2D quantize
    # output, where dim-0 is BLOCKS — chunking over it would span
    # block_size*chunk rows per step (or a single step for small block
    # counts, i.e. no chunking at all). Flatten back to the token rows
    # quantize produced, chunk over those, then restore the 4D layout.
    q, pe, scale = cache
    q2 = q.reshape(-1, q.shape[-1])
    s2 = scale.reshape(-1, scale.shape[-1])
    k = torch.empty(q2.shape, dtype=torch.bfloat16)
    for rs in range(0, q2.shape[0], _DQ_CHUNK_ROWS):
        re_ = min(rs + _DQ_CHUNK_ROWS, q2.shape[0])
        k[rs:re_] = (q2[rs:re_].float() * s2[rs:re_].repeat_interleave(128, -1)).bfloat16()
    return k.view(q.shape), pe


def _case_id(query_lens, cached_lens, heads, block_size, topk):
    return f"q{len(query_lens)}x{max(query_lens)}-k{max(cached_lens)}-h{heads}-b{block_size}-topk{topk}"


def run_pair(
    runtime,
    q,
    qr,
    caches,
    table,
    indices,
    query_lens,
    cached_lens,
    wuk,
    wuv,
    topk,
    flash,
    dense=False,
    kv_tile=tile_size,
):
    heads, nope_dim, latent_dim = wuk.shape
    rope_dim = qr.shape[-1]
    block_size = caches[0].shape[1]
    batch = len(query_lens)
    k, pe = dequantize(caches)
    lens = torch.tensor(query_lens, dtype=torch.int32)
    cached = torch.tensor(cached_lens, dtype=torch.int32)
    starts = (lens.cumsum(0) - lens).int()
    out = torch.empty(len(q), heads, wuv.shape[-1], dtype=torch.bfloat16)
    expected = torch.empty_like(out)
    packed = torch.cat([t.view(torch.int8) for t in caches], dim=-1)
    empty = torch.empty(0, dtype=torch.bfloat16)
    for cache, rope, output in ((k, pe, expected), (packed, empty, out)):
        torch.npu.synchronize()
        mla_v2(
            runtime,
            q,
            qr,
            cache,
            rope,
            wuk,
            wuv,
            output,
            starts,
            lens,
            cached,
            table,
            heads,
            rope_dim,
            nope_dim,
            wuv.shape[-1],
            latent_dim,
            block_size,
            batch,
            (nope_dim + rope_dim) ** -0.5,
            indices,
            top_k=topk,
            nz=False,
            enable_flash_attention=flash,
            tile_size_of_cached_kv=kv_tile,
            dense=dense,
        )
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    assert bool(torch.isfinite(out).all())


@torch.inference_mode()
def check_attention(
    runtime,
    query_lens,
    cached_lens,
    heads=8,
    block_size=128,
    topk=2048,
    latent_dim=512,
    rope_dim=64,
    kv_tile=tile_size,
    late_indices=False,
):
    batch, tokens = len(query_lens), sum(query_lens)
    total_lens = [q + c for q, c in zip(query_lens, cached_lens)]
    width = (max(total_lens) + block_size - 1) // block_size
    capacity = batch * width * block_size
    latent = torch.randn(capacity, latent_dim, dtype=torch.bfloat16)
    pe = torch.randn(capacity, rope_dim, dtype=torch.bfloat16)
    caches = [t.view(-1, block_size, 1, t.shape[-1]) for t in quantize(latent, pe)]
    table = torch.randperm(batch * width).view(batch, width).int()
    q = torch.randn(tokens, heads, 192 + rope_dim, dtype=torch.bfloat16)
    qr = q[..., 192:].contiguous()
    wuk = (torch.randn(heads, 192, latent_dim) / 192**0.5).bfloat16()
    wuv = (torch.randn(heads, latent_dim, 256) / latent_dim**0.5).bfloat16()
    indices = torch.full((tokens, topk), -1, dtype=torch.int32)
    offset = 0
    for qlen, clen in zip(query_lens, cached_lens):
        if topk:
            for q_idx in range(qlen):
                visible = clen + q_idx + 1
                if visible > topk:
                    selected = torch.arange(visible - topk, visible) if late_indices else torch.randperm(visible)[:topk]
                    selected, _ = torch.sort(selected)
                else:
                    selected = torch.arange(topk)
                indices[offset + q_idx] = selected.int()
        offset += qlen
    modes = [(False, False)] if topk == 0 or max(total_lens) <= MAX_SOFTMAX_PINGPONG_LEN else []
    modes.append((True, False))
    if topk and max(query_lens) <= MAX_DENSE_QUERY_LEN and block_size % MIN_DENSE_BLOCK_SIZE == 0:
        modes.append((False, True))
    for flash, dense in modes:
        run_pair(runtime, q, qr, caches, table, indices, query_lens, cached_lens, wuk, wuv, topk, flash, dense, kv_tile)


# query_lens, cached_lens, heads, block_size, topk
CASES = [
    ([64], [0], 8, 128, 0),
    ([128], [0], 4, 16, 2048),
    ([4], [2045], 8, 128, 2048),
    ([3, 1], [257, 4096], 8, 128, 2048),
    ([128], [8192], 8, 128, 2048),
    ([128], [8192], 8, 128, 0),
    ([4], [16384], 4, 128, 0),
    ([1], [4096], 64, 128, 2048),
    ([1] * 32, [256] * 32, 4, 128, 2048),
    ([1] * 64, [4096] * 64, 4, 128, 2048),
    ([1] * 128, [128] * 128, 4, 128, 2048),
    ([128] * 4, [4096] * 4, 4, 128, 2048),
    ([1024] * 4, [3072] * 4, 4, 128, 2048),
    ([512] * 4, [8192] * 4, 8, 128, 2048),
    ([512] * 4, [16384] * 4, 8, 128, 2048),
    ([33, 129, 7, 64, 17], [2041, 8192, 4096, 0, 257], 4, 128, 2048),
]


@pytest.mark.parametrize("query_lens,cached_lens,heads,block_size,topk", CASES, ids=[_case_id(*case) for case in CASES])
def test_attention_cases(runtime_large, query_lens, cached_lens, heads, block_size, topk):
    check_attention(runtime_large, query_lens, cached_lens, heads=heads, block_size=block_size, topk=topk)


DIMS = [(256, 64), (512, 128)]
SHORT_QUERY_LENS = ([17, 3], [1, 1])


@pytest.mark.parametrize("query_lens", SHORT_QUERY_LENS, ids=lambda x: f"q{x}")
@pytest.mark.parametrize("latent_dim,rope_dim", DIMS, ids=[f"latent{d}-rope{r}" for d, r in DIMS])
def test_attention_dims(runtime_large, latent_dim, rope_dim, query_lens):
    check_attention(runtime_large, query_lens, [257, 129], heads=4, topk=128, latent_dim=latent_dim, rope_dim=rope_dim)


BLOCK_TILES = ((128, 8192), (16, 4112), (64, 4160))


@pytest.mark.parametrize("topk", (0, 2048), ids=lambda x: f"topk{x}")
@pytest.mark.parametrize("block_size,kv_tile", BLOCK_TILES, ids=[f"b{b}-tile{t}" for b, t in BLOCK_TILES])
def test_attention_block_tile(runtime_large, block_size, kv_tile, topk):
    check_attention(runtime_large, [3, 2], [8192, 16384], block_size=block_size, topk=topk, kv_tile=kv_tile)


@pytest.mark.parametrize("heads", (1, 3, 8, 64), ids=lambda x: f"h{x}")
def test_attention_late_indices(runtime_large, heads):
    check_attention(runtime_large, [17, 7], [8192, 2041], heads=heads, topk=128, late_indices=True)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
