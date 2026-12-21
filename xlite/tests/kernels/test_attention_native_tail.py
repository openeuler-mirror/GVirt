#!/usr/bin/env python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""Native cache tail can contain NaNs: attention must read only valid tokens.

Collected by the default pytest run; also directly executable:
``python tests/kernels/test_attention_native_tail.py``.
"""

import math

import pytest
import torch
import torch_npu  # noqa: F401

from xlite._C import attention

XLITE_COVERAGE_KERNEL_PREFIXES = ("attention_", "flash_attention_")

DTYPES = [torch.bfloat16, torch.float16]
LENGTHS = [
    pytest.param([24], id="l24"),
    pytest.param([19, 24, 22], id="l19-24-22"),
    pytest.param([128, 129, 145], id="l128-129-145"),
]

HEADS, KV_HEADS, DIM, BLOCK = 24, 4, 256, 128


def meta(values):
    return torch.tensor(values, dtype=torch.int32)


@pytest.mark.parametrize("flash", [False, True], ids=lambda x: "flash" if x else "eager")
@pytest.mark.parametrize("lengths", LENGTHS)
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d).removeprefix("torch."))
def test_attention_native_tail(runtime, dtype, flash, lengths):
    torch.manual_seed(17)
    batch = len(lengths)
    blocks = math.ceil(max(lengths) / BLOCK)

    qkv = torch.randn(batch, (HEADS + 2 * KV_HEADS) * DIM, dtype=dtype)
    # Model RoPE scales Q before this standalone attention entry.
    qkv[:, : HEADS * DIM].div_(math.sqrt(DIM))
    k = torch.full((batch * blocks, BLOCK, KV_HEADS, DIM), float("nan"), dtype=dtype)
    v = torch.full_like(k, float("nan"))

    refs = []
    for b, length in enumerate(lengths):
        keys = torch.randn(length, KV_HEADS, DIM, dtype=dtype)
        values = torch.randn_like(keys)
        for blk in range((length + BLOCK - 1) // BLOCK):
            lo, hi = blk * BLOCK, min((blk + 1) * BLOCK, length)
            k[b * blocks + blk, : hi - lo] = keys[lo:hi]
            v[b * blocks + blk, : hi - lo] = values[lo:hi]
        q = qkv[b, : HEADS * DIM].view(HEADS, DIM).float()
        keys = keys.repeat_interleave(HEADS // KV_HEADS, dim=1).float()
        values = values.repeat_interleave(HEADS // KV_HEADS, dim=1).float()
        probs = torch.softmax(torch.einsum("hd,thd->ht", q, keys), dim=-1)
        refs.append(torch.einsum("ht,thd->hd", probs, values).flatten())

    k_before, v_before = k.clone(), v.clone()
    output = torch.empty(batch, HEADS * DIM, dtype=dtype)
    # Block tables are [batch, blocks] (see attention's binding docs): a flat
    # 1-D table would be read as one row with element stride, so batch b would
    # fetch blocks [b, b + blocks) and hit another batch's NaN tail when blocks > 1.
    block_tables = torch.arange(batch * blocks, dtype=torch.int32).view(batch, blocks)

    torch.npu.synchronize()
    attention(
        runtime,
        qkv,
        k,
        v,
        output,
        meta(list(range(batch))),
        meta([1] * batch),
        meta([n - 1 for n in lengths]),
        block_tables,
        HEADS,
        KV_HEADS,
        DIM,
        BLOCK,
        batch,
        enable_flash_attention=flash,
        tile_size_of_cached_kv=128,
    )
    torch.npu.synchronize()

    reference = torch.stack(refs)
    # Softmax probabilities and cube outputs are rounded to Dtype.
    atol = 0.01 if dtype == torch.bfloat16 else 0.005
    torch.testing.assert_close(output.float(), reference, rtol=0.025, atol=atol)
    torch.testing.assert_close(k, k_before, rtol=0, atol=0, equal_nan=True)
    torch.testing.assert_close(v, v_before, rtol=0, atol=0, equal_nan=True)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
