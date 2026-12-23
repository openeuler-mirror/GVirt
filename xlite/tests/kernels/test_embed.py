#!/usr/bin/python3
#
# Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""xlite embedding vs F.embedding: single-NPU lookup and TP-sharded lookup.

Out-of-shard tokens must be exact zeros before the all-reduce.
"""

import random
import sys

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch_npu  # noqa: F401

from tests.kernels.distributed import hccl_context, run_ranks
from tests.models.weight_utils import npu_soc_name
from xlite._C import Runtime, all_reduce, embed

XLITE_COVERAGE_KERNEL_PREFIXES = ("allreduce_", "embed_kernel_")

VOCAB_SIZE = 32000
# 4112 (dim % 128 == 16) exercises the zero-template tail lanes.
DIMS = (4096, 4112)
# 64 rows take the small-batch path; 512 the ping-pong pipelined loop.
BATCH_SIZES = (64, 512)
# EMBED_UB_BUDGET corner (kernel_param.h): the widest dim % 16 == 0 fitting the
# arch UB — 32768 on the 192KB C220 budget, 42320 on the 248KB C310 one.
EMBED_UB_DIM = 42320 if (npu_soc_name() or "").startswith("Ascend950") else 32768


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("dim", DIMS, ids=lambda d: f"dim{d}")
@pytest.mark.parametrize("batch_size", BATCH_SIZES, ids=lambda b: f"b{b}")
def test_embed_single_npu(runtime, dtype, dim, batch_size):
    x = torch.randint(0, VOCAB_SIZE, (batch_size,), dtype=torch.int32, device="cpu").npu()
    weight = torch.randn(VOCAB_SIZE, dim, dtype=dtype)
    y = torch.empty(batch_size, dim, dtype=dtype)

    standard = F.embedding(x, weight)

    torch.npu.synchronize()
    embed(runtime, weight, x, y, 0, VOCAB_SIZE)
    torch.npu.synchronize()

    torch.testing.assert_close(standard, y, atol=1e-5, rtol=1e-3)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def test_embed_ub_boundary(runtime, dtype):
    """dim at the EMBED_UB_BUDGET corner: 3 * dim staging rows exactly fill the arch UB.

    32768 (192KB C220) / 42320 (248KB C310, issue #47); a wider dim is rejected
    host-side, so this case fails if the budget or the kernel layout regresses.
    Small vocab keeps the weight allocation light at this width.
    """
    vocab, rows = 128, 8
    x = torch.arange(rows, dtype=torch.int32).npu()
    weight = torch.randn(vocab, EMBED_UB_DIM, dtype=dtype)
    y = torch.empty(rows, EMBED_UB_DIM, dtype=dtype)

    standard = F.embedding(x, weight)

    torch.npu.synchronize()
    embed(runtime, weight, x, y, 0, vocab)
    torch.npu.synchronize()

    torch.testing.assert_close(standard, y, atol=1e-5, rtol=1e-3)


def test_embed_ub_rejected(runtime):
    """One 16-element step past the budget corner is rejected at the host."""
    vocab, rows = 128, 8
    dim = EMBED_UB_DIM + 16
    x = torch.arange(rows, dtype=torch.int32).npu()
    weight = torch.randn(vocab, dim, dtype=torch.bfloat16)
    y = torch.empty(rows, dim, dtype=torch.bfloat16)
    torch.npu.synchronize()
    with pytest.raises(RuntimeError, match="rows-worth of UB"):
        embed(runtime, weight, x, y, 0, vocab)
    torch.npu.synchronize()


def _worker(rank, world_size, dtype):
    with hccl_context(rank):
        rt = Runtime(rank, size=500, rank=rank, tp_size=world_size)
        emb_start_idx = VOCAB_SIZE // world_size * rank
        emb_end_idx = emb_start_idx + VOCAB_SIZE // world_size

        for dim in DIMS:
            for batch_size in BATCH_SIZES:
                # Force ids that fall outside some rank's shard so every rank hits the zero rows.
                forced_ids = (VOCAB_SIZE - 1, 0, VOCAB_SIZE // world_size - 1)
                x_base = [random.randint(0, VOCAB_SIZE - 1) for _ in range(batch_size)]
                for pos, tok in enumerate(forced_ids):
                    x_base[pos] = tok
                with torch.device("npu"):
                    x = torch.tensor(x_base, dtype=torch.int32)
                    x_standard = x.clone()
                    weight = torch.randn(VOCAB_SIZE, dim, dtype=dtype)
                    y = torch.empty(batch_size, dim, dtype=dtype)

                # standard
                mask = (x_standard < emb_start_idx) | (x_standard >= emb_end_idx)
                x_standard = x_standard - emb_start_idx
                x_standard[mask] = 0
                standard = F.embedding(x_standard, weight)
                standard[mask] = 0
                dist.all_reduce(standard)

                # xlite
                torch.npu.synchronize()
                embed(rt, weight, x, y, emb_start_idx, emb_end_idx)
                # Out-of-shard rows come from the kernel's zero template; assert exact zeros (incl. dim % 128 tail).
                out_mask = (x < emb_start_idx) | (x >= emb_end_idx)
                if bool(out_mask.any()):
                    assert bool((y[out_mask] == 0).all())
                all_reduce(rt, y, y)
                torch.npu.synchronize()

                torch.testing.assert_close(standard, y, atol=1e-5, rtol=1e-3)


@pytest.mark.multi_npu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def test_embed(distributed_world_size, dtype):
    run_ranks(_worker, distributed_world_size, dtype)


if __name__ == "__main__":
    # "-m ''" overrides addopts' filter so both the single-NPU and multi_npu cases run.
    raise SystemExit(pytest.main([__file__, "-q", "-m", "", *sys.argv[1:]]))
