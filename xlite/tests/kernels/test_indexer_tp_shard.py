# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
"""TP query-sharded GLM indexer exchange matches the replicated packed output."""

import ctypes
import os
from pathlib import Path

import pytest
import torch
import torch_npu  # noqa: F401

import xlite
import xlite._C  # noqa: F401
from tests.kernels.distributed import hccl_context, run_ranks
from xlite._C import Runtime, all_gather, dsa_cp_metadata, indexer_topk, plan_indexer_query_rows

XLITE_COVERAGE_KERNEL_PREFIXES = ("indexer_topk_", "indexer_expand_pool_topk")


def _worker(rank, world_size, mixed):
    cached_total, pool = 40001, 4
    rows = max(4096, 1024 * world_size) + 1
    heads, dim, block_size, topk, q_tile = 32, 128, 32, 512, 17
    # A sparse request between two dense requests must preserve the dense UB template.
    lengths = [33, rows - 153, 120] if mixed else [rows]
    history = [0, cached_total, 64] if mixed else [cached_total]
    batch = len(lengths)
    offsets = [sum(lengths[:i]) for i in range(batch)]
    bounds = plan_indexer_query_rows(
        lens=torch.tensor(lengths, dtype=torch.int64, device="cpu"),
        cached_lens=torch.tensor(history, dtype=torch.int64, device="cpu"),
        ranks=world_size,
        pool=pool,
    )
    assert bounds.dtype == torch.int64 and bounds.device.type == "cpu"
    assert bounds.tolist()[0] == 0 and bounds.tolist()[-1] == rows
    bounds_list = bounds.tolist()
    begin, end = bounds_list[rank], bounds_list[rank + 1]
    local_rows = end - begin
    capacity = max(b - a for a, b in zip(bounds_list, bounds_list[1:]))
    pages = (cached_total + rows + pool - 1) // pool
    pages = (pages + block_size - 1) // block_size

    generator = torch.Generator(device="cpu").manual_seed(831)
    q = (torch.randn(rows, heads, dim, generator=generator) * 0.05).bfloat16()
    weight = (torch.randn(rows, heads, generator=generator) * 0.05).bfloat16()
    cache = (torch.randn(pages, block_size, dim, generator=generator) * 0.05).bfloat16()
    table = torch.randperm(pages, generator=generator, dtype=torch.int64).int().unsqueeze(0)

    with hccl_context(rank):
        rt = Runtime(rank, size=1024, rank=rank, tp_size=world_size, dp_size=1)
        qn, wn, cn, tn = q.npu(), weight.npu(), cache.npu(), table.repeat(batch, 1).npu()
        starts = torch.tensor(offsets, dtype=torch.int32, device="npu")
        lens = torch.tensor(lengths, dtype=torch.int32, device="npu")
        cached = torch.tensor(history, dtype=torch.int32, device="npu")
        replicated = torch.empty((rows, 2176), dtype=torch.int32, device="npu")
        indexer_topk(
            rt,
            qn,
            cn,
            wn,
            replicated,
            starts,
            lens,
            cached,
            tn,
            heads,
            dim,
            block_size,
            batch,
            topk,
            compress_ratio=pool,
            kv_split=0,
            q_tile=q_tile,
            pack_tail=1,
            relu_qk=0,
        )

        local_q = qn[begin:end].contiguous()
        local_weight = wn[begin:end].contiguous()
        local_starts, local_lens, local_cached = [torch.empty_like(starts) for _ in range(3)]
        mapping = torch.empty(1, dtype=torch.int32, device="npu")
        dsa_cp_metadata(rt, starts, lens, cached, local_starts, local_lens, local_cached, mapping, begin, end)
        local_out = torch.full((capacity, topk), -1234, dtype=torch.int32, device="npu")
        local_out[local_rows:].fill_(-1)
        indexer_topk(
            rt,
            local_q,
            cn,
            local_weight,
            local_out,
            local_starts,
            local_lens,
            local_cached,
            tn,
            heads,
            dim,
            block_size,
            batch,
            topk,
            compress_ratio=pool,
            kv_split=0,
            q_tile=q_tile,
            pack_tail=0,
            relu_qk=0,
        )
        gathered = torch.empty((capacity * world_size, topk), dtype=torch.int32, device="npu")
        all_gather(rt, gathered, local_out)
        torch.npu.synchronize()

        positions = torch.cat(
            [torch.arange(c, c + n, dtype=torch.int64, device="npu") for c, n in zip(history, lengths)]
        )
        identity = torch.arange(2048, dtype=torch.int32, device="npu")
        expanded = torch.empty((rows, 2176), dtype=torch.int32, device="npu")
        library = Path(
            os.environ.get(
                "XLITE_COMMON_KERNEL_TEST_LIBRARY",
                str(Path(xlite.__file__).resolve().parent / "lib/libxlite_kernels_common_npu.so"),
            )
        )
        kernel = ctypes.CDLL(str(library)).aclrtlaunch_indexer_expand_pool_topk
        u32, ptr = ctypes.c_uint32, ctypes.c_void_p
        kernel.argtypes = [u32, ptr] + [ptr] * 4 + [u32] * 9
        ends = (bounds_list[1:] + [rows] * 7)[:7]
        kernel(
            40,
            torch.npu.current_stream().npu_stream,
            gathered.data_ptr(),
            positions.data_ptr(),
            expanded.data_ptr(),
            identity.data_ptr(),
            rows,
            capacity,
            *ends,
        )
        torch.npu.synchronize()
        torch.testing.assert_close(expanded.cpu(), replicated.cpu(), rtol=0, atol=0)
        if mixed:
            # The first 64 tokens are visible throughout the final dense request.
            prefix = torch.arange(64, dtype=torch.int32, device="cpu").expand(lengths[-1], -1)
            torch.testing.assert_close(expanded[offsets[-1] : rows, :64].cpu(), prefix)


@pytest.mark.multi_npu
@pytest.mark.parametrize("mixed", [False, True])
def test_indexer_tp_shard_matches_replicated(distributed_world_size, mixed):
    if distributed_world_size < 2 or distributed_world_size > 8:
        pytest.skip("TP query sharding requires 2-8 ranks")
    run_ranks(_worker, distributed_world_size, mixed)
