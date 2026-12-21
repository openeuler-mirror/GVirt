#!/usr/bin/python3
#
# Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""xlite all_reduce vs torch.distributed all_reduce over the TP/DP domains."""

import os
import sys

import pytest
import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

from tests.kernels.distributed import comm_sizes, hccl_context, run_ranks
from xlite._C import Runtime, all_reduce

XLITE_COVERAGE_KERNEL_PREFIXES = ("allreduce_",)

SHAPES = [(1, 1), (1, 37), (2, 4), (4, 16), (8, 16), (32, 32), (512, 7168)]


def _worker(rank, world_size, comm_type):
    with hccl_context(rank):
        tp_size, dp_size, _, _ = comm_sizes(comm_type, world_size)
        rt = Runtime(rank, size=500, rank=rank, tp_size=tp_size, dp_size=dp_size)

        for dim1, dim2 in SHAPES:
            with torch.device("npu"):
                x = torch.rand(dim1, dim2, dtype=torch.float)
                standard = x.clone()
                z = torch.empty_like(x)

            dist.all_reduce(standard, op=dist.ReduceOp.SUM)

            torch.npu.synchronize()
            all_reduce(rt, z, x, comm_type=comm_type)
            torch.npu.synchronize()

            torch.testing.assert_close(standard, z, atol=1e-5, rtol=1e-3)

        # Back-to-back calls on the same shape recycle the pool staging address;
        # crawl the non-root ranks via copy_size so rank 0's next copy races their fetch.
        stress_iters = int(os.getenv("CCL_STRESS_ITERS", "50"))
        dim1, dim2 = 512, 7168
        copy_size = 32 if rank != 0 else 32768
        with torch.device("npu"):
            x = torch.empty(dim1, dim2, dtype=torch.float)
            z = torch.empty(dim1, dim2, dtype=torch.float)
        for it in range(stress_iters):
            v = 1.0 + 100.0 * it
            x.fill_(v)
            torch.npu.synchronize()
            all_reduce(rt, z, x, comm_type=comm_type, copy_size=copy_size)
            expected = torch.full((dim1, dim2), world_size * v, dtype=torch.float, device="npu")
            assert torch.equal(z, expected), f"stress round {it}: {z[0, 0].item()} != {expected[0, 0].item()}"


@pytest.mark.multi_npu
@pytest.mark.parametrize("comm_type", [0, 1], ids=["tp", "dp"])
def test_all_reduce(distributed_world_size, comm_type):
    run_ranks(_worker, distributed_world_size, comm_type)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-m", "multi_npu", *sys.argv[1:]]))
