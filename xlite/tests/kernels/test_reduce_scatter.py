#!/usr/bin/python3
#
# Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""xlite reduce_scatter vs torch.distributed reduce_scatter over TP/DP."""

import os
import sys

import pytest
import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

from tests.kernels.distributed import comm_sizes, hccl_context, run_ranks
from xlite._C import Runtime, reduce_scatter

XLITE_COVERAGE_KERNEL_PREFIXES = ("reduce_scatter_",)

SHAPES = [(1, 1), (1, 37), (2, 4), (4, 16), (8, 16), (32, 32), (512, 7168)]


def _worker(rank, world_size, comm_type):
    with hccl_context(rank):
        tp_size, dp_size, _, _ = comm_sizes(comm_type, world_size)
        rt = Runtime(rank, size=500, rank=rank, tp_size=tp_size, dp_size=dp_size)

        for dim1, dim2 in SHAPES:
            with torch.device("npu"):
                x_list = [torch.randn(dim1, dim2, dtype=torch.float) for _ in range(world_size)]
                y = torch.cat(x_list, dim=0)
                standard = torch.empty(dim1, dim2, dtype=torch.float)
                z = torch.empty_like(standard)

            dist.reduce_scatter(standard, x_list, op=dist.ReduceOp.SUM)

            torch.npu.synchronize()
            reduce_scatter(rt, z, y, comm_type=comm_type)
            torch.npu.synchronize()

            torch.testing.assert_close(standard, z, atol=1e-5, rtol=1e-3)

        # Back-to-back calls on the same shape recycle the pool staging address; see all_reduce.
        stress_iters = int(os.getenv("CCL_STRESS_ITERS", "50"))
        dim1, dim2 = 512, 7168
        copy_size = 32 if rank != 0 else 32768
        with torch.device("npu"):
            y = torch.empty(dim1 * world_size, dim2, dtype=torch.float)
            z = torch.empty(dim1, dim2, dtype=torch.float)
        for it in range(stress_iters):
            v = 1.0 + 100.0 * it
            y.fill_(v)
            torch.npu.synchronize()
            reduce_scatter(rt, z, y, comm_type=comm_type, copy_size=copy_size)
            expected = torch.full((dim1, dim2), world_size * v, dtype=torch.float, device="npu")
            assert torch.equal(z, expected), f"stress round {it}: {z[0, 0].item()} != {expected[0, 0].item()}"


@pytest.mark.multi_npu
@pytest.mark.parametrize("comm_type", [0, 1], ids=["tp", "dp"])
def test_reduce_scatter(distributed_world_size, comm_type):
    run_ranks(_worker, distributed_world_size, comm_type)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-m", "multi_npu", *sys.argv[1:]]))
