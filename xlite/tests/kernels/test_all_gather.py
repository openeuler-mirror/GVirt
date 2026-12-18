#!/usr/bin/python3
#
# Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""xlite all_gather vs torch.distributed all_gather over the TP/DP domains."""

import sys

import pytest
import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

from tests.kernels.distributed import comm_sizes, hccl_context, run_ranks
from xlite._C import Runtime, all_gather

XLITE_COVERAGE_KERNEL_PREFIXES = ("allgather_",)

SHAPES = [(1, 1), (1, 37), (2, 4), (4, 16), (8, 16), (32, 32), (512, 7168)]


def _worker(rank, world_size, comm_type):
    with hccl_context(rank):
        tp_size, dp_size, _, _ = comm_sizes(comm_type, world_size)
        rt = Runtime(rank, size=500, rank=rank, tp_size=tp_size, dp_size=dp_size)

        for dim1, dim2 in SHAPES:
            with torch.device("npu"):
                x = torch.rand(dim1, dim2, dtype=torch.float)
                y_list = [torch.empty_like(x) for _ in range(world_size)]
                z = torch.empty(dim1 * world_size, dim2, dtype=torch.float)

            dist.all_gather(y_list, x)
            standard = torch.cat(y_list, dim=0)

            torch.npu.synchronize()
            all_gather(rt, z, x, comm_type=comm_type)
            torch.npu.synchronize()

            torch.testing.assert_close(standard, z, atol=1e-5, rtol=1e-3)


@pytest.mark.multi_npu
@pytest.mark.parametrize("comm_type", [0, 1], ids=["tp", "dp"])
def test_all_gather(distributed_world_size, comm_type):
    run_ranks(_worker, distributed_world_size, comm_type)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-m", "multi_npu", *sys.argv[1:]]))
