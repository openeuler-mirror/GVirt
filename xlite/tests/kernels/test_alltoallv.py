#!/usr/bin/python3
#
# Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""xlite alltoallv vs torch.distributed all_to_all_single over TP/DP/EP."""

import sys

import pytest
import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

from tests.kernels.distributed import comm_sizes, hccl_context, run_ranks
from xlite._C import Runtime, alltoallv

# HCCL's host path has no AscendC kernel to profile.
XLITE_COVERAGE_KERNEL_PREFIXES = ()


def _worker(rank, world_size, comm_type):
    with hccl_context(rank):
        tp_size, dp_size, moe_tp_size, moe_ep_size = comm_sizes(comm_type, world_size)
        rt = Runtime(
            rank,
            size=500,
            rank=rank,
            tp_size=tp_size,
            dp_size=dp_size,
            moe_tp_size=moe_tp_size,
            moe_ep_size=moe_ep_size,
        )

        send_counts = torch.tensor([rank + i + 1 for i in range(world_size)], dtype=torch.int64)
        # rank i sends i + rank + 1 back, so receive counts mirror the send counts.
        recv_counts = send_counts.clone()

        sdispls = torch.zeros_like(send_counts)
        rdispls = torch.zeros_like(recv_counts)
        for i in range(1, world_size):
            sdispls[i] = sdispls[i - 1] + send_counts[i - 1]
            rdispls[i] = rdispls[i - 1] + recv_counts[i - 1]

        total_send = send_counts.sum().item()
        total_recv = recv_counts.sum().item()

        with torch.device("npu"):
            x = torch.randn(total_send, dtype=torch.float) * (rank + 1)
            standard = torch.zeros(total_recv, dtype=torch.float)
            xlite = torch.zeros(total_recv, dtype=torch.float)

        dist.all_to_all_single(standard, x, recv_counts.tolist(), send_counts.tolist())
        torch.npu.synchronize()

        alltoallv(rt, xlite, x, send_counts, recv_counts, sdispls, rdispls, comm_type=comm_type)
        torch.npu.synchronize()

        torch.testing.assert_close(standard, xlite, atol=1e-5, rtol=1e-3)


@pytest.mark.multi_npu
@pytest.mark.parametrize("comm_type", [0, 1, 2], ids=["tp", "dp", "ep"])
def test_alltoallv(distributed_world_size, comm_type):
    run_ranks(_worker, distributed_world_size, comm_type)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-m", "multi_npu", *sys.argv[1:]]))
