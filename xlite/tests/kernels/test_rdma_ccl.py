#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""xlite RDMA collectives vs torch.distributed over the TP/DP domains.

Exercises the HCCP/RoCE device kernels (rdma_allgather / rdma_reduce_scatter_*
/ rdma_allreduce_*) through the regular op entry points. The env below mounts
the RDMA transport for single-host groups (XLITE_RDMA_FORCE_INTRA=1 overrides
the cross-node topology policy). On a host without a usable RoCE stack the
transport fails to mount and the dispatch falls back to HCCL — the assertions
still hold, but the RDMA kernels are only actually exercised on RDMA-capable
hosts. The port base is shifted away from the default so this module can run
alongside suites that leave the transport disabled.
"""

import os

os.environ.setdefault("XLITE_RDMA_CCL", "1")
os.environ.setdefault("XLITE_RDMA_FORCE_INTRA", "1")
os.environ.setdefault("XLITE_RDMA_PORT_BASE", "31500")
os.environ.setdefault("XLITE_RDMA_SCRATCH_MB", "96")

import sys

import pytest
import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

from tests.kernels.distributed import comm_sizes, hccl_context, run_ranks
from xlite._C import Runtime, all_gather, all_reduce, reduce_scatter

# AG is byte-granular (the kernel copies `bytes` via DataCopyPad): include
# sizes that are not divisible by the rank count.
AG_SHAPES = [(1, 1), (1, 37), (2, 4), (8, 16), (512, 7168)]
# RS/AR chunks (bytes/rankSize) must be 32B-aligned and dtype-sized — the
# smallest shape here is the smallest the RDMA gate accepts; smaller shapes
# fall back to the xccl kernels, whose reduce path guarantees fp32 only.
RS_AR_SHAPES = [(8, 16), (32, 32), (512, 7168)]
RS_AR_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.int32)


def _ag_worker(rank, world_size, comm_type):
    with hccl_context(rank):
        tp_size, dp_size, _, _ = comm_sizes(comm_type, world_size)
        rt = Runtime(rank, size=500, rank=rank, tp_size=tp_size, dp_size=dp_size)

        for dim1, dim2 in AG_SHAPES:
            with torch.device("npu"):
                x = torch.randn(dim1, dim2, dtype=torch.float16)
                y_list = [torch.empty_like(x) for _ in range(world_size)]
                z = torch.empty(dim1 * world_size, dim2, dtype=torch.float16)

            dist.all_gather(y_list, x)
            standard = torch.cat(y_list, dim=0)

            torch.npu.synchronize()
            all_gather(rt, z, x, comm_type=comm_type)
            torch.npu.synchronize()

            torch.testing.assert_close(standard, z, rtol=0, atol=0)


def _rs_ar_worker(rank, world_size, comm_type):
    with hccl_context(rank):
        tp_size, dp_size, _, _ = comm_sizes(comm_type, world_size)
        rt = Runtime(rank, size=500, rank=rank, tp_size=tp_size, dp_size=dp_size)

        for dtype in RS_AR_DTYPES:
            for dim1, dim2 in RS_AR_SHAPES:
                with torch.device("npu"):
                    if dtype == torch.int32:
                        x = torch.randint(0, 16, (dim1 * world_size, dim2), dtype=dtype)
                    else:
                        x = torch.randn(dim1 * world_size, dim2, dtype=dtype)
                    y_list = list(x.chunk(world_size, dim=0))
                    standard = torch.empty(dim1, dim2, dtype=dtype)
                    z = torch.empty(dim1, dim2, dtype=dtype)

                dist.reduce_scatter(standard, y_list, op=dist.ReduceOp.SUM)
                torch.npu.synchronize()
                reduce_scatter(rt, z, x, comm_type=comm_type)
                torch.npu.synchronize()

                if dtype == torch.int32:
                    assert torch.equal(standard, z)
                else:
                    # HCCL's reduce order may differ from the kernel's atomic-add
                    # order at >2 ranks: allow the fp16/bf16 rounding slack.
                    torch.testing.assert_close(standard, z, rtol=1e-3, atol=1e-3)

                # AllReduce of the same input, referenced against HCCL.
                with torch.device("npu"):
                    standard_ar = x.clone()
                    z2 = torch.empty_like(x)
                dist.all_reduce(standard_ar, op=dist.ReduceOp.SUM)
                torch.npu.synchronize()
                all_reduce(rt, z2, x, comm_type=comm_type)
                torch.npu.synchronize()

                if dtype == torch.int32:
                    assert torch.equal(standard_ar, z2)
                else:
                    torch.testing.assert_close(standard_ar, z2, rtol=1e-3, atol=1e-3)


def _stress_worker(rank, world_size, comm_type):
    """Back-to-back calls walk the parity double-buffer slots: a rank that
    skews generations would read the previous round's slot contents."""
    with hccl_context(rank):
        tp_size, dp_size, _, _ = comm_sizes(comm_type, world_size)
        rt = Runtime(rank, size=500, rank=rank, tp_size=tp_size, dp_size=dp_size)

        stress_iters = int(os.getenv("CCL_STRESS_ITERS", "50"))
        dim1, dim2 = 512, 7168
        with torch.device("npu"):
            x = torch.empty(dim1, dim2, dtype=torch.float16)
            z = torch.empty(dim1 * world_size, dim2, dtype=torch.float16)
        for it in range(stress_iters):
            v = 1.0 + it
            x.fill_(v)
            torch.npu.synchronize()
            all_gather(rt, z, x, comm_type=comm_type)
            torch.npu.synchronize()
            expected = torch.full_like(z, v)
            assert torch.equal(z, expected), f"AG stress round {it}: stale slot contents"

        with torch.device("npu"):
            y = torch.empty(dim1, dim2, dtype=torch.float16)
            z = torch.empty(dim1, dim2, dtype=torch.float16)
        for it in range(stress_iters):
            v = 1.0 + it
            y.fill_(v)
            torch.npu.synchronize()
            all_reduce(rt, z, y, comm_type=comm_type)
            torch.npu.synchronize()
            expected = torch.full_like(z, world_size * v)
            assert torch.equal(z, expected), f"AR stress round {it}: stale slot contents"


@pytest.mark.multi_npu
@pytest.mark.parametrize("comm_type", [0, 1], ids=["tp", "dp"])
def test_rdma_all_gather(distributed_world_size, comm_type):
    run_ranks(_ag_worker, distributed_world_size, comm_type)


@pytest.mark.multi_npu
@pytest.mark.parametrize("comm_type", [0, 1], ids=["tp", "dp"])
def test_rdma_reduce_scatter_allreduce(distributed_world_size, comm_type):
    run_ranks(_rs_ar_worker, distributed_world_size, comm_type)


@pytest.mark.multi_npu
@pytest.mark.parametrize("comm_type", [0, 1], ids=["tp", "dp"])
def test_rdma_back_to_back_stress(distributed_world_size, comm_type):
    run_ranks(_stress_worker, distributed_world_size, comm_type)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-m", "multi_npu", *sys.argv[1:]]))
