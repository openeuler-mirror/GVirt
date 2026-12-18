#!/usr/bin/python3
#
# Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""xlite RMSNorm with a distributed variance all-reduce vs a hand-rolled
reference that sums per-token variances across ranks before normalizing.
"""

import sys

import pytest
import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

from tests.kernels.distributed import hccl_context, run_ranks
from xlite._C import Runtime, all_reduce, rmsnorm, rmsnorm_variance_only

XLITE_COVERAGE_KERNEL_PREFIXES = ("allreduce_", "norm_")

BATCH_SIZE = 64
DIM = 384
NORMEPS = 1e-6

# RMSNorm output is normalized (~O(1)), so allow ~2 output ulp per dtype: a bf16 ulp is ~0.004.
ATOL_RTOL = {
    torch.float16: (2e-3, 2e-3),
    torch.bfloat16: (8e-3, 8e-3),
}


def _worker(rank, world_size, dtype):
    with hccl_context(rank):
        rt = Runtime(rank, size=500, rank=rank, tp_size=world_size)

        with torch.device("npu"):
            x = torch.randn(BATCH_SIZE, DIM, dtype=dtype)
            weight = torch.randn(DIM, dtype=dtype)
            y = torch.empty(BATCH_SIZE, DIM, dtype=dtype)
            variance_xlite = torch.zeros(BATCH_SIZE, 1, dtype=torch.float32)

        # standard: per-token variance summed over ranks, then normalize.
        variance = x.float().pow(2).mean(-1, keepdim=True)
        dist.all_reduce(variance, op=dist.ReduceOp.SUM)
        variance = variance / world_size
        standard = (weight.float() * (x.float() * torch.rsqrt(variance + NORMEPS))).to(dtype)

        # xlite: variance-only pass, all-reduce it, then normalize with the
        # shared variance as input.
        torch.npu.synchronize()
        rmsnorm_variance_only(rt, x, variance_xlite, NORMEPS, norm_dim=DIM, cnt_per_token=1)
        all_reduce(rt, variance_xlite, variance_xlite)
        rmsnorm(rt, x, weight, y, NORMEPS, norm_dim=DIM, cnt_per_token=1, variance=variance_xlite)
        torch.npu.synchronize()

        atol, rtol = ATOL_RTOL[dtype]
        torch.testing.assert_close(standard, y, atol=atol, rtol=rtol)


@pytest.mark.multi_npu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def test_rmsnorm_full(distributed_world_size, dtype):
    run_ranks(_worker, distributed_world_size, dtype)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-m", "multi_npu", *sys.argv[1:]]))
