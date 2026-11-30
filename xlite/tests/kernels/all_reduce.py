#!/usr/bin/python3
#
# Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
# Usage:
#   TP (default): torchrun --nproc_per_node=2 --master_port=29500 all_reduce.py
#   4 cards TP:   torchrun --nproc_per_node=4 --master_port=29500 all_reduce.py
#   DP:           COMM_TYPE=1 torchrun --nproc_per_node=2 --master_port=29500 all_reduce.py
#   4 cards DP:   COMM_TYPE=1 torchrun --nproc_per_node=4 --master_port=29500 all_reduce.py
# ===============================================================================
import os

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

from xlite._C import Runtime, all_reduce

world_size = int(os.getenv("WORLD_SIZE", "1"))
rank = int(os.getenv("RANK", "0"))
local_rank = int(os.getenv("LOCAL_RANK", "0"))
comm_type = int(os.getenv("COMM_TYPE", "0"))  # 0=TP, 1=DP

dist.init_process_group("hccl")

# Configure communicator sizes and reference group per domain.
if comm_type == 1:  # DP: all ranks in one DP group
    tp_size = 1
    dp_size = world_size
    ref_group = dist.new_group(list(range(world_size)))
else:  # TP (default): all ranks in one TP group
    tp_size = world_size
    dp_size = 1
    ref_group = None  # default group is the TP group

rt = Runtime(local_rank, size=500, rank=rank, tp_size=tp_size, dp_size=dp_size)
torch.npu.set_device(local_rank)

domain = "DP" if comm_type == 1 else "TP"
passed = True
for dim1, dim2 in zip([1, 1, 2, 4, 8, 32, 512], [1, 37, 4, 16, 16, 32, 7168]):
    with torch.device("npu"):
        x = torch.rand(dim1, dim2, dtype=torch.float)
        standard = x.clone()
        z = torch.empty_like(x)

        dist.all_reduce(standard, op=dist.ReduceOp.SUM, group=ref_group)

        torch.npu.synchronize()
        all_reduce(rt, z, x, comm_type=comm_type)
        torch.npu.synchronize()

        try:
            torch.testing.assert_close(standard, z, atol=1e-5, rtol=1e-3)
        except AssertionError as e:
            print(
                f"{'=' * 50}\n"
                f"AllReduce ({domain}) result mismatch for dim ({dim1}, {dim2}) at rank {rank}. {e}\n"
                f"Expected: {standard}\n"
                f"Got: {z}\n",
                end="",
                flush=True,
            )
            passed = False

print(
    f"***** AllReduce ({domain}) test {'passed' if passed else 'failed'} on rank {rank}! *****\n",
    end="",
    flush=True,
)

# Consecutive-collective stress: identical shapes recycle the pool staging
# address across back-to-back calls, and per-iteration distinct payloads make
# cross-call data bleed fail loudly. Ranks other than rank 0 crawl with tiny
# copy chunks (copy_size knob) — the deterministic stand-in for a contended
# device — so rank 0's next staging copy lands while they are still fetching:
# without the trailing exit barrier this fails every round; with it, rank 0's
# collective cannot complete before the crawlers finish fetching.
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
    if not torch.equal(z, expected):
        nbad = (z != expected).sum().item()
        print(
            f"AllReduce ({domain}) stress round {it}: {nbad}/{z.numel()} elements corrupted "
            f"(sample {z[0, 0].item()}, expected {expected[0, 0].item()}) at rank {rank}",
            flush=True,
        )
        passed = False
        break

print(
    f"***** AllReduce ({domain}) stress {'passed' if passed else 'failed'} on rank {rank}! *****\n",
    end="",
    flush=True,
)
