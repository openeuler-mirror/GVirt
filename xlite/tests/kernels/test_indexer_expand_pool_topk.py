# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
"""Compact TP exchange preserves token indices, ragged rows and causal tails."""

import ctypes
import os
from pathlib import Path

import pytest
import torch
import torch_npu  # noqa: F401

import xlite
import xlite._C  # noqa: F401

XLITE_COVERAGE_KERNEL_PREFIXES = ("indexer_expand_pool_topk",)


@pytest.mark.parametrize("lengths", [[13, 19], [1, 64, 3, 7, 2, 31, 8, 5]])
def test_expand_ragged_pool_indices(lengths):
    library = Path(
        os.environ.get(
            "XLITE_COMMON_KERNEL_TEST_LIBRARY",
            str(Path(xlite.__file__).resolve().parent / "lib/libxlite_kernels_common_npu.so"),
        )
    )
    kernel = ctypes.CDLL(str(library)).aclrtlaunch_indexer_expand_pool_topk
    u32, ptr = ctypes.c_uint32, ctypes.c_void_p
    kernel.argtypes = [u32, ptr] + [ptr] * 4 + [u32] * 9
    capacity, rows = max(lengths), sum(lengths)
    bounds = [0]
    pools = torch.full((len(lengths) * capacity, 512), -123, dtype=torch.int32)
    logical = []
    for rank, length in enumerate(lengths):
        # Sorted distinct pool ids, including histories beyond 64K tokens.
        selected = torch.arange(512, dtype=torch.int32).expand(length, -1).clone()
        selected += (rank + 1) * 1024
        pools[rank * capacity : rank * capacity + length] = selected
        logical.append(selected)
        bounds.append(bounds[-1] + length)
    positions = torch.tensor(([0, 1, 2, 3, 127, 2046, 2047, 2048, 65535, 131071] * rows)[:rows], dtype=torch.int64)
    selected = torch.cat(logical)
    # Default dense rows must carry the identity pool template.
    selected[positions < 2048] = torch.arange(512, dtype=torch.int32)
    for rank, length in enumerate(lengths):
        pools[rank * capacity : rank * capacity + length] = selected[bounds[rank] : bounds[rank + 1]]
    expected = torch.full((rows, 2176), -1, dtype=torch.int32)
    expected[:, :2048] = (selected[:, :, None] * 4 + torch.arange(4)).reshape(rows, 2048)
    for row, pos in enumerate(positions.tolist()):
        tail = (pos + 1) // 4 * 4
        col = min(tail, 2048)
        count = pos + 1 - tail
        expected[row, col : col + 3] = torch.tensor(
            [tail + t if t < count else -1 for t in range(3)], dtype=torch.int32
        )
    source, pos, identity = pools.npu(), positions.npu(), torch.arange(2048, dtype=torch.int32).npu()
    storage = torch.full((rows + 2, 2176), -77, dtype=torch.int32, device="npu")
    ends = (bounds[1:] + [rows] * 7)[:7]
    kernel(
        40,
        torch.npu.current_stream().npu_stream,
        source.data_ptr(),
        pos.data_ptr(),
        storage[1:-1].data_ptr(),
        identity.data_ptr(),
        rows,
        capacity,
        *ends,
    )
    torch.npu.synchronize()
    assert torch.equal(storage[1:-1].cpu(), expected.cpu())
    assert bool(torch.all(storage[0] == -77)) and bool(torch.all(storage[-1] == -77))
