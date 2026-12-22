#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY of even the implied warranty of MERCHANTABILITY or
# FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""Unit test for ``csrc/kernels/compressor_slot.h`` (FLAT compressed-slot
derivation).

The kernel derives, per request b and compressed row j
(compressedPos = cachedLen/r + j):

    slot = block_table[b][compressedPos / storageBs] * storageBs + compressedPos % storageBs

with the aclnnCompressorMetadata sentinel semantics (physical block id <= 0
-> -1: block 0 is the null block), and the exclusive prefix of the per-request
block counts is recomputed per program. Verified against a torch reference
mirroring ``_cxa_op_slot_mapping``'s op contract.

Collected by the default pytest run; also directly executable:
``python tests/kernels/test_compressor_slot.py``.
"""

import os
import sys

import pytest
import torch
import torch_npu  # noqa: F401

from xlite._C import compressor_slot

XLITE_COVERAGE_KERNEL_PREFIXES = ("compressor_slot_",)

STORAGE_BS = 128
OUT_FILL = -999  # sentinel: rows beyond `total` must stay untouched


def ref_slots(bt, cached_lens, q_lens, ratio, storage_bs):
    """Torch reference mirroring the aclnnCompressorMetadata FLAT contract."""
    # conftest injects device=npu into bare constructors — pin everything to CPU.
    bt = bt.cpu()
    cached_lens = cached_lens.cpu()
    q_lens = q_lens.cpu()
    rows = []
    for b in range(bt.shape[0]):
        cl, q = int(cached_lens[b]), int(q_lens[b])
        n_b = ((cl + q) // ratio) - (cl // ratio)
        cl_q = cl // ratio
        for j in range(n_b):
            cpos = cl_q + j
            block_id = int(bt[b][cpos // storage_bs])
            rows.append(-1 if block_id <= 0 else block_id * storage_bs + cpos % storage_bs)
    return torch.tensor(rows, dtype=torch.int32, device="cpu")


def run_case(runtime, bt, cached_lens, q_lens, ratio, storage_bs):
    batch = bt.shape[0]
    total = ref_slots(bt.cpu(), cached_lens, q_lens, ratio, storage_bs).shape[0]
    cap = total + 8
    out = torch.full((cap,), OUT_FILL, dtype=torch.int32, device="npu")
    bt_npu = bt.to("npu")
    cl_npu = cached_lens.to(torch.int32).to("npu")
    ql_npu = q_lens.to(torch.int32).to("npu")
    torch.npu.synchronize()
    compressor_slot(runtime, bt_npu, cl_npu, ql_npu, out, batch, ratio, storage_bs)
    torch.npu.synchronize()
    return out.cpu(), total


@pytest.mark.parametrize("ratio", [1, 2, 128])
def test_fresh_prefill(runtime, ratio):
    """cached=0, one multi-block prefill request."""
    q_len = 8 * ratio + 3
    n_blocks = (q_len + ratio * STORAGE_BS - 1) // (ratio * STORAGE_BS) + 1
    bt = torch.zeros(1, n_blocks, dtype=torch.int32)
    bt[0] = torch.arange(1, n_blocks + 1)
    out, total = run_case(runtime, bt, torch.zeros(1), torch.tensor([q_len]), ratio, STORAGE_BS)
    assert total == q_len // ratio  # complete groups only; tail waits for next chunk
    assert torch.equal(out[:total], ref_slots(bt, torch.zeros(1), torch.tensor([q_len]), ratio, STORAGE_BS))
    assert torch.all(out[total:] == OUT_FILL)


def test_decode_across_blocks(runtime):
    """cached spans multiple storage blocks; block-table walk crosses rows."""
    ratio, storage_bs = 2, 4  # small storage to force frequent block crossings
    cl, q = 13, 1
    n_blocks = ((cl + q + ratio - 1) // ratio + storage_bs - 1) // storage_bs + 1
    bt = torch.zeros(1, n_blocks, dtype=torch.int32)
    bt[0] = torch.arange(7, 7 + n_blocks)  # non-zero ids, distinct per block
    out, total = run_case(runtime, bt, torch.tensor([cl]), torch.tensor([q]), ratio, storage_bs)
    assert total == ((cl + q) // ratio) - (cl // ratio)
    assert torch.equal(out[:total], ref_slots(bt, torch.tensor([cl]), torch.tensor([q]), ratio, storage_bs))


def test_null_block_sentinel(runtime):
    """Block id 0 is the null block -> -1 sentinel, matching the aclnn op."""
    bt = torch.tensor([[0, 5, 6]], dtype=torch.int32)
    cl, q, ratio, storage_bs = 0, 3 * STORAGE_BS, 1, STORAGE_BS
    out, total = run_case(runtime, bt, torch.tensor([cl]), torch.tensor([q]), ratio, storage_bs)
    ref = ref_slots(bt, torch.tensor([cl]), torch.tensor([q]), ratio, storage_bs)
    assert total == ref.shape[0]
    assert torch.equal(out[:total], ref)
    assert (out[:total] == -1).sum() == STORAGE_BS  # rows in block 0 -> sentinel


def test_mixed_batch(runtime):
    """Multi-request batch: prefix math, zero-count rows, mixed cached/prefill."""
    ratio, storage_bs = 2, 8
    cached = torch.tensor([0, 16, 3, 0, 4096])
    q_lens = torch.tensor([64, 1, 9, 0, 17])
    n_blocks = 260
    bt = torch.zeros(5, n_blocks, dtype=torch.int32)
    for b in range(5):
        bt[b] = torch.arange(1 + 300 * b, 1 + 300 * b + n_blocks)
    out, total = run_case(runtime, bt, cached, q_lens, ratio, storage_bs)
    ref = ref_slots(bt, cached, q_lens, ratio, storage_bs)
    assert total == ref.shape[0]
    assert torch.equal(out[:total], ref)
    assert torch.all(out[total:] == OUT_FILL)


def test_batch_exceeds_grid(runtime):
    """total lines >> aivNum exercises the grid-stride loop (each program owns
    several lines, plus the per-program prefix recomputation)."""
    ratio, storage_bs = 1, STORAGE_BS
    batch = 96
    q = 25  # 96*25/16 = 150 lines, well beyond the AIV count
    bt = torch.zeros(batch, 2, dtype=torch.int32)
    bt[:, 0] = torch.arange(1, batch + 1)
    cached = torch.zeros(batch)
    q_lens = torch.full((batch,), q)
    out, total = run_case(runtime, bt, cached, q_lens, ratio, storage_bs)
    ref = ref_slots(bt, cached, q_lens, ratio, storage_bs)
    assert total == batch * q
    assert torch.equal(out[:total], ref)


def test_padded_block_table_stride(runtime):
    """bt row stride > width: production SliceViews leave stride[0] > shape[1],
    so the kernel must honor the passed stride and never read the padding."""
    ratio, storage_bs = 1, STORAGE_BS
    batch, width, stride = 2, 2, 4
    pad = torch.full((batch, stride), 987654, dtype=torch.int32)
    pad[:, :width] = torch.arange(1, batch * width + 1).reshape(batch, width)
    cached = torch.zeros(batch)
    q_lens = torch.full((batch,), width * storage_bs)  # cpos reaches block idx width-1
    out, total = run_case(runtime, pad, cached, q_lens, ratio, storage_bs)
    ref = ref_slots(pad, cached, q_lens, ratio, storage_bs)
    assert total == batch * width * storage_bs
    assert torch.equal(out[:total], ref)


def test_zero_total(runtime):
    """All counts zero -> kernel writes nothing; out stays untouched."""
    bt = torch.zeros(2, 4, dtype=torch.int32)
    out = torch.full((8,), OUT_FILL, dtype=torch.int32, device="npu")
    cl = torch.zeros(2, dtype=torch.int32, device="npu")
    ql = torch.zeros(2, dtype=torch.int32, device="npu")
    torch.npu.synchronize()
    compressor_slot(runtime, bt.to("npu"), cl, ql, out, 2, 1, STORAGE_BS)
    torch.npu.synchronize()
    assert torch.all(out == OUT_FILL)


if __name__ == "__main__":
    sys.exit(pytest.main([os.path.abspath(__file__)]))
