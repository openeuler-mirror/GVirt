#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""Test for the split kernel: deinterleave a flat byte buffer holding
``num_packets`` packets, each packet composed of several segments whose byte
sizes are given by ``sizes``. For packet i and segment j:
  copy sizes[j] bytes -> outputs[j] + i*sizes[j]
This mirrors the MoE packed-recv deinterleaving path.

Covers the undersized-output guard, a small correctness sweep (dtype /
num_packets / segment counts), large sizes (multi-core stride path), and the
minimax_m2 packedRecv workload. Collected by pytest; also directly executable:
``python tests/kernels/test_split.py``.
"""

import os
import sys

import numpy as np
import pytest
import torch
import torch_npu  # noqa: F401

from xlite._C import split

XLITE_COVERAGE_KERNEL_PREFIXES = ("split",)

DTYPE_LIST = [torch.float16, torch.bfloat16, torch.float32, torch.int32, torch.int8]
PACKETS_LIST = [1, 2, 4, 8]

SIZES_ELEMS_LIST = [
    [1],
    [100],
    [1, 1],
    [7, 3],
    [16, 32, 64],
    [1, 2, 3, 4, 5, 6, 7, 8],  # 8 segments (max supported)
    [1024, 256, 128],
]

LARGE_DTYPES = [torch.float16, torch.bfloat16]
LARGE_SEG_ELEMS = [100_000, 1_000_000, 3_000_000]

# minimax_m2 packedRecv: after AllGather, packedRecv = totalBytes * defDpSize; with
# defDpSize packets, each packet = [input m*3072*2B, weights m*256*4B, routing m*32B].
# m=32768 gives ~230 MB/packet; simulate defDpSize via num_packets.
MINIMAX_M = 32768
MINIMAX_CASES = [
    pytest.param(1, torch.bfloat16, id="n1-bfloat16"),
    pytest.param(2, torch.float16, id="n2-float16"),
]

# Each case needs input+outputs (~2x totalBytes) resident at once. Keep the
# limit in sync with the session runtime pool from conftest.py; raise
# XLITE_TEST_RUNTIME_MB to admit the larger cases.
POOL_MB = int(os.environ.get("XLITE_TEST_RUNTIME_MB", "512"))
MAX_BYTES = POOL_MB * 1024 * 1024 // 2


def elem_size(dtype):
    return torch.tensor([], dtype=dtype).element_size()


def to_numpy(t):
    """cpu().numpy() safe for all dtypes incl. bfloat16."""
    return t.cpu().to(torch.float32).numpy()


def check_split(runtime, num_packets, sizes_elems, dtype, msg):
    """num_packets packets, each holding segments of sizes_elems[j] elements."""
    es = elem_size(dtype)
    sizes_bytes = [s * es for s in sizes_elems]
    total_elems = sum(sizes_elems) * num_packets

    in_ = torch.randn(total_elems, dtype=dtype)
    if dtype in (torch.int32, torch.int8):
        in_.random_(-100, 100)
    in_host = to_numpy(in_)

    outputs = [torch.empty(sizes_elems[j] * num_packets, dtype=dtype) for j in range(len(sizes_elems))]

    torch.npu.synchronize()
    split(runtime, in_, outputs, sizes_bytes, num_packets)
    torch.npu.synchronize()

    # CPU reference: walk packets, within each packet walk segments.
    ref = [np.zeros(sizes_elems[j] * num_packets, dtype=in_host.dtype) for j in range(len(sizes_elems))]
    off = 0
    for i in range(num_packets):
        for j in range(len(sizes_elems)):
            n = sizes_elems[j]
            ref[j][i * n : (i + 1) * n] = in_host[off : off + n]
            off += n

    for j in range(len(sizes_elems)):
        got = to_numpy(outputs[j])
        assert np.array_equal(got, ref[j]), f"{msg}: segment {j} mismatch\n  got={got[:16]}\n  ref={ref[j][:16]}"


def test_split_guard_too_small_output(runtime):
    # Public API; an external caller passing an undersized output[j] would
    # otherwise trigger an out-of-bounds device write. The host wrapper must
    # raise before launching the kernel.
    in0 = torch.randint(-100, 100, (16,), dtype=torch.int8)
    o_ok = torch.empty(8, dtype=torch.int8)
    o_small = torch.empty(4, dtype=torch.int8)  # needs 8
    with pytest.raises(RuntimeError) as exc:
        split(runtime, in0, [o_ok, o_small], [8, 8], 1)
        torch.npu.synchronize()
    assert "output[1]" in str(exc.value) and "bytes (4)" in str(exc.value)


@pytest.mark.parametrize("sizes_elems", SIZES_ELEMS_LIST, ids=lambda s: "x".join(map(str, s)))
@pytest.mark.parametrize("num_packets", PACKETS_LIST, ids=lambda x: f"n{x}")
@pytest.mark.parametrize("dtype", DTYPE_LIST, ids=lambda x: str(x).removeprefix("torch."))
def test_split_small(runtime, dtype, num_packets, sizes_elems):
    check_split(runtime, num_packets, sizes_elems, dtype, f"[small/{dtype}/{num_packets}/{sizes_elems}]")


@pytest.mark.parametrize("seg_elems", LARGE_SEG_ELEMS, ids=lambda x: f"seg{x}")
@pytest.mark.parametrize("num_packets", PACKETS_LIST, ids=lambda x: f"n{x}")
@pytest.mark.parametrize("dtype", LARGE_DTYPES, ids=lambda x: str(x).removeprefix("torch."))
def test_split_large(runtime, dtype, num_packets, seg_elems):
    # totalBytes crosses block_num*dataBufSize so all cores engage.
    total_bytes = seg_elems * num_packets * elem_size(dtype)
    if total_bytes > MAX_BYTES:
        pytest.skip(f"needs {total_bytes} bytes per buffer, pool is {POOL_MB} MB")
    # one dominant segment ~ minimax_m2 input segment, scaled
    sizes_elems = [seg_elems, seg_elems // 4, seg_elems // 64]  # 3 segments
    check_split(runtime, num_packets, sizes_elems, dtype, f"[large/{dtype}/{num_packets}/{seg_elems}]")


@pytest.mark.parametrize("num_packets,dtype", MINIMAX_CASES)
def test_split_minimax_m2(runtime, num_packets, dtype):
    # segment element counts (bf16 input / fp32 weights / int8 routing-ish)
    sizes_elems = [MINIMAX_M * 3072, MINIMAX_M * 256, MINIMAX_M * 32]
    # all segments share dtype for the test harness; sizes in elements
    total_bytes = sum(sizes_elems) * elem_size(dtype) * num_packets
    if total_bytes > MAX_BYTES:
        pytest.skip(f"needs {total_bytes} bytes per buffer, pool is {POOL_MB} MB")
    check_split(
        runtime,
        num_packets,
        sizes_elems,
        dtype,
        f"[minimax_m2/m={MINIMAX_M}/np={num_packets}/total={total_bytes / 1024 / 1024:.0f}MB]",
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
