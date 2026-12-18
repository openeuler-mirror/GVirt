#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""Test the concat kernel: pack a variable number of input tensors (any dtype)
into one contiguous flat byte buffer, matching torch.cat(..., dim=-1) on a
common contiguous layout. The kernel is byte-wise, so inputs of different
shapes/dtypes may be packed as long as the output byte count equals the sum of
the input byte counts.

Covers small sizes (dtype / input count / odd byte tail sweep), large sizes
(multi-core stride path), and the minimax_m2 packedSend workload. Collected by
the default pytest run; also directly executable:
``python tests/kernels/test_concat.py``.
"""

import os
import sys

import numpy as np
import pytest
import torch
import torch_npu  # noqa: F401

from xlite._C import concat

XLITE_COVERAGE_KERNEL_PREFIXES = ("concat",)

DTYPE_LIST = [torch.float16, torch.bfloat16, torch.float32, torch.int32, torch.int8]
N_INPUTS_LIST = [1, 2, 3, 4, 5, 6, 7, 8]
SEG_ELEMS_LIST = [1, 3, 7, 16, 100, 1024, 10000]

LARGE_DTYPES = [torch.float16, torch.bfloat16]
LARGE_N_INPUTS = [1, 2, 3, 8]
LARGE_SEG_ELEMS = [100_000, 1_000_000, 5_000_000]

# minimax_m2 packedSend: hiddenSize=3072, n_routed_experts=256, bfloat16
# hidden state, FP32 gate weights and BIT1 routing (~m*32 bytes), i.e.
# totalBytes ~ m * 7200 bytes for m tokens.
MINIMAX_M = [8, 512, 4096, 32768]

# Each case needs inputs+output (~2x totalBytes) resident at once. Keep the
# limit in sync with the session runtime pool from conftest.py; raise
# XLITE_TEST_RUNTIME_MB to admit the larger cases.
POOL_MB = int(os.environ.get("XLITE_TEST_RUNTIME_MB", "512"))
MAX_BYTES = POOL_MB * 1024 * 1024 // 2


def elem_size(dtype):
    return torch.tensor([], dtype=dtype).element_size()


def to_numpy(t):
    """cpu().numpy() safe for all dtypes incl. bfloat16."""
    return t.cpu().to(torch.float32).numpy()


def check_flat_concat(runtime, dtype, n_inputs, seg_elems):
    """Pack n_inputs flat tensors (each seg_elems elements) into one flat output."""
    inputs = [torch.randn(seg_elems, dtype=dtype) for _ in range(n_inputs)]
    if dtype in (torch.int32, torch.int8):
        for x in inputs:
            x.random_(-100, 100)
    out = torch.empty(seg_elems * n_inputs, dtype=dtype)

    torch.npu.synchronize()
    concat(runtime, inputs, out)
    torch.npu.synchronize()

    got = to_numpy(out)
    ref = np.concatenate([to_numpy(x) for x in inputs], axis=0)
    assert np.array_equal(got, ref), f"mismatch\n  got={got[:16]}\n  ref={ref[:16]}"


def check_mixed_dtypes(runtime, input_specs):
    """Pack inputs of different dtypes/shapes by raw bytes.

    input_specs: list of (dtype, numel). The output is a flat INT8 buffer whose
    byte count equals the sum of input byte counts.
    """
    inputs = []
    total_bytes = 0
    for dtype, numel in input_specs:
        x = torch.randn(numel, dtype=dtype)
        if dtype in (torch.int32, torch.int8):
            x.random_(-100, 100)
        inputs.append(x)
        total_bytes += numel * elem_size(dtype)

    out = torch.empty(total_bytes, dtype=torch.int8)

    torch.npu.synchronize()
    concat(runtime, inputs, out)
    torch.npu.synchronize()

    # Compare raw bytes: re-interpret each input as uint8 (byte view), not via
    # float32 (which would reinterpret the wrong bytes).
    got = out.cpu().view(torch.uint8).numpy()
    ref = np.concatenate([x.cpu().view(torch.uint8).numpy() for x in inputs], axis=0)
    assert np.array_equal(got, ref), "raw-byte mismatch"


@pytest.mark.parametrize("seg_elems", SEG_ELEMS_LIST, ids=lambda x: f"seg{x}")
@pytest.mark.parametrize("n_inputs", N_INPUTS_LIST, ids=lambda x: f"n{x}")
@pytest.mark.parametrize("dtype", DTYPE_LIST, ids=lambda x: str(x).removeprefix("torch."))
def test_concat(runtime, dtype, n_inputs, seg_elems):
    check_flat_concat(runtime, dtype, n_inputs, seg_elems)


@pytest.mark.parametrize("seg_elems", LARGE_SEG_ELEMS, ids=lambda x: f"seg{x}")
@pytest.mark.parametrize("n_inputs", LARGE_N_INPUTS, ids=lambda x: f"n{x}")
@pytest.mark.parametrize("dtype", LARGE_DTYPES, ids=lambda x: str(x).removeprefix("torch."))
def test_concat_large(runtime, dtype, n_inputs, seg_elems):
    # totalBytes crosses block_num*dataBufSize (tens of MB) so all cores engage.
    total_bytes = seg_elems * n_inputs * elem_size(dtype)
    if total_bytes > MAX_BYTES:
        pytest.skip(f"needs {total_bytes} bytes per buffer, pool is {POOL_MB} MB")
    check_flat_concat(runtime, dtype, n_inputs, seg_elems)


@pytest.mark.parametrize("m", MINIMAX_M, ids=lambda x: f"m{x}")
def test_concat_minimax_m2(runtime, m):
    spec = [
        (torch.bfloat16, m * 3072),  # input hidden state
        (torch.float32, m * 256),  # gate weights
        (torch.int8, m * 32),  # routing (~m*n_experts/8 bytes)
    ]
    total_bytes = sum(numel * elem_size(dtype) for dtype, numel in spec)
    if total_bytes > MAX_BYTES:
        pytest.skip(f"needs {total_bytes} bytes per buffer, pool is {POOL_MB} MB")
    check_mixed_dtypes(runtime, spec)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
