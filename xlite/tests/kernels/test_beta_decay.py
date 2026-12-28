#!/usr/bin/env/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""Correctness tests for beta_decay and its native FP32-gate variant.

Covers the full batch/sequence/dtype matrix and mixed activation/bias dtypes.
Collected by the default pytest run; also directly executable:
``python tests/kernels/test_beta_decay.py``.
"""

import itertools
import sys

import pytest
import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401

from xlite._C import Runtime, beta_decay

XLITE_COVERAGE_KERNEL_PREFIXES = ("beta_decay_",)

num_v_heads = 16

DTYPES = [torch.bfloat16, torch.float16, torch.float32]

# The host envelope for num_v_heads (csrc/kernels/kernel_param.h
# BETA_DECAY_MAX_V_HEADS); the guard rejects anything wider (issue #69).
BETA_DECAY_MAX_V_HEADS = 5120


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda x: str(x))
@pytest.mark.parametrize("seq_len", range(13), ids=lambda x: f"seq_len{x}")
@pytest.mark.parametrize("batch", range(1, 9), ids=lambda x: f"batch{x}")
def test_beta_decay(runtime, batch, seq_len, dtype):
    seq_len = 2**seq_len
    b = torch.randn(batch, seq_len, num_v_heads, dtype=dtype)
    a = torch.randn(batch, seq_len, num_v_heads, dtype=dtype)
    A_log = torch.randn(num_v_heads, dtype=dtype)
    dt_bias = torch.randn(num_v_heads, dtype=dtype)

    my_beta = torch.zeros(batch, seq_len, num_v_heads, dtype=dtype)
    my_g = torch.zeros(batch, seq_len, num_v_heads, dtype=dtype)

    torch.npu.synchronize()

    beta_decay(runtime, b, a, A_log, dt_bias, my_beta, my_g, batch, seq_len, num_v_heads)

    torch_beta = torch.sigmoid(b.float())
    torch_beta = torch_beta.to(b.dtype)
    soft = F.softplus(a.float() + dt_bias.float().unsqueeze(0).unsqueeze(0))
    torch_g = -A_log.float().exp().unsqueeze(0).unsqueeze(0) * soft
    torch_g = torch_g.to(a.dtype)

    torch.testing.assert_close(torch_beta, my_beta, rtol=1e-2, atol=1e-3)
    torch.testing.assert_close(torch_g, my_g, rtol=1e-2, atol=1e-3)


@pytest.mark.parametrize("heads", [96, 192], ids=lambda x: f"h{x}")
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda x: str(x))
def test_beta_decay_vheads_boundary(runtime, dtype, heads):
    """Multi-repeat Cast windows on the fp16/bf16 path (issue #69).

    calcRepeat = ceil(num_v_heads / 64) spans two repeat windows at heads=96
    and three at heads=192, so both the narrow-side repeat stride (4 blocks vs
    the pre-fix symmetric 8/8) and the fp32-width envelope derivation are live;
    pre-fix, the envelope covered only ceil(num_v_heads / 128) windows, leaving
    the rest of the row unwritten or mis-addressed. fp32 has no Cast and must
    be exact at any head count.
    """
    batch, seq_len = 2, 5
    b = torch.randn(batch, seq_len, heads, dtype=dtype)
    a = torch.randn(batch, seq_len, heads, dtype=dtype)
    A_log = torch.randn(heads, dtype=dtype)
    dt_bias = torch.randn(heads, dtype=dtype)

    my_beta = torch.zeros(batch, seq_len, heads, dtype=dtype)
    my_g = torch.zeros(batch, seq_len, heads, dtype=dtype)

    torch.npu.synchronize()

    beta_decay(runtime, b, a, A_log, dt_bias, my_beta, my_g, batch, seq_len, heads)

    torch_beta = torch.sigmoid(b.float())
    torch_beta = torch_beta.to(b.dtype)
    soft = F.softplus(a.float() + dt_bias.float().unsqueeze(0).unsqueeze(0))
    torch_g = -A_log.float().exp().unsqueeze(0).unsqueeze(0) * soft
    torch_g = torch_g.to(a.dtype)

    torch.testing.assert_close(torch_beta, my_beta, rtol=1e-2, atol=1e-3)
    torch.testing.assert_close(torch_g, my_g, rtol=1e-2, atol=1e-3)


def test_beta_decay_vheads_envelope_guard(runtime):
    """Host fail-fasts on num_v_heads beyond the kernel UB envelope (issue #69).

    The kernel derives its zero-based UB layout and uint8 repeat counts from
    num_v_heads; a wider head count silently overflows the UB budget, so the
    host rejects it before launch instead of producing corrupt beta/gate.
    """
    heads = BETA_DECAY_MAX_V_HEADS + 1
    b = torch.randn(1, 1, heads, dtype=torch.float16)
    a = torch.randn(1, 1, heads, dtype=torch.float16)
    A_log = torch.randn(heads, dtype=torch.float16)
    dt_bias = torch.randn(heads, dtype=torch.float16)
    beta = torch.zeros(1, 1, heads, dtype=torch.float16)
    g = torch.zeros(1, 1, heads, dtype=torch.float16)

    torch.npu.synchronize()
    with pytest.raises(
        RuntimeError,
        match=r"exceeds the supported envelope \(num_v_heads <= "
        rf"{BETA_DECAY_MAX_V_HEADS}\)",
    ):
        beta_decay(runtime, b, a, A_log, dt_bias, beta, g, 1, 1, heads)
    torch.npu.synchronize()


CASES = itertools.chain(itertools.product(DTYPES, [torch.float32]), zip(DTYPES, DTYPES))


@pytest.mark.parametrize("heads", [48, 192], ids=lambda x: f"h{x}")
@pytest.mark.parametrize("dtype,bias_dtype", dict.fromkeys(CASES), ids=lambda x: str(x))
def test_beta_decay_native(runtime, dtype, bias_dtype, heads):
    # heads=192 crosses the 64-lane repeat-window boundary on the fp32-gate
    # output arm; only this native entry reaches that arm, so the plain-dtype
    # boundary test above does not cover it.
    b, a = (torch.randn(67, heads, dtype=dtype) for _ in range(2))
    log = torch.randn(heads, dtype=torch.float32) * 0.5
    bias = torch.randn(heads, dtype=bias_dtype)
    beta, gate = torch.empty_like(b), torch.empty_like(a, dtype=torch.float32)
    expected_beta = torch.sigmoid(b.float()).to(dtype)
    expected_gate = -log.exp()[None] * torch.nn.functional.softplus(a.float() + bias.float()[None])
    torch.npu.synchronize()
    beta_decay(runtime, b, a, log, bias, beta, gate, 67, 1, heads)
    torch.testing.assert_close(beta.cpu(), expected_beta.cpu(), rtol=0.004, atol=0.002)
    torch.testing.assert_close(gate.cpu(), expected_gate.cpu(), rtol=1e-4, atol=1e-5)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
