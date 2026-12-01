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

num_v_heads = 16

DTYPES = [torch.bfloat16, torch.float16, torch.float32]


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


CASES = itertools.chain(itertools.product(DTYPES, [torch.float32]), zip(DTYPES, DTYPES))


@pytest.mark.parametrize("dtype,bias_dtype", dict.fromkeys(CASES), ids=lambda x: str(x))
def test_beta_decay_native(runtime, dtype, bias_dtype):
    b, a = (torch.randn(67, 48, dtype=dtype) for _ in range(2))
    log = torch.randn(48, dtype=torch.float32) * 0.5
    bias = torch.randn(48, dtype=bias_dtype)
    beta, gate = torch.empty_like(b), torch.empty_like(a, dtype=torch.float32)
    expected_beta = torch.sigmoid(b.float()).to(dtype)
    expected_gate = -log.exp()[None] * torch.nn.functional.softplus(a.float() + bias.float()[None])
    torch.npu.synchronize()
    beta_decay(runtime, b, a, log, bias, beta, gate, 67, 1, 48)
    torch.testing.assert_close(beta.cpu(), expected_beta.cpu(), rtol=0.004, atol=0.002)
    torch.testing.assert_close(gate.cpu(), expected_gate.cpu(), rtol=1e-4, atol=1e-5)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
