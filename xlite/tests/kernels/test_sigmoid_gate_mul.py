#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
import sys

import pytest
import torch
import torch_npu  # noqa: F401

from xlite._C import sigmoid_gate_mul

XLITE_COVERAGE_KERNEL_PREFIXES = ("sigmoid_gate_mul_",)


def torch_sigmoid_gate_mul(attn, gate):
    return attn * torch.sigmoid(gate.float()).to(attn.dtype)


def torch_sigmoid_gate_mul_add(attn, gate, add):
    return (attn.float() * torch.sigmoid(gate.float()) + add.float()).to(attn.dtype)


DTYPES = [torch.bfloat16, torch.float16]
SHAPES = [
    (1, 128),
    (8, 512),
    (41, 2048),
    (16, 4096),
    (64, 128),
    # Non-calcPad-aligned dims exercise the tail chunk: dim=2000 leaves a 16-element
    # tail (32B whole-block tail copy); dim=1992 an 8-element tail (16B byte-exact
    # b16 tail copy in CopyGmToUbufAligned/CopyUbufToGmAligned); fused-add uses the
    # same transfer shape as attn, so its tail path is covered too.
    (3, 2000),
    (3, 1992),
]


# Cover: small/large token counts, tile boundary (dim>2048), Qwen-like q_dim=2048,
# and in-place path used by model ForwardAttn.
@pytest.mark.parametrize("fused_add", [True, False], ids=lambda x: ("" if x else "no") + "fused_add")
@pytest.mark.parametrize("broadcast", [True, False], ids=lambda x: ("" if x else "no") + "broadcast")
@pytest.mark.parametrize("inplace", [True, False], ids=lambda x: ("" if x else "no") + "inplace")
@pytest.mark.parametrize("shape", SHAPES, ids=lambda x: str(x))
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda x: str(x).removeprefix("torch."))
def test_sigmoid_gate_mul(runtime, dtype, shape, inplace, broadcast, fused_add):
    num_tokens, dim = shape

    attn = torch.randn(num_tokens, dim, dtype=dtype)
    gate = torch.randn(num_tokens, 1 if broadcast else dim, dtype=dtype)
    add = torch.randn(num_tokens, dim, dtype=dtype) if fused_add else None
    if fused_add:
        standard = torch_sigmoid_gate_mul_add(attn, gate, add)
    else:
        standard = torch_sigmoid_gate_mul(attn, gate)

    if inplace:
        out = attn.clone()
        torch.npu.synchronize()
        sigmoid_gate_mul(runtime, out, gate, out, add)
        torch.npu.synchronize()
    else:
        out = torch.empty(num_tokens, dim, dtype=dtype)
        torch.npu.synchronize()
        sigmoid_gate_mul(runtime, attn, gate, out, add)
        torch.npu.synchronize()

    torch.testing.assert_close(standard, out, rtol=1e-2, atol=1e-3)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
