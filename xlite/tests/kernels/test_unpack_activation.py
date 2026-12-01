#!/usr/bin/python3
#
# Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""Test unpack_activation: split INT8 activations into packed INT4 nibbles.

Each token's low/high 4-bit halves are written to adjacent output rows
([2m, n/2]). Collected by the default pytest run; also directly executable:
``python tests/kernels/test_unpack_activation.py``.
"""

import sys

import pytest
import torch
import torch_npu  # noqa: F401

from xlite._C import unpack_activation

CASES = [
    pytest.param(20, 64, id="m20-n64"),
    pytest.param(100, 6144, id="m100-n6144"),
    pytest.param(20000, 2048, id="m20000-n2048"),
]


def pack_int4_to_int8(x):
    if x.dtype != torch.int8:
        raise TypeError(f"dtype of x should be int8, but get: {x.dtype}")
    if x.shape[-1] % 2 != 0:
        raise ValueError(f"last dim should be even, but get: {x.shape}")
    # int8 采用小法端计算
    a = x[..., 1::2]
    b = x[..., 0::2]
    b_adjusted = torch.where(b < 0, b + 16, b)

    result = a * 16 + b_adjusted
    return result


def msd_split_activation_int8(activation_int8):
    """将 INT8 激活拆分为高 4bit 和低 4bit (interleaved per token, adjacent rows).

    Output layout [2m, k_half] (k_half = n/2): for token r, output row 2r holds the low
    nibbles and row 2r+1 holds the high nibbles — i.e. each token's low/high halves are
    placed in adjacent rows rather than split into two disjoint column regions. This
    matches the kernel's native [2m, k_half] interleaved-row output directly.
    """
    # 高 4bit: 算术右移 = floor(x/16), 值域 [-8, 7].
    # 必须用整型算术右移而非浮点除法+to(int8): 后者按向零截断(trunc)取整, 对负数
    # (如 x=-27: trunc=-1, floor=-2) 会与 kernel 的 floor 高 nibble 不一致, 破坏
    # 补码恒等式 x = high4*16 + (low4_raw & 0x0F).
    high4 = (activation_int8.to(torch.int32) >> 4).to(torch.int8)
    # 低 4bit: 先转 uint8 消除符号位干扰，再取低 4bit，值域 [0, 15]
    low4 = (activation_int8 & 0x0F).to(torch.float16) - 8
    low4 = pack_int4_to_int8(low4.to(torch.int8))
    high4 = pack_int4_to_int8(high4)
    # 同一 token 的低/高 4bit 放相邻行: row 2r = low, row 2r+1 = high
    m = activation_int8.shape[0]
    merged = torch.stack([low4, high4], dim=1).reshape(2 * m, -1)
    return merged


@pytest.mark.parametrize("m,n", CASES)
def test_unpack_activation(runtime, m, n):
    x = torch.randint(low=-128, high=128, size=(m, n), dtype=torch.int8)
    # 输出为 [2m, n/2]: 同一 token 的低/高 4bit 写入相邻行 (row 2r / 2r+1)
    z = torch.empty(2 * m, n // 2, dtype=torch.int8)

    # Compute the reference on CPU: the int32 arithmetic right shift dispatches
    # torch_npu into GraphEngine compilation, whose initialization fails here,
    # before any kernel work happens.
    expected_z = msd_split_activation_int8(x.cpu())

    torch.npu.synchronize()
    unpack_activation(runtime, x, z)
    torch.npu.synchronize()

    torch.testing.assert_close(expected_z, z.cpu(), atol=1, rtol=1 / 128, msg=f"unpack_activation [{m}, {n}]")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
