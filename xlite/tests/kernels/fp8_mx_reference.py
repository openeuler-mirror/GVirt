#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""CPU reference for the MXFP8 kernels (issue #47 T5 Phase B1): CEIL-algorithm e8m0
encoding, per-32-group quantization, and group dequant — shared by the matmul_mx
and quant_dynamic_mx test files."""

import numpy as np
import torch

FP8_E4M3_MAX = 448.0  # e4m3fn finite max; the CEIL algorithm maps absmax into [-448, 448]


def e8m0_ceil_byte(absmax):
    """Bit-exact mirror of the kernel's E8m0CeilByte: e = ceil(log2(a)) from the
    fp32 exponent field of a = absmax * fl(1/448) (the same rounded multiplier the
    kernel uses — dividing by 448.0 directly can differ by 1 ULP and flip e)."""
    inv448 = np.float32(1.0) / np.float32(448.0)
    a = (absmax.astype(np.float32) * inv448).view(np.uint32)
    exp = ((a >> 23) & 0xFF).astype(np.int32) - 127
    e = np.where(absmax > 0, exp + ((a & 0x7FFFFF) != 0).astype(np.int32), -127)
    return np.clip(e + 127, 0, 254).astype(np.uint8)  # 255 is the e8m0 NaN encoding


def mx_quant_cpu(x):
    """CEIL mx quant reference: (fp8 codes [m, k], e8m0 scale bytes [m, k/32]); scale = 2^(byte-127)."""
    with torch.device("cpu"):
        xf = x.to(torch.float32)
        m, k = xf.shape
        groups = k // 32
        g = xf.reshape(m, groups, 32)
        absmax = g.abs().amax(dim=-1).numpy()
        byte = e8m0_ceil_byte(absmax)
        scale = torch.from_numpy(np.power(np.float32(2.0), byte.astype(np.int32) - 127).astype(np.float32))
        xq = (g / scale.view(m, groups, 1)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return xq.view(m, k), torch.from_numpy(byte)


def dequant_mx(xq, scale_byte):
    """Group dequant in fp64: x_q * 2^(byte-127) per 32-element group."""
    with torch.device("cpu"):
        groups = scale_byte.shape[-1]
        scale = torch.pow(2.0, scale_byte.to(torch.int64) - 127).to(torch.float64)
        x64 = xq.to(torch.float64).view(*xq.shape[:-1], groups, 32)
        return (x64 * scale[..., None]).reshape(*xq.shape)
