#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""SFA-C8 quantization and cache writes.

Collected by the default pytest run; also directly executable:
``python tests/kernels/test_mla_cache_c8.py``.
"""

import sys

import pytest
import torch
import torch_npu  # noqa: F401

from xlite._C import mla_cache_c8, mla_prepare, rmsnorm_with_bias


def quantize(latent, pe):
    latent_dim = latent.shape[-1]
    q, scale = torch_npu.npu_dynamic_block_quant(
        latent.view(-1, 1, latent_dim), dst_type=torch.int8, row_block_size=1, col_block_size=128
    )
    return q.reshape(-1, latent_dim), pe, scale.reshape(-1, latent_dim // 128)


@torch.inference_mode()
def check_write(runtime, latent, pe, name, check_reuse=False):
    count = len(latent)
    dims = (latent.shape[-1], pe.shape[-1], latent.shape[-1] // 128)
    capacity = ((count + 31) // 16) * 16
    backing = [
        torch.full((capacity * dim + 64,), -101, dtype=dtype)
        for dim, dtype in zip(dims, (torch.int8, torch.bfloat16, torch.float32))
    ]
    cache = [t[32:-32].view(-1, 16, 1, dim) for t, dim in zip(backing, dims)]
    slots = torch.randperm(capacity)[:count].int()
    if count > 1:
        slots[1] = -1
    before = latent.clone()
    expected = [t.clone().view(-1, dim) for t, dim in zip(cache, dims)]
    if count:
        rows = quantize(latent, pe)
        valid = slots >= 0
        for out, row in zip(expected, rows):
            out[slots[valid].long()] = row[valid]
    torch.npu.synchronize()
    mla_cache_c8(runtime, latent, pe, slots, *cache)
    for actual, ref, dim in zip(cache, expected, dims):
        torch.testing.assert_close(actual.view(-1, dim).view(torch.uint8), ref.view(torch.uint8), rtol=0, atol=0)
    torch.testing.assert_close(latent, before, rtol=0, atol=0)
    for t in backing:
        assert bool((t[:32] == -101).all() & (t[-32:] == -101).all())
    if check_reuse:
        for t in cache:
            t.fill_(-101)
        split = count // 2
        torch.npu.synchronize()
        mla_cache_c8(runtime, latent[:split], pe[:split], slots[:split], *cache)
        mla_cache_c8(runtime, latent[split:], pe[split:], slots[split:], *cache)
        for actual, ref, dim in zip(cache, expected, dims):
            torch.testing.assert_close(actual.view(-1, dim).view(torch.uint8), ref.view(torch.uint8), rtol=0, atol=0)
        if count:
            replacement = latent.neg()
            rows = quantize(replacement, pe)
            for out, row in zip(expected, rows):
                out[slots[valid].long()] = row[valid]
            torch.npu.synchronize()
            mla_cache_c8(runtime, replacement, pe, slots, *cache)
            for actual, ref, dim in zip(cache, expected, dims):
                torch.testing.assert_close(
                    actual.view(-1, dim).view(torch.uint8), ref.view(torch.uint8), rtol=0, atol=0
                )


@torch.inference_mode()
def check_prepare(runtime, count, latent_dim=512, rope_dim=64, norm_eps=1e-5, use_bias=True):
    block_size, q_rank = 128, 2048
    x = torch.randn(count, q_rank + latent_dim + rope_dim, dtype=torch.bfloat16)
    if count == 129:
        x[:, q_rank : q_rank + latent_dim] *= 1e-3
    before = x.clone()
    qw = torch.randn(q_rank, dtype=torch.bfloat16)
    qb = torch.randn_like(qw) / 10
    kw = torch.randn(latent_dim, dtype=torch.bfloat16)
    kb = torch.randn_like(kw) / 10
    q0, q1 = [torch.empty(count, q_rank, dtype=torch.bfloat16) for _ in range(2)]
    k0, k1 = [torch.empty(count, latent_dim, dtype=torch.bfloat16) for _ in range(2)]
    blocks = (count + block_size - 1) // block_size
    kc = torch.zeros(blocks, block_size, 1, latent_dim, dtype=torch.bfloat16)
    pc = torch.zeros(blocks, block_size, 1, rope_dim, dtype=torch.bfloat16)
    dims = (latent_dim, rope_dim, latent_dim // 128)
    cache = [
        torch.full((blocks, block_size, 1, dim), -101, dtype=dtype)
        for dim, dtype in zip(dims, (torch.int8, torch.bfloat16, torch.float32))
    ]
    pos = torch.arange(count, dtype=torch.int64)
    slots = torch.randperm(blocks * block_size)[:count].int()
    angles = torch.outer(torch.arange(count).float(), 1e6 ** (-torch.arange(0, rope_dim, 2).float() / rope_dim))
    freqs = torch.polar(torch.ones_like(angles), angles).npu()
    empty = torch.empty(0, dtype=torch.bfloat16)
    if not use_bias:
        qb, kb = empty, empty
    torch.npu.synchronize()
    if rope_dim == 64:
        mla_prepare(
            runtime,
            x,
            qw,
            qb,
            q0,
            kw,
            kb,
            k0,
            freqs,
            pos,
            q_rank,
            latent_dim,
            rope_dim,
            block_size,
            kc,
            pc,
            slots,
            norm_eps,
        )
        expected = quantize(k0, pc.view(-1, rope_dim)[slots.long()])
    else:
        rmsnorm_with_bias(runtime, x, qw, qb, q0, norm_eps, norm_dim=q_rank)
        rmsnorm_with_bias(
            runtime, x, kw, kb, k0, norm_eps, norm_dim=latent_dim, cnt_per_token=1, in_start_offset=q_rank
        )
        pe = x[:, q_rank + latent_dim :].float().cpu().reshape(count, rope_dim // 2, 2)
        trig = torch.view_as_real(freqs.cpu())
        # Match the kernel's separate FP32 multiply and add/subtract steps.
        real = pe[..., 0] * trig[..., 0] - pe[..., 1] * trig[..., 1]
        imag = pe[..., 0] * trig[..., 1] + pe[..., 1] * trig[..., 0]
        pe = torch.cat((real, imag), dim=-1).to(x)
        expected = quantize(k0, pe)
    if count > 1:
        slots[1] = -1
    valid = slots >= 0
    expected_cache = [t.clone().view(-1, dim) for t, dim in zip(cache, dims)]
    for out, row in zip(expected_cache, expected):
        out[slots[valid].long()] = row[valid]
    torch.npu.synchronize()
    mla_prepare(
        runtime,
        x,
        qw,
        qb,
        q1,
        kw,
        kb,
        k1,
        freqs,
        pos,
        q_rank,
        latent_dim,
        rope_dim,
        block_size,
        cache[0],
        cache[1],
        slots,
        norm_eps,
        k_scale_cache=cache[2],
    )
    torch.testing.assert_close(q1, q0, rtol=0, atol=0)
    torch.testing.assert_close(k1, k0, rtol=0, atol=0)
    for actual, ref, dim in zip(cache, expected_cache, dims):
        torch.testing.assert_close(actual.view(-1, dim).view(torch.uint8), ref.view(torch.uint8), rtol=0, atol=0)
    cache = [torch.zeros_like(t) for t in cache]
    for out, row in zip(expected_cache, expected):
        out.zero_()
        out[slots[valid].long()] = row[valid]
    torch.npu.synchronize()
    mla_prepare(
        runtime,
        x,
        qw,
        qb,
        q1,
        kw,
        kb,
        empty,
        freqs,
        pos,
        q_rank,
        latent_dim,
        rope_dim,
        block_size,
        cache[0],
        cache[1],
        slots,
        norm_eps,
        k_scale_cache=cache[2],
    )
    for actual, ref, dim in zip(cache, expected_cache, dims):
        torch.testing.assert_close(actual.view(-1, dim).view(torch.uint8), ref.view(torch.uint8), rtol=0, atol=0)
    torch.testing.assert_close(x, before, rtol=0, atol=0)


RANDOM_COUNTS = (0, 1, 17, 129, 257)


@pytest.mark.parametrize("count", RANDOM_COUNTS, ids=lambda x: f"random-{x}")
def test_write_random(runtime, count):
    latent = torch.randn(count, 4, 128, dtype=torch.bfloat16)
    latent *= torch.tensor([0.001, 0.1, 1, 10])[None, :, None]
    pe = torch.randn(count, 64, dtype=torch.bfloat16)
    check_write(runtime, latent.flatten(1), pe, f"random-{count}", check_reuse=(count == 129))


SPECIAL_VALUES = (0.0, 2.0**-125, 2.0**100)


@pytest.mark.parametrize("value", SPECIAL_VALUES, ids=lambda x: f"value{x:g}")
def test_write_special_values(runtime, value):
    latent = torch.full((3, 512), value, dtype=torch.bfloat16)
    latent[:, 1::2].neg_()
    check_write(runtime, latent, torch.zeros(3, 64, dtype=torch.bfloat16), str(value))


def test_write_rounding(runtime):
    # Half-integers and their neighboring BF16 values.
    halfway = torch.arange(-63.5, 64, dtype=torch.bfloat16)
    latent = torch.stack(
        (
            torch.nextafter(halfway, torch.full_like(halfway, -float("inf"))),
            halfway,
            torch.nextafter(halfway, torch.full_like(halfway, float("inf"))),
        )
    )
    latent = latent.repeat_interleave(2, 0).repeat(1, 4).npu()
    latent[:, 127::128] = 127
    check_write(runtime, latent, torch.zeros(6, 64, dtype=torch.bfloat16), "rounding")


@pytest.mark.parametrize("count", (1, 17, 129), ids=lambda x: f"count{x}")
def test_prepare_counts(runtime, count):
    check_prepare(runtime, count)


def test_prepare_no_bias(runtime):
    check_prepare(runtime, 129, norm_eps=1e-6, use_bias=False)


DIMS = ((128, 32), (256, 64), (384, 64), (512, 128))


@pytest.mark.parametrize("latent_dim,rope_dim", DIMS, ids=[f"latent{d}-rope{r}" for d, r in DIMS])
def test_dim_variants(runtime, latent_dim, rope_dim):
    latent = torch.randn(129, latent_dim, dtype=torch.bfloat16)
    pe = torch.randn(129, rope_dim, dtype=torch.bfloat16)
    check_write(runtime, latent, pe, f"dims-{latent_dim}-{rope_dim}")
    check_prepare(runtime, 17, latent_dim, rope_dim)


def test_prepare_rope144(runtime):
    check_prepare(runtime, 17, latent_dim=128, rope_dim=144)


# ---- UB capacity envelope (issue #46) ----
# mla_prepare_c8 / mla_cache_c8 assert their ping-pong UB layouts
# (assert(off <= ...) in csrc/kernels/mla_prepare_c8.h / mla_cache_c8.h), a
# no-op in Release (NDEBUG) builds, so the supported input shape is pinned in
# csrc/kernels/kernel_param.h — MLA_PREPARE_C8_MAX_LATENT_DIM 6784 /
# MLA_CACHE_C8_MAX_LATENT_DIM 10624 / MLA_C8_MAX_ROPE_DIM 256 — with
# compile-time static_asserts in the kernel headers verifying each pinned
# corner against the actual layout (prepare 190208B of the 192512B budget =
# UB_SIZE - UB_GATHERMASK_GUARD; cache 195584B of the 196608B UB). The host
# guards (csrc/op.cpp XliteOpMlaPrepare / XliteOpMlaCacheC8) enforce the
# constants as simple per-dimension bounds, decoupled from the layouts.
CACHE_C8_MAX_LATENT_DIM = 10624
CACHE_C8_OVER_LATENT_DIM = 10752
PREPARE_C8_MAX_LATENT_DIM = 6784
PREPARE_C8_OVER_LATENT_DIM = 6912
MLA_C8_MAX_ROPE_DIM = 256


def test_write_ub_boundary(runtime):
    # Envelope corner (latentDim, ropeDim): the ping-pong layout lands at
    # 195584B of the 196608B UB. The kernel runs and the output must still
    # match the reference.
    latent = torch.randn(3, CACHE_C8_MAX_LATENT_DIM, dtype=torch.bfloat16)
    pe = torch.randn(3, MLA_C8_MAX_ROPE_DIM, dtype=torch.bfloat16)
    check_write(runtime, latent, pe, "ub-boundary")


@pytest.mark.parametrize(
    "latent_dim,rope_dim",
    [(CACHE_C8_OVER_LATENT_DIM, 64), (128, 65536)],
    ids=["latent10752", "rope65536"],
)
def test_write_ub_rejected(runtime, latent_dim, rope_dim):
    # 10752 exceeds MLA_CACHE_C8_MAX_LATENT_DIM 10624 (the widest latentDim
    # the pre-envelope layout supported at ropeDim 64 — it filled the 192KB
    # UB exactly; the rectangle envelope pins the corner at ropeDim 256
    # instead); 65536 exceeds MLA_C8_MAX_ROPE_DIM. Rejected at the host before
    # any launch; the tensors below satisfy every shape/dtype check so only
    # the capacity guard fires.
    latent = torch.randn(1, latent_dim, dtype=torch.bfloat16)
    pe = torch.randn(1, rope_dim, dtype=torch.bfloat16)
    cache = torch.empty(1, 1, 1, latent_dim, dtype=torch.int8)
    pe_cache = torch.empty(1, 1, 1, rope_dim, dtype=torch.bfloat16)
    scale_cache = torch.empty(1, 1, 1, latent_dim // 128, dtype=torch.float32)
    slots = torch.zeros(1, dtype=torch.int32)
    torch.npu.synchronize()
    with pytest.raises(RuntimeError, match=f"mla_cache_c8: latentDim \\({latent_dim}\\)"):
        mla_cache_c8(runtime, latent, pe, slots, cache, pe_cache, scale_cache)


def test_prepare_ub_boundary(runtime):
    # Envelope corner (latentDim, ropeDim): the ping-pong layout lands at
    # 190208B of the 192512B budget. The manual reference (rmsnorm_with_bias +
    # RoPE math) deliberately avoids the non-C8 mla_prepare kernel, whose
    # whole-row norm staging at this width is a separate, un-guarded budget.
    check_prepare(runtime, 17, latent_dim=PREPARE_C8_MAX_LATENT_DIM, rope_dim=MLA_C8_MAX_ROPE_DIM)


@pytest.mark.parametrize(
    "latent_dim,rope_dim",
    [(PREPARE_C8_OVER_LATENT_DIM, 64), (512, 16384)],
    ids=["latent6912", "rope16384"],
)
def test_prepare_ub_rejected(runtime, latent_dim, rope_dim):
    # 6912 exceeds MLA_PREPARE_C8_MAX_LATENT_DIM 6784; 16384 exceeds
    # MLA_C8_MAX_ROPE_DIM — even a production latentDim is rejected with an
    # oversized rope. Rejected at the host before any launch.
    count, q_rank, block_size = 1, 2048, 128
    x = torch.randn(count, q_rank + latent_dim + rope_dim, dtype=torch.bfloat16)
    qw = torch.randn(q_rank, dtype=torch.bfloat16)
    qb = torch.randn_like(qw) / 10
    kw = torch.randn(latent_dim, dtype=torch.bfloat16)
    kb = torch.randn_like(kw) / 10
    q0 = torch.empty(count, q_rank, dtype=torch.bfloat16)
    k0 = torch.empty(count, latent_dim, dtype=torch.bfloat16)
    angles = torch.outer(torch.arange(count).float(), 1e6 ** (-torch.arange(0, rope_dim, 2).float() / rope_dim))
    freqs = torch.polar(torch.ones_like(angles), angles).npu()
    pos = torch.arange(count, dtype=torch.int64)
    dims = (latent_dim, rope_dim, latent_dim // 128)
    cache = [
        torch.empty(1, block_size, 1, dim, dtype=dtype)
        for dim, dtype in zip(dims, (torch.int8, torch.bfloat16, torch.float32))
    ]
    slots = torch.zeros(count, dtype=torch.int32)
    torch.npu.synchronize()
    with pytest.raises(RuntimeError, match=f"mla_prepare_c8: latentDim \\({latent_dim}\\)"):
        mla_prepare(
            runtime,
            x,
            qw,
            qb,
            q0,
            kw,
            kb,
            k0,
            freqs,
            pos,
            q_rank,
            latent_dim,
            rope_dim,
            block_size,
            cache[0],
            cache[1],
            slots,
            1e-5,
            k_scale_cache=cache[2],
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
