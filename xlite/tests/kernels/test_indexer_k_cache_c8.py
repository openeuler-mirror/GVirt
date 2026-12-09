#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""K-side C8 prepare and cache-write tests.

The legacy script built its inputs on the host and moved them to the NPU, so
the test bodies keep an explicit CPU device context and let the helper create
the device-side cache views. Collected by the default pytest run; also directly
executable: ``python tests/kernels/test_indexer_k_cache_c8.py``.
"""

import math
import sys

import pytest
import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401

from xlite._C import indexer_k_cache_c8

HEAD_DIM = 128
ROPE_DIM = 64
NORM_EPS = 1e-6
ROPE_THETA = 1e6
QUANT_MAX = 127
K_CACHE_FILL = -101
SCALE_CACHE_FILL = -17

DEVICE = torch.device("npu:0")

# Token counts for random inputs.
TEST_CASES = [0, 1, 17, 129, 257]

# Table dtypes exercised by the happy path, in the legacy order.
TABLE_NAMES = ["bf16", "fp32", "complex"]

EDGE_CASES = ["zero", "constant", "tiny-scale", "affine-only"]


def frequencies(length):
    inv = ROPE_THETA ** (-torch.arange(0, ROPE_DIM, 2, device="cpu").float() / ROPE_DIM)
    angles = torch.arange(length, device="cpu").float()[:, None] * inv
    return torch.stack((angles.cos(), angles.sin()), -1).flatten(1).bfloat16()


_ROTATION = None
_ROTATION_CACHE = {}


def rotation(device=None):
    global _ROTATION
    if _ROTATION is None:
        h = torch.ones(1, 1, device="cpu")
        while len(h) < HEAD_DIM:
            h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
        _ROTATION = (h / math.sqrt(HEAD_DIM)).bfloat16()
    if device is None:
        return _ROTATION
    if device not in _ROTATION_CACHE:
        _ROTATION_CACHE[device] = _ROTATION.to(device)
    return _ROTATION_CACHE[device]


def reference(k, k_norm, k_norm_bias, freqs, positions, device, norm_eps=NORM_EPS):
    """LayerNorm, interleaved RoPE and Hadamard with BF16 output at each stage."""
    norm = F.layer_norm(k[:, :HEAD_DIM].float(), (HEAD_DIM,), k_norm.float(), k_norm_bias.float(), norm_eps).bfloat16()
    pairs = norm[:, :ROPE_DIM].float().reshape(-1, ROPE_DIM // 2, 2)
    trig = freqs[positions].float().reshape(-1, ROPE_DIM // 2, 2)
    real = pairs[..., 0] * trig[..., 0] - pairs[..., 1] * trig[..., 1]
    imag = pairs[..., 1] * trig[..., 0] + pairs[..., 0] * trig[..., 1]
    rope = torch.cat((torch.stack((real, imag), -1).flatten(1).bfloat16(), norm[:, ROPE_DIM:]), 1)
    return (rope.to(device) @ rotation(device)).cpu()


def check_values(k8, scales, rotated, name):
    # Quantization uses the FP32 scale, not the stored FP16 scale.
    amax = rotated.float().abs().amax(-1)
    scale = amax * (1.0 / QUANT_MAX)
    expected_scale = scale.half()
    torch.testing.assert_close(scales, expected_scale, rtol=0, atol=0)
    normalized = rotated.float() * torch.where(scale == 0, 0, scale.reciprocal())[:, None]
    expected_k8 = normalized.round().to(torch.int8)
    torch.testing.assert_close(k8, expected_k8, atol=1, rtol=1 / 128)
    assert bool(((k8 >= -QUANT_MAX) & (k8 <= QUANT_MAX)).all()), name


def freq_tables():
    freqs = frequencies(256)
    freqs_fp32 = freqs.float().view(len(freqs), ROPE_DIM // 2, 2)
    return [
        (TABLE_NAMES[0], freqs),
        (TABLE_NAMES[1], freqs_fp32),
        (TABLE_NAMES[2], torch.view_as_complex(freqs_fp32)),
    ]


def run_case(
    runtime,
    device,
    name,
    k,
    k_norm,
    k_norm_bias,
    freqs,
    positions,
    slots,
    num_blocks,
    block_size,
    norm_eps=NORM_EPS,
    cache_offset=0,
    k_pitch=None,
    scale_pitch=None,
):
    capacity = num_blocks * block_size
    k_pitch = block_size * HEAD_DIM if k_pitch is None else k_pitch
    scale_pitch = block_size if scale_pitch is None else scale_pitch
    k_base = torch.full((num_blocks * k_pitch + 2 * cache_offset,), K_CACHE_FILL, dtype=torch.int8, device=device)
    scale_base = torch.full(
        (num_blocks * scale_pitch + 2 * cache_offset,), SCALE_CACHE_FILL, dtype=torch.float16, device=device
    )
    k_cache = k_base[cache_offset:].as_strided((num_blocks, block_size, 1, HEAD_DIM), (k_pitch, HEAD_DIM, HEAD_DIM, 1))
    scale_cache = scale_base[cache_offset:].as_strided((num_blocks, block_size, 1, 1), (scale_pitch, 1, 1, 1))
    inputs = (k, k_norm, k_norm_bias, freqs, positions, slots)
    device_inputs = [tensor.to(device) for tensor in inputs]
    torch.npu.synchronize(device)
    indexer_k_cache_c8(
        runtime,
        device_inputs[0],
        device_inputs[1],
        device_inputs[2],
        device_inputs[3],
        device_inputs[4],
        device_inputs[5],
        k_cache=k_cache,
        scale_cache=scale_cache,
        norm_eps=norm_eps,
    )
    torch.npu.synchronize(device)
    assert torch.equal(device_inputs[0].cpu(), k), (name, "K input mutated")

    k_base, scale_base = k_base.cpu(), scale_base.cpu()
    k8 = (
        k_base[cache_offset:]
        .as_strided((num_blocks, block_size, HEAD_DIM), (k_pitch, HEAD_DIM, 1))
        .reshape(-1, HEAD_DIM)
    )
    scales = scale_base[cache_offset:].as_strided((num_blocks, block_size), (scale_pitch, 1)).flatten()
    active = slots[: len(k)] >= 0
    written = slots[: len(k)][active].long()
    untouched = torch.ones(capacity, dtype=torch.bool)
    untouched[written] = False

    # Only mapped slots may change.
    assert bool((k8[untouched] == K_CACHE_FILL).all()), (name, "K canary")
    assert bool((scales[untouched] == SCALE_CACHE_FILL).all()), (name, "scale canary")
    if cache_offset:
        assert bool((k_base[[0, -1]] == K_CACHE_FILL).all()), (name, "K guard")
        assert bool((scale_base[[0, -1]] == SCALE_CACHE_FILL).all()), (name, "scale guard")
    if k_pitch != block_size * HEAD_DIM:
        k_padding = k_base.as_strided(
            (num_blocks, k_pitch - block_size * HEAD_DIM), (k_pitch, 1), cache_offset + block_size * HEAD_DIM
        )
        assert bool((k_padding == K_CACHE_FILL).all()), (name, "K pitch canary")
    if scale_pitch != block_size:
        scale_padding = scale_base.as_strided(
            (num_blocks, scale_pitch - block_size), (scale_pitch, 1), cache_offset + block_size
        )
        assert bool((scale_padding == SCALE_CACHE_FILL).all()), (name, "scale pitch canary")
    ref_freqs = torch.view_as_real(freqs) if freqs.is_complex() else freqs
    rotated = reference(k[active], k_norm, k_norm_bias, ref_freqs, positions[: len(k)][active], device, norm_eps)
    check_values(k8[written], scales[written], rotated, name)
    return k8, scales


def make_norm():
    return torch.ones(HEAD_DIM, device="cpu"), torch.zeros(HEAD_DIM, device="cpu")


@pytest.mark.parametrize("tokens", TEST_CASES, ids=lambda t: f"tokens{t}")
def test_random_freq_tables(runtime, tokens):
    # The legacy script advanced one generator across token counts; seed a
    # fresh one per case so each parametrized test is reproducible alone.
    with torch.device("cpu"):
        generator = torch.Generator().manual_seed(9128)
        k_norm, k_norm_bias = make_norm()
        k = torch.randn(tokens, HEAD_DIM + 32, generator=generator).bfloat16()
        positions = torch.arange(tokens, dtype=torch.int64) % 256
        slots = torch.randperm(384, generator=generator)[:tokens].int()
        if tokens > 1:
            slots[::7] = -1
            positions[::7] = -100  # Padding must not read the RoPE table.
        expected = None
        for table_name, table in freq_tables():
            actual = run_case(
                runtime,
                DEVICE,
                f"random-{tokens}-{table_name}",
                k,
                k_norm,
                k_norm_bias,
                table,
                positions,
                slots,
                12,
                32,
            )
            if expected is None:
                expected = actual
            else:
                for value, reference_value in zip(actual, expected):
                    torch.testing.assert_close(value, reference_value, rtol=0, atol=0)


@pytest.mark.parametrize("case", EDGE_CASES)
def test_edge_cases(runtime, case):
    with torch.device("cpu"):
        generator = torch.Generator().manual_seed(9128)
        k_norm, k_norm_bias = make_norm()
        freqs = frequencies(256)
        if case == "zero":
            k = torch.zeros(17, HEAD_DIM).bfloat16()
            weight, bias = k_norm, k_norm_bias
        elif case == "constant":
            k = torch.full((17, HEAD_DIM), 4, dtype=torch.bfloat16)
            weight, bias = k_norm, k_norm_bias
        elif case == "tiny-scale":
            k = torch.zeros(17, HEAD_DIM).bfloat16()
            weight = k_norm
            bias = torch.arange(HEAD_DIM, device="cpu").float() * 1e-10
        else:
            k = torch.randn(17, HEAD_DIM, generator=generator).bfloat16()
            weight = k_norm * 0
            bias = torch.randn(HEAD_DIM, generator=generator)
        run_case(
            runtime,
            DEVICE,
            case,
            k,
            weight,
            bias,
            freqs,
            torch.arange(17, device="cpu"),
            torch.arange(17, device="cpu").int() + 31,
            3,
            32,
        )


def test_norm_eps(runtime):
    # Low-variance rows distinguish the two epsilon values.
    with torch.device("cpu"):
        generator = torch.Generator().manual_seed(9128)
        k_norm, k_norm_bias = make_norm()
        freqs = frequencies(256)
        k = (torch.randn(17, HEAD_DIM, generator=generator) * 1e-4).bfloat16()
        epsilon_scales = []
        for norm_eps in (1e-6, 1e-5):
            _, scales = run_case(
                runtime,
                DEVICE,
                f"epsilon-{norm_eps:g}",
                k,
                k_norm,
                k_norm_bias,
                freqs,
                torch.arange(17, device="cpu"),
                torch.arange(17, device="cpu").int() + 31,
                3,
                32,
                norm_eps=norm_eps,
            )
            epsilon_scales.append(scales)
        assert not torch.equal(*epsilon_scales), "norm_eps must affect K scales"


def test_odd_stride_outlier(runtime):
    # Exercise an outlier and a row stride not aligned to 32 bytes.
    with torch.device("cpu"):
        generator = torch.Generator().manual_seed(9128)
        k_norm, k_norm_bias = make_norm()
        freqs = frequencies(256)
        k_outlier = torch.randn(17, HEAD_DIM + 1, generator=generator).bfloat16()
        k_outlier[:, 0] = 1024
        run_case(
            runtime,
            DEVICE,
            "odd-stride-outlier",
            k_outlier,
            k_norm,
            k_norm_bias,
            freqs,
            torch.arange(17, device="cpu"),
            torch.arange(17, device="cpu").int() + 31,
            3,
            32,
        )


def test_metadata_capacity(runtime):
    with torch.device("cpu"):
        generator = torch.Generator().manual_seed(9128)
        k_norm, k_norm_bias = make_norm()
        freqs = frequencies(256)
        k_outlier = torch.randn(17, HEAD_DIM + 1, generator=generator).bfloat16()
        k_outlier[:, 0] = 1024

        # Guard both ends of cache views with unaligned addresses.
        expected = run_case(
            runtime,
            DEVICE,
            "offset-cache-views",
            k_outlier,
            k_norm,
            k_norm_bias,
            freqs,
            torch.arange(17, device="cpu"),
            torch.arange(17, device="cpu").int(),
            1,
            32,
            cache_offset=1,
        )

        # Unused metadata capacity is ignored.
        positions = torch.cat((torch.arange(17, device="cpu"), torch.full((15,), -100, device="cpu")))
        slots = torch.cat(
            (torch.arange(17, device="cpu").int(), torch.full((15,), 32, dtype=torch.int32, device="cpu"))
        )
        actual = run_case(
            runtime,
            DEVICE,
            "metadata-capacity",
            k_outlier,
            k_norm,
            k_norm_bias,
            freqs,
            positions,
            slots,
            1,
            32,
        )
        for value, reference_value in zip(actual, expected):
            torch.testing.assert_close(value, reference_value, rtol=0, atol=0)


def test_pitched_cache_views(runtime):
    # Dim-0 pitched cache views: writes scatter through the strided rows.
    with torch.device("cpu"):
        generator = torch.Generator().manual_seed(9128)
        k_norm, k_norm_bias = make_norm()
        freqs = frequencies(256)
        k_outlier = torch.randn(17, HEAD_DIM + 1, generator=generator).bfloat16()
        k_outlier[:, 0] = 1024
        run_case(
            runtime,
            DEVICE,
            "pitched-cache-views",
            k_outlier,
            k_norm,
            k_norm_bias,
            freqs,
            torch.arange(17, device="cpu"),
            torch.arange(17, device="cpu").int() * 5 + 37,
            4,
            32,
            k_pitch=35 * HEAD_DIM,
            scale_pitch=35,
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
