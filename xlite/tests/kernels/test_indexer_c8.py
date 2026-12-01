#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""C8 Indexer prepare and Top-K tests.

The prepare and top-K helpers intentionally build their random inputs on the
host (the legacy scripts did too) and copy them to the NPU per launch, so each
test body opens an explicit CPU device context. Collected by the default pytest
run; also directly executable: ``python tests/kernels/test_indexer_c8.py``.
"""

import sys

import pytest
import torch
import torch_npu  # noqa: F401
from test_indexer_k_cache_c8 import NORM_EPS, check_values, frequencies, reference, rotation

from xlite._C import indexer_prepare, indexer_topk

HEAD_DIM = 128
ROPE_DIM = 64
TOP_K = 2048
SCORE_ATOL = 1e-7
SCORE_RTOL = 3e-6
K_CACHE_FILL = -101
SCALE_CACHE_FILL = -17
TOPK_FILL = -777

DEVICE = torch.device("npu:0")

N_HEADS = [32, 64]


def prepare_cases(n_heads):
    # Input pattern and token count. The sign case reshapes eye(HEAD_DIM) into
    # (tokens, n_heads, HEAD_DIM), so its token count shrinks as heads grow.
    return [
        ("random", 1),
        ("random", 17),
        ("random", 128),
        ("random", 129),
        ("quantization", 4),
        ("sign", HEAD_DIM // n_heads),
    ]


# Key lengths, query lengths, block size, topK.
TEST_CASES = [
    ([33], [4], 16, 32),
    ([63, 4197], [5, 7], 64, 2048),
    ([65, 8257], [3, 9], 128, 512),
    ([47, 4103], [5, 9], 32, 2048),
    ([2049], [4], 128, 2048),
    ([4097], [4], 128, 2048),
    ([4096], [1], 128, 2048),
]

# Compressed-block cases: key lengths (tokens), query lengths, block size, topK, ratio.
# One cache row per `ratio` tokens; the trailing incomplete block is causally excluded
# (p0 = (P+1)//ratio - 1), mirroring the float-path ratio coverage in test_indexer_topk.py:
# no complete first block (all p0 = -1), in-kernel p0 = -1 rows beside sparse rows,
# cached lengths not divisible by the ratio, and long prefills. Case 3 doubles as the
# tie case (its q8 is zeroed, like ratio-1 case 3).
TEST_CASES_COMPRESSED = [
    ([3], [3], 16, 32, 4),
    ([7, 8257], [7, 9], 16, 512, 4),
    ([2053, 98], [5, 1], 32, 512, 4),
    ([8257], [9], 128, 512, 4),
]

# Packed-pool cases: vllm's native DSV4 layout with ratio=1 (pure int8 topk)
# and the real DSV4 shape (ratio=4, blockSize=128).
TEST_CASES_PACKED = [
    (2, [65, 8257], [3, 9], 128, 512, 1),
    (1, [8257], [9], 128, 512, 4),
]


def reference_q(q, weight, freqs, positions, device, n_heads):
    pairs = q[..., :ROPE_DIM].float().reshape(-1, n_heads, ROPE_DIM // 2, 2)
    trig = freqs[positions].float().reshape(-1, 1, ROPE_DIM // 2, 2)
    real = pairs[..., 0] * trig[..., 0] - pairs[..., 1] * trig[..., 1]
    imag = pairs[..., 1] * trig[..., 0] + pairs[..., 0] * trig[..., 1]
    rope = q.clone()
    rope[..., :ROPE_DIM] = torch.stack((real, imag), -1).flatten(-2).bfloat16()
    rotated = (rope.to(device) @ rotation(device)).cpu()

    active = rotated.float().abs().amax(-1) != 0
    q8 = torch.zeros_like(q, dtype=torch.int8)
    q_scale = torch.zeros(q.shape[:2], dtype=torch.float16)
    if active.any():
        quantized, scale = torch_npu.npu_dynamic_quant(rotated[active].to(device), dst_type=torch.int8)
        q8[active], q_scale[active] = quantized.cpu(), scale.cpu().half()
    scaled_weights = (weight.float() * q_scale.float()).half()
    return rotated, q8.reshape(len(q), -1), q_scale, scaled_weights


def run_prepare_case(runtime, device, case, tokens, n_heads):
    generator = torch.Generator().manual_seed(912403)
    k_norm = torch.randn(HEAD_DIM, generator=generator)
    k_norm_bias = torch.randn(HEAD_DIM, generator=generator)
    kw = torch.randn(tokens, HEAD_DIM + n_heads, generator=generator).bfloat16()
    q = torch.randn(tokens, n_heads, HEAD_DIM, generator=generator).bfloat16()
    freqs = frequencies(256)
    positions = torch.arange(tokens).long() % len(freqs)
    slots = torch.arange(tokens).int() + 3
    norm_eps = NORM_EPS
    if case == "random":
        if tokens > 1:
            slots[::7] = -1
        if tokens == 17:
            # Exercise a non-default epsilon in the Prepare entry.
            kw[:, :HEAD_DIM] *= 1e-4
            k_norm.fill_(1)
            k_norm_bias.zero_()
            norm_eps = 1e-5
    else:
        kw.zero_()
        kw[:, HEAD_DIM:] = 1
        k_norm.fill_(1)
        k_norm_bias.zero_()
        positions.zero_()
        freqs = frequencies(1)
        if case == "quantization":
            q.zero_()
            gains = torch.arange(1, n_heads + 1).bfloat16()
            q[0, :, 0], q[0, :, 1] = 3 * gains, gains
            q[1] = -q[0]
            q[3] = q[0] * (2.0**-30)
        else:
            q = torch.eye(HEAD_DIM).bfloat16().reshape(tokens, n_heads, HEAD_DIM)
            freqs.zero_()
            freqs[:, 1::2] = 1

    active = slots >= 0
    written = slots[active].long()
    rotated_k = reference(kw[active], k_norm, k_norm_bias, freqs, positions[active], device, norm_eps)
    rotated_q, q8_ref, q_scale_ref, weights_ref = reference_q(q, kw[:, HEAD_DIM:], freqs, positions, device, n_heads)
    block_size = 32
    num_blocks = (tokens + 3 + block_size - 1) // block_size
    untouched = torch.ones(num_blocks * block_size, dtype=torch.bool)
    untouched[written] = False
    cache_baseline = q_baseline = None
    modes = (False, True) if case == "random" else (True,)
    freq_types = (torch.bfloat16, torch.float32, torch.complex64) if case == "random" else (torch.bfloat16,)

    for is_long in modes:
        for freq_type in freq_types:
            if freq_type == torch.complex64:
                table = torch.view_as_complex(freqs.float().view(len(freqs), ROPE_DIM // 2, 2))
            else:
                table = freqs.to(freq_type)
            kw_npu = kw.to(device)
            q_npu = q.reshape(tokens, -1).to(device) if is_long else torch.empty(0, dtype=torch.bfloat16, device=device)
            k_cache = torch.full((num_blocks, block_size, 1, HEAD_DIM), K_CACHE_FILL, dtype=torch.int8, device=device)
            k_scale_cache = torch.full(
                (num_blocks, block_size, 1, 1), SCALE_CACHE_FILL, dtype=torch.float16, device=device
            )
            q8 = torch.empty_like(q_npu, dtype=torch.int8) if is_long else None
            q_scale = torch.empty((tokens, n_heads), dtype=torch.float16, device=device) if is_long else None
            scaled_weights = torch.empty_like(q_scale) if is_long else None

            torch.npu.synchronize(device)
            indexer_prepare(
                runtime,
                kw_npu,
                k_norm.to(device),
                k_norm_bias.to(device),
                table.to(device),
                positions.to(device),
                HEAD_DIM,
                n_heads,
                ROPE_DIM,
                block_size,
                k_cache,
                slots.to(device),
                norm_eps,
                q_npu,
                1 / 64,
                TOP_K,
                is_long,
                k_scale_cache=k_scale_cache,
                q8=q8,
                q_scale=q_scale,
                scaled_weights=scaled_weights,
            )
            torch.npu.synchronize(device)
            assert torch.equal(kw_npu.cpu(), kw), "C8 prepare changed kw"

            cache_result = (k_cache.cpu().view(-1, HEAD_DIM), k_scale_cache.cpu().flatten())
            if cache_baseline is None:
                check_values(cache_result[0][written], cache_result[1][written], rotated_k, case)
                assert bool((cache_result[0][untouched] == K_CACHE_FILL).all()), "K padding changed"
                assert bool((cache_result[1][untouched] == SCALE_CACHE_FILL).all()), "K scale padding changed"
                cache_baseline = cache_result
            else:
                for value, expected in zip(cache_result, cache_baseline):
                    torch.testing.assert_close(value, expected, rtol=0, atol=0)

            if is_long:
                assert torch.equal(q_npu.cpu(), q.reshape(tokens, -1)), "C8 prepare changed Q"
                q_result = (q8.cpu(), q_scale.cpu(), scaled_weights.cpu())
                if q_baseline is None:
                    if case == "random":
                        check_values(
                            q_result[0].reshape(-1, HEAD_DIM),
                            q_result[1].flatten(),
                            rotated_q.reshape(-1, HEAD_DIM),
                            "Q",
                        )
                    else:
                        torch.testing.assert_close(q_result[0], q8_ref, rtol=0, atol=0)
                    torch.testing.assert_close(q_result[1], q_scale_ref, rtol=0, atol=0)
                    torch.testing.assert_close(q_result[2], weights_ref, rtol=0, atol=0)
                    q_baseline = q_result
                else:
                    for value, expected in zip(q_result, q_baseline):
                        torch.testing.assert_close(value, expected, rtol=0, atol=0)


def score_reference(q8, k8, scaled_weights, k_scale, n_heads):
    dot = q8.reshape(-1, HEAD_DIM).int() @ k8.int().T
    dot = dot.reshape(len(q8), n_heads, len(k8)).clamp_min(0)
    return ((dot.float() / 1024).half().float() * scaled_weights.float()[..., None]).sum(1) * k_scale.float()[None, :]


def run_topk_case(
    runtime, device, case, key_lengths, query_lengths, block_size, topk, generator, n_heads, ratio=1, packed=False
):
    # Compressed KV holds one cache row per `ratio` tokens; the trailing incomplete
    # block is never visible (p0 = (P+1)//ratio - 1), so it is not written either.
    kv_lengths = [key_len // ratio for key_len in key_lengths]
    max_num_blocks = (max(kv_lengths) + block_size - 1) // block_size
    block_table = torch.randperm(max_num_blocks * len(key_lengths), generator=generator)
    block_table = block_table.reshape(len(key_lengths), max_num_blocks).int()
    slots = torch.cat(
        [
            block_table[i, torch.arange(kv_len) // block_size].long() * block_size + torch.arange(kv_len) % block_size
            for i, kv_len in enumerate(kv_lengths)
        ]
    )
    num_blocks = (int(slots.max()) + block_size) // block_size if slots.numel() else 1
    if packed:
        # vllm's native DSV4 pool: each page packs the int8 K region
        # (blockSize*HEAD_DIM bytes) followed by the fp16 scale region
        # (blockSize*2 bytes), so both views are block-strided over one
        # allocation. Writes go through the flat raw buffer (1-D indexing);
        # .to(device) would flatten the pitched views.
        page = block_size * (HEAD_DIM + 2)
        raw = torch.full((num_blocks * page,), K_CACHE_FILL & 0xFF, dtype=torch.uint8, device=device)
        k_cache = torch.as_strided(
            raw.view(torch.int8), (num_blocks, block_size, 1, HEAD_DIM), (page, HEAD_DIM, HEAD_DIM, 1)
        )
        k_scale_cache = torch.as_strided(
            raw.view(torch.float16),
            (num_blocks, block_size, 1, 1),
            (page // 2, 1, 1, 1),
            storage_offset=block_size * HEAD_DIM // 2,
        )
    else:
        k_cache = torch.full((num_blocks, block_size, 1, HEAD_DIM), K_CACHE_FILL, dtype=torch.int8, device=device)
        k_scale_cache = torch.full((num_blocks, block_size, 1, 1), SCALE_CACHE_FILL, dtype=torch.float16, device=device)
    q8 = torch.randint(-127, 128, (sum(query_lengths), n_heads, HEAD_DIM), generator=generator).char()
    k8 = torch.randint(-127, 128, (sum(kv_lengths), HEAD_DIM), generator=generator).char()
    k_scale = (torch.rand(sum(kv_lengths), generator=generator) * 0.1).half()
    scaled_weights = (torch.randn(sum(query_lengths), n_heads, generator=generator) * 0.1).half()
    if case == 3:
        q8.zero_()  # Ties across KV tiles and padding.
    if packed:
        block_ids = (slots // block_size).to(device)
        offsets = (slots % block_size).to(device)
        raw_i8 = raw.view(torch.int8)
        raw_i8[block_ids[:, None] * page + offsets[:, None] * HEAD_DIM + torch.arange(HEAD_DIM, device=device)] = k8.to(
            device
        )
        raw_h = raw.view(torch.float16)
        raw_h[block_ids * (page // 2) + block_size * HEAD_DIM // 2 + offsets] = k_scale.to(device)
    else:
        k_cache.view(-1, HEAD_DIM)[slots.to(device)] = k8.to(device)
        k_scale_cache.view(-1)[slots.to(device)] = k_scale.to(device)
    lens = torch.tensor(query_lengths, dtype=torch.int32)
    cached_lens = torch.tensor(key_lengths, dtype=torch.int32) - lens
    query_start_loc = torch.tensor([0] + query_lengths, dtype=torch.int32).cumsum(0)[:-1].int()

    # Both partitioning modes and every host tile tier must give identical
    # results on every shape; the output is refilled per run so unwritten rows
    # cannot pass on stale data. q_tile 0 = the compile-time default (no
    # override), 1 = extreme small tile, 17/22 = the host tiers, 24 = the
    # macro ceiling; the c8 query lens are all below 17, so the large tiles
    # exercise the single-tail-block path and 1 the multi-tile walk.
    for kv_split in (0, 1):
        for q_tile in (0, 1, 17, 22, 24):
            output = torch.full((len(q8), topk), TOPK_FILL, dtype=torch.int32, device=device)

            torch.npu.synchronize(device)
            indexer_topk(
                runtime,
                q8.reshape(-1, n_heads * HEAD_DIM).to(device),
                k_cache,
                scaled_weights.to(device),
                output,
                query_start_loc.to(device),
                lens.to(device),
                cached_lens.to(device),
                block_table.to(device),
                n_heads,
                HEAD_DIM,
                block_size,
                len(query_lengths),
                topk,
                k_scale_cache=k_scale_cache,
                compress_ratio=ratio,
                kv_split=kv_split,
                q_tile=q_tile,
            )
            torch.npu.synchronize(device)
            actual = output.cpu()

            query_offset = key_offset = 0
            for key_len, query_len, kv_len in zip(key_lengths, query_lengths, kv_lengths):
                scores = score_reference(
                    q8[query_offset : query_offset + query_len],
                    k8[key_offset : key_offset + kv_len],
                    scaled_weights[query_offset : query_offset + query_len],
                    k_scale[key_offset : key_offset + kv_len],
                    n_heads,
                )
                for i in range(query_len):
                    visible = (key_len - query_len + i + 1) // ratio
                    if visible <= topk:
                        continue  # Dense rows do not use Top-K.
                    indices = actual[query_offset + i, :topk].long()
                    valid = indices[indices >= 0]
                    assert len(valid) == topk and len(valid.unique()) == topk, (
                        "Top-K count/uniqueness",
                        query_offset + i,
                        visible,
                    )
                    assert bool((valid < visible).all()), ("visibility violation", i, visible, valid.max())
                    excluded = torch.ones(visible, dtype=torch.bool)
                    excluded[valid] = False
                    if bool(excluded.any()):
                        gap = float(scores[i, :visible][excluded].max() - scores[i, valid].min())
                        # Allow FP32 reduction-order differences at the Top-K boundary.
                        tolerance = max(SCORE_ATOL, float(scores[i, :visible].abs().max()) * SCORE_RTOL)
                        assert gap <= tolerance, ("Top-K score boundary", gap, tolerance)
                query_offset += query_len
                key_offset += kv_len


def prepare_params():
    params = []
    for n_heads in N_HEADS:
        for case, tokens in prepare_cases(n_heads):
            params.append(pytest.param(n_heads, case, tokens, id=f"h{n_heads}-{case}-tokens{tokens}"))
    return params


def topk_params():
    params = []
    for n_heads in N_HEADS:
        for case, (key_lengths, query_lengths, block_size, topk) in enumerate(TEST_CASES):
            params.append(
                pytest.param(
                    n_heads,
                    case,
                    key_lengths,
                    query_lengths,
                    block_size,
                    topk,
                    1,
                    False,
                    id=f"h{n_heads}-float-case{case}-bs{block_size}-k{topk}",
                )
            )
        for case, (key_lengths, query_lengths, block_size, topk, ratio) in enumerate(TEST_CASES_COMPRESSED):
            params.append(
                pytest.param(
                    n_heads,
                    case,
                    key_lengths,
                    query_lengths,
                    block_size,
                    topk,
                    ratio,
                    False,
                    id=f"h{n_heads}-compressed-case{case}-bs{block_size}-k{topk}-ratio{ratio}",
                )
            )
        for case, key_lengths, query_lengths, block_size, topk, ratio in TEST_CASES_PACKED:
            params.append(
                pytest.param(
                    n_heads,
                    case,
                    key_lengths,
                    query_lengths,
                    block_size,
                    topk,
                    ratio,
                    True,
                    id=f"h{n_heads}-packed-ratio{ratio}-case{case}",
                )
            )
    return params


@pytest.mark.parametrize("n_heads,case,tokens", prepare_params())
def test_prepare(runtime, n_heads, case, tokens):
    with torch.device("cpu"):
        run_prepare_case(runtime, DEVICE, case, tokens, n_heads)


@pytest.mark.parametrize(
    "n_heads,case,key_lengths,query_lengths,block_size,topk,ratio,packed",
    topk_params(),
)
def test_topk(runtime, n_heads, case, key_lengths, query_lengths, block_size, topk, ratio, packed):
    with torch.device("cpu"):
        generator = torch.Generator().manual_seed(90128)
        run_topk_case(
            runtime,
            DEVICE,
            case,
            key_lengths,
            query_lengths,
            block_size,
            topk,
            generator,
            n_heads,
            ratio,
            packed,
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
