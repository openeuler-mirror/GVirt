#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""Correctness harness for the V4 MoE sqrtsoftplus gate.

Kernel emits TWO GM outputs: a sparse [M,N] weight row (K nonzero slots) + a
[M,ceil(N/32)] BIT1 routing bitmap; the dense top-k indices are internal.
hash=True gathers indices from tid2eid[input_ids] and passes bias as null (dead
weight there). See ref_gate below.

Long-running coverage, so the module is marked ``slow`` and excluded from the
default pytest run; opt in with ``pytest -m slow``. Also directly executable with
explicit marker selection: ``python tests/kernels/test_sqrtsoftplus_hash_topk.py -m slow``.
"""

import sys

import pytest
import torch
import torch_npu  # noqa: F401

from xlite._C import sqrtsoftplus_hash_topk

XLITE_COVERAGE_KERNEL_PREFIXES = ("sqrtsoftplus_hash_topk_",)

pytestmark = pytest.mark.slow


def ref_gate(scores, bias, input_ids, tid2eid, top_k, scale, use_hash):
    """Pure-torch reimplementation of V4 Gate.forward (deepseek_v4.py:572-589), sqrtsoftplus."""
    scores = scores.float()
    scores = torch.nn.functional.softplus(scores).sqrt()
    original_scores = scores
    if bias is not None:
        scores = scores + bias
    if use_hash:
        indices = tid2eid[input_ids]
    else:
        indices = scores.topk(top_k, dim=-1)[1]
    weights = original_scores.gather(1, indices)
    weights = weights / weights.sum(dim=-1, keepdim=True)
    weights = weights * scale
    return weights, indices


# Coverage: (n_tokens, n_routed_experts, top_k, use_hash). hash=False steers topk by biased
# scores; hash=True gathers indices from tid2eid[input_ids].
CONFIGS = [
    # Below 4*SORT_BLOCK_SIZE=128 routed experts, SelectTopK's sort width is padded up to
    # 128 so vmrgsort4's 4-way merge and the `nBlocks - 4` tail loop stay in bounds. 64 is
    # GLM-4.7-Flash's count and the case that exercises PadCalcTail(): CalcScores writes
    # lanes [0,64) only, so the [64,128) padding must be re-pinned to FLOAT_MIN per token.
    # 96 is complementary (2 repeats cover all 128 lanes; validates padded width + tail).
    # NB only hash=False reaches SelectTopK (hash=True dispatches to GatherWeights, never
    # sorts); the hash=True variants still allocate the widened indicesIn/calc (padSortN >
    # padN), guarding that larger UB layout.
    (9, 64, 6, False),
    (9, 64, 6, True),
    (9, 96, 6, False),
    (9, 96, 6, True),
    (9, 256, 6, False),
    (9, 256, 6, True),
    (9, 384, 6, False),
    (9, 384, 6, True),
    (4096, 256, 6, False),
    (4096, 256, 6, True),
    (4096, 384, 6, False),
    (4096, 384, 6, True),
]

# vocab size for the tid2eid table; tokens drawn from [0, vocab).
vocab_size = 129280
scale = 1.5  # V4 route_scale default


def dtype_id(dtype):
    return str(dtype).removeprefix("torch.")


def config_id(config):
    n_tokens, n_routed_experts, top_k, use_hash = config
    return f"m{n_tokens}-e{n_routed_experts}-k{top_k}-hash{int(use_hash)}"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=dtype_id)
@pytest.mark.parametrize("config", CONFIGS, ids=config_id)
def test_sqrtsoftplus_hash_topk(runtime, dtype, config):
    n_tokens, n_routed_experts, top_k, use_hash = config
    # RNG on CPU then .npu(): torch.randn/randint on NPU can yield ~0/all-zero after prior
    # ops (memory: ascendc-torch-randn-npu-rng-pollution).
    scores = torch.randn(n_tokens, n_routed_experts, dtype=dtype, device="cpu").npu()
    indices_helper = torch.arange(n_routed_experts, dtype=torch.int32, device="cpu").npu()
    bias = (
        torch.randn(n_routed_experts, dtype=torch.float32, device="cpu").npu()
        if not use_hash
        else torch.empty(0, dtype=torch.float32)
    )
    input_ids = (
        torch.randint(0, vocab_size, (n_tokens,), dtype=torch.int32, device="cpu").npu()
        if use_hash
        else torch.empty(0, dtype=torch.int32)
    )
    tid2eid = (
        torch.randint(0, n_routed_experts, (vocab_size, top_k), dtype=torch.int32, device="cpu").npu()
        if use_hash
        else torch.empty(0, 0, dtype=torch.int32)
    )

    # Kernel outputs: sparse [M,N] weights (K nonzero slots, rest 0) + [M,ceil(N/32)] BIT1 bitmap.
    out_weights = torch.zeros(n_tokens, n_routed_experts, dtype=dtype)
    n_bitmap_words = (n_routed_experts + 31) // 32
    routing_map = torch.zeros(n_tokens, n_bitmap_words, dtype=torch.int32)

    # Reference recompute on CPU (same data, unpolluted).
    ref_scores = scores.float().cpu()
    ref_bias = bias.cpu() if bias.numel() else None
    ref_input_ids = input_ids.cpu() if use_hash else None
    ref_tid2eid = tid2eid.cpu() if use_hash else None
    ref_w, ref_idx = ref_gate(ref_scores, ref_bias, ref_input_ids, ref_tid2eid, top_k, scale, use_hash)
    # Scatter ref's dense [M,K] into the kernel's sparse [M,N] layout + matching bitmap.
    ref_sparse = torch.zeros(n_tokens, n_routed_experts, dtype=ref_w.dtype)
    ref_bitmap = torch.zeros(n_tokens, n_bitmap_words, dtype=torch.int32)
    for m in range(n_tokens):
        for k in range(top_k):
            e = int(ref_idx[m, k].item())
            ref_sparse[m, e] = ref_w[m, k]
            ref_bitmap[m, e // 32] |= 1 << (e % 32)

    torch.npu.synchronize()
    sqrtsoftplus_hash_topk(
        runtime, scores, indices_helper, bias, input_ids, tid2eid, out_weights, routing_map, scale, top_k, use_hash
    )
    torch.npu.synchronize()

    # Dtype-tiered tolerance, as in test_softmax_topk.py: the kernel computes the whole
    # sqrt(softplus) -> topk -> normalise -> scale chain in fp32 and rounds to bf16 only
    # on the way out, while the reference rounds through bf16 at every step, so bf16
    # weights can sit ~1-2 ULP (rel ~2^-8) apart without anything being wrong.
    w_atol = 1e-5 if dtype == torch.float32 else 4e-3
    tag = f"experts={n_routed_experts}, topk={top_k}, hash={use_hash}, dtype={dtype}"
    torch.testing.assert_close(
        ref_sparse.to(dtype).npu(), out_weights, atol=w_atol, rtol=1e-3, msg=f"sparse weights mismatch ({tag})"
    )
    torch.testing.assert_close(ref_bitmap.npu(), routing_map, msg=f"routing bitmap mismatch ({tag})")

    # Per-token nonzero-slot diff; torch folds the wide row, so also check slot sets.
    # Same dtype tiering as w_atol above: 1 bf16 ULP at the weight scale is ~2e-3.
    diff_tol = 1e-5 if dtype == torch.float32 else 4e-3
    mismatches = []
    for m in range(n_tokens):
        rw = ref_sparse[m].to(out_weights.dtype).cpu()
        xw = out_weights[m].cpu()
        rnz = [(j, round(rw[j].item(), 6)) for j in range(n_routed_experts) if rw[j].item() != 0]
        xnz = [(j, round(xw[j].item(), 6)) for j in range(n_routed_experts) if xw[j].item() != 0]
        rpos = set(j for j, _ in rnz)
        xpos = set(j for j, _ in xnz)
        allpos = sorted(rpos | xpos)
        maxdiff = max((abs(rw[j].item() - xw[j].item()) for j in allpos), default=0.0)
        if rpos == xpos and maxdiff <= diff_tol:
            continue
        mismatches.append((m, maxdiff))
    assert not mismatches, f"sqrtsoftplus_hash_topk mismatch ({tag}): rows (m, max_abs_diff)={mismatches[:8]}"


@pytest.mark.parametrize("use_hash", [False, True], ids=["nonhash", "hash"])
@pytest.mark.parametrize("top_k", [9, 16], ids=["k9", "k16"])
def test_sqrtsoftplus_hash_topk_rejects_topk_above_8(runtime, top_k, use_hash):
    """Negative gate: topK > 8 must fail fast at the host (issue #70).

    GatherWeights computes the gather byte offsets with Muls srcBlkStride=0,
    so only indicesTopK[0..7] ever reach the 64-lane Gather on both the hash
    and non-hash paths; a larger top_k would silently duplicate the first 8
    experts' weights into lanes [8, top_k). XliteOpSqrtsoftplusHashTopK
    rejects it before launching (MOE_GATE_MAX_TOPK). NB: rides this module's
    file-level ``slow`` mark, so these 4 host-only cases opt into the default
    pytest run only with ``-m slow``.
    """
    n_routed_experts = 256
    scores = torch.randn(1, n_routed_experts, dtype=torch.float32)
    indices_helper = torch.arange(n_routed_experts, dtype=torch.int32)
    bias = torch.randn(n_routed_experts, dtype=torch.float32) if not use_hash else torch.empty(0, dtype=torch.float32)
    input_ids = torch.randint(0, vocab_size, (1,), dtype=torch.int32) if use_hash else torch.empty(0, dtype=torch.int32)
    tid2eid = (
        torch.randint(0, n_routed_experts, (vocab_size, top_k), dtype=torch.int32)
        if use_hash
        else torch.empty(0, 0, dtype=torch.int32)
    )
    out_weights = torch.zeros(1, n_routed_experts, dtype=torch.float32)
    routing_map = torch.zeros(1, (n_routed_experts + 31) // 32, dtype=torch.int32)

    torch.npu.synchronize()
    with pytest.raises(RuntimeError, match=rf"topK={top_k} .*topK <= 8"):
        sqrtsoftplus_hash_topk(
            runtime, scores, indices_helper, bias, input_ids, tid2eid, out_weights, routing_map, scale, top_k, use_hash
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
