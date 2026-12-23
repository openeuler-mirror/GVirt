#!/usr/bin/python3
#
# Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""rope_complex vs torch reference, plus the combined rope+muls rotate_activation path.

Collected by pytest; also directly executable:
``python tests/kernels/test_rope_complex.py``.
"""

import sys

import numpy as np
import pytest
import torch
import torch_npu  # noqa: F401

from tests.models.weight_utils import npu_soc_name
from xlite._C import muls, rope_complex

XLITE_COVERAGE_KERNEL_PREFIXES = ("muls_", "rope_complex_")

ROPE_THETA = 10000.0
MAX_SEQ_LEN = 1024
BATCH_SIZE = 8
SEQ_LEN = 10
N_LOCAL_HEADS = 64
NUM_TOKENS = BATCH_SIZE * SEQ_LEN
# ROPE_COMPLEX_MAX_ELEMENTS_PER_TOKEN corner (kernel_param.h, issue #47): the widest
# even-head Q row staged in one pass at ropeDim=64 — 64 heads on C220, 86 on C310.
ROPE_UB_HEADS = 86 if (npu_soc_name() or "").startswith("Ascend950") else 64

CASES = [
    (torch.float16, 64, 64),
    (torch.float16, 64, 128),
    (torch.float16, 64, 192),
    (torch.float16, 64, 576),
    (torch.bfloat16, 64, 128),
    (torch.bfloat16, 64, 192),
    (torch.bfloat16, 64, 576),
]


def _case_id(case):
    dtype, rope_dim, q_dim = case
    return f"{str(dtype).removeprefix('torch.')}-r{rope_dim}-q{q_dim}"


# Combined rotate_activation needs q_dim > rope_dim (a nope region to scale).
COMBINED_CASES = [case for case in CASES if case[2] > case[1]]
INVERSE = [pytest.param(False, id="forward"), pytest.param(True, id="inverse")]
INTERLEAVED = [pytest.param(False, id="deinterleaved"), pytest.param(True, id="interleaved")]


def precompute_freqs_cis(dim: int, end: int, theta: float = 10000.0):
    """
    Precomputes frequency-based complex exponential values for rotary positional embeddings.
    Based on tests/models/deepseek_v3.py precompute_freqs_cis function.
    """
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32, device="cpu")[: (dim // 2)] / dim))
    t = torch.arange(end, device=freqs.device)
    freqs = torch.outer(t, freqs).float()
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
    return freqs_cis.to("npu")


def apply_rotary_emb(
    x: torch.Tensor, freqs_cis: torch.Tensor, inverse: bool = False, interleaved: bool = False, keep_fp32: bool = False
) -> torch.Tensor:
    """
    Applies rotary positional embeddings to the input tensor.
    Based on tests/models/deepseek_v3.py apply_rotary_emb function.
    When inverse=True, applies the conjugate (reverse) rotation by taking the
    complex conjugate of freqs_cis.

    interleaved selects the output layout:
      False -> deinterleaved half layout [r0..r(half-1) | i0..i(half-1)]
               (MLA/DSA kv-cache convention, matches xlite out_interleaved=False)
      True  -> interleaved layout [r0,i0,r1,i1,...]
               (torch view_as_real().flatten convention, matches xlite out_interleaved=True)

    keep_fp32=True skips the final cast to the input dtype: use it when further
    FP32 math (e.g. the rotate_activation scale) must happen before the single
    rounding, matching the kernel's FP32 stage.
    """
    dtype = x.dtype
    x = torch.view_as_complex(x.float().view(*x.shape[:-1], -1, 2))
    if inverse:
        freqs_cis = freqs_cis.conj()
    freqs_cis = freqs_cis.view(1, x.size(1), 1, x.size(-1))
    y = torch.view_as_real(x * freqs_cis)  # shape: (..., half_dim, 2)
    if interleaved:
        y = y.flatten(-2)  # TWTWTW
    else:
        y = torch.cat([y[..., 0], y[..., 1]], dim=-1)  # TWTWTW -> TTTWWW
    return y if keep_fp32 else y.to(dtype)


def check_rope_complex(runtime, test_dtype, rope_dim, q_dim, inverse, out_interleaved, n_local_heads=N_LOCAL_HEADS):
    freqs_cis = precompute_freqs_cis(64, MAX_SEQ_LEN, ROPE_THETA)[0:SEQ_LEN]
    position = torch.arange(SEQ_LEN, dtype=torch.int64).repeat(BATCH_SIZE)

    attnQWithQr = torch.randn(NUM_TOKENS, n_local_heads, q_dim, dtype=test_dtype)
    attnQWithQr_xlite = attnQWithQr.clone()
    freqs_cis_xlite = freqs_cis.clone()
    output_xlite = torch.randn(NUM_TOKENS, n_local_heads, rope_dim, dtype=test_dtype)

    # standard
    # Reshape to (bsz, seqlen, n_local_heads, q_dim) for apply_rotary_emb
    attnQWithQr_reshaped = attnQWithQr.view(BATCH_SIZE, SEQ_LEN, n_local_heads, q_dim)
    # Extract only the rope part (last rope_dim elements)
    q_pe_input = attnQWithQr_reshaped[..., -rope_dim:]
    # Reshape to (bsz, seqlen, n_local_heads, rope_dim) for apply_rotary_emb
    q_pe_input = q_pe_input.contiguous()
    q_pe_standard = apply_rotary_emb(q_pe_input, freqs_cis, inverse=inverse, interleaved=out_interleaved)
    # Reshape back to (num_tokens, n_local_heads, rope_dim)
    q_pe_standard = q_pe_standard.view(NUM_TOKENS, n_local_heads, rope_dim)

    # xlite
    torch.npu.synchronize()
    rope_complex(
        runtime,
        n_local_heads,
        q_dim,
        rope_dim,
        attnQWithQr_xlite,
        freqs_cis_xlite,
        position,
        output_xlite,
        inverse=inverse,
        out_interleaved=out_interleaved,
        do_rotate=False,
    )
    torch.npu.synchronize()

    # bf16 out: the reference (complex-mul lowering) and the kernel (separated ops) are independent fp32 chains
    # whose ~1-ulp wobble flips the final bf16 rounding (bf16 ulp ~ 3.9e-3 rel) -> (1e-2, 1e-2); fp16 keeps the
    # tight bound: 1 fp16 ulp = 4.9e-4 rel < 1e-3 rtol already absorbs it.
    atol, rtol = (1e-2, 1e-2) if test_dtype == torch.bfloat16 else (1e-5, 1e-3)
    torch.testing.assert_close(q_pe_standard, output_xlite, atol=atol, rtol=rtol)


def check_combined(runtime, test_dtype, rope_dim, q_dim, inverse, out_interleaved):
    freqs_cis = precompute_freqs_cis(64, MAX_SEQ_LEN, ROPE_THETA)[0:SEQ_LEN]
    position = torch.arange(SEQ_LEN, dtype=torch.int64).repeat(BATCH_SIZE)
    nope_dim = q_dim - rope_dim

    attnQWithQr = torch.randn(NUM_TOKENS, N_LOCAL_HEADS, q_dim, dtype=test_dtype)
    q = attnQWithQr.clone()
    freqs_cis_xlite = freqs_cis.clone()
    rope_out = torch.randn(NUM_TOKENS, N_LOCAL_HEADS, rope_dim, dtype=test_dtype)

    # reference: rotate_activation on the whole [nope | rope_rotated] head.
    # The kernel scales the rope region on the FP32 stage before the single
    # Dtype conversion (and muls scales the nope region the same way), so
    # keep the rope result in FP32 through the scale and round exactly once.
    attnQWithQr_reshaped = attnQWithQr.view(BATCH_SIZE, SEQ_LEN, N_LOCAL_HEADS, q_dim)
    q_pe_input = attnQWithQr_reshaped[..., -rope_dim:].contiguous()
    q_pe_fp32 = apply_rotary_emb(q_pe_input, freqs_cis, inverse=inverse, interleaved=out_interleaved, keep_fp32=True)
    q_pe_fp32 = q_pe_fp32.view(NUM_TOKENS, N_LOCAL_HEADS, rope_dim)
    nope_part = attnQWithQr_reshaped[..., :-rope_dim].reshape(NUM_TOKENS, N_LOCAL_HEADS, nope_dim)
    # f32 scale to match the kernel's 1/sqrtf(stepDim).
    rotate_scale = float(np.float32(1.0) / np.sqrt(np.float32(q_dim)))
    rope_ref = (q_pe_fp32 * rotate_scale).to(test_dtype)
    nope_ref = (nope_part.float() * rotate_scale).to(test_dtype)
    full_ref = torch.cat([nope_ref, rope_ref], dim=-1)

    # actual: rope_complex scales the rope region; muls scales the nope region in place.
    torch.npu.synchronize()
    rope_complex(
        runtime,
        N_LOCAL_HEADS,
        q_dim,
        rope_dim,
        q,
        freqs_cis_xlite,
        position,
        rope_out,
        inverse=inverse,
        out_interleaved=out_interleaved,
        do_rotate=True,
    )
    q_flat = q.view(NUM_TOKENS * N_LOCAL_HEADS, q_dim)
    muls(runtime, q_flat, rotate_scale, q_flat, calc_offset=0, calc_num=nope_dim)
    torch.npu.synchronize()

    scaled_nope = q.view(NUM_TOKENS, N_LOCAL_HEADS, q_dim)[..., :nope_dim]
    full = torch.cat([scaled_nope, rope_out], dim=-1)

    # The reference's complex-mul lowering rounds differently than the kernel's separated ops (same two-chain
    # 1-ulp family as above, bitwise-equal on 910B only): bf16 takes (1e-2, 1e-2); fp16 keeps the tight bound as above.
    atol, rtol = (1e-2, 1e-2) if test_dtype == torch.bfloat16 else (1e-5, 1e-3)
    torch.testing.assert_close(full_ref, full, atol=atol, rtol=rtol)


@pytest.mark.parametrize("out_interleaved", INTERLEAVED)
@pytest.mark.parametrize("inverse", INVERSE)
@pytest.mark.parametrize("test_dtype,rope_dim,q_dim", CASES, ids=[_case_id(c) for c in CASES])
def test_rope_complex(runtime, test_dtype, rope_dim, q_dim, inverse, out_interleaved):
    check_rope_complex(runtime, test_dtype, rope_dim, q_dim, inverse, out_interleaved)


@pytest.mark.parametrize("out_interleaved", INTERLEAVED)
@pytest.mark.parametrize("test_dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def test_rope_complex_ub_boundary(runtime, test_dtype, out_interleaved):
    """Multi-head Q row at the ROPE_COMPLEX_MAX_ELEMENTS_PER_TOKEN corner.

    64 heads (4096 elements/ token, 178.5 KiB) on the 192KB C220 UB, 86 heads
    (5504, 239 KiB) on the 248KB C310 one (issue #47): the widest single-pass
    row the kernel's UB layout admits, matching model.cpp's headsPerTile
    tiling bound. ropeDim=64 with out_interleaved=True is the flat-vgather
    worst case (the table is 4 bytes per rope element).
    """
    check_rope_complex(runtime, test_dtype, 64, 64, False, out_interleaved, n_local_heads=ROPE_UB_HEADS)


@pytest.mark.parametrize("out_interleaved", INTERLEAVED)
@pytest.mark.parametrize("inverse", INVERSE)
@pytest.mark.parametrize("test_dtype,rope_dim,q_dim", COMBINED_CASES, ids=[_case_id(c) for c in COMBINED_CASES])
def test_rope_complex_combined(runtime, test_dtype, rope_dim, q_dim, inverse, out_interleaved):
    check_combined(runtime, test_dtype, rope_dim, q_dim, inverse, out_interleaved)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
