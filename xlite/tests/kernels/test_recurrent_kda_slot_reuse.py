"""The next MTE2 load must not overwrite a pending state-store UB slot."""

import pytest
import torch
import torch_npu  # noqa: F401

from xlite._C import recurrent_gated_delta_rule_kda_paged

XLITE_COVERAGE_KERNEL_PREFIXES = ("recurrent_gated_delta_rule_kda_paged_",)


def _check_slot_reuse(runtime, dtype, state_fp32, batch, value_dim, seed, key_dim=128, null_pages=False):
    rng = torch.Generator(device="cpu").manual_seed(719 + seed)
    kh, heads, k_dim = 4, 8, key_dim
    state_dtype = torch.float32 if state_fp32 else dtype
    q, k, gate = [(torch.randn(batch, kh, k_dim, generator=rng, device="cpu") * 0.2).to(dtype) for _ in range(3)]
    v = (torch.randn(batch, heads, value_dim, generator=rng, device="cpu") * 0.2).to(dtype)
    beta = torch.randn(batch, heads, generator=rng, device="cpu").to(dtype)
    a = torch.randn(kh, generator=rng, device="cpu") * 0.3
    bias = torch.randn(kh, k_dim, generator=rng, device="cpu") * 0.2
    original = (torch.randn(batch + 1, heads, value_dim, k_dim, generator=rng, device="cpu") * 0.01).to(state_dtype)
    qf = q.float() * torch.rsqrt(q.float().square().sum(-1, keepdim=True) + 1e-6) * k_dim**-0.5
    kf = k.float() * torch.rsqrt(k.float().square().sum(-1, keepdim=True) + 1e-6)
    qf, kf = [x.repeat_interleave(heads // kh, dim=1) for x in [qf, kf]]
    decay = (-5 * torch.sigmoid(a.exp()[None, :, None] * (gate.float() + bias))).exp()
    expected_state = original[1:].float() * decay.repeat_interleave(heads // kh, dim=1).unsqueeze(-2)
    delta = (v.float() - (expected_state * kf.unsqueeze(-2)).sum(-1)) * beta.float().sigmoid().unsqueeze(-1)
    expected_state += delta.unsqueeze(-1) * kf.unsqueeze(-2)
    expected_out = (expected_state * qf.unsqueeze(-2)).sum(-1).to(dtype)
    indices_cpu = torch.arange(1, batch + 1, dtype=torch.int32, device="cpu")
    if null_pages:
        # Alternate valid pages with null pages; the final entry is -1 so exit
        # drains flags still owned by earlier decoupled heads.
        for b in range(batch):
            if b % 4 == 1:
                indices_cpu[b] = 0
            elif b % 4 == 3:
                indices_cpu[b] = -1
        valid = indices_cpu > 0
        expected_out[~valid] = 0
        expected_state[~valid] = original[1:][~valid].float()
    qn, kn, vn, betan, gaten = [x.flatten(1).npu() for x in [q, k, v, beta, gate]]
    an, biasn = a.npu(), bias.flatten().npu()
    state, out = original.npu(), torch.empty_like(vn)
    indices = indices_cpu.npu()

    def call():
        recurrent_gated_delta_rule_kda_paged(
            runtime,
            qn,
            kn,
            vn,
            betan,
            gaten,
            an,
            biasn,
            state,
            out,
            indices,
            kh,
            heads,
            k_dim,
            value_dim,
            k_dim**-0.5,
            -5.0,
            1e-6,
        )

    def check():
        torch.npu.synchronize()
        torch.testing.assert_close(
            out.cpu(),
            expected_out.flatten(1),
            rtol={torch.bfloat16: 0.02, torch.float16: 0.004, torch.float32: 1e-4}[dtype],
            atol=2e-4,
        )
        torch.testing.assert_close(state.cpu()[1:], expected_state.to(state_dtype), rtol=0.02, atol=2e-4)
        torch.testing.assert_close(state.cpu()[0], original[0], rtol=0, atol=0)

    torch.npu.synchronize()
    call()
    check()
    # The public binding owns and synchronizes xlite's internal stream, so use
    # repeated eager launches instead of torch.npu.graph capture to check that
    # no per-slot event flags leak between launches.
    for _ in range(5):
        state.copy_(original)
        torch.npu.synchronize()
        call()
        check()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("state_fp32", [False, True])
@pytest.mark.parametrize("batch", [8, 16, 32])
@pytest.mark.parametrize("value_dim", [64, 128])
@pytest.mark.parametrize("seed", [0, 1])
def test_recurrent_kda_slot_reuse(runtime, dtype, state_fp32, batch, value_dim, seed):
    _check_slot_reuse(runtime, dtype, state_fp32, batch, value_dim, seed)


@pytest.mark.parametrize("key_dim", [64, 80])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("state_fp32", [False, True])
@pytest.mark.parametrize("batch", [8, 16])
@pytest.mark.parametrize("value_dim", [64, 128])
def test_recurrent_kda_slot_reuse_non128(runtime, dtype, state_fp32, batch, value_dim, key_dim):
    _check_slot_reuse(runtime, dtype, state_fp32, batch, value_dim, 0, key_dim=key_dim)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("state_fp32", [False, True])
@pytest.mark.parametrize("batch", [8, 16, 32])
@pytest.mark.parametrize("value_dim", [64, 128])
def test_recurrent_kda_slot_reuse_decoupled_null_pages(runtime, dtype, state_fp32, batch, value_dim):
    _check_slot_reuse(runtime, dtype, state_fp32, batch, value_dim, 0, null_pages=True)


@pytest.mark.parametrize("batch", [1, 8, 16, 32, 48, 64])
def test_early_load_fp32_state(runtime, batch):
    # The reference helper intentionally generates CPU data. Explicit scope
    # avoids inheriting the kernel suite's NPU factory default.
    with torch.device("cpu"):
        _check_slot_reuse(runtime, torch.bfloat16, True, batch, 128, 0)
