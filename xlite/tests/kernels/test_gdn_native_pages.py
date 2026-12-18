#!/usr/bin/env python3
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
"""Compare native padded pages with PyTorch; untouched pages/guards must match exactly.

Collected by pytest; also directly executable:
``python tests/kernels/test_gdn_native_pages.py``.
"""

import math
import sys

import pytest
import torch
import torch_npu  # noqa: F401

from xlite._C import linear_att_conv_and_silu_paged, recurrent_gated_delta_rule_paged

XLITE_COVERAGE_KERNEL_PREFIXES = ("conv1d_and_silu_paged_", "recurrent_gated_delta_rule_paged_")


def _dtype_id(dtype):
    return str(dtype).removeprefix("torch.")


DTYPES = [torch.bfloat16, torch.float16, torch.float32]
STATE_DTYPE_PAIRS = [
    pytest.param(dtype, state_dtype, id=f"{_dtype_id(dtype)}-{_dtype_id(state_dtype)}")
    for dtype in DTYPES
    for state_dtype in dict.fromkeys((dtype, torch.float32))
]
METADATA_MODES = ["legacy", "none", "align"]
# The chained case runs the second page order against the state left by the first,
# pinning state persistence across runs; the single-order case covers a clean pool.
ORDER_CHAINS = [
    pytest.param(([6, 2, 3, 0],), id="order0"),
    pytest.param(([6, 2, 3, 0], [2, 6, 4, -1]), id="order0-order1"),
]


def check_conv_case(runtime, metadata_mode, dtype, orders):
    # A storage offset and padding expose addressing bugs even when pages are reordered.
    channels, width, pages, batch = 64, 4, 8, 4
    stride = 256
    raw = torch.randn(32 + pages * stride, dtype=dtype, device="npu")
    state = raw.as_strided((pages, width - 1, channels), (stride, channels, 1), 32)
    x = torch.randn(batch, channels, dtype=dtype, device="npu")
    weight = torch.randn(channels, width, dtype=dtype, device="npu")
    out = torch.empty_like(x)
    indices = torch.empty(batch, dtype=torch.int32, device="npu")
    for order in orders:
        indices.copy_(torch.tensor(order, dtype=torch.int32, device="npu"))
        metadata = {}
        selected = indices
        if metadata_mode != "legacy":
            cached = torch.tensor([63, 64, 128, 0], dtype=torch.int32)
            columns = cached // 64 if metadata_mode == "align" else torch.zeros_like(cached)
            table = torch.full((batch, 3), 7, dtype=torch.int32)
            table[torch.arange(batch), columns.long()] = torch.tensor(order, dtype=torch.int32)
            table[-1, 0] = 7
            storage = torch.full((32 + batch * 7 + 32,), -1, dtype=torch.int32, device="npu")
            selected = storage.as_strided((batch, 3), (7, 1), 32)
            selected.copy_(table)
            metadata = {
                "cached_lens": cached.to("npu"),
                "state_block_size": 64,
                "aligned": metadata_mode == "align",
            }
        before = raw.cpu().clone()
        ref = before.clone()
        ref_state = ref.as_strided(state.shape, state.stride(), 32)
        expected = torch.zeros_like(x.cpu())
        for b, page in enumerate(order):
            if page <= 0:
                continue
            history = torch.cat((ref_state[page].float(), x[b : b + 1].cpu().float()), dim=0)
            expected[b] = torch.nn.functional.silu((history.T * weight.cpu().float()).sum(-1)).to(dtype)
            ref_state[page].copy_(history[1:].to(dtype))
        torch.npu.synchronize()
        linear_att_conv_and_silu_paged(runtime, x, state, weight, out, selected, **metadata)
        torch.testing.assert_close(out.cpu(), expected, rtol=0.025, atol=0.025)
        torch.testing.assert_close(raw.cpu(), ref, rtol=0, atol=0)


def check_ssm_case(runtime, dtype, state_dtype, orders):
    heads, key_dim, value_dim = 2, 128, 128
    pages, batch = 8, 4
    logical = heads * key_dim * value_dim
    stride = logical + 128
    raw = torch.randn(32 + pages * stride, dtype=state_dtype, device="npu") * 0.05
    ssm = raw.as_strided(
        (pages, heads, value_dim, key_dim),
        (stride, key_dim * value_dim, key_dim, 1),
        32,
    )
    q = torch.randn(batch, heads * key_dim, dtype=dtype, device="npu") * 0.1
    k = torch.randn_like(q) * 0.1
    v = torch.randn(batch, heads * value_dim, dtype=dtype, device="npu") * 0.1
    beta = torch.rand(batch, heads, dtype=dtype, device="npu")
    g = -torch.rand_like(beta)
    out = torch.empty_like(v)
    indices = torch.empty(batch, dtype=torch.int32, device="npu")
    for order in orders:
        indices.copy_(torch.tensor(order, dtype=torch.int32, device="npu"))
        ref = raw.cpu().clone()
        rs = ref.as_strided(ssm.shape, ssm.stride(), 32)
        expected = torch.zeros_like(v.cpu())
        for b, page in enumerate(order):
            if page <= 0:
                continue
            old = rs[page].float() * g[b].cpu().float().exp()[:, None, None]
            kk = k[b].cpu().float().reshape(heads, key_dim)
            qq = q[b].cpu().float().reshape(heads, key_dim) / math.sqrt(key_dim)
            delta = (v[b].cpu().float().reshape(heads, value_dim) - (old * kk[:, None, :]).sum(-1)) * beta[
                b
            ].cpu().float()[:, None]
            new = old + delta[:, :, None] * kk[:, None, :]
            expected[b] = (new * qq[:, None, :]).sum(-1).flatten().to(dtype)
            rs[page].copy_(new.to(state_dtype))
        before = raw.cpu().clone()
        torch.npu.synchronize()
        recurrent_gated_delta_rule_paged(
            runtime,
            q,
            k,
            v,
            beta,
            g,
            ssm,
            out,
            indices,
            heads,
            heads,
            key_dim,
            value_dim,
        )
        actual = raw.cpu()
        torch.testing.assert_close(out.cpu(), expected, rtol=0.025, atol=0.005)
        torch.testing.assert_close(actual, ref, rtol=0.025, atol=0.005)
        modified = torch.zeros_like(before, dtype=torch.bool)
        for page in order:
            if page > 0:
                modified[32 + page * stride : 32 + page * stride + logical] = True
        assert torch.equal(actual[~modified], before[~modified]), "unselected page/guard changed"


@pytest.mark.parametrize("orders", ORDER_CHAINS)
@pytest.mark.parametrize("metadata_mode", METADATA_MODES)
@pytest.mark.parametrize("dtype", DTYPES, ids=_dtype_id)
def test_native_padded_conv(runtime, metadata_mode, dtype, orders):
    check_conv_case(runtime, metadata_mode, dtype, orders)


@pytest.mark.parametrize("orders", ORDER_CHAINS)
@pytest.mark.parametrize("dtype,state_dtype", STATE_DTYPE_PAIRS)
def test_native_padded_ssm(runtime, dtype, state_dtype, orders):
    # Native state may stay in the input dtype or be forced to fp32.
    check_ssm_case(runtime, dtype, state_dtype, orders)


@pytest.mark.parametrize("source", ["table", "cached_lens"], ids=["cpu_table", "cpu_cached_lens"])
def test_conv_metadata_device_rejections(runtime, source):
    batch, pages, channels, width = 4, 8, 64, 4
    x = torch.randn(batch, channels, dtype=torch.bfloat16)
    weight = torch.randn(channels, width, dtype=x.dtype)
    table = torch.ones(batch, 3, dtype=torch.int32)
    cached = torch.full((batch,), 63, dtype=torch.int32)
    conv = torch.zeros(pages, width - 1, channels, dtype=x.dtype)
    if source == "table":
        table = table.cpu()
    else:
        cached = cached.cpu()
    before = conv.clone()
    with pytest.raises(RuntimeError) as error:
        linear_att_conv_and_silu_paged(
            runtime,
            x,
            conv,
            weight,
            torch.empty_like(x),
            table,
            cached_lens=cached,
            state_block_size=64,
        )
    assert "runtime NPU" in str(error.value), str(error.value)
    assert torch.equal(before, conv), "rejected call changed conv state"


# C>=5 is the hybrid MTP widened-table contract, not a cached-length raw
# table. Both public decode families must reject the ambiguous combination
# before launching a kernel or mutating either cache.
@pytest.mark.parametrize("family", ["conv", "ssm"])
def test_widened_mtp_cached_lens_rejections(runtime, family):
    batch, pages, channels, width = 4, 8, 64, 4
    heads, key_dim, value_dim = 2, 128, 128
    x = torch.randn(batch, channels, dtype=torch.bfloat16, device="npu")
    weight = torch.randn(channels, width, dtype=x.dtype, device="npu")
    conv = torch.zeros(pages, width - 1, channels, dtype=x.dtype, device="npu")
    q = torch.randn(batch, heads * key_dim, dtype=x.dtype, device="npu") * 0.1
    k = torch.randn_like(q) * 0.1
    v = torch.randn(batch, heads * value_dim, dtype=x.dtype, device="npu") * 0.1
    beta = torch.rand(batch, heads, dtype=x.dtype, device="npu")
    g = -torch.rand_like(beta)
    ssm = torch.zeros(pages, heads, value_dim, key_dim, dtype=torch.float32, device="npu")
    widened = torch.ones(batch, 5, dtype=torch.int32, device="npu")
    cached = torch.full((batch,), 64, dtype=torch.int32, device="npu")
    if family == "conv":
        function = linear_att_conv_and_silu_paged
        args = (runtime, x, conv, weight, torch.empty_like(x), widened)
        cache = conv
    else:
        function = recurrent_gated_delta_rule_paged
        args = (runtime, q, k, v, beta, g, ssm, torch.empty_like(v), widened, heads, heads, key_dim, value_dim)
        cache = ssm
    before = cache.clone()
    with pytest.raises(RuntimeError, match="unsupported for widened MTP tables"):
        function(*args, cached_lens=cached, state_block_size=64)
    assert torch.equal(cache, before), "rejected call changed state"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
