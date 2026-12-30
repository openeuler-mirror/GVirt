# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
"""Real binding initialization: only exact FP32 wq_b upcasts are restored."""

import pytest
import torch
import torch_npu  # noqa: F401

from xlite._C import AttnType, Model, ModelConfig, Runtime


@pytest.mark.parametrize("lossless,enabled", [(True, True), (False, True), (True, False)])
def test_glm_qb_dtype_after_init(lossless, enabled, monkeypatch):
    monkeypatch.setenv("XLITE_INDEXER_QB_BF16", "1" if enabled else "0")
    # The process environment is captured when an XRuntime is constructed;
    # Model.init consumes that runtime snapshot rather than calling getenv.
    runtime_env = Runtime(0, size=0)
    config = ModelConfig()
    values = dict(
        vocab_size=2,
        hidden_size=4096,
        n_layers=1,
        n_dense_layers=1,
        attn_type=AttnType.AttnHybridKda,
        n_heads=8,
        n_kv_heads=1,
        head_dim=128,
        rope_head_dim=0,
        nope_head_dim=256,
        v_head_dim=256,
        q_lora_rank=1536,
        kv_lora_rank=512,
        intermediate_size=8,
        def_tp_size=1,
        def_dp_size=1,
        moe_tp_size=1,
        moe_ep_size=1,
        max_seq_len=8192,
        max_batch_size=64,
        max_m=8192,
        norm_eps=1e-5,
        block_sizes=[128, 32],
        hc_mult=4,
        hc_sinkhorn_iters=20,
        hc_eps=1e-6,
        linear_num_k_heads=1,
        linear_num_v_heads=1,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        index_kpool=4,
        index_kpool_compress=True,
        index_kpool_always_select_tail=True,
        index_topk=2048,
        index_head_dim=128,
        index_n_heads=32,
        kda_layers=[],
        full_attn_layers=[0],
    )
    for key, value in values.items():
        setattr(config, key, value)
    model = Model()
    # Unused weights are initialization placeholders; no model forward is run.
    stub = torch.ones(2, 2, dtype=torch.bfloat16)
    model.embed = stub
    model.norm = stub
    model.head = stub
    fields = (
        "attn_norm attn_out mlp_norm mlp_up_gate mlp_down "
        "mla_qkv_a mla_q_b mla_q_norm mla_kv_norm mla_wuv mla_wuk_t "
        "linear_in_proj_q linear_in_proj_k linear_in_proj_v linear_in_proj_b "
        "linear_in_proj_f_a linear_f_b_proj linear_in_proj_g_a linear_g_b_proj "
        "linear_q_conv1d linear_k_conv1d linear_v_conv1d linear_a_log "
        "linear_dt_bias linear_norm linear_out_proj index_k_norm index_k_norm_bias "
        "index_wk index_weights_proj index_kpool_gate index_kpool_ape"
    )
    for field in fields.split():
        setattr(model, field, [stub])
    for field in ("hc_attn_fn", "hc_ffn_fn", "hc_attn_scale", "hc_ffn_scale", "hc_attn_base", "hc_ffn_base"):
        setattr(model, field, [stub.float()])
    original = torch.randn(4096, 1536, dtype=torch.bfloat16, device="cpu").float()
    if not lossless:
        original[0, 0] += 1e-5
        assert not torch.equal(original, original.bfloat16().float())
    supplied = original.npu()
    model.index_q_b = [supplied]
    torch.npu.synchronize()
    model.init(config, 0)
    assert runtime_env is not None
    bound = model.index_q_b[0]
    assert bound.dtype == (torch.bfloat16 if lossless and enabled else torch.float32)
    assert supplied.dtype == torch.float32
    assert torch.equal(bound.cpu().float(), original)
