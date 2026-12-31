"""Type stubs for :mod:`xlite._C`.

This file mirrors the symbols exported by `csrc/_C.cpp`.
The typing and docstrings are designed for Python 3.11 onward (the abi3 floor).
"""

from __future__ import annotations

from enum import Enum
from typing import List, Optional, Sequence, Union, overload

import torch

class Runtime:
    """Ascend runtime handle for streams, communication, and tensor pools.

    Attributes:
        task_id (int): Current task slot used by multi-task parallel execution.
        notify (int): Opaque aclrtNotify handle as an integer (created by
            init_tensor_pool's XCCL stage; 0 while unset).
        peer_notify (int): Peer aclrtNotify handle as an integer; only set
            from Python, by the multi-task-parallel cross-wiring
            (``rt0.peer_notify = rt1.notify``).
        multi_task_parallel (bool): Enables the dual-task scheduling path.
    """

    task_id: int = ...
    """Current task slot used by multi-task parallel execution."""
    soc_name: str = ...
    """SoC name from ``aclrtGetSocName()``, read once in Init (e.g.
    "Ascend910_9382"); selects the fused-route WALK_EQUIV part ratio."""
    notify: int = ...
    """Opaque aclrtNotify handle as an integer (0 while unset)."""
    peer_notify: int = ...
    """Peer aclrtNotify handle as an integer; set from Python for multi-task parallel."""
    multi_task_parallel: bool = ...
    """Enables the dual-task scheduling path."""

    def __init__(
        self,
        devid: int,
        *,
        size: int = 0,
        rank: int = 0,
        tp_size: int = 1,
        dp_size: int = 1,
        moe_tp_size: int = 1,
        moe_ep_size: int = 1,
    ) -> None:
        """Create a runtime for one Ascend device.

        Args:
            devid (int): Device ID passed to the ACL runtime.
            size (int): Optional tensor-pool size in MB.
            rank (int): Global rank in the distributed group.
            tp_size (int): Tensor-parallel group size.
            dp_size (int): Data-parallel group size.
            moe_tp_size (int): Tensor-parallel size for MoE layers.
            moe_ep_size (int): Expert-parallel size for MoE layers.
        """

    def update_core_num(self, util: float) -> None:
        """Scale active AI/vector core counts by utilization.

        Args:
            util (float): Utilization ratio, typically in `[0, 1]`.

        Returns:
            None: The runtime updates rounded AI/vector core counts.
        """

    def init_tensor_pool(
        self,
        size: int,
        msg_bytes_tp: int = 0,
        msg_bytes_dp: int = 0,
        msg_bytes_ep: int = 0,
    ) -> int:
        """Initialize the tensor pool and report the collective payload sizes.

        The payload sizes let xlite size each HCCL communicator from the largest message it
        will actually issue, instead of inheriting the process-wide ``HCCL_BUFFSIZE``. They
        are optional: callers that omit them keep the previous behaviour (no per-communicator
        configuration).

        Args:
            size (int): Requested pool size in megabytes.
            msg_bytes_tp (int, default=0): Largest single collective payload (bytes) the TP
                communicator can issue. ``0`` means "unknown" and configures nothing.
            msg_bytes_dp (int, default=0): Same for the DP communicator; ``0`` falls back to
                ``msg_bytes_tp``.
            msg_bytes_ep (int, default=0): Same for the EP communicator; ``0`` falls back to
                ``msg_bytes_tp``.

        Returns:
            int: `0` on success.

        Note:
            Passing `0` for `size` leaves the current pool unchanged. The buffers are
            allocated lazily on the first collective of each communicator, so a communicator
            that never issues one costs no HBM.
        """

    def set_current_context(self) -> None:
        """Set the runtime ACL context as current.

        Returns:
            None: Context is updated on the calling thread.
        """

    def configure_swizzle(self, swizzle: int, use_swizzle_table: bool) -> None:
        """Configure swizzle parameters for matrix multiplication

        Args:
            swizzle(int): new default swizzle valuey.
            use_swizzle_table(bool): Whether to use precomputed swizzle values from xlite.

        Returns:
            None: The runtime updates swizzle configuration.
        """

    def synchronize(self) -> None:
        """Synchronize the runtime's current stream (block until queued work completes).

        Returns:
            None: The calling thread blocks until pending device work finishes.
        """

    def set_engram_inputs(self, rows_vec: List[torch.Tensor], mask: torch.Tensor) -> None:
        """Set DeepSeek-V4.1 per-request engram lookup rows and token mask.

        ``rows_vec`` has one entry per engram layer (V4.1 layers 1 and 14 use distinct
        embedding tables → distinct lookup rows), each ``[T, ngram_cols]`` bf16; an empty
        list disables the engram gate. ``mask`` is ``[T]`` int32 token eligibility, shared
        across engram layers. Consumed by :meth:`ForwardLayersMhcEngram` on engram layers.

        Args:
            rows_vec(List[torch.Tensor]): per-engram-layer ``[T, ngram_cols]`` bf16
                hash-lookup result rows, or an empty list to disable the gate.
            mask(torch.Tensor): ``[T]`` int32 token eligibility, or undefined.
        """

class V41LayerRole:
    """Per-layer role descriptor for DeepSeek-V4.1 (mirrors vllm's
    ``DeepseekV41LayerRole``). An empty ``v41_roles`` list on :class:`ModelConfig`
    selects the V4 code path (byte-identical V4 regression); a non-empty list
    drives the V4.1 role-gated attention/indexer/compressor write paths.

    Attributes:
        kv_source_layer (int): Absolute layer id of the KV source this layer
            reads from (or its own id if it is the source). ``-1`` = none.
        index_source_layer (int): Absolute layer id of the index source this
            layer reads from (or its own id if it is the source). ``-1`` = none.
        is_kv_source (bool): This layer owns the compressor write path
            (wkv+gate+pool+rope -> long_kv+state).
        is_index_source (bool): This layer owns the index-K write path
            (wk(latent)->k_norm->rope->quant).
        is_candidate_source (bool): This layer produces the candidate filter.
        uses_candidate_filter (bool): This layer applies the candidate filter.
        engram_slot (int): Index into the per-engram-layer weight slots
            (``engram_wkv`` etc.) when this layer is an engram layer, else ``-1``.
    """

    kv_source_layer: int = ...
    index_source_layer: int = ...
    is_kv_source: bool = ...
    is_index_source: bool = ...
    is_candidate_source: bool = ...
    uses_candidate_filter: bool = ...
    engram_slot: int = ...

class ModelConfig:
    """Model hyperparameters and layout used by :class:`Model`.

    Attributes:
        vocab_size (int): Vocabulary size for embedding and LM head.
        hidden_size (int): Transformer hidden width.
        n_layers (int): Total number of transformer layers.
        attn_type (AttnType): Attention family.
        n_heads (int): Number of attention heads.
        n_kv_heads (int): Number of key/value heads.
        head_dim (int): Per-head dimension for MHA.
        nope_head_dim (int): Non-RoPE query dimension for MLA/DSA.
        rope_head_dim (int): RoPE query/value dimension.
        v_head_dim (int): Value projection dimension.
        q_lora_rank (int): LoRA rank for query projection.
        kv_lora_rank (int): LoRA rank for key/value projection.
        quant_attn_weight_transpose (bool): Whether quanted attention weights are transposed.
        quant_attn_weight_nz (bool): Deprecated: ignored (nz is auto-detected);
            will be removed.
        norm_eps (float): RMSNorm/LayerNorm epsilon.
        rope_theta (float): Rotary base frequency.
        softmax_scale (float): Attention softmax scale.
        n_dense_layers (int): Number of dense FFN layers.
        n_routed_experts (int): Number of routed experts.
        num_redundant_experts (int): EPLB redundant expert slots (total across EP ranks).
            Total physical slots = n_routed_experts + num_redundant_experts, divided evenly
            across moe_ep_size ranks. Informational for slot sizing only: remap is active iff
            :attr:`Model.expert_replica_routing_table` is bound (upstream EPLB permutes experts
            across ranks even with zero redundancy).
        n_shared_experts (int): Number of shared experts.
        n_expert_groups (int): Number of expert groups.
        n_limited_groups (int): Number of limited routing groups.
        n_act_experts (int): Number of active experts.
        intermediate_size (int): Dense FFN intermediate width.
        moe_intermediate_size (int): MoE FFN intermediate width.
        route_scale (float): Routing score scale.
        def_tp_size (int): Default tensor-parallel size.
        def_dp_size (int): Default data-parallel size.
        moe_ep_size (int): Expert-parallel size.
        moe_tp_size (int): tensor-parallel size in MoE.
        max_seq_len (int): Maximum sequence length.
        max_batch_size (int): Maximum batch size.
        max_m (int): Maximum token count batched.
        max_num_batched_tokens (int): Maximum token count batched.
        num_spec_tokens (int): Speculative decoding draft tokens per sequence; ``-1`` = unset.
        block_size (int): KV block size.(deprecated)
        block_sizes (List[int]): Per-attention-type KV block sizes. Single-element for
            non-CXA; for CXA one entry per 5-tuple cache in order
            ``(indexer_state, indexer_k, compress_kv, state, swa_kv)``. Seeded from
            ``block_size`` when empty at construction.
        weight_nz (bool): Deprecated: ignored (nz is auto-detected); will be removed.
        experts_weight_transpose (bool): Whether expert weights are transposed.
        experts_weight_nz (bool): Deprecated: ignored (nz is auto-detected); will be removed.
        gate_captured (bool): Deprecated: ignored; will be removed.
        mla_wuv_weight_nz (bool): Deprecated: ignored (nz is auto-detected); will be removed.
        mla_wukt_weight_nz (bool): Deprecated: ignored (nz is auto-detected); will be removed.
        qkv_bias (bool): Whether MHA QKV has bias.
        qk_norm (bool): Whether MHA applies Q/K norm.
        qk_norm_full (bool): Whether MHA applies Q/K norm full.
        attn_output_gate (bool): Whether full MHA applies sigmoid output gate (Qwen3.5).
            When true, fused mha_qkv layout is [Q | K | V | Gate].
        linear_num_k_heads (int): Number of key heads for linear attention layers.
        linear_num_v_heads (int): Number of value heads for linear attention layers.
        linear_key_head_dim (int): Key head dim for linear attention layers.
        linear_value_head_dim (int): Value head dim for linear attention layers.
        linear_conv_kernel_dim (int): Causal conv1d kernel size for linear attention layers.
        full_attention_interval (int): Interval between full-attention layers in hybrid models.
        scoring_func (ScoringFuncType): MoE scoring function.
        norm_topk_prob (bool): Whether top-k probabilities are normalized.
        mrope_section (List[int]): mRoPE section layout values.
        mrope_interleaved (bool): Whether mRoPE layout is interleaved.
        deepstack_num_level (int): Number of deepstack levels.
        index_head_dim (int): Indexer head dimension.
        index_n_heads (int): Indexer head count.
        index_topk (int): Indexer top-k size.
        candidate_source_layer (int): Layer id whose indexer top-k output forms the
            candidate pool (DeepSeek-V4.1 two-level top-k). ``-1`` disables the
            candidate filter.
        candidate_topk_blocks (int): Candidate pool size in paged blocks per query;
            ``0`` disables the candidate filter. In source mode (mode 1) this must
            be a positive multiple of 8 (the VEC scratch bases it places must stay
            32B-aligned) and ``<= index_topk``.
        candidate_block_size (int): Candidate group size in tokens within one paged
            block.
        index_softmax_scale (float): Indexer softmax scale.(deprecated)
        index_rope_interleaved (bool): Whether indexer RoPE is interleaved.
        index_full_mask (List[bool]): Per-layer indexer mask. ``True``: full indexer layer;
            ``False``: shared indexer layer. Empty enables all full indexer layers;
            otherwise length must match ``n_layers``.
        index_c8_mask (List[bool]): Per-runtime-layer Indexer C8 mask; empty disables C8.
        sfa_c8_mask (List[bool]): Per-runtime-layer SFA-C8 mask; empty disables C8.
        enable_dsa_cp (bool): Whether DSA attention uses context parallelism across TP ranks.
        o_groups (int): Output projection group count (DeepSeek-V4).
        o_lora_rank (int): Output projection LoRA rank (DeepSeek-V4).
        window_size (int): Sliding window attention size (DeepSeek-V4).
        compress_rope_theta (float): KV compressor RoPE base (DeepSeek-V4).
        original_seq_len (int): YaRN original sequence length (DeepSeek-V4).
        rope_factor (float): YaRN extension factor (DeepSeek-V4).
        beta_fast (int): YaRN beta_fast (DeepSeek-V4).
        beta_slow (int): YaRN beta_slow (DeepSeek-V4).
        hc_mult (int): Multi-stage Hyper-Connections multiplier (DeepSeek-V4).
        hc_sinkhorn_iters (int): MHC Sinkhorn iterations (DeepSeek-V4).
        hc_eps (float): MHC Sinkhorn epsilon (DeepSeek-V4).
        swiglu_limit (float): SwiGLU clamp limit; 0 disables (DeepSeek-V4).
        n_hash_layers (int): Number of hash-routed MoE layers (DeepSeek-V4).
        compress_ratios (List[int]): Per-layer KV compression ratios (DeepSeek-V4).
        aux_layer_ids (List[int]): EAGLE3 aux capture layer ids (0-indexed global); empty
            disables aux capture. ``k`` captures the raw (un-normalized) residual entering
            layer ``k``; ``k == n_layers`` captures the final residual. See
            :attr:`aux_layer_ids` and :meth:`Model.forward`.
        gate_lower_bound (float): KDA safe_gate lower bound (GLM-5.3-Flash):
            ``gate = gate_lower_bound * sigmoid(exp(A_log) * (g1 + dt_bias))``.
        index_kpool (int): Indexer kpool compression group size. HYBRID_KDA requires
            ``index_kpool > 1``.
        index_kpool_compress (bool): Whether indexer kpool compression is enabled.
            HYBRID_KDA requires ``True``.
        index_kpool_always_select_tail (bool): Force the current tail token into the last
            top-k slot. Only ``True`` is supported; ``False`` is rejected.
        kda_layers (List[int]): Layer ids dispatched to KDA linear attention
            (GLM-5.3-Flash hybrid); remaining layers default to full attention.
        full_attn_layers (List[int]): Layer ids dispatched to full sparse-MLA attention
            (GLM-5.3-Flash hybrid).
    """

    vocab_size: int = ...
    """Vocabulary size for embedding and LM head."""
    hidden_size: int = ...
    """Transformer hidden width."""
    n_layers: int = ...
    """Total number of transformer layers."""
    attn_type: AttnType = ...
    """Attention family."""
    n_heads: int = ...
    """Number of attention heads."""
    n_kv_heads: int = ...
    """Number of key/value heads."""
    head_dim: int = ...
    """Per-head dimension for MHA."""
    nope_head_dim: int = ...
    """Non-RoPE query dimension for MLA/DSA."""
    rope_head_dim: int = ...
    """RoPE query/value dimension."""
    v_head_dim: int = ...
    """Value projection dimension."""
    q_lora_rank: int = ...
    """LoRA rank for query projection."""
    kv_lora_rank: int = ...
    """LoRA rank for key/value projection."""
    quant_attn_weight_transpose: bool = ...
    """Whether quanted attention weights are transposed."""
    quant_attn_weight_nz: bool = ...
    """Deprecated: ignored (nz is auto-detected); will be removed."""
    norm_eps: float = ...
    """RMSNorm/LayerNorm epsilon."""
    rope_theta: float = ...
    """Rotary base frequency."""
    softmax_scale: float = ...
    """Attention softmax scale."""
    n_dense_layers: int = ...
    """Number of dense FFN layers."""
    n_routed_experts: int = ...
    """Number of routed experts."""
    num_redundant_experts: int = ...
    """EPLB redundant expert slots (total across EP ranks). Total physical slots =
    n_routed_experts + num_redundant_experts, divided evenly across moe_ep_size ranks.
    Informational for slot sizing only: remap is active iff
    :attr:`Model.expert_replica_routing_table` is bound."""
    n_shared_experts: int = ...
    """Number of shared experts."""
    n_expert_groups: int = ...
    """Number of expert groups."""
    n_limited_groups: int = ...
    """Number of limited routing groups."""
    n_act_experts: int = ...
    """Number of active experts."""
    intermediate_size: int = ...
    """Dense FFN intermediate width."""
    moe_intermediate_size: int = ...
    """MoE FFN intermediate width."""
    route_scale: float = ...
    """Routing score scale."""
    def_tp_size: int = ...
    """Default tensor-parallel size."""
    def_dp_size: int = ...
    """Default data-parallel size."""
    moe_ep_size: int = ...
    """Expert-parallel size."""
    moe_tp_size: int = ...
    """Tensor-parallel size in MoE."""
    max_seq_len: int = ...
    """Maximum sequence length."""
    max_batch_size: int = ...
    """Maximum batch size."""
    max_m: int = ...
    """Maximum token count batched."""
    max_num_batched_tokens: int = ...
    """Maximum token count batched."""
    num_spec_tokens: int = ...
    """Speculative decoding draft tokens per sequence; ``-1`` = unset."""
    block_size: int = ...
    """KV block size.(deprecated)"""
    block_sizes: List[int] = ...
    """Per-attention-type KV block sizes. Single-element for non-CXA; for CXA one entry
    per 5-tuple cache in order (indexer_state, indexer_k, compress_kv, state, swa_kv).
    Seeded from ``block_size`` when empty at construction."""
    weight_nz: bool = ...
    """Deprecated: ignored (nz is auto-detected); will be removed."""
    experts_weight_transpose: bool = ...
    """Whether expert weights are transposed."""
    experts_weight_nz: bool = ...
    """Deprecated: ignored (nz is auto-detected); will be removed."""
    gate_captured: bool = ...
    """Deprecated: ignored; will be removed."""
    mla_wuv_weight_nz: bool = ...
    """Deprecated: ignored (nz is auto-detected); will be removed."""
    mla_wukt_weight_nz: bool = ...
    """Deprecated: ignored (nz is auto-detected); will be removed."""
    qkv_bias: bool = ...
    """Whether MHA QKV has bias."""
    qk_norm: bool = ...
    """Whether MHA applies Q/K norm."""
    qk_norm_full: bool = ...
    """Whether MHA applies Q/K norm full."""
    attn_output_gate: bool = ...
    """Whether full MHA applies sigmoid output gate (Qwen3.5)."""
    linear_num_k_heads: int = ...
    """Number of key heads for linear attention layers."""
    linear_num_v_heads: int = ...
    """Number of value heads for linear attention layers."""
    linear_key_head_dim: int = ...
    """Key head dim for linear attention layers."""
    linear_value_head_dim: int = ...
    """Value head dim for linear attention layers."""
    linear_conv_kernel_dim: int = ...
    """Causal conv1d kernel size for linear attention layers."""
    full_attention_interval: int = ...
    """Interval between full-attention layers in hybrid models."""
    gate_lower_bound: float = ...
    """KDA safe_gate lower bound (GLM-5.3-Flash)."""
    index_kpool: int = ...
    """Indexer kpool compression group size; HYBRID_KDA requires > 1."""
    index_kpool_compress: bool = ...
    """Whether indexer kpool compression is enabled."""
    index_kpool_always_select_tail: bool = ...
    """Force the current tail token into the last top-k slot."""
    kda_layers: List[int] = ...
    """Layer ids dispatched to KDA linear attention (GLM-5.3-Flash hybrid)."""
    full_attn_layers: List[int] = ...
    """Layer ids dispatched to full sparse-MLA attention (GLM-5.3-Flash hybrid)."""
    scoring_func: ScoringFuncType = ...
    """MoE scoring function."""
    norm_topk_prob: bool = ...
    """Whether top-k probabilities are normalized."""
    mrope_section: List[int] = ...
    """mRoPE section layout values."""
    mrope_interleaved: bool = ...
    """Whether mRoPE layout is interleaved."""
    deepstack_num_level: int = ...
    """Number of deepstack levels."""
    index_head_dim: int = ...
    """Indexer head dimension."""
    index_n_heads: int = ...
    """Indexer head count."""
    index_topk: int = ...
    """Indexer top-k size."""
    candidate_source_layer: int = ...
    """Layer id whose indexer top-k output forms the candidate pool (DeepSeek-V4.1 two-level top-k). ``-1`` disables
    the candidate filter."""
    candidate_topk_blocks: int = ...
    """Candidate pool size in paged blocks per query; ``0`` disables the candidate filter. In source mode
    (mode 1) this must be a positive multiple of 8 (the VEC scratch bases it places must stay 32B-aligned)
    and ``<= index_topk``."""
    candidate_block_size: int = ...
    """Candidate group size in tokens within one paged block."""
    index_softmax_scale: float = ...
    """Indexer softmax scale.(deprecated)"""
    index_rope_interleaved: bool = ...
    """Whether indexer RoPE is interleaved."""
    index_full_mask: List[bool] = ...
    """Per-layer indexer mask. ``True``: full indexer layer; ``False``: shared indexer layer. Pass as an empty list to
    enable all full indexer layers; otherwise, the list length must match :data:`n_layers`."""
    index_c8_mask: List[bool] = ...
    """Per-runtime-layer Indexer C8 mask; empty disables C8."""
    sfa_c8_mask: List[bool] = ...
    """Per-runtime-layer SFA-C8 mask; empty disables C8."""
    enable_dsa_cp: bool = ...
    """Whether DSA attention uses context parallelism across TP ranks."""
    o_groups: int = ...
    """Output projection group count (DeepSeek-V4)."""
    o_lora_rank: int = ...
    """Output projection LoRA rank (DeepSeek-V4)."""
    window_size: int = ...
    """Sliding window attention size (DeepSeek-V4)."""
    compress_rope_theta: float = ...
    """KV compressor RoPE base (DeepSeek-V4)."""
    original_seq_len: int = ...
    """YaRN original sequence length (DeepSeek-V4)."""
    rope_factor: float = ...
    """YaRN extension factor (DeepSeek-V4)."""
    beta_fast: int = ...
    """YaRN beta_fast (DeepSeek-V4)."""
    beta_slow: int = ...
    """YaRN beta_slow (DeepSeek-V4)."""
    hc_mult: int = ...
    """Multi-stage Hyper-Connections multiplier (DeepSeek-V4)."""
    hc_sinkhorn_iters: int = ...
    """MHC Sinkhorn iterations (DeepSeek-V4)."""
    hc_eps: float = ...
    """MHC Sinkhorn epsilon (DeepSeek-V4)."""
    swiglu_limit: float = ...
    """SwiGLU clamp limit; 0 disables (DeepSeek-V4)."""
    n_hash_layers: int = ...
    """Number of hash-routed MoE layers (DeepSeek-V4)."""
    compress_ratios: List[int] = ...
    """Per-layer KV compression ratios (DeepSeek-V4)."""
    v41_roles: List[V41LayerRole] = ...
    """Per-layer DeepSeek-V4.1 role descriptors. Empty (default) selects the V4
    code path (V4 byte-identical regression); a non-empty list drives the V4.1
    role-gated attention/indexer/compressor write paths (is_kv_source,
    is_index_source, candidate filter) and the per-engram-layer dispatch. The
    list length must match :data:`n_layers` when non-empty."""
    engram_layer_ids: List[int] = ...
    """Absolute layer ids of DeepSeek-V4.1 engram layers. Empty (default)
    disables the engram path and dispatches to :meth:`ForwardLayersMhc`; non-empty
    dispatches to :meth:`ForwardLayersMhcEngram`, which threads the per-request
    rows/mask (set via :meth:`Runtime.set_engram_inputs`) through the engram
    gate on each listed layer."""
    aux_layer_ids: List[int] = ...
    """EAGLE3 aux capture layer ids (0-indexed global). Set before :meth:`Model.init`
    (the native model copies ``ModelConfig`` at init, so post-init updates don't propagate).
    Empty disables aux capture. MaybeCaptureAuxHidden reads these live at forward time.

    Semantics (aligned with vLLM ``aux_hidden_state_layers``): a layer id ``k`` captures
    the raw (un-normalized) residual stream entering layer ``k`` — i.e. the input to layer
    ``k`` = the output of layer ``k-1`` — *before* layer ``k``'s attention/FFN executes.
    ``k == n_layers`` captures the final residual (before the last RMSNorm), matching vLLM's
    ``end_layer``. The Eagle3 draft applies its own RMSNorm in ``combine_hidden_states``,
    so aux states must be raw; capturing normalized values would double-norm."""

class AttnMeta:
    """Attention metadata for the native runtime forward path.

    This path reuses host block-table lists while taking `positions` directly
    from the provided tensor for attention position indexing.

    Attributes:
        lens (List[int]): Per-sample query lengths.
        cached_lens (List[int]): Per-sample cached lengths.
        block_tables_cpu (List[List[int]]): Per-sample block tables on host.
        positions (torch.Tensor): Position tensor for version-1 attention metadata,
            shape ``[batched_tokens]`` or ``[num_dims, batched_tokens]`` (mrope) int64
            device; the token (last) dim may exceed ``batched_tokens``, and 2D tensors
            may carry a dim-0 row pitch (non-contiguous).
    """

    lens: List[int] = ...
    """Per-sample query lengths."""
    cached_lens: List[int] = ...
    """Per-sample cached lengths."""
    block_tables_cpu: List[List[int]] = ...
    """Per-sample block tables on host."""
    positions: torch.Tensor = ...
    """Position tensor for version-1 attention metadata, shape ``[batched_tokens]`` or
    ``[num_dims, batched_tokens]`` (mrope) int64 device; the token (last) dim may exceed
    ``batched_tokens``, and 2D tensors may carry a dim-0 row pitch (non-contiguous)."""

class AttnMetaV2:
    """Device-tensor attention metadata for the V2 forward path.

    Unlike :class:`AttnMeta` (V1), this variant carries ``lens``,
    ``cached_lens``, ``query_start_loc``, ``slot_mapping`` and
    ``block_tables`` as pre-built device tensors. The C++ side skips host
    computation and H2D copies, only shape-checking and aliasing these tensors
    (zero-copy). Block tables are persistent buffers of width
    ``ceil(max_seq_len / block_size)``; entries beyond this step's lens are
    stale. The host ``lens_cpu``/``cached_lens_cpu`` lists are still required
    for C++-side tile-size selection (``GetTileSizeOfCachedKV``).

    Attributes:
        lens (torch.Tensor): Per-sample query lengths, shape ``[batch]`` int32 device.
        cached_lens (torch.Tensor): Per-sample cached lengths, shape ``[batch]`` int32 device.
        positions (torch.Tensor): Position tensor, shape ``[batched_tokens]`` or
            ``[num_dims, batched_tokens]`` (mrope) int64; the token (last) dim may
            exceed ``batched_tokens``, and 2D tensors may carry a dim-0 row pitch.
        lens_cpu (List[int]): Per-sample query lengths (host, for tile-size selection).
        cached_lens_cpu (List[int]): Per-sample cached lengths (host, for tile-size selection).
        query_start_loc (torch.Tensor): Prefix-sum of lens, shape ``[batch+1]`` int32.
        slot_mapping (Sequence[torch.Tensor]): Main-KV token slot table(s), each
            ``[batched_tokens]`` int32 device. Hybrid layouts use one table;
            per-cache layouts use one table per blockSizes entry.
        block_tables (Sequence[torch.Tensor]): Persistent
            ``[rows >= batch, ceil(max_seq_len / block_size)]`` int32 buffers; entries
            beyond this step's lens are never read. Hybrid family slots: ``[0]``=main
            KV, ``[1..]``=mamba state descriptors ``[batch, C]`` (``C==1``
            non-speculative live page; ``C>=5`` MTP: col 0 read page, cols
            ``1..C-4`` snapshot write pages, col ``C-3`` conv page, cols
            ``C-2/C-1`` conv readRow/writeRows — see
            hybrid_mtp_state_contract.md) plus an
            optional KDA tail ring; per-cache layouts: one table per blockSizes
            entry. For CXA, ``block_tables[2]`` (COMPRESS_KV) carries the
            compress_kv pool's own paged block table (read path); compressor
            positions/slot_mapping are runtime-derived, not host fields.
        block_tables_seq_mapping (None): Reserved sequence-to-row mapping for
            block tables; NOT supported yet, must stay ``None``.
    """

    lens: torch.Tensor = ...
    """Per-sample query lengths, shape ``[batch]`` int32 device."""
    cached_lens: torch.Tensor = ...
    """Per-sample cached lengths, shape ``[batch]`` int32 device."""
    positions: torch.Tensor = ...
    """Position tensor, shape ``[batched_tokens]`` or ``[num_dims, batched_tokens]``
    (mrope) int64; the token (last) dim may exceed ``batched_tokens``, and 2D tensors
    may carry a dim-0 row pitch."""
    lens_cpu: List[int] = ...
    """Per-sample query lengths (host, for tile-size selection)."""
    cached_lens_cpu: List[int] = ...
    """Per-sample cached lengths (host, for tile-size selection)."""
    query_start_loc: torch.Tensor = ...
    """Prefix-sum of lens, shape ``[batch+1]`` int32."""
    slot_mapping: Sequence[torch.Tensor] = ...
    """Main-KV token slot table(s), each ``[batched_tokens]`` int32 device; one table for
    hybrid layouts, one per blockSizes entry for per-cache layouts."""
    block_tables: Sequence[torch.Tensor] = ...
    """Persistent ``[rows >= batch, ceil(max_seq_len / block_size)]`` int32 buffers;
    entries beyond this step's lens are never read. Hybrid family slots: ``[0]``=main
    KV, ``[1..]``=mamba state descriptors ``[batch, C]`` (``C == 1`` live page;
    ``C >= 5`` MTP: col 0 read page, cols ``1..C-4`` snapshot write pages,
    col ``C-3`` conv page, cols ``C-2/C-1`` conv readRow/writeRows — see
    hybrid_mtp_state_contract.md) plus an optional KDA tail ring; per-cache
    layouts: one table per blockSizes entry."""
    block_tables_seq_mapping: None = ...
    """Reserved sequence-to-row mapping for block tables; NOT supported yet,
    must stay ``None``."""
    block_tables_per_layer: Sequence[Sequence[torch.Tensor]] = ...
    """CXA per-layer rows, each ``[5]`` planes. Rows are references — layers of
    one ratio>0 share a template row, while ratio==0 layers carry their own row
    (a layer with no metadata entry gets an all-empty row). Empty under V1 /
    non-CXA."""
    slot_mapping_per_layer: Sequence[Sequence[torch.Tensor]] = ...
    """CXA per-layer slot-mapping rows, parallel to ``block_tables_per_layer``.
    Each row's ``[2]`` (compress_kv) plane carries the per-block write slots of
    that row's ratio."""

class AttnType(Enum):
    """Attention type enum exported by the native extension."""

    AttnMHA = ...
    """Standard multi-head attention."""
    AttnMLA = ...
    """Multi-head latent attention."""
    AttnDSA = ...
    """Dual sparse attention."""
    AttnHybridGdn = ...
    """Hybrid GDN linear attention + full attention."""
    AttnHybridKda = ...
    """Hybrid KDA linear attention + sparse MLA."""
    AttnCxA = ...
    """C4A / C128A attention (DeepSeek-V4)."""

class ScoringFuncType(Enum):
    """MoE scoring function enum exported by the native extension."""

    ScoringFuncSoftmax = ...
    """Softmax-based expert routing."""
    ScoringFuncSigmoid = ...
    """Sigmoid-based expert routing."""
    ScoringFuncSqrtsoftplus = ...
    """Sqrtsoftplus-based expert routing (hash or topk)."""

AttnMHA: AttnType = ...
"""Alias for :attr:`AttnType.AttnMHA`."""
AttnHybridGdn: AttnType = ...
"""Alias for :attr:`AttnType.AttnHybridGdn`."""
AttnHybridKda: AttnType = ...
"""Alias for :attr:`AttnType.AttnHybridKda`."""
AttnMLA: AttnType = ...
"""Alias for :attr:`AttnType.AttnMLA`."""
AttnDSA: AttnType = ...
"""Alias for :attr:`AttnType.AttnDSA`."""
AttnCxA: AttnType = ...
"""Alias for :attr:`AttnType.AttnCxA`."""

ScoringFuncSoftmax: ScoringFuncType = ...
"""Alias for :attr:`ScoringFuncType.ScoringFuncSoftmax`."""
ScoringFuncSigmoid: ScoringFuncType = ...
"""Alias for :attr:`ScoringFuncType.ScoringFuncSigmoid`."""
ScoringFuncSqrtsoftplus: ScoringFuncType = ...
"""Alias for :attr:`ScoringFuncType.ScoringFuncSqrtsoftplus`."""

class Model:
    """Model weights and forward methods.

    Attributes:
        embed (torch.Tensor): Embedding table, shape ``[vocab_size/def_tp_size, hidden_size]``,
            model dtype (fp16/bf16).
        norm (torch.Tensor): Final RMSNorm weight, shape ``[hidden_size]``, model dtype.
        norm_bias (torch.Tensor): Final RMSNorm bias, shape ``[hidden_size]``, model dtype. Optional.
        head (torch.Tensor): LM head weight, shape ``[vocab_size/def_tp_size, hidden_size]``,
            model dtype.
        attn_norm (List[torch.Tensor]): Attention norm weights per layer, each
            ``[hidden_size]``, model dtype.
        attn_norm_bias (List[torch.Tensor]): Attention norm bias per layer, each
            ``[hidden_size]``, model dtype. Optional.
        attn_out (List[torch.Tensor]): Attention output projection weights per layer, each
            ``[hidden_size, n_local_heads*head_dim]`` (MHA) / ``[hidden_size,
            n_local_heads*v_head_dim]`` (MLA). Model dtype / int8 / int4. Empty for CxA.
        attn_out_input_scale (List[torch.Tensor]): Attn output static-quant input scale
            (reciprocal) per layer, each ``[in_features]``, bf16.
        attn_out_input_offset (List[torch.Tensor]): Attn output static-quant input offset
            per layer, each ``[in_features]``, bf16.
        attn_out_quant_bias (List[torch.Tensor]): Attn output quantization bias per layer,
            each ``[hidden_size]``, int32 (tp_rank 0 only).
        attn_out_deq_scale (List[torch.Tensor]): Attn output dequantization scale per layer,
            each ``[2*hidden_size, 1]``, fp32.
        mha_qkv (List[torch.Tensor]): MHA QKV weights per layer, each
            ``[(n_local_heads+2*n_local_kv_heads)*head_dim (+q_dim if gate), hidden_size]``,
            model dtype / int8 / int4.
        mha_qkv_bias (List[torch.Tensor]): MHA QKV bias per layer, each
            ``[qkv_dim (+q_dim if gate)]``, model dtype. Present only when ``qkv_bias`` is set.
        mha_qkv_input_scale (List[torch.Tensor]): MHA QKV static-quant input scale per layer,
            each ``[hidden_size]``, bf16.
        mha_qkv_input_offset (List[torch.Tensor]): MHA QKV static-quant input offset per
            layer, each ``[hidden_size]``, bf16.
        mha_qkv_quant_bias (List[torch.Tensor]): MHA QKV quantization bias per layer, each
            ``[qkv_dim(+gate)]``, int32.
        mha_qkv_deq_scale (List[torch.Tensor]): MHA QKV dequantization scale per layer, each
            ``[2*qkv_dim(+gate), 1]``, fp32.
        mha_q_norm (List[torch.Tensor]): MHA Q norm weights per layer, each ``[head_dim]``
            (qk_norm) or ``[head_dim*n_local_heads]`` (qk_norm_full), model dtype.
        mha_q_norm_bias (List[torch.Tensor]): MHA Q norm bias per layer, same shape as
            :attr:`mha_q_norm`, model dtype. Optional.
        mha_k_norm (List[torch.Tensor]): MHA K norm weights per layer, each ``[head_dim]``
            (qk_norm) or ``[head_dim*n_local_kv_heads]`` (qk_norm_full), model dtype.
        mha_k_norm_bias (List[torch.Tensor]): MHA K norm bias per layer, same shape as
            :attr:`mha_k_norm`, model dtype. Optional.
        mla_qkv_a (List[torch.Tensor]): MLA QA KVA weights per layer, each
            ``[q_lora_rank + kv_lora_rank + rope_head_dim, hidden_size]``, model dtype /
            int8 / int4.
        mla_qkv_a_input_scale (List[torch.Tensor]): MLA QA KVA quantization input scale per
            layer, each ``[hidden_size]``, bf16.
        mla_qkv_a_input_offset (List[torch.Tensor]): MLA QA KVA quantization input offset
            per layer, each ``[hidden_size]``, bf16.
        mla_qkv_a_quant_bias (List[torch.Tensor]): MLA QA KVA quantization bias per layer,
            each ``[q_lora_rank + kv_lora_rank + rope_head_dim]``, int32.
        mla_qkv_a_deq_scale (List[torch.Tensor]): MLA QA KVA dequantization scale per layer,
            each ``[2*(q_lora_rank + kv_lora_rank + rope_head_dim), 1]``, fp32.
        mla_q_b (List[torch.Tensor]): MLA QB weights per layer, each
            ``[n_local_heads*(nope_head_dim+rope_head_dim), q_lora_rank]`` (MLA/DSA) or
            ``[n_local_heads*head_dim, q_lora_rank]`` (CxA), model dtype / int8 / int4.
        mla_q_b_input_scale (List[torch.Tensor]): MLA QB quantization input scale per layer,
            each ``[q_lora_rank]``, bf16.
        mla_q_b_input_offset (List[torch.Tensor]): MLA QB quantization input offset per
            layer, each ``[q_lora_rank]``, bf16.
        mla_q_b_quant_bias (List[torch.Tensor]): MLA QB quantization bias per layer, each
            ``[out_dim]``, int32.
        mla_q_b_deq_scale (List[torch.Tensor]): MLA QB dequantization scale per layer, each
            ``[2*out_dim, 1]``, fp32.
        mla_q_norm (List[torch.Tensor]): MLA Q norm weights per layer, each
            ``[q_lora_rank]``, model dtype.
        mla_q_norm_bias (List[torch.Tensor]): MLA Q norm bias per layer, each
            ``[q_lora_rank]``, model dtype. Optional.
        mla_wuv (List[torch.Tensor]): MLA W_UV weights per layer, shape (n_local_heads, kv_lora_rank, v_head_dim).
        mla_wuk_t (List[torch.Tensor]): MLA W_UK^T weights per layer, shape
            (n_local_heads, qk_nope_head_dim, kv_lora_rank).
        mla_kv_norm (List[torch.Tensor]): MLA KV norm weights per layer, each
            ``[kv_lora_rank]`` (MLA/DSA) or ``[head_dim]`` (CxA), model dtype.
        mla_kv_norm_bias (List[torch.Tensor]): MLA KV norm bias per layer, same shape as
            :attr:`mla_kv_norm`, model dtype. Optional.
        index_q_b (List[torch.Tensor]): DSA index QB weights per layer, each
            ``[index_n_heads*index_head_dim, q_lora_rank]``, model dtype / int8 / int4
            (expected to run with ``def_tp_size == 1``; not enforced natively).
        index_q_b_input_scale (List[torch.Tensor]): DSA index QB quantization input scale
            per layer, each ``[q_lora_rank]``, bf16.
        index_q_b_input_offset (List[torch.Tensor]): DSA index QB quantization input offset
            per layer, each ``[q_lora_rank]``, bf16.
        index_q_b_quant_bias (List[torch.Tensor]): DSA index QB quantization bias per layer,
            each ``[index_n_heads*index_head_dim]``, int32.
        index_q_b_deq_scale (List[torch.Tensor]): DSA index QB dequantization scale per
            layer, each ``[2*index_n_heads*index_head_dim, 1]``, fp32.
        index_k_weights_proj (List[torch.Tensor]): DSA index K and weights projection
            combined per layer, each ``[index_head_dim + index_n_heads, hidden_size]``,
            model dtype.
        index_k_norm (List[torch.Tensor]): DSA index K norm weights per layer, each
            ``[index_head_dim]``, model dtype or fp32.
        index_k_norm_bias (List[torch.Tensor]): DSA index K norm bias per layer, each
            ``[index_head_dim]``, model dtype or fp32.
        linear_in_proj_qkv (List[torch.Tensor]): Linear attention QKV projection weights per
            layer, each ``[2*n_local_k*linear_key_head_dim + n_local_v*linear_value_head_dim,
            hidden_size]``, model dtype / int8 / int4.
        linear_in_proj_z (List[torch.Tensor]): Linear attention Z projection weights per
            layer, each ``[n_local_v*linear_value_head_dim, hidden_size]``, model dtype /
            int8 / int4.
        linear_in_proj_b (List[torch.Tensor]): Linear attention B projection weights per
            layer, each ``[n_local_v, hidden_size]``, model dtype / int8 / int4.
        linear_in_proj_a (List[torch.Tensor]): Linear attention A projection weights per
            layer, each ``[n_local_v, hidden_size]``, model dtype / int8 / int4.
        linear_conv1d (List[torch.Tensor]): Linear attention conv1d weights per layer, each
            ``[conv_dim, 1, linear_conv_kernel_dim]``, model dtype.
        linear_a_log (List[torch.Tensor]): Linear attention A_log parameters per layer, each
            ``[n_local_v]``, model dtype.
        linear_dt_bias (List[torch.Tensor]): Linear attention dt_bias parameters per layer,
            each ``[n_local_v]``, model dtype.
        linear_norm (List[torch.Tensor]): Linear attention gated RMSNorm weights per layer,
            each ``[linear_value_head_dim]``, model dtype.
        linear_out_proj (List[torch.Tensor]): Linear attention output projection weights per
            layer, each ``[hidden_size, n_local_v*linear_value_head_dim]``, model dtype /
            int8 / int4.
        mlp_norm (List[torch.Tensor]): MLP norm weights per layer, each ``[hidden_size]``,
            model dtype.
        mlp_norm_bias (List[torch.Tensor]): MLP norm bias per layer, each ``[hidden_size]``,
            model dtype. Optional.
        mlp_up_gate (List[torch.Tensor]): Dense up-gate weights per layer, each
            ``[2*local_intermediate_size, hidden_size]``, model dtype / int8 / int4.
        mlp_up_gate_input_scale (List[torch.Tensor]): Dense up-gate quantization input scale
            per layer, each ``[hidden_size]``, bf16.
        mlp_up_gate_input_offset (List[torch.Tensor]): Dense up-gate quantization input
            offset per layer, each ``[hidden_size]``, bf16.
        mlp_up_gate_quant_bias (List[torch.Tensor]): Dense up-gate quantization bias per
            layer, each ``[2*local_intermediate_size]``, int32.
        mlp_up_gate_deq_scale (List[torch.Tensor]): Dense up-gate dequantization scale per
            layer, each ``[2*2*local_intermediate_size, 1]``, fp32.
        mlp_down (List[torch.Tensor]): Dense down weights per layer, each
            ``[hidden_size, local_intermediate_size]``, model dtype / int8 / int4.
        mlp_down_input_scale (List[torch.Tensor]): Dense down quantization input scale per
            layer, each ``[local_intermediate_size]``, bf16.
        mlp_down_input_offset (List[torch.Tensor]): Dense down quantization input offset per
            layer, each ``[local_intermediate_size]``, bf16.
        mlp_down_quant_bias (List[torch.Tensor]): Dense down quantization bias per layer,
            each ``[hidden_size]``, int32.
        mlp_down_deq_scale (List[torch.Tensor]): Dense down dequantization scale per layer,
            each ``[2*hidden_size, 1]``, fp32.
        gate (List[torch.Tensor]): MoE gate weights per layer, each
            ``[n_routed_experts, hidden_size]``, fp32 or bf16.
        gate_bias (List[torch.Tensor]): MoE gate bias per layer, each
            ``[n_routed_experts]``, fp32. Optional on sqrtsoftplus scoring layers
            (required for sigmoid); not consumed by hash-mode layers.
        se_up_gate (List[torch.Tensor]): Shared-expert up-gate weights per layer, each
            ``[2*moe_intermediate_size, hidden_size]`` (or TP-sharded), model dtype / int8.
        se_up_gate_deq_scale (List[torch.Tensor]): Shared-expert up-gate scales per layer,
            each ``[2*2*moe_intermediate_size, 1]``, fp32 (or
            ``[2*2*moe_intermediate_size/moe_tp_size, 1]`` when the shared-expert up-gate
            weight is TP-sharded).
        se_down (List[torch.Tensor]): Shared-expert down weights per layer, each
            ``[hidden_size, moe_intermediate_size]`` (or TP-sharded), model dtype / int8.
        se_down_deq_scale (List[torch.Tensor]): Shared-expert down scales per layer, each
            ``[2*hidden_size, 1]``, fp32.
        se_gate (List[torch.Tensor]): Optional shared-expert sigmoid gate, shape [1, hidden] per MoE layer.
        re_up_gate (List[torch.Tensor]): Routed-expert up-gate weights, one per local expert,
            each ``[2*(moe_intermediate_size/moe_tp_size), hidden_size]``, model dtype /
            int8 / int4.
        re_up_gate_scale (List[torch.Tensor]): Routed-expert up-gate scales(deprecated).
        re_up_gate_deq_scale (List[torch.Tensor]): Routed-expert up-gate scales, one per
            local expert, each ``[2*2*(moe_intermediate_size/moe_tp_size), 1]``, fp32.
        re_down (List[torch.Tensor]): Routed-expert down weights, one per local expert, each
            ``[hidden_size, moe_intermediate_size/moe_tp_size]``, model dtype / int8 / int4.
        re_down_scale (List[torch.Tensor]): Routed-expert down scales(deprecated).
        re_down_deq_scale (List[torch.Tensor]): Routed-expert down scales, one per local
            expert, each ``[2*hidden_size, 1]``, fp32.
        attn_sink (List[torch.Tensor]): Per-head attention sink (DeepSeek-V4), each
            ``[n_local_heads]``, fp32.
        attn_wq_a (List[torch.Tensor]): Per-layer attention wq_a (DeepSeek-V4), each
            ``[q_lora_rank, hidden_size]``, model dtype / int8 / int4.
        attn_wq_a_input_scale (List[torch.Tensor]): Attn wq_a quantization input scale per
            layer, each ``[hidden_size]``, bf16.
        attn_wq_a_input_offset (List[torch.Tensor]): Attn wq_a quantization input offset per
            layer, each ``[hidden_size]``, bf16.
        attn_wq_a_quant_bias (List[torch.Tensor]): Attn wq_a quantization bias per layer,
            each ``[q_lora_rank]``, int32.
        attn_wq_a_deq_scale (List[torch.Tensor]): Attn wq_a dequantization scale per layer,
            each ``[2*q_lora_rank, 1]``, fp32.
        attn_wo_a (List[torch.Tensor]): Per-layer output projection wo_a (DeepSeek-V4), each
            ``[n_local_groups*o_lora_rank, n_local_heads*head_dim/n_local_groups]``, model dtype.
        attn_wo_b (List[torch.Tensor]): Per-layer output projection wo_b (DeepSeek-V4), each
            ``[hidden_size, n_local_groups*o_lora_rank]``, model dtype.
        attn_wkv (List[torch.Tensor]): Per-layer attention wkv (DeepSeek-V4), each
            ``[head_dim, hidden_size]``, model dtype / int8 / int4.
        attn_wkv_input_scale (List[torch.Tensor]): Attn wkv quantization input scale per
            layer, each ``[hidden_size]``, bf16.
        attn_wkv_input_offset (List[torch.Tensor]): Attn wkv quantization input offset per
            layer, each ``[hidden_size]``, bf16.
        attn_wkv_quant_bias (List[torch.Tensor]): Attn wkv quantization bias per layer, each
            ``[head_dim]``, int32.
        attn_wkv_deq_scale (List[torch.Tensor]): Attn wkv dequantization scale per layer,
            each ``[2*head_dim, 1]``, fp32.
        comp_ape (List[torch.Tensor]): Compressor ape per layer (DeepSeek-V4), each
            ``[compress_ratios[layer], coff*head_dim]``, fp32.
        comp_w_kv (List[torch.Tensor]): Compressor wkv per layer (DeepSeek-V4, fp32), each
            ``[coff*head_dim, hidden_size]``.
        comp_w_gate (List[torch.Tensor]): Compressor wgate per layer (DeepSeek-V4, fp32),
            each ``[coff*head_dim, hidden_size]``.
        comp_norm (List[torch.Tensor]): Compressor RMSNorm weight per layer (DeepSeek-V4),
            each ``[head_dim]``, fp32.
        idx_wq_b (List[torch.Tensor]): Indexer wq_b per layer (DeepSeek-V4), each
            ``[index_n_heads*index_head_dim/def_tp_size, q_lora_rank]`` (ColumnParallel,
            output dim sharded), model dtype / int8 / int4.
        idx_wq_b_input_scale (List[torch.Tensor]): Indexer wq_b quantization input scale per
            layer, each ``[q_lora_rank]``, bf16.
        idx_wq_b_input_offset (List[torch.Tensor]): Indexer wq_b quantization input offset
            per layer, each ``[q_lora_rank]``, bf16.
        idx_wq_b_quant_bias (List[torch.Tensor]): Indexer wq_b quantization bias per layer,
            each ``[index_n_heads*index_head_dim]``, int32.
        idx_wq_b_deq_scale (List[torch.Tensor]): Indexer wq_b dequantization scale per
            layer, each ``[2*index_n_heads*index_head_dim, 1]``, fp32.
        idx_weights_proj (List[torch.Tensor]): Indexer weights_proj per layer (DeepSeek-V4),
            each ``[index_n_heads/def_tp_size, hidden_size]`` (ColumnParallel, output dim
            sharded), model dtype.
        idx_comp_ape (List[torch.Tensor]): Indexer compressor ape per layer (DeepSeek-V4),
            each ``[4, 2*index_head_dim]``, fp32.
        idx_comp_w_kv (List[torch.Tensor]): Indexer compressor wkv per layer (fp32), each
            ``[2*index_head_dim, hidden_size]``.
        idx_comp_w_gate (List[torch.Tensor]): Indexer compressor wgate per layer (fp32),
            each ``[2*index_head_dim, hidden_size]``.
        idx_comp_norm (List[torch.Tensor]): Indexer compressor norm per layer (DeepSeek-V4),
            each ``[index_head_dim]``, fp32.
        hc_attn_fn (List[torch.Tensor]): MHC attn fn per layer (DeepSeek-V4), each
            ``[(2+hc_mult)*hc_mult, hc_mult*hidden_size]``, fp32.
        hc_ffn_fn (List[torch.Tensor]): MHC ffn fn per layer (DeepSeek-V4), each
            ``[(2+hc_mult)*hc_mult, hc_mult*hidden_size]``, fp32.
        hc_attn_base (List[torch.Tensor]): MHC attn base per layer (DeepSeek-V4), each
            ``[(2+hc_mult)*hc_mult]``, fp32.
        hc_ffn_base (List[torch.Tensor]): MHC ffn base per layer (DeepSeek-V4), each
            ``[(2+hc_mult)*hc_mult]``, fp32.
        hc_attn_scale (List[torch.Tensor]): MHC attn scale per layer (DeepSeek-V4), each
            ``[3]``, fp32.
        hc_ffn_scale (List[torch.Tensor]): MHC ffn scale per layer (DeepSeek-V4), each
            ``[3]``, fp32.
        hc_head_fn (torch.Tensor): MHC head fn (Transformer-level, DeepSeek-V4), shape
            ``[hc_mult, hc_mult*hidden_size]``, fp32.
        hc_head_base (torch.Tensor): MHC head base (Transformer-level, DeepSeek-V4), shape
            ``[hc_mult]``, fp32.
        hc_head_scale (torch.Tensor): MHC head scale (Transformer-level, DeepSeek-V4), shape
            ``[1]``, fp32.
    """

    embed: torch.Tensor = ...
    """Embedding table, shape ``[vocab_size/def_tp_size, hidden_size]``, model dtype (fp16/bf16)."""
    norm: torch.Tensor = ...
    """Final RMSNorm weight, shape ``[hidden_size]``, model dtype."""
    norm_bias: torch.Tensor = ...
    """Final RMSNorm bias, shape ``[hidden_size]``, model dtype. Optional (empty when absent)."""
    head: torch.Tensor = ...
    """LM head weight, shape ``[vocab_size/def_tp_size, hidden_size]``, model dtype."""
    attn_norm: List[torch.Tensor] = ...
    """Attention norm weights per layer, each shape ``[hidden_size]``, model dtype."""
    attn_norm_bias: List[torch.Tensor] = ...
    """Attention norm bias per layer, each shape ``[hidden_size]``, model dtype. Optional."""
    attn_out: List[torch.Tensor] = ...
    """Attention output projection weight per layer, shape ``[hidden_size, n_local_heads*head_dim]``
    (MHA) or ``[hidden_size, n_local_heads*v_head_dim]`` (MLA/DSA). Model dtype, int8 (quantized),
    or int32-packed int4. Empty for CxA (replaced by attn_wo_a/attn_wo_b). Row-parallel."""
    attn_out_input_scale: List[torch.Tensor] = ...
    """Attn output static-quant input scale (reciprocal) per layer, shape ``[in_features]``, bf16.
    Present only when the weight is int8 with static quant."""
    attn_out_input_offset: List[torch.Tensor] = ...
    """Attn output static-quant input offset per layer, shape ``[in_features]``, bf16. Static quant only."""
    attn_out_quant_bias: List[torch.Tensor] = ...
    """Attn output quantization bias per layer, shape ``[hidden_size]``, int32. Bound only on
    tp_rank 0 (row-parallel). Used by both static and dynamic quantization."""
    attn_out_deq_scale: List[torch.Tensor] = ...
    """Attn output weight dequant scale per layer, shape ``[2*hidden_size, 1]``, fp32. Required
    when the weight is int8."""
    mha_qkv: List[torch.Tensor] = ...
    """MHA fused QKV weight per layer, shape ``[(n_local_heads+2*n_local_kv_heads)*head_dim
    (+ n_local_heads*head_dim if attn_output_gate), hidden_size]`` with fused layout [Q|K|V]
    (or [Q|K|V|Gate]). Model dtype, int8, or int32-packed int4. MHA/hybrid full-attention layers."""
    mha_qkv_bias: List[torch.Tensor] = ...
    """MHA QKV bias per layer, shape ``[qkv_dim (+q_dim if gate)]``, model dtype. Present only
    when config ``qkv_bias`` is true."""
    mha_qkv_input_scale: List[torch.Tensor] = ...
    """MHA QKV static-quant input scale (reciprocal) per layer, shape ``[hidden_size]``, bf16.
    In hybrid models these lists also supply the linear_in_proj_* quant params."""
    mha_qkv_input_offset: List[torch.Tensor] = ...
    """MHA QKV static-quant input offset per layer, shape ``[hidden_size]``, bf16."""
    mha_qkv_quant_bias: List[torch.Tensor] = ...
    """MHA QKV quantization bias per layer, shape ``[qkv_dim(+gate)]``, int32."""
    mha_qkv_deq_scale: List[torch.Tensor] = ...
    """MHA QKV weight dequant scale per layer, shape ``[2*qkv_dim(+gate), 1]``, fp32. Required
    when the weight is int8."""
    mha_q_norm: List[torch.Tensor] = ...
    """MHA Q norm weight per layer, shape ``[head_dim]`` (qk_norm) or
    ``[head_dim*n_local_heads]`` (qk_norm_full), model dtype."""
    mha_q_norm_bias: List[torch.Tensor] = ...
    """MHA Q norm bias per layer, same shape as :attr:`mha_q_norm`, model dtype. Optional."""
    mha_k_norm: List[torch.Tensor] = ...
    """MHA K norm weight per layer, shape ``[head_dim]`` (qk_norm) or
    ``[head_dim*n_local_kv_heads]`` (qk_norm_full), model dtype."""
    mha_k_norm_bias: List[torch.Tensor] = ...
    """MHA K norm bias per layer, same shape as :attr:`mha_k_norm`, model dtype. Optional."""
    mla_qkv_a: List[torch.Tensor] = ...
    """MLA fused Q-A / KV-A weight per layer, shape
    ``[q_lora_rank + kv_lora_rank + rope_head_dim, hidden_size]``, model dtype / int8 /
    int32-packed int4. Not sharded."""
    mla_qkv_a_input_scale: List[torch.Tensor] = ...
    """MLA QKVA static-quant input scale (reciprocal) per layer, shape ``[hidden_size]``, bf16."""
    mla_qkv_a_input_offset: List[torch.Tensor] = ...
    """MLA QKVA static-quant input offset per layer, shape ``[hidden_size]``, bf16."""
    mla_qkv_a_quant_bias: List[torch.Tensor] = ...
    """MLA QKVA quantization bias per layer, shape
    ``[q_lora_rank + kv_lora_rank + rope_head_dim]``, int32."""
    mla_qkv_a_deq_scale: List[torch.Tensor] = ...
    """MLA QKVA weight dequant scale per layer, shape
    ``[2*(q_lora_rank + kv_lora_rank + rope_head_dim), 1]``, fp32."""
    mla_q_b: List[torch.Tensor] = ...
    """MLA Q-B weight per layer, shape ``[n_local_heads*(nope_head_dim+rope_head_dim),
    q_lora_rank]`` (MLA/DSA) or ``[n_local_heads*head_dim, q_lora_rank]`` (CxA reuses the
    field as wq_b). Model dtype / int8 / int32-packed int4. Column-parallel."""
    mla_q_b_input_scale: List[torch.Tensor] = ...
    """MLA QB static-quant input scale (reciprocal) per layer, shape ``[q_lora_rank]``, bf16."""
    mla_q_b_input_offset: List[torch.Tensor] = ...
    """MLA QB static-quant input offset per layer, shape ``[q_lora_rank]``, bf16."""
    mla_q_b_quant_bias: List[torch.Tensor] = ...
    """MLA QB quantization bias per layer, shape ``[out_dim]``, int32."""
    mla_q_b_deq_scale: List[torch.Tensor] = ...
    """MLA QB weight dequant scale per layer, shape ``[2*out_dim, 1]``, fp32."""
    mla_q_norm: List[torch.Tensor] = ...
    """MLA Q norm weight per layer, shape ``[q_lora_rank]``, model dtype."""
    mla_q_norm_bias: List[torch.Tensor] = ...
    """MLA Q norm bias per layer, shape ``[q_lora_rank]``, model dtype. Optional."""
    mla_wuv: List[torch.Tensor] = ...
    """MLA W_UV weight per layer, shape (n_local_heads, kv_lora_rank, v_head_dim), model dtype."""
    mla_wuk_t: List[torch.Tensor] = ...
    """MLA W_UK^T weight per layer, shape (n_local_heads, qk_nope_head_dim, kv_lora_rank), model dtype."""
    mla_kv_norm: List[torch.Tensor] = ...
    """MLA KV norm weight per layer, shape ``[kv_lora_rank]`` (MLA/DSA) or ``[head_dim]`` (CxA),
    model dtype."""
    mla_kv_norm_bias: List[torch.Tensor] = ...
    """MLA KV norm bias per layer, same shape as :attr:`mla_kv_norm`, model dtype. Optional."""
    index_q_b: List[torch.Tensor] = ...
    """DSA index QB weight per layer, shape ``[index_n_heads*index_head_dim, q_lora_rank]``,
    model dtype / int8 / int32-packed int4. Bound only on full-indexer layers (expected to
    run with ``def_tp_size == 1``; not enforced natively); empty on shared-indexer layers."""
    index_q_b_input_scale: List[torch.Tensor] = ...
    """DSA index QB static-quant input scale (reciprocal) per layer, shape ``[q_lora_rank]``, bf16."""
    index_q_b_input_offset: List[torch.Tensor] = ...
    """DSA index QB static-quant input offset per layer, shape ``[q_lora_rank]``, bf16."""
    index_q_b_quant_bias: List[torch.Tensor] = ...
    """DSA index QB quantization bias per layer, shape ``[index_n_heads*index_head_dim]``, int32."""
    index_q_b_deq_scale: List[torch.Tensor] = ...
    """DSA index QB weight dequant scale per layer, shape ``[2*index_n_heads*index_head_dim, 1]``, fp32."""
    index_k_weights_proj: List[torch.Tensor] = ...
    """DSA index K/weights projection weight per layer, shape
    ``[index_head_dim + index_n_heads, hidden_size]``, model dtype."""
    index_k_norm: List[torch.Tensor] = ...
    """DSA index K LayerNorm weight per layer, shape ``[index_head_dim]``, model dtype or fp32."""
    index_k_norm_bias: List[torch.Tensor] = ...
    """DSA index K LayerNorm bias per layer, shape ``[index_head_dim]``, model dtype or fp32."""
    linear_in_proj_qkv: List[torch.Tensor] = ...
    """Linear attention QKV projection weight per layer, shape
    ``[2*n_local_k*linear_key_head_dim + n_local_v*linear_value_head_dim, hidden_size]``,
    model dtype / int8 / int32-packed int4 (quant params via :attr:`mha_qkv_*`)."""
    linear_in_proj_z: List[torch.Tensor] = ...
    """Linear attention Z projection weight per layer, shape
    ``[n_local_v*linear_value_head_dim, hidden_size]``, model dtype / int8 / int4."""
    linear_in_proj_b: List[torch.Tensor] = ...
    """Linear attention B projection weight per layer, shape ``[n_local_v, hidden_size]``,
    model dtype / int8 / int4."""
    linear_in_proj_a: List[torch.Tensor] = ...
    """Linear attention A projection weight per layer, shape ``[n_local_v, hidden_size]``,
    model dtype / int8 / int4."""
    linear_conv1d: List[torch.Tensor] = ...
    """Linear attention causal conv1d kernel per layer, shape
    ``[conv_dim, 1, linear_conv_kernel_dim]`` where
    ``conv_dim = 2*n_local_k*linear_key_head_dim + n_local_v*linear_value_head_dim``,
    model dtype (fp32/fp16/bf16). kernel_dim <= 16."""
    linear_a_log: List[torch.Tensor] = ...
    """Linear attention A_log parameter per layer, shape ``[n_local_v]``, model dtype."""
    linear_dt_bias: List[torch.Tensor] = ...
    """Linear attention dt_bias parameter per layer, shape ``[n_local_v]``, model dtype."""
    linear_norm: List[torch.Tensor] = ...
    """Linear attention gated RMSNorm weight per layer, shape ``[linear_value_head_dim]``
    (replicated per v-head), model dtype."""
    linear_out_proj: List[torch.Tensor] = ...
    """Linear attention output projection weight per layer, shape
    ``[hidden_size, n_local_v*linear_value_head_dim]``, model dtype / int8 / int4 (quant
    params via :attr:`attn_out_*`). Row-parallel."""
    linear_in_proj_q: List[torch.Tensor] = ...
    """KDA linear-attention Q projection weight per layer (GLM-5.3-Flash; column-parallel).
    MLA layers carry an empty placeholder."""
    linear_in_proj_k: List[torch.Tensor] = ...
    """KDA linear-attention K projection weight per layer (GLM-5.3-Flash; column-parallel)."""
    linear_in_proj_v: List[torch.Tensor] = ...
    """KDA linear-attention V projection weight per layer (GLM-5.3-Flash; column-parallel)."""
    linear_in_proj_f_a: List[torch.Tensor] = ...
    """KDA f_a projection weight per layer (GLM-5.3-Flash; replicated, full head_dim)."""
    linear_f_b_proj: List[torch.Tensor] = ...
    """KDA f_b projection weight per layer (GLM-5.3-Flash; consumes full f_a output)."""
    linear_in_proj_g_a: List[torch.Tensor] = ...
    """KDA g_a projection weight per layer (GLM-5.3-Flash; replicated, full head_dim)."""
    linear_g_b_proj: List[torch.Tensor] = ...
    """KDA g_b projection weight per layer (GLM-5.3-Flash; consumes full g_a output)."""
    linear_q_conv1d: List[torch.Tensor] = ...
    """KDA per-stream causal conv1d weight for Q, shape ``[full_proj_size, 1, kernel]``
    pre-sliced to the local head shard by the caller (GLM-5.3-Flash)."""
    linear_k_conv1d: List[torch.Tensor] = ...
    """KDA per-stream causal conv1d weight for K (GLM-5.3-Flash)."""
    linear_v_conv1d: List[torch.Tensor] = ...
    """KDA per-stream causal conv1d weight for V (GLM-5.3-Flash)."""
    index_wk: List[torch.Tensor] = ...
    """KDA indexer Wk projection weight per layer (GLM-5.3-Flash)."""
    index_weights_proj: List[torch.Tensor] = ...
    """KDA indexer weights-projection weight per layer (GLM-5.3-Flash)."""
    index_kpool_gate: List[torch.Tensor] = ...
    """KDA indexer kpool gate weight per layer (GLM-5.3-Flash)."""
    index_kpool_ape: List[torch.Tensor] = ...
    """KDA indexer kpool absolute position embedding per layer (GLM-5.3-Flash)."""
    mlp_norm: List[torch.Tensor] = ...
    """MLP norm weights per layer, each shape ``[hidden_size]``, model dtype."""
    mlp_norm_bias: List[torch.Tensor] = ...
    """MLP norm bias per layer, each shape ``[hidden_size]``, model dtype. Optional."""
    mlp_up_gate: List[torch.Tensor] = ...
    """Dense up-gate weight per layer, shape ``[2*local_intermediate_size, hidden_size]``,
    model dtype / int8 / int32-packed int4. Dense layers only."""
    mlp_up_gate_input_scale: List[torch.Tensor] = ...
    """Dense up-gate static-quant input scale (reciprocal) per layer, shape ``[hidden_size]``, bf16."""
    mlp_up_gate_input_offset: List[torch.Tensor] = ...
    """Dense up-gate static-quant input offset per layer, shape ``[hidden_size]``, bf16."""
    mlp_up_gate_quant_bias: List[torch.Tensor] = ...
    """Dense up-gate quantization bias per layer, shape ``[2*local_intermediate_size]``, int32."""
    mlp_up_gate_deq_scale: List[torch.Tensor] = ...
    """Dense up-gate weight dequant scale per layer, shape ``[2*2*local_intermediate_size, 1]``, fp32."""
    mlp_down: List[torch.Tensor] = ...
    """Dense down weight per layer, shape ``[hidden_size, local_intermediate_size]``, model
    dtype / int8 / int32-packed int4. Row-parallel."""
    mlp_down_input_scale: List[torch.Tensor] = ...
    """Dense down static-quant input scale (reciprocal) per layer, shape
    ``[local_intermediate_size]``, bf16."""
    mlp_down_input_offset: List[torch.Tensor] = ...
    """Dense down static-quant input offset per layer, shape
    ``[local_intermediate_size]``, bf16."""
    mlp_down_quant_bias: List[torch.Tensor] = ...
    """Dense down quantization bias per layer, shape ``[hidden_size]``, int32 (tp_rank 0 only)."""
    mlp_down_deq_scale: List[torch.Tensor] = ...
    """Dense down weight dequant scale per layer, shape ``[2*hidden_size, 1]``, fp32."""
    gate: List[torch.Tensor] = ...
    """MoE gate weight per MoE layer, shape ``[n_routed_experts, hidden_size]``, fp32 or bf16."""
    gate_bias: List[torch.Tensor] = ...
    """MoE gate bias per MoE layer, shape ``[n_routed_experts]``, fp32. Required for sigmoid
    scoring; unused for softmax; optional on sqrtsoftplus hash layers."""
    tid2eid: List[torch.Tensor] = ...
    """MoE hash layers: token-id->expert lookup table ``[vocab_size, n_act_experts]`` int32 per layer."""
    se_up_gate: List[torch.Tensor] = ...
    """Shared-expert up-gate weight per MoE layer, shape ``[2*moe_intermediate_size, hidden_size]``
    (replicated) or ``[2*moe_intermediate_size/tp, hidden_size]`` (TP-sharded; auto-detected).
    Model dtype or int8."""
    se_up_gate_deq_scale: List[torch.Tensor] = ...
    """Shared-expert up-gate weight dequant scale per MoE layer, shape
    ``[2*2*moe_intermediate_size, 1]``, fp32. Empty when unquantized."""
    se_down: List[torch.Tensor] = ...
    """Shared-expert down weight per MoE layer, shape ``[hidden_size, moe_intermediate_size]``
    (replicated) or ``[hidden_size, moe_intermediate_size/tp]`` (sharded). Model dtype or int8."""
    se_down_deq_scale: List[torch.Tensor] = ...
    """Shared-expert down weight dequant scale per MoE layer, shape ``[2*hidden_size, 1]``, fp32."""
    se_gate: List[torch.Tensor] = ...
    """Optional shared-expert sigmoid gate weight per MoE layer, shape [1, hidden]."""
    re_up_gate: List[torch.Tensor] = ...
    """Routed-expert up-gate weights, one per local expert, each shape
    ``[2*(moe_intermediate_size/moe_tp_size), hidden_size]``. Model dtype, int8, or
    int32-packed int4 (MSD W4A8). Flat list ordered layer-major then local expert."""
    re_up_gate_scale: List[torch.Tensor] = ...
    """Routed-expert up-gate scales.(deprecated)"""
    re_up_gate_deq_scale: List[torch.Tensor] = ...
    """Routed-expert up-gate weight dequant scales, one per local expert, each shape
    ``[2*2*(moe_intermediate_size/moe_tp_size), 1]``, fp32."""
    re_down: List[torch.Tensor] = ...
    """Routed-expert down weights, one per local expert, each shape
    ``[hidden_size, moe_intermediate_size/moe_tp_size]``. Model dtype, int8, or int32-packed
    int4. Same flat ordering as :attr:`re_up_gate`."""
    re_down_scale: List[torch.Tensor] = ...
    """Routed-expert down scales.(deprecated)"""
    re_down_deq_scale: List[torch.Tensor] = ...
    """Routed-expert down weight dequant scales, one per local expert, each shape
    ``[2*hidden_size, 1]``, fp32."""
    re_up_gate_scale_bias: List[torch.Tensor] = ...
    """MSD W4A8 routed-expert up-gate per-channel scale_bias, one per local expert,
    same flat layer-major ordering as :attr:`re_up_gate`. Each
    ``[2*(moe_intermediate_size/moe_tp_size), 1]`` fp32
    (``= 8 × Σ_k W_int4[k] × deq_scale[k]``). Bound only when the up-gate weight is
    INT4-packed (W4A8); auto-detected from weight dtype + non-null scale_bias. Empty
    for non-W4A8 layers; presence drives the MSD merge_dequant path."""
    re_down_scale_bias: List[torch.Tensor] = ...
    """MSD W4A8 routed-expert down per-channel scale_bias, one per local expert,
    same flat ordering as :attr:`re_down`. Each ``[hidden_size, 1]`` fp32. Bound only
    when the down weight is INT4-packed (W4A8); auto-detected from weight dtype +
    non-null scale_bias. Empty for non-W4A8 layers."""
    expert_replica_routing_table: List[torch.Tensor] = ...
    """EPLB per-MoE-layer logical→physical expert routing table (the upstream
    ``expert_replica_routing_table``), shape ``[num_rows, n_routed_experts]``, int32, one entry
    per MoE layer (MoE-layer-major, aligned with :attr:`moe_gate`). The gate scatters token row
    ``t`` through ``table[t % num_rows]`` (per-row replica rotation baked in upstream), so a
    duplicated expert's traffic alternates between its replicas. Zero-captured: upstream
    refreshes it in place after each rearrangement, so captured graphs stay live. Empty/undefined
    for non-EPLB layers — remap is active iff the table is bound, *not* iff
    ``num_redundant_experts > 0`` (upstream EPLB permutes experts across ranks even with zero
    redundancy)."""
    expert_load: List[torch.Tensor] = ...
    """EPLB per-MoE-layer expert-load accumulation view (the upstream ``expert_load_view``),
    shape ``[n_routed_experts + num_redundant_experts]``, int32. The fused MoE dispatch
    accumulates this rank's per-physical-expert token counts in place, gated by
    :attr:`record_expert_load`. Binds independently of the routing table."""
    record_expert_load: torch.Tensor = ...
    """EPLB shared should-record flag (the upstream ``should_record_tensor``), 1-element int32
    or int8 (the upstream bool scalar binds as a zero-copy int8 view). One byte is read on
    device every step, so captured graphs record exactly on the steps the EPLB controller
    enabled."""

    # DeepSeek-V4 (CxA)
    attn_sink: List[torch.Tensor] = ...
    """Per-head attention sink (DeepSeek-V4), shape ``[n_local_heads]``, fp32."""
    attn_wq_a: List[torch.Tensor] = ...
    """Per-layer attention wq_a (DeepSeek-V4), shape ``[q_lora_rank, hidden_size]``, model
    dtype / int8 / int4."""
    attn_wq_a_input_scale: List[torch.Tensor] = ...
    """Attn wq_a static-quant input scale (reciprocal) per layer, shape ``[hidden_size]``, bf16."""
    attn_wq_a_input_offset: List[torch.Tensor] = ...
    """Attn wq_a static-quant input offset per layer, shape ``[hidden_size]``, bf16."""
    attn_wq_a_quant_bias: List[torch.Tensor] = ...
    """Attn wq_a quantization bias per layer, shape ``[q_lora_rank]``, int32."""
    attn_wq_a_deq_scale: List[torch.Tensor] = ...
    """Attn wq_a weight dequant scale per layer, shape ``[2*q_lora_rank, 1]``, fp32."""
    attn_wo_a: List[torch.Tensor] = ...
    """Per-layer output projection wo_a (DeepSeek-V4), shape
    ``[n_local_groups*o_lora_rank, n_local_heads*head_dim/n_local_groups]`` where
    ``n_local_groups = o_groups/tp``, model dtype."""
    attn_wo_b: List[torch.Tensor] = ...
    """Per-layer output projection wo_b (DeepSeek-V4), shape
    ``[hidden_size, n_local_groups*o_lora_rank]``, model dtype."""
    attn_wkv: List[torch.Tensor] = ...
    """Per-layer attention wkv (DeepSeek-V4), shape ``[head_dim, hidden_size]``, model dtype /
    int8 / int4."""
    attn_wkv_input_scale: List[torch.Tensor] = ...
    """Attn wkv static-quant input scale (reciprocal) per layer, shape ``[hidden_size]``, bf16."""
    attn_wkv_input_offset: List[torch.Tensor] = ...
    """Attn wkv static-quant input offset per layer, shape ``[hidden_size]``, bf16."""
    attn_wkv_quant_bias: List[torch.Tensor] = ...
    """Attn wkv quantization bias per layer, shape ``[head_dim]``, int32."""
    attn_wkv_deq_scale: List[torch.Tensor] = ...
    """Attn wkv weight dequant scale per layer, shape ``[2*head_dim, 1]``, fp32."""
    comp_ape: List[torch.Tensor] = ...
    """Compressor ape per layer (DeepSeek-V4), shape ``[compress_ratios[layer],
    coff*head_dim]`` with ``coff = 2`` if the ratio is 4 else ``1``, fp32. Empty on
    ratio-0 layers."""
    comp_w_kv: List[torch.Tensor] = ...
    """Compressor wkv per layer (DeepSeek-V4, fp32), shape ``[coff*head_dim, hidden_size]``.
    Empty on ratio-0 layers."""
    comp_w_gate: List[torch.Tensor] = ...
    """Compressor wgate per layer (DeepSeek-V4, fp32), shape ``[coff*head_dim, hidden_size]``.
    Empty on ratio-0 layers."""
    comp_norm: List[torch.Tensor] = ...
    """Compressor RMSNorm weight per layer (DeepSeek-V4), shape ``[head_dim]``, fp32. Empty on
    ratio-0 layers."""
    # Indexer.wq_b is v4-specific (different shape from DSA's index_q_b).
    idx_wq_b: List[torch.Tensor] = ...
    """Indexer wq_b per layer (DeepSeek-V4), shape ``[index_n_heads*index_head_dim,
    q_lora_rank]``, model dtype / int8 / int4. Bound only on compress_ratios==4 layers."""
    idx_wq_b_input_scale: List[torch.Tensor] = ...
    """Indexer wq_b static-quant input scale (reciprocal) per layer, shape ``[q_lora_rank]``, bf16."""
    idx_wq_b_input_offset: List[torch.Tensor] = ...
    """Indexer wq_b static-quant input offset per layer, shape ``[q_lora_rank]``, bf16."""
    idx_wq_b_quant_bias: List[torch.Tensor] = ...
    """Indexer wq_b quantization bias per layer, shape ``[index_n_heads*index_head_dim]``, int32."""
    idx_wq_b_deq_scale: List[torch.Tensor] = ...
    """Indexer wq_b weight dequant scale per layer, shape
    ``[2*index_n_heads*index_head_dim, 1]``, fp32."""
    idx_weights_proj: List[torch.Tensor] = ...
    """Indexer weights_proj per layer (DeepSeek-V4), shape ``[index_n_heads, hidden_size]``,
    model dtype. Ratio-4 layers only."""
    idx_comp_ape: List[torch.Tensor] = ...
    """Indexer compressor ape per layer (DeepSeek-V4), shape ``[4, 2*index_head_dim]``, fp32.
    Ratio-4 layers only."""
    idx_comp_w_kv: List[torch.Tensor] = ...
    """Indexer compressor wkv per layer (fp32), shape ``[2*index_head_dim, hidden_size]``.
    Ratio-4 layers only."""
    idx_comp_w_gate: List[torch.Tensor] = ...
    """Indexer compressor wgate per layer (fp32), shape ``[2*index_head_dim, hidden_size]``.
    Ratio-4 layers only."""
    idx_comp_norm: List[torch.Tensor] = ...
    """Indexer compressor norm per layer (DeepSeek-V4), shape ``[index_head_dim]``, fp32.
    Ratio-4 layers only."""
    idx_w_k: List[torch.Tensor] = ...
    """Indexer wk per layer (DeepSeek-V4.1), shape ``[index_head_dim, head_dim]``,
    bf16. Bound only on ``is_kv_source`` layers (the shared latent
    -> index-K write path); empty list for V4 (allowEmpty)."""
    idx_k_norm: List[torch.Tensor] = ...
    """Indexer k_norm per layer (DeepSeek-V4.1), shape ``[index_head_dim]``, bf16.
    Bound only on ``is_kv_source`` layers; empty list for V4 (allowEmpty)."""
    engram_wkv: List[torch.Tensor] = ...
    """Engram wkv per engram-layer (DeepSeek-V4.1), shape
    ``[(hc_mult+1)*hidden_size, engram_n_heads*engram_head_dim]``, model dtype /
    int8. One entry per engram layer (indexed by :attr:`V41LayerRole.engram_slot`)."""
    engram_q_weight: List[torch.Tensor] = ...
    """Engram query weight per engram-layer (DeepSeek-V4.1), shape
    ``[hc_mult, hidden_size]``, model dtype. One entry per engram layer."""
    engram_k_weight: List[torch.Tensor] = ...
    """Engram key weight per engram-layer (DeepSeek-V4.1), shape
    ``[hc_mult, hidden_size]``, model dtype. One entry per engram layer."""
    engram_rotation: torch.Tensor = ...
    """Engram rotation block (DeepSeek-V4.1), shape ``[32, 32]`` fp32. A single
    QuaRot block applied block-diagonally across the engram head dim; identity /
    empty when the checkpoint is unrotated."""
    hc_attn_fn: List[torch.Tensor] = ...
    """MHC attn mix matrix per layer (DeepSeek-V4), shape
    ``[(2+hc_mult)*hc_mult, hc_mult*hidden_size]``, fp32."""
    hc_ffn_fn: List[torch.Tensor] = ...
    """MHC ffn mix matrix per layer (DeepSeek-V4), shape
    ``[(2+hc_mult)*hc_mult, hc_mult*hidden_size]``, fp32."""
    hc_attn_base: List[torch.Tensor] = ...
    """MHC attn bias per layer (DeepSeek-V4), shape ``[(2+hc_mult)*hc_mult]``, fp32."""
    hc_ffn_base: List[torch.Tensor] = ...
    """MHC ffn bias per layer (DeepSeek-V4), shape ``[(2+hc_mult)*hc_mult]``, fp32."""
    hc_attn_scale: List[torch.Tensor] = ...
    """MHC attn per-segment scale per layer (DeepSeek-V4), shape ``[3]`` (pre/post/comb), fp32."""
    hc_ffn_scale: List[torch.Tensor] = ...
    """MHC ffn per-segment scale per layer (DeepSeek-V4), shape ``[3]`` (pre/post/comb), fp32."""
    hc_head_fn: torch.Tensor = ...
    """MHC head mix matrix (Transformer-level, DeepSeek-V4), shape
    ``[hc_mult, hc_mult*hidden_size]``, fp32."""
    hc_head_base: torch.Tensor = ...
    """MHC head bias (Transformer-level, DeepSeek-V4), shape ``[hc_mult]``, fp32 (pre-bias only)."""
    hc_head_scale: torch.Tensor = ...
    """MHC head scale (Transformer-level, DeepSeek-V4), shape ``[1]``, fp32 (scale_pre only)."""

    def init(self, config: ModelConfig, rank: int = 0) -> None:
        """Initialize native model state from Python-provided weights.

        Args:
            config (ModelConfig): Native model configuration.
            rank (int): Model-parallel rank.

        Returns:
            None: Native model state is created in place.

        Raises:
            ValueError: On configuration or parameter count mismatch.
            RuntimeError: If native initialization fails.
        """

    @overload
    def forward(
        self,
        *,
        rt: Runtime,
        input: torch.Tensor,
        attn_meta: AttnMeta,
        kv_cache: Sequence[Sequence[torch.Tensor]],
        freqs_cis: torch.Tensor,
        output: torch.Tensor,
        aux_outputs: Sequence[torch.Tensor],
        curr_stream: int = 0,
    ) -> None:
        """Run forward pass with host/vLLM-compatible attention metadata (V1), with
        EAGLE3 aux hidden-state capture.

        ``freqs_cis`` is a single tensor shared across all layers. For per-layer
        freqs tensors or device-side attention metadata, use :meth:`forward_v2`.

        Captures each layer listed in ``aux_layer_ids`` (set on
        :attr:`ModelConfig.aux_layer_ids` before :meth:`init`) by an on-stream
        device-to-device memcpy of that layer's input raw (un-normalized) residual
        stream (viewed to ``rt.curr_tokens`` rows) — captured before the layer's
        attention/FFN executes — into the matching entry of ``aux_outputs``. The
        Eagle3 draft model's ``combine_hidden_states`` then fuses these aux states
        to drive proposal.

        Args:
            rt (Runtime): Native runtime handle.
            input (torch.Tensor): Input token ids, shape ``[num_tokens]``, int32/int64 device.
            attn_meta (AttnMeta): Host-side attention metadata.
            kv_cache (Sequence[Sequence[torch.Tensor]]): Per-layer KV cache, model dtype,
                paged layout (outer dim = block count):
                MHA ``[blocks, block_size, n_local_kv_heads, head_dim]`` (k, v);
                MLA/DSA k-nope ``[blocks, block_size, n_local_kv_heads, kv_lora_rank]`` +
                pe ``[blocks, block_size, n_local_kv_heads, rope_head_dim]`` (DSA adds
                indexer k ``[blocks, block_size, 1, index_head_dim]``);
                SFA-C8 replaces k-nope and pe with a packed cache (see :func:`mla_cache_c8`)
                and an empty tensor. LI-C8 independently appends the FP16 indexer scale;
                HYBRID linear layers hold conv state ``[pages, linear_conv_kernel_dim-1,
                conv_dim]`` + ssm state ``[pages, n_local_v, linear_value_head_dim,
                linear_key_head_dim]``; page zero is null and per-layer GDN metadata is required;
                CXA holds the 5-tuple (indexer_state, indexer_k, compress_kv, state, swa_kv).
            freqs_cis (torch.Tensor): Rotary frequency table shared by all layers, shape
                ``[max_position, rope_head_dim]``, model dtype (per row ``[cos | sin]``
                concatenated). Indexed by each token's ``position`` value, not by row order,
                so it must cover the full ``max_seq_len`` range.
            output (torch.Tensor): Output hidden-state buffer, shape
                ``[num_tokens, hidden_size]``, model dtype.
            aux_outputs (Sequence[torch.Tensor]): Aux hidden-state capture buffers, one per
                entry in ``aux_layer_ids``, each shape ``[max_tokens, hidden_size]`` model
                dtype; only the first ``num_tokens`` rows of each are written. Capture
                requires ``aux_layer_ids`` to be set on the config (before :meth:`init`);
                with it unset, capture is silently skipped. Omit ``aux_outputs`` for a
                regular forward without capture.
            curr_stream (int, default=0): Optional ACL stream pointer cast to integer.

        Returns:
            None: Output and ``aux_outputs`` are written in place.

        Raises:
            RuntimeError: On invalid shapes or cache mismatch.
        """

    @overload
    def forward(
        self,
        *,
        rt: Runtime,
        input: torch.Tensor,
        attn_meta: AttnMeta,
        kv_cache: Sequence[Sequence[torch.Tensor]],
        freqs_cis: torch.Tensor,
        output: torch.Tensor,
        curr_stream: int = 0,
    ) -> None:
        """Run forward pass with host/vLLM-compatible attention metadata (V1), without
        aux capture (no capture, no overhead).

        Same contract as the aux-capture overload of :meth:`forward`, minus the
        ``aux_outputs`` argument.
        """

    def forward_get_logits(
        self,
        *,
        rt: Runtime,
        input: torch.Tensor,
        indices: torch.Tensor,
        output: torch.Tensor,
        curr_stream: int = 0,
    ) -> None:
        """Run logits-only path.

        Args:
            rt (Runtime): Native runtime handle.
            input (torch.Tensor): Input hidden states, shape ``[num_tokens, hidden_size]``,
                model dtype.
            indices (torch.Tensor): Logits indices (last-row gather per sample), shape
                ``[batch]``, int32 device.
            output (torch.Tensor): Output logits tensor, shape
                ``[def_tp_size, num_tokens, vocab_size/def_tp_size]``, model dtype
                (all-gathered over TP along dim 0).
            curr_stream (int, default=0): Optional ACL stream pointer cast to integer.

        Returns:
            None: Output is written in place.

        Raises:
            RuntimeError: If the native logits path fails.
        """

    def forward_and_get_logits(
        self,
        *,
        rt: Runtime,
        input: torch.Tensor,
        attn_meta: AttnMeta,
        kv_cache: Sequence[Sequence[torch.Tensor]],
        freqs_cis: torch.Tensor,
        indices: torch.Tensor,
        output: torch.Tensor,
        curr_stream: int = 0,
    ) -> None:
        """Run forward pass and materialize logits (host metadata, V1).

        ``freqs_cis`` is a single tensor shared across all layers. For per-layer
        freqs tensors or device-side attention metadata, use
        :meth:`forward_and_get_logits_v2`.

        Args:
            rt (Runtime): Native runtime handle.
            input (torch.Tensor): Input token ids, shape ``[num_tokens]``, int32/int64 device.
            attn_meta (AttnMeta): Host-side attention metadata.
            kv_cache (Sequence[Sequence[torch.Tensor]]): Per-layer KV cache (see :meth:`forward`).
            freqs_cis (torch.Tensor): Rotary frequency table shared by all layers, shape
                ``[max_position, rope_head_dim]``, model dtype (per row ``[cos | sin]``
                concatenated, indexed by token position value).
            indices (torch.Tensor): Logits indices, shape ``[batch]``, int32 device.
            output (torch.Tensor): Output logits buffer, shape
                ``[def_tp_size, max_tokens_dp, vocab_size/def_tp_size]``, model dtype.
            curr_stream (int, default=0): Optional ACL stream pointer cast to integer.

        Returns:
            None: Output is written in place.

        Raises:
            RuntimeError: On invalid KV-cache layout or other native execution failures.
        """

    @overload
    def forward_with_inputs_embeds(
        self,
        *,
        rt: Runtime,
        input: torch.Tensor,
        attn_meta: AttnMeta,
        kv_cache: Sequence[Sequence[torch.Tensor]],
        freqs_cis: torch.Tensor,
        output: torch.Tensor,
        aux_outputs: Sequence[torch.Tensor],
        curr_stream: int = 0,
        deepstack_input: Sequence[torch.Tensor] = ...,
        input_ids: Optional[torch.Tensor] = None,
    ) -> None:
        """Run forward pass with deepstack input embeddings (host metadata), with
        EAGLE3 aux hidden-state capture.

        Behaves like the EAGLE3 aux path of :meth:`forward`: each layer listed in
        ``aux_layer_ids`` (set on :attr:`ModelConfig.aux_layer_ids` before
        :meth:`init`) has its input raw (un-normalized) residual stream — captured
        before the layer executes — captured into the matching entry of
        ``aux_outputs``.

        Args:
            rt (Runtime): Native runtime handle.
            input (torch.Tensor): Input embeddings, shape ``[num_tokens, hidden_size]``,
                model dtype (no embedding lookup).
            attn_meta (AttnMeta): Host-side attention metadata.
            kv_cache (Sequence[Sequence[torch.Tensor]]): Per-layer KV cache (see :meth:`forward`).
            freqs_cis (torch.Tensor): Rotary frequency table, shape
                ``[max_position, rope_head_dim]``, model dtype (per row ``[cos | sin]``
                concatenated, indexed by token position value).
            output (torch.Tensor): Output hidden-state buffer, shape
                ``[num_tokens, hidden_size]``, model dtype.
            aux_outputs (Sequence[torch.Tensor]): Aux hidden-state capture buffers, one per
                entry in ``aux_layer_ids`` (see :meth:`forward`). Passing
                ``aux_outputs=None`` is rejected by the binding; use the overload
                without it for a regular forward.
            curr_stream (int, default=0): Optional ACL stream pointer cast to integer.
            deepstack_input (Sequence[torch.Tensor], default empty): Extra deepstack embeddings,
                each shape ``[num_tokens, hidden_size]``, model dtype; length must equal
                ``deepstack_num_level``.
            input_ids (Optional[torch.Tensor], default None): Token ids for the sqrtsoftplus MoE
                hash-gate path (tid2eid[input_ids]), shape ``[num_tokens]`` int32; required only
                when scoring_func is sqrtsoftplus, otherwise may be left unset (defaults to None).

        Returns:
            None: Output and ``aux_outputs`` are written in place.

        Raises:
            RuntimeError: On KV-cache/deepstack shape mismatch or other native execution failures.
        """

    @overload
    def forward_with_inputs_embeds(
        self,
        *,
        rt: Runtime,
        input: torch.Tensor,
        attn_meta: AttnMeta,
        kv_cache: Sequence[Sequence[torch.Tensor]],
        freqs_cis: torch.Tensor,
        output: torch.Tensor,
        curr_stream: int = 0,
        deepstack_input: Sequence[torch.Tensor] = ...,
        input_ids: Optional[torch.Tensor] = None,
    ) -> None:
        """Run forward pass with deepstack input embeddings (host metadata), without
        aux capture.

        Same contract as the aux-capture overload of
        :meth:`forward_with_inputs_embeds`, minus the ``aux_outputs`` argument.
        """

    @overload
    def forward_v2(
        self,
        *,
        rt: Runtime,
        input: torch.Tensor,
        attn_meta: AttnMetaV2,
        kv_cache: Sequence[Sequence[torch.Tensor]],
        freqs_cis: Sequence[torch.Tensor],
        output: torch.Tensor,
        aux_outputs: Sequence[torch.Tensor],
        curr_stream: int = 0,
    ) -> None:
        """Run forward pass with device-tensor attention metadata (V2), with EAGLE3
        aux hidden-state capture.

        Unlike :meth:`forward` (V1), this path takes ``query_start_loc``,
        ``slot_mapping`` and ``block_tables`` as pre-built device tensors on
        ``attn_meta``; the native side skips host computation and H2D copies.

        Behaves like the EAGLE3 aux path of :meth:`forward` but on the V2
        device-metadata path: each layer listed in ``aux_layer_ids`` (set on
        :attr:`ModelConfig.aux_layer_ids` before :meth:`init`) has its input raw
        (un-normalized) residual stream — captured before the layer executes —
        captured into the matching entry of ``aux_outputs`` via an on-stream
        device-to-device memcpy.

        Args:
            rt (Runtime): Native runtime handle.
            input (torch.Tensor): Input token ids, shape ``[num_tokens]``, int32/int64 device.
            attn_meta (AttnMetaV2): Device-tensor attention metadata.
            kv_cache (Sequence[Sequence[torch.Tensor]]): Per-layer KV cache (see :meth:`forward`).
            freqs_cis (Sequence[torch.Tensor]): Per-layer rotary frequency tables, each
                ``[max_position, rope_head_dim]``, model dtype (per row ``[cos | sin]``
                concatenated, indexed by token position value; list length >= n_layers for CXA;
                non-CXA reads only freqs_cis[0]).
            output (torch.Tensor): Output hidden-state buffer, shape
                ``[num_tokens, hidden_size]``, model dtype.
            aux_outputs (Sequence[torch.Tensor]): Aux hidden-state capture buffers, one per
                entry in ``aux_layer_ids``, each shape ``[max_tokens, hidden_size]`` model
                dtype; only the first ``num_tokens`` rows of each are written. Requires
                ``aux_layer_ids`` to be set on the config (before
                :meth:`init`). Passing ``aux_outputs=None`` is rejected by the binding;
                use the overload without it for a regular forward.
            curr_stream (int, default=0): Optional ACL stream pointer cast to integer.

        Returns:
            None: Output and ``aux_outputs`` are written in place.

        Raises:
            RuntimeError: On shape mismatch or other native execution failures.
        """

    @overload
    def forward_v2(
        self,
        *,
        rt: Runtime,
        input: torch.Tensor,
        attn_meta: AttnMetaV2,
        kv_cache: Sequence[Sequence[torch.Tensor]],
        freqs_cis: Sequence[torch.Tensor],
        output: torch.Tensor,
        curr_stream: int = 0,
    ) -> None:
        """Run forward pass with device-tensor attention metadata (V2), without aux
        capture.

        Same contract as the aux-capture overload of :meth:`forward_v2`, minus the
        ``aux_outputs`` argument.
        """

    def forward_and_get_logits_v2(
        self,
        *,
        rt: Runtime,
        input: torch.Tensor,
        attn_meta: AttnMetaV2,
        kv_cache: Sequence[Sequence[torch.Tensor]],
        freqs_cis: Sequence[torch.Tensor],
        indices: torch.Tensor,
        output: torch.Tensor,
        curr_stream: int = 0,
    ) -> None:
        """Run forward pass and materialize logits (device metadata, V2).

        Args:
            rt (Runtime): Native runtime handle.
            input (torch.Tensor): Input token ids, shape ``[num_tokens]``, int32/int64 device.
            attn_meta (AttnMetaV2): Device-tensor attention metadata.
            kv_cache (Sequence[Sequence[torch.Tensor]]): Per-layer KV cache (see :meth:`forward`).
            freqs_cis (Sequence[torch.Tensor]): Per-layer rotary frequency tables, each
                ``[max_position, rope_head_dim]``, model dtype (per row ``[cos | sin]``
                concatenated, indexed by token position value).
            indices (torch.Tensor): Logits indices, shape ``[batch]``, int32 device.
            output (torch.Tensor): Output logits buffer, shape
                ``[def_tp_size, max_tokens_dp, vocab_size/def_tp_size]``, model dtype.
            curr_stream (int, default=0): Optional ACL stream pointer cast to integer.

        Returns:
            None: Output is written in place.

        Raises:
            RuntimeError: On shape mismatch or other native execution failures.
        """

    @overload
    def forward_with_inputs_embeds_v2(
        self,
        *,
        rt: Runtime,
        input: torch.Tensor,
        attn_meta: AttnMetaV2,
        kv_cache: Sequence[Sequence[torch.Tensor]],
        freqs_cis: Union[torch.Tensor, Sequence[torch.Tensor]],
        output: torch.Tensor,
        aux_outputs: Sequence[torch.Tensor],
        curr_stream: int = 0,
        deepstack_input: Sequence[torch.Tensor] = ...,
        input_ids: Optional[torch.Tensor] = None,
    ) -> None:
        """Run forward pass with deepstack input embeddings (device metadata, V2), with
        EAGLE3 aux hidden-state capture.

        Behaves like the EAGLE3 aux path of :meth:`forward` (capture of post-FFN
        hidden states for the layers in ``aux_layer_ids``) on the V2 device-metadata
        path.

        Args:
            rt (Runtime): Native runtime handle.
            input (torch.Tensor): Input embeddings, shape ``[num_tokens, hidden_size]``,
                model dtype.
            attn_meta (AttnMetaV2): Device-tensor attention metadata.
            kv_cache (Sequence[Sequence[torch.Tensor]]): Per-layer KV cache (see :meth:`forward`).
            freqs_cis (Union[torch.Tensor, Sequence[torch.Tensor]]): Rotary frequency
                tables: either one shared table (a single Tensor, broadcast to every
                layer) or one table per layer (``len == n_layers``, e.g. DeepSeek
                V4/V4.1 where YaRN scaling differs by layer), each
                ``[max_position, rope_head_dim]``, model dtype (per row ``[cos | sin]``
                concatenated, indexed by token position value).
            output (torch.Tensor): Output hidden-state buffer, shape
                ``[num_tokens, hidden_size]``, model dtype.
            aux_outputs (Sequence[torch.Tensor]): Aux hidden-state capture buffers, one per
                entry in ``aux_layer_ids`` (see :meth:`forward`). Passing
                ``aux_outputs=None`` is rejected by the binding; use the overload
                without it for a regular forward.
            curr_stream (int, default=0): Optional ACL stream pointer cast to integer.
            deepstack_input (Sequence[torch.Tensor], default empty): Extra deepstack embeddings,
                each shape ``[num_tokens, hidden_size]``, model dtype; length must equal
                ``deepstack_num_level``.
            input_ids (Optional[torch.Tensor], default None): Token ids for the sqrtsoftplus MoE
                hash-gate path (tid2eid[input_ids]), shape ``[num_tokens]`` int32; required only
                when scoring_func is sqrtsoftplus, otherwise may be left unset (defaults to None).

        Returns:
            None: Output and ``aux_outputs`` are written in place.

        Raises:
            RuntimeError: On shape mismatch or other native execution failures.
        """

    @overload
    def forward_with_inputs_embeds_v2(
        self,
        *,
        rt: Runtime,
        input: torch.Tensor,
        attn_meta: AttnMetaV2,
        kv_cache: Sequence[Sequence[torch.Tensor]],
        freqs_cis: Union[torch.Tensor, Sequence[torch.Tensor]],
        output: torch.Tensor,
        curr_stream: int = 0,
        deepstack_input: Sequence[torch.Tensor] = ...,
        input_ids: Optional[torch.Tensor] = None,
    ) -> None:
        """Run forward pass with deepstack input embeddings (device metadata, V2),
        without aux capture.

        Same contract as the aux-capture overload of
        :meth:`forward_with_inputs_embeds_v2`, minus the ``aux_outputs`` argument.
        ``freqs_cis`` accepts one shared table (Tensor) or one table per layer
        (Sequence[Tensor]).
        """

    def get_tensor_pool_size(self, *, dbg: int = 0) -> int:
        """Get tensor-pool usage information.

        Args:
            dbg (int, default=0): Debug level forwarded to the native model.

        Returns:
            int: Current tensor pool size metric returned by native code.
        """

    def init_tensor_pool_for(self, rt: Runtime) -> int:
        """Initialize ``rt``'s tensor pool and HCCL buffers from this model's own dimensions.

        Runs the same dummy forward as ``get_tensor_pool_size()``, so do not call both.
        Logs the pool size on rank 0.

        Args:
            rt (Runtime): Runtime whose tensor pool and communicators are initialized.

        Returns:
            int: `0` on success, `-1` if the model or the runtime is not ready.
        """

class CoreAssigner:
    """Helper to split hardware cores between prefill and decode work."""

    def __init__(self, prefill_ratio: float) -> None:
        """Create a core assigner.

        Args:
            prefill_ratio (float): Prefill-to-decode core split ratio.
        """

    def assign_core(self, is_decode: bool) -> float:
        """Assign cores for one request phase.

        Args:
            is_decode (bool): `True` for decode phase, `False` for prefill.

        Returns:
            float: Assigned core ratio.
        """

    def release_core(self, is_decode: bool) -> None:
        """Release cores previously assigned for one phase.

        Args:
            is_decode (bool): `True` for decode phase, `False` for prefill.

        Returns:
            None: Internal assignment state is updated.
        """

"""Low-level collective and kernel operator bindings."""

def all_gather(rt: Runtime, out: torch.Tensor, in_: torch.Tensor, *, comm_type: int = 0) -> None:
    """Collectively gather tensors from all ranks.

    Args:
        rt (Runtime): Native runtime handle.
        out (torch.Tensor): Output buffer for gathered values, any shape with
            ``out.numel == in_.numel * world_size``, dtype same as ``in_``.
        in_ (torch.Tensor): Local input shard, any shape/dtype (fp16/bf16/int8/int32/fp32/int64).
        comm_type (int, default=0): Communication domain selector.
            ``0`` (TP), ``1`` (DP).

    Returns:
        None: `out` is written in place.

    Raises:
        RuntimeError: If the native collective call fails.
    """
    ...

def reduce_scatter(
    rt: Runtime, out: torch.Tensor, in_: torch.Tensor, *, comm_type: int = 0, copy_size: int = 32768
) -> None:
    """Reduce then scatter tensors across ranks.

    Args:
        rt (Runtime): Native runtime handle.
        out (torch.Tensor): Output buffer for the reduced local shard, any shape,
            dtype same as ``in_``.
        in_ (torch.Tensor): Input tensor to reduce (SUM), with
            ``in_.numel == out.numel * world_size``.
        comm_type (int, default=0): Communication domain selector.
            ``0`` (TP), ``1`` (DP).
        copy_size (int, default=32768): Per-copy UB chunk size in bytes for the XCCL
            kernel (clamped by core count; host-side HCCL path ignores it). Small
            values slow the kernel deterministically — used to emulate a contended
            device in multi-rank race regression tests.

    Returns:
        None: `out` is written in place.

    Raises:
        RuntimeError: If the native collective call fails.
    """
    ...

def all_reduce(
    rt: Runtime, out: torch.Tensor, in_: torch.Tensor, *, comm_type: int = 0, copy_size: int = 32768
) -> None:
    """Collectively reduce tensors across all ranks.

    Args:
        rt (Runtime): Native runtime handle.
        out (torch.Tensor): Output tensor for reduced results (SUM), same numel and
            dtype as ``in_``.
        in_ (torch.Tensor): Input tensor to reduce, any shape (fp16/bf16/int8/int32/fp32/int64).
        comm_type (int, default=0): Communication domain selector.
            ``0`` (TP), ``1`` (DP).
        copy_size (int, default=32768): Per-copy UB chunk size in bytes for the XCCL
            kernel (clamped by core count; host-side HCCL path ignores it). Small
            values slow the kernel deterministically — used to emulate a contended
            device in multi-rank race regression tests.

    Returns:
        None: `out` is written in place.

    Raises:
        RuntimeError: If the native collective call fails.
    """
    ...

def alltoallv(
    rt: Runtime,
    out: torch.Tensor,
    in_: torch.Tensor,
    send_counts: torch.Tensor,
    recv_counts: torch.Tensor,
    sdispls: torch.Tensor,
    rdispls: torch.Tensor,
    *,
    comm_type: int = 0,
) -> None:
    """All-to-all vectorized collective communication.

    Each rank sends `send_counts[i]` elements starting at `sdispls[i]` to
    rank *i* and receives `recv_counts[i]` elements starting at `rdispls[i]`
    from rank *i*.

    Args:
        rt (Runtime): Native runtime handle.
        out (torch.Tensor): Output buffer for received data, dtype same as ``in_``.
        in_ (torch.Tensor): Input tensor with data to send.
        send_counts (torch.Tensor): Per-rank send element counts, int, shape ``[world_size]``.
        recv_counts (torch.Tensor): Per-rank receive element counts, int, shape ``[world_size]``.
        sdispls (torch.Tensor): Per-rank send displacement offsets, int, shape ``[world_size]``.
        rdispls (torch.Tensor): Per-rank receive displacement offsets, int, shape ``[world_size]``.
        comm_type (int, default=0): Communication domain selector.
            ``0`` (TP), ``1`` (DP), ``2`` (EP).

    Returns:
        None: `out` is written in place.

    Raises:
        RuntimeError: If ``in_.dtype != out.dtype`` or the HCCL call fails.
    """
    ...

def add(rt: Runtime, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> None:
    """Elementwise add two tensors into output.

    Args:
        rt (Runtime): Native runtime handle.
        x (torch.Tensor): Left operand, shape ``[m, n]``, fp16 or bf16.
        y (torch.Tensor): Right operand, shape ``[m, n]``, same dtype as ``x``.
        z (torch.Tensor): Output tensor, shape ``[m, n]``, same dtype as ``x``.

    Returns:
        None: `z` is written in place.

    Raises:
        RuntimeError: If tensor shapes or dtypes are unsupported by the kernel.
    """
    ...

def bench_empty(rt: Runtime, variant: str, *, block_num: int = 0) -> int:
    """Launch an empty (no-op) kernel to probe launch overhead.

    Args:
        rt (Runtime): Native runtime handle.
        variant (str): Core kind - "aiv" (vector cores), "aic" (cube cores),
            or "mix" (AIC:AIV = 1:2).
        block_num (int): Number of blocks; 0 = all cores of the primary kind
            (AIV: aivNum, AIC/MIX: aicNum, each paired with 2 AIV by hardware).

    Returns:
        int: The block count actually launched with.
    """
    ...

def bench_scalar(
    rt: Runtime, variant: str, out: torch.Tensor, *, seed: float = 3, iters: int = 1000000, block_num: int = 0
) -> int:
    """Run a dependent scalar-op chain micro-benchmark.

    Args:
        rt (Runtime): Native runtime handle.
        variant (str): "<op>_<aiv|aic>" where op is one of add / xor / mul / div
            / fadd / add_unroll4. The suffix selects the core kind.
        out (torch.Tensor): 1-element tensor receiving the final accumulator
            (int32 for all uint32 chains, float32 for fadd).
        seed (float): Initial value and operand; cast to uint32 for the integer
            chains and to float32 for fadd. Must not be 0 for div.
        iters (int): Number of scalar ops in the chain. Must be divisible by 4
            for add_unroll4.
        block_num (int): Number of blocks; 0 = single block.

    Returns:
        int: The block count actually launched with.
    """
    ...

def bench_timed(
    rt: Runtime,
    variant: str,
    out: torch.Tensor,
    ticks: torch.Tensor,
    *,
    seed: float = 3,
    iters: int = 1000000,
    block_num: int = 0,
) -> int:
    """Run a timed scalar micro-benchmark with in-kernel cycle sampling.

    Only present in builds configured with XLITE_BENCH_TIMED=ON; in the
    default build this entry point (and the timed kernels) do not exist.

    Same dependent chains as the scalar_* functions, wrapped with SYS_CNT
    sampling (fixed 50 MHz counter, cycles / 50 = microseconds). One entry for
    the whole timed family; `variant` picks the operation and core type.

    Args:
        rt (Runtime): Native runtime handle.
        variant (str): "<op>_<aiv|aic>" with op in add / xor / mul / div /
            fadd / add_unroll4 (e.g. "add_aiv").
        out (torch.Tensor): 1-element tensor receiving the final accumulator
            (int32, or fp32 for fadd).
        ticks (torch.Tensor): Caller-pre-allocated int64 tensor with at least
            3 elements, receiving [region start, loop issued, after
            PIPE_ALL drain] in SYS_CNT cycles. Written in one batch by the
            kernel after the closing tick, so no store lands inside the
            measured window.
        seed (float): Initial value and operand (cast to the variant's dtype).
        iters (int): Number of scalar ops in the chain.
        block_num (int): Number of blocks; 0 = single block.

    Returns:
        int: The block count actually launched with.
    """
    ...

def bench_mte(
    rt: Runtime,
    variant: str,
    src: torch.Tensor,
    dst: torch.Tensor,
    ticks: torch.Tensor,
    bytes: int,
    *,
    iters: int = 1,
    block_num: int = 0,
) -> int:
    """Run an MTE memory micro-benchmark with in-kernel cycle sampling.

    Only present in builds configured with XLITE_BENCH_TIMED=ON; in the
    default build this entry point (and the MTE kernels) do not exist.

    lmbench-style memory benchmark: read / write / copy stream `bytes` per
    repetition (grid-strided over the launched blocks) for bandwidth, chase
    walks a dependent 64B-granular pointer chain on a single block for
    load-to-use latency through the MTE path. Per-block [region start, loop
    issued, after PIPE_ALL drain] SYS_CNT cycles land in `ticks` (fixed
    50 MHz counter, cycles / 50 = microseconds).

    Args:
        rt (Runtime): Native runtime handle.
        variant (str): "<op>_aiv" with op in read / write / copy / chase
            (e.g. "read_aiv"); MTE lives on the vector core, no _aic form.
        src (torch.Tensor): int8 GM working set with at least `bytes` elements
            (write only reads the first min(bytes, 96KB) pattern bytes).
        dst (torch.Tensor): Verification data - read / chase: int32 with at
            least 16 * block_num elements (per-block acc word at element
            16 * b, i.e. 64B stride); write / copy: int8 with at least
            `bytes` elements.
        ticks (torch.Tensor): Caller-pre-allocated int64 tensor with at least
            8 * block_num elements, receiving per-block [region start, loop
            issued, after PIPE_ALL drain] cycles at byte offset 64 * b.
            Outputs are 64B strided per block because scalar GM stores from
            different cores sharing a 64B line race line-granularly
            (BENCH_MTE_STRIDE in csrc/kernels/microbench.h).
        bytes (int): Working-set size in bytes; non-zero multiple of 32
            (64 for chase).
        iters (int): Repetitions (chase: pointer-chase steps); at least 1.
        block_num (int): Number of blocks; 0 = all AIV blocks (chase always
            pins 1).

    Returns:
        int: The block count actually launched with.
    """
    ...

def bench_vec(
    rt: Runtime,
    variant: str,
    src: torch.Tensor,
    out: torch.Tensor,
    ticks: torch.Tensor,
    elems: int,
    *,
    iters: int = 1,
    block_num: int = 0,
) -> int:
    """Vector-op micro-benchmark with in-kernel cycle sampling.

    Only present in builds configured with XLITE_BENCH_TIMED=ON; in the
    default build this entry point (and the vector-op kernels) do not exist.

    Pure vector-pipe throughput vs vector length: every block runs a dependent
    chain of `iters` vector-op applications over `elems` UB-resident elements
    (no GM traffic inside the measured window), then copies its final chain
    value to its own `out` region. Binary variants (add_f32 / mul_f32 /
    add_i32 / add_f16) chain `dst = dst op c`; the transcendental variants
    (sqrt_f32 / exp_f32) carry the dependency with a mul and fold op(c) into
    a scratch tile - cost(op) is recovered by subtracting mul_f32 at the same
    elems/iters (see the VEC section of csrc/kernels/microbench.h). Per-block
    [region start, loop issued, after PIPE_ALL drain] SYS_CNT cycles land in
    `ticks` (fixed 50 MHz counter, cycles / 50 = microseconds).

    Args:
        rt (Runtime): Native runtime handle.
        variant (str): "<op>_aiv" with op in add_f32 / mul_f32 / add_i32 /
            add_f16 / sqrt_f32 / exp_f32 (e.g. "add_f32_aiv"); the vector
            pipe lives on the vector core, no _aic form.
        src (torch.Tensor): [x0; c] concatenated - x0 seeds the chain, c is
            the constant operand vector. Dtype float32 (f32 variants), int32
            (add_i32) or float16 (add_f16); at least 2 * elems elements.
        out (torch.Tensor): Same dtype as src, at least block_num * elems
            elements; block b's final chain value lands at element b * elems.
        ticks (torch.Tensor): Caller-pre-allocated int64 tensor with at least
            8 * block_num elements, receiving per-block [region start, loop
            issued, after PIPE_ALL drain] cycles at byte offset 64 * b
            (BENCH_MTE_STRIDE 64B-line contract).
        elems (int): Elements per op application; non-zero multiple of 64
            (4B dtypes) / 128 (float16) and within the UB budget (at most
            16384 at 4B, 32768 at 2B).
        iters (int): Chain iterations; at least 1.
        block_num (int): Number of blocks; 0 = all AIV blocks. Every block
            runs the same chain (per-core throughput probe).

    Returns:
        int: The block count actually launched with.
    """
    ...

def bench_cube(
    rt: Runtime,
    variant: str,
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    ticks: torch.Tensor,
    m0: int,
    n0: int,
    k0: int,
    *,
    block_num: int = 0,
) -> int:
    """Cube matmul micro-benchmark with in-kernel cycle sampling.

    Only present in builds configured with XLITE_BENCH_TIMED=ON; in the
    default build this entry point (and the cube kernel) does not exist.

    A single A@B.T matmul per launch via the Matmul class (FP16 input, FP32
    accumulation, FP16 output). The dependent-chain measurement is done by
    the host issuing the kernel multiple times (wall-clock), not by looping
    inside the kernel. Per-block [start, issued, drained] SYS_CNT cycles land
    in ``ticks`` (fixed 50 MHz, cycles / 50 = microseconds).

    Args:
        rt (Runtime): Native runtime handle.
        variant (str): "cube_mmad_aic".
        a (torch.Tensor): FP16, at least m0*k0 elements (row-major A[m0,k0]).
        b (torch.Tensor): FP16, at least n0*k0 elements (row-major B[n0,k0]).
        c (torch.Tensor): FP16, at least m0*n0 elements (output C[m0,n0]).
        ticks (torch.Tensor): int64, at least 8 elements.
        m0 (int): M dimension, multiple of 16.
        n0 (int): N dimension, multiple of 16.
        k0 (int): K dimension, multiple of 16.
        block_num (int): 0 = 1 (serial chain).

    Returns:
        int: The block count actually launched with.
    """
    ...

def matmul(
    rt: Runtime,
    x: torch.Tensor,
    y: torch.Tensor,
    z: torch.Tensor,
    *,
    weight_nz: bool = False,
    transpose: bool = False,
) -> None:
    """Matrix multiplication with optional transpose/layout flags.

    Args:
        rt (Runtime): Native runtime handle.
        x (torch.Tensor): Left matrix, shape ``[m, k]``. Dtype combos (x, y, z): all fp16;
            all bf16; all fp32 (transpose=False); (bf16, fp32, fp32)/(bf16, fp32, bf16)
            (transpose=False); (int8, int8, fp16); (int4, int4, fp16) — int32-packed int4
            tensors are auto-viewed as int4.
        y (torch.Tensor): Right matrix/weight, shape ``[n, k]`` (transpose=False) or
            ``[k, n]`` (transpose=True).
        z (torch.Tensor): Output matrix, shape ``[m, n]``.
        weight_nz (bool): Deprecated: ignored (nz is auto-detected); will be removed.
        transpose (bool): Whether to transpose the right matrix in compute.

    Returns:
        None: `z` is written in place.

    Raises:
        RuntimeError: If the native kernel launch fails.
    """
    ...

def matmul_bench(
    rt: Runtime,
    x: torch.Tensor,
    y: torch.Tensor,
    z: torch.Tensor,
    x_warmup: torch.Tensor,
    y_warmup: torch.Tensor,
    z_warmup: torch.Tensor,
    iterations: int,
    warmup_iterations: int,
    *,
    weight_nz: bool = False,
    transpose: bool = False,
) -> int:
    """Matmul benchmark. Measures average time of a matmul operation.

    Args:
        rt (Runtime): Native runtime handle.
        x (torch.Tensor): Left matrix, shape ``[m, k]`` (see :func:`matmul` for dtype combos).
        y (torch.Tensor): Right matrix/weight, shape ``[n, k]`` or ``[k, n]`` per transpose.
        z (torch.Tensor): Output matrix, shape ``[m, n]``.
        x_warmup (torch.Tensor): Left matrix for warmup, same contract as ``x``.
        y_warmup (torch.Tensor): Right matrix/weight for warmup, same contract as ``y``.
        z_warmup (torch.Tensor): Output matrix for warmup, same contract as ``z``.
        iterations: Number of matmul iterations to run
        warmup_iterations: Number of matmul iterations to run before timing
        weight_nz (bool): Deprecated: ignored (nz is auto-detected); will be removed.
        transpose (bool): Whether to transpose the right matrix in compute.

    Returns:
        int: Measured average time for matmul operation in nanoseconds.

    Raises:
        ValueError: If ``iterations < 1`` or ``warmup_iterations < 0``.
        RuntimeError: If the native kernel launch fails.
    """
    ...

def matmul_with_bias(
    rt: Runtime,
    x: torch.Tensor,
    y: torch.Tensor,
    z: torch.Tensor,
    bias: torch.Tensor,
    *,
    weight_nz: bool = False,
) -> None:
    """Matrix multiplication followed by bias add.

    Args:
        rt (Runtime): Native runtime handle.
        x (torch.Tensor): Left matrix, shape ``[m, k]`` (see :func:`matmul` for dtype combos,
            transpose=False only).
        y (torch.Tensor): Right matrix/weight, shape ``[n, k]``.
        z (torch.Tensor): Output matrix, shape ``[m, n]``.
        bias (torch.Tensor): Per-column bias added to output, shape ``[n]``.
        weight_nz (bool): Deprecated: ignored (nz is auto-detected); will be removed.

    Returns:
        None: `z` is written in place.

    Raises:
        RuntimeError: If the native kernel launch fails.
    """
    ...

def matmul_mx(
    rt: Runtime,
    x: torch.Tensor,
    y: torch.Tensor,
    z: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    weight_nz: bool = False,
    transpose: bool = False,
) -> None:
    """MX matmul: per-32-group e8m0 scales applied in-cube (dav_3510 only).

    Operand dtype selects the route: fp8 e4m3 operands run the MXFP8 route (both
    sides fp8, Phase B1); uint8 operands run the MXFP4 route (packed fp4x2_e2m1
    checkpoint bytes, two elements per byte, Phase A); fp8 activation x uint8
    packed weight runs the W4A8 route (fused AIV expand + AIC MmadMx).

    Args:
        rt (Runtime): Native runtime handle.
        x (torch.Tensor): Left matrix. MXFP8: shape ``[m, k]``, fp8 e4m3. MXFP4:
            shape ``[m, k/2]``, packed uint8 (low nibble = even element). W4A8:
            shape ``[m, k]``, fp8 e4m3 (npu_dynamic_mx_quant output).
        y (torch.Tensor): Right matrix/weight, shape ``[n, k]`` (ND or NZ) for
            MXFP8, or ``[n, k/2]`` packed uint8 ND for MXFP4/W4A8 (NZ weights are
            rejected: the w4a8 fused kernel loads ND only; the fp4 kernel's nz
            branch is not unit-correct for packed fp4).
        z (torch.Tensor): Output matrix, shape ``[m, n]``, fp16.
        scale_a (torch.Tensor): Activation e8m0 scale bytes, shape ``[m, k/32]``, uint8;
            ``k`` must be a multiple of 64 (mx granularity floor).
        scale_b (torch.Tensor): Weight e8m0 scale bytes, shape ``[n, k/32]``, uint8.
            W4A8 route: pre-compensated with ``+6`` per byte (``sb.add_(6)``) —
            the kernel's W4 bit-splice expansion is exact ``e4m3(v * 2**-6)``
            and the constant folds into the pure power-of-two e8m0 exponent;
            raw bytes must stay ≤ 248 so the pre-added codes never reach the
            e8m0 NaN code 255.
        bias (Optional[torch.Tensor]): Per-column fp32 bias, shape ``[n]``, or None.
        weight_nz (bool): Deprecated: ignored (nz is auto-detected); will be removed.
        transpose (bool): Unsupported for fp8/fp4/w4a8 (the transposed-B load rejects it).

    Returns:
        None: `z` is written in place.

    Raises:
        RuntimeError: If the native kernel launch fails or a guard rejects the request.
    """
    ...

def embed(
    rt: Runtime,
    weight: torch.Tensor,
    in_: torch.Tensor,
    out: torch.Tensor,
    start: int,
    end: int,
) -> None:
    """Embedding lookup over the provided token range.

    Args:
        rt (Runtime): Native runtime handle.
        weight (torch.Tensor): Embedding table, shape ``[vocab, hidden]``, fp16 or bf16
            (``hidden`` must be divisible by 16).
        in_ (torch.Tensor): Token IDs, shape ``[num_tokens]``, int32 (read as
            uint32 row indices; int64 is rejected).
        out (torch.Tensor): Output embedding tensor, shape ``[num_tokens, hidden]``, same
            dtype as ``weight``.
        start (int): Start token index (inclusive).
        end (int): End token index (exclusive).

    Returns:
        None: `out` is written in place.
    """
    ...

def rmsnorm_variance_only(
    rt: Runtime,
    in_: torch.Tensor,
    out: torch.Tensor,
    norm_eps: float,
    *,
    norm_dim: int = 0,
    cnt_per_token: int = 1,
    in_start_offset: int = 0,
    out_start_offset: int = 0,
) -> None:
    """Compute variance for RMSNorm.

    Args:
        rt (Runtime): Native runtime handle.
        in_ (torch.Tensor): Input tensor, shape ``[tokens, dim]``, fp16 or bf16.
        out (torch.Tensor): Variance-only output tensor, shape ``[tokens, 1]``,
            fp32. The kernel writes one float per token row (only the first
            segment when ``cnt_per_token > 1``).
        norm_eps (float): Numerical epsilon used in normalization.
        norm_dim (int): Normalization width. `0` lets native code infer it.
        cnt_per_token (int): Number of contiguous segments per token.
        in_start_offset (int): Input offset for segmented normalization.
        out_start_offset (int): Output offset for segmented normalization.

    Returns:
        None: `out` is written in place.
    """

def rmsnorm(
    rt: Runtime,
    in_: torch.Tensor,
    norm: torch.Tensor,
    out: torch.Tensor,
    norm_eps: float,
    *,
    norm_dim: int = 0,
    cnt_per_token: int = 1,
    in_start_offset: int = 0,
    out_start_offset: int = 0,
    variance: Optional[torch.Tensor] = None,
) -> None:
    """Apply RMSNorm with optional offsets.

    Args:
        rt (Runtime): Native runtime handle.
        in_ (torch.Tensor): Input tensor, shape ``[tokens, dim]``, fp16 or bf16.
        norm (torch.Tensor): RMSNorm weight tensor, shape ``[norm_dim]``, model dtype.
            Optional (empty skips the affine term).
        out (torch.Tensor): Output tensor, shape ``[tokens, dim]`` (or a stepped variant),
            fp16/bf16 (same as in) or fp32.
        norm_eps (float): Numerical epsilon used in normalization.
        norm_dim (int): Normalization width. `0` lets native code infer it.
        cnt_per_token (int): Number of contiguous segments per token.
        in_start_offset (int): Input offset for segmented normalization.
        out_start_offset (int): Output offset for segmented normalization.
        variance (Optional[torch.Tensor]): Optional output tensor for variance values, shape
            ``[tokens, 1]``, fp32. Only the first segment's variance is written per row.

    Returns:
        None: `out` is written in place.
    """
    ...

def rmsnorm_with_bias(
    rt: Runtime,
    in_: torch.Tensor,
    norm: torch.Tensor,
    norm_bias: torch.Tensor,
    out: torch.Tensor,
    norm_eps: float,
    *,
    norm_dim: int = 0,
    cnt_per_token: int = 1,
    in_start_offset: int = 0,
    out_start_offset: int = 0,
) -> None:
    """Apply RMSNorm with optional offsets.

    Args:
        rt (Runtime): Native runtime handle.
        in_ (torch.Tensor): Input tensor, shape ``[tokens, dim]``, fp16 or bf16.
        norm (torch.Tensor): RMSNorm weight tensor, shape ``[norm_dim]``, model dtype.
        norm_bias (torch.Tensor): RMSNorm Bias tensor, shape ``[norm_dim]``, model dtype.
        out (torch.Tensor): Output tensor, shape ``[tokens, dim]``, fp16/bf16 or fp32.
        norm_eps (float): Numerical epsilon used in normalization.
        norm_dim (int): Normalization width. `0` lets native code infer it.
        cnt_per_token (int): Number of contiguous segments per token.
        in_start_offset (int): Input offset for segmented normalization.
        out_start_offset (int): Output offset for segmented normalization.

    Returns:
        None: `out` is written in place.
    """
    ...

def layernorm(
    rt: Runtime,
    in_: torch.Tensor,
    norm: torch.Tensor,
    norm_bias: torch.Tensor,
    out: torch.Tensor,
    norm_eps: float,
    norm_dim: int,
) -> None:
    """Apply LayerNorm with learned weight and bias.

    Args:
        rt (Runtime): Native runtime handle.
        in_ (torch.Tensor): Input tensor, shape ``[tokens, dim]``, fp16 or bf16.
        norm (torch.Tensor): LayerNorm weight tensor, shape ``[norm_dim]``, model dtype.
        norm_bias (torch.Tensor): LayerNorm bias tensor, shape ``[norm_dim]``, model dtype.
        out (torch.Tensor): Output tensor, shape ``[tokens, dim]``, same dtype as ``in_``.
        norm_eps (float): Numerical epsilon used in normalization.
        norm_dim (int): Normalization width.

    Returns:
        None: `out` is written in place.
    """
    ...

def l2norm(
    rt: Runtime,
    in_: torch.Tensor,
    out: torch.Tensor,
    norm_eps: float,
    *,
    norm_dim: int = 0,
) -> None:
    """Apply L2 Norm.

    Args:
        rt (Runtime): Native runtime handle.
        in_ (torch.Tensor): Input tensor, shape ``[tokens, dim]``, fp16 or bf16.
        out (torch.Tensor): Output tensor, same shape, fp16/bf16 (same as in) or fp32.
        norm_eps (float): Numerical epsilon used in normalization.
        norm_dim (int): Normalization width. `0` lets native code infer it.

    Returns:
        None: `out` is written in place.
    """
    ...

def add_bias(rt: Runtime, in_: torch.Tensor, weight: torch.Tensor, out: torch.Tensor) -> None:
    """Add bias tensor to input tensor.

    Args:
        rt (Runtime): Native runtime handle.
        in_ (torch.Tensor): Input tensor, shape ``[m, n]``, fp32/fp16/bf16 (all three same).
        weight (torch.Tensor): Bias tensor, shape ``[n]`` (broadcast per column), same dtype.
        out (torch.Tensor): Output tensor, shape ``[m, n]``, same dtype.

    Returns:
        None: `out` is written in place.
    """
    ...

def silu_and_mul(
    rt: Runtime,
    in_: torch.Tensor,
    out: torch.Tensor,
    *,
    swiglu_limit: float = 0.0,
) -> None:
    """Apply SiLU and gated multiply.

    Args:
        rt (Runtime): Native runtime handle.
        in_ (torch.Tensor): Input tensor, shape ``[m, 2n]`` (last dim = 2 x out last dim),
            fp16/bf16/fp32 (same as out).
        out (torch.Tensor): Output tensor, shape ``[m, n]``, same dtype as ``in_``.
        swiglu_limit (float, default=0.0): Clamp limit for the swiglu variant
            (``0`` disables clamping).

    Returns:
        None: `out` is written in place.

    Raises:
        RuntimeError: fp16/fp32 ``n`` whose row width is not a 32B multiple
            (``n % 16 != 0`` fp16, ``n % 8 != 0`` fp32): the kernel's MTE
            block copies quantize the row pitch up to 32B and drift across
            row boundaries, so the host rejects misaligned rows before any
            launch (issue #38). Also fp16/fp32 ``n`` beyond the kernel's
            hidden-size byte budget (``n * dtype_size >``
            ``SILU_AND_MUL_MAX_HIDDENSIZE_BYTES`` — 38912 bytes on the 192KB
            C220 UB, i.e. ``n > 19456`` fp16 / ``n > 9728`` fp32; 50176 bytes
            on the 248KB C310 one, i.e. ``n > 25088`` fp16 / ``n > 12544``
            fp32): a wider hidden slice would hang the kernel (issue #40), so
            the host rejects it. bf16
            has no ``n`` width bound (wide rows split into UB-sized segments,
            issue #39), but ``n % 16 != 0`` is rejected: the tail segment's
            block-rounded copies would drift across row boundaries and past
            the tensor tail (issue #55).
    """
    ...

def sigmoid_gate_mul(
    rt: Runtime,
    attn: torch.Tensor,
    gate: torch.Tensor,
    out: torch.Tensor,
    add: Optional[torch.Tensor] = None,
) -> None:
    """Compute out = attn * sigmoid(gate) [+ add].

    Args:
        rt (Runtime): Native runtime handle.
        attn (torch.Tensor): Attention output, shape [num_tokens, dim], fp16 or bf16.
        gate (torch.Tensor): Gate logits, shape [num_tokens, dim] (elementwise) or
            [num_tokens, 1] (broadcast per token), same dtype.
        out (torch.Tensor): Output tensor, shape [num_tokens, dim]. May alias `attn`.
        add (Optional[torch.Tensor]): Optional addend, shape [num_tokens, dim], same dtype
            as `attn`. Fused into the same kernel pass (summed in fp32) instead of a
            separate elementwise add launch; omit for the plain gated multiply.

    Returns:
        None: `out` is written in place.
    """
    ...

def rms_norm_sigmoid_gate(
    rt: Runtime,
    in_: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    head_dim: int,
    norm_eps: float = 1e-6,
) -> None:
    """Compute per-head RMSNorm(in_, weight) * sigmoid(gate) in one kernel.

    Input, gate and output are contiguous [T, H*D] tensors; weight is [D].
    All tensors share BF16 or FP16 dtype. D is 64, 128 or 256. Output may
    alias the input exactly. Computation stays in FP32 until the final store.
    """
    ...

def rope_and_cache(
    rt: Runtime,
    inout: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    position: torch.Tensor,
    cosin: torch.Tensor,
    slot_mapping: torch.Tensor,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    rot_dim: int,
    block_size: int,
    is_neox: bool,
    *,
    mrope_mask_h: int = 0,
    mrope_mask_w: int = 0,
) -> None:
    """Apply RoPE transform and update KV cache.

    Args:
        rt (Runtime): Native runtime handle.
        inout (torch.Tensor): Input/output packed QKV tensor, shape
            ``[tokens, (n_heads + 2*n_kv_heads)*head_dim]``, layout [Q|K|V], fp16/bf16
            (must match caches). RoPE is applied in place.
        k_cache (torch.Tensor): Paged key cache, shape
            ``[num_blocks, block_size, n_kv_heads, head_dim]``, same dtype.
        v_cache (torch.Tensor): Paged value cache, shape
            ``[num_blocks, block_size, n_kv_heads, head_dim]``, same dtype.
        position (torch.Tensor): Per-token position indices, shape ``[tokens]``, int64
            (mRoPE: ``[3, tokens]`` int64 — base, height, width rows; may be
            non-contiguous with a dim-0 row pitch, and ``tokens`` may exceed this
            call's token count).
        cosin (torch.Tensor): Rotary cosine/sine table, shape ``[max_position, rot_dim]``,
            fp32 (recommended); each row is ``[cos | sin]`` concatenated (``cos`` at
            ``position*rot_dim``, ``sin`` right after), indexed by each token's
            ``position`` value, so it must cover the full position range. A table in the
            ``inout`` dtype instead selects the deprecated model-dtype path (bf16
            round-trip emulation / fp16 direct math).
        slot_mapping (torch.Tensor): Per-token paged-cache slots, shape ``[tokens]``, int32
            (slot = block_id*block_size + offset).
        n_heads (int): Global number of query heads (the host divides by tp size to get
            this rank's local head count).
        n_kv_heads (int): Global number of KV heads (divided by tp size on the host).
        head_dim (int): Head dimension.
        rot_dim (int): Rotary dimension.
        block_size (int): KV cache block size.
        is_neox (bool): Whether to use NeoX rotary layout (gptj style not supported).
        mrope_mask_h (int): Optional mRoPE height mask.
        mrope_mask_w (int): Optional mRoPE width mask.

    Returns:
        None: Inputs/caches are updated in place.
    """
    ...

def attention(
    rt: Runtime,
    qkv: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    output: torch.Tensor,
    query_start_loc: torch.Tensor,
    lens: torch.Tensor,
    cached_lens: torch.Tensor,
    block_tables: torch.Tensor,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    block_size: int,
    batch: int,
    *,
    enable_flash_attention: bool = False,
    tile_size_of_cached_kv: int = 8192,
) -> None:
    """Run paged attention for cached KV tensors.

    Args:
        rt (Runtime): Native runtime handle.
        qkv (torch.Tensor): Packed QKV tensor, shape
            ``[tokens, (n_heads + 2*n_kv_heads)*head_dim]``, fp16 or bf16 (must match
            caches/output).
        k_cache (torch.Tensor): Paged key cache, shape
            ``[num_blocks, block_size, n_kv_heads, head_dim]``, same dtype.
        v_cache (torch.Tensor): Paged value cache, same layout/dtype as ``k_cache``.
        output (torch.Tensor): Attention output tensor, shape
            ``[tokens, n_heads*head_dim]``, same dtype.
        query_start_loc (torch.Tensor): Prefix-sum prompt lengths, shape ``[batch(+1)]``,
            int32 device.
        lens (torch.Tensor): Current token lengths, shape ``[batch]``, int32 device.
        cached_lens (torch.Tensor): Cached token lengths, shape ``[batch]``, int32 device.
        block_tables (torch.Tensor): 2-D ``[rows, cols]`` int32 (1-D = single row); ``stride[0]``
            may exceed ``cols`` (persistent buffers accepted) and is narrowed to the
            lens-derived width. Sizes the internal qk workspace.
        n_heads (int): Number of query heads.
        n_kv_heads (int): Number of KV heads.
        head_dim (int): Head dimension.
        block_size (int): KV block size.
        batch (int): Batch size.
        enable_flash_attention (bool): Whether to use flash attention kernels.
        tile_size_of_cached_kv (int): Tile size for cached KV in flash attention.

    Returns:
        None: `output` is written in place.
    """
    ...

def add_and_rmsnorm(
    rt: Runtime,
    in_: torch.Tensor,
    add_in_out: torch.Tensor,
    norm: torch.Tensor,
    out: torch.Tensor,
    norm_eps: float,
) -> None:
    """Residual add followed by RMSNorm.

    Args:
        rt (Runtime): Native runtime handle.
        in_ (torch.Tensor): Residual input tensor, shape ``[m, dim]``, fp16 or bf16.
        add_in_out (torch.Tensor): In/out tensor for residual accumulation, shape
            ``[m, dim]``, same dtype (residual is accumulated in place).
        norm (torch.Tensor): RMSNorm weight tensor, shape ``[dim]``, model dtype.
        out (torch.Tensor): Output tensor, shape ``[m, dim]``, same dtype.
        norm_eps (float): Numerical epsilon used in normalization.

    Returns:
        None: `add_in_out`/`out` are updated in place per kernel behavior.
    """
    ...

def softmax_topk(
    rt: Runtime,
    scores: torch.Tensor,
    indices: torch.Tensor,
    out_weights: torch.Tensor,
    out_routing: torch.Tensor,
    top_k: int,
    norm_top_k_prob: bool,
    expert_replica_routing_table: Optional[torch.Tensor] = None,
) -> None:
    """Compute top-k routing with softmax scores, optionally EPLB-remapped.

    Args:
        rt (Runtime): Native runtime handle.
        scores (torch.Tensor): Routing score tensor, shape ``[tokens, n_routed_experts]``,
            fp32 or bf16.
        indices (torch.Tensor): Identity helper, shape ``[n_routed_experts]``, int32
            (``0..N-1``, sort-key payload).
        out_weights (torch.Tensor): Output SPARSE top-k weight tensor, shape
            ``[tokens, n_routed_experts]`` (or ``[tokens, n_physical_experts]`` when
            ``expert_replica_routing_table`` is given), same dtype as ``scores`` (only
            selected slots hold nonzero values).
        out_routing (torch.Tensor): Output routing bitmap, one bit per expert column of
            ``out_weights`` (BIT1; carry as ``[tokens, ceil(cols/8)]`` int8/… bytes — the
            kernel writes ``ceil(cols/8)`` bytes per row).
        top_k (int): Number of experts selected per token.
        norm_top_k_prob (bool): Whether to normalize selected probabilities.
        expert_replica_routing_table (Optional[torch.Tensor]): EPLB logical→physical routing
            table ``[num_rows, n_routed_experts]`` int32. Token row ``t`` scatters through
            ``table[t % num_rows]``, mirroring ``ascend_eplb_map_to_physical`` including the
            per-token-row replica rotation (a duplicated expert's traffic alternates between
            its replicas). ``None`` = no remap; outputs are logical-id-major at
            ``n_routed_experts`` width.

    Returns:
        None: Output tensors are written in place.
    """
    ...

def sigmoid_topk(
    rt: Runtime,
    scores: torch.Tensor,
    indices: torch.Tensor,
    bias: torch.Tensor,
    scale: float,
    out_weights: torch.Tensor,
    out_routing: torch.Tensor,
    n_group: int,
    n_topk_group: int,
    top_k: int,
    norm_top_k_prob: bool,
    expert_replica_routing_table: Optional[torch.Tensor] = None,
) -> None:
    """Compute top-k routing with sigmoid scores, optionally EPLB-remapped.

    Args:
        rt (Runtime): Native runtime handle.
        scores (torch.Tensor): Routing score tensor, shape ``[tokens, n_routed_experts]``,
            fp32 or bf16.
        indices (torch.Tensor): Identity helper, shape ``[n_routed_experts]``, int32
            (``0..N-1``, sort-key payload).
        bias (torch.Tensor): Per-expert e_score_correction_bias, shape
            ``[n_routed_experts]``, fp32.
        scale (float): Scale factor applied to scores.
        out_weights (torch.Tensor): Output top-k weight tensor, shape
            ``[tokens, n_routed_experts]`` (or ``[tokens, n_physical_experts]`` when
            ``expert_replica_routing_table`` is given), same dtype as ``scores`` (sparse,
            selected slots only).
        out_routing (torch.Tensor): Output routing bitmap, one bit per expert column of
            ``out_weights`` (BIT1; ``ceil(cols/8)`` bytes per row).
        n_group (int): Number of routing groups.
        n_topk_group (int): Number of groups participating in top-k.
        top_k (int): Number of experts selected per token.
        norm_top_k_prob (bool): Whether to normalize selected probabilities.
        expert_replica_routing_table (Optional[torch.Tensor]): EPLB logical→physical routing
            table ``[num_rows, n_routed_experts]`` int32 (see :func:`softmax_topk`).
            ``None`` = no remap.

    Returns:
        None: Output tensors are written in place.
    """
    ...

def sqrtsoftplus_hash_topk(
    rt: Runtime,
    scores: torch.Tensor,
    indices: torch.Tensor,
    bias: torch.Tensor,
    input_ids: torch.Tensor,
    tid2eid: torch.Tensor,
    out_weights: torch.Tensor,
    routing_map: torch.Tensor,
    scale: float,
    top_k: int,
    hash: bool,
    expert_replica_routing_table: Optional[torch.Tensor] = None,
) -> None:
    """Compute V4 MoE gate routing (the part below the matmul), sqrtsoftplus only.

    The caller feeds pre-activation ``scores`` (the ``F.linear`` output); this op does
    the sqrtsoftplus activation, top-k (or hash lookup), gather, normalize, scale.

    Two outputs: a sparse ``[M, n_routed_experts]`` weight row (only the top-k expert
    slots hold a value, rest 0) and a ``[M, n_routed_experts]`` BIT1 routing bitmap (one
    bit per selected expert). The dense top-k indices are internal and NOT a GM output.
    With ``expert_replica_routing_table`` both outputs become physical-slot-major at
    ``[M, n_routed_experts + num_redundant_experts]`` width.

    Args:
        rt (Runtime): Native runtime handle.
        scores (torch.Tensor): Pre-activation routing scores ``[M, n_routed_experts]``
            (bf16 or fp32).
        indices (torch.Tensor): Identity helper ``[n_routed_experts]`` int32 (``0..N-1``),
            used as the vbitsort sort-key payload in the non-hash top-k path.
        bias (torch.Tensor): Per-expert bias ``[n_routed_experts]`` fp32. Pass an empty
            tensor on hash layers (bias is unused there).
        input_ids (torch.Tensor): Token ids ``[M]`` int32. Only read when ``hash`` is True;
            pass an empty tensor on non-hash layers.
        tid2eid (torch.Tensor): Token-id->expert lookup table
            ``[vocab_size, n_activated_experts]`` int32. Only read when ``hash`` is True;
            pass an empty tensor on non-hash layers.
        scale (float): ``route_scale`` multiplier applied after normalization.
        out_weights (torch.Tensor): Output SPARSE weights ``[M, n_routed_experts]`` (or
            ``[M, n_physical_experts]`` with ``expert_replica_routing_table``; same dtype as
            ``scores``) — only the top-k selected experts hold a nonzero weight, the rest
            are 0.
        routing_map (torch.Tensor): Output routing bitmap (BIT1, one bit per expert column
            of ``out_weights``; ``ceil(cols/8)`` bytes per row).
        top_k (int): Number of experts selected per token (``n_activated_experts``).
        hash (bool): If True, route via ``tid2eid[input_ids]`` (first ``n_hash_layers``);
            else route via ``scores.topk``.
        expert_replica_routing_table (Optional[torch.Tensor]): EPLB logical→physical
            routing table ``[num_rows, n_routed_experts]`` int32 (see
            :func:`softmax_topk`). ``None`` = no remap.

    Returns:
        None: Output tensors are written in place.
    """
    ...

def topk(
    rt: Runtime,
    scores: torch.Tensor,
    indices: torch.Tensor,
    outIndices: torch.Tensor,
    query_lens: torch.Tensor,
    cached_lens: torch.Tensor,
    k: int,
) -> None:
    """Select top-k elements by scores in batches

    Args:
        rt (Runtime): Native runtime handle.
        scores (torch.Tensor): Score tensor, shape ``[batch, seq_len]``, bf16 or fp32.
            No-op when ``scores.shape[1] <= k``.
        indices (torch.Tensor): Identity index table, shape ``[max_seq_len]`` (1-D,
            shared by all batch rows), int32 (``0..max_seq_len-1``).
        outIndices (torch.Tensor): Output top-k index tensor, shape
            ``[sum(query_lens), k]`` int32 — one row per query token across the
            whole batch, written via a global row counter (``[batch, k]`` only
            when every query length is 1).
        query_lens (torch.Tensor): Vector of query lengths for each batch, shape ``[batch]``,
            int32 device (batch is taken from this tensor's shape[0]).
        cached_lens (torch.Tensor): Vector of cached KV lengths for each batch, shape
            ``[batch]``, int32 device.
        k (int): Number of experts selected per token (must be exactly 2048).

    Returns:
        None: Output tensors are written in place.
    """
    ...

def cast_up(rt: Runtime, in_: torch.Tensor, out: torch.Tensor) -> None:
    """Cast tensor values to a higher-precision type.

    Args:
        rt (Runtime): Native runtime handle.
        in_ (torch.Tensor): Input tensor, bf16, any shape.
        out (torch.Tensor): Output tensor, fp32, same numel as ``in_``.

    Returns:
        None: `out` is written in place.
    """
    ...

def cast_down(rt: Runtime, in_: torch.Tensor, out: torch.Tensor) -> None:
    """Cast tensor values to a lower-precision type (fp32 -> bf16).

    The kernel reads and writes a block-aligned footprint of
    ``ceil(numel/16)*16`` elements: the GM load rounds the fp32 read up to that
    many fp32 elements, and the GM write rounds the bf16 write up to that many
    bf16 elements. So when ``in_.numel()`` is not a multiple of 16 the caller
    must back both ``in_`` and ``out`` with storage of ``ceil(numel/16)*16``
    elements and pass views narrowed to ``numel``; the tail lanes past
    ``numel`` are still read and written.

    Args:
        rt (Runtime): Native runtime handle.
        in_ (torch.Tensor): Input tensor, fp32, any shape; its backing storage
            must cover ``ceil(numel/16)*16`` fp32 elements (the kernel reads the
            full block-aligned footprint, not just ``numel``).
        out (torch.Tensor): Output tensor, bf16; a view narrowed to ``numel``
            over storage of ``ceil(numel/16)*16`` bf16 elements (the kernel
            writes the full block-aligned footprint, not just ``numel``).

    Returns:
        None: `out` is written in place.
    """
    ...

def permutation(
    rt: Runtime,
    in_: torch.Tensor,
    routing: torch.Tensor,
    start: int,
    end: int,
    out: torch.Tensor,
    unp_idx: torch.Tensor,
    counts: torch.Tensor,
    *,
    scale_in: Optional[torch.Tensor] = None,
    scale_out: Optional[torch.Tensor] = None,
    expert_load: Optional[torch.Tensor] = None,
    record_flag: Optional[torch.Tensor] = None,
) -> None:
    """Permute token rows into expert-local layout, optionally recording EPLB expert load.

    Args:
        rt (Runtime): Native runtime handle.
        in_ (torch.Tensor): Input token tensor, shape ``[tokens, hidden]``. Element
            size is inferred from the dtype: bf16 (2 bytes, legacy) or int8 (1 byte,
            w8a8 dispatch quant-hoist path where rows are already quantized). When
            ``in_`` is int8, ``hidden`` must be a multiple of 32 (32B MTE row alignment).
        routing (torch.Tensor): Routing bitmap (BIT1 packed, e.g. int64), shape
            ``[tokens, ceil(n_experts/64)]``.
        start (int): Start expert index.
        end (int): End expert index.
        out (torch.Tensor): Permuted output tensor, shape ``[permuted_tokens, hidden]``,
            same dtype as ``in_``.
        unp_idx (torch.Tensor): Unpermutation index grid output, shape
            ``[n_experts, tokens + 1]``, int32: per expert ``e``, column ``t`` holds the
            row of token ``t`` within expert ``e``'s permuted segment; the final column
            holds each expert's segment start offset (exclusive prefix sum of counts);
            ``[0, 0]`` is overwritten with the total permuted token count (consumed by
            :func:`unpermutation`).
        counts (torch.Tensor): Per-expert count output, shape ``[n_routed_experts]``,
            int32 — indexed by absolute expert id (must be full-width even when
            ``start > 0``; experts outside ``[start, end)`` are written 0).
        scale_in (Optional[torch.Tensor]): Per-token scales, shape ``[tokens]``, float32.
            When provided, each token's scale is piggybacked to the same expert slot as
            its row so the downstream :func:`group_matmul_dequant` receives bit-identical
            inputs (per-token quant commutes with row permutation). ``None`` for the BF16
            path.
        scale_out (Optional[torch.Tensor]): Permuted scales, shape ``[permuted_tokens]``,
            float32. Must be provided when ``scale_in`` is. Ignored (``None``) on the BF16
            path.
        expert_load (Optional[torch.Tensor]): EPLB per-layer expert-load accumulation view
            (the upstream ``expert_load_view``), shape ``[n_experts]`` int32 matching
            ``counts``. When provided, the counts this op just computed are accumulated
            in place — ``expert_load[i] += counts[i] * record_flag`` — fused into the
            kernel's count phase (no extra launch or counts re-read). ``None`` disables
            recording.
        record_flag (Optional[torch.Tensor]): EPLB shared should-record flag, 1-element
            int32 or int8, read on device so captured graphs record exactly on
            controller-enabled steps. Paired with ``expert_load``: provide both or neither.

    Returns:
        None: Output tensors are written in place.
    """
    ...

def unpermutation(
    rt: Runtime,
    in_: torch.Tensor,
    routing: torch.Tensor,
    weights: torch.Tensor,
    start: int,
    end: int,
    out: torch.Tensor,
    unp_idx: torch.Tensor,
) -> None:
    """Restore original row order after expert routing.

    Args:
        rt (Runtime): Native runtime handle.
        in_ (torch.Tensor): Permuted input tensor, shape
            ``[max_expert_sorted, hidden]`` (the permuted buffer's capacity; rows are
            gathered via ``unp_idx``, so this need not equal the original token count),
            bf16.
        routing (torch.Tensor): Routing bitmap (BIT1 packed, e.g. int64), shape
            ``[tokens, ceil(n_experts/64)]``.
        weights (torch.Tensor): Per-token per-expert routing weight map, shape
            ``[tokens, n_experts]`` (full expert width), bf16 (when in/out are bf16) or
            fp32; entries for non-selected experts are ignored.
        start (int): Start expert index.
        end (int): End expert index.
        out (torch.Tensor): Unpermuted output tensor, shape ``[orig_tokens, hidden]``, bf16.
        unp_idx (torch.Tensor): Unpermutation index grid (from :func:`permutation`), shape
            ``[n_experts, tokens + 1]``, int32.

    Returns:
        None: `out` is written in place.
    """
    ...

def group_matmul(
    rt: Runtime,
    in_: torch.Tensor,
    weights: Sequence[torch.Tensor],
    scales: Sequence[torch.Tensor],
    counts: torch.Tensor,
    start: int,
    end: int,
    out_dim: int,
    in_dim: int,
    output: torch.Tensor,
    weight_nz: bool,
    transpose: bool,
) -> None:
    """Run grouped matmul for per-expert weights.

    Args:
        rt (Runtime): Native runtime handle.
        in_ (torch.Tensor): Input tensor, shape ``[sum_tokens, in_dim]``. Dtype combos
            (in, weight, out): bf16/bf16/bf16, fp16/fp16/fp16, fp32/fp32/fp32
            (transpose=False), int8/int8/fp16, int4/int4/fp16 (int32-packed int4
            activations/weights are auto-viewed as int4).
        weights (Sequence[torch.Tensor]): Per-group (per-expert) 2D weight tensors, each
            ``[out_dim, in_dim]`` (or transposed layout when ``transpose=True``); must
            share dtype.
        scales (Sequence[torch.Tensor]): Optional per-group deq-scale tensors (uint64
            TF32-packed fp32 pairs), one per group; length must equal ``counts.size(0)``
            when provided.
        counts (torch.Tensor): Per-group token count tensor, shape ``[num_experts]``, int32.
        start (int): Start group index.
        end (int): End group index.
        out_dim (int): Output dimension.
        in_dim (int): Input dimension.
        output (torch.Tensor): Output tensor, shape ``[sum_tokens, out_dim]``.
        weight_nz (bool): Deprecated: ignored (nz is auto-detected); will be removed.
        transpose (bool): Whether grouped weights are transposed.

    Returns:
        None: `output` is written in place.
    """
    ...

def softmax(rt: Runtime, x: torch.Tensor, calc_len: int, is_long: bool) -> None:
    """Apply softmax over the configured dimension.

    Args:
        rt (Runtime): Native runtime handle.
        x (torch.Tensor): Input/output tensor, shape ``[m, n]``, fp16 or bf16 (in-place).
        calc_len (int): Base softmax length; row ``i`` computes ``calc_len + i`` elements
            (causal/row-dependent), clamped to ``n``. Pass ``calc_len == n`` for full-width
            softmax on a single row (``m == 1``).
        is_long (bool): Whether to use the long-sequence kernel path.

    Returns:
        None: `x` is updated in place.
    """
    ...

def rope_complex(
    rt: Runtime,
    n_local_heads: int,
    step_dim: int,
    rope_dim: int,
    input_with_r: torch.Tensor,
    freqs: torch.Tensor,
    position: torch.Tensor,
    output: torch.Tensor,
    *,
    inverse: bool = False,
    out_interleaved: bool = False,
    min_position: int = 0,
    do_rotate: bool = False,
) -> None:
    """Apply complex-domain rotary embedding to the rope region, optionally scaling it.

    Only the rope region (last ``rope_dim`` elements of each head) is read, rotated, and
    written to ``output``; the nope region (the first ``step_dim - rope_dim`` elements) is
    never touched here. With ``do_rotate=True`` the rotated rope region is additionally
    scaled by ``1/sqrt(step_dim)`` in place on the FP32 stage before writeback — this is the
    rope-region half of ``rotate_activation`` (``x * x.size(-1)**-0.5`` with
    ``x.size(-1) == step_dim == head_dim``).

    Because the head is ``[nope | rope]`` and the scale is element-wise, scaling the whole
    head equals scaling the nope and rope regions independently by the same factor. So the
    caller completes ``rotate_activation`` on the whole head by scaling the nope region
    separately via :func:`muls` (in-place, partial-row, ``calc_offset=0``,
    ``calc_num=step_dim-rope_dim``). The output always has rope-region width.

    Args:
        rt (Runtime): Native runtime handle.
        n_local_heads (int): Number of local heads.
        step_dim (int): Per-step hidden dimension (== head_dim).
        rope_dim (int): Rotary dimension.
        input_with_r (torch.Tensor): Input tensor with real/imag layout, shape
            ``[tokens, n_local_heads*step_dim]``, fp16 or bf16.
        freqs (torch.Tensor): Rotary frequency table, shape ``[max_position, rope_dim/2]``
            complex64 (or equivalent real view ``[max_position, rope_dim]`` fp32). The
            kernel always reads it as float32 regardless of model dtype. Indexed by
            each token's ``position`` value
            (``freqs_ptr + position[token] * rope_dim``), so it must cover the full
            position range.
        position (torch.Tensor): Per-token position ids, shape ``[tokens]``, int64.
        output (torch.Tensor): Output tensor, rope-region slice, shape
            ``[tokens, n_local_heads*rope_dim]``. Model dtype. With ``do_rotate=True`` the
            values are scaled by ``1/sqrt(step_dim)``.
        inverse (bool): If True, apply the conjugate (reverse) rotation.
        out_interleaved (bool): If True, write the rope result interleaved
            ``[r0,i0,r1,i1,...]`` (matches torch ``view_as_real().flatten``);
            otherwise write the deinterleaved half layout
            ``[r0..r(half-1) | i0..i(half-1)]`` (MLA/DSA kv-cache convention).
        min_position (int): Rows whose ``position`` value is below ``min_position`` are
            skipped entirely (no load, no rotation, no writeback). Used by the DSA indexer
            to skip dense-attention query rows (``position < top_k``). Only active when no
            v-cache is written; forced to 0 on the cache path.
        do_rotate (bool): If True, scale the rope region by ``1/sqrt(step_dim)`` after rope
            (the rope-region half of ``rotate_activation``). The nope region must be scaled
            separately by the caller via :func:`muls`. A rope-only head
            (``step_dim == rope_dim``) needs no nope scaling.

    Returns:
        None: Output is produced in place according to kernel contract.
    """
    ...

def rope_complex_and_cache(
    rt: Runtime,
    n_local_heads: int,
    step_dim: int,
    rope_dim: int,
    offset: int,
    vdim: int,
    input_with_r: torch.Tensor,
    freqs: torch.Tensor,
    position: torch.Tensor,
    block_size: int,
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    *,
    out_interleaved: bool = False,
    do_rotate: bool = False,
) -> None:
    """Apply complex-domain rotary embedding and write the whole head into a paged vCache.

    Single-op test entry for the CXA kv path: loads the whole head ``[remain | rope]``
    into UB, rotates the rope region (last ``rope_dim`` elements), and writes the whole
    head back into ``v_cache`` at the slot given by ``slot_mapping``. With ``do_rotate=True``
    additionally applies ``x * 1/sqrt(vdim)`` to the whole head after rope and before the
    cache write (scale derived internally; only fires on the fullHeadLoad path, i.e. remain > 0).

    Args:
        rt (Runtime): Native runtime handle.
        n_local_heads (int): Number of local heads; asserted 1 in cache mode.
        step_dim (int): Full head dimension (input width).
        rope_dim (int): Rotary dimension (even).
        offset (int): Rope region start within the head, ``step_dim - rope_dim``.
        vdim (int): Per-slot head width in vCache.
        input_with_r (torch.Tensor): Input head, shape ``[num_tokens, n_local_heads, step_dim]``,
            fp16 or bf16.
        freqs (torch.Tensor): Complex frequency table, shape ``[max_pos, rope_dim]`` fp32.
        position (torch.Tensor): Per-token position ids, shape ``[num_tokens]`` int64.
        block_size (int): vCache block size.
        v_cache (torch.Tensor): Paged vCache, shape ``[num_blocks, block_size, n_local_heads, vdim]``.
        slot_mapping (torch.Tensor): Flat slot index per token, shape ``[num_tokens]`` int32.
        out_interleaved (bool): If True, write the rope result interleaved ``[r0,i0,r1,i1,...]``;
            otherwise the deinterleaved half layout ``[r0..r(half-1) | i0..i(half-1)]``.
        do_rotate (bool): If True, scale the whole head by ``1/sqrt(vdim)`` after rope.

    Returns:
        None: v_cache is written in place; the input tensor is NOT written back.
    """
    ...

def mla_cache_c8(
    rt: Runtime,
    latent: torch.Tensor,
    pe: torch.Tensor,
    slot_mapping: torch.Tensor,
    cache: torch.Tensor,
) -> None:
    """Quantize BF16 latent[T,D] in groups of 128 and scatter packed SFA-C8 rows.

    Each INT8[B,S,1,D+2*R+4*(D/128)] row holds D INT8 values, R BF16 RoPE
    values and D/128 FP32 scales, in byte order. D and R must be positive
    multiples of 128 and 16 respectively.
    ``pe`` is BF16[T,R]; ``slot_mapping`` is INT32[T], with -1 entries skipped.
    Inputs are already normalized/rotated. Active destination slots must be distinct.
    """

def mla_prepare(
    rt: Runtime,
    attn_qkvc: torch.Tensor,
    q_norm: torch.Tensor,
    q_norm_bias: torch.Tensor,
    attn_norm_qc: torch.Tensor,
    kv_norm: torch.Tensor,
    kv_norm_bias: torch.Tensor,
    attn_norm_kvc: torch.Tensor,
    freqs: torch.Tensor,
    position: torch.Tensor,
    q_lora_rank: int,
    kv_lora_rank: int,
    rope_head_dim: int,
    block_size: int,
    k_cache: torch.Tensor,
    pe_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    norm_eps: float,
    k_scale_cache: Optional[torch.Tensor] = None,
) -> None:
    """Fused MLA prepare: two RMSNorm passes followed by rope_complex_and_cache.

    SFA-C8 writes packed INT8 rows (see :func:`mla_cache_c8`). Pass an empty
    ``pe_cache`` and omit ``k_scale_cache``.
    The supplied ``norm_eps`` is unchanged.
    SFA-C8 requires a positive ``rope_head_dim`` divisible by 16.

    Args:
        rt (Runtime): Native runtime handle.
        attn_qkvc (torch.Tensor): Concatenated [q_lora_rank | kv_lora_rank | rope_head_dim]
            per token, shape ``[tokens, q_lora_rank + kv_lora_rank + rope_head_dim]``,
            fp16 or bf16. Read-only input, left unchanged: the rotated pe goes to
            pe_cache only.
        q_norm (torch.Tensor): RMSNorm weight for the q-lora slice, shape
            ``[q_lora_rank]``, model dtype.
        q_norm_bias (torch.Tensor): RMSNorm bias for the q-lora slice, shape
            ``[q_lora_rank]``, model dtype.
        attn_norm_qc (torch.Tensor): Output RMSNormed q-lora slice, shape
            ``[tokens, q_lora_rank]``, model dtype.
        kv_norm (torch.Tensor): RMSNorm weight for the kv-lora slice, shape
            ``[kv_lora_rank]``, model dtype.
        kv_norm_bias (torch.Tensor): RMSNorm bias for the kv-lora slice, shape
            ``[kv_lora_rank]``, model dtype.
        attn_norm_kvc (torch.Tensor): Output RMSNormed kv-lora slice, shape
            ``[tokens, kv_lora_rank]``, model dtype; also used as the `key` written into
            k_cache.
        freqs (torch.Tensor): Precomputed rotary freqs_cis (complex pairs, real view
            interleaved [cos0, sin0, cos1, sin1, ...]), shape
            ``[max_position, rope_head_dim/2]`` complex64 (or equivalent real view
            ``[max_position, rope_head_dim]`` fp32). The kernel always reads it as
            float32 regardless of model dtype; indexed by each
            token's ``position`` value, so it must cover the full position range.
        position (torch.Tensor): Per-token position ids (int64), shape ``[tokens]``.
        q_lora_rank (int): q-lora rank dimension.
        kv_lora_rank (int): kv-lora rank dimension.
        rope_head_dim (int): Rotary head dimension.
        block_size (int): Paged kv-cache block size; 0 disables cache writes.
        k_cache (torch.Tensor): Output paged k-cache, shape
            ``[num_blocks, block_size, 1, kv_lora_rank]``, model dtype.
        pe_cache (torch.Tensor): Output paged pe-cache (RoPE'd rope slice), shape
            ``[num_blocks, block_size, 1, rope_head_dim]``, model dtype.
        slot_mapping (torch.Tensor): Per-token paged-cache slot mapping, shape
            ``[tokens]``, int32.
        norm_eps (float): RMSNorm epsilon.

    Returns:
        None: Outputs are written in place into attn_norm_qc, attn_norm_kvc, k_cache, and pe_cache.
    """
    ...

def indexer_prepare(
    rt: Runtime,
    kw: torch.Tensor,
    k_norm: torch.Tensor,
    k_norm_bias: torch.Tensor,
    freqs: torch.Tensor,
    position: torch.Tensor,
    index_head_dim: int,
    index_n_heads: int,
    rope_head_dim: int,
    block_size: int,
    index_k_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    norm_eps: float,
    q: torch.Tensor,
    scale: float,
    top_k: int,
    is_long: bool,
    *,
    k_scale_cache: Optional[torch.Tensor] = None,
    q8: Optional[torch.Tensor] = None,
    q_scale: Optional[torch.Tensor] = None,
    scaled_weights: Optional[torch.Tensor] = None,
) -> None:
    """Fused DSA indexer prepare: LayerNorm + rope_complex_and_cache, optional rope_complex(q) + muls(kw).

    C8 writes INT8 ``index_k_cache`` and FP16 ``k_scale_cache``.
    Long mode also writes INT8 ``q8`` and FP16 ``q_scale`` / ``scaled_weights``.
    ``scaled_weights`` contains head weights multiplied by Q scale.
    C8 uses ``norm_eps``, ignores ``scale``, and leaves ``kw``/``q`` unchanged.

    Floating-point path:

    Always runs:
      * LayerNorm over ``kw[:, :index_head_dim]`` (in place).
      * rope_complex_and_cache on ``kw[:, :index_head_dim+index_n_heads]`` writing the
        rotary slice of ``kw`` and scattering ``index_head_dim`` slice into ``index_k_cache``.

    When ``is_long`` is true, additionally runs:
      * rope_complex on ``q`` (``index_n_heads`` heads, each ``index_head_dim`` wide), in place.
      * muls on ``kw[:, index_head_dim:index_head_dim+index_n_heads]`` by ``scale`` (in place).

    Args:
        rt (Runtime): Native runtime handle.
        kw (torch.Tensor): ``[token_num, index_head_dim + index_n_heads]`` per token, fp16
            or bf16 (norm/rope/muls slices written in place). The row width must be
            a multiple of 16 elements (32B); the host rejects otherwise.
        k_norm (torch.Tensor): LayerNorm weight ``[index_head_dim]``, model dtype or fp32.
        k_norm_bias (torch.Tensor): LayerNorm bias ``[index_head_dim]``, model dtype or fp32.
        freqs (torch.Tensor): Precomputed rotary freqs_cis (TTTWWW layout), shape
            ``[max_position, rope_head_dim/2]`` complex64 (or equivalent real view
            ``[max_position, rope_head_dim]`` fp32). The kernel always reads it as
            float32 regardless of model dtype; indexed by each
            token's ``position`` value, so it must cover the full position range.
        position (torch.Tensor): Per-token position ids (int64), shape ``[token_num]``.
        index_head_dim (int): Indexer head dimension.
        index_n_heads (int): Indexer head count (also the muls width).
        rope_head_dim (int): Rotary head dimension.
        block_size (int): Paged k-cache block size; 0 disables cache writes.
        index_k_cache (torch.Tensor): Output paged indexer k-cache, shape
            ``[num_blocks, block_size, 1, index_head_dim]``, model dtype.
        slot_mapping (torch.Tensor): Per-token paged-cache slot mapping (int32), shape
            ``[token_num]``.
        norm_eps (float): LayerNorm epsilon.
        q (torch.Tensor): ``[token_num, index_n_heads * index_head_dim]`` query tensor, model
            dtype; only touched when ``is_long`` is true. The rotary slice is written in place.
        scale (float): Scalar applied to ``kw[:, index_head_dim:]`` when ``is_long`` is true.
        top_k (int): Number of top-k tokens to select in the indexer/sparse attention.
        is_long (bool): Whether to run the rope_complex(q) + muls(kw) tail.

    Returns:
        None: ``kw`` (norm+rope slices, optional muls slice), ``index_k_cache``, and (when
        ``is_long``) the rotary slice of ``q`` are written in place.
    """
    ...

def indexer_k_cache_c8(
    rt: Runtime,
    k: torch.Tensor,
    k_norm: torch.Tensor,
    k_norm_bias: torch.Tensor,
    freqs: torch.Tensor,
    position: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_cache: torch.Tensor,
    scale_cache: torch.Tensor,
    *,
    norm_eps: float = 1e-6,
) -> None:
    """Prepare C8 indexer keys and write keys and scales to cache.

    Shares the C8 kernel with :func:`indexer_prepare`, with Q processing disabled.
    Use contiguous tensors on rt's NPU and non-aliasing outputs.
    Synchronize input producers before calling; this binding synchronizes on return.

    Args:
        rt (Runtime): Native runtime handle.
        k (torch.Tensor): Projected keys ``[tokens, stride]``, bf16; stride >= 128,
            only the first 128 columns are used.
        k_norm (torch.Tensor): LayerNorm weight ``[128]``, fp32.
        k_norm_bias (torch.Tensor): LayerNorm bias ``[128]``, fp32.
        freqs (torch.Tensor): Rotary frequencies: bf16/fp32 ``[P,64]``,
            fp32 ``[P,32,2]``, or complex64 ``[P,32]``.
        position (torch.Tensor): Position ids ``[tokens]``, int64.
        slot_mapping (torch.Tensor): Cache slots ``[tokens]``, int32;
            valid slots must be unique, and -1 skips both cache writes.
        k_cache (torch.Tensor): Output key cache ``[blocks, block_size, 1, 128]``, int8.
        scale_cache (torch.Tensor): Output per-key scales
            ``[blocks, block_size, 1, 1]``, fp16.
        norm_eps (float): LayerNorm epsilon. Defaults to 1e-6.

    Returns:
        None: Caches are written in place; inputs and unwritten slots are unchanged.
    """
    ...

def quant_cache_c8(
    rt: Runtime,
    x: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_cache: torch.Tensor,
    k_scale_cache: torch.Tensor,
    block_size: int,
) -> None:
    """Quantize bf16 rows into paged int8 keys plus fp16 per-slot scales.

    C8 cache writer for the compressor path: rows are the compressor's
    post-norm/post-rope ``weightedSum``. Quantization matches
    :func:`indexer_k_cache_c8` (scale = absmax(row)/127 as fp16,
    int8 = round_nearest(x * 127/absmax); zero rows give zeros with a zero
    scale), so caches written by either op are interchangeable. Use contiguous
    tensors on rt's NPU. Synchronize the row producer before calling; this
    binding synchronizes on return.

    Slot addressing is block-strided: ``slot = block * block_size + offset``
    puts the int8 row at ``block * k_cache.stride(0) + offset * dim`` and the
    fp16 scale at ``block * k_scale_cache.stride(0) + offset`` — DSV4's vllm
    pool packs K and scales into one page, while a contiguous (dense) pool
    degenerates to flat addressing.

    Args:
        rt (Runtime): Native runtime handle.
        x (torch.Tensor): Rows ``[rows, dim]``, bf16; dim a multiple of 64,
            at most 4096.
        slot_mapping (torch.Tensor): Flat cache slots ``[rows]``, int32;
            -1 or slots at/above capacity skip both cache writes.
        k_cache (torch.Tensor): Output key cache, int8. A paged pool
            ``[blocks, block_size, (1,) dim]`` may be pitched (stride(0) is
            the per-block pitch; rows contiguous inside a block); a flat pool
            (``[capacity, dim]`` or ``[capacity * dim]``) must be contiguous
            and degenerates to one synthetic block per ``block_size`` rows.
        k_scale_cache (torch.Tensor): Output per-slot scales, fp16. A paged
            pool ``[blocks, block_size, (1,) 1]`` may be pitched; a flat
            ``[capacity]`` pool must be contiguous.
        block_size (int): Cache rows per block; must divide the capacity
            (``k_scale_cache.numel()``).

    Returns:
        None: Caches are written in place; inputs and unwritten slots are
        unchanged.
    """
    ...

def quant_q_c8(
    rt: Runtime,
    q: torch.Tensor,
    head_weight: torch.Tensor,
    q8: torch.Tensor,
    scaled_weights: torch.Tensor,
    rotate_scale: float,
) -> None:
    """Quantize the rope'd indexer Q to int8 plus fused fp16 scaled weights.

    C8 query quantizer for the V4 indexer path: ``q`` holds the rope'd but
    NOT rotate_activation'd Q (the caller ropes with doRotate=false and skips
    the nope-region Muls). Each row quantizes with the
    :func:`indexer_k_cache_c8` semantics (int8 = round_nearest(x * 127/absmax);
    zero rows give zeros), and the uniform rotate factor is folded into the
    de-scale instead of the data: ``scaled_weights[r] = fp16(head_weight[r] *
    absmax(r) * rotate_scale / 127)``. Row ``r`` is
    ``(token, head) = (r // heads, r % heads)``; ``q8``, ``head_weight`` and
    ``scaled_weights`` all use that flat order (topk's int8 branch reads them
    exactly this way). Use contiguous tensors on rt's NPU; synchronize the
    rope producer before calling. This binding synchronizes on return.

    Args:
        rt (Runtime): Native runtime handle.
        q (torch.Tensor): Roped Q rows ``[rows, dim]``, bf16; dim a multiple
            of 64, at most 4096.
        head_weight (torch.Tensor): Per-(token, head) projection weights
            ``[rows]``, bf16 (weights_proj output, already scaled by the
            indexer score scale).
        q8 (torch.Tensor): Output quantized Q ``[rows, dim]``, int8.
        scaled_weights (torch.Tensor): Output fused de-scale weights
            ``[rows]``, fp16 — pass as topk's ``weight`` input.
        rotate_scale (float): rotate_activation factor folded into
            ``scaled_weights`` (1/sqrt(head_dim) for V4; 1.0 for pure
            quantization).

    Returns:
        None: ``q8`` and ``scaled_weights`` are written in place; inputs are
        unchanged.
    """
    ...

def compressor(
    rt: Runtime,
    kv: torch.Tensor,
    score: torch.Tensor,
    *,
    ape: Optional[torch.Tensor] = None,
    norm: Optional[torch.Tensor] = None,
    freqs: Optional[torch.Tensor] = None,
    weighted_sum: torch.Tensor,
    query_start_loc: torch.Tensor,
    query_lens: torch.Tensor,
    cached_lens: Optional[torch.Tensor] = None,
    batch: int,
    n_total_blocks: int,
    ratio: int,
    overlap: int,
    head_dim: int,
    rope_head_dim: int,
    norm_eps: float,
    compress_kv: Optional[torch.Tensor] = None,
    compress_positions: torch.Tensor,
    compress_slot_mapping: torch.Tensor,
    compress_block_size: int,
    state: Optional[torch.Tensor] = None,
    state_slot_mapping: Optional[torch.Tensor] = None,
    state_block_table: Optional[torch.Tensor] = None,
    state_block_size: int,
    do_rotate: bool = False,
) -> None:
    """DeepSeek-V4 KV Compressor fused op (multi-batch): overlap + softmax-gated
    weighted sum + RMSNorm + rope + cache write.

    Consumes the post-GEMM fp32 outputs ``kv`` (``wkv(x)``) and ``score``
    (``wgate(x)``) and, in one launch, fuses the tail of ``Compressor.forward``
    after the two matmuls. The batched-token stream is partitioned per request
    via ``query_start_loc``/``query_lens`` (prefix-sum ``[batch]`` or
    ``[batch+1]`` int32; the host validates ``numel >= batch`` and the kernel
    reads only the first ``batch`` entries, so v2 cu_seqlens layouts are
    accepted). Each
    compressed block belongs to one request; overlap left-shift never crosses a
    request boundary.

      Prefill (``n_total_blocks > 0``):
        * ``overlap == 1``: assemble ``2*ratio`` head_dim vectors per compressed
          block (front half = previous block's first half left-shifted, back half
          = current block's second half), else ``ratio`` vectors per block. The
          request-local block 0 pads front-half with 0/-inf.
        * per-channel softmax over the ``cnt`` axis, weighted sum of ``kv`` ->
          one ``head_dim`` weightedSum vector per block (written to ``weightedSum``); per-block
          position/slot gathered into ``compress_positions``/``compress_slot_mapping``.
        * in-place RMSNorm of ``weightedSum`` (skipped when ``norm`` is None).
        * rotary on the last ``rope_head_dim`` dims + scatter into paged
          ``compress_kv`` via ``compress_slot_mapping``.

      Decode: the unified block count ``((cached+qlen)/ratio) - (cached/ratio)``
      is 1 on a decode compress step (``qlen==1``, ``cached % ratio == ratio-1``)
      and 0 otherwise, so decode flows through the same assemble/pool/norm/rotate
      path as prefill. On a compress step the window's ``ratio-1`` history rows
      are read from ``state`` (absolute position < cached) and the new token from
      ``kv``; the new token is also spilled to ``state`` so the next step's
      front-half can read it. Non-compress decode steps yield 0 blocks and only
      spill their token to state.

      Mixed prefill+decode in one launch: the single compress pass walks requests
      in batch order, emitting each request's completed blocks into
      ``weightedSum`` at a running ``totalBlockIdx`` (matching the host-built
      ``compress_positions``/``compress_slot_mapping`` order). A single norm+rope tail
      then runs over the full ``[0, n_total_blocks)`` range.

      With ``do_rotate=True``, after rotary and before the cache write each
      compressed block's whole head is scaled by ``1/sqrt(head_dim)`` (degraded
      Hadamard, mirroring ``deepseek_v4.py``'s ``rotate_activation``). The scale
      is derived internally; the caller only toggles ``do_rotate``.

    Cores stride over the global block index with ``totalBlockIdx % block_num ==
    block_idx`` (cf. indexer_scores.h), and the norm/rope tail strides the same
    space (``tok = block_idx; tok < N; tok += block_num``), so the same core
    pools and norm/rope-s a given row — no cross-core sync between pool and
    norm/rope.

    Args:
        rt (Runtime): Native runtime handle.
        kv (torch.Tensor): Input ``[batchedTokens, (1+overlap)*head_dim]`` fp32 — the
            upstream ``wkv(x)`` GEMM output (value projection of tokens).
        score (torch.Tensor): Input ``[batchedTokens, (1+overlap)*head_dim]`` fp32 — the
            upstream ``wgate(x)`` GEMM output (softmax gate scores of tokens).
        weighted_sum (torch.Tensor): Scratch ``[n_total_blocks, head_dim]`` buffer
            (dtype must match ``compress_kv`` when it is given — bf16/fp16/fp32;
            bf16/fp16 when ``compress_kv`` is None). Written in place.
        compress_positions (torch.Tensor): ``[n_total_blocks]`` int64 -- rope
            position of each compressed block's first token (COMPRESSED-token
            space). Filled on host by the caller as
            ``bStart = (cached // ratio + j) * ratio`` per block.
        compress_slot_mapping (torch.Tensor): ``[n_total_blocks]`` int32 -- physical
            slot of each compressed block in ``compress_kv`` (COMPRESSED-block
            space: ``b * compRowsStridePerReq + cached // ratio + j``). Filled on
            host by the caller.
        query_start_loc (torch.Tensor): ``[batch]`` or ``[batch+1]`` (v2
            cu_seqlens) int32 prefix-sum token offsets; only the first ``batch``
            entries are read.
        query_lens (torch.Tensor): ``[batch]`` int32 per-request query lengths.
        batch (int): Number of requests.
        n_total_blocks (int): ``sum_b(((cached_b + qlen_b) // ratio) -
            (cached_b // ratio))`` — the unified block count completed by this
            launch. 0 on a non-compress decode step.
        ratio (int): Compression ratio (2, 4 or 128).
        overlap (int): 1 for the overlap_transform path (ratio==4), else 0.
        head_dim (int): Per-head dimension (512).
        rope_head_dim (int): Rotary dimension applied to the last dims (64).
        norm_eps (float): RMSNorm epsilon.
        compress_kv (Optional[torch.Tensor]): Output paged compressed KV cache
            ``[blocks, compress_block_size, 1, head_dim]`` (bf16/fp16/fp32; the
            kernel instantiation follows this dtype and its write side treats
            ``weighted_sum`` the same way, so ``weighted_sum.dtype`` must match
            — fp32 requires an fp32 ``weighted_sum``, else the host rejects
            the pairing). None switches to C8 mode: the rope tail writes
            ``weighted_sum`` in place (no cache scatter) so the caller can
            quantize it with :func:`quant_cache_c8`; the rotate scale is left
            out (the per-row quant scale absorbs it).
        compress_block_size (int): ``compress_kv`` paged-cache block size.
        state_block_size (int): ``state`` paged-cache block size.
        ape (Optional[torch.Tensor]): ``[ratio, (1+overlap)*head_dim]`` additive
            position bias; None skips the bias add.
        norm (Optional[torch.Tensor]): ``[head_dim]`` RMSNorm weight; None skips
            the norm pass.
        freqs (Optional[torch.Tensor]): Precomputed rotary freqs_cis table; None
            skips rope + the ``compress_kv`` cache write.
        cached_lens (Optional[torch.Tensor]): ``[batch]`` int32 per-request cached
            length (decode only).
        state (Optional[torch.Tensor]): streaming state cache
            ``[blocks, state_block_size, 1, 2*(1+overlap)*head_dim]`` fp32; on
            prefill the remainder tokens (and overlap's last full window) are
            spilled into it, on decode it holds the rolling window.
        state_slot_mapping (Optional[torch.Tensor]): per-token paged-cache slot
            for ``state`` (int32). Required when ``state`` is given; the kernel
            gathers each token's state slot from it.
        state_block_table (Optional[torch.Tensor]): ``[batch, maxStateBlocks]``
            int32 block table for ``state``; used to resolve each slot's physical
            block. Required when ``state`` is given.
        do_rotate (bool): If True, scale each compressed block's whole head by
            ``1/sqrt(head_dim)`` after rotary and before the cache write (scale
            derived internally).

    Returns:
        None: ``weightedSum``, ``compress_kv`` and ``state`` are written in place.
    """
    ...

def compressor_slot(
    rt: Runtime,
    kv_block_table: torch.Tensor,
    cached_lens: torch.Tensor,
    q_lens: torch.Tensor,
    out_slots: torch.Tensor,
    batch: int,
    ratio: int,
    storage_bs: int,
) -> None:
    """FLAT compressed-slot derivation kernel: per request ``b`` and
    compressed row ``j`` (``compressedPos = cachedLen/ratio + j``), writes

        slot = block_table[b][compressedPos / storageBs] * storageBs
               + compressedPos % storageBs

    with the aclnnCompressorMetadata sentinel semantics (physical block id <= 0
    -> -1). ``out_slots[:total]`` is filled where ``total`` is the host-side
    ``sum(((cached + qlen) // ratio) - (cached // ratio))``; rows beyond the
    launch's count stay untouched. Production consumers get the derivation
    inside PrepareAttn — this binding exists for unit testing the kernel
    against a torch reference.
    """
    ...

def quant(
    rt: Runtime,
    x: torch.Tensor,
    scale_reciprocal: torch.Tensor,
    offset: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """Quantize tensor using explicit reciprocal scale and offset.

    Args:
        rt (Runtime): Native runtime handle.
        x (torch.Tensor): Input tensor, shape ``[m, n]``, bf16.
        scale_reciprocal (torch.Tensor): Reciprocal scale tensor, shape ``[n]``
            (per-column), bf16 (read as bf16 by the kernel; fp32 is not supported).
        offset (torch.Tensor): Quantization offset tensor, shape ``[n]``, bf16
            (same layout and dtype as the scale).
        out (torch.Tensor): Quantized output tensor, shape ``[m, n]``, int8
            (``int8(x*scale + offset)``).

    Returns:
        None: `out` is written in place.
    """
    ...

def quant_dynamic(rt: Runtime, x: torch.Tensor, scale: torch.Tensor, out: torch.Tensor) -> None:
    """Dynamically quantize tensor values and emit scale.

    Args:
        rt (Runtime): Native runtime handle.
        x (torch.Tensor): Input tensor, shape ``[m, n]``, bf16.
        scale (torch.Tensor): Output dynamic per-token scale, shape ``[m]``, fp32.
        out (torch.Tensor): Quantized output tensor, shape ``[m, n]``, int8.

    Returns:
        None: `scale` and `out` are written in place.
    """
    ...

def quant_dynamic_mx(rt: Runtime, x: torch.Tensor, scale: torch.Tensor, out: torch.Tensor) -> None:
    """MXFP8 dynamic activation quant: one e8m0 scale byte per (row, 32-element group).

    CEIL scale algorithm, ``e = ceil(log2(absmax/448))``; fp8 e4m3 output (dav_3510 only).

    Args:
        rt (Runtime): Native runtime handle.
        x (torch.Tensor): Input tensor, shape ``[m, k]``, fp16 or bf16; ``k`` must be a
            multiple of 64 (pair-packed scale rows).
        scale (torch.Tensor): Output e8m0 scale bytes, shape ``[m, k/32]``, uint8.
        out (torch.Tensor): Quantized output tensor, shape ``[m, k]``, fp8 e4m3.

    Returns:
        None: `scale` and `out` are written in place.
    """
    ...

def matmul_dequant(
    rt: Runtime,
    x: torch.Tensor,
    y: torch.Tensor,
    bias: torch.Tensor,
    deq_scale: torch.Tensor,
    z: torch.Tensor,
    *,
    weight_nz: bool = False,
    transpose: bool = False,
) -> None:
    """Matmul on quantized weights with dequantization.

    When ``x`` and ``y`` are both int32, they are viewed to INT4 (packed
    nibbles) before dispatch and the int4 matmul kernel runs.

    Args:
        rt (Runtime): Native runtime handle.
        x (torch.Tensor): Left matrix, shape ``[m, k]``, int8 (or int32-packed
            int4).
        y (torch.Tensor): Quantized right matrix, shape ``[n, k]`` (transpose=False) or
            ``[k, n]`` (transpose=True), int8 (or int32-packed int4).
        bias (torch.Tensor): Quantization bias, shape ``[n]``, int32. Required
            positional argument; pass an empty tensor to skip.
        deq_scale (torch.Tensor): Weight dequantization scale, flat ``[2*n]``, fp32
            (uint64 TF32-packed pairs).
        z (torch.Tensor): Output matrix, shape ``[m, n]``, fp16.
        weight_nz (bool): Deprecated: ignored (nz is auto-detected); will be removed.
        transpose (bool): Whether to transpose the right matrix.

    Returns:
        None: `z` is written in place.
    """
    ...

def fused_quant_matmul_dequant(
    rt: Runtime,
    x: torch.Tensor,
    *,
    quant_scale_rec: Optional[torch.Tensor] = None,
    quant_offset: Optional[torch.Tensor] = None,
    weight: torch.Tensor,
    out: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    deq_scale: Optional[torch.Tensor] = None,
    x_quant: torch.Tensor,
    out_scale: Optional[torch.Tensor] = None,
    num: Optional[torch.Tensor] = None,
    dyn_quant: bool,
    weight_nz: bool = False,
    transpose: bool = False,
) -> None:
    """Fused W8A8 dense pipeline: quant -> matmul -> dequant in one launch.

    The AIV side quantizes BF16 activation to INT8 (static per-channel when
    ``quant_scale_rec``/``quant_offset`` are given, or dynamic per-token when
    ``dyn_quant`` is true), the AIC side runs the INT8 matmul (FixPipe
    dequantizes to FP16 via ``deq_scale``), and the AIV side dequantizes the
    result back to BF16. Compared to ``matmul_dequant`` (input already INT8),
    this absorbs the upstream quantization kernel. ``x_quant``/``out_scale``
    are host-allocated workspaces; ``num`` shrinks the dequant row range for
    dynamic token counts.

    Note: the C++ binding interleaves defaulted and required arguments; the stub
    expresses this exactly via keyword-only parameters (``*``), which Python
    requires to mix defaults and required arguments. Keyword calls bind
    identically to the C++ parameter order.

    Args:
        rt (Runtime): Native runtime handle.
        x (torch.Tensor): Activation, shape ``[m, k]``, bfloat16.
        quant_scale_rec (Optional[torch.Tensor]): Static per-channel scale
            reciprocal, shape ``[k]``, bfloat16; omit in dynamic mode.
        quant_offset (Optional[torch.Tensor]): Static per-channel offset,
            shape ``[k]``, bfloat16; omit in dynamic mode.
        weight (torch.Tensor): Quantized weight, shape ``[n, k]`` (or
            transposed/NZ per ``transpose``), int8.
        out (torch.Tensor): Output, shape ``[m, n]``, bfloat16 (written in place).
        bias (Optional[torch.Tensor]): Matmul bias, shape ``[n]``, int32; pass an
            empty tensor (or omit) to skip.
        deq_scale (Optional[torch.Tensor]): Weight dequantization scale, flat
            ``[2*n]`` fp32 (uint64 TF32-packed pairs); pass an empty tensor (or
            omit) to skip.
        x_quant (torch.Tensor): Quantized activation workspace, shape ``[m, k]``,
            int8 (AIV writes, AIC reads).
        out_scale (Optional[torch.Tensor]): Dynamic per-token scale workspace,
            shape ``[m]`` fp32; omit in static mode.
        num (Optional[torch.Tensor]): Dynamic token count, shape ``[1]`` uint32.
        dyn_quant (bool): True = dynamic per-token; False = static per-channel.
        weight_nz (bool): Deprecated: ignored (nz is auto-detected); will be removed.
        transpose (bool): Whether to transpose the weight.

    Returns:
        None: ``out`` is written in place.
    """
    ...

def msd_merge_dequant(
    rt: Runtime,
    y_merged: torch.Tensor,
    scale_biases: Sequence[torch.Tensor],
    counts: torch.Tensor,
    per_token_scale: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """Merge MSD (W4A8) row-merged int8 result and per-token dequantize.

    Used by the MSD W4A8 MoE post-stage to turn a mid-stage row-merged result
    into the final BF16 output. ``y_merged`` packs two halves of a 4-bit weight
    matmul in an interleaved row layout: token ``r``'s low-nibble row is
    ``2*r`` and its high-nibble row is ``2*r + 1`` (each in int8 form). The
    kernel reconstructs the full value ``Y_high * 16 + Y_low``, compensates
    the low-nibble ``-8`` bias, adds a per-column ``scale_bias``, and scales
    by a per-token ``per_token_scale``::

        Y = (Y_high * 16 + Y_low + scale_bias) * perTokenScale

    Args:
        rt (Runtime): Native runtime handle.
        y_merged (torch.Tensor): Row-merged int8 mid-stage result, shape
            ``[2*m, n]`` (float16). Row ``2*r`` is the low nibble and row
            ``2*r + 1`` the high nibble of token ``r``.
        scale_biases (Sequence[torch.Tensor]): Per-expert per-column bias added
            after merge, one ``[n]`` fp32 tensor per expert (length must equal
            ``counts.size(0)``). Each entry is the per-channel scale_bias
            (``= 8 × Σ_k W_int4[k] × deq_scale[k]``) consumed by the merge step.
        counts (torch.Tensor): Per-expert merged row counts, shape
            ``[num_experts]``, int32 (read as uint32 by the kernel).
        per_token_scale (torch.Tensor): Per-token dequantization scale, shape
            ``[m]`` (float32).
        out (torch.Tensor): Output tensor, shape ``[m, n]`` (bfloat16).

    Returns:
        None: `out` is written in place.

    Raises:
        RuntimeError: If dtypes/shapes are unsupported
            (requires ``y_merged`` float16, ``scale_biases``/``per_token_scale``
            float32, ``out`` bfloat16, and ``y_merged.shape[0]`` even), or if
            ``n`` (``y_merged.shape[1]``) exceeds
            ``MSD_MERGE_DEQUANT_MAX_N`` (8064 on the 192KB C220 UB / 10496 on
            the 248KB C310 one): the kernel processes a whole row in
            UB at 24 bytes/element with no N-tiling, so wider rows are
            rejected by the host (``XliteOpMSDMergeDequant`` in
            ``csrc/op.cpp``).
    """
    ...

def fusion_operator_matmul_dequant_pipeline(
    rt: Runtime,
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    bias: torch.Tensor,
    deq_scale: torch.Tensor,
    *,
    weight_nz: bool = False,
    transpose: bool = False,
    out_scale: torch.Tensor,
    num: torch.Tensor,
) -> None:
    """Matmul on quantized weights with fused tile-pipeline dequantization.

    Single mixed AIC/AIV kernel computing the W8A8 matmul (int8 x int8,
    int32 accumulate) plus weight-scale dequantization on the cube fixpipe,
    then converting the fp16 intermediate to bf16 with an optional per-token
    scale on the vector cores. Equivalent to ``matmul_dequant`` followed by
    ``dequant``, but the two stages overlap across cores inside one kernel::

        Y = (x @ weight^T + bias) * deq_scale * out_scale[:, None]

    Note: the C++ binding defaults ``weight_nz``/``transpose`` but requires
    ``out_scale``/``num`` after them; the stub expresses this exactly via
    keyword-only parameters (``*``), which Python requires to mix defaults and
    required arguments. Keyword calls bind identically to the C++ parameter
    order.

    Args:
        rt (Runtime): Native runtime handle.
        x (torch.Tensor): Already-quantized activation matrix, shape
            ``[m, k]``, int8.
        weight (torch.Tensor): Quantized weight matrix, shape ``[n, k]``
            (transpose=False) or ``[k, n]`` (transpose=True), int8.
        out (torch.Tensor): Output tensor, shape ``[m, n]``, bfloat16.
            Written in place; the kernel internally stores the fp16
            intermediate at the same address before overwriting with bf16.
        bias (torch.Tensor): Quantization bias, shape ``[n]``, int32.
            Required positional argument; pass an empty tensor to skip.
        deq_scale (torch.Tensor): Weight dequantization scale, flat
            ``[2*n]``, fp32 (uint64 TF32-packed pairs, even slots hold the
            scale and odd slots are zero).
        out_scale (torch.Tensor): Per-token dequantization scale, shape
            ``[m]``, fp32. Required keyword-only argument; pass an empty
            tensor to skip.
        num (torch.Tensor): Dynamic token count, shape ``[1]``, int32
            (read as uint32; only the first ``min(num, m)`` rows are
            processed). Required keyword-only argument; pass an empty tensor
            to use ``m``.
        weight_nz (bool): Deprecated: ignored (nz is auto-detected); will be removed.
        transpose (bool): Whether to transpose the right matrix.

    Returns:
        None: `out` is written in place.

    Raises:
        RuntimeError: If dtypes are unsupported (requires ``x``/``weight``
            int8 and ``out`` bfloat16).
    """
    ...

def fused_group_matmul_dequant(
    rt: Runtime,
    in_: torch.Tensor,
    weights: List[torch.Tensor],
    scales: List[torch.Tensor],
    counts: torch.Tensor,
    start: int,
    end: int,
    out_dim: int,
    in_dim: int,
    output: torch.Tensor,
    out_scale: Optional[torch.Tensor] = None,
    weight_nz: bool = False,
    transpose: bool = False,
) -> None:
    """Fused MoE grouped matmul with tile-pipeline dequantization.

    Single mixed AIC/AIV kernel running the ForwardMoE W8A8 routed-expert
    remainder (``group_matmul`` + ``dequant``) in one launch: AIC cores run
    the per-expert W8A8 grouped matmul on the pre-quantized activation
    (int8 x int8, int32 accumulate, fixpipe weight-scale dequant to fp16)
    starting immediately — the quant stage runs OUTSIDE this kernel — and AIV
    cores convert each finished tile to bf16 in place::

        Y[rows_e] = (in_[rows_e] @ W_e^T) * deq_scale_e * out_scale[rows_e]

    Row segments per expert come from ``counts`` (per-expert row counts,
    summing to the routed row count); expert weights/scales are indirect
    per-expert tensors, same contract as ``group_matmul``. The dynamic-token
    clamp (``num``) of the serial chain is not applied — every counted row is
    processed.

    Note: xlite kernels run on an internal stream independent of the torch
    stream. Any device-side input — ``counts`` above all — must be materialized
    (e.g. ``torch.npu.synchronize()``) before calling, or the kernel may read
    a stale count and run out of range.

    Args:
        rt (Runtime): Native runtime handle.
        in_ (torch.Tensor): Routed quantized activations, shape ``[rows,
            in_dim]``, int8, rows grouped by expert per ``counts`` (produced
            by ``quant_dynamic`` or by the MoE dispatch permutation quant).
        weights (List[torch.Tensor]): Per-expert weight matrices, each
            ``[out_dim, in_dim]`` (transpose=False) or ``[in_dim, out_dim]``
            (transpose=True), int8.
        scales (List[torch.Tensor]): Per-expert fixpipe dequant scales, each
            flat ``[2*out_dim]`` fp32 (uint64 TF32-packed pairs); may be an
            empty list when no weight dequant is needed.
        counts (torch.Tensor): Per-expert row counts, shape ``[num_experts]``,
            int32 (read as uint32).
        start (int): First expert index to process.
        end (int): End expert index (exclusive).
        out_dim (int): Output feature dimension (kN).
        in_dim (int): Input feature dimension (kK).
        output (torch.Tensor): Output, shape ``[rows, out_dim]``, bfloat16.
            Written in place; the fp16 intermediate lives at the same address
            before being overwritten.
        out_scale (Optional[torch.Tensor]): Per-token scales, shape ``[rows]``,
            fp32, produced by the quant stage that ran before this kernel;
            read back by the in-kernel dequant. Optional — omit (or pass an
            empty tensor / ``None``) when the producer wrote none; the dequant
            then skips the per-token multiply.
        weight_nz (bool): Whether expert weights use NZ layout.
        transpose (bool): Whether weights are ``[in_dim, out_dim]``.

    Returns:
        None: `output` is written in place.
    """
    ...

def dequant_swiglu_quant(
    rt: Runtime,
    in_: torch.Tensor,
    in_scale: torch.Tensor,
    out: torch.Tensor,
    out_scale: torch.Tensor,
    num: torch.Tensor,
    swiglu_limit: float = 0.0,
) -> None:
    """Fuse FP16 per-token dequantization, BF16 SwiGLU and dynamic INT8 quantization.

    Pass contiguous ND tensors on the runtime NPU. The row count is clamped
    to the input capacity and zero. An empty INT32 num selects all rows.
    """
    ...

def dequant(rt: Runtime, in_: torch.Tensor, scale: torch.Tensor, out: torch.Tensor, has_scale: bool) -> None:
    """Dequantize tensor values into output precision.

    Args:
        rt (Runtime): Native runtime handle.
        in_ (torch.Tensor): Quantized input tensor, shape ``[m, n]``, fp16.
        scale (torch.Tensor): Scale tensor, shape ``[m]``, fp32, per-token (one scale
            per row; the kernel indexes it by row number; only read when ``has_scale``
            is true).
        out (torch.Tensor): Dequantized output tensor, shape ``[m, n]``, bf16.
        has_scale (bool): Whether scale should be applied.

    Returns:
        None: `out` is written in place.
    """
    ...

def mla_v2(
    rt: Runtime,
    q_with_qr: torch.Tensor,
    qr: torch.Tensor,
    k_cache: torch.Tensor,
    pe_cache: torch.Tensor,
    wuk_t: torch.Tensor,
    wuv: torch.Tensor,
    output: torch.Tensor,
    query_start_loc: torch.Tensor,
    lens: torch.Tensor,
    cached_lens: torch.Tensor,
    block_tables: torch.Tensor,
    n_heads: int,
    rope_head_dim: int,
    nope_head_dim: int,
    v_head_dim: int,
    kv_lora_rank: int,
    block_size: int,
    batch: int,
    scale: float,
    topk_indices: torch.Tensor,
    *,
    top_k: int = 0,
    nz: bool = False,
    enable_flash_attention: bool = False,
    tile_size_of_cached_kv: int = 8192,
    dense: bool = False,
    k_scale_cache: Optional[torch.Tensor] = None,
) -> None:
    """Run MLA v2 path as three kernels: wuk einsum + mla_v2 attention + wuv einsum.

    INT8 ``k_cache`` selects packed SFA-C8 (see :func:`mla_cache_c8`).
    Pass an empty ``pe_cache`` and omit ``k_scale_cache``.
    The selected decode tokens, or the active paged cache for other paths, are
    restored into temporary contiguous BF16 buffers before the existing MLA calculation.
    Full-cache expansion retains top-k selection and does not generate a new page table.

    ``dense=False`` (default): the mla_v2 attention kernel walks the BF16 paged KV
    cache via ``block_tables``, or the expanded C8 cache contiguously (with
    optional top-k token selection when ``top_k > 0``);
    ``enable_flash_attention`` selects the flash variant for
    long sequences.

    ``dense=True``: gather the top-k tokens selected by ``topk_indices`` into
    a contiguous per-batch dense cache (via :func:`gather_sparse_kv_cache`,
    called internally), then run mla_v2 on it. Requires ``top_k > 0`` and
    query_len == 1 per batch (decode); ``enable_flash_attention`` and
    ``block_tables`` are unused in this mode.

    Args:
        rt (Runtime): Native runtime handle.
        q_with_qr (torch.Tensor): Query tensor with rotary components, shape
            (total_query_tokens, n_heads, nope_head_dim + rope_head_dim), bf16.
        qr (torch.Tensor): Pre-rotated q_rope slice, contiguous, shape
            (total_query_tokens, n_heads, rope_head_dim), bf16.
        k_cache (torch.Tensor): Paged KV cache (kv_lora_rank slice), shape
            ``[num_blocks, block_size, 1, kv_lora_rank]``, bf16; in dense
            mode the source paged cache the top-k tokens are gathered from.
        pe_cache (torch.Tensor): Paged RoPE key cache (rope_head_dim slice), shape
            ``[num_blocks, block_size, 1, rope_head_dim]``, bf16.
        wuk_t (torch.Tensor): MLA W_UK^T weight, shape
            (n_heads, nope_head_dim, kv_lora_rank), bf16.
        wuv (torch.Tensor): MLA W_UV weight, shape
            (n_heads, kv_lora_rank, v_head_dim), bf16.
        output (torch.Tensor): Output tensor (v_head_dim), shape
            ``[total_query_tokens, n_heads*v_head_dim]``, bf16; written in place.
        query_start_loc (torch.Tensor): Prefix-sum prompt lengths, shape ``[batch(+1)]``,
            int32 device.
        lens (torch.Tensor): Current token lengths, shape ``[batch]``, int32 device.
        cached_lens (torch.Tensor): Cached token lengths, shape ``[batch]``, int32 device.
        block_tables (torch.Tensor): 2-D ``[rows, cols]`` int32 (1-D = single row);
            ``stride[0]`` may exceed ``cols`` (persistent buffers accepted) and is
            narrowed to the lens-derived width, which sizes qk / ``max_seq_len``.
        n_heads (int): Number of query heads.
        rope_head_dim (int): Rotary head dimension.
        nope_head_dim (int): Non-rotary head dimension.
        v_head_dim (int): Value head dimension.
        kv_lora_rank (int): KV LoRA rank.
        block_size (int): KV block size.
        batch (int): Batch size.
        scale (float): Attention scaling factor.
        topk_indices (torch.Tensor): Top-k indices tensor for sparse attention, int32,
            one row per query token (``[batch, row_width]`` in decode); may be
            empty when ``top_k == 0``. In paged mode ``row_width`` must equal
            ``ceil(top_k / 128) * 128`` (GLM5 packTail uses 2176-column rows
            that store 2051 meaningful slots).
        top_k (int): Logical number of selected top-k slots; 0 disables sparse
            attention in paged mode. In dense mode this is the dense cache
            length (``index_topk``) and must be > 0. In paged mode with
            ``top_k > 0``, ``max_seq_len`` (block-table width narrowed by the
            lens) must not exceed MAX_SOFTMAX_PINGPONG_LEN (10496 on the
            192KB C220 UB / 14592 on the 248KB C310 one), and the derived row
            width ``ceil(top_k / 128) * 128`` must be <= 2176
            (``MAX_TOPK_RUN_NUM``).
        nz (bool): Deprecated: ignored (nz is auto-detected); will be removed.
        enable_flash_attention (bool): Whether to use the flash MLA v2 kernel
            (ignored when ``dense=True``).
        tile_size_of_cached_kv (int): Tile size for cached KV in flash MLA v2;
            must not exceed MAX_SOFTMAX_PINGPONG_LEN (10496 on the 192KB C220 UB /
            14592 on the 248KB C310 one).
        dense (bool): Whether to gather a contiguous dense KV cache (via
            ``topk_indices``) instead of walking the paged block-table layout.

    Returns:
        None: `output` is written in place.
    """
    ...

def dsa_cp_metadata(
    rt: Runtime,
    query_start_loc: torch.Tensor,
    query_lens: torch.Tensor,
    cached_lens: torch.Tensor,
    local_query_start_loc: torch.Tensor,
    local_query_lens: torch.Tensor,
    local_cached_lens: torch.Tensor,
    local_slot_mapping: torch.Tensor,
    shard_begin: int,
    shard_end: int,
) -> None:
    """Build local request metadata for the token window [shard_begin, shard_end).

    Metadata tensors are int32. Local query starts are relative to the shard;
    local cached lengths include the request prefix before the shard. The slot
    mapping is the identity mapping for the temporary local KV buffer.
    Only rows covered by local_query_lens are consumed. Outputs are written in place.
    """
    ...

def dsa_cp_write_kv_cache_by_slot(
    rt: Runtime,
    input: torch.Tensor,
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    num_tokens: int,
    block_size: int,
) -> None:
    """Write gathered DSA-CP KV rows into the persistent paged cache.

    Input rows and cache blocks may have a dim-0 pitch. Only num_tokens rows
    are considered; negative int32 slot_mapping entries are skipped.
    """
    ...

def dsa_cp_reorder_wo(
    rt: Runtime,
    in_: torch.Tensor,
    out: torch.Tensor,
    ranks: int,
    column_blocks: int,
    block_bytes: int,
) -> None:
    """Reorder AllGathered NZ weights from [rank, N1, ...] into [N1, rank, ...].

    Copies whole NZ blocks (block_bytes each) without casting; input and
    output must be disjoint tensors covering ranks * column_blocks *
    block_bytes bytes.
    """
    ...

def dsa_cp_gather_mla(
    rt: Runtime,
    q_absorb: torch.Tensor,
    qr: torch.Tensor,
    k_cache: torch.Tensor,
    pe_cache: torch.Tensor,
    output: torch.Tensor,
    query_start_loc: torch.Tensor,
    query_lens: torch.Tensor,
    cached_lens: torch.Tensor,
    block_tables: torch.Tensor,
    topk_indices: torch.Tensor,
    scale: float,
) -> None:
    """Gather each DSA-CP query's selected KV and run the existing dense MLA v2.

    Q/output are BF16 [queries, heads, latent_dim]; QR is BF16
    [queries, heads, rope_dim]. The paged caches may have pitched blocks.
    block_tables is int32 [rows >= batch, max_blocks]; its actual row stride
    is preserved, including when columns are narrowed from a persistent buffer.
    Request metadata describes the local queries; cached_lens includes the
    prefix before this rank's shard. Top-K is int32 [queries, top_k]; top_k
    must be positive, at most 2048 (MAX_TOPK_NUM) and a multiple of 128, and
    block_size a multiple of 32. Rows with causal length <= top_k use all
    causal tokens and ignore indices.
    Longer rows require top_k distinct valid causal indices, as produced by
    the indexer. KV workspace is reused over bounded groups of queries.
    """
    ...

def gather_mla_fused_pays(
    soc_name: str,
    walk_query: int,
    walk_cached: int,
    topk_width: int,
    n_local_heads: int,
    mixed_step: bool = False,
) -> bool:
    """Host cost-model probe: fused-vs-flash for a large-DSA prefill.

    Whether the tile-pipelined fused gather_mla_v2 kernel pays over the
    flash (online-softmax) MLA family for a large prefill whose cached KV
    already exceeded the tile: the effective walk
    ``walk_cached + walk_query/2`` must clear
    ``WALK_EQUIV * topk_width / n_local_heads``. The walk inputs are
    PER-ENTRY -- the large-prefill entry (``q > SMALL_PREFILL_THRESHOLD``)
    with the max walk in the step (``GatherMlaLargePrefillWalkMax``);
    batch maxima would pair a decoder's cached with a chunker's query in
    mixed decode+chunk steps and over-fuse. WALK_EQUIV is per part and
    per step composition, selected by ``soc_name`` (the runtime's
    ``aclrtGetSocName`` value) and ``mixed_step``: only 910B4
    ("Ascend910B4", ~0.8T) splits -- pure large-prefill steps = 78
    (L* = 19968 at T=2048/H=8), mixed decode+chunk steps = 200
    (L* = 51200); every other part keeps the default 40 (L* = 10240) for
    both contexts; derivation and calibration grids in
    doc/developer_guide/kernels/gather_mla_v2.md.
    Pure host predicate -- no tensors involved. ``n_local_heads`` of 0
    (invalid TP/head config) returns False (fail-safe flash).
    """
    ...

def gather_mla_large_prefill_walk_max(
    lens: torch.Tensor,
    cached_lens: torch.Tensor,
    batch: int,
    small_prefill_threshold: int,
) -> torch.Tensor:
    """Host probe: per-entry walk argmax for the large-prefill cost model.

    Mirrors ``GatherMlaLargePrefillWalkMax`` (auto_tuner.cpp): skips entries
    with ``q <= small_prefill_threshold`` (decode/small rows), computes each
    remaining entry's walk ``cached_i + q_i // 2`` and returns the argmax
    entry's ``(walk_query, walk_cached)`` as a 1-D int64 CPU tensor
    (``[0, 0]`` when the step has no large-prefill entry). The batch maxima
    would pair a decoder's cached with a chunker's query in mixed
    decode+chunk steps and over-fuse -- the 16k/32k regression root cause.
    Pure host probe -- ``lens``/``cached_lens`` are 1-D CPU int64 tensors,
    one slot per batch entry.
    """
    ...

def gather_mla_v2_fused_eligible(
    index_topk: int,
    n_heads: int,
    kv_lora_rank: int,
    rope_head_dim: int,
    block_size: int,
) -> bool:
    """Host geometry probe: eligibility for the tile-pipelined fused kernel.

    Mirrors the BF16 geometry checks in ``XliteOpGatherMLAV2``
    (``op.h``'s ``GatherMlaV2FusedEligible``): ``index_topk <=
    MAX_TOPK_NUM`` and 16-aligned, ``ROW_TILE * n_heads + 4 <=
    XLITE_MAX_M0``, ``kv_lora_rank >= rope_head_dim``, both dims 32B
    aligned, ``block_size`` a multiple of 32. Pure host predicate -- no
    runtime or tensors involved. Pins the predicate/throw-set sync in tests
    (the deliberate fail-loud exception: ``index_topk == 0`` passes here
    but still throws in the op).
    """
    ...

def plan_indexer_query_rows(
    lens: torch.Tensor,
    cached_lens: torch.Tensor,
    ranks: int,
    pool: int,
) -> torch.Tensor:
    """Host probe for the GLM Indexer TP query-row planner.

    Mirrors ``PlanIndexerQueryRows`` (auto_tuner.cpp). ``lens`` and
    ``cached_lens`` are 1-D CPU int64 tensors of per-request query and cached
    lengths, ``ranks`` is the TP size and ``pool`` is the kpool compression
    ratio. Returns a 1-D int64 CPU tensor with ``ranks + 1`` contiguous row
    boundaries when the step is eligible, or an empty tensor when ranks/pool
    are invalid, the inputs mismatch, total rows are outside
    ``[1024 * ranks, UINT32_MAX]``, or
    accumulated pooled-candidate work is below ``16 * 1024 * 1024``. Boundaries
    balance accumulated cost ``sum((cached + token_index + 1) // pool)`` and
    fall back to a uniform row split when the balanced split exceeds twice the
    equal-row share.
    """
    ...

def gather_mla_v2(
    rt: Runtime,
    q_with_qr: torch.Tensor,
    qr: torch.Tensor,
    k_cache: torch.Tensor,
    pe_cache: torch.Tensor,
    wuk_t: torch.Tensor,
    wuv: torch.Tensor,
    output: torch.Tensor,
    query_start_loc: torch.Tensor,
    lens: torch.Tensor,
    cached_lens: torch.Tensor,
    block_tables: torch.Tensor,
    topk_indices: torch.Tensor,
    n_heads: int,
    rope_head_dim: int,
    nope_head_dim: int,
    v_head_dim: int,
    kv_lora_rank: int,
    block_size: int,
    batch: int,
    scale: float,
    top_k: int,
    nz: bool = False,
) -> None:
    """Gather the selected KV and run dense MLA v2 through one op (A/B entry).

    Takes the same inputs as :func:`mla_v2` (``dense=True``) so both can be fed
    identically for bit-exact comparison: ``mla_v2(dense=True)`` runs
    gather_sparse_kv_cache + dense mla_v2 as two ops, while this entry is
    fused-only -- every batch reaches the tile-pipelined fused gather_mla_v2
    kernel (per-row gather DMA overlapped with per-row softmax on the AIV);
    there is no batch routing. Host guards throw at any batch on: null
    ``topk_indices``; ``top_k`` of 0, above MAX_TOPK_NUM, or not a multiple
    of 16; ``kv_lora_rank``/``rope_head_dim`` not multiples of 16, or
    ``kv_lora_rank < rope_head_dim``; ``block_size`` not a positive multiple
    of 32 (16 for SFA-C8); head counts failing the ROW_TILE*nHeads+4 <=
    XLITE_MAX_M0 geometry (nHeads over XLITE_MAX_M0 included). The result
    is written in place to ``output``.

    For packed SFA-C8, pass a contiguous INT8 ``k_cache`` (see :func:`mla_cache_c8`)
    and an empty ``pe_cache``. The latent rank must be a positive multiple of
    128 up to 512 and the RoPE dimension a positive multiple of 16 up to 128.
    """
    ...

def gather_sparse_kv_cache(
    rt: Runtime,
    k_cache: torch.Tensor,
    pe_cache: torch.Tensor,
    block_tables: torch.Tensor,
    topk_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    lens: torch.Tensor,
    cached_lens: torch.Tensor,
    k_dense_cache: torch.Tensor,
    pe_dense_cache: torch.Tensor,
    batch: int,
    index_topk: int,
    block_size: int,
    kv_lora_rank: int,
    rope_head_dim: int,
    *,
    kv_heads: int = 1,
    compress_ratio: int = 1,
    burst_copy_size: int = 16 * 1024,
    k_scale_cache: Optional[torch.Tensor] = None,
) -> None:
    """Gather sparse KV cache into a contiguous dense cache per query token
    (decode (query length 1) and small prefill; ``index_topk > 0``).

    INT8 ``k_cache`` selects packed SFA-C8 (see :func:`mla_cache_c8`).
    Pass an empty ``pe_cache`` and omit ``k_scale_cache``.
    Sequential mode: on SFA-C8 an empty/null ``topk_indices`` expands each
    batch's whole causal cache, in logical token order, into a single output
    row (``rows == batch``, one row per batch); empty ``topk_indices`` on the
    BF16 path is rejected (sequential is C8-only).
    Both outputs are BF16; latent scales are restored before rounding to BF16.
    PE is copied from the packed row; both output buffers are required.
    C8 caches and outputs must be contiguous.
    Sparse rows require indices in ``[0, num_candidates)``; dense rows leave suffix slots untouched.
    C8 may reorder sparse rows within consecutive runs, as the BF16 path does.
    The following ordering, padding and optional-channel rules apply to BF16 caches.

    Each query token owns its own dense cache row (``index_topk`` slots). Sparse
    rows (``num_candidates = (cached_lens[b] + q_idx + 1) // compress_ratio >
    index_topk``, where ``q_idx`` is the query token's position within its
    batch) are gathered from its own ``topk_indices`` row in any order:
    consecutive ascending/descending runs in one block form one burst (bounded
    by ``burst_copy_size``), a descending run lands in ascending token order,
    and the output holds the top-k **set** (set-semantics consumers). Dense
    rows gather their causal prefix via the identity template without reading
    ``topk_indices``, leaving suffix slots untouched (zero-init the output).
    Either channel may be empty (a single-channel kernel variant then runs); at
    least one must be present. Feeds :func:`mla_v2` (``dense=True``) and
    :func:`cxa` (``dense=True``).

    Args:
        rt (Runtime): Native runtime handle.
        k_cache (torch.Tensor): Paged KV cache, (kvcache_block_num, block_size,
            kv_heads, kv_lora_rank), bf16; may be empty to skip the K channel.
        pe_cache (torch.Tensor): Paged RoPE key cache, (kvcache_block_num,
            block_size, kv_heads, rope_head_dim), bf16; may be empty to skip
            the PE channel.
        block_tables (torch.Tensor): 2-D ``[rows, cols]`` int32 (1-D = single row);
            ``stride[0]`` may exceed ``cols`` (persistent buffers accepted). Gathers
            are bounded by ``topk_indices``, not the table width.
        topk_indices (torch.Tensor): Top-k token indices, (total_query_len,
            index_topk), int32, any order for sparse rows; dense rows hold
            unread dummies.
        query_start_loc (torch.Tensor): Per-batch query start offsets into the
            flattened query-token axis, (batch,), int32 (prefix sum of
            ``lens``).
        lens (torch.Tensor): Per-batch query lengths, (batch,), int32;
            decode is all-ones. The dense cache has ``sum(lens)`` rows
            (``total_query_len``, one per query token; not a parameter).
        cached_lens (torch.Tensor): Per-batch cached lengths, (batch,), int32.
        k_dense_cache (torch.Tensor): Output contiguous K cache,
            (total_query_len, index_topk, kv_heads, kv_lora_rank), bf16,
            written in place.
        pe_dense_cache (torch.Tensor): Output contiguous PE cache,
            (total_query_len, index_topk, kv_heads, rope_head_dim), bf16,
            written in place.
        batch (int): Batch size.
        index_topk (int): Top-k tokens per query token (dense length), > 0;
            chunked in 32-slot tasks (BF16) / 16-slot tasks (SFA-C8), any
            positive value works (2048 is the indexer_topk producer
            convention, not a check).
        block_size (int): KV block size, a multiple of the chunk width
            (32 BF16 / 16 SFA-C8).
        kv_lora_rank (int): KV LoRA rank, multiple of 16 (:func:`cxa` passes
            ``head_dim`` with ``rope_head_dim`` 0).
        rope_head_dim (int): Rotary head dimension, multiple of 16; 0 skips PE.
        kv_heads (int): Number of KV heads (must be 1).
        compress_ratio (int): Compression ratio >= 1; each index represents
            ``compress_ratio`` cached tokens (CXA dense mode). Defaults to 1.
        burst_copy_size (int): Per-burst copy-in bound in bytes (effective
            ``min(burst_copy_size, 16384, 8192)``; below one token's bytes
            degenerates to token-by-token). Defaults to 16KB.

    Raises:
        RuntimeError: Unsupported input dtype, kv_heads != 1, channel input/output
            emptiness mismatch, ``index_topk`` or ``compress_ratio`` of 0,
            ``block_size`` not a multiple of the chunk width (32 BF16 / 16
            SFA-C8), a channel width not a multiple of 16 BF16 elements (32B
            UB row), or empty ``topk_indices`` (sequential) on a non-C8 cache.
        ValueError: Unsupported packed SFA-C8 layout, separate PE/scale inputs,
            non-BF16 outputs, non-contiguous operands, or ``compress_ratio != 1``.
        A 1-D ``block_tables`` is silently viewed as a
        single ``[1, numel]`` row (no rank/width validation).
    """
    ...

def cxa(
    rt: Runtime,
    q: torch.Tensor,
    swa_k_cache: torch.Tensor,
    compress_k_cache: torch.Tensor,
    swa_block_tables: torch.Tensor,
    compress_block_tables: torch.Tensor,
    swa_block_size: int,
    compress_block_size: int,
    attn_sink: torch.Tensor,
    output: torch.Tensor,
    batch: int,
    query_start_loc: torch.Tensor,
    lens: torch.Tensor,
    cached_lens: torch.Tensor,
    n_heads: int,
    head_dim: int,
    scale: float,
    window_size: int,
    compress_ratio: int,
    index_topk: int,
    topk_indices: torch.Tensor,
    *,
    enable_flash_attention: bool = False,
    tile_size_of_cached_kv: int = 8192,
    dense: bool = False,
) -> None:
    """Run the CXA (C4A and C128A) kernel for DeepSeek-V4.

    Fused sliding-window + compressed sparse attention. The attention score
    layout has stride ``window_size + kv_size``: the leading ``window_size``
    columns are the sliding-window (SWA) KV and the trailing ``kv_size``
    columns are the compressed KV. Softmax is computed over both segments
    jointly, with the per-head ``attn_sink`` bias folded into the denominator.

    * **Window causal mask** -- a query at position ``q`` may only attend to
      SWA tokens in ``[max(0, q - window_size + 1), q]``; positions beyond the
      currently generated length are masked to ``-inf``.
    * **Compress top-k mask** -- of the ``kv_size`` compressed tokens, only
      those referenced by ``topk_indices`` are kept; entries set to ``-1`` are
      masked to ``-inf`` (and their exp contributions zeroed). Disabled in
      dense mode, where the compress segment is attended causally instead.
    * **Dense mode** (``dense=True``) -- the compressed tokens selected by
      ``topk_indices`` are gathered (via ``compress_block_tables``) into a
      per-batch contiguous cache first: batch ``b`` occupies compressed
      tokens ``[b * index_topk, (b + 1) * index_topk)``. The kernel then
      attends the compress segment causally without top-k masking. The SWA
      cache stays paged and is still walked via ``swa_block_tables``.
    * **attn_sink** -- ``exp(attn_sink - row_max)`` is added to the softmax
      denominator (one learnable term per head).

    Args:
        rt (Runtime): Native runtime handle.
        q (torch.Tensor): Query, shape (total_query_tokens, n_heads, head_dim),
            dtype bfloat16.
        swa_k_cache (torch.Tensor): Paged sliding-window KV cache, shape
            (swa_block_num, swa_block_size, head_dim), dtype bfloat16.
        compress_k_cache (torch.Tensor): Compressed KV cache, dtype bfloat16.
            Paged mode: shape ``(compress_block_num, compress_block_size, head_dim)``,
            walked via ``compress_block_tables``. Dense mode: a per-batch
            contiguous cache of shape ``(batch, index_topk, head_dim)``,
            gathered internally by :func:`gather_sparse_kv_cache` (via
            ``compress_block_tables``), where batch ``b`` occupies compressed
            tokens ``[b * index_topk, (b + 1) * index_topk)``. Unused when
            ``compress_ratio == 0`` (may be empty).
        swa_block_tables (torch.Tensor): 2-D ``[rows, cols]`` int32 block table for
            the SWA cache; ``stride[0]`` may exceed ``cols`` (persistent buffers
            accepted). Walked in both modes.
        compress_block_tables (torch.Tensor): Block table for the compressed cache,
            same convention as ``swa_block_tables``; the internal scores workspace is
            sized from the lens-derived compressed width.
        swa_block_size (int): Block size of the SWA cache.
        compress_block_size (int): Block size of the compressed cache. In dense
            mode this is the block size of the source paged cache the top-k
            tokens are gathered from.
        attn_sink (torch.Tensor): Per-head attention sink bias, shape
            (n_heads,), dtype **float32**.
        output (torch.Tensor): Output tensor, shape
            (total_query_tokens, n_heads, head_dim), dtype bfloat16; written
            in place.
        batch (int): Batch size.
        query_start_loc (torch.Tensor): Prefix-sum of query lengths, shape
            (batch,), dtype int32.
        lens (torch.Tensor): Per-batch current query lengths, shape (batch,),
            dtype int32.
        cached_lens (torch.Tensor): Per-batch cached token lengths, shape
            (batch,), dtype int32.
        n_heads (int): Number of local query heads.
        head_dim (int): Head dimension.
        scale (float): Softmax scaling factor (``1 / sqrt(head_dim)``).
        window_size (int): Sliding-window size (SWA segment width). ``0``
            disables the SWA segment (pure compressed attention).
        compress_ratio (int): Compression ratio; ``0`` disables the compressed
            segment (pure sliding-window attention).
        index_topk (int): Number of top-k compressed indices per query row;
            ``0`` disables the compress sparse path; when sparse top-k masking
            is active a non-zero value must be a multiple of 128. In dense mode
            this is the dense cache length (``max_seq_len``) and must be > 0;
            the compress segment is then attended causally without top-k
            masking.
        topk_indices (torch.Tensor): Top-k compressed-token indices, shape
            (total_query_tokens, index_topk), dtype int32, in compress-relative
            coordinates (compressed token ``j`` -> ``j``). ``-1`` marks a
            masked-out position. Ignored in dense mode (may be empty).
        enable_flash_attention (bool): Use the flash (online-softmax) variant,
            which splits the compress-token (KV-len) dimension into
            ``tile_size_of_cached_kv``-wide tiles and merges them with online
            softmax. Required for long prefill rows whose single-pass width
            exceeds the PingPong UB budget and for ``index_topk`` rows that
            exceed it. Only the sparse (paged) path is supported; dense mode is
            unaffected (always uses the non-flash kernel). Defaults to False.
        tile_size_of_cached_kv (int): Width of each KV-len (compress-token) tile
            in the flash variant. Must be <= the PingPong UB budget. Defaults to
            8192. Ignored unless ``enable_flash_attention`` is True.
        dense (bool): Run in dense mode over a per-batch contiguous compressed
            cache (see ``compress_k_cache`` and the Dense mode note above).
            Requires ``compress_ratio > 0`` and ``index_topk > 0``. Defaults to
            False (paged mode).

    Returns:
        None: `output` is written in place.
    """
    ...

def indexer_scores(
    rt: Runtime,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    weight: torch.Tensor,
    scores: torch.Tensor,
    query_start_loc: torch.Tensor,
    lens: torch.Tensor,
    cached_lens: torch.Tensor,
    block_tables: torch.Tensor,
    n_heads: int,
    head_dim: int,
    block_size: int,
    batch: int,
) -> None:
    """Compute DSA indexer scores over cached keys.

    Args:
        rt (Runtime): Native runtime handle.
        q (torch.Tensor): Query tensor, shape ``[tokens, n_heads*head_dim]``, fp16 or bf16
            (must match k_cache/weight/scores).
        k_cache (torch.Tensor): Paged index-key cache, shape
            ``[num_blocks, block_size, 1, head_dim]``, same dtype.
        weight (torch.Tensor): Indexer weight tensor, shape ``[tokens, head_dim + n_heads]``,
            same dtype — the kernel strides rows by ``head_dim + n_heads`` and consumes
            only the trailing ``n_heads`` columns of each row.
        scores (torch.Tensor): Output score tensor, ``[tokens, lens-derived width
            * block_size]``.
        query_start_loc (torch.Tensor): Prefix-sum prompt lengths, shape ``[batch(+1)]``,
            int32 device.
        lens (torch.Tensor): Current token lengths, shape ``[batch]``, int32 device.
        cached_lens (torch.Tensor): Cached token lengths, shape ``[batch]``, int32 device.
        block_tables (torch.Tensor): 2-D ``[rows, cols]`` int32 (1-D = single row);
            ``stride[0]`` may exceed ``cols`` (persistent buffers accepted) and is
            narrowed to the lens-derived width; ``scores``' row width must match it.
        n_heads (int): Number of heads.
        head_dim (int): Head dimension.
        block_size (int): KV block size.
        batch (int): Batch size.

    Returns:
        None: `scores` is written in place.
    """
    ...

def indexer_topk(
    rt: Runtime,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    weight: torch.Tensor,
    topk_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    lens: torch.Tensor,
    cached_lens: torch.Tensor,
    block_tables: torch.Tensor,
    n_heads: int,
    head_dim: int,
    block_size: int,
    batch: int,
    top_k: int,
    *,
    k_scale_cache: Optional[torch.Tensor] = None,
    compress_ratio: int = 1,
    kv_split: int = 0,
    q_tile: int = 0,
    pack_tail: int = 0,
    relu_qk: int = 1,
    out_stride: int = 0,
    candidates: Optional[torch.Tensor] = None,
    candidate_relay: Optional[torch.Tensor] = None,
    candidate_mode: int = 0,
    candidate_topk_blocks: int = 0,
    candidate_block_size: int = 0,
) -> None:
    """Fused indexer scores + top-k selection over cached keys.

    C8 uses INT8 Q/K with FP16 head weights and K scales.
    Use contiguous tensors on rt's NPU, valid metadata and non-aliasing outputs.

    Combines :func:`indexer_scores` and :func:`topk` into a single kernel
    launch with pingpong buffers. Scratch buffers (scores, last_topk, sync)
    are allocated internally by the runtime.

    Args:
        rt (Runtime): Native runtime handle.
        q (torch.Tensor): Query tensor ``[total_query_len, n_heads, head_dim]``, fp16/bf16
            (must match k_cache/weight).
            C8: ``[total_query_len, n_heads*head_dim]``, int8.
        k_cache (torch.Tensor): Key cache tensor ``[max_num_block*batch, block_size,
            head_dim]``, same dtype as q.
            C8: ``[blocks, block_size, 1, 128]``, int8.
            With ``compress_ratio > 1`` each block holds one compressed KV row (one
            per ``compress_ratio`` tokens), so ``max_num_block`` derives from the
            compressed-block count, not the token count.
        weight (torch.Tensor): Indexer weight tensor
            ``[total_query_len, head_dim + n_heads]`` (last ``n_heads`` columns are
            the indexer weights), same dtype as q.
            C8: ``[total_query_len, n_heads]``, fp16, already multiplied by Q scale.
        topk_indices (torch.Tensor): Output top-k indices tensor
            ``[total_query_len, top_k]`` (int32), emitted in ascending index order.
            Sparse rows (``p0 >= top_k``) hold the real top-k (all indices in
            ``[0, p0]``); dense rows (``p0 < top_k``) hold the default template
            ``0..top_k-1``, whose first ``p0 + 1`` entries are always valid
            positions — consumers must ignore entries ``> p0``. With
            ``pack_tail=1`` the width is ``out_stride`` instead: the first
            ``top_k * compress_ratio`` lanes expand each selected pool to token
            indices, the next ``compress_ratio - 1`` lanes are the causal tail,
            and the remaining 128-slot padding is ``-1``.
        query_start_loc (torch.Tensor): Prefix-sum prompt lengths, shape ``[batch(+1)]``,
            int32 device.
        lens (torch.Tensor): Current token lengths, shape ``[batch]``, int32 device.
        cached_lens (torch.Tensor): Cached token lengths, shape ``[batch]``, int32 device.
        block_tables (torch.Tensor): 2-D ``[rows, cols]`` int32 (1-D = single row);
            ``stride[0]`` may exceed ``cols`` (persistent buffers accepted) and is
            narrowed to the lens-derived width, which also sizes the identity table.
        n_heads (int): Number of heads (multiple of 16, at most 64; enforced for all
            dtypes — the kernel's L0C capacity bound).
        head_dim (int): Head dimension (multiple of 16, at most 128 for all dtypes;
            C8 additionally requires a multiple of 32).
        block_size (int): KV block size (multiple of 16, at most 128, and must divide
            4096, the kernel's KV-tile length).
        batch (int): Batch size.
        top_k (int): Number of top-k indices to select (must be <= 2048).
        k_scale_cache (Optional[torch.Tensor]): C8 per-key scales
            ``[blocks, block_size, 1, 1]``, fp16; None for floating-point inputs.
            May be pitched: the kernel reads each block's scales contiguously
            from ``k_scale_cache + block * stride(0)`` — DSV4's vllm pool packs
            K and scales page-strided into one allocation (the constant
            storage offset folds into the base pointer).
        compress_ratio (int): KV compression ratio. ``1`` = token-level causal
            (``p0 = cached_len + in-batch query offset``, includes the query's own
            position). ``>1`` = compressed-block causal: ``p0 = (P+1)//ratio - 1``
            where ``P`` is the query's absolute token position, excluding the
            query's own incomplete block (yields ``-1`` when that block is not yet
            complete). ``block_tables``/``cached_lens``/``lens`` stay token-grained;
            only the KV count and causal boundary move to compressed-block space.
        kv_split (int): Partitioning mode (the serving path picks it per forward in
            ``PrepareAttn``; standalone callers choose explicitly). ``0`` = one
            (batch, query tile) task per block walking its KV chunks serially;
            ``1`` = (tile, chunk) tasks with the cross-core topK relay. ``0`` only
            fills the blocks when the sparse query-tile count reaches the launch
            block count. Both modes produce identical results.
        q_tile (int): Query-tile length (rows per query tile). ``0`` = the
            compile-time default (the serving path picks it per forward in
            ``PrepareAttn``); values above the kernel's build-time maximum
            (24) are rejected, and both partitioning modes produce identical
            results for any valid tile.
        pack_tail (int): Expand each selected compressed pool into
            ``compress_ratio`` token lanes and append the PKI causal tail.
            Requires ``compress_ratio >= 2``; the logical row width is
            ``top_k * compress_ratio + compress_ratio - 1``.
        relu_qk (int): Apply per-head ReLU to the fused indexer scores before
            top-k selection. ``1`` keeps the existing DSA behavior; the
            HYBRID_KDA packTail path passes ``0``. Defaults to ``1``.
        out_stride (int): Output row pitch in int32 lanes when
            ``pack_tail=1``; it must equal the logical width rounded up to
            128 lanes, and ``topk_indices.shape[1]`` must match. ``0`` is
            derived by the binding.
        candidates (Optional[torch.Tensor]): V4.1 candidate pre-filter rows
            ``[total_query_len, candidate_topk_blocks]``, int32, required for
            ``candidate_mode > 0``. Mode 1 writes it: the per-row top candidate
            group ids, ascending, ``-1``-padded to width (dense rows emit
            ``[-1, ..., -1, 0..gTotal)``). Mode 2 reads the rows emitted by the
            source layer's forward and degrades every non-candidate position's
            score to ``-1e30`` ahead of the top-k; rows whose causal span
            covers at most ``candidate_topk_blocks`` groups keep all groups
            and pass through untouched.
        candidate_relay (Optional[torch.Tensor]): Source-mode scratch
            ``[total_query_len, 2*candidate_topk_blocks]``, int32, required
            for mode 1 (relays the running candidate top across a tile's KV
            chunks; ignored otherwise).
        candidate_mode (int): ``0`` = off (candidate args ignored), ``1`` =
            this call is the candidate source layer (emit rows; forces
            ``kv_split=0``), ``2`` = consumer layer (apply the mask). Mode 1
            requires the cache capacity to exceed ``top_k`` (the dense-row
            template path skips the kernel and would emit nothing).
        candidate_topk_blocks (int): Candidate groups kept per query row (the
            row width W). In source mode (1), must stay at or below the top-k
            max (2048) and be a multiple of 8 (the emit sorts through the
            position path's fixed-size totalSort slots, whose VEC scratch
            bases must stay 32B-aligned).
        candidate_block_size (int): KV rows per candidate group. Must be 8
            in both modes (the kernel hardcodes 8 rows per group: the
            consumer's mask broadcast maps position p to group p/8, and the
            source's group layouts assume it — and 8 divides the 4096-wide
            KV tile, so groups never straddle a chunk boundary).

    Returns:
        None: ``topk_indices`` is written in place. The binding synchronizes.
    """
    ...

def muls(
    rt: Runtime,
    input: torch.Tensor,
    scale: float,
    output: torch.Tensor,
    *,
    calc_offset: int = 0,
    calc_num: int = 4294967295,
) -> None:
    """Multiply tensor by scalar and write to output.

    Treats ``input``/``output`` as 2D ``[shape0, shape1]`` and scales each row's slice
    ``[calc_offset : calc_offset + calc_num]`` (the rest of each row is left untouched).
    With the defaults (``calc_offset=0``, ``calc_num`` = ``UINT32_MAX``) the whole row is
    scaled — the original whole-tensor behavior. ``input is output`` (in place) is supported;
    rows are disjoint across cores so in-place writes are race-free.

    This partial-row form backs the nope-region half of ``rotate_activation``: call
    ``rope_complex(do_rotate=True)`` for the rope region and this with
    ``calc_offset=0, calc_num=step_dim-rope_dim`` for the nope region.

    Args:
        rt (Runtime): Native runtime handle.
        input (torch.Tensor): Input tensor, 1D or 2D, fp16 or bf16.
        scale (float): Scalar multiplier.
        output (torch.Tensor): Output tensor, same shape and dtype as ``input``.
        calc_offset (int): Per-row element offset where scaling starts (default 0).
        calc_num (int): Number of elements per row to scale, starting at ``calc_offset``
            (default ``UINT32_MAX`` = whole row). Values beyond the row end are silently
            clamped to ``shape1 - calc_offset``; ``calc_offset >= shape1``,
            ``calc_num == 0`` or ``calc_num > MAX_MULS_CALC_NUM`` (16320) raise
            RuntimeError.

    Returns:
        None: `output` is written in place.
    """
    ...

def experts_counts_sum(
    rt: Runtime,
    experts_counts_input: torch.Tensor,
    tokens_per_epgroup: torch.Tensor,
    experts_counts_output: torch.Tensor,
    n_routed_experts: int,
) -> None:
    """Compute two reductions over a per-DP-rank per-expert token count matrix.

    Given an input ``experts_counts_input`` of shape ``[ep_size, n_routed_experts]``
    where row *i* is the dispatch count vector from DP rank *i*, the kernel writes:

    * ``tokens_per_epgroup[dp_idx, ep_id]`` — total tokens from DP rank ``dp_idx``
      destined for experts in EP group ``ep_id``.  Shape ``[ep_size, ep_size]``.
    * ``experts_counts_output[expert]`` — total tokens for expert ``expert``,
      summed across all DP ranks.  Shape ``[n_routed_experts]``.

    Args:
        rt (Runtime): Native runtime handle.
        experts_counts_input (torch.Tensor): Per-DP-rank per-expert count matrix
            ``[ep_size, n_routed_experts]`` (int32).
        tokens_per_epgroup (torch.Tensor): Output buffer for per-DP-rank
            per-EP-group token sums ``[ep_size, ep_size]`` (int32).
        experts_counts_output (torch.Tensor): Output buffer for per-expert total
            counts ``[n_routed_experts]`` (int32).
        n_routed_experts (int): Total number of routed experts.

    Returns:
        None: ``tokens_per_epgroup`` and ``experts_counts_output`` are written
        in place.
    """
    ...

def reorder_moe(
    rt: Runtime,
    in_: torch.Tensor,
    out: torch.Tensor,
    counts: torch.Tensor,
    hidden_size: int,
    local_start: int,
    local_end: int,
    forward: bool,
) -> None:
    """Permute token rows between source-grouped and expert-grouped layouts.

    The kernel handles two directions based on ``forward``:

    * **forward=True**: source-grouped → expert-grouped.  Input tokens are
      grouped by source EP rank; output tokens are grouped by target expert
      index, ready for per-expert computation.
    * **forward=False**: expert-grouped → source-grouped.  The inverse
      permutation that restores the original source-grouped order.

    The ``counts`` tensor of shape ``[moe_ep_size, n_routed_experts]``
    (int32) specifies how many tokens each source rank sends to each expert.
    ``local_start`` and ``local_end`` select a contiguous range of local
    experts (the shard owned by the current EP rank).

    Args:
        rt (Runtime): Native runtime handle.
        in_ (torch.Tensor): Input token tensor ``[total_tokens, hidden_size]``, any dtype
            (handled bytewise).
        out (torch.Tensor): Output token tensor ``[total_tokens, hidden_size]``, same
            dtype as ``in_``.
        counts (torch.Tensor): Per-source per-expert token count matrix
            ``[moe_ep_size, n_routed_experts]`` (int32).
        hidden_size (int): Hidden dimension per token.
        local_start (int): First local expert index (inclusive).
        local_end (int): Last local expert index (exclusive).
        forward (bool): ``True`` for forward permutation, ``False`` for reverse.

    Returns:
        None: ``out`` is written in place.
    """
    ...

def linear_att_proj(
    rt: Runtime,
    x: torch.Tensor,
    W_qkv: torch.Tensor,
    W_z: torch.Tensor,
    W_b: torch.Tensor,
    W_a: torch.Tensor,
    mix_qkv: torch.Tensor,
    z: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    m: int,
    n: int,
    v: int,
    h: int,
    k: int,
) -> None:
    """Linear attention projection.

    Args:
        rt (Runtime): Native runtime handle.
        x (torch.Tensor): Input tensor, shape ``[m, k]``, fp16 or bf16.
        W_qkv (torch.Tensor): QKV weight tensor, shape ``[n, k]``, same dtype.
        W_z (torch.Tensor): Z weight tensor, shape ``[v, k]``, same dtype.
        W_b (torch.Tensor): B weight tensor, shape ``[h, k]``, same dtype.
        W_a (torch.Tensor): A weight tensor, shape ``[h, k]``, same dtype.
        mix_qkv (torch.Tensor): Output mixed QKV tensor, shape ``[m, n]``, same dtype.
        z (torch.Tensor): Output z(gating parameters) tensor, shape ``[m, v]``, same dtype.
        b (torch.Tensor): Output b(beta input) tensor, shape ``[m, h]``, same dtype.
        a (torch.Tensor): Output a(decay input) tensor, shape ``[m, h]``, same dtype.
        m (int): Dimension of the input x(batch*seqlen).
        n (int): QKV weight dimension.
        v (int): Z weight dimension.
        h (int): B,A weight dimension.
        k (int): Hidden layer dimension.

    Returns:
        None: Output tensors are written in place.
    """
    ...

def transpose_1_2(rt: Runtime, input: torch.Tensor, output: torch.Tensor) -> None:
    """Transpose input 3D tensor along dimensions 1 and 2.

    Args:
        rt (Runtime): Native runtime handle.
        input (torch.Tensor): Input tensor of shape (b, m, n), fp16 or bf16.
        output (torch.Tensor): Output tensor of shape (b, n, m), same dtype.

    Returns:
        None: `output` is written in place.
    """
    ...

def linear_att_conv_and_silu_paged(
    rt: Runtime,
    mix_qkv: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    output: torch.Tensor,
    state_indices: torch.Tensor,
    *,
    cached_lens: Optional[torch.Tensor] = None,
    state_block_size: int = 0,
    aligned: bool = False,
    state_layout: int = 1,
    chan_offset: int = 0,
) -> None:
    """Update native SD pages selected by INT32 indices or raw block tables.

    Layout 1 uses [P,rows,C] and offset zero. Layout 2 uses the full
    interleaved [P,rows,3*C] pool with channel offsets 0/C/2*C.

    Three selector modes are supported:
    - Resolved 1D INT32 indices, without ``cached_lens``.
    - Raw 2D tables with contiguous columns, contiguous INT32 ``cached_lens``,
      and a positive ``state_block_size``. ``aligned=False`` selects column zero;
      otherwise column ``cached_lens // state_block_size`` is selected.
    - Widened 2D tables without ``cached_lens``, as used by model decode. For
      ``C <= 4`` legacy/narrow tables, column zero is the live page and
      ``readRow`` is zero. For ``C >= 5``, column ``C-3`` is the Conv live page
      and column ``C-2`` is ``readRow``; the kernel prefetches
      ``[readRow, readRow + K - 2]`` and writes the shifted ``K-1`` rows back to
      the page head. ``state_block_size`` and ``aligned`` do not participate in
      page lookup.
    All tensors must reside on the runtime's NPU. Null pages are never updated.
    Raw-table rows with nonpositive ``cached_lens`` are padding and never access state.
    """
    ...

def split_col(rt: Runtime, in_: torch.Tensor, /, outputs: List[torch.Tensor]) -> None:
    """Split tensor along column dimension into multiple outputs.

    ``rt`` and ``in_`` are positional-only: the binding names the input argument
    ``in``, a Python keyword, so it can never be passed by keyword from Python.

    Args:
        rt (Runtime): Native runtime handle.
        in_ (torch.Tensor): Input tensor to split, any rank >= 1, any dtype; split along
            the last dim.
        outputs (List[torch.Tensor]): List of output tensors (1..8 for the fused kernel),
            each sharing ``in_``'s dtype and leading dims, with the last dims summing to
            ``in_``'s last dim.

    Returns:
        None: Output tensors are written in place.
    """
    ...

def concat(rt: Runtime, inputs: List[torch.Tensor], out: torch.Tensor) -> None:
    """Concatenate input tensors into one contiguous byte buffer (1D pack).

    The inputs are laid out end-to-end by raw bytes into ``out``. ``out`` is
    treated as a flat byte buffer: its total byte size must equal the sum of the
    input byte sizes. Element dtype / shape of the inputs need not match; only
    bytes are packed. Used by the MoE packed-send path to stage one AllGather.

    Args:
        rt (Runtime): Native runtime handle.
        inputs (List[torch.Tensor]): Input tensors to pack (each viewed as bytes; dtypes
            and shapes may differ).
        out (torch.Tensor): Flat output buffer holding all inputs concatenated; its total
            byte size must equal the sum of the input byte sizes.

    Returns:
        None: ``out`` is written in place.
    """
    ...

def concat_col(rt: Runtime, inputs: List[torch.Tensor], out: torch.Tensor) -> None:
    """Concatenate input tensors along the last (column) dimension.

    Unlike :func:`concat` (a flat byte pack), this is a typed column concat:
    inputs must share dtype and leading dims. Each input's leading-dim product
    (``times``) is identical; the last dim is the per-input column width. The
    output is ``[times, sum(inputs last dim)]`` with the per-input column chunks
    gathered into each row by a single fused kernel launch (1..8 inputs).

    Args:
        rt (Runtime): Native runtime handle.
        inputs (List[torch.Tensor]): Input tensors, each with the same dtype and
            leading dims (``times``); the last dim is the per-input column width.
        out (torch.Tensor): Output tensor, shape ``[times, sum(inputs last dim)]``,
            same dtype as the inputs.

    Returns:
        None: ``out`` is written in place.
    """
    ...

def split(
    rt: Runtime,
    in_: torch.Tensor,
    /,
    outputs: List[torch.Tensor],
    sizes: List[int],
    num_packets: int,
) -> None:
    """Split a contiguous byte buffer into outputs, repeated across packets.

    ``rt`` and ``in_`` are positional-only: the binding names the input argument
    ``in``, a Python keyword, so it can never be passed by keyword from Python.

    ``in_`` holds ``num_packets`` interleaved packets, each ``sum(sizes)``
    bytes. For packet ``i`` and output ``j``, ``sizes[j]`` bytes are copied from
    ``in_ + i*sum(sizes) + offset_j`` into ``outputs[j] + i*sizes[j]``. Each
    output is treated as a flat byte buffer of size ``num_packets * sizes[j]``
    bytes. Used by the MoE packed-recv path to deinterleave one AllGather result.

    Args:
        rt (Runtime): Native runtime handle.
        in_ (torch.Tensor): Flat input buffer holding all packets; byte size must equal
            ``sum(sizes) * num_packets``.
        outputs (List[torch.Tensor]): Output buffers, one per segment (len == len(sizes));
            each must hold at least ``sizes[j] * num_packets`` bytes.
        sizes (List[int]): Byte size of each segment within a single packet.
        num_packets (int): Number of interleaved packets in ``in_``.

    Returns:
        None: Output tensors are written in place.
    """
    ...

def beta_decay(
    rt: Runtime,
    b: torch.Tensor,
    a: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
    bsz: int,
    seqlen: int,
    num_v_heads: int,
) -> None:
    """Calculate beta and decay for linear attention.

    Args:
        rt (Runtime): Native runtime handle.
        b (torch.Tensor): b input tensor, shape ``[bsz, seqlen, num_v_heads]``, fp32/fp16/bf16
            (same as ``a``).
        a (torch.Tensor): a input tensor, same shape/dtype as ``b``.
        A_log (torch.Tensor): Learnable decay parameters (log-space; the kernel applies
            exp to it), shape ``[num_v_heads]``.
        dt_bias (torch.Tensor): Time bias, shape ``[num_v_heads]``.
        beta (torch.Tensor): beta output tensor, shape ``[bsz, seqlen, num_v_heads]``.
        g (torch.Tensor): g(decay) output tensor ``g = -exp(A_log) * softplus(a + dt_bias)``,
            shape ``[bsz, seqlen, num_v_heads]``; activation dtype or FP32.
            With FP32 g, A_log/dt_bias may independently use activation dtype or FP32.
        bsz (int): Batch size.
        seqlen (int): Sequence length.
        num_v_heads (int): Number of value heads.

    Returns:
        None: Output tensors are written in place.
    """
    ...

def recurrent_gated_delta_rule_paged(
    rt: Runtime,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
    state: torch.Tensor,
    out: torch.Tensor,
    state_indices: torch.Tensor,
    num_key_heads: int,
    num_value_heads: int,
    k_dim: int,
    v_dim: int,
    *,
    cached_lens: Optional[torch.Tensor] = None,
    state_block_size: int = 0,
    aligned: bool = False,
) -> None:
    """Single-token GDN on native [P, Hv, V, K] pages, updated in place.

    Q/K are [B, Hk*K], value/out [B, Hv*V], beta/log-decay g [B, Hv].
    Activations are contiguous FP32/FP16/BF16; state has the same dtype or FP32; g may independently be FP32.
    Hk must divide Hv, K is a multiple of 16 up to 128, V is 64 or 128.
    Physical page padding and storage offsets are supported. INT32 page IDs
    <= 0 produce zero output and never access/update state. Q/K must already
    be normalized. The binding synchronizes; model execution launches directly.
    Three selector modes are supported:
    - Resolved 1D INT32 indices, without ``cached_lens``.
    - Raw 2D tables with contiguous columns, contiguous INT32 ``cached_lens``,
      and a positive ``state_block_size``. ``aligned=False`` selects column zero;
      otherwise column ``cached_lens // state_block_size`` is selected.
    - Widened 2D tables without ``cached_lens``, as used by model decode. Column
      zero of the supplied table view is selected; ``state_block_size`` and
      ``aligned`` do not participate in page lookup.
    All tensors must reside on the runtime's NPU.
    Raw-table rows with nonpositive ``cached_lens`` are padding and never access state.
    """
    ...

def einsum_mht_hdt_mhd(
    rt: Runtime,
    mht: torch.Tensor,
    hdt: torch.Tensor,
    mhd: torch.Tensor,
    m: int,
    h: int,
    t: int,
    d: int,
    weight_nz: bool = False,
) -> None:
    """Batched matmul for ``mhd = einsum("mht,hdt->mhd", mht, hdt)``.

    The right operand ``hdt`` has a head-major layout (``[h, d, t]``), which the
    kernel consumes via the matmul non-transpose path (transpose=0, loading
    ND2NZ with ``t`` as the row stride). The output ``mhd`` is laid
    out as ``[m, h, d]`` with the head dimension ``h`` kept as an outer loop.

    Args:
        rt (Runtime): Native runtime handle.
        mht (torch.Tensor): Left operand of shape ``[m, h, t]``, fp16 or bf16 (all three
            same dtype).
        hdt (torch.Tensor): Right operand of shape ``[h, d, t]``, same dtype.
        mhd (torch.Tensor): Output tensor of shape ``[m, h, d]``, same dtype.
        m (int): Outer batch dimension (token count).
        h (int): Head dimension.
        t (int): Inner reduction dimension.
        d (int): Output feature dimension.
        weight_nz (bool): Deprecated: ignored (nz is auto-detected); will be removed.

    Returns:
        None: ``mhd`` is written in place.
    """
    ...

def einsum_mht_htd_mhd(
    rt: Runtime,
    mht: torch.Tensor,
    htd: torch.Tensor,
    mhd: torch.Tensor,
    m: int,
    h: int,
    t: int,
    d: int,
    weight_nz: bool = False,
) -> None:
    """Batched matmul for ``mhd = einsum("mht,htd->mhd", mht, htd)``.

    The right operand ``htd`` has a head-row layout (``[h, t, d]``), which the
    kernel consumes via the matmul transpose path (transpose=1). The output ``mhd``
    is laid out as ``[m, h, d]`` with the head dimension ``h`` kept as an outer
    loop.

    Args:
        rt (Runtime): Native runtime handle.
        mht (torch.Tensor): Left operand of shape ``[m, h, t]``, fp16 or bf16 (all three
            same dtype).
        htd (torch.Tensor): Right operand of shape ``[h, t, d]``, same dtype.
        mhd (torch.Tensor): Output tensor of shape ``[m, h, d]``, same dtype.
        m (int): Outer batch dimension (token count).
        h (int): Head dimension.
        t (int): Inner reduction dimension.
        d (int): Output feature dimension.
        weight_nz (bool): Deprecated: ignored (nz is auto-detected); will be removed.

    Returns:
        None: ``mhd`` is written in place.
    """
    ...

def unpack_activation(
    rt: Runtime,
    input: torch.Tensor,
    output: torch.Tensor,
) -> None:
    """Split int8 tensor to low/high int4 tensor.

    Args:
        rt (Runtime): Native runtime handle.
        input (torch.Tensor): input int8 tensor, shape ``[m, n]`` with ``n`` even.
        output (torch.Tensor): output low/high int4 tensor, shape ``[2*m, n/2]`` int8,
            interleaved: row ``2*r`` holds the low nibbles and row ``2*r + 1`` the
            high nibbles of input token ``r``.

    Returns:
        None: Output tensors are written in place.
    """
    ...

def print(x: torch.Tensor, *, name: str = "", row: int = 6, col: int = 6) -> None:
    """Print a tensor preview for debugging.

    Args:
        x (torch.Tensor): Tensor to print.
        name (str): Optional label shown in output.
        row (int): Number of rows to print.
        col (int): Number of columns to print.

    Returns:
        None: Output is emitted to native stdout.
    """
    ...

def get_tile_size_of_cached_kv(
    cached_lens: List[int],
    query_lens: List[int],
    head_num_in_group: int,
    n_kv_heads: int,
    block_size: int,
    aic_num: int,
) -> int:
    """Get optimal tile size for cached KV based on workload.

    This function computes the optimal tile size for flash attention
    based on the current workload characteristics including cached KV
    lengths and query lengths.

    Args:
        cached_lens (List[int]): Per-sample cached KV token lengths.
        query_lens (List[int]): Per-sample query token lengths.
        head_num_in_group (int): Number of heads in each attention group.
        n_kv_heads (int): Number of key/value heads.
        block_size (int): KV cache block size.
        aic_num (int): Number of AI cores available.

    Returns:
        int: Optimal tile size for cached KV in flash attention.
    """
    ...

def hc_act(
    rt: Runtime,
    mixes: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    hc_mult: int,
    eps: float,
    sinkhorn_iters: int,
    x_resid: torch.Tensor,
    output: torch.Tensor,
) -> None:
    """Hyper-Connection gate activation.

    Computes pre/post/comb gates from `mixes`:
      pre  = sigmoid(mixes[:, :K]       * scale[0] + base[:K])           + eps
      post = 2 * sigmoid(mixes[:, K:2K] * scale[1] + base[K:2K])
      comb = sinkhorn(softmax(mixes[:, 2K:] * scale[2] + base[2K:]) + eps)
    where K = hc_mult. `mixes` [n, mix_hc] (mix_hc = (2+K)*K), `hc_scale` [3],
    `hc_base` [mix_hc]; all fp32. Head mode is auto-detected when
    `hc_base.numel() == hc_mult` (only pre runs, post/comb untouched). `pre` is
    consumed internally and never written to GM.

    Args:
        rt (Runtime): Native runtime handle.
        mixes (torch.Tensor): Gate pre-activation [n, mix_hc] fp32, where
            ``mix_hc = (2+hc_mult)*hc_mult``.
        hc_scale (torch.Tensor): Per-segment scale [3] fp32 (or [1] in head mode).
        hc_base (torch.Tensor): Per-segment bias [mix_hc] fp32 (or [hc_mult] head).
        post (torch.Tensor): Output post gate [n, hc_mult] fp32 (empty in head mode).
        comb (torch.Tensor): Output comb [n, hc_mult*hc_mult] fp32 (empty in head mode).
        hc_mult (int): Hyper-connection multiplier K.
        eps (float): Epsilon added to pre, to the softmax input, and to every Sinkhorn
            denominator.
        sinkhorn_iters (int): Sinkhorn normalization iterations.
        x_resid (torch.Tensor): Merge input [n, hc_mult, hidden] bf16.
        output (torch.Tensor): Merge output [n, hidden] bf16.

    Returns:
        None: `post`/`comb`/`output` written in place.
    """
    ...

def hc_post(
    rt: Runtime,
    x: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    residual: torch.Tensor,
    y: torch.Tensor,
    m: int,
    hc_mult: int,
    hidden: int,
) -> None:
    """Hyper-Connection post-activation merge (DeepSeek-V4).

    y[m,k,D] = post[m,k]*x[m,D] (broadcast) + sum_h comb[m,h*H+k]*residual[m,h,D]:
    `comb` contracts the source stream h and indexes the output stream k, i.e. the
    flat layout is source-major. `x` [m, hidden] bf16, `post` [m, hc_mult] fp32,
    `comb` [m, hc_mult*hc_mult] fp32, `residual` [m, hc_mult, hidden] bf16,
    `y` [m, hc_mult, hidden] bf16. `residual` may alias `y` (in-place): all sources
    are read before any output is written.

    Args:
        rt (Runtime): Native runtime handle.
        x (torch.Tensor): Submodule output [m, hidden] bf16.
        post (torch.Tensor): Post gate [m, hc_mult] fp32.
        comb (torch.Tensor): Comb matrix [m, hc_mult*hc_mult] fp32.
        residual (torch.Tensor): Residual stream [m, hc_mult, hidden] bf16 (may alias ``y``).
        y (torch.Tensor): Output [m, hc_mult, hidden] bf16.
        m (int): Token count.
        hc_mult (int): Hyper-connection multiplier H.
        hidden (int): Hidden dimension D.

    Returns:
        None: `y` written in place.
    """
    ...

def hc_split_sinkhorn(
    rt: Runtime,
    mixes: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    pre: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    hc_mult: int,
    eps: float,
    sinkhorn_iters: int,
) -> None:
    """Hyper-Connection gate activation, defused (DeepSeek-V4).

    Computes the same pre/post/comb gates as :func:`hc_act`'s gate stage, but
    writes **all three** to GM (including ``pre``, which :func:`hc_act` consumes
    internally). The merge is performed separately by :func:`hc_pre`.

      pre  = sigmoid(mixes[:, :K]       * scale[0] + base[:K])           + eps
      post = 2 * sigmoid(mixes[:, K:2K] * scale[1] + base[K:2K])
      comb = sinkhorn(softmax(mixes[:, 2K:] * scale[2] + base[2K:]) + eps)

    where ``K = hc_mult``. ``mixes`` ``[n, mix_hc]`` (``mix_hc = (2+K)*K``),
    ``hc_scale`` ``[3]``, ``hc_base`` ``[mix_hc]``; all fp32. Head mode is
    auto-detected when ``hc_base.numel() == hc_mult`` (only ``pre`` runs;
    ``post``/``comb`` are not written and may be passed empty).

    Args:
        rt (Runtime): Native runtime handle.
        mixes (torch.Tensor): Gate pre-activation ``[n, mix_hc]`` fp32, where
            ``mix_hc = (2+hc_mult)*hc_mult``.
        hc_scale (torch.Tensor): Per-segment scale ``[3]`` fp32 (or ``[1]`` in
            head mode).
        hc_base (torch.Tensor): Per-segment bias ``[mix_hc]`` fp32 (or
            ``[hc_mult]`` in head mode).
        pre (torch.Tensor): Output pre gate ``[n, hc_mult]`` fp32. Always
            written (including head mode).
        post (torch.Tensor): Output post gate ``[n, hc_mult]`` fp32 (empty in
            head mode).
        comb (torch.Tensor): Output comb ``[n, hc_mult*hc_mult]`` fp32 (empty
            in head mode).
        hc_mult (int): Hyper-connection multiplier K.
        eps (float): Epsilon added to pre, to the softmax input, and to every
            Sinkhorn denominator.
        sinkhorn_iters (int): Sinkhorn normalization iterations.

    Returns:
        None: `pre`/`post`/`comb` written in place.
    """
    ...

def hc_pre(
    rt: Runtime,
    x_resid: torch.Tensor,
    pre: torch.Tensor,
    output: torch.Tensor,
    m: int,
    hc_mult: int,
    hidden: int,
) -> None:
    """Hyper-Connection pre-activation merge, defused (DeepSeek-V4).

    Collapses the hc copies into one, weighted by ``pre``::

        y[m, hidden] = sum_h pre[m, h] * x[m, h, hidden]

    fp32 accumulate, bf16 output. This is the merge segment of :func:`hc_act`
    split out as its own kernel — it consumes the ``pre`` written to GM by
    :func:`hc_split_sinkhorn`. Mirrors ``inference/model.py:hc_pre``::

        y = torch.sum(pre_mix.unsqueeze(-1) * x.float(), dim=2)

    Args:
        rt (Runtime): Native runtime handle.
        x_resid (torch.Tensor): Merge input ``[n, hc_mult, hidden]`` bf16.
        pre (torch.Tensor): Pre gate ``[n, hc_mult]`` fp32 (read from GM; the
            :func:`hc_split_sinkhorn` output).
        output (torch.Tensor): Merge output ``[n, hidden]`` bf16.
        m (int): Token count ``n``.
        hc_mult (int): Hyper-connection multiplier K.
        hidden (int): Hidden dimension D.

    Returns:
        None: `output` written in place.
    """
    ...

def hc_pre_fused(
    rt: Runtime,
    x: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    output: torch.Tensor,
    hc_mult: int,
    norm_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
    merge_mode: int,
    pre: Optional[torch.Tensor] = None,
    pre_mix: Optional[torch.Tensor] = None,
) -> None:
    """Whole ForwardHcPre pipeline in one mixed-core launch (DeepSeek-V4).

    Fuses the ``rmsnorm -> matmul -> hc_act gates -> merge`` operator chain
    (norm_bfloat16_t / matmul_float / hc_act_float / hc_pre_bfloat16_t) into a
    single ``KERNEL_TYPE_MIX_AIC_1_2`` kernel: AIVs RMSNorm row tiles into an fp32
    workspace, the paired AIC runs the fp32 GEMM per tile, then the AIVs run the
    hc_act gates + Sinkhorn and the pre-sum merge on the tile's rows::

        x_norm[m, hc_dim]  = rmsnorm(x[m, hc_dim])                  # bf16 -> fp32
        mixes[m, mix_hc]   = x_norm @ hc_fn.T
        pre[m, K]          = sigmoid(mixes[:, :K] * scale[0] + base[:K]) + eps
        post[m, K]         = 2 * sigmoid(mixes[:, K:2K] * scale[1] + base[K:2K])
        comb[m, K*K]       = sinkhorn(softmax(mixes[:, 2K:] * scale[2] + base[2K:]) + eps)
        y[m, hidden]       = sum_h pre[m, h] * x[m, h, hidden]

    Bitwise-equal to the composed host-op chain for m > 32 (same matmul class + tiling;
    the norm/act row math replicates norm.h / hc_act.h). The decode split-K path at
    m <= 32 re-associates the fp32 k-sum and matches to tolerance instead; see
    kernels/hc_pre_fused.h.

    Args:
        rt (Runtime): Native runtime handle.
        x (torch.Tensor): Residual ``[m, hc_mult * hidden]`` bf16 (the norm input and
            merge source; 3-D callers flatten first, as ForwardHcPre does).
        hc_fn (torch.Tensor): GEMM weight ``[mix_hc, hc_dim]`` fp32.
        hc_scale (torch.Tensor): Per-segment scale ``[3]`` fp32 (``[1]`` in head mode).
        hc_base (torch.Tensor): Per-segment bias ``[mix_hc]`` fp32.
        post (torch.Tensor): Post gate ``[m, hc_mult]`` fp32 out (unused in head mode).
        comb (torch.Tensor): Sinkhorn matrix ``[m, hc_mult * hc_mult]`` fp32 out
            (unused in head mode).
        output (torch.Tensor): Merge output ``[m, hidden]`` bf16 out (merge_mode 1/2).
        hc_mult (int): Hyper-connection multiplier K (1..7).
        norm_eps (float): RMSNorm epsilon.
        hc_eps (float): Epsilon added to pre and to every Sinkhorn denominator.
        sinkhorn_iters (int): Sinkhorn normalization iterations.
        merge_mode (int): 0 = write pre/post/comb only (hc_split_sinkhorn equivalent,
            ``pre`` is the output, ``output`` unused); 1 = merge with the in-kernel pre
            (hc_act V4 equivalent, ``pre`` unused); 2 = write the sinkhorn ``pre`` AND
            merge with the external ``pre_mix`` routing weights (V4.1, replaces the
            trailing :func:`hc_pre` launch).
        pre (Optional[torch.Tensor]): ``[m, hc_mult]`` fp32 pre out (merge_mode 0/2);
            a scratch is pooled internally when omitted under merge_mode 2.
        pre_mix (Optional[torch.Tensor]): ``[m, hc_mult]`` fp32 external merge
            coefficients (merge_mode 2 only).

    Returns:
        None: `post`/`comb`/`pre`/`output` written in place per merge_mode.
    """
    ...

def silu_gate_mul(
    *,
    rt: Runtime,
    normed: torch.Tensor,
    gate: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """FP32 normed times SiLU(gate), rounded once to BF16/FP16 out; all [T,D]."""
    ...

def recurrent_gated_delta_rule_prefill_paged(
    *,
    rt: Runtime,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
    state: torch.Tensor,
    out: torch.Tensor,
    indices: torch.Tensor,
    starts: torch.Tensor,
    initial: torch.Tensor,
    num_key_heads: int,
    num_value_heads: int,
    k_dim: int,
    v_dim: int,
) -> None:
    """Recurrent gated delta rule prefill over native [P, Hv, V, K] pages.

    Q/K are [T, Hk*K], value/out [T, Hv*V], beta/log-decay g [T, Hv], with T
    the packed token total. Starts is contiguous INT32[B+1] and initial is
    INT32[B]: a zero initial flag starts from zero state, nonzero continues
    from the current page. Activations are contiguous FP32/FP16/BF16; state
    has the same dtype or FP32; g may independently be FP32. Hk must divide
    Hv with Hv <= 4096 (XLITE_GDN_GATE_CAP), K is a multiple of 16 up to 128,
    V is 64 or 128. Token recurrence is sequential within each state tile
    (not FLA chunked WY). Indices is INT32 1D [B] (legacy) or 2D [B,C] with
    C == 1 or C >= 5: token t of span [start,end) writes col 1+(t-start)
    while within [1,C-4] (zero page = null); col C-3 is reserved for the
    conv page; the span-final token commits to the col-0 page when its
    snapshot target is null or beyond those columns (1D keeps the legacy
    final-state commit). For non-spec rows, col 1 aliases the col-0 live
    page and other snapshot columns are null, so every span length persists
    the final live state.
    INT32 page IDs <= 0 produce zero output and never access/update state;
    empty segments leave the page untouched. Q/K must already be normalized.
    The binding synchronizes.
    """
    ...

def conv1d_and_silu_prefill_paged(
    *,
    rt: Runtime,
    input: torch.Tensor,
    state: torch.Tensor,
    weight: torch.Tensor,
    output: torch.Tensor,
    indices: torch.Tensor,
    starts: torch.Tensor,
    initial: torch.Tensor,
    state_layout: int = 1,
    chan_offset: int = 0,
) -> None:
    """Packed [T,C] Conv/SiLU on native [P,rows>=W-1,C] pages.

    indices is INT32[B,C] (C==1 legacy or C>=3): page col 0 for C<=4, col
    C-3 for C>=5 (dedicated MTP conv page), readRow col C-2, writeRows col
    C-1 (C==1 defaults 0 and W-1). Verify spans commit
    staged[1:] for writeRows rows; page zero is a null sentinel.
    Layout 2 reads/writes interleaved [P,rows,3*C] pages using chan_offset
    and row stride 3*C; layout 1 uses row stride C and offset zero.

    Starts is contiguous INT32[B+1], initial is INT32[B]. Initial zero ignores
    prior state. Empty segments and null pages leave all state unchanged.
    Conv rounds to activation dtype before SiLU in this Prefill path.
    """
    ...

def recurrent_gated_delta_rule_kda_paged(
    rt: Runtime,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    beta: torch.Tensor,
    gate: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state: torch.Tensor,
    out: torch.Tensor,
    state_indices: torch.Tensor,
    num_key_heads: int,
    num_value_heads: int,
    k_dim: int,
    v_dim: int,
    scale: float,
    lower_bound: float,
    norm_eps: float,
    *,
    cached_lens: Optional[torch.Tensor] = None,
    state_block_size: int = 0,
    aligned: bool = False,
) -> None:
    """Single-token KDA safe-gate recurrent on native [P, Hv, V, K] pages, updated in place.

    KDA safe-gate variant of :func:`recurrent_gated_delta_rule_paged`: the gate is per-K-head
    (``gate`` is [B, Hk*K], not [B, Hv]) and beta/decay are computed inside the kernel
    from the safe-gate parameters ``a_log`` [Hk] / ``dt_bias`` [Hk*K] (both FP32) with
    ``lower_bound`` clamping and ``norm_eps`` L2 normalization; ``beta`` is the [B, Hv]
    beta input. Q/K are [B, Hk*K], value/out [B, Hv*V]. Activations are contiguous
    FP32/FP16/BF16; state has the same dtype or FP32. Hk must divide Hv, K is a multiple
    of 16 up to 128, V is a multiple of 64 up to 128. Page metadata follows the same
    contract as :func:`recurrent_gated_delta_rule_paged` (raw tables / resolved indices,
    INT32 page IDs <= 0 never access state). The binding synchronizes.
    """
    ...

def recurrent_gated_delta_rule_kda_prefill_paged(
    rt: Runtime,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    beta: torch.Tensor,
    gate: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state: torch.Tensor,
    out: torch.Tensor,
    indices: torch.Tensor,
    starts: torch.Tensor,
    initial: torch.Tensor,
    num_key_heads: int,
    num_value_heads: int,
    k_dim: int,
    v_dim: int,
    scale: float,
    lower_bound: float,
    norm_eps: float,
) -> None:
    """KDA safe-gate prefill over native [P, Hv, V, K] pages (safe-gate variant).

    Same packing contract as :func:`recurrent_gated_delta_rule_prefill_paged` (Q/K [T, Hk*K],
    value/out [T, Hv*V], beta [T, Hv], starts INT32[B+1], initial INT32[B]; indices follows
    the widened MTP table contract: 1D [B] legacy or 2D [B,C] with C == 1 or C >= 5, token t
    of span [start,end) snapshots to col 1+(t-start) while within [1,C-4] (col C-3 is the
    conv page) and the span-final token commits to the col-0 page when its snapshot target
    is null or beyond those columns; non-spec rows alias col 1 to the live page, so every
    span length persists the final state) with the KDA per-K-head raw gate:
    beta/decay derived in-kernel from FP32 ``a_log`` [Hk] / ``dt_bias`` [Hk*K] with
    ``lower_bound`` clamping and ``norm_eps`` L2 normalization. Token recurrence is
    sequential within each state tile (not FLA chunked WY). The binding synchronizes.
    """
    ...

def hc_mean_collapse(rt: Runtime, input: torch.Tensor, output: torch.Tensor, m: int, hc_mult: int, hidden: int) -> None:
    """Mean-collapse the MHC streams: ``output[m, hidden] = (1/hc_mult) * sum_h input[m, h*hidden + j]``.

    Weight-free reduction over the ``hc_mult`` residual streams (GLM-5.3 head has no
    hc_head param). Accumulation is fp32 inside the kernel; only BF16/FP16 hidden state
    is wired (input/output must match dtype). Kernel limits, enforced fail-closed:
    ``hidden`` must be a multiple of 64 and the fp32 working set must fit the 192KB UB
    budget. The binding synchronizes.
    """
    ...

def kpool_tail_compress_and_spill(
    rt: Runtime,
    tail_cache: torch.Tensor,
    indexer_cache: torch.Tensor,
    k: torch.Tensor,
    gate: torch.Tensor,
    ape: torch.Tensor,
    positions: torch.Tensor,
    query_start_loc: torch.Tensor,
    lens: torch.Tensor,
    cached_lens: torch.Tensor,
    slot_mapping: torch.Tensor,
    tail_block_table: torch.Tensor,
    head_dim: int,
    kpool: int,
    main_block_size: int,
) -> None:
    """GLM5 kpool compression: fold pooled indexer keys into the main cache and spill the tail ring.

    Two launches over one binding. Compress: for each current-step token, the pooled
    write slot ``mainSlot/kpool`` in the paged indexer cache is filled from the request's
    tail ring (``tail_cache`` [blocks, cap, 2*head_dim] FP32, each row one pool slot's
    ``[k | gate]`` pair) using the FP32 additive bias ``ape`` [kpool, head_dim] before softmax
    (FP32). Spill: the new tail tokens' ``k``/``gate`` (both FP32, [tokens, head_dim]) are
    appended to each request's ring row. ``k``/``gate`` are the fused FP32 projections for
    the current tokens; metadata tensors follow the family convention (positions INT64,
    the rest INT32). The tail ring capacity must be >= kpool and ``main_block_size`` a
    multiple of kpool; headDim <= 256 and kpool <= 8 (kernel budget). The binding synchronizes.
    """
    ...

def engram_gate(
    rt: Runtime,
    hidden: torch.Tensor,
    kv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    mask: torch.Tensor,
    out: torch.Tensor,
    hc_mult: int,
    dim: int,
    eps: float,
    hidden_residual: torch.Tensor = ...,
) -> None:
    """DeepSeek-V4.1 engram fused gate + residual inject (AIV), post-wkv.

    Per (token, hc-branch)::

        rstd = rsqrt(mean(h^2)+eps) * rsqrt(mean(key^2)+eps)
        dot  = sum(h * (qw*kw) * key) * rstd * dim^-0.5
        gate = sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot))
        gate = mask ? gate : 0
        out  = hidden_residual + gate * value

    ``hidden`` is the gate-math basis; ``hidden_residual`` is the residual-stream basis
    for the inject add. For rotated checkpoints (value_projection_rotated), the caller
    passes the un-rotated hidden as ``hidden`` and the rotated residual as
    ``hidden_residual``; for unrotated checkpoints, ``hidden_residual`` is omitted
    (defaults to aliasing ``hidden``).

    Args:
        rt (Runtime): Native runtime handle.
        hidden (torch.Tensor): Gate-math hidden ``[T, hc_mult, dim]`` bf16.
        kv (torch.Tensor): post-wkv ``[T, (hc_mult+1)*dim]`` (hc_mult*dim key ++ dim value).
        q_weight (torch.Tensor): ``[hc_mult, dim]`` bf16.
        k_weight (torch.Tensor): ``[hc_mult, dim]`` bf16.
        mask (torch.Tensor): ``[T]`` int32 token eligibility (nonzero = active).
        out (torch.Tensor): ``[T, hc_mult, dim]`` bf16 output.
        hc_mult (int): Hyper-connection multiplier.
        dim (int): Hidden dimension.
        eps (float): RMSNorm epsilon.
        hidden_residual (torch.Tensor): residual-stream-basis hidden ``[T, hc_mult, dim]``
            bf16, or undefined (aliases ``hidden``).
    """
    ...

def hccl_buffer_mb(msg_bytes: int, ranks: int) -> int:
    """HCCL communication buffer size (MB) for one communicator.

    Mirrors the policy xlite applies when it creates the TP/DP/EP communicators: the payload
    is split across ranks, both directions are counted and the result is rounded up to whole
    MB with a 1 MB floor. Sizes are never clamped: a larger payload legitimately needs a
    larger buffer, and transfers are then split rather than failed.

    Args:
        msg_bytes (int): Largest single collective payload (bytes) this communicator can
            issue. ``0`` means "unknown" and yields ``0``: the communicator is then created
            without a per-domain buffer size.
        ranks (int): Rank count of that communicator (``0`` is treated as 1).

    Returns:
        int: Buffer size in MB that xlite passes to ``HcclCommInitRootInfoConfig``.
    """
    ...

def compute_collective_msg_bytes(
    tokens: int,
    hidden_size: int,
    n_routed_experts: int,
    n_act_experts: int,
    moe_ep_size: int,
    def_dp_size: int,
    elem_bytes: int,
) -> tuple[int, int, int]:
    """Payload bytes of the largest message each collective can issue, as ``[tp, dp, ep]``.

    This is the arithmetic behind :meth:`Model.init_tensor_pool_for`, split out so the
    formulas can be checked without loading a model. Every argument is a plain scalar:

    - ``tp``: ``tokens * hidden_size * elem_bytes`` — collectives move hidden states.
    - ``ep``: ``tp * n_act_experts`` when both ``n_act_experts > 0`` and ``moe_ep_size > 1``,
      else ``0`` — MoE dispatch sends each token to its topK experts.
    - ``dp``: ``(tp + tokens*n_routed_experts*elem_bytes + tokens*n_routed_experts/8) * def_dp_size``
      when ``def_dp_size > 1``, else ``0`` — all-gather packs activations, gate weights and
      the BIT1 routing mask (one bit per expert), replicated once per DP rank.

    Args:
        tokens (int): Token budget for one forward, already rounded up to whole TP ranks.
        hidden_size (int): Transformer hidden width.
        n_routed_experts (int): Total routed experts (not the topK count).
        n_act_experts (int): topK, the experts each token is routed to.
        moe_ep_size (int): Expert-parallel size; ``1`` means no cross-rank dispatch.
        def_dp_size (int): Data-parallel size; ``1`` means no all-gather.
        elem_bytes (int): Bytes per activation element (2 for BF16/FP16).

    Returns:
        tuple[int, int, int]: ``(tp, dp, ep)`` in bytes. Negative inputs are treated as ``0``.
    """
    ...
