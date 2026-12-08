#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""DeepSeek-V4.1-Flash (w8a8) reference + xlite test model.

The V4.1 counterpart of ``deepseek_v4.py``: a native ``forward_naive`` path
(PyTorch reference ported from the official ``inference/{engram,model}.py`` and
the vllm-ascend ``engram/`` package) and a ``forward_xlite`` path that wires the
same weights into the xlite C++ ``Model`` exactly the way the production adapter
(``vllm_ascend/xlite/xlite.py:DeepseekV41XliteModel``) does. xlite's C++ V4.1
support (v41_roles, engram_layer_ids, set_engram_inputs, ForwardLayersMhcEngram,
idx_w_k/idx_k_norm) now exists, so the xlite path is real, not stubbed.

V4.1-Flash-w8a8 vs V4-Flash-w8a8 (load-bearing differences, all ported here):

* **Engram** -- n-gram hash lookups added into the residual stream at
  ``engram_layer_ids`` ([1, 14]). Each layer owns one huge int8 hash table
  (per-32-group e8m0 scale) looked up by n-gram hashes of the token ids. The
  gate undoes the checkpoint's QuaRot global rotation before scoring, because
  ``q_weight``/``k_weight`` live in the original basis while the residual stream
  is QuaRot-rotated. The xlite path runs the hash + lookup here and hands the
  dequantized rows + token mask to ``Runtime.set_engram_inputs``; the C++
  ``ForwardLayersMhcEngram`` runs ``wkv`` + the gate math itself.

* **Role-driven attention** -- only ``kv_source_layers`` ([2, 8, 14, 20]) compress
  their own KV and own the index keys (``owns_k`` = kv_source ∧ index_source);
  consumer ``index_source_layers`` alias a source's ``index_k``/``compress_kv``
  through ``SharedAttentionRuntime``. V4.1 has no ``ape``, no overlap, no second
  indexer-compressor (``idxComp``); ratio==1 compressor bypasses (bf16 wkv+norm
  only); ratio==2 keeps the fp32 wkv/wgate + fp32 state gate.

* **Candidate pre-filter** -- a two-level top-k: layer 20 pins candidate blocks,
  later index sources score only inside them.

* **hc_collapse, no hc_head** -- the block ends with ``hc_pre`` (collapse the
  ``hc_mult`` copies); the C++ ``ForwardLayersMhcEngram`` does the collapse.

* **w8a8 scheme** (verified against ``quant_model_description.json`` + the
  dedicated engram shards): only ``attn.wq_b``, ``indexer.wq_b``, routed experts
  ``w1/w2/w3`` and shared experts ``w1/w2/w3`` are W8A8_DYNAMIC (int8); everything
  else (incl. ``attn.wkv``, ``wq_a``, ``wo_a/wo_b``, compressor, ``indexer.{wk,
  weights_proj,k_norm}``, ``engram.wkv``) is FLOAT bf16. ``engram.embed`` is
  **I8 + F8_E8M0** (verified from the safetensors header: `I8 [N,256]` +
  `F8_E8M0 [N,8]`, group_size=32), NOT fp8 e4m3. Experts use separate w1/w2/w3
  in the checkpoint; the model pre-merges them into one w13 tensor per expert
  (zero-copy halves, matching vllm ``gate_up_proj`` and the xlite
  ``se_up_gate``/``re_up_gate`` merged-weight contract). ⚠ ``engram.wkv`` is FLOAT -- binding a deq_scale to it is the
  DECISIVE-11 dummy-scale bug family; this model binds weight-only.

Deployment: TP8 DP2 EP16 (16 cards). Dense layers reduce within the TP group only
(MoE + engram embed use the global group for EP-wide summation). The native path
runs DP1 (generate.py forbids DP>1 on torch_npu); the xlite path runs the full
TP8 DP2 EP16 deployment.
"""

import math
import os
from dataclasses import dataclass, field
from dataclasses import fields as _dc_fields
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch_npu
from torch import nn

from tests.models.deepseek_kernel import weight_dequant
from tests.models.deepseek_v4_kernel import hc_split_sinkhorn, sparse_attn
from tests.models.weight_utils import (
    convert_pyslice_to_tensor,
    hf_model_weights_iterator,
    load_tensor_parallel_weights,
    logger,
)

# ----------------------------------------------------------------------------
# Process-wide globals. One model per process (same as V4). Dense layers run
# under a TP-only view (world_size<-tp_size, rank<-tp_rank); MoE and the engram
# embed shard over the FULL world (global_*). ``tp_group`` is the TP-only process
# group dense collectives reduce within (so DP replicas stay independent).
# ----------------------------------------------------------------------------
world_size = 1
rank = 0
global_rank = 0
global_world_size = 1
tp_group: Optional["dist.ProcessGroup"] = None

forward_backend = os.getenv("FORWARD_BACKEND", "torch_npu")
if forward_backend == "xlite":
    # CXA 5-tuple per-cache block sizes (adapter ``_cxa_block_sizes``):
    #   (indexer_state, indexer_k, compress_kv, state, swa_kv) = [8, 128, 128, 32, 128]
    # V4.1 storage block_size for indexer_k / compress_kv is config_bs // ratio
    # (tokens_per_state = compress_ratio), so ratio2 -> 64, ratio1 -> 128.
    cxa_block_sizes = [8, 128, 128, 32, 128]
    from xlite._C import (
        AttnCxA,
        AttnMetaV2,
        Model,
        ModelConfig,
        Runtime,
        ScoringFuncSqrtsoftplus,
        V41LayerRole,
    )


# ============================================================================
# ModelArgs. Field names mirror the V4.1 ``text_config`` JSON keys so the test
# harness (generate.py) can build it directly from config.json by filtering the
# top-level config to dataclass fields. ``text_config`` (the nested dict) is
# merged up in __post_init__, so a raw config.json works verbatim. Short-name
# properties (dim, n_layers, ...) adapt the ported native code that uses them.
# ============================================================================
@dataclass
class ModelArgs:
    max_batch_size: int = 4
    max_seq_len: int = 4096
    temperature: float = 1.0
    dtype: Literal["bf16", "fp8", "float16", "bfloat16"] = "bf16"
    vocab_size: int = 129280
    hidden_size: int = 5120
    moe_intermediate_size: int = 2304
    num_hidden_layers: int = 40
    num_attention_heads: int = 64
    num_key_value_heads: int = 1
    head_dim: int = 512
    qk_rope_head_dim: int = 64
    q_lora_rank: int = 1280
    o_lora_rank: int = 1024
    o_groups: int = 8
    sliding_window: int = 128
    norm_eps: float = 1e-20
    # moe
    n_routed_experts: int = 384
    n_shared_experts: int = 1
    num_experts_per_tok: int = 6
    scoring_func: Literal["softmax", "sigmoid", "sqrtsoftplus"] = "sqrtsoftplus"
    routed_scaling_factor: float = 1.5
    norm_topk_prob: bool = True
    swiglu_limit: float = 10.0
    # compress / yarn (one entry per layer incl. trailing MTP phantoms)
    compress_ratios: tuple[int, ...] = (
        0,
        0,
        2,
        2,
        2,
        2,
        2,
        2,
        2,
        2,
        2,
        2,
        2,
        2,
        2,
        2,
        2,
        2,
        2,
        2,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        0,
        0,
        0,
    )
    compress_rope_theta: float = 160000.0
    rope_theta: float = 10000.0
    rope_factor: float = 16.0
    beta_fast: int = 32
    beta_slow: int = 1
    original_seq_len: int = 65536
    max_position_embeddings: int = 1048576
    # indexer
    index_n_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 512
    # candidate two-level top-k
    candidate_source_layer_id: int = 20
    candidate_topk_blocks: int = 2048
    candidate_block_size: int = 8
    # role-driven KV planes
    kv_source_layer_ids: tuple[int, ...] = (2, 8, 14, 20)
    index_source_layer_ids: tuple[int, ...] = (2, 8, 14, 20, 24, 28, 32, 36)
    # hyper-connections
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6
    # engram
    engram_layer_ids: tuple[int, ...] = (1, 14)
    engram_num_embeddings: tuple[int, ...] = (384006168, 384016682)
    engram_max_ngram_size: int = 4
    engram_vocab_size: int = 16000000
    engram_n_heads: int = 8
    engram_head_dim: int = 256
    engram_pad_token_id: int = 2
    engram_compressed_vocab_size: int = 99092
    engram_rotation_config: dict | None = None
    # vision (VL); disabled for the text-only w8a8 reference run
    image_token_id: int = 129264
    vision_n_layers: int = 0
    # moe ep/tp (moe_ep_size feeds only the C++ config + EP weight sharding;
    # native MoE shards by global_world_size. Resolved in Transformer.__init__
    # to global_world_size unless XLITE_EP_SIZE overrides.)
    moe_ep_size: int = 16
    moe_tp_size: int = 1
    quantization: Literal["none", "w8a8"] = "w8a8"
    config_path: Path | None = None
    # nested config capture (config.json passes text_config as a sub-dict)
    text_config: dict | None = None

    def __post_init__(self):
        # config.json nests the real values under text_config; merge them up.
        if self.text_config:
            valid = {f.name for f in _dc_fields(self)} - {"text_config"}
            aliases = {"rms_norm_eps": "norm_eps"}  # config uses rms_norm_eps
            for k, v in self.text_config.items():
                setattr(self, aliases.get(k, k), v) if (aliases.get(k, k) in valid) else None
            rs = self.text_config.get("rope_scaling") or {}
            if rs:
                self.rope_factor = rs.get("factor", self.rope_factor)
                self.beta_fast = rs.get("beta_fast", self.beta_fast)
                self.beta_slow = rs.get("beta_slow", self.beta_slow)
                self.original_seq_len = rs.get("original_max_position_embeddings", self.original_seq_len)
            self.text_config = None
        if not getattr(self, "intermediate_size", None):
            self.intermediate_size = self.moe_intermediate_size
        # 离线 bench 裁层 (num_hidden_layers < 完整 40) 时, 裁剪范围外的 layer id 会悬空:
        # 按 self.layers[id] 取层 / C++ model.cpp 校验都会越界。Block range(n_layers) 本
        # 就不创建裁掉的层, 故过滤掉 >= n_layers 的 id 即可。engram_num_embeddings 与
        # engram_layer_ids 一一对应, 同步过滤避免索引错位。
        if self.num_hidden_layers < 40:
            n = self.num_hidden_layers
            keep = [(lid, ne) for lid, ne in zip(self.engram_layer_ids, self.engram_num_embeddings) if lid < n]
            self.engram_layer_ids = tuple(lid for lid, _ in keep)
            self.engram_num_embeddings = tuple(ne for _, ne in keep)
            self.kv_source_layer_ids = tuple(i for i in self.kv_source_layer_ids if i < n)
            self.index_source_layer_ids = tuple(i for i in self.index_source_layer_ids if i < n)
            if self.candidate_source_layer_id >= n:
                self.candidate_source_layer_id = -1

    # ---- short-name property aliases used by the ported native code ----
    @property
    def dim(self) -> int:
        return self.hidden_size

    @property
    def moe_inter_dim(self) -> int:
        return self.moe_intermediate_size

    @property
    def n_layers(self) -> int:
        return self.num_hidden_layers

    @property
    def n_heads(self) -> int:
        return self.num_attention_heads

    @property
    def n_activated_experts(self) -> int:
        return self.num_experts_per_tok

    @property
    def route_scale(self) -> float:
        return self.routed_scaling_factor

    @property
    def rope_head_dim(self) -> int:
        return self.qk_rope_head_dim

    @property
    def kv_source_layers(self):
        return self.kv_source_layer_ids

    @property
    def index_source_layers(self):
        return self.index_source_layer_ids

    @property
    def candidate_source_layer(self) -> int:
        return self.candidate_source_layer_id

    @property
    def engram_pad_id(self) -> int:
        return self.engram_pad_token_id

    @property
    def vision_enabled(self) -> bool:
        return self.vision_n_layers > 0


# ============================================================================
# w8a8 Linear primitives (ported from deepseek_v4.py). int8 weights carry
# per-row weight_scale/weight_offset and are dequantized to bf16 at forward time.
# ============================================================================
def linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    """Dequant int8 weight to bf16 then F.linear; bf16/fp32 weights pass through.
    V4.1 w8a8 reference path: weight-only dequant (activation quant skipped)."""
    assert bias is None
    if weight.element_size() > 1:
        return F.linear(x, weight, bias)
    offset = getattr(weight, "weight_offset", None)
    weight = weight_dequant(weight, weight.scale, offset)
    return F.linear(x, weight, bias)


class Linear(nn.Module):
    """bf16/fp32 or int8 (w8a8 per-channel) weight. int8 gets scale/offset."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False, dtype=None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        dtype = dtype or torch.bfloat16
        self.weight = nn.Parameter(torch.empty(out_features, in_features, dtype=dtype), requires_grad=False)
        if self.weight.element_size() == 1:  # int8
            self.weight.scale = self.scale = nn.Parameter(
                torch.empty(out_features, 1, dtype=torch.float32), requires_grad=False
            )
            self.weight.weight_offset = self.weight_offset = nn.Parameter(
                torch.empty(out_features, 1, dtype=torch.float32), requires_grad=False
            )
        else:
            self.register_parameter("scale", None)
            self.register_parameter("weight_offset", None)
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return linear(x, self.weight, self.bias)


class ColumnParallelLinear(Linear):
    """Shards output dim across TP ranks. No all-reduce on output."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False, dtype=None):
        assert out_features % world_size == 0, f"out_features {out_features} % world_size {world_size}"
        self.part_out_features = out_features // world_size
        super().__init__(in_features, self.part_out_features, bias, dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return linear(x, self.weight, self.bias)


class RowParallelLinear(Linear):
    """Shards input dim across TP ranks. All-reduce on output to sum partials."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False, dtype=None):
        assert in_features % world_size == 0, f"in_features {in_features} % world_size {world_size}"
        self.part_in_features = in_features // world_size
        super().__init__(self.part_in_features, out_features, bias, dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = linear(x, self.weight, None)
        if world_size > 1:
            y = y.float()
            dist.all_reduce(y, group=tp_group)
        if self.bias is not None:
            y += self.bias
        return y.type_as(x)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor):
        dtype = x.dtype
        w = self.weight.to(dtype)
        x = x.float()
        var = x.square().mean(-1, keepdim=True)
        x = x * torch.rsqrt(var + self.eps)
        return (w * x.to(dtype).float()).to(dtype)


class ParallelEmbedding(nn.Module):
    """Embedding sharded along the vocab dimension."""

    def __init__(self, vocab_size: int, dim: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.dim = dim
        assert vocab_size % world_size == 0
        self.part_vocab_size = vocab_size // world_size
        self.vocab_start_idx = rank * self.part_vocab_size
        self.vocab_end_idx = self.vocab_start_idx + self.part_vocab_size
        self.weight = nn.Parameter(torch.empty(self.part_vocab_size, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if world_size > 1:
            mask = (x < self.vocab_start_idx) | (x >= self.vocab_end_idx)
            x = x - self.vocab_start_idx
            x[mask] = 0
        y = F.embedding(x, self.weight)
        if world_size > 1:
            y[mask] = 0
            dist.all_reduce(y, group=tp_group)
        return y


class ParallelHead(nn.Module):
    """LM head sharded along vocab dim. head.weight is FLOAT fp32 in ckpt."""

    def __init__(self, vocab_size: int, dim: int, norm_eps: float = 1e-6, hc_eps: float = 1e-6):
        super().__init__()
        self.vocab_size = vocab_size
        self.dim = dim
        self.part_vocab_size = vocab_size // world_size
        self.weight = nn.Parameter(torch.empty(self.part_vocab_size, dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor, full_logits: bool = False) -> torch.Tensor:
        if not full_logits:
            x = x[:, -1]
        logits = F.linear(x.float(), self.weight)
        if world_size > 1:
            all_logits = [torch.empty_like(logits) for _ in range(world_size)]
            dist.all_gather(all_logits, logits, group=tp_group)
            logits = torch.cat(all_logits, dim=-1)
        return logits


# ============================================================================
# Engram: hash layout, hash state, embedding table, gate, layer.
# Ported from inference/engram.py + vllm-ascend engram/common.py. The embed
# table is I8 + F8_E8M0 (per-32-group e8m0 scale), head-row sharded over the TP
# group and kept on CPU (~6-12 GB/rank, too large for device memory).
# ============================================================================
def _isprime(n: int) -> bool:
    """Self-contained Miller-Rabin primality test (avoids the sympy dependency)."""
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d, r = n - 1, 0
    while d % 2 == 0:
        d //= 2
        r += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(r - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                break
        else:
            return False
    return True


def find_next_prime(start: int, seen_primes: set) -> int:
    """The smallest prime above ``start`` that has not been handed out yet."""
    candidate = start + 1
    while not _isprime(candidate) or candidate in seen_primes:
        candidate += 1
    return candidate


def build_compressed_token_map(tokenizer):
    """Map every token id onto a smaller id space where tokens that normalize
    alike collapse together. N-grams are hashed over these compressed ids."""
    from tokenizers import Regex, normalizers

    # U+E000 (private-use): a lone space is replaced with this sentinel so it
    # survives Strip() instead of collapsing to the empty string and merging
    # with unrelated tokens. Use explicit escapes -- bare PUA chars can be
    # stripped by editors/terminals, which silently breaks the normalization.
    sentinel = ""
    replacement_char = "�"  # U+FFFD: marks a partial UTF-8 byte token
    normalizer = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )
    backend = tokenizer.backend_tokenizer
    key_to_new: dict = {}
    lookup = [0] * len(tokenizer)
    for token_id in range(len(tokenizer)):
        text = backend.decode([token_id], skip_special_tokens=False)
        if replacement_char in text:  # partial UTF-8 byte token: key by raw form
            key = backend.id_to_token(token_id)
        else:
            normalized = normalizer.normalize_str(text)
            key = normalized if normalized else text
        new_id = key_to_new.get(key)
        if new_id is None:
            new_id = len(key_to_new)
            key_to_new[key] = new_id
        lookup[token_id] = new_id
    return lookup, len(key_to_new)


def compute_hash_multipliers(layer_ids, max_ngram_size, tokenizer_vocab_size):
    """One odd int64 multiplier per (layer, lookback). Per-layer RNG so layers
    hash differently. Kept odd and bounded so token_id * multiplier cannot
    overflow int64."""
    max_long = np.iinfo(np.int64).max
    multiplier_bound = max(1, (max_long // tokenizer_vocab_size) // 2)
    rows = []
    for layer_id in layer_ids:
        generator = np.random.default_rng(10007 * layer_id)
        values = generator.integers(0, multiplier_bound, size=(max_ngram_size,), dtype=np.int64)
        rows.append(torch.tensor(values * 2 + 1))
    return torch.stack(rows)


@dataclass(frozen=True)
class EngramLayout:
    """Bucket layout of the n-gram hash tables. A position is hashed as
    max_ngram_size-1 n-grams (2-gram .. max_ngram_size-gram), each split over
    n_heads heads. Every (n-gram size, head) pair owns its own prime-sized bucket
    range; primes are drawn in order and never reused, keeping ranges disjoint."""

    max_ngram_size: int
    layer_ids: tuple
    num_embeddings: tuple
    primes: tuple  # [layer][n-gram size][head] bucket modulus
    n_heads: int
    head_dim: int

    @classmethod
    def from_args(cls, args: "ModelArgs") -> Optional["EngramLayout"]:
        layer_ids = tuple(args.engram_layer_ids)
        if not layer_ids:
            return None
        max_ngram_size, n_heads = args.engram_max_ngram_size, args.engram_n_heads
        primes, seen = [], set()
        for _ in layer_ids:
            per_ngram = []
            for _ in range(max_ngram_size - 1):
                sizes, current = [], args.engram_vocab_size - 1
                for _ in range(n_heads):
                    current = find_next_prime(current, seen)
                    seen.add(current)
                    sizes.append(current)
                per_ngram.append(tuple(sizes))
            primes.append(tuple(per_ngram))
        return cls(
            max_ngram_size=max_ngram_size,
            layer_ids=layer_ids,
            num_embeddings=tuple(args.engram_num_embeddings),
            primes=tuple(primes),
            n_heads=n_heads,
            head_dim=args.engram_head_dim,
        )

    def head_sizes(self, slot: int) -> tuple:
        """Row-bucket sizes per head column for one engram layer (flattened primes)."""
        return tuple(size for order in self.primes[slot] for size in order)


class NgramHashState(nn.Module):
    """Maps each position to the hash ids of the n-grams ending there. Ported
    from inference/engram.py. DEAD=-1 marks tokens (image spans) that take no
    part in an n-gram; look-back stops there."""

    DEAD = -1

    def __init__(self, args: "ModelArgs", layout: EngramLayout, tokenizer):
        super().__init__()
        self.layout = layout
        token_map, vocab_size = build_compressed_token_map(tokenizer)
        assert vocab_size == args.engram_compressed_vocab_size, (vocab_size, args.engram_compressed_vocab_size)
        self.pad_id = token_map[args.engram_pad_id]
        flat = [[p for per_ngram in layer for p in per_ngram] for layer in layout.primes]
        offsets = [np.cumsum([0, *sizes[:-1]]) for sizes in flat]
        multipliers = compute_hash_multipliers(layout.layer_ids, layout.max_ngram_size, vocab_size)
        self.register_buffer("primes", torch.tensor(layout.primes), persistent=False)
        self.register_buffer("offsets", torch.tensor(np.array(offsets)), persistent=False)
        self.register_buffer("multipliers", multipliers, persistent=False)
        self.register_buffer("token_map", torch.tensor(token_map), persistent=False)
        self.register_buffer(
            "cache", torch.empty(args.max_batch_size, args.max_seq_len, dtype=torch.int64), persistent=False
        )

    @torch.inference_mode()
    def forward(self, input_ids: torch.Tensor, start_pos: int, token_mask: torch.Tensor | None = None) -> torch.Tensor:
        """token_mask: [B, L], False for tokens that take no part in an n-gram.
        Returns [B, L, n_engram_layers, n_hash_cols] int64 hash ids."""
        batch, seqlen = input_ids.shape
        compressed = self.token_map[input_ids]
        if token_mask is not None:
            compressed = torch.where(token_mask, compressed, self.DEAD)
        self.cache[:batch, start_pos : start_pos + seqlen] = compressed
        positions = torch.arange(start_pos, start_pos + seqlen, device=input_ids.device).expand(batch, seqlen)
        tokens, blocked = [], torch.zeros_like(positions, dtype=torch.bool)
        for shift in range(self.layout.max_ngram_size):
            source = self.cache[:batch].gather(1, (positions - shift).clamp_min(0))
            blocked = blocked | (positions < shift) | (source == self.DEAD)
            tokens.append(torch.where(blocked, self.pad_id, source))
        tokens = torch.stack(tokens, dim=-1)  # [B, L, max_ngram_size]
        # XOR the multiplied ids one lookback at a time; the running value after
        # step i is the hash of the (i+1)-gram, landing in its own prime bucket.
        products = tokens.unsqueeze(2) * self.multipliers  # [B, L, n_layers, max_ngram]
        rolling, hashes = products[..., 0], []
        for i in range(1, self.layout.max_ngram_size):
            rolling = torch.bitwise_xor(rolling, products[..., i])
            hashes.append(rolling.unsqueeze(-1) % self.primes[:, i - 1])
        return torch.cat(hashes, dim=-1) + self.offsets


def _decode_e8m0(scales_uint8: torch.Tensor) -> torch.Tensor:
    """F8_E8M0 (stored as uint8) -> fp32 power-of-two scale: 2^(v-127), 255 -> NaN.
    Matches vllm-ascend ``engram_lookup._decode_e8m0``."""
    s = scales_uint8.to(torch.int32)
    out = torch.ldexp(torch.ones_like(s, dtype=torch.float32), s - 127)
    return torch.where(scales_uint8 == 255, torch.full_like(out, float("nan")), out)


class ParallelEngramEmbedding(nn.Module):
    """The w8a8 n-gram hash table, head-row sharded across TP.

    Storage is int8 codes + per-32-group F8_E8M0 scales (the V4.1 engram table
    format, verified from the dedicated ``quant_model_weights-engram-{1,14}``
    shards: `I8 [N,256]` + `F8_E8M0 [N,8]`). Rows are partitioned by head column:
    each rank owns a contiguous range of head columns and the matching row slice
    ``[vocab_start, vocab_end)`` of the table. The table lives on CPU (layer 1 is
    ~98 GiB full, ~12 GiB/rank at TP8); lookups use ``index_select`` on CPU then
    move the small ``[tokens, part_heads, dim]`` result to NPU and all-gather
    across TP -- the reference analogue of vllm-ascend's ``_torch_lookup`` + UVA.
    """

    block_size = 32

    def __init__(self, num_embeddings: int, dim: int, head_sizes: tuple, layer_hash_index: int, block_size: int = 32):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.dim = dim
        self.block_size = block_size
        self.layer_hash_index = layer_hash_index
        self.n_hash_cols = len(head_sizes)
        assert sum(head_sizes) <= num_embeddings
        # Head sharding across TP. Each rank owns part_n_hash_cols contiguous
        # head columns -> a contiguous row slice of the table. (24 head columns
        # do not divide 16 ranks; the last ranks take one fewer column. The
        # all_gather + cat reassembles them in order regardless.)
        base, rem = divmod(self.n_hash_cols, world_size)
        # Even split with the remainder spread over the first ranks; rank offsets
        # are prefix sums so every rank agrees on the global head_start.
        counts = [base + (1 if r < rem else 0) for r in range(world_size)]
        starts = [sum(counts[:r]) for r in range(world_size + 1)]
        self.part_n_hash_cols = counts[rank]
        self.head_start = starts[rank]
        self.vocab_start_idx = int(sum(head_sizes[: self.head_start]))
        self.vocab_end_idx = int(sum(head_sizes[: self.head_start + self.part_n_hash_cols]))
        self.part_num_embeddings = self.vocab_end_idx - self.vocab_start_idx
        # Codes [part_rows, dim] int8 + scales [part_rows, dim//32] uint8, on CPU.
        # device="cpu" overrides any surrounding ``torch.device("npu")`` context:
        # the table is far too large for device memory.
        self.weight = nn.Parameter(
            torch.zeros(self.part_num_embeddings, dim, dtype=torch.int8, device="cpu"), requires_grad=False
        )
        self.weight_scale = nn.Parameter(
            torch.zeros(self.part_num_embeddings, dim // block_size, dtype=torch.uint8, device="cpu"),
            requires_grad=False,
        )

    def lookup(self, indices: torch.Tensor) -> torch.Tensor:
        """indices: [B, L, n_hash_cols] -> [B, L, n_hash_cols, dim] bf16.
        Each rank looks up its own head columns (rows), dequants per-32-group,
        then all-gathers across TP to reassemble all head columns in order.
        Out-of-range ids read row 0 then are zeroed (owned-row masking)."""
        bsz, seqlen, _ = indices.shape
        cols = indices[..., self.head_start : self.head_start + self.part_n_hash_cols].reshape(-1).to("cpu").long()
        owned = (cols >= self.vocab_start_idx) & (cols < self.vocab_end_idx)
        local = torch.where(owned, cols - self.vocab_start_idx, 0)
        codes = torch.index_select(self.weight.data, 0, local)  # [N, dim] int8
        scales = torch.index_select(self.weight_scale.data, 0, local)  # [N, dim//32] uint8
        decoded = (
            (codes.float().unflatten(-1, (-1, self.block_size)) * _decode_e8m0(scales).unsqueeze(-1))
            .flatten(-2)
            .to(torch.bfloat16)
        )
        decoded = torch.where(owned.unsqueeze(-1), decoded, torch.zeros_like(decoded))
        decoded = decoded.view(bsz, seqlen, self.part_n_hash_cols, self.dim)
        if world_size > 1:
            decoded = decoded.to(indices.device)
            gathered = [torch.empty_like(decoded) for _ in range(world_size)]
            dist.all_gather(gathered, decoded, group=tp_group)
            decoded = torch.cat(gathered, dim=2)
        else:
            decoded = decoded.to(indices.device)
        return decoded  # [B, L, n_hash_cols, dim]


def load_engram_rotation_block(model_root: str, hidden_size: int) -> torch.Tensor:
    """Load the 32x32 QuaRot global rotation block (block-diagonal in hidden_size).
    Ported from vllm-ascend ``engram/common.load_engram_rotation_block``. The
    engram gate undoes this rotation on the hidden state before scoring, because
    ``q_weight``/``k_weight`` are in the original basis while the residual stream
    is QuaRot-rotated (``engram_rotation_config.value_projection_rotated``)."""
    rotation_path = Path(model_root) / "optional" / "quarot.safetensors"
    if not rotation_path.is_file():
        return torch.eye(32)
    from safetensors import safe_open

    with safe_open(rotation_path, framework="pt") as ckpt:
        rotation = ckpt.get_tensor("global_rotation")
    if rotation.shape != (hidden_size, hidden_size):
        raise ValueError(f"Expected global_rotation {(hidden_size, hidden_size)}, got {tuple(rotation.shape)}")
    block = rotation[:32, :32].contiguous().float()
    expected = torch.block_diag(*[block] * (hidden_size // 32))
    if not torch.equal(rotation.float(), expected):
        raise ValueError("Engram gate requires repeated block32 global rotation")
    return block


def engram_gate(
    hidden: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    channel_weight: torch.Tensor,
    rotation_block: torch.Tensor | None,
    token_mask: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Apply original-basis gating, undoing checkpoint rotation when present.
    Ported from vllm-ascend ``engram/common.engram_gate``. ``hidden``/``key`` are
    [tokens, hc_mult, dim]; ``value`` is [tokens, dim]. Restore hidden to the
    original basis (FP32) for the dot; the value projection already includes the
    forward rotation so it stays in the (rotated) residual basis."""
    dim = hidden.shape[-1]
    original = hidden.float()
    if rotation_block is not None:
        original = (original.unflatten(-1, (-1, rotation_block.shape[0])) @ rotation_block.float().t()).flatten(-2)
    key = key.float()
    rstd = torch.rsqrt(original.square().mean(-1) + eps) * torch.rsqrt(key.square().mean(-1) + eps)
    dot = (original * channel_weight.float() * key).sum(-1) * rstd * dim**-0.5
    magnitude = dot.abs().clamp_min(1e-6).sqrt()
    gate = torch.sigmoid(torch.where(torch.signbit(dot), -magnitude, magnitude))
    gate = gate.masked_fill(~token_mask.unsqueeze(-1), 0)
    return (hidden.float() + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(hidden.dtype)


class Engram(nn.Module):
    """Writes an n-gram lookup into the residual stream, gated by match. Ported
    from vllm-ascend ``engram/layer.AscendEngram``. ``wkv`` is FLOAT bf16 (V4.1
    w8a8 excludes engram.wkv from quantization); ``q_weight``/``k_weight`` are
    bf16 Parameters in the original (unrotated) basis."""

    def __init__(self, args: "ModelArgs", layer_id: int, layout: EngramLayout):
        super().__init__()
        self.layer_id = layer_id
        self.layer_hash_index = layout.layer_ids.index(layer_id)
        self.dim = args.dim
        self.hc_mult = args.hc_mult
        self.eps = args.norm_eps
        n_hash_cols = (layout.max_ngram_size - 1) * layout.n_heads
        self.embed = ParallelEngramEmbedding(
            layout.num_embeddings[self.layer_hash_index],
            layout.head_dim,
            layout.head_sizes(self.layer_hash_index),
            self.layer_hash_index,
        )
        self.wkv = Linear(n_hash_cols * layout.head_dim, args.dim * (args.hc_mult + 1), dtype=torch.bfloat16)
        self.q_weight = nn.Parameter(torch.empty(args.hc_mult, args.dim, dtype=torch.bfloat16))
        self.k_weight = nn.Parameter(torch.empty(args.hc_mult, args.dim, dtype=torch.bfloat16))
        self.rotation: torch.Tensor | None = None  # set by Transformer.load_weights

    def forward(self, x: torch.Tensor, hash_ids: torch.Tensor, token_mask: torch.Tensor) -> torch.Tensor:
        """x: [B, L, hc_mult, dim]; hash_ids: [B, L, n_hash_cols] int.
        token_mask: [B, L] bool, True for tokens that take part in an n-gram
        (text); False shuts the gate (image spans)."""
        bsz, seqlen, hc, _ = x.shape
        rows = self.embed.lookup(hash_ids).reshape(bsz, seqlen, -1)  # [B, L, n_hash_cols*dim]
        kv = self.wkv(rows)
        key, value = kv.split([self.hc_mult * self.dim, self.dim], dim=-1)
        channel_weight = self.q_weight.float() * self.k_weight.float()  # [hc, dim]
        # A/B convention probes (default = production: rotation + loaded q/k).
        use_rot = self.rotation if os.getenv("XLITE_ENGRAM_NO_ROT", "0") != "1" else None
        if os.getenv("XLITE_ENGRAM_ONES_QK", "0") == "1":
            channel_weight = torch.ones_like(channel_weight)
        out = engram_gate(
            x.reshape(-1, hc, self.dim),
            key.reshape(-1, hc, self.dim),
            value.reshape(-1, self.dim),
            channel_weight,
            use_rot,
            token_mask.reshape(-1),
            self.eps,
        )
        if int(os.getenv("RANK", "0")) == 0 and os.getenv("XLITE_ENGRAM_DBG", "0") == "1":
            import sys

            xo = x.reshape(bsz, seqlen, hc, self.dim)
            oo = out.reshape(bsz, seqlen, hc, self.dim)
            # per-token: how much did engram change the residual? (out - x)
            delta = (oo - xo)[0]  # [L, hc, dim]
            delta_absmax = delta.abs().reshape(seqlen, -1).max(-1).values  # [L]
            n = min(seqlen, 4)
            dlist = " ".join(f"{delta_absmax[i].item():.3f}" for i in range(n))
            print(
                f"[ENGL{self.layer_id}] seqlen={seqlen} | per-token delta(out-x) absmax "
                f"[first {n} tok]={dlist} | last_tok_delta={delta_absmax[-1].item():.3f} | "
                f"x_last_absmax={xo[0, -1].abs().max().item():.3f} out_last_absmax={oo[0, -1].abs().max().item():.3f} "
                f"rot={'Y' if self.rotation is not None else 'N'}",
                file=sys.stderr,
                flush=True,
            )
        return out.reshape(bsz, seqlen, hc, self.dim)

    def lookup(self, hash_ids: torch.Tensor) -> torch.Tensor:
        """Return the dequantized embed rows for the xlite path (set_engram_inputs).
        hash_ids: [B, L, n_hash_cols] -> [B*L, n_hash_cols*head_dim] bf16. The C++
        ForwardLayersMhcEngram runs wkv(lookups) + the gate math itself."""
        rows = self.embed.lookup(hash_ids)  # [B, L, n_hash_cols, head_dim]
        return rows.flatten(-2).reshape(-1, rows.size(-2) * rows.size(-1))


# ============================================================================
# RoPE / window indices / candidate pre-filter
# ============================================================================
def precompute_freqs_cis(dim, seqlen, original_seq_len, base, factor, beta_fast, beta_slow) -> torch.Tensor:
    """Rotary frequencies as complex exponentials, with YaRN scaling when
    original_seq_len > 0. Identical to inference/model.py."""
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if original_seq_len > 0:

        def corrected_dim(rotations):
            return dim * math.log(original_seq_len / (rotations * 2 * math.pi)) / (2 * math.log(base))

        low = max(math.floor(corrected_dim(beta_fast)), 0)
        high = min(math.ceil(corrected_dim(beta_slow)), dim - 1)
        ramp = ((torch.arange(dim // 2, dtype=torch.float32) - low) / max(high - low, 1e-3)).clamp(0, 1)
        smooth = 1 - ramp
        freqs = freqs / factor * (1 - smooth) + freqs * smooth
    freqs = torch.outer(torch.arange(seqlen), freqs)
    return torch.polar(torch.ones_like(freqs), freqs)


def apply_rotary_emb(x: torch.Tensor, freqs_cis: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    """Rotate ``x`` in place, taking adjacent element pairs as complex numbers."""
    y = x
    x = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
    if inverse:
        freqs_cis = freqs_cis.conj()
    if x.ndim == 3:
        freqs_cis = freqs_cis.view(1, x.size(1), x.size(-1))
    else:
        freqs_cis = freqs_cis.view(1, x.size(1), 1, x.size(-1))
    x = torch.view_as_real(x * freqs_cis).flatten(-2)
    y.copy_(x)
    return y


def get_window_topk_idxs(window_size: int, bsz: int, seqlen: int, start_pos: int):
    """Sliding-window cache slots each query attends to; -1 = empty slot.
    Ported from inference/model.py (ring buffer, oldest-first in decode)."""
    if start_pos == 0:
        end = torch.arange(seqlen).unsqueeze(1)
        idxs = (end - window_size + 1).clamp(0) + torch.arange(min(seqlen, window_size))
        idxs = torch.where(idxs > end, -1, idxs)
    else:
        oldest = start_pos % window_size + 1
        idxs = torch.cat([torch.arange(oldest, window_size), torch.arange(oldest)])
        idxs = torch.where(idxs > start_pos, -1, idxs)
    return idxs.int().unsqueeze(0).expand(bsz, -1, -1).contiguous()


def select_candidate_blocks(logits, compress_lens, topk_blocks, block_size):
    """Level one of the two-level top-k: keep the topk_blocks highest-scoring
    blocks per query. Ported from inference/model.py."""
    width = logits.size(-1)
    scores = F.pad(logits, (0, -width % block_size), value=-torch.inf)
    scores = scores.unflatten(-1, (-1, block_size)).amax(dim=-1)
    num_blocks = scores.size(-1)
    last = (compress_lens - 1) // block_size
    scores = scores.masked_fill(torch.arange(num_blocks, device=logits.device) == last, torch.inf)
    top = scores.topk(min(topk_blocks, num_blocks), dim=-1)
    keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, top.indices, top.values > -torch.inf)
    return keep.repeat_interleave(block_size, dim=-1)[..., :width]


# ============================================================================
# Shared attention runtime (compress_kv / index_k / topk_idxs / candidates).
# Sources write before consumers read; one slot each is enough.
# ============================================================================
class SharedAttentionRuntime:
    """What attention layers hand down the stack instead of recomputing. Layers run in
    order and every source writes before its consumers read, so one slot each is enough
    and nothing needs resetting between forwards (persists across decode steps). Sources:
    compress_kv/index_k from kv_source_layers, topk_idxs from index_source_layers,
    candidates from the candidate_source layer."""

    def __init__(self):
        self.compress_kv: torch.Tensor | None = None
        self.index_k: torch.Tensor | None = None
        self.topk_idxs: torch.Tensor | None = None
        self.candidates: torch.Tensor | None = None


shared_attn = SharedAttentionRuntime()  # one model per process


# ============================================================================
# Compressor. ratio==1 bypass (bf16 wkv + norm, no gate/state/ape); ratio>1 fp32
# wkv/wgate + fp32 state. NO overlap, NO ape. Ported from inference/model.py.
# ============================================================================
class Compressor(nn.Module):
    def __init__(self, args: "ModelArgs", layer_id: int):
        super().__init__()
        compress_ratio = args.compress_ratios[layer_id]
        head_dim = args.head_dim
        self.compress_ratio = compress_ratio
        self.head_dim = head_dim
        self.norm = RMSNorm(head_dim, args.norm_eps)
        # ratio1: bf16 projection; ratio>1: fp32 gate path (matches ckpt + adapter).
        self.wkv = Linear(args.dim, head_dim, dtype=torch.float32 if compress_ratio > 1 else torch.bfloat16)
        if compress_ratio > 1:
            self.wgate = Linear(args.dim, head_dim, dtype=torch.float32)
            state_shape = (args.max_batch_size, compress_ratio, head_dim)
            self.register_buffer("kv_state", torch.zeros(state_shape, dtype=torch.float32), persistent=False)
            self.register_buffer(
                "score_state", torch.full(state_shape, -torch.inf, dtype=torch.float32), persistent=False
            )
        self.kv_cache: torch.Tensor | None = None  # bound by Attention
        self.freqs_cis: torch.Tensor | None = None

    def forward(self, x: torch.Tensor, start_pos: int) -> torch.Tensor | None:
        bsz, seqlen, _ = x.size()
        ratio, dtype = self.compress_ratio, x.dtype
        if ratio == 1:  # one token per group: nothing to pool, no gate, no fp32
            return self.norm(self.wkv(x))
        x = x.float()
        kv, score = self.wkv(x), self.wgate(x)
        if start_pos == 0:
            should_compress = seqlen >= ratio
            remainder = seqlen % ratio
            cutoff = seqlen - remainder
            if remainder:
                kv, self.kv_state[:bsz, :remainder] = kv.split([cutoff, remainder], dim=1)
                score, self.score_state[:bsz, :remainder] = score.split([cutoff, remainder], dim=1)
            kv = kv.unflatten(1, (-1, ratio))
            score = score.unflatten(1, (-1, ratio))
            kv = (kv * score.softmax(dim=2)).sum(dim=2)
        else:
            should_compress = (start_pos + 1) % ratio == 0
            slot = start_pos % ratio
            self.kv_state[:bsz, slot] = kv.squeeze(1)
            self.score_state[:bsz, slot] = score.squeeze(1)
            if should_compress:
                kv = (self.kv_state[:bsz] * self.score_state[:bsz].softmax(dim=1)).sum(dim=1, keepdim=True)
        if not should_compress:
            return None
        return self.norm(kv.to(dtype))


# ============================================================================
# Indexer. owns_k layers (kv_source ∧ index_source) own wk/k_norm and write
# index-K from the compressor latent; consumer index_source layers alias the
# source's k_cache. wq_b + weights_proj are ColumnParallel (TP-sharded); index_score
# all-reduces over the TP group. Ported from inference/model.py.
# ============================================================================
class Indexer(nn.Module):
    def __init__(self, args: "ModelArgs", layer_id: int):
        super().__init__()
        self.layer_id = layer_id
        self.owns_k = layer_id in args.kv_source_layers
        self.compress_ratio = args.compress_ratios[layer_id]
        self.is_candidate_source = layer_id == args.candidate_source_layer
        self.uses_candidates = 0 <= args.candidate_source_layer < layer_id
        self.candidate_topk_blocks = args.candidate_topk_blocks
        self.candidate_block_size = args.candidate_block_size
        self.dim = args.dim
        self.n_heads = args.index_n_heads
        self.n_local_heads = args.index_n_heads // world_size
        self.index_head_dim = args.index_head_dim
        self.rope_head_dim = args.rope_head_dim
        self.index_topk = args.index_topk
        self.q_lora_rank = args.q_lora_rank
        self.softmax_scale = self.index_head_dim**-0.5
        # wq_b: W8A8_DYNAMIC int8, ColumnParallel (output dim TP-sharded).
        self.wq_b = ColumnParallelLinear(self.q_lora_rank, self.n_heads * self.index_head_dim, dtype=torch.int8)
        # weights_proj: bf16, ColumnParallel (output dim TP-sharded over index_n_heads).
        self.weights_proj = ColumnParallelLinear(self.dim, self.n_heads, dtype=torch.bfloat16)
        self.freqs_cis: torch.Tensor | None = None
        if self.owns_k:
            # wk / k_norm are FLOAT bf16 (derive index-K from the compressor latent).
            self.wk = Linear(args.head_dim, self.index_head_dim, dtype=torch.bfloat16)
            self.k_norm = RMSNorm(self.index_head_dim, args.norm_eps)
            self.register_buffer(
                "k_cache",
                torch.zeros(args.max_batch_size, args.max_seq_len // self.compress_ratio, args.index_head_dim),
                persistent=False,
            )

    def forward(
        self, x: torch.Tensor, qr: torch.Tensor, latent: torch.Tensor | None, start_pos: int, offset: int
    ) -> torch.Tensor:
        assert self.freqs_cis is not None
        bsz, seqlen, _ = x.size()
        ratio, rd, end_pos = self.compress_ratio, self.rope_head_dim, start_pos + seqlen
        if self.owns_k and latent is not None:
            freqs = (
                self.freqs_cis[: seqlen - seqlen % ratio : ratio]
                if start_pos == 0
                else self.freqs_cis[start_pos + 1 - ratio].unsqueeze(0)
            )
            k = self.k_norm(self.wk(latent))
            apply_rotary_emb(k[..., -rd:], freqs)
            self.k_cache[:bsz, start_pos // ratio : start_pos // ratio + k.size(1)] = k
            shared_attn.index_k = self.k_cache
        q = self.wq_b(qr).unflatten(-1, (self.n_local_heads, self.index_head_dim))
        apply_rotary_emb(q[..., -rd:], self.freqs_cis[start_pos:end_pos])
        index_k = shared_attn.index_k[:bsz, : end_pos // ratio]
        weights = self.weights_proj(x) * (self.softmax_scale * self.n_heads**-0.5)
        index_score = torch.einsum("bshd,btd->bsht", q, index_k)
        index_score = (index_score.relu_() * weights.unsqueeze(-1)).sum(dim=2)
        if world_size > 1:  # wq_b/weights_proj are ColumnParallel -> partial sums
            dist.all_reduce(index_score, group=tp_group)
        if start_pos == 0:
            compress_lens = (torch.arange(1, seqlen + 1, device=x.device) // ratio).unsqueeze(-1)
            index_score.masked_fill_(torch.arange(seqlen // ratio, device=x.device) >= compress_lens, -torch.inf)
        else:
            compress_lens = end_pos // ratio
        if self.is_candidate_source:
            shared_attn.candidates = select_candidate_blocks(
                index_score, compress_lens, self.candidate_topk_blocks, self.candidate_block_size
            )
        elif self.uses_candidates:
            index_score = index_score.masked_fill(~shared_attn.candidates, -torch.inf)
        topk = min(self.index_topk, end_pos // ratio)
        idxs = index_score.topk(topk, dim=-1, sorted=False).indices.sort(dim=-1).values
        return torch.where(idxs < compress_lens, idxs + offset, -1).int()


# ============================================================================
# Attention. Role-driven (is_kv_source / is_index_source). Quant: only wq_b is
# int8 (W8A8); wkv/wq_a/wo_a/wo_b are FLOAT bf16 (V4.1 differs from V4 here).
# ============================================================================
class Attention(nn.Module):
    def __init__(self, layer_id: int, args: "ModelArgs"):
        super().__init__()
        self.layer_id = layer_id
        self.dim = args.dim
        self.n_heads = args.n_heads
        self.n_local_heads = args.n_heads // world_size
        self.q_lora_rank = args.q_lora_rank
        self.o_lora_rank = args.o_lora_rank
        self.head_dim = args.head_dim
        self.rope_head_dim = args.rope_head_dim
        self.nope_head_dim = args.head_dim - args.rope_head_dim
        self.n_groups = args.o_groups
        self.n_local_groups = args.o_groups // world_size
        self.window_size = args.sliding_window
        self.compress_ratio = args.compress_ratios[layer_id]
        self.eps = args.norm_eps

        self.attn_sink = nn.Parameter(torch.empty(self.n_local_heads, dtype=torch.float32))
        # wq_a / wkv: FLOAT bf16 (V4.1). wq_b: W8A8_DYNAMIC int8 (ColumnParallel).
        self.wq_a = Linear(self.dim, self.q_lora_rank, dtype=torch.bfloat16)
        self.q_norm = RMSNorm(self.q_lora_rank, self.eps)
        self.wq_b = ColumnParallelLinear(self.q_lora_rank, self.n_heads * self.head_dim, dtype=torch.int8)
        self.wkv = Linear(self.dim, self.head_dim, dtype=torch.bfloat16)
        self.kv_norm = RMSNorm(self.head_dim, self.eps)
        # wo_a / wo_b: FLOAT bf16.
        self.wo_a = ColumnParallelLinear(
            self.n_heads * self.head_dim // self.n_groups, self.n_groups * args.o_lora_rank, dtype=torch.bfloat16
        )
        self.wo_b = RowParallelLinear(self.n_groups * args.o_lora_rank, self.dim, dtype=torch.bfloat16)
        self.softmax_scale = self.head_dim**-0.5

        is_backbone = layer_id < args.n_layers
        self.is_kv_source = is_backbone and layer_id in args.kv_source_layer_ids
        self.is_index_source = is_backbone and layer_id in args.index_source_layer_ids
        self.compressor: Compressor | None = None
        self.indexer: Indexer | None = None
        if self.is_kv_source:
            self.compressor = Compressor(args, layer_id)
        if self.is_index_source:
            self.indexer = Indexer(args, layer_id)

        self.register_buffer(
            "window_kv_cache",
            torch.zeros(args.max_batch_size, args.sliding_window, self.head_dim, dtype=torch.bfloat16),
            persistent=False,
        )
        if self.is_kv_source:
            self.register_buffer(
                "compress_kv_cache",
                torch.zeros(
                    args.max_batch_size, args.max_seq_len // self.compress_ratio, self.head_dim, dtype=torch.bfloat16
                ),
                persistent=False,
            )
        if self.compress_ratio:
            original_seq_len, rope_theta = args.original_seq_len, args.compress_rope_theta
        else:
            original_seq_len, rope_theta = 0, args.rope_theta
        freqs_cis = precompute_freqs_cis(
            self.rope_head_dim,
            args.max_seq_len,
            original_seq_len,
            rope_theta,
            args.rope_factor,
            args.beta_fast,
            args.beta_slow,
        )
        self.register_buffer("freqs_cis", freqs_cis, persistent=False)

    def _window_kv(self, x, freqs_cis, start_pos):
        bsz, seqlen, _ = x.size()
        win = self.window_size
        kv = self.kv_norm(self.wkv(x))
        apply_rotary_emb(kv[..., -self.rope_head_dim :], freqs_cis)
        if start_pos == 0:
            if seqlen <= win:
                self.window_kv_cache[:bsz, :seqlen] = kv
            else:
                cutoff = seqlen % win
                (self.window_kv_cache[:bsz, cutoff:win], self.window_kv_cache[:bsz, :cutoff]) = kv[:, -win:].split(
                    [win - cutoff, cutoff], dim=1
                )
            window_kv = kv
        else:
            self.window_kv_cache[:bsz, start_pos % win] = kv.squeeze(1)
            window_kv = self.window_kv_cache[:bsz]
        return window_kv, get_window_topk_idxs(win, bsz, seqlen, start_pos)

    def _compress_topk_idxs(self, x, qr, latent, start_pos, offset, compress_len):
        if not self.is_index_source:
            return shared_attn.topk_idxs
        bsz, seqlen, _ = x.size()
        if compress_len == 0:
            idxs = torch.empty(bsz, seqlen, 0, dtype=torch.int32, device=x.device)
        else:
            assert self.indexer is not None
            if self.indexer.freqs_cis is None:
                self.indexer.freqs_cis = self.freqs_cis
            idxs = self.indexer(x, qr, latent, start_pos, offset)
        shared_attn.topk_idxs = idxs
        return idxs

    def _compress_kv(self, x, qr, start_pos, offset):
        bsz, seqlen, _ = x.size()
        ratio = self.compress_ratio
        compress_len = (start_pos + seqlen) // ratio
        latent = None
        if self.is_kv_source:
            latent = self.compressor(x, start_pos)
            shared_attn.compress_kv = self.compress_kv_cache
        idxs = self._compress_topk_idxs(x, qr, latent, start_pos, offset, compress_len)
        if latent is not None:
            freqs = (
                self.freqs_cis[: seqlen - seqlen % ratio : ratio]
                if start_pos == 0
                else self.freqs_cis[start_pos + 1 - ratio].unsqueeze(0)
            )
            apply_rotary_emb(latent[..., -self.rope_head_dim :], freqs)
            self.compress_kv_cache[:bsz, start_pos // ratio : start_pos // ratio + latent.size(1)] = latent
        return shared_attn.compress_kv[:bsz, :compress_len], idxs

    def forward(self, x: torch.Tensor, start_pos: int) -> torch.Tensor:
        bsz, seqlen, _ = x.size()
        freqs_cis = self.freqs_cis[start_pos : start_pos + seqlen]
        rd = self.rope_head_dim
        qr = self.q_norm(self.wq_a(x))
        q = self.wq_b(qr).unflatten(-1, (self.n_local_heads, self.head_dim))
        apply_rotary_emb(q[..., -rd:], freqs_cis)
        kv, topk_idxs = self._window_kv(x, freqs_cis, start_pos)
        if self.compress_ratio:
            compress_kv, compress_idxs = self._compress_kv(x, qr, start_pos, kv.size(1))
            kv = torch.cat([kv, compress_kv], dim=1)
            topk_idxs = torch.cat([topk_idxs.to(x.device), compress_idxs.to(x.device)], dim=-1)
        else:
            topk_idxs = topk_idxs.to(x.device)
        o = sparse_attn(q, kv, self.attn_sink, topk_idxs, self.softmax_scale)
        apply_rotary_emb(o[..., -rd:], freqs_cis, True)
        # wo_a is block-diagonal over groups (each projects only its own heads).
        o = o.view(bsz, seqlen, self.n_local_groups, -1)
        wo_a = self.wo_a.weight.view(self.n_local_groups, self.o_lora_rank, -1)
        o = torch.einsum("bsgd,grd->bsgr", o, wo_a)
        x = self.wo_b(o.flatten(2))
        return x


# ============================================================================
# MoE. V4.1 Gate (bias + bias_vl, no hash routing). Expert stores ONE pre-merged
# w13 int8 tensor (w1 gate rows || w3 up rows) + w2; w1/w3 exist as zero-copy
# half views so the native forward and the checkpoint's separate w1/w3 keys
# keep working. Experts EP-sharded over the FULL world.
# ============================================================================
class Gate(nn.Module):
    def __init__(self, layer_id: int, args: "ModelArgs"):
        super().__init__()
        self.dim = args.dim
        self.topk = args.n_activated_experts
        self.score_func = args.scoring_func
        self.route_scale = args.route_scale
        # gate.weight is FLOAT in ckpt; param is fp32 for scoring.
        self.weight = nn.Parameter(torch.empty(args.n_routed_experts, args.dim, dtype=torch.float32))
        self.bias = nn.Parameter(torch.empty(args.n_routed_experts, dtype=torch.float32))
        # bias_vl only matters for VL; text-only never selects it.
        self.bias_vl = (
            nn.Parameter(torch.empty(args.n_routed_experts, dtype=torch.float32)) if args.vision_n_layers else None
        )

    def forward(self, x: torch.Tensor, image_mask: torch.Tensor | None = None):
        scores = F.linear(x.float(), self.weight.float())
        if self.score_func == "softmax":
            scores = scores.softmax(dim=-1)
        elif self.score_func == "sigmoid":
            scores = scores.sigmoid()
        else:
            scores = F.softplus(scores).sqrt()
        bias = self.bias
        if image_mask is not None and self.bias_vl is not None:
            bias = torch.where(image_mask.unsqueeze(-1), self.bias_vl, bias)
        indices = (scores + bias).topk(self.topk, dim=-1)[1]
        weights = scores.gather(1, indices)
        weights /= weights.sum(dim=-1, keepdim=True) + 1e-20
        weights *= self.route_scale
        return weights, indices


class _HalfLinear(nn.Module):
    """Zero-copy w1/w3 half of a pre-merged w13 int8 Linear. The weight is a
    storage-sharing view carrying .scale/.weight_offset attribute views, so the
    module-level ``linear`` dequant path sees the exact Linear contract."""

    def __init__(self, weight: torch.Tensor, scale: torch.Tensor, weight_offset: torch.Tensor):
        super().__init__()
        self.weight = weight
        self.weight.scale = scale
        self.weight.weight_offset = weight_offset

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return linear(x, self.weight, None)


class Expert(nn.Module):
    """SwiGLU FFN over a pre-merged w13 (rows [0:inter) = w1 gate, [inter:2*inter)
    = w3 up) + w2 (down). All W8A8_DYNAMIC int8. w1/w3 are zero-copy half views
    sharing w13 storage (native forward unchanged, checkpoint w1/w3 keys land in
    the halves via the loader redirect), so the xlite w1+w3 -> w13 binding is
    storage-sharing: no second copy, and no freed-block stranding. A duplicated
    expert set (~22.7 GiB/rank) OOMs the 64 GiB die once msl > ~15k because
    expandable_segments never returns the freed originals to the driver."""

    def __init__(self, dim: int, inter_dim: int, swiglu_limit: float = 0.0):
        super().__init__()
        self.inter_dim = inter_dim
        self.w13 = Linear(dim, 2 * inter_dim, dtype=torch.int8)
        self.w2 = Linear(inter_dim, dim, dtype=torch.int8)
        w13_weight = self.w13.weight
        self.w1 = _HalfLinear(w13_weight[:inter_dim], self.w13.scale[:inter_dim], self.w13.weight_offset[:inter_dim])
        self.w3 = _HalfLinear(w13_weight[inter_dim:], self.w13.scale[inter_dim:], self.w13.weight_offset[inter_dim:])
        self.swiglu_limit = swiglu_limit

    def forward(self, x: torch.Tensor, weights: torch.Tensor | None = None) -> torch.Tensor:
        dtype = x.dtype
        gate = self.w1(x).float()
        up = self.w3(x).float()
        if self.swiglu_limit > 0:
            up = torch.clamp(up, min=-self.swiglu_limit, max=self.swiglu_limit)
            gate = torch.clamp(gate, max=self.swiglu_limit)
        x = F.silu(gate) * up
        if weights is not None:
            x = weights * x
        return self.w2(x.to(dtype))


class MoE(nn.Module):
    def __init__(self, layer_id: int, args: "ModelArgs"):
        super().__init__()
        self.layer_id = layer_id
        self.dim = args.dim
        assert args.n_routed_experts % global_world_size == 0, (
            f"Experts must divide global_world_size (={global_world_size})"
        )
        self.n_routed_experts = args.n_routed_experts
        self.n_local_experts = args.n_routed_experts // global_world_size
        self.n_activated_experts = args.n_activated_experts
        self.experts_start_idx = global_rank * self.n_local_experts
        self.experts_end_idx = self.experts_start_idx + self.n_local_experts
        self.gate = Gate(layer_id, args)
        self.experts = nn.ModuleList(
            [
                Expert(args.dim, args.moe_inter_dim, swiglu_limit=args.swiglu_limit)
                if self.experts_start_idx <= i < self.experts_end_idx
                else None
                for i in range(self.n_routed_experts)
            ]
        )
        assert args.n_shared_experts == 1
        self.shared_experts = Expert(args.dim, args.moe_inter_dim, swiglu_limit=args.swiglu_limit)

    def forward(self, x: torch.Tensor, image_mask: torch.Tensor | None = None) -> torch.Tensor:
        shape = x.size()
        x = x.view(-1, self.dim)
        weights, indices = self.gate(x, None if image_mask is None else image_mask.flatten())
        y = torch.zeros_like(x, dtype=torch.float32)
        counts = torch.bincount(indices.flatten(), minlength=self.n_routed_experts).tolist()
        for i in range(self.experts_start_idx, self.experts_end_idx):
            if counts[i] == 0:
                continue
            expert = self.experts[i]
            idx, top = torch.where(indices == i)
            y[idx] += expert(x[idx], weights[idx, top, None])
        if global_world_size > 1:  # EP-wide expert partial summation
            dist.all_reduce(y)
        y += self.shared_experts(x)
        return y.type_as(x).view(shape)


# ============================================================================
# Block. Multi-stage Hyper-Connections with the engram gate applied before
# hc_pre. Ends with hc_pre collapse (no hc_head). Ported from inference/model.py.
# ============================================================================
def make_identity_pre_mix(x: torch.Tensor, hc_mult: int) -> torch.Tensor:
    """Initial one-hot mix for the first layer's attention."""
    pre_mix = x.new_zeros(x.size(0), x.size(1), hc_mult, dtype=torch.float32)
    pre_mix[:, :, 0] = 1.0
    return pre_mix


class Block(nn.Module):
    attention_cls = Attention

    def __init__(self, layer_id: int, args: "ModelArgs", engram_layout: EngramLayout | None = None):
        super().__init__()
        self.layer_id = layer_id
        self.norm_eps = args.norm_eps
        self.attn = self.attention_cls(layer_id, args)
        self.ffn = MoE(layer_id, args)
        self.engram: Engram | None = None
        if engram_layout is not None and layer_id in engram_layout.layer_ids:
            self.engram = Engram(args, layer_id, engram_layout)
        self.attn_norm = RMSNorm(args.dim, self.norm_eps)
        self.ffn_norm = RMSNorm(args.dim, self.norm_eps)
        self.hc_mult = hc_mult = args.hc_mult
        self.hc_sinkhorn_iters = args.hc_sinkhorn_iters
        self.hc_eps = args.hc_eps
        mix_hc = (2 + hc_mult) * hc_mult
        hc_dim = hc_mult * args.dim
        self.hc_attn_fn = nn.Parameter(torch.empty(mix_hc, hc_dim, dtype=torch.float32))
        self.hc_ffn_fn = nn.Parameter(torch.empty(mix_hc, hc_dim, dtype=torch.float32))
        self.hc_attn_base = nn.Parameter(torch.empty(mix_hc, dtype=torch.float32))
        self.hc_ffn_base = nn.Parameter(torch.empty(mix_hc, dtype=torch.float32))
        self.hc_attn_scale = nn.Parameter(torch.empty(3, dtype=torch.float32))
        self.hc_ffn_scale = nn.Parameter(torch.empty(3, dtype=torch.float32))

    def hc_mixes(self, x, hc_fn, hc_scale, hc_base):
        x = x.flatten(2).float()
        rsqrt = torch.rsqrt(x.square().mean(-1, keepdim=True) + self.norm_eps)
        mixes = F.linear(x, hc_fn) * rsqrt
        return hc_split_sinkhorn(mixes, hc_scale, hc_base, self.hc_mult, self.hc_sinkhorn_iters, self.hc_eps)

    def hc_pre(self, x, pre_mix):
        return torch.sum(pre_mix.unsqueeze(-1) * x.float(), dim=2).to(x.dtype)

    def hc_post(self, x, residual, post, comb):
        y = post.unsqueeze(-1) * x.unsqueeze(-2) + torch.sum(comb.unsqueeze(-1) * residual.unsqueeze(-2), dim=2)
        return y.type_as(x)

    def forward(self, x, start_pos, pre_mix, image_mask=None):
        residual = x
        attn_pre, attn_post, attn_comb = self.hc_mixes(x, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base)
        x = self.hc_pre(x, pre_mix)
        x = self.attn_norm(x)
        x = self.attn(x, start_pos)
        x = self.hc_post(x, residual, attn_post, attn_comb)
        residual = x
        ffn_pre, ffn_post, ffn_comb = self.hc_mixes(x, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base)
        x = self.hc_pre(x, attn_pre)
        x = self.ffn_norm(x)
        x = self.ffn(x, image_mask)
        x = self.hc_post(x, residual, ffn_post, ffn_comb)
        return x, ffn_pre


# ============================================================================
# Transformer.
# ============================================================================
class Transformer(nn.Module):
    """DeepSeek-V4.1-Flash (w8a8): embed -> expand to hc_mult copies -> blocks
    (engram gate before hc_pre) -> hc_pre collapse -> norm -> head."""

    def __init__(self, args: ModelArgs, tokenizer=None):
        global world_size, rank, global_rank, global_world_size, tp_group
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        rank = dist.get_rank() if dist.is_initialized() else 0
        global_rank = rank
        global_world_size = world_size
        self.global_rank = rank
        self.global_world_size = world_size
        self.dp_size = int(os.getenv("XLITE_DP_SIZE", "1"))
        assert world_size % self.dp_size == 0, (
            f"WORLD_SIZE ({world_size}) must be divisible by XLITE_DP_SIZE ({self.dp_size})"
        )
        self.tp_size = world_size // self.dp_size
        self.tp_rank = rank % self.tp_size
        self.dp_rank = rank // self.tp_size
        # Build the TP-only process group: ranks sharing the same dp_rank. Dense
        # collectives (embed/wo_b/head/indexer/engram-lookup) reduce here only, so
        # DP replicas stay independent. MoE + engram embed use the default (global)
        # group for EP-wide summation. new_group is a COLLECTIVE: every rank must
        # call it with the SAME sequence of rank-lists (per-rank-different lists
        # desync HCCL cluster detection), so all ranks iterate over every DP group.
        if dist.is_initialized() and self.tp_size > 1:
            tp_group = None
            for dp in range(self.dp_size):
                grp_ranks = [dp * self.tp_size + t for t in range(self.tp_size)]
                g = dist.new_group(ranks=grp_ranks)
                if dp == self.dp_rank:
                    tp_group = g
        else:
            tp_group = None
        # moe_ep_size feeds only the C++ config + EP weight sharding; native MoE
        # shards by global_world_size. Default to global_world_size (EP = full
        # world) unless XLITE_EP_SIZE overrides (e.g. TP8 DP2 EP16 -> 16).
        args.moe_ep_size = int(os.getenv("XLITE_EP_SIZE", str(self.global_world_size)))
        args.moe_tp_size = int(os.getenv("XLITE_MOE_TP_SIZE", "1"))
        world_size = self.tp_size  # dense layers run under a TP-only view
        rank = self.tp_rank
        super().__init__()
        self.args = args
        self.max_seq_len = args.max_seq_len
        self.temperature = args.temperature
        self.norm_eps = args.norm_eps
        self.hc_eps = args.hc_eps
        self.engram_layout = EngramLayout.from_args(args)
        # NgramHashState needs the tokenizer to build the compressed token map.
        # generate.py constructs Transformer(args) before loading the tokenizer,
        # so load it here from config_path when engram layers are configured.
        if self.engram_layout is not None and tokenizer is None:
            tokenizer = self._load_tokenizer(args)
        self.tokenizer = tokenizer
        self.engram_hash = (
            NgramHashState(args, self.engram_layout, tokenizer) if self.engram_layout is not None else None
        )
        self.embed = ParallelEmbedding(args.vocab_size, args.dim)
        self.layers = nn.ModuleList([Block(i, args, self.engram_layout) for i in range(args.n_layers)])
        self.norm = RMSNorm(args.dim, self.norm_eps)
        self.head = ParallelHead(args.vocab_size, args.dim, self.norm_eps, self.hc_eps)
        self.hc_mult = args.hc_mult
        self.engram_rotation: torch.Tensor | None = None
        self.xlite_rt = None
        self.xlite_model = None
        self.xlite_kv_cache = None
        self._v41_roles = None

    @staticmethod
    def _load_tokenizer(args: ModelArgs):
        if args.config_path is None:
            return None
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(str(Path(args.config_path).parent), trust_remote_code=True)

    # ---- naive torch_npu path ----
    @torch.inference_mode()
    def forward_naive(self, input_ids: torch.Tensor, start_pos: int = 0) -> torch.Tensor:
        image_mask = None  # text-only: no image spans
        engram_mask = None
        engram_hashes = self.engram_hash(input_ids, start_pos, engram_mask) if self.engram_hash is not None else None
        # Reset the shared attention runtime at the start of each NEW request
        # (start_pos==0 == prefill). Within a request, decode steps (start_pos>0)
        # MUST reuse the index_k/compress_kv/topk_idxs/candidates written during
        # prefill, because ratio>1 layers skip rewriting index_k when their compress
        # group is incomplete -- so do NOT reset on decode. The native ground truth
        # (inference/model.py) never resets because it serves one request per model;
        # this harness runs a warmup pass then the real prompts on the same model,
        # so a stale warmup state would leak. Only prefill is a safe reset point.
        if start_pos == 0:
            shared_attn.compress_kv = None
            shared_attn.index_k = None
            shared_attn.topk_idxs = None
            shared_attn.candidates = None
        h = self.embed(input_ids)
        h = h.unsqueeze(2).repeat(1, 1, self.hc_mult, 1)
        pre_mix = make_identity_pre_mix(h, self.hc_mult)
        # XLITE_DISABLE_ENGRAM=1: skip the engram gate entirely (A/B probe -- is
        # the engram contribution responsible for the EOS/special-token output?).
        disable_engram = os.getenv("XLITE_DISABLE_ENGRAM", "0") == "1"
        _ldump = int(os.getenv("RANK", "0")) == 0 and os.getenv("XLITE_LAYER_DUMP") == "1"
        for _li, layer in enumerate(self.layers):
            if (layer.engram is not None) and not disable_engram:
                token_mask = (
                    engram_mask
                    if engram_mask is not None
                    else torch.ones(h.size(0), h.size(1), dtype=torch.bool, device=h.device)
                )
                h = layer.engram(h, engram_hashes[:, :, layer.engram.layer_hash_index, :], token_mask)
                if _ldump:
                    import sys as _sys

                    _hs = h[0, -1].float().reshape(-1)
                    print(
                        f"[NENG L{_li}] norm={_hs.norm().item():.4f} min={_hs.min().item():.4f} "
                        f"max={_hs.max().item():.4f} mean={_hs.mean().item():.6f}",
                        file=_sys.stderr,
                        flush=True,
                    )
            h, pre_mix = layer(h, start_pos, pre_mix, image_mask)
            if _ldump:
                import sys as _sys

                _hs = h[0, -1].float().reshape(-1)
                print(
                    f"[NLAY L{_li}] norm={_hs.norm().item():.4f} min={_hs.min().item():.4f} "
                    f"max={_hs.max().item():.4f} mean={_hs.mean().item():.6f}",
                    file=_sys.stderr,
                    flush=True,
                )
        h = self.layers[-1].hc_pre(h, pre_mix)
        logits = self.head(self.norm(h))  # ParallelHead slices last pos -> [batch, vocab]
        if int(os.getenv("RANK", "0")) == 0:
            import sys

            lt = logits[0]  # [vocab] for batch 0
            topv, topi = lt.topk(8)
            topstr = " ".join(f"{i.item()}({v:.2f})" for v, i in zip(topv, topi))
            last_in = input_ids[0, -1].item()
            print(
                f"[ENGDBG {'OFF' if disable_engram else 'ON '}] start_pos={start_pos} "
                f"seqlen={input_ids.size(1)} last_in={last_in} "
                f"nan={torch.isnan(lt).any().item()} inf={torch.isinf(lt).any().item()} "
                f"max={lt.max().item():.3f} min={lt.min().item():.3f} "
                f"argmax={lt.argmax().item()} top8={topstr}",
                file=sys.stderr,
                flush=True,
            )
        return logits

    # ---- xlite path ----
    def prepare_xlite_attnmeta_v2(self, tokens: torch.Tensor, start_pos: int):
        """Build an AttnMetaV2 for V4.1 (role-driven CXA planes), uniform batch.

        Unlike V4 (gated on ratio==4), V4.1 has no ratio==4 layer. Plane order:
        (indexer_state, indexer_k, compress_kv, state, swa_kv). indexer_state is
        ALWAYS empty (V4.1 has no indexer compressor). storage block_size for
        indexer_k/compress_kv is config_bs // ratio (tokens_per_state = ratio).
        Per-layer rows are role-driven; consumer layers alias the source's row.
        Modeled on tests/models/xlite_utils.py (uniform identity pools) + the
        adapter's role-driven per-layer rows.
        """
        args = self.args
        roles = self._v41_roles
        ratios = list(args.compress_ratios)[: args.n_layers]
        batch, seqlen = tokens.size(0), tokens.size(1)
        device = tokens.device
        (bs_idx_state, bs_idx_k, bs_comp, bs_state, bs_swa) = cxa_block_sizes
        empty = torch.zeros(0, dtype=torch.int32, device=device)

        meta = AttnMetaV2()
        meta.lens_cpu = [seqlen] * batch
        meta.cached_lens_cpu = [start_pos] * batch
        meta.lens = torch.full((batch,), seqlen, dtype=torch.int32, device=device)
        meta.cached_lens = torch.full((batch,), start_pos, dtype=torch.int32, device=device)
        meta.query_start_loc = (torch.arange(batch + 1, dtype=torch.int32) * seqlen).to(device)
        meta.positions = torch.arange(start_pos, start_pos + seqlen, dtype=torch.int64).repeat(batch).to(device)

        bidx = np.arange(batch, dtype=np.int32).reshape(-1, 1)
        abs_pos = np.arange(start_pos, start_pos + seqlen, dtype=np.int32)

        def _identity_bt(bs):
            step = (args.max_seq_len + bs - 1) // bs
            block_num = (seqlen + start_pos + bs - 1) // bs
            bt = np.zeros((batch, step), dtype=np.int32)
            bt[:, :block_num] = bidx * step + np.arange(block_num, dtype=np.int32)
            return torch.from_numpy(bt).to(device), step

        # SWA plane (4): identity block table + per-token abs-pos slots.
        bt_swa, _ = _identity_bt(bs_swa)
        sm_swa = torch.from_numpy(
            (bidx * np.int32(((args.max_seq_len + bs_swa - 1) // bs_swa) * bs_swa) + abs_pos)
            .reshape(-1)
            .astype(np.int32)
        ).to(device)
        # STATE plane (3): per-token abs pos at state_bs (write path).
        bt_state, _ = _identity_bt(bs_state)
        sm_state = torch.from_numpy(np.tile(abs_pos, (batch, 1)).reshape(-1).astype(np.int32)).to(device)

        # Per-ratio compress + indexer slot mappings / block tables. indexer_k and
        # compress_kv share the same ratio stride (storage_bs = config_bs // ratio).
        comp_sm, idx_sm, comp_bt, idx_bt = {}, {}, {}, {}
        for ratio in sorted({r for r in ratios if r > 0}):
            storage_bs = bs_comp // ratio
            rows_per_req = (args.max_seq_len + ratio - 1) // ratio
            stride = ((rows_per_req + storage_bs - 1) // storage_bs) * storage_bs
            blocks_per_req = stride // storage_bs
            n_blocks = ((start_pos + seqlen) // ratio) - (start_pos // ratio)
            row = np.arange(start_pos // ratio, start_pos // ratio + max(n_blocks, 0), dtype=np.int32)
            sm_2d = (bidx * np.int32(stride) + row) if n_blocks > 0 else np.zeros((batch, 0), dtype=np.int32)
            comp_sm[ratio] = torch.from_numpy(sm_2d.reshape(-1).astype(np.int32)).to(device) if n_blocks > 0 else empty
            comp_bt[ratio] = torch.from_numpy(
                (bidx * blocks_per_req + np.arange(blocks_per_req, dtype=np.int32)).astype(np.int32)
            ).to(device)
            idx_storage_bs = bs_idx_k // ratio
            idx_rows = ((rows_per_req + idx_storage_bs - 1) // idx_storage_bs) * idx_storage_bs
            idx_blocks = idx_rows // idx_storage_bs
            idx_sm[ratio] = comp_sm[ratio]  # same per-block slots
            idx_bt[ratio] = torch.from_numpy(
                (bidx * idx_blocks + np.arange(idx_blocks, dtype=np.int32)).astype(np.int32)
            ).to(device)

        # Per-layer rows (role-driven). Consumers alias the source's plane.
        bt_rows, sm_rows = [], []
        for i, r in enumerate(roles):
            ratio = ratios[i]
            if ratio == 0:
                bt_rows.append([empty, empty, empty, empty, bt_swa])
                sm_rows.append([empty, empty, empty, empty, sm_swa])
                continue
            kv_src = r.kv_source_layer
            src_ratio = ratios[kv_src] if kv_src >= 0 else ratio
            row_bt = [empty, empty, empty, empty, bt_swa]
            row_sm = [empty, empty, empty, empty, sm_swa]
            row_bt[2] = comp_bt[src_ratio]  # compress_kv (plane 2)
            row_sm[2] = comp_sm[src_ratio]
            if ratio == 2 and r.is_kv_source:  # state (plane 3): ratio2 kv_source
                row_bt[3] = bt_state
                row_sm[3] = sm_state
            if r.is_index_source:  # indexer_k (plane 1)
                row_bt[1] = idx_bt[src_ratio]
                row_sm[1] = idx_sm[src_ratio]
            bt_rows.append(row_bt)
            sm_rows.append(row_sm)

        # Flat defaults: plane0 (indexer_state) always empty; plane2/1 from the
        # first kv_source's ratio; plane3 (state) from ratio2 kv_source; plane4 swa.
        first_kv = next((i for i, r in enumerate(roles) if r.is_kv_source), 0)
        first_ratio = ratios[first_kv]
        meta.block_tables = [
            empty,
            idx_bt.get(first_ratio, empty),
            comp_bt.get(first_ratio, empty),
            bt_state if first_ratio == 2 else empty,
            bt_swa,
        ]
        meta.slot_mapping = [
            empty,
            idx_sm.get(first_ratio, empty),
            comp_sm.get(first_ratio, empty),
            sm_state if first_ratio == 2 else empty,
            sm_swa,
        ]
        meta.block_tables_per_layer = bt_rows
        meta.slot_mapping_per_layer = sm_rows
        return meta

    def prepare_engram_inputs(self, input_ids: torch.Tensor, start_pos: int):
        """Run the native engram hash + lookup and shape the output for
        ``Runtime.set_engram_inputs``. Returns (rows_vec, mask): rows_vec has one
        [T, n_hash_cols*head_dim] bf16 tensor per engram layer (the dequantized
        embed rows; the C++ path runs wkv(lookups) + the gate math itself), and
        mask is [T] int32 (text-only -> all ones). Empty rows_vec disables the gate."""
        if self.engram_hash is None or self.engram_layout is None:
            return [], torch.empty(0, dtype=torch.int32)
        batch, seqlen = input_ids.shape
        num_tokens = batch * seqlen
        hash_ids = self.engram_hash(input_ids, start_pos, None)  # [B, L, n_layers, n_hash_cols]
        rows_vec = []
        for lid in self.engram_layout.layer_ids:
            layer = self.layers[lid]
            assert layer.engram is not None
            look = layer.engram.lookup(hash_ids[:, :, layer.engram.layer_hash_index, :])  # [T, cols*dim]
            rows_vec.append(look[:num_tokens].to(torch.bfloat16))
        mask = torch.ones(num_tokens, dtype=torch.int32, device=input_ids.device)
        return rows_vec, mask

    @torch.inference_mode()
    def forward_xlite(self, tokens: torch.Tensor, start_pos: int = 0) -> torch.Tensor:
        """Forward using V2 device-tensor attention metadata (zero-copy path)."""
        args = self.args
        # head.weight is fp32; forward_get_logits all-gathers over TP (dim 0).
        logits = torch.empty(
            world_size, tokens.size(0), args.vocab_size // world_size, device=tokens.device, dtype=torch.float32
        )
        tokens = tokens.contiguous().view(tokens.size(0), tokens.size(1))
        batch, seqlen = tokens.size(0), tokens.size(1)
        logits_indices = torch.arange(batch, dtype=torch.int32, device=tokens.device) * seqlen + (seqlen - 1)
        attn_meta = self.prepare_xlite_attnmeta_v2(tokens, start_pos)
        import sys as _sys

        if os.getenv("XLITE_SYNC_PROBE") == "1" and self.global_rank == 0:
            torch.npu.synchronize()
            print(
                "=== XLITE_SYNC_PROBE: sync after prepare_attnmeta+engram_inputs OK ===", file=_sys.stderr, flush=True
            )
        rows_vec, mask = self.prepare_engram_inputs(tokens, start_pos)
        if os.getenv("XLITE_SYNC_PROBE") == "1" and self.global_rank == 0:
            torch.npu.synchronize()
            print("=== XLITE_SYNC_PROBE: sync after engram lookup OK ===", file=_sys.stderr, flush=True)
        _skip_engram = os.getenv("XLITE_SKIP_ENGRAM") == "1"
        # An empty rows_vec resizes _engramRowsVec to 0, so the engram gate's
        # size check (engramIdx < size) fails and the whole engram block is
        # skipped. Covers both XLITE_SKIP_ENGRAM and the engram-tables-unloaded
        # case (prepare_engram_inputs returns empty rows) uniformly.
        if _skip_engram or not rows_vec:
            self.xlite_rt.set_engram_inputs([], torch.empty(0, dtype=torch.int32))
        else:
            self.xlite_rt.set_engram_inputs(rows_vec, mask)
        stream = torch.npu.current_stream().npu_stream
        h = torch.empty(tokens.numel(), args.dim, device=tokens.device)
        freqs_cis = [layer.attn.freqs_cis for layer in self.layers]  # per-layer (compress vs non)
        import sys as _sys

        if self.global_rank == 0 and os.getenv("XLITE_META_DUMP") == "1":

            def _dinfo(name, t):
                if not torch.is_tensor(t) or t.numel() == 0:
                    print(f"  [META] {name}: empty", file=_sys.stderr, flush=True)
                    return
                mx = int(t.max().item()) if t.dtype in (torch.int32, torch.int64) and t.numel() else "NA"
                print(
                    f"  [META] {name}: shape={list(t.shape)} dtype={t.dtype} dev={t.device} "
                    f"min={int(t.min().item()) if isinstance(mx, int) else 'NA'} max={mx}",
                    file=_sys.stderr,
                    flush=True,
                )

            print(
                f"=== XLITE_META_DUMP rank0 seqlen={seqlen} start_pos={start_pos} "
                f"tok_dev={tokens.device} fc0_dev={freqs_cis[0].device} "
                f"fc0_dtype={freqs_cis[0].dtype} fc0_shape={list(freqs_cis[0].shape)} ===",
                file=_sys.stderr,
                flush=True,
            )
            for pi, nm in enumerate(("idx_state", "idx_k", "compress_kv", "state", "swa")):
                _dinfo(f"sm_flat[{pi}]", attn_meta.slot_mapping[pi])
                _dinfo(f"bt_flat[{pi}]", attn_meta.block_tables[pi])
            lc = self.xlite_kv_cache[2]  # first ratio2 kv_source layer
            print(
                "  [META] kv[2] planes: "
                + " ".join(
                    f"{i}:{list(t.shape) if torch.is_tensor(t) and t.numel() else 'empty'}" for i, t in enumerate(lc)
                ),
                file=_sys.stderr,
                flush=True,
            )
        print(
            f"=== XLITE_FWDTRACE forward_v2 ENTER batch={batch} seqlen={seqlen} "
            f"start_pos={start_pos} skip_engram={_skip_engram} n_rows={len(rows_vec)} "
            f"kv_layers={len(self.xlite_kv_cache)} freqs={len(freqs_cis)} ===",
            file=_sys.stderr,
            flush=True,
        )
        if os.getenv("XLITE_SYNC_PROBE") == "1" and self.global_rank == 0:
            torch.npu.synchronize()
            print("=== XLITE_SYNC_PROBE: sync right before forward_v2 OK ===", file=_sys.stderr, flush=True)
        self.xlite_model.forward_v2(
            rt=self.xlite_rt,
            input=tokens.flatten(),
            attn_meta=attn_meta,
            kv_cache=self.xlite_kv_cache,
            freqs_cis=freqs_cis,
            output=h,
            curr_stream=stream,
        )
        print("=== XLITE_FWDTRACE forward_v2 DONE -> forward_get_logits ===", file=_sys.stderr, flush=True)
        self.xlite_model.forward_get_logits(
            rt=self.xlite_rt,
            input=h,
            indices=logits_indices,
            output=logits,
            curr_stream=stream,
        )
        logits = logits.permute(1, 0, 2).reshape(tokens.size(0), args.vocab_size)
        if self.global_rank == 0:
            lt = logits[0]
            topv, topi = lt.topk(8)
            topstr = " ".join(f"{i.item()}({v:.2f})" for v, i in zip(topv, topi))
            last_in = tokens[0, -1].item()
            print(
                f"[XLITE_DBG] start_pos={start_pos} seqlen={seqlen} last_in={last_in} "
                f"nan={torch.isnan(lt).any().item()} inf={torch.isinf(lt).any().item()} "
                f"max={lt.max().item():.3f} min={lt.min().item():.3f} "
                f"argmax={lt.argmax().item()} top8={topstr}",
                file=_sys.stderr,
                flush=True,
            )
        return logits

    @torch.inference_mode()
    def forward(self, input_ids: torch.Tensor, start_pos: int = 0):
        if forward_backend == "xlite":
            return self.forward_xlite(input_ids, start_pos)
        return self.forward_naive(input_ids, start_pos)

    # ---- weight loading (Ascend w8a8 format, flat keys, no model. prefix) ----
    def load_weights(self, model_path: str):
        """Load the DeepSeek-V4.1-Flash-1017-w8a8 Ascend checkpoint (flat keys).
        int8 weights carry .weight_scale/.weight_offset; bf16 weights are bare
        .weight. The engram embed table (int8 + e8m0 .scale) is loaded separately
        in chunks (~6-12 GiB/rank); everything else streams through the main
        iterator. Vision/aligner/MTP weights are skipped (text-only reference)."""
        args = self.args
        assert args.dim % world_size == 0
        assert args.n_heads % world_size == 0
        assert args.vocab_size % world_size == 0
        assert args.o_groups % world_size == 0
        assert args.index_n_heads % world_size == 0

        n_local_experts = args.n_routed_experts // args.moe_ep_size
        moe_ep_id = global_rank // args.moe_tp_size

        param_dict = {name: param for name, param in self.named_parameters()}
        for _, param in self.named_parameters():
            param.requires_grad = False

        # Bind the compressor/indexer shared caches + freqs (sources own buffers).
        for layer in self.layers:
            if layer.attn.is_kv_source:
                layer.attn.compressor.kv_cache = layer.attn.compress_kv_cache
                layer.attn.compressor.freqs_cis = layer.attn.freqs_cis
            if layer.attn.indexer is not None:
                layer.attn.indexer.freqs_cis = layer.attn.freqs_cis

        ENGRAM_EMBED_SUFFIXES = (".engram.embed.weight", ".engram.embed.scale")

        for name, loaded_weight in hf_model_weights_iterator(model_path):
            if "rotary_emb.inv_freq" in name or "g_idx" in name:
                continue
            if name.startswith("mtp.") or name.startswith("vision.") or name.startswith("aligner."):
                continue
            if name.endswith(ENGRAM_EMBED_SUFFIXES):  # engram embed handled separately
                continue
            if name.endswith(".quant_type"):
                continue
            if name.startswith("layers."):
                layer_id = int(name.split(".")[1])
                if layer_id >= args.n_layers:  # skip MTP tail
                    continue

            # EP shard of routed experts: skip experts not on this rank.
            if "experts" in name and "shared_experts" not in name:
                idx = int(name.split(".")[-3])
                if idx < moe_ep_id * n_local_experts or idx >= (moe_ep_id + 1) * n_local_experts:
                    continue

            target_name = name
            # The Ascend w8a8 checkpoint stores the per-row int8 scale as
            # ``.weight_scale`` (with a matching ``.weight_offset``), but Linear
            # registers it as the parameter ``.scale`` (see Linear.__init__).
            # Rename so the checkpoint key resolves to the model parameter.
            if target_name.endswith(".weight_scale"):
                target_name = target_name[: -len(".weight_scale")] + ".scale"
            is_scale = target_name.endswith(".scale")
            is_offset = target_name.endswith(".weight_offset")
            # engram.q_weight/k_weight have no .weight suffix -- keep as-is.

            # ===== Pre-merged expert w13: redirect w1/w3 loads into half views =====
            # Experts allocate ONE w13 [2*inter,dim] int8 tensor; w1/w3 are
            # zero-copy halves (see Expert.__init__). The checkpoint keeps the
            # separate w1/w3 keys (weight + per-row scale/offset), so land each
            # in the matching half of the w13 parameter. This must run BEFORE
            # the param_dict membership gate below: w1/w3 no longer exist as
            # model params, so without the redirect those keys would be
            # bypass-warned and the expert weights would never load.
            parts = target_name.split(".")
            if (
                parts[-1] in ("weight", "scale", "weight_offset")
                and parts[-2] in ("w1", "w3")
                and (parts[-3] == "shared_experts" or (len(parts) >= 4 and parts[-4] == "experts"))
            ):
                full = param_dict[".".join(parts[:-2]) + ".w13." + parts[-1]]
                half = full.shape[0] // 2
                param = full[:half] if parts[-2] == "w1" else full[half:]
            elif target_name not in param_dict:
                logger.warning("Loading model has no param named %s in checkpoints, bypass.", target_name)
                continue
            else:
                param = param_dict[target_name]

            # ===== Embed / Head (vocab parallel) =====
            if target_name == "embed.weight":
                load_tensor_parallel_weights(
                    param, loaded_weight, args.vocab_size, args.dim, target_name, True, False, rank, world_size
                )
                continue
            if target_name == "head.weight":
                load_tensor_parallel_weights(
                    param, loaded_weight, args.dim, args.vocab_size, target_name, False, True, rank, world_size
                )
                continue

            # ===== int8 weight tensors (W8A8_DYNAMIC) =====
            # wq_b (ColumnParallel): shard output dim.
            if target_name.endswith(".wq_b.weight") and "indexer" not in target_name:
                load_tensor_parallel_weights(
                    param,
                    loaded_weight,
                    args.q_lora_rank,
                    args.n_heads * args.head_dim,
                    target_name,
                    False,
                    True,
                    rank,
                    world_size,
                )
                continue
            if target_name.endswith("indexer.wq_b.weight"):
                # Indexer uses index_n_heads (NOT attention n_heads): wq_b out =
                # index_n_heads * index_head_dim. Shard by index_n_heads to match.
                load_tensor_parallel_weights(
                    param,
                    loaded_weight,
                    args.q_lora_rank,
                    args.index_n_heads * args.index_head_dim,
                    target_name,
                    False,
                    True,
                    rank,
                    world_size,
                )
                continue
            # experts w1/w2/w3 / shared_experts w1/w2/w3: int8 EP/Copy (separate).
            if (
                "experts" in target_name
                and target_name.endswith(".weight")
                and target_name.rsplit(".", 2)[-2] in ("w1", "w2", "w3")
            ):
                loaded_weight = convert_pyslice_to_tensor(loaded_weight)
                param.data.copy_(loaded_weight)
                continue

            # ===== per-row scale/offset for int8 Linear (shard output dim for col-parallel) =====
            # Both attn.wq_b and indexer.wq_b are ColumnParallel: their scale/offset
            # shard the output dim. param.shape[0] is already the per-rank shard size
            # (n_heads*head_dim//world for attn, index_n_heads*index_head_dim//world
            # for indexer), so the same slice works for both.
            if is_scale or is_offset:
                loaded_weight = convert_pyslice_to_tensor(loaded_weight)
                col_parallel = any(s in target_name for s in ("wq_b", "wo_a")) and "wo_b" not in target_name
                if col_parallel:
                    shard_size = param.shape[0]
                    loaded_weight = loaded_weight[rank * shard_size : (rank + 1) * shard_size].contiguous()
                param.data.copy_(loaded_weight)
                continue

            # ===== wo_a: ColumnParallel (shard output dim). wo_b: RowParallel. =====
            if target_name.endswith(".wo_a.weight"):
                in_features = args.n_heads * args.head_dim // args.o_groups
                load_tensor_parallel_weights(
                    param,
                    loaded_weight,
                    in_features,
                    args.o_groups * args.o_lora_rank,
                    target_name,
                    False,
                    True,
                    rank,
                    world_size,
                )
                continue
            if target_name.endswith(".wo_b.weight"):
                load_tensor_parallel_weights(
                    param,
                    loaded_weight,
                    args.o_groups * args.o_lora_rank,
                    args.dim,
                    target_name,
                    True,
                    True,
                    rank,
                    world_size,
                )
                continue
            # indexer.weights_proj: ColumnParallel over index_n_heads (bf16).
            if target_name.endswith("indexer.weights_proj.weight"):
                load_tensor_parallel_weights(
                    param, loaded_weight, args.dim, args.index_n_heads, target_name, False, True, rank, world_size
                )
                continue

            # attn_sink: per-head sink, shard along head dim.
            if target_name.endswith(".attn.attn_sink"):
                loaded_weight = convert_pyslice_to_tensor(loaded_weight)
                shard = param.shape[0]
                param.data.copy_(loaded_weight[rank * shard : (rank + 1) * shard].contiguous())
                continue
            # gate.weight: FLOAT in ckpt, param is fp32.
            if target_name.endswith(".ffn.gate.weight"):
                param.data.copy_(convert_pyslice_to_tensor(loaded_weight).float())
                continue
            # engram.q_weight / k_weight: [hc_mult, dim] -- replicated (no shard).
            if target_name.endswith("engram.q_weight") or target_name.endswith("engram.k_weight"):
                param.data.copy_(convert_pyslice_to_tensor(loaded_weight))
                continue

            # Fallback: direct copy (norms, hc_*, gate bias, wq_a, wkv, compressor.*,
            # indexer.{wk,k_norm}, engram.wkv -- all replicated or already-sharded-free).
            loaded_weight = convert_pyslice_to_tensor(loaded_weight)
            if param.shape != loaded_weight.shape:
                logger.warning(
                    "shape mismatch for %s: param=%s ckpt=%s",
                    target_name,
                    tuple(param.shape),
                    tuple(loaded_weight.shape),
                )
            param.data.copy_(loaded_weight)

        torch.npu.empty_cache()

        # engram embed tables (int8 + e8m0, chunked, head-row sharded).
        if self.engram_layout is not None:
            self._load_engram_tables(model_path)
            # engram QuaRot rotation block ([32,32]) for the native gate + xlite.
            self.engram_rotation = load_engram_rotation_block(model_path, args.dim)
            for layer in self.layers:
                if layer.engram is not None:
                    layer.engram.rotation = self.engram_rotation.to(next(layer.parameters()).device)

        if forward_backend == "xlite":
            local_rank = int(os.getenv("LOCAL_RANK", "0"))
            self.xlite_rt = Runtime(
                local_rank,
                size=0,
                rank=self.global_rank,
                tp_size=self.tp_size,
                dp_size=self.dp_size,
                moe_tp_size=args.moe_tp_size,
                moe_ep_size=args.moe_ep_size,
            )
            self._build_v41_roles()
            self.init_xlite_model(args)
            kv_size = self.init_xlite_kvcache(args)
            # dbg=1 makes the C++ DummyRun print its "calculated size" so the
            # pool request is visible per rank; combined with the free-memory
            # snapshot below this pins down init_tensor_pool OOM margins exactly.
            pool_size = self.xlite_model.get_tensor_pool_size(dbg=1)
            _free, _tot = torch.npu.mem_get_info()
            # pool_size 单位是 MB (get_tensor_pool_size 返回 DIV_ROUND_UP(bytes, 1<<20));
            # 之前误当 bytes 除以 1024**3, 10GiB 的池显示成 0.00GiB, 误导排查。
            print(
                f"[POOLDBG] rank={self.global_rank} free={_free / 1024**3:.2f}GiB"
                f" pool_request={pool_size / 1024:.2f}GiB ({pool_size} MiB)",
                flush=True,
            )
            self.xlite_rt.init_tensor_pool(pool_size)
            if self.global_rank == 0:
                dev_mem = cpu_mem = 0
                for _, p in self.named_parameters():
                    sz = p.element_size() * p.numel()
                    if p.device.type == "cpu":
                        cpu_mem += sz
                    else:
                        dev_mem += sz
                print(
                    f"Memory usage: Model(NPU): {dev_mem // 1024 // 1024} MB"
                    f" Model(CPU engram): {cpu_mem // 1024 // 1024} MB"
                    f" KV Cache: {kv_size // 1024 // 1024} MB"
                    f" Tensor pool: {pool_size} MB"
                )
            # Note: the xlite init above (Runtime HCCL-comm init, DummyRun pool
            # measurement, kvcache/pool aclrtMalloc) plus whatever expandable_segments
            # still caches (small load-time transients; the big expert w13 duplicate
            # was eliminated by pre-merging in Expert) leaves several GiB free only
            # when msl stays small. run.sh's XLITE_MAX_SEQ_LEN env (default 2048,
            # gate_run-safe) caps the pool+kvcache; >16k needs the full ~23 GiB
            # headroom the pre-merge reclaims.

    def _load_engram_tables(self, model_path: str):
        """Stream each engram layer's int8 codes + e8m0 scales, head-row sharded.
        Each rank owns rows [vocab_start, vocab_end) of its head columns. Read in
        65536-row chunks via the safetensors index (analogue of vllm-ascend
        ``AscendParallelEngramEmbedding._load_into_storage``). Codes land in int8,
        scales kept as uint8 (F8_E8M0), decoded at lookup."""
        import json

        from safetensors import safe_open

        root = Path(model_path)
        index = None
        for idx_name in ("quant_model_weights.safetensors.index.json", "model.safetensors.index.json"):
            candidate = root / idx_name
            if candidate.is_file():
                index = json.loads(candidate.read_text())["weight_map"]
                break
        if index is None:
            raise FileNotFoundError("Engram tables need a safetensors index.json in the checkpoint root")

        for slot, layer_id in enumerate(self.engram_layout.layer_ids):
            layer = self.layers[layer_id]
            assert layer.engram is not None
            embed = layer.engram.embed
            key = f"layers.{layer_id}.engram.embed.weight"
            scale_key = f"layers.{layer_id}.engram.embed.scale"
            if key not in index:
                raise KeyError(f"Engram table {key!r} not in checkpoint index")
            start, end = embed.vocab_start_idx, embed.vocab_end_idx
            chunk_rows = 65536
            if start < end:
                with safe_open(root / index[key], framework="pt", device="cpu") as f:
                    tensor = f.get_slice(key)
                    for cs in range(start, end, chunk_rows):
                        stop = min(cs + chunk_rows, end)
                        off = cs - start
                        n = stop - cs
                        embed.weight.data[off : off + n].copy_(tensor[cs:stop])
                with safe_open(root / index[scale_key], framework="pt", device="cpu") as f:
                    scale = f.get_slice(scale_key)
                    for cs in range(start, end, chunk_rows):
                        stop = min(cs + chunk_rows, end)
                        off = cs - start
                        n = stop - cs
                        embed.weight_scale.data[off : off + n].copy_(scale[cs:stop].view(torch.uint8))
            if self.global_rank == 0:
                logger.info("Engram layer %d rows [%d, %d) loaded from %s", layer_id, start, end, index[key])

    # ---- xlite model wiring (mirrors DeepseekV41XliteModel._build_model) ----
    def _build_v41_roles(self):
        """Build the per-layer V41LayerRole list (mirrors the adapter)."""
        args = self.args
        kv_sources = list(args.kv_source_layer_ids)
        index_sources = list(args.index_source_layer_ids)
        candidate_source = args.candidate_source_layer_id
        engram_layers = list(args.engram_layer_ids)

        def _latest_source(i, sources):
            s = -1
            for src in sources:
                if src <= i:
                    s = src
                else:
                    break
            return s

        roles = []
        for i in range(args.n_layers):
            r = V41LayerRole()
            r.kv_source_layer = _latest_source(i, kv_sources)
            r.index_source_layer = _latest_source(i, index_sources)
            r.is_kv_source = i in kv_sources
            r.is_index_source = i in index_sources
            r.is_candidate_source = i == candidate_source
            r.uses_candidate_filter = (
                _latest_source(i, index_sources) > candidate_source if candidate_source >= 0 else False
            )
            r.engram_slot = engram_layers.index(i) if i in engram_layers else -1
            roles.append(r)
        self._v41_roles = roles

    @staticmethod
    def _xlite_scale_of(scale: torch.Tensor) -> torch.Tensor:
        """[out,1] fp32 scale -> [out*2,1] fp32 deq_scale (scale at [0::2],
        fixpipe layout). Matches the adapter's ``_transform_deq_scale``."""
        out = torch.zeros(scale.shape[0] * 2, 1, dtype=torch.float32, device=scale.device)
        out[0::2] = scale
        return out.contiguous()

    @staticmethod
    def _merged_w13(expert: Expert) -> tuple[torch.Tensor, torch.Tensor]:
        """w1 (gate) + w3 (up) -> w13 [out*2, in] + merged scale. Matches vllm
        ``gate_up_proj`` and the xlite se_up_gate/re_up_gate merged-weight
        contract. Pre-merged experts (see Expert) already store this exact
        layout: return the w13 parameter storage-shared instead of cat-ing a
        second copy (the duplicate ~22.7 GiB/rank set OOMs the die at >15k msl)."""
        w13 = getattr(expert, "w13", None)
        if w13 is not None:
            return w13.weight, w13.weight.scale
        w = torch.cat([expert.w1.weight, expert.w3.weight], dim=0).contiguous()
        s = torch.cat([expert.w1.scale, expert.w3.scale], dim=0).contiguous()
        return w, s

    def init_xlite_model(self, args: ModelArgs):
        """Wire V4.1 weights into the xlite Model (mirrors DeepseekV41XliteModel._build_model)."""
        config = ModelConfig()
        config.vocab_size = args.vocab_size
        config.hidden_size = args.dim
        config.n_layers = args.n_layers
        config.n_heads = args.n_heads
        config.n_kv_heads = 1
        config.head_dim = args.head_dim
        config.nope_head_dim = args.head_dim - args.rope_head_dim
        config.rope_head_dim = args.rope_head_dim
        config.v_head_dim = args.head_dim
        config.q_lora_rank = args.q_lora_rank
        config.kv_lora_rank = args.head_dim
        config.norm_eps = args.norm_eps
        config.rope_theta = args.rope_theta
        config.softmax_scale = self.layers[0].attn.softmax_scale
        config.n_dense_layers = 0
        config.n_routed_experts = args.n_routed_experts
        config.n_shared_experts = args.n_shared_experts
        config.n_act_experts = args.n_activated_experts
        config.intermediate_size = args.moe_inter_dim
        config.moe_intermediate_size = args.moe_inter_dim
        config.route_scale = args.route_scale
        config.def_tp_size = self.tp_size
        config.def_dp_size = self.dp_size
        config.moe_ep_size = args.moe_ep_size
        config.moe_tp_size = args.moe_tp_size
        config.block_sizes = list(cxa_block_sizes)
        config.max_seq_len = args.max_seq_len
        config.max_batch_size = args.max_batch_size
        config.max_num_batched_tokens = args.max_batch_size * args.max_seq_len
        config.attn_type = AttnCxA
        config.o_groups = args.o_groups
        config.o_lora_rank = args.o_lora_rank
        config.window_size = args.sliding_window
        config.compress_rope_theta = args.compress_rope_theta
        config.original_seq_len = args.original_seq_len
        config.rope_factor = args.rope_factor
        config.beta_fast = args.beta_fast
        config.beta_slow = args.beta_slow
        config.hc_mult = args.hc_mult
        config.hc_sinkhorn_iters = args.hc_sinkhorn_iters
        config.hc_eps = args.hc_eps
        config.swiglu_limit = args.swiglu_limit
        config.n_hash_layers = 0  # V4.1 is topk-routed everywhere (no hash layers)
        config.compress_ratios = list(args.compress_ratios)[: args.n_layers]
        config.scoring_func = ScoringFuncSqrtsoftplus
        config.norm_topk_prob = True
        config.index_head_dim = args.index_head_dim
        config.index_n_heads = args.index_n_heads
        config.index_topk = args.index_topk
        config.v41_roles = self._v41_roles
        config.engram_layer_ids = list(args.engram_layer_ids)
        # Indexer C8 mask MUST agree with init_xlite_kv_cache's tuple arity (5 vs 6 planes).
        # V4.1's index-K write path (ForwardAttnCXAIndexer isV41 branch) quantizes to
        # int8+fp16-scale unconditionally, and the topk read path branches on this mask —
        # so index-source layers MUST be C8 (mask True, 6-plane tuple with the fp16
        # indexer_k_scale pool), matching the vendored adapter ([r.is_index_source for r
        # in roles]). Consumer layers keep 5-plane tuples; C++ never touches plane 5 for
        # them (write gated on latent, read gated on the mask).
        config.index_c8_mask = [r.is_index_source for r in self._v41_roles]
        # Candidate pre-filter: candidateTopkBlocks > 0 arms the mode
        # derivation (source layer emits relay block IDs, filter layers mask
        # non-candidate scores). Numerically a no-op while compressed length
        # <= topk*blockSize, so e2e equivalence is unaffected; this exercises
        # the mode-1/2 dispatch and the candidateSourceLayer role cross-check.
        config.candidate_source_layer = args.candidate_source_layer_id
        config.candidate_topk_blocks = args.candidate_topk_blocks if args.candidate_source_layer_id >= 0 else 0
        config.candidate_block_size = args.candidate_block_size

        self.xlite_model = Model()
        roles = self._v41_roles
        ratios = list(args.compress_ratios)[: args.n_layers]
        kv_mask = [r.is_kv_source for r in roles]
        ratio2_mask = [r.is_kv_source and ratios[i] == 2 for i, r in enumerate(roles)]

        self.xlite_model.embed = self.embed.weight
        self.xlite_model.norm = self.norm.weight.to(torch.bfloat16).contiguous()
        self.xlite_model.head = self.head.weight
        self.xlite_model.attn_norm = [L.attn_norm.weight.to(torch.bfloat16).contiguous() for L in self.layers]
        self.xlite_model.mlp_norm = [L.ffn_norm.weight.to(torch.bfloat16).contiguous() for L in self.layers]

        # CxA attention. wq_b is int8 (deq_scale); wkv/wq_a/wo_a/wo_b are FLOAT bf16.
        self.xlite_model.attn_wq_a = [L.attn.wq_a.weight for L in self.layers]
        self.xlite_model.attn_wkv = [L.attn.wkv.weight for L in self.layers]
        self.xlite_model.mla_q_b = [L.attn.wq_b.weight for L in self.layers]  # CxA reuses mla_q_b as wq_b
        self.xlite_model.mla_q_b_deq_scale = [self._xlite_scale_of(L.attn.wq_b.weight.scale) for L in self.layers]
        self.xlite_model.attn_wo_a = [L.attn.wo_a.weight for L in self.layers]
        self.xlite_model.attn_wo_b = [L.attn.wo_b.weight for L in self.layers]
        self.xlite_model.attn_sink = [L.attn.attn_sink for L in self.layers]
        self.xlite_model.mla_q_norm = [L.attn.q_norm.weight.to(torch.bfloat16).contiguous() for L in self.layers]
        self.xlite_model.mla_kv_norm = [L.attn.kv_norm.weight.to(torch.bfloat16).contiguous() for L in self.layers]
        self.xlite_model.attn_out = []  # CxA uses attn_wo_a/wo_b, not attn_out
        # wkv is FLOAT -> NO attn_wkv_deq_scale (binding one = DECISIVE-11 bug family).

        # Compressor (kv_source layers). V4.1 has NO ape. ratio2: fp32 wkv/wgate;
        # ratio1: bf16 wkv only (bypass, no gate/state). comp_norm always bf16.
        self.xlite_model.comp_w_kv = [
            (
                L.attn.compressor.wkv.weight.to(torch.float32 if ratio2_mask[i] else torch.bfloat16).contiguous()
                if kv_mask[i]
                else torch.empty(0, dtype=torch.float32)
            )
            for i, L in enumerate(self.layers)
        ]
        self.xlite_model.comp_w_gate = [
            (
                L.attn.compressor.wgate.weight.to(torch.float32).contiguous()
                if ratio2_mask[i]
                else torch.empty(0, dtype=torch.float32)
            )
            for i, L in enumerate(self.layers)
        ]
        self.xlite_model.comp_norm = [
            (
                L.attn.compressor.norm.weight.to(torch.bfloat16).contiguous()
                if kv_mask[i]
                else torch.empty(0, dtype=torch.bfloat16)
            )
            for i, L in enumerate(self.layers)
        ]
        # V4.1 has no ape anywhere / no idxComp: empty placeholders (kernel-gated).
        self.xlite_model.comp_ape = [torch.empty(0, dtype=torch.float32) for _ in self.layers]
        self.xlite_model.idx_comp_ape = [torch.empty(0, dtype=torch.float32) for _ in self.layers]
        self.xlite_model.idx_comp_w_kv = [torch.empty(0, dtype=torch.float32) for _ in self.layers]
        self.xlite_model.idx_comp_w_gate = [torch.empty(0, dtype=torch.float32) for _ in self.layers]
        self.xlite_model.idx_comp_norm = [torch.empty(0, dtype=torch.bfloat16) for _ in self.layers]

        # Indexer. index_source layers own wq_b (int8) + weights_proj (bf16);
        # owns_k layers additionally own wk + k_norm.
        self.xlite_model.idx_wq_b = [
            (L.attn.indexer.wq_b.weight if L.attn.indexer is not None else torch.empty(0)) for L in self.layers
        ]
        self.xlite_model.idx_wq_b_deq_scale = [
            (self._xlite_scale_of(L.attn.indexer.wq_b.weight.scale) if L.attn.indexer is not None else torch.empty(0))
            for L in self.layers
        ]
        self.xlite_model.idx_weights_proj = [
            (L.attn.indexer.weights_proj.weight if L.attn.indexer is not None else torch.empty(0, dtype=torch.bfloat16))
            for L in self.layers
        ]
        self.xlite_model.idx_w_k = [
            (
                L.attn.indexer.wk.weight.to(torch.bfloat16).contiguous()
                if (L.attn.indexer is not None and L.attn.indexer.owns_k)
                else torch.empty(0, dtype=torch.bfloat16)
            )
            for L in self.layers
        ]
        self.xlite_model.idx_k_norm = [
            (
                L.attn.indexer.k_norm.weight.to(torch.bfloat16).contiguous()
                if (L.attn.indexer is not None and L.attn.indexer.owns_k)
                else torch.empty(0, dtype=torch.bfloat16)
            )
            for L in self.layers
        ]

        # Multi-stage Hyper-Connections (per-layer direct params). V4.1 has no hc_head.
        for attr in ("hc_attn_fn", "hc_ffn_fn", "hc_attn_base", "hc_ffn_base", "hc_attn_scale", "hc_ffn_scale"):
            setattr(self.xlite_model, attr, [getattr(L, attr) for L in self.layers])

        # MoE. gate (FLOAT fp32), gate_bias (e_score_correction_bias). V4.1: no hash.
        self.xlite_model.gate = [L.ffn.gate.weight for L in self.layers]
        self.xlite_model.gate_bias = [
            (L.ffn.gate.bias if L.ffn.gate.bias is not None else torch.empty(0, dtype=torch.float32))
            for L in self.layers
        ]
        self.xlite_model.tid2eid = []
        # shared + routed experts: bind w13 (W8A8 int8, pre-merged in Expert) + w2.
        # _merged_w13 returns the w13 parameter storage-shared (no second copy);
        # the w1/w3 half-view refs are dropped so the only expert storage left is
        # the w13 param itself, aliased into the se_/re_ lists.
        # (forward_xlite only needs xlite_model, not self.layers weights.)
        _dbgf = os.getenv("XLITE_MEM_DEBUG")
        if _dbgf:
            _free, _tot = torch.npu.mem_get_info()
            _np = sum(p.numel() * p.element_size() for _, p in self.named_parameters())
            print(
                f"[MEMDBG] pre-expert: npu_free={_free / 1024**3:.2f}GiB named_params={_np / 1024**3:.2f}GiB",
                flush=True,
            )
        se_up_gate, se_up_gate_deq, se_down, se_down_deq = [], [], [], []
        re_up_gate, re_up_gate_deq, re_down, re_down_deq = [], [], [], []
        for L in self.layers:
            se = L.ffn.shared_experts
            w, s = self._merged_w13(se)
            se_up_gate.append(w)
            se_up_gate_deq.append(self._xlite_scale_of(s))
            se_down.append(se.w2.weight)  # alias: storage kept alive by se_down
            se_down_deq.append(self._xlite_scale_of(se.w2.weight.scale))
            # Drop self.layers refs: w1/w3 merged into w13; w2 aliased into se_down.
            se.w2.weight = se.w2.scale = None
            se.w1.weight = se.w1.scale = None
            se.w3.weight = se.w3.scale = None
            for i in range(L.ffn.experts_start_idx, L.ffn.experts_end_idx):
                ex = L.ffn.experts[i]
                w, s = self._merged_w13(ex)
                re_up_gate.append(w)
                re_up_gate_deq.append(self._xlite_scale_of(s))
                re_down.append(ex.w2.weight)  # alias: storage kept alive by re_down
                re_down_deq.append(self._xlite_scale_of(ex.w2.weight.scale))
                ex.w2.weight = ex.w2.scale = None
                ex.w1.weight = ex.w1.scale = None
                ex.w3.weight = ex.w3.scale = None
            torch.npu.empty_cache()
            if _dbgf and L.layer_id % 5 == 0:
                _free, _ = torch.npu.mem_get_info()
                print(
                    f"[MEMDBG] layer {L.layer_id} done: npu_free={_free / 1024**3:.2f}GiB "
                    f"re_up_gate={len(re_up_gate)} re_down={len(re_down)}",
                    flush=True,
                )
        self.xlite_model.se_up_gate = se_up_gate
        self.xlite_model.se_down = se_down
        self.xlite_model.se_up_gate_deq_scale = se_up_gate_deq
        self.xlite_model.se_down_deq_scale = se_down_deq
        self.xlite_model.re_up_gate = re_up_gate
        self.xlite_model.re_down = re_down
        self.xlite_model.re_up_gate_deq_scale = re_up_gate_deq
        self.xlite_model.re_down_deq_scale = re_down_deq
        torch.npu.empty_cache()

        # Engram weights (per-engram-layer). engram_wkv is FLOAT bf16 (NO deq_scale
        # field exists; binding one = DECISIVE-11). engram_rotation is the [32,32]
        # QuaRot block bound when value_projection_rotated=True.
        if args.engram_layer_ids:
            engram_layers = [self.layers[i] for i in args.engram_layer_ids]
            self.xlite_model.engram_wkv = [L.engram.wkv.weight.to(torch.bfloat16).contiguous() for L in engram_layers]
            self.xlite_model.engram_q_weight = [
                L.engram.q_weight.to(torch.bfloat16).contiguous() for L in engram_layers
            ]
            self.xlite_model.engram_k_weight = [
                L.engram.k_weight.to(torch.bfloat16).contiguous() for L in engram_layers
            ]
            rot_cfg = args.engram_rotation_config or {}
            # The rotation block must be bound to C++ whenever it was loaded for
            # the native gate (load_engram_rotation_block, line 1747) -- which is
            # whenever quarot.safetensors exists (returns eye(32) otherwise).
            # Native applies the rotation unconditionally (Engram.rotation set at
            # line 1750, used by engram_gate regardless of the config flag). The
            # prior gate on ``value_projection_rotated`` was wrong for this harness:
            # config.json has no engram_rotation_config, so ModelArgs defaults it to
            # None -> rot_cfg={} -> flag False -> engram_rotation bound EMPTY ->
            # C++ ``rotated=false`` -> the gate scores the residual in the (still
            # QuaRot-rotated) basis instead of the un-rotated original basis, so the
            # dot product is wrong, the sigmoid saturates, and the engram inject
            # blows up ~14x at L1 (native 7.89->11.12 vs xlite 7.89->158.84). Bind
            # the block whenever it was loaded; eye(32) (file absent) is a harmless
            # identity under C++'s ``rotated=true`` path, matching native exactly.
            value_rotated = rot_cfg.get("value_projection_rotated", True)
            if self.engram_rotation is not None and value_rotated:
                # MUST be on the NPU: the C++ engram rotation matmul reads this tensor's data
                # pointer as a GM address. A CPU/host VA (the default from
                # load_engram_rotation_block, which returns a CPU tensor) makes the kernel's
                # MTE2 DMA read an invalid GM address -> 507057 "cross-device memory access
                # times out". .to(dtype) alone leaves it on CPU; pin the device too.
                self.xlite_model.engram_rotation = self.engram_rotation.to(
                    device=torch.npu.current_device(), dtype=torch.float32
                ).contiguous()
            else:
                self.xlite_model.engram_rotation = torch.empty(0, dtype=torch.float32)

        # init() takes the GLOBAL rank (C++ derives tp_rank/ep_id from it).
        self.xlite_model.init(config, self.global_rank)

    def init_xlite_kvcache(self, args: ModelArgs):
        """Allocate the V4.1 CXA KV cache. Per-layer 5-tuple:
        (indexer_state, indexer_k, compress_kv, state, swa_kv). indexer_state is
        ALWAYS empty (V4.1 has no indexer compressor). indexer_k on is_index_source
        layers (int8 + fp16 scale when C8). compress_kv on kv_source layers.
        state on ratio==2 kv_source layers (fp32). swa_kv on every layer. storage
        block_size for indexer_k/compress_kv is config_bs // ratio."""
        dtype = torch.get_default_dtype()
        device = "npu"
        head_num = 1
        ratios = list(args.compress_ratios)[: args.n_layers]
        roles = self._v41_roles
        # V4.1's index-K write path quantizes to int8+fp16-scale unconditionally
        # (see init_xlite_model): index-source layers always need the int8 k cache
        # plus the 6th fp16 scale plane, matching config.index_c8_mask.
        use_c8 = True
        bs_idx_state, bs_idx_k, bs_comp, bs_state, bs_swa = cxa_block_sizes

        def _empty(d=None):
            return torch.empty(0, dtype=d or dtype, device=device)

        def _blocks(n_slots, bs):
            return (n_slots + bs - 1) // bs * args.max_batch_size

        self.xlite_kv_cache = []
        # Pass 1: allocate compress_kv (and state) for kv_source layers, so reader
        # layers can alias the source layer's compress_kv in pass 2 (C++ model.cpp:5232
        # requires ratio>0 non-kv-source readers to carry a non-empty compress_kv =
        # the source layer's long_kv_cache, mirroring native long_kv_source_prefix).
        comp_kv_by_source: dict[int, torch.Tensor] = {}
        # Indexer-K is owned by kv-source ∧ index-source layers; consumer
        # index-source layers alias the source's pool (mirrors native
        # shared_attn.index_k and the adapter's index_k_source_prefix). The
        # C++ write path skips consumers (latent == nullptr), so a fresh zero
        # pool would feed TopK all-zero K — alias the source's written pool.
        idx_kv_by_source: dict[int, tuple[torch.Tensor, torch.Tensor | None]] = {}
        for i in range(args.n_layers):
            ratio = ratios[i]
            role = roles[i]
            if role.is_kv_source:
                comp_storage_bs = bs_comp // ratio
                comp_rows = (args.max_seq_len + ratio - 1) // ratio
                comp_blocks = _blocks(comp_rows, comp_storage_bs)
                comp_kv_by_source[i] = torch.zeros(
                    comp_blocks, comp_storage_bs, head_num, args.head_dim, dtype=dtype, device=device
                )
                if role.is_index_source:
                    idx_storage_bs = bs_idx_k // ratio
                    idx_rows = (args.max_seq_len + ratio - 1) // ratio
                    idx_blocks = _blocks(idx_rows, idx_storage_bs)
                    idx_k = torch.zeros(
                        idx_blocks,
                        idx_storage_bs,
                        head_num,
                        args.index_head_dim,
                        dtype=torch.int8 if use_c8 else dtype,
                        device=device,
                    )
                    idx_k_scale = (
                        torch.zeros(idx_blocks, idx_storage_bs, 1, 1, dtype=torch.float16, device=device)
                        if use_c8
                        else None
                    )
                    idx_kv_by_source[i] = (idx_k, idx_k_scale)
        for i in range(args.n_layers):
            ratio = ratios[i]
            role = roles[i]
            indexer_state = _empty(torch.bfloat16)  # V4.1: always empty
            if role.is_index_source:
                if role.is_kv_source:
                    indexer_k, indexer_k_scale = idx_kv_by_source[i]
                else:
                    # Consumer index-source: alias the source's index-K pool.
                    # The block table (idx_bt[src_ratio]) is identity and uses
                    # the source's per-ratio storage page, so the alias reads
                    # the source's written K — never a fresh zero pool.
                    indexer_k, indexer_k_scale = idx_kv_by_source[role.kv_source_layer]
            else:
                indexer_k = _empty()
                indexer_k_scale = None
            if role.is_kv_source:
                compress_kv = comp_kv_by_source[i]
                if ratio == 2:
                    # C++ model.cpp:5194 expects state.shape[3] = 2*coff*head_dim where
                    # coff = LayerCoff(i) = 1 + overlap; V4.1 overlap=0 (LayerOverlap
                    # returns 0 for IsV41()) so coff=1, NOT ratio. Using ratio (2) here
                    # doubled the dim (2048 vs 1024) and tripped the shape check.
                    coff = 1  # V4.1: no overlap (LayerOverlap==0)
                    state_dim = 2 * coff * args.head_dim
                    state_blocks = _blocks(args.max_seq_len, bs_state)
                    state = torch.zeros(state_blocks, bs_state, head_num, state_dim, dtype=torch.float32, device=device)
                else:  # ratio==1 bypass: no gate state
                    state = _empty(torch.bfloat16)
            elif ratio > 0:
                # Reader layer: alias the source layer's compress_kv (shared storage).
                # state stays empty (compressor-write-only; readers never write state).
                compress_kv = comp_kv_by_source[role.kv_source_layer]
                state = _empty(torch.bfloat16)
            else:
                compress_kv = _empty()
                state = _empty(torch.bfloat16)
            swa_blocks = _blocks(args.max_seq_len, bs_swa)
            swa_kv = torch.zeros(swa_blocks, bs_swa, head_num, args.head_dim, dtype=dtype, device=device)
            if indexer_k_scale is not None:
                self.xlite_kv_cache.append((indexer_state, indexer_k, compress_kv, state, swa_kv, indexer_k_scale))
            else:
                self.xlite_kv_cache.append((indexer_state, indexer_k, compress_kv, state, swa_kv))

        return sum(t.numel() * t.element_size() for lc in self.xlite_kv_cache for t in lc)
