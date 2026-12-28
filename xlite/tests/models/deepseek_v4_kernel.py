#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""PyTorch implementations of V4-specific kernels (sparse_attn, hc_split_sinkhorn).

Pure-torch rewrites that keep the V4 reference path runnable on NPU without
tilelang compilation. Correctness is preserved; performance is not optimized.
"""

import torch
import torch.nn.functional as F

# ~64MB fp32 gather rows per chunk inside sparse_attn (see the comment there)
_SPARSE_ATTN_GATHER_ELEMS = 16 * 1024 * 1024


def sparse_attn(
    q: torch.Tensor,
    kv: torch.Tensor,
    attn_sink: torch.Tensor,
    topk_idxs: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor:
    """Sparse multi-head attention via index gathering + softmax.

    Args:
        q: [b, s, h, d] bf16
        kv: [b, n, d] bf16 (n = window_size + compressed_kv_len)
        attn_sink: [h] fp32, learnable sink bias added to softmax denominator
        topk_idxs: [b, s, topk] int32, -1 means masked-out position
        softmax_scale: scalar

    Returns:
        o: [b, s, h, d] bf16
    """
    b, s, h, d = q.size()
    topk = topk_idxs.size(-1)

    # Pad heads to >=16 only matters for the tilelang kernel; pure-torch path is fine with any h.

    # Clamp invalid indices to 0 and remember the mask.
    invalid = (topk_idxs < 0).to(q.device)  # [b, s, topk]
    idxs = topk_idxs.clamp(min=0).long().to(q.device)  # [b, s, topk]

    # Gather + softmax in query-row chunks: every op below is row-local (the
    # einsum contractions run over d / topk, softmax over topk), so chunking
    # is bit-identical to the one-shot form while bounding the fp32 gather
    # [chunk, topk, d] that otherwise reaches tens of GB on long-cache cases
    # (and doubles transiently when the gather was staged through a
    # preallocated buffer).
    chunk = max(1, _SPARSE_ATTN_GATHER_ELEMS // (topk * d))
    o_parts = []
    for bi in range(b):
        kv_bi = kv[bi]  # [n, d]
        idxs_bi = idxs[bi]  # [s, topk]
        invalid_bi = invalid[bi]  # [s, topk]
        q_bi = q[bi]  # [s, h, d]
        if s == 0:
            # parity with the one-shot form: an empty query yields an empty
            # [0, h, d] slice instead of torch.cat([]) raising
            o_parts.append(kv[bi].new_empty(0, h, d))
            continue
        out_rows = []
        for rs in range(0, s, chunk):
            re = min(rs + chunk, s)
            kv_gather = kv_bi[idxs_bi[rs:re]]  # [chunk, topk, d]
            # Mask out invalid positions: set their contribution to zero (via -inf scores).
            scores = torch.einsum("shd,std->sht", q_bi[rs:re], kv_gather) * softmax_scale  # [chunk, h, topk]
            scores = scores.masked_fill(invalid_bi[rs:re].unsqueeze(1), float("-inf"))

            # Numerically stable softmax with attn_sink folded into denominator.
            scores_max = scores.amax(dim=-1, keepdim=True)  # [chunk, h, 1]
            exp_scores = torch.exp(scores - scores_max)  # [chunk, h, topk]
            exp_scores = exp_scores.masked_fill(invalid_bi[rs:re].unsqueeze(1), 0.0)
            sum_exp = exp_scores.sum(dim=-1, keepdim=True)  # [chunk, h, 1]

            # attn_sink: [h] -> add exp(attn_sink - scores_max) to denominator
            # (sink logit is learnable per-head).
            sink_term = torch.exp(attn_sink.view(1, -1) - scores_max.squeeze(-1))  # [chunk, h]
            sum_exp = sum_exp.squeeze(-1) + sink_term  # [chunk, h]
            sum_exp = sum_exp.unsqueeze(-1)  # [chunk, h, 1]

            # Weighted sum: o = sum_t(exp_scores * kv_gather) / sum_exp
            o_c = torch.einsum("sht,std->shd", exp_scores, kv_gather)  # [chunk, h, d]
            o_c = o_c / sum_exp  # broadcast over d
            out_rows.append(o_c)
        o_parts.append(torch.cat(out_rows, dim=0))
    o = torch.stack(o_parts, dim=0)  # [b, s, h, d]
    return o.to(q.dtype)


def hc_split_sinkhorn(
    mixes: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_mult: int = 4,
    sinkhorn_iters: int = 20,
    eps: float = 1e-6,
):
    """Split the (2+hc_mult)*hc_mult mixing weights into pre/post/comb via Sinkhorn.

    Args:
        mixes: [b, s, mix_hc] fp32, where mix_hc = (2 + hc_mult) * hc_mult
        hc_scale: [3] fp32
        hc_base: [mix_hc] fp32
        hc_mult: int
        sinkhorn_iters: int
        eps: float

    Returns:
        pre: [b, s, hc_mult] fp32
        post: [b, s, hc_mult] fp32
        comb: [b, s, hc_mult, hc_mult] fp32
    """
    b, s, mix_hc = mixes.size()
    assert mix_hc == (2 + hc_mult) * hc_mult

    m = mixes.view(-1, mix_hc)  # [b*s, mix_hc]
    n = m.size(0)

    # pre: [n, hc_mult], sigmoid(mixes[:, :hc_mult] * scale[0] + base[:hc_mult]) + eps
    pre = torch.sigmoid(m[:, :hc_mult] * hc_scale[0] + hc_base[:hc_mult]) + eps

    # post: [n, hc_mult], 2 * sigmoid(mixes[:, hc_mult:2*hc_mult] * scale[1] + base[hc_mult:2*hc_mult])
    post = 2 * torch.sigmoid(m[:, hc_mult : 2 * hc_mult] * hc_scale[1] + hc_base[hc_mult : 2 * hc_mult])

    # comb: [n, hc_mult, hc_mult]
    comb = m[:, 2 * hc_mult :].view(n, hc_mult, hc_mult)
    comb = comb * hc_scale[2] + hc_base[2 * hc_mult :].view(1, hc_mult, hc_mult)

    # comb = comb.softmax(-1) + eps
    comb = comb.softmax(dim=-1) + eps
    # comb = comb / (comb.sum(-2) + eps)
    col_sum = comb.sum(dim=-2, keepdim=True)  # [n, 1, hc_mult]
    comb = comb / (col_sum + eps)

    for _ in range(sinkhorn_iters - 1):
        # comb = comb / (comb.sum(-1) + eps)
        row_sum = comb.sum(dim=-1, keepdim=True)  # [n, hc_mult, 1]
        comb = comb / (row_sum + eps)
        # comb = comb / (comb.sum(-2) + eps)
        col_sum = comb.sum(dim=-2, keepdim=True)  # [n, 1, hc_mult]
        comb = comb / (col_sum + eps)

    pre = pre.view(b, s, hc_mult)
    post = post.view(b, s, hc_mult)
    comb = comb.view(b, s, hc_mult, hc_mult)
    return pre, post, comb
