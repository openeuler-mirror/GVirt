#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""
Gather + MLA decode (dense path) bit-exact A/B test.

Golden:  mla_v2(..., dense=True)   -- two-op sequence XliteOpGatherSparseKVCache ->
                                        XliteOpMLAV2(dense) launched internally by mla_v2.
Test:    gather_mla_v2(...)        -- the GatherMLAV2 binding is FUSED-ONLY: every batch
                                        reaches the tile-level fused kernel (gather_mla_v2,
                                        tile-pipelined); its geometry/width guards throw at
                                        any batch (the small-batch serial routing lives in
                                        the model call site only).

Both take identical inputs, so any output divergence isolates to the tile-level fusion;
fused coverage now extends to small batches too. The QK/softmax/SV
math is line-for-line identical between both paths, and every query row's softmax is
independent, so outputs must match bit-exactly (zero-tolerance assertion below).
Mirrors tests/kernels/mla.py's dense-path fixture construction so golden and test share the
exact same inputs as the existing mla_v2 dense coverage.

Run:  ASCEND_RT_VISIBLE_DEVICES=15 python tests/kernels/gather_mla_v2.py
"""

import logging
import math
import warnings
from collections.abc import Iterable

import numpy as np
import torch
import torch_npu

from tests.models.weight_utils import matrix_nd2nz
from xlite._C import Runtime, gather_mla_v2, mla_v2
from xlite._C import print as xlite_print

logging.getLogger().setLevel(logging.INFO)

rt = Runtime(0, size=3000)
torch.npu.set_device(0)
torch.npu.config.allow_internal_format = True
weight_nz = True

BLOCK_SIZE = 128
MAX_SOFTMAX_PINGPONG_LEN = 11776
# dense (gather) path supports decode and small prefill; mirrors the model's
# XLITE_SMALL_PREFILL_THRESHOLD gating (csrc/model.cpp).
MAX_DENSE_QUERY_LEN = 6

# model configurations: name, n_heads, rope_head_dim, nope_head_dim, v_head_dim, kv_lora_rank, dtype
# NOTE: kv_lora_rank must be >= rope_head_dim (gather_sparse_kv_cache kernel asserts this
# when both K/PE channels are present; the legacy XliteOpGatherSparseKVCache swaps channels
# to satisfy it, but the fused kernel binds K/PE positionally). The "base" toy config
# (kv_lora=16 < rope=64) is therefore excluded; real models (dsv3, glm5) satisfy the
# constraint. Swapping inside the fused kernel is a stage-2 follow-up if needed.
models = [
    # Head counts follow the perf benches / PR description (glm5=16, ds_v3=8):
    # same two geometries, only the labels' head-count pairing is fixed here.
    ("deepseek_v3", 8, 64, 128, 128, 512, torch.bfloat16),
    ("glm5", 16, 64, 192, 256, 512, torch.bfloat16),
]

# work configurations for the dense path: decode + small prefill + mixed dense/sparse
# rows + pitched caches. (batch, cached_lens, query_lens, [pitched])
work = [
    (1, [0], [1]),  # decode, empty cache
    (1, [100], [1]),  # decode, short cached
    (1, [4096], [1]),  # decode, mid cached
    (1, [16384], [1]),  # decode, long cached (sparse gather)
    (2, [4000] * 2, [1] * 2),  # multi-batch decode
    (5, [8, 13, 65, 11, 5], [1] * 5),  # mixed short cached (dense template rows)
    (3, [2047, 8191, 45841], [1] * 3),  # mixed dense/sparse rows
    (1, [127], [1]),  # dense (dummy indices must not be read)
    (1, [0], [5]),  # small prefill, empty cache
    (1, [8191], [5]),  # small prefill, long cached
    (2, [8191, 127], [3, 3]),  # mixed prefill
    (3, [99, 8191, 45841], [4, 3, 2]),  # mixed prefill + mixed sparse
    (1, [127], [1], True),  # pitched cache
    (2, [4000] * 2, [1] * 2, True),  # pitched multi-batch
    (3, [2047, 100, 8191], [1, 0, 1]),  # zero-query batch (cursor skips, startLoc slot kept)
    # Large-batch decode through the tile-level fused kernel (the binding is
    # fused-only: EVERY case above also reaches the same fused kernel in the
    # test arm, so the A/B covers fusion at all batch sizes).
    (12, [2047] * 12, [1] * 12),  # was the old serial/fused routing boundary
    (16, [4000] * 16, [1] * 16),  # large-batch decode
    (14, [8191, 127] * 7, [3] * 14),  # large batch + small prefill, mixed sparse/dense rows
    (16, [4000] * 16, [1] * 16, True),  # pitched paged caches through the tile kernel
    # fused-route twin of the zero-query case above: a queryLen=0 row inside a
    # batch >= threshold -- the fused shell's Run() must skip it on both halves
    # (nGroupRows = 0) while the startLoc slot stays reserved for addressing.
    (12, [2047] * 11 + [100], [1] * 11 + [0]),
]

topk_values = [128, 1024, 2048]


def max_blocks(query_lens: Iterable[int], cached_lens: Iterable[int], block_size: int) -> int:
    query_lens = list(query_lens)
    cached_lens = list(cached_lens)
    max_sum = max(a + b for a, b in zip(query_lens, cached_lens))
    return (max_sum + block_size - 1) // block_size


def rms_norm_last_dim(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    rms = x.pow(2).mean(dim=-1, keepdim=True).add(eps).sqrt()
    return x / rms


total_fail = 0
total_pass = 0

for name, n_heads, rope_head_dim, nope_head_dim, v_head_dim, kv_lora_rank, test_dtype in models:
    scale = (nope_head_dim + rope_head_dim) ** -0.5
    for work_cfg in work:
        batch, cached_lens_list, query_len_list = work_cfg[:3]
        pitched = len(work_cfg) > 3 and work_cfg[3]
        max_qlen = max(query_len_list)
        if max_qlen > MAX_DENSE_QUERY_LEN:
            continue

        for topk in topk_values:
            topk = min(topk, max(c + q for c, q in zip(cached_lens_list, query_len_list)))
            if topk <= 0:
                continue
            # The GatherMLAV2 binding is FUSED-ONLY: a clamped topk violating the
            # fused op's %16 DMA-alignment precondition (e.g. tiny caches clamping
            # topk to 1) would throw fail-loud at any batch instead of running;
            # drop those cases here -- the bit-exact A/B only covers widths the
            # fused kernel accepts (the clamp cannot exceed MAX_TOPK_NUM).
            if topk % 16 != 0:
                continue

            total_query_len = sum(query_len_list)
            max_num_blocks = max_blocks(query_len_list, cached_lens_list, BLOCK_SIZE)
            max_seq_len = max_num_blocks * BLOCK_SIZE

            with torch.device("npu"):
                qWithQr_standard = torch.randn(
                    total_query_len, n_heads, nope_head_dim + rope_head_dim, dtype=test_dtype
                )
                qWithQr_standard = rms_norm_last_dim(qWithQr_standard)
                k_cache = torch.randn(batch, max_seq_len, kv_lora_rank, dtype=test_dtype).clamp(0.2, 1)
                k_cache = rms_norm_last_dim(k_cache)
                pe_cache = torch.randn(batch, max_seq_len, rope_head_dim, dtype=test_dtype)
                pe_cache = rms_norm_last_dim(pe_cache)
                wkvb = torch.randn(n_heads * (nope_head_dim + v_head_dim), kv_lora_rank, dtype=test_dtype).clamp(0.2, 1)
                wkvb = wkvb.view(n_heads, nope_head_dim + v_head_dim, kv_lora_rank)

            query_lens = torch.tensor(query_len_list, dtype=torch.int32).flatten()
            cached_lens = torch.tensor(cached_lens_list, dtype=torch.int32).flatten()
            query_lens_np = query_len_list
            query_start_loc_np = np.cumsum(query_lens_np) - query_lens_np
            query_start_loc = torch.tensor(query_start_loc_np.tolist(), dtype=torch.int32).flatten()

            block_tables_array = np.zeros((batch, max_num_blocks), dtype=np.int32)
            for i in range(batch):
                block_indices = np.arange(max_num_blocks)
                block_tables_array[i] = i * max_num_blocks + block_indices
            block_tables = torch.tensor(block_tables_array.tolist(), dtype=torch.int32)

            kvcache_block_num = batch * max_num_blocks
            with torch.device("npu"):
                if pitched:
                    k_cache_xlite = torch.zeros(kvcache_block_num * 2, BLOCK_SIZE, kv_lora_rank, dtype=test_dtype)[::2]
                    pe_cache_xlite = torch.zeros(kvcache_block_num * 2, BLOCK_SIZE, rope_head_dim, dtype=test_dtype)[
                        ::2
                    ]
                else:
                    k_cache_xlite = torch.randn(kvcache_block_num, BLOCK_SIZE, kv_lora_rank, dtype=test_dtype)
                    pe_cache_xlite = torch.randn(kvcache_block_num, BLOCK_SIZE, rope_head_dim, dtype=test_dtype)

                wukT_xlite = wkvb[:, :nope_head_dim].reshape(n_heads, nope_head_dim, kv_lora_rank).contiguous()
                wuv_xlite = wkvb[:, -v_head_dim:].transpose(1, 2).contiguous()

                if weight_nz:
                    wukT_xlite = matrix_nd2nz(wukT_xlite.reshape(n_heads * nope_head_dim, kv_lora_rank))
                    wuv_xlite = matrix_nd2nz(wuv_xlite.reshape(n_heads * kv_lora_rank, v_head_dim))

                q_absorb_xlite = torch.empty(total_query_len, n_heads, kv_lora_rank, dtype=test_dtype)
                qr_xlite = torch.empty(total_query_len, n_heads, rope_head_dim, dtype=test_dtype)

            # build q_absorb / qr split (shared by golden and fused)
            offset = 0
            for i in range(batch):
                qlen = query_len_list[i]
                qWithQr_chunk = qWithQr_standard[offset : offset + qlen]
                offset += qlen
                q_nope, q_rope = qWithQr_chunk.split([nope_head_dim, rope_head_dim], dim=-1)
                q_absorb = torch.einsum("thd,hdc->thc", q_nope, wkvb[:, :nope_head_dim])
                q_absorb_xlite[offset - qlen : offset] = q_absorb
                qr_xlite[offset - qlen : offset] = q_rope

            # write per-sample KV into block cache
            for i in range(batch):
                start = int(query_start_loc[i].item())
                qlen = int(query_lens[i].item())
                clen = int(cached_lens[i].item())
                current_k = k_cache[i : i + 1, : qlen + clen]
                current_pe = pe_cache[i : i + 1, : qlen + clen]
                sample_cache_start = i * max_num_blocks
                total_len = clen + qlen
                num_blocks_needed = (total_len + BLOCK_SIZE - 1) // BLOCK_SIZE
                for block_idx in range(num_blocks_needed):
                    seq_start = block_idx * BLOCK_SIZE
                    seq_end = min((block_idx + 1) * BLOCK_SIZE, total_len)
                    current_seq_len = seq_end - seq_start
                    cache_block_idx = sample_cache_start + block_idx
                    if cache_block_idx >= (i + 1) * max_num_blocks:
                        warnings.warn(f"第{i}个样本的缓存块容量不足", stacklevel=2)
                        break
                    k_cache_xlite[cache_block_idx, :current_seq_len] = current_k[:, seq_start:seq_end]
                    pe_cache_xlite[cache_block_idx, :current_seq_len] = current_pe[:, seq_start:seq_end]

            # generate topk_indices per query position (causal: valid_len = clen + q_idx + 1)
            topk_indices_list = []
            for i in range(batch):
                qlen = query_len_list[i]
                clen = cached_lens_list[i]
                for q_idx in range(qlen):
                    valid_len = clen + q_idx + 1
                    perm = torch.randperm(valid_len, device="npu")
                    if valid_len < topk:
                        pad = perm.new_full((topk - valid_len,), valid_len)
                        perm = torch.cat([perm, pad])
                    else:
                        perm = perm[:topk]
                    topk_indices_list.append(perm)
            topk_indices_tensor = torch.stack(topk_indices_list)
            topk_indices_tensor, _ = torch.sort(topk_indices_tensor, dim=-1)
            topk_indices_tensor = topk_indices_tensor.to(dtype=torch.int32)

            qWithQr_xlite = qWithQr_standard.contiguous()
            qr_xlite = qr_xlite.contiguous()
            query_start_loc = query_start_loc.npu()
            query_lens = query_lens.npu()
            cached_lens = cached_lens.npu()
            block_tables = block_tables.npu()

            # ----- golden: mla_v2(dense=True) -----
            output_golden = torch.zeros(total_query_len, n_heads, v_head_dim, device="npu", dtype=test_dtype)
            torch.npu.synchronize()
            mla_v2(
                rt,
                qWithQr_xlite,
                qr_xlite,
                k_cache_xlite,
                pe_cache_xlite,
                wukT_xlite,
                wuv_xlite,
                output_golden,
                query_start_loc,
                query_lens,
                cached_lens,
                block_tables,
                n_heads,
                rope_head_dim,
                nope_head_dim,
                v_head_dim,
                kv_lora_rank,
                BLOCK_SIZE,
                batch,
                scale,
                topk_indices_tensor,
                top_k=topk,
                nz=weight_nz,
                enable_flash_attention=False,
                tile_size_of_cached_kv=8192,
                dense=True,
            )

            # ----- test: gather_mla_v2 (FUSED-ONLY binding: no batch routing) -----
            output_fused = torch.zeros(total_query_len, n_heads, v_head_dim, device="npu", dtype=test_dtype)
            torch.npu.synchronize()
            gather_mla_v2(
                rt,
                qWithQr_xlite,
                qr_xlite,
                k_cache_xlite,
                pe_cache_xlite,
                wukT_xlite,
                wuv_xlite,
                output_fused,
                query_start_loc,
                query_lens,
                cached_lens,
                block_tables,
                topk_indices_tensor,
                n_heads,
                rope_head_dim,
                nope_head_dim,
                v_head_dim,
                kv_lora_rank,
                BLOCK_SIZE,
                batch,
                scale,
                topk,
                weight_nz,
            )

            torch.npu.synchronize()
            try:
                # Zero tolerance: the two paths run the same deterministic
                # kernels on the same inputs (per-row QK/softmax/SV), so any
                # mismatch is a real fusion bug, not precision noise.
                torch.testing.assert_close(output_fused, output_golden, atol=0.0, rtol=0.0)
                total_pass += 1
                logging.info(
                    "PASS gather_mla_v2 %s (%d heads, kv_lora=%d) work (batch=%d, "
                    "cached=%s, query=%s, pitched=%s) topk=%d",
                    name,
                    n_heads,
                    kv_lora_rank,
                    batch,
                    cached_lens_list,
                    query_len_list,
                    pitched,
                    topk,
                )
            except AssertionError as e:
                total_fail += 1
                logging.error(
                    "FAIL gather_mla_v2 %s work (batch=%d, cached=%s, query=%s, pitched=%s) topk=%d: %s",
                    name,
                    batch,
                    cached_lens_list,
                    query_len_list,
                    pitched,
                    topk,
                    e,
                )
                logging.error(f"golden:\n{output_golden}")
                logging.error(f"fused:\n{output_fused}")

logging.info("==== gather_mla_v2 dense fusion A/B: %d passed, %d failed ====", total_pass, total_fail)

# ---------------------------------------------------------------------------
# Determinism poison check (folded in from gather_mla_v2_memset_repro.py).
#
# Pool-reuse sequence A -> P(poison) -> A: the poison run has LARGER calcLen
# than the victim (saturating topk), so it writes exactly the workspace lanes
# the victim leaves unwritten, with x100-magnitude values. Outputs of the two
# victim runs must stay bit-exact: the dense-path zero-fills are defensive
# (read ⊆ write under compressRatio=1; the AIV softmax's outN = ROUND_UP(calcLen,
# 4*svk0) writeback zeroes the SV overread tail), so nothing the poison writes
# may leak into the victim's output. Catches regressions where a future change
# reopens a stale-lane window (write-coverage break, outN padding removal).
# Victims cover BOTH routes: the batch=1 entries victimize the serial dense /
# flash paths; the batch=16 entry (>= XLITE_GATHER_MLA_FUSED_BATCH_THRESHOLD,
# via="fused") victimizes the fused kernel itself, whose tile-ring workspace
# (3*TILE_K*aicNum rows, reused across tile batches and launches) has a
# different reuse window than the serial [m, topk, dim] workspace -- clean-
# workspace A/B does not lock it (mutation-tested: A/B only reddens when the
# two arms' stale content diverges by source), so the fused path needs its own
# A -> P -> A victim. Its topk must be 16-aligned and <= 2048 (the fused op's
# host-side throws).
# Mutation-tested coverage boundary (2026-11-25): removing the mla_v2 softmax's
# outN 4*svk0 padding reddens the fused victim (max_abs 608); shrinking the
# gather write bound by 1 does NOT redden it -- the fused reader substitutes
# the zero buffer for unwritten candidates (deterministic), and that mutation
# is caught by the fused A/B arms instead (10 red). The fused victim locks the
# qk/tail stale windows; write-bound math regressions stay A/B's territory.
# ---------------------------------------------------------------------------

POISON_MAG = 100.0
POISON_CONFIGS = [  # (batch, cached_victim, qlen, topk, cached_poison, poison_via)
    (1, 5, 8, 72, 205, "dense"),
    (1, 5, 8, 72, 4096, "flash"),
    (16, 5, 6, 128, 205, "fused"),
]


def poison_case(batch, cached, q_len, topk, mag):
    total_q = batch * q_len
    total_len = cached + q_len
    max_num_blocks = (total_len + BLOCK_SIZE - 1) // BLOCK_SIZE
    with torch.device("npu"):
        q = torch.randn(total_q, n_heads, nope_head_dim + rope_head_dim, dtype=torch.bfloat16)
        qr = q[:, :, nope_head_dim:].contiguous()
        wkvb = torch.randn(n_heads * (nope_head_dim + v_head_dim), kv_lora_rank, dtype=torch.bfloat16).clamp(0.2, 1)
        wkvb = wkvb.view(n_heads, nope_head_dim + v_head_dim, kv_lora_rank)
        k = torch.randn(batch * max_num_blocks, BLOCK_SIZE, kv_lora_rank, dtype=torch.bfloat16).clamp(0.2, 1) * mag
        pe = torch.randn(batch * max_num_blocks, BLOCK_SIZE, rope_head_dim, dtype=torch.bfloat16) * mag
        wukT = wkvb[:, :nope_head_dim].reshape(n_heads, nope_head_dim, kv_lora_rank).contiguous()
        wuv = wkvb[:, -v_head_dim:].transpose(1, 2).contiguous()

    ql = torch.full((batch,), q_len, dtype=torch.int32).npu()
    cl = torch.full((batch,), cached, dtype=torch.int32).npu()
    qsl = (torch.arange(batch, dtype=torch.int32) * q_len).npu()
    bt = torch.zeros(batch, max_num_blocks, dtype=torch.int32)
    for i in range(batch):
        bt[i] = torch.arange(i * max_num_blocks, (i + 1) * max_num_blocks)
    bt = bt.npu()
    rows = []
    for _ in range(batch):
        for _q in range(q_len):
            pool = torch.randperm(total_len)
            if total_len < topk:
                perm = torch.cat([pool[:total_len], pool.new_full((topk - total_len,), total_len - 1)])
            else:
                perm = pool[:topk]
            rows.append(torch.sort(perm)[0])
    ti = torch.stack(rows).to(torch.int32).npu()
    out = torch.zeros(total_q, n_heads, v_head_dim, device="npu", dtype=torch.bfloat16)
    torch.npu.synchronize()
    return dict(
        q=q,
        qr=qr,
        k=k,
        pe=pe,
        wukT=wukT,
        wuv=wuv,
        out=out,
        qsl=qsl,
        ql=ql,
        cl=cl,
        bt=bt,
        ti=ti,
        batch=batch,
        topk=topk,
        total_q=total_q,
    )


def poison_run(via, c):
    if via == "fused":
        # The victim AND the poison run both traverse the fused kernel (the
        # binding is fused-only: any batch reaches the tile kernel): the
        # poison's larger calcLen saturates topk and writes
        # the tile-ring/qk lanes the victim leaves unwritten, with x100 values.
        gather_mla_v2(
            rt,
            c["q"],
            c["qr"],
            c["k"],
            c["pe"],
            c["wukT"],
            c["wuv"],
            c["out"],
            c["qsl"],
            c["ql"],
            c["cl"],
            c["bt"],
            c["ti"],
            n_heads,
            rope_head_dim,
            nope_head_dim,
            v_head_dim,
            kv_lora_rank,
            BLOCK_SIZE,
            c["batch"],
            scale,
            c["topk"],
            False,
        )
    elif via == "dense":
        mla_v2(
            rt,
            c["q"],
            c["qr"],
            c["k"],
            c["pe"],
            c["wukT"],
            c["wuv"],
            c["out"],
            c["qsl"],
            c["ql"],
            c["cl"],
            c["bt"],
            n_heads,
            rope_head_dim,
            nope_head_dim,
            v_head_dim,
            kv_lora_rank,
            BLOCK_SIZE,
            c["batch"],
            scale,
            c["ti"],
            top_k=c["topk"],
            nz=False,
            enable_flash_attention=False,
            tile_size_of_cached_kv=8192,
            dense=True,
        )
    else:
        empty = torch.zeros(0, dtype=torch.int32).npu()
        mla_v2(
            rt,
            c["q"],
            c["qr"],
            c["k"],
            c["pe"],
            c["wukT"],
            c["wuv"],
            c["out"],
            c["qsl"],
            c["ql"],
            c["cl"],
            c["bt"],
            n_heads,
            rope_head_dim,
            nope_head_dim,
            v_head_dim,
            kv_lora_rank,
            BLOCK_SIZE,
            c["batch"],
            scale,
            empty,
            top_k=0,
            nz=False,
            enable_flash_attention=True,
            tile_size_of_cached_kv=c["topk"],
            dense=False,
        )
    torch.npu.synchronize()


for batch, cached_victim, q_len, topk, cached_poison, via in POISON_CONFIGS:
    victim = poison_case(batch, cached_victim, q_len, topk, mag=1.0)
    poison = poison_case(batch, cached_poison, q_len, topk, mag=POISON_MAG)
    # The victim runs its OWN route (fused configs victimize the fused kernel;
    # dense/flash configs victimize the serial dense path), so A and A' bracket
    # the poison on the exact workspace reuse window under lock.
    victim_via = "fused" if via == "fused" else "dense"
    poison_run(victim_via, victim)
    out_a = victim["out"].clone()
    poison_run(via, poison)
    poison_run(victim_via, victim)
    dmax = (victim["out"] - out_a).abs().max().item()
    if dmax > 0:
        total_fail += 1
        logging.error(
            "FAIL poison determinism b=%d cached=%d q=%d topk=%d poison=%d/%s: A'-A max_abs=%g (stale-lane leak)",
            batch,
            cached_victim,
            q_len,
            topk,
            cached_poison,
            via,
            dmax,
        )
    else:
        total_pass += 1
        logging.info(
            "PASS poison determinism b=%d cached=%d q=%d topk=%d poison=%d/%s",
            batch,
            cached_victim,
            q_len,
            topk,
            cached_poison,
            via,
        )

logging.info("==== gather_mla_v2 total (A/B + poison): %d passed, %d failed ====", total_pass, total_fail)
if total_fail > 0:
    raise SystemExit(1)
