#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without any warranties of any kind.
# ===============================================================================
"""fusion quant+matmul+dequant 三段融合 vs 现有两条路径的 perf 被测脚本.

设计为被 tests/performance/perf_xlite_ops.py 包裹运行(逐调用 wall + device 计时):
    cd <非 xlite 仓库根的目录>
    python <xlite>/tests/performance/perf_xlite_ops.py \
        <xlite>/tests/performance/perf_quant_matmul_dequant_fusion.py

对照对象(全部从同一 BF16 x 出发, 与 model.cpp ForwardDense 的分派路径对应):
  串行3: quant_dynamic + matmul_dequant + dequant (XLITE_FUSED_DENSE_W8A8 关闭)
  quant+融合2: quant_dynamic + fusion_operator_matmul_dequant_pipeline (开关开启的现有路径)
  融合3: fused_quant_matmul_dequant (新算子, 三段全融合)

测试矩阵(动态量化为主——GLM dense/shared-expert 均为动态 W8A8):
  A. GLM-5.1 TP16 per-rank 真实动态 dense size (calls_per_forward 为每 forward 调用数);
  B. m 扫描覆盖 launch-bound 段(128~512)与 prefill 段(1024~4096).

每个 (size, m) 配置: 构造一次张量, warmup 1 轮 + REPS 轮, 每轮固定顺序交错调用
5 个算子; warmup 轮做设备侧正确性校验(串行3 vs 融合3, allclose). ffts flag 积压
安全边界: C2V per-tile flag 与现有融合算子一致, 同式判定 ffts 积压阈值.
"""

import os
import time

import torch
import torch_npu

from tests.models.weight_utils import matrix_nd2nz
from xlite._C import (
    Runtime,
    bench_empty,
    dequant,
    fused_quant_matmul_dequant,
    fusion_operator_matmul_dequant_pipeline,
    matmul_dequant,
    quant,
    quant_dynamic,
)

# allow weight_nz
torch.npu.set_option({"ALLOW_INTERNAL_FORMAT": True})

dev_id = 0
rt = Runtime(dev_id, size=500)
torch.npu.set_device(dev_id)

WARMUP_ROUNDS = 1
REPS = 10
OP_ORDER = [
    "quant_dynamic",
    "matmul_dequant",
    "dequant",
    "fusion_operator_matmul_dequant_pipeline",
    "fused_quant_matmul_dequant",
]

# m sweep covers decode (128) / prefill chunks (1024, 4096); shrink m when HBM is tight
M_VALUES = [128, 1024, 4096]

# ---- A. GLM-5.1 TP16 per-rank real sizes ----
# (label, n, k, is_dyn, has_bias, calls_per_forward); attn = static W8A8
# (quant_bias, no out_scale), dense/shared-expert = dynamic W8A8.
MODEL_SIZES = [
    ("mla_qkv_a", 2624, 6144, False, True, 78),
    ("mla_q_b", 1024, 2048, False, True, 78),
    ("o_proj", 6144, 1024, False, True, 78),
    ("indexer_wq_b", 256, 2048, False, True, 78),
    ("se_gate_up", 256, 6144, True, False, 75),
    ("se_down", 6144, 128, True, False, 75),
    ("dense_gate_up", 1536, 6144, True, False, 3),
    ("dense_down", 6144, 768, True, False, 3),
]
CONFIGS = MODEL_SIZES


def _is_soc_3510():
    """A5/Ascend950 gate, mirroring XRuntime's runtime-resolved hwCap
    column (tests/models/weight_utils.py's npu_soc_name probes the same way);
    the compile-time XLITE_SOC_3510 CMake gate is gone."""
    try:
        return torch_npu.npu.get_device_name(0).startswith("Ascend950")
    except Exception:
        return False


SOC_3510 = _is_soc_3510()


def _probe_aic_num(default=25):
    """Match csrc's aclGetDeviceCapability value for THIS device: bench_empty
    with block_num=0 returns the full-core AIC block count. Falls back to the
    historical 910B-local constant if the probe cannot run."""
    try:
        n = int(bench_empty(rt, "aic"))
        return n if n > 0 else default
    except Exception:
        return default


AIC_NUM = _probe_aic_num()


def pick_matmul_tiling(m, n, k):
    """Mirror of auto_tuner.cpp PickMatmulTiling's int8 main path; keep in
    sync with the C++.

    The arch column mirrors XRuntime's runtime-resolved hwCap: the
    base n0 is the L0C-full fractal column count at m0=128 (C220 128KB ->
    256; C310 256KB -> 512), and the small-data tier runs from that base
    with the device's own AIC count.

    Models only the no-bias/deq shapes: with bias/deq the C++ clamps the
    rebalance-384 tier back to 256 (2201) / 512 (3510), which this replica
    does not mirror (3510's 512 base already sits at the clamp so the two
    agree there; 2201's bias/deq tier combos diverge -- a pre-existing gap)."""
    m0 = min((m + 31) // 32 * 32, 128)
    n0 = 512 if SOC_3510 else 256
    k0 = 128
    m_loop = -(-m // m0)
    n_loop = -(-n // n0)
    total = m_loop * n_loop
    last = total % AIC_NUM
    if total < 3 * AIC_NUM and last != 0 and last < AIC_NUM // 2:
        if n <= 32 * AIC_NUM:
            m0 = min(m0, 64)
            n0 = 64
        elif n <= 64 * AIC_NUM:
            n0 = 64
        elif n <= 128 * AIC_NUM:
            n0 = 128
        elif n <= 256 * AIC_NUM:
            n0 = 256
        else:
            m0 = min(m0, 64)
            n0 = 384
    # single-Mmad K depth follows the final n0 tier (hoisted out of the
    # 384 candidate in the C++): 1024/8 up to 256 columns, 512/8 beyond
    if n0 > 256:
        k0 = 64
    # recompute from the final tiling: the C++ derives launchAicNum from the
    # post-tier grid, not the initial base grid
    m_loop = -(-m // m0)
    n_loop = -(-n // n0)
    launch = max(min(m_loop * n_loop, AIC_NUM), 1)
    return m0, n0, k0, launch


def fused_safe(m, n, k):
    """ffts flag 积压安全边界(同 perf_matmul_dequant_fusion.py, 阈值 128 本机校准).
    新算子每 AIC tile 数 = ceil((mLoop-b)/N)*nLoop (midx-first), 与 grid-stride 的
    tiles/N 同阶, 同式判定."""
    m0, n0, k0, launch = pick_matmul_tiling(m, n, k)
    m_loop = -(-m // m0)
    n_loop = -(-n // n0)
    k_loop = -(-k // k0)
    tiles = -(-(m_loop * n_loop) // launch)
    return not (k_loop < 8 and tiles * (8 - k_loop) >= 128)


def run_config(label, m, n, k, is_dyn, has_bias):
    x = torch.randn(m, k, dtype=torch.bfloat16, device=f"npu:{dev_id}") * 2.0
    weight_ref = torch.randint(-8, 8, (n, k), dtype=torch.int8, device=f"npu:{dev_id}")
    # matches deployment: transpose=True + NZ layout
    y_in = matrix_nd2nz(weight_ref.t().contiguous())

    if has_bias:
        bias = torch.randint(-64, 64, (n,), dtype=torch.int32, device=f"npu:{dev_id}")
    else:
        bias = torch.empty(0, dtype=torch.int32, device=f"npu:{dev_id}")
    # fp32 converted from bf16 is losslessly consumable by fixpipe
    deq_scale = torch.rand(n, dtype=torch.float32, device=f"npu:{dev_id}") * 0.015 + 0.001
    deq_scale = deq_scale.to(torch.bfloat16).to(torch.float32)
    # fixpipe layout: the low 32 bits of each uint64 slot hold fp32
    scale = torch.zeros(n * 2, dtype=torch.float32, device=f"npu:{dev_id}")
    scale[0::2] = deq_scale
    num = torch.empty(0, dtype=torch.int32, device=f"npu:{dev_id}")

    # static W8A8 (attn): per-channel scale/offset; dynamic: per-token out_scale
    if is_dyn:
        srec = torch.empty(0, dtype=torch.bfloat16, device=f"npu:{dev_id}")
        soff = torch.empty(0, dtype=torch.bfloat16, device=f"npu:{dev_id}")
        out_scale = torch.rand(m, dtype=torch.float32, device=f"npu:{dev_id}") * 0.25 + 0.75
    else:
        srec = torch.rand(k, dtype=torch.bfloat16, device=f"npu:{dev_id}") * 0.05 + 0.01
        soff = torch.randn(k, dtype=torch.bfloat16, device=f"npu:{dev_id}") * 0.5
        out_scale = torch.empty(0, dtype=torch.float32, device=f"npu:{dev_id}")

    xq = torch.empty(m, k, dtype=torch.int8, device=f"npu:{dev_id}")
    serial_tmp = torch.empty(m, n, dtype=torch.float16, device=f"npu:{dev_id}")
    standard = torch.empty(m, n, dtype=torch.bfloat16, device=f"npu:{dev_id}")
    fused2_out = torch.empty(m, n, dtype=torch.bfloat16, device=f"npu:{dev_id}")
    fused3_out = torch.empty(m, n, dtype=torch.bfloat16, device=f"npu:{dev_id}")
    x_quant = torch.empty(m, k, dtype=torch.int8, device=f"npu:{dev_id}")
    out_scale_ws = torch.empty(m, dtype=torch.float32, device=f"npu:{dev_id}")

    safe = True  # force run all configs to test functionality

    # optional args of the new 3-segment fusion are passed only when used (None defaults)
    fused3_opt = {}
    if is_dyn:
        fused3_opt["out_scale"] = out_scale_ws
    else:
        fused3_opt["quant_scale_rec"] = srec
        fused3_opt["quant_offset"] = soff
    if has_bias:
        fused3_opt["bias"] = bias

    torch.npu.synchronize()
    try:
        for rep in range(WARMUP_ROUNDS + REPS):
            # serial-3 baseline: quant(_dynamic) -> matmul_dequant -> dequant
            if is_dyn:
                quant_dynamic(rt, x, out_scale, xq)
            else:
                quant(rt, x, srec, soff, xq)
            time.sleep(0.001)
            matmul_dequant(rt, xq, y_in, bias, scale, serial_tmp, weight_nz=True, transpose=True)
            time.sleep(0.001)
            dequant(rt, serial_tmp, out_scale, standard, is_dyn)
            time.sleep(0.001)
            if safe:
                # quant + existing 2-segment fusion (current production path with XLITE_FUSED_DENSE_W8A8 on)
                if is_dyn:
                    quant_dynamic(rt, x, out_scale, xq)
                else:
                    quant(rt, x, srec, soff, xq)
                time.sleep(0.001)
                fusion_operator_matmul_dequant_pipeline(
                    rt, xq, y_in, fused2_out, bias, scale, weight_nz=True, transpose=True, out_scale=out_scale, num=num
                )
                time.sleep(0.001)
                # new 3-segment fusion (optional args omitted when unused)
                fused_quant_matmul_dequant(
                    rt,
                    x,
                    weight=y_in,
                    out=fused3_out,
                    deq_scale=scale,
                    x_quant=x_quant,
                    dyn_quant=is_dyn,
                    weight_nz=True,
                    transpose=True,
                    **fused3_opt,
                )
                time.sleep(0.001)
            if rep == 0 and safe:
                ok = torch.allclose(standard, fused3_out, atol=1e-2, rtol=1e-2)
                if not ok:
                    diff = (standard.float() - fused3_out.float()).abs().max().item()
                    print(f"[WARN] {label} m={m} n={n} k={k} mismatch max_diff={diff:.4f}")
    finally:
        del x, weight_ref, y_in, bias, scale, num, xq, srec, soff
        del out_scale, serial_tmp, standard, fused2_out, fused3_out, x_quant, out_scale_ws


for label, n, k, is_dyn, has_bias, _ in CONFIGS:
    for m in M_VALUES:
        try:
            safe = True  # force run all configs to test functionality
            if not safe:
                print(f"[skip-fused] {label} m={m} n={n} k={k} (ffts flag 积压安全边界)")
            run_config(label, m, n, k, is_dyn, has_bias)
        except torch.OutOfMemoryError:
            print(f"[skip-oom] {label} m={m} n={n} k={k}")

print("perf matrix done")
