#!/usr/bin/env python3
"""Automated xlite x vllm-ascend feature-interaction verification.

Per case (feature x xlite mode): launch the vllm server, poll for readiness, fire requests
directly, check output quality, stop the server, and append the result to the Markdown + CSV
tables. Each case gets its own port + log, is stopped right after use, and explicitly waits
for NPU HBM to be released.

Usage:
  python3 feat_verify.py --feature baseline --xlite-mode xlite_decode_only --port 8055
"""

import argparse
import collections
import concurrent.futures
import contextlib
import csv
import json
import os
import random
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass, field, replace

HERE = os.path.dirname(os.path.abspath(__file__))
LOG_ROOT = os.path.join(HERE, "feat_verify_logs")  # one subdir per case
RESULT_MD = os.path.join(LOG_ROOT, "feat_verify.md")
RESULT_CSV = os.path.join(LOG_ROOT, "feat_verify_results.csv")

MODEL_DEFAULT = "/mnt/nvme0n1/models/GLM-5.2-w8a8"
SERVED_NAME = "qwen"

# A question with a fairly deterministic answer, so a human can judge relevance.
TEST_PROMPT = "请用中文简要介绍一下如何保持良好的睡眠质量, 列出三点建议。"


@dataclass
class FeatureSpec:
    """Config for one case (feature): launch arg/env overrides + note."""

    name: str  # value of --feature
    label: str  # display name in the result table
    extra_config: dict = field(default_factory=dict)  # merged into additional_config
    extra_cli: list = field(default_factory=list)  # extra CLI flags
    extra_env: dict = field(default_factory=dict)  # extra env vars
    prefix_caching: str = "off"  # "on"=--enable-prefix-caching, "off"=--no-enable-prefix-caching
    disable_chunked_prefill: bool = False  # True=--no-enable-chunked-prefill
    tp_override: int = 0  # 0 = use the CLI --tp
    model_override: str = ""  # "" = use the CLI --model
    max_model_len_override: int = 0  # 0 = use the CLI value
    max_model_len_full_override: int = 0  # full_mode only; 0 = no override
    max_num_batched_tokens_override: int = 0  # 0 = CLI value; shrinks the xlite pool in full_mode
    gpu_memory_utilization_override: float = 0  # 0 = default 0.93
    cudagraph_mode_override: str = ""  # "" = default FULL_DECODE_ONLY
    disable_expert_parallel: bool = False  # True = omit --enable-expert-parallel
    disable_quantization: bool = False  # True = omit --quantization ascend
    multimodal: bool = False  # True = test with image scenarios
    needs_multi_instance: bool = False  # needs multi-instance/multi-node; this script can't launch it
    note: str = ""  # note (goes into the result table)
    skip_reason: str = ""  # non-empty skips the live run (reason)
    scenario_input_override: dict = field(default_factory=dict)  # {scenario: input word count}
    # --- PD disaggregation / multi-instance ---
    instances: list = field(default_factory=list)  # non-empty -> multi-instance branch; list[InstanceSpec]
    proxy_port: int = 0  # >0 -> start load_balance_proxy; requests go to this port
    proxy_script: str = ""
    needs_kv_transfer: bool = False  # True -> build_launch_cmd adds --kv-transfer-config
    kv_pool: str = ""  # non-empty ("mooncake") -> run_case starts the external KV pool (AscendStoreConnector)


@dataclass
class InstanceSpec:
    """One vllm serve instance of PD disaggregation (producer/consumer)."""

    role: str  # "kv_producer" / "kv_consumer"
    cards: str  # ASCEND_RT_VISIBLE_DEVICES, e.g. "0,1,2,3,4,5,6,7"
    port: int  # HTTP --port
    kv_port: str  # mooncake kv_port (TP=N occupies kv_port..kv_port+N-1)
    engine_id: str  # "0" producer / "1" consumer


FEATURES = {
    # --- baseline / scheduling / caching ---
    "baseline": FeatureSpec(
        "baseline",
        "基线(最小默认)",
        note="最小默认: 仅 xlite_graph_config(模式相关)",
    ),
    "apc": FeatureSpec(
        "apc",
        "Automatic Prefix Caching",
        prefix_caching="on",
        note="脚本默认关闭 APC, 本用例显式开启, 验证与 xlite block 管理交互",
    ),
    "async_scheduling": FeatureSpec(
        "async_scheduling",
        "Async Scheduling",
        # vLLM enables async_scheduling by default for generative models, so the explicit flag adds
        # nothing; testing the --no-async-scheduling path is the only independent coverage.
        extra_cli=["--no-async-scheduling"],
        note="vLLM 默认开 async_scheduling; 本用例 --no-async-scheduling 关闭, 测非异步调度与 xlite 交互"
        "(该特性交互测试测试的是关闭的场景)",
    ),
    "chunked_prefill_off": FeatureSpec(
        "chunked_prefill_off",
        "Chunked Prefill(关闭)",
        # enable_chunked_prefill defaults to True, so test the off path. Without chunking a long input
        # must fit a single prefill (<= max_num_batched_tokens), and SchedulerConfig requires
        # max_num_batched_tokens >= max_model_len, so max_model_len drops to 8192 and inputs shrink to fit.
        disable_chunked_prefill=True,
        max_model_len_override=8192,
        scenario_input_override={"long_single": 4096},
        note="enable_chunked_prefill vLLM 默认 True; 本用例 --no-enable-chunked-prefill 关闭, "
        "测非分块 prefill 与 xlite 交互(该特性交互测试测试的是关闭的场景); "
        "关闭后长输入须整段进单次 prefill, long_single 由 16548 降至 4096 适配非分块路径",
    ),
    "short_request_first": FeatureSpec(
        "short_request_first",
        "Short Request First",
        # Short-request-first: prefill prioritizes requests with num_prompt_tokens <= threshold to
        # cut head-of-line blocking; nested under scheduler_config, no recompute_scheduler_enable.
        extra_config={
            "scheduler_config": {
                "short_request_first_config": {"enabled": True, "threshold": 256, "long_max_wait_ms": 2000}
            }
        },
        note="scheduler_config.short_request_first_config: enabled+threshold=256+long_max_wait_ms=2000; "
        "prefill 阶段短请求优先, 验证与 xlite prefill 交互",
    ),
    "balance_scheduling": FeatureSpec(
        "balance_scheduling",
        "Balance Scheduling",
        # enable_balance_scheduling defaults to False, so enabling it is the independent test.
        # Top-level additional_config suffices (ascend_config checks scheduler_config first).
        extra_config={"enable_balance_scheduling": True},
        note="enable_balance_scheduling=True; 代码默认 False, baseline 不开, 本用例显式开启 "
        "测负载均衡调度与 xlite 交互",
    ),
    "kv_cache_pool": FeatureSpec(
        "kv_cache_pool",
        "KV Cache Pool",
        # AscendStoreConnector (kv_both, single instance: prefill stores, decode reads) + mooncake
        # backend via MOONCAKE_CONFIG_PATH/MOONCAKE_MASTER. use_layerwise=False avoids forcing
        # PIECEWISE (full_mode FULL_DECODE_ONLY unaffected); the JSON stays static, ports from mooncake.json.
        kv_pool="mooncake",
        extra_cli=[
            "--kv-transfer-config",
            json.dumps(
                {
                    "kv_connector": "AscendStoreConnector",
                    "kv_role": "kv_both",
                    "kv_connector_extra_config": {
                        "register_buffer": True,
                        "use_layerwise": False,
                        "mooncake_rpc_port": "0",
                    },
                }
            ),
        ],
        note="AscendStoreConnector(kv_both, PD-Mixed 单实例) + mooncake backend; "
        "脚本自动起 mooncake_master 作外部 KV 池服务(MOONCAKE_CONFIG_PATH/MOONCAKE_MASTER env 透传 vllm); "
        "use_layerwise=False(不强制 PIECEWISE); 对标 vllm-ascend test_qwen3_30b_acc.py 单实例 kv_both 路径; "
        "GLM-5.2-w8a8 TP=16 单机装得下(721GB/16≈45GB<61GB)无需换模型; "
        "当前有效名: AscendStoreConnector(池化) + MooncakeConnectorV1(P2P, MultiConnector 内)",
    ),
    "kv_cache_cpu_offload": FeatureSpec(
        "kv_cache_cpu_offload",
        "KV Cache CPU Offload",
        # OffloadingConnector + NPUOffloadingSpec: inactive KV blocks offload to CPU asynchronously;
        # kv_both runs single-instance. Keep the default 0.93 utilization: at 0.5 even the 47 GiB
        # weights don't fit (0.5*61.27=30.6 GiB). Skipped: vllm's kv_offload import break (skip_reason).
        skip_reason="vllm-ascend/vllm 版本兼容: vllm_ascend/kv_offload/npu.py:7 import "
        "'from vllm.v1.kv_offload.abstract import ...' 但 vllm 上游已重构该模块(abstract→base, "
        "mediums/spec/worker 移除), worker 报 No module named 'vllm.v1.kv_offload.abstract'; "
        "需 vllm-ascend 适配上游新结构后重测(非 KV cache 配置问题, @0.93 KV 已转正成功)",
        extra_cli=[
            "--kv-transfer-config",
            json.dumps(
                {
                    "kv_connector": "OffloadingConnector",
                    "kv_role": "kv_both",
                    "kv_connector_extra_config": {
                        "num_cpu_blocks": 1000,
                        "block_size": 128,
                        "spec_name": "NPUOffloadingSpec",
                        "spec_module_path": "vllm_ascend.kv_offload.npu",
                    },
                }
            ),
        ],
        note="OffloadingConnector + NPUOffloadingSpec; kv_role=kv_both 单实例无外部服务",
    ),
    # --- graph modes ---
    "piecewise": FeatureSpec(
        "piecewise",
        "ACLGraph Piecewise",
        cudagraph_mode_override="PIECEWISE",
        note="cudagraph_mode=PIECEWISE(合法值); effective mode 可能由 platform/backend 按注意力后端兼容性调整, "
        "以启动日志 effective cudagraph_mode 为准验证",
    ),
    # --- parallelism ---
    "dp": FeatureSpec(
        "dp",
        "Data Parallel(单机2×8)",
        extra_cli=["--data-parallel-size", "2"],
        tp_override=8,
        max_model_len_override=28672,
        max_model_len_full_override=16384,
        scenario_input_override={"long_single": 14016},
        extra_env={"XLITE_DEVS_PER_NODE": "16"},
        note="单机16卡拆 DP=2×TP=8, set XLITE_DEVS_PER_NODE=16; "
        "在线 CLI DP 路径 vLLM 自动分配 master port, 无需 VLLM_DP_MASTER_IP/PORT"
        "(仅 large_scale_ep 分布式 DP server/offline SPMD 才需); "
        "full_mode max_model_len=16384, 默认 long_single input=16548 > 16384 → HTTP 400 input-too-long; "
        "long_single 降至 14016(+2048out+chat template≈256=16320<=16384)",
    ),
    "context_parallel": FeatureSpec(
        "context_parallel",
        "Context Parallel",
        extra_cli=["--prefill-context-parallel-size", "1", "--decode-context-parallel-size", "8"],
        tp_override=8,
        extra_config={"enable_dsa_cp": True, "enable_flashcomm1": True},
        note="GLM-5.2(SFA) 要求 decode_context_parallel_size==tensor_parallel_size, prefill CP 不支持(必须为1); "
        "DCP=8==TP=8; enable_dsa_cp 依赖 FlashComm1, 需同时开; "
        "full_mode 下被 xlite 接管 prefill 覆盖, 主要 decode-only 生效",
    ),
    "dsacp": FeatureSpec(
        "dsacp",
        "DSA Context Parallel",
        extra_cli=["--prefill-context-parallel-size", "1", "--decode-context-parallel-size", "1"],
        extra_config={"enable_dsa_cp": True, "enable_flashcomm1": True},
        note="GLM-5.2 W8A8 独立 DSACP: PCP=1, DCP=1, TP 使用 --tp（默认16）; "
        "enable_dsa_cp 依赖 FlashComm1; 两种 xlite 模式均按 token 预算整批分流; "
        "xlite 内 prefill/混合批次走 DSACP, 纯 decode 批次复用 TP Attention",
    ),
    "lmhead_tp": FeatureSpec(
        "lmhead_tp",
        "Lmhead TP(Fine-grained TP)",
        extra_config={"finegrained_tp_config": {"lmhead_tensor_parallel_size": 4}},
        extra_cli=["--data-parallel-size", "4"],
        tp_override=4,
        max_model_len_override=3584,
        max_model_len_full_override=5120,
        max_num_batched_tokens_override=2048,
        extra_env={"XLITE_DEVS_PER_NODE": "16"},
        scenario_input_override={
            "short_single": 128,
            "long_single": 1472,
            "multi_batch": 2496,
        },
        note="finegrained_tp_config: lmhead TP=4; 需DP场景(dp=4,tp=4,dp_size%lmhead_tp==0); "
        "dp=4,tp=4 显存极紧张, max_model_len=3584(decode)/5120(full); "
        "full_mode 缩 max_num_batched_tokens=2048 + 默认 util 0.93(KV 1.94GiB 启动); "
        "input_length 须满足 input+max_tokens<=max_model_len, 否则 HTTP 400 input-too-long; "
        "decode: long_single=1472(+2048out=3520<=3584)/multi_batch=2496(+1024=3520<=3584); "
        "full: max_model_len 升至 5120( KV 1.94GiB 容 long_single 4096 token; "
        "multi_batch 7并发峰值超 KV pool, vLLM 自动排队不 OOM); "
        "input 两模式共用: long_single=1472/multi_batch=2496(均 <= 各模式 max_model_len)",
    ),
    "shared_expert_dp": FeatureSpec(
        "shared_expert_dp",
        "Shared Expert DP",
        extra_config={"enable_shared_expert_dp": True},
        # full_mode tp=16 leaves only 2.0GiB KV cache, so max_model_len must drop.
        max_model_len_full_override=16384,
        scenario_input_override={
            "long_single": 14016,
        },
        note="enable_shared_expert_dp=true; 适用于带共享专家的 MoE 模型(GLM-5.2 属此类); "
        "full_mode KV cache 仅2.0GiB, max_model_len 降至 16384; "
        "long_single input=14016(+2048out+chat template≈256=16320<=16384, 避免 input-too-long 400)",
    ),
    # --- MoE / experts ---
    "eplb": FeatureSpec(
        "eplb",
        "Eplb(动态专家负载均衡 MRV2)",
        # Upstream EPLB (MRV2, --enable-eplb): every step_interval steps, rearrange experts by the loads
        # xlite records and migrate weights in place (zero-copy binding keeps captured graphs valid);
        # step_interval is small so a rearrangement surely lands in-window (BF16: quantized has a deq-scale lag).
        model_override="/mnt/nvme0n1/models/Qwen3-30B-A3B-Instruct-2507",
        tp_override=8,
        disable_quantization=True,
        max_model_len_override=8192,
        extra_cli=[
            "--enable-eplb",
            "--eplb-config",
            json.dumps({"num_redundant_experts": 16, "step_interval": 50, "window_size": 25}),
        ],
        extra_env={"VLLM_USE_V2_MODEL_RUNNER": "1"},
        scenario_input_override={"long_single": 4096},
        note="--enable-eplb + --eplb-config{num_redundant_experts=16, step_interval=50, window_size=25} + "
        "VLLM_USE_V2_MODEL_RUNNER=1; 上游 MRV2 动态 EPLB: xlite 门控融合查表重映射 + 每步录制 "
        "expert load, controller 周期性 in-place 重排; 'xlite: EPLB active' 启动日志与重排跨步 "
        "liveness 依赖配套前端(companion PR, vllm-ascend 侧绑定); 判据与 harness 其余场景一致 "
        "为输出文本质量(重排后输出仍连贯即证表/权重在位); "
        "模型=Qwen3-30B-A3B BF16 MoE(TP=8): 量化动态重排 packed deq scale 有已知滞后(后端 P1), "
        "量化精确性由 eplb_static 在 W8A8 上验证",
    ),
    "eplb_static": FeatureSpec(
        "eplb_static",
        "Eplb(Static 绑定不重排 MRV2)",
        # Like eplb but step_interval is huge (no rearrangement within the window): tables/weights/recording
        # still bind, verifying static EPLB (slot expansion + logical->physical remap) is lossless -- exact
        # for every quantization, including the default quantized GLM-5.2-w8a8.
        extra_cli=[
            "--enable-eplb",
            "--eplb-config",
            json.dumps({"num_redundant_experts": 16, "step_interval": 1000000000}),
        ],
        extra_env={"VLLM_USE_V2_MODEL_RUNNER": "1"},
        note="--enable-eplb + --eplb-config{num_redundant_experts=16, step_interval=1e9} + "
        "VLLM_USE_V2_MODEL_RUNNER=1; 静态 EPLB: 绑定路由表/负载视图/录制 flag 但不重排, "
        "验证物理槽位+重映射路径精度无损(对 BF16/W8A8/W4A8 均应精确)",
    ),
    "multistream_moe": FeatureSpec(
        "multistream_moe",
        "Multistream Moe",
        # multistream_overlap_shared_expert defaults to False; enabling it is the independent test.
        extra_config={"multistream_overlap_shared_expert": True},
        note="multistream_overlap_shared_expert=True; 代码默认 False, baseline 不开, 本用例显式开启 "
        "测 MoE 多流共享专家重叠与 xlite 交互",
    ),
    "dsv4_dsa_overlap_off": FeatureSpec(
        "dsv4_dsa_overlap_off",
        "Dsv4 Dsa Overlap(关闭)",
        # multistream_dsv4_dsa_overlap defaults to True on the GLM-5.2 DSA attention path (checked at
        # several decode/prefill sites, not just the compress_ratio=4 branch), so testing the off path
        # is the independent coverage.
        extra_config={"multistream_dsv4_dsa_overlap": False},
        note="multistream_dsv4_dsa_overlap=False; 代码默认 True(ascend_config.py, GLM-5.2 DSA 注意力路径), "
        "baseline 不显式配置(走默认 True), 本用例显式关闭测 DSA 非多流重叠路径与 xlite 交互"
        "(该特性交互测试测试的是关闭的场景)",
    ),
    # --- comm / optimization ---
    "flashcomm1": FeatureSpec(
        "flashcomm1",
        "Flashcomm1",
        # enable_flashcomm1 defaults to False; enabling it is the independent test.
        extra_config={"enable_flashcomm1": True},
        note="enable_flashcomm1=True; 代码默认 False, baseline 不开, 本用例显式开启",
    ),
    "mlapo": FeatureSpec(
        "mlapo",
        "Mlapo",
        # enable_mlapo defaults to True, so the off path is the independent test.
        extra_config={"enable_mlapo": False},
        note="enable_mlapo 代码默认 True; 本用例改测关闭路径 enable_mlapo=False(该特性交互测试测试的是关闭的场景)",
    ),
    "cpu_binding": FeatureSpec(
        "cpu_binding",
        "Cpu Binding",
        # enable_cpu_binding defaults to True, but baseline explicitly disables it (core pinning would
        # skew comparisons), so this case enables it to form the contrast pair.
        extra_config={"enable_cpu_binding": True},
        note="enable_cpu_binding=True; 代码默认 True, baseline 显式关闭, 本用例显式开启测 CPU 绑核路径与 xlite 交互"
        "(该特性交互测试测试的是开启的场景)",
    ),
    "fuse_muls_add_off": FeatureSpec(
        "fuse_muls_add_off",
        "Fuse Muls Add(关闭)",
        # fuse_muls_add defaults to True (AscendFusionConfig kwargs), so testing the off path is the
        # independent coverage.
        extra_config={"fuse_muls_add": False},
        note="fuse_muls_add=False; 代码默认 True, baseline 不显式配置(走默认 True), "
        "本用例显式关闭测非融合 muls+add 路径与 xlite 交互(该特性交互测试测试的是关闭的场景)",
    ),
    "npugraph_ex_off": FeatureSpec(
        "npugraph_ex_off",
        "Npugraph Ex(关闭)",
        # enable_npugraph_ex defaults to True (only 310P forces False); nested under
        # ascend_compilation_config, supplied as a whole sub-dict like other nested cases.
        # enable_static_kernel depends on it (not enabled here, so no assert conflict).
        extra_config={"ascend_compilation_config": {"enable_npugraph_ex": False}},
        note="ascend_compilation_config.enable_npugraph_ex=False; 代码默认 True(仅 310P 强制 False), "
        "baseline 不显式配置(走默认 True), 本用例显式关闭测无 npugraph_ex 路径"
        "(该特性交互测试测试的是关闭的场景); "
        "注: enable_static_kernel 依赖 npugraph_ex, 本用例未开 static_kernel 故无 assert 冲突",
    ),
    # --- quantization ---
    "quant_w8a8": FeatureSpec(
        "quant_w8a8",
        "Quantization W8A8",
        model_override="/mnt/nvme0n1/models/GLM-5.2-w8a8",
        note="GLM-5.2-w8a8 即 W8A8(含 quant_model_description.json, 自动 --quantization ascend)",
    ),
    "quant_w4a8": FeatureSpec(
        "quant_w4a8",
        "Quantization W4A8",
        model_override="/mnt/nvme0n1/models/GLM-5-w4a8",
        note="GLM-5-w4a8(ModelSlim 混合精度: MoE 专家 W4A8_DYNAMIC + 稠密部分 W8A8_DYNAMIC, "
        "含 quant_model_description.json → 自动 --quantization ascend); "
        "GLM-5 架构(78层, 256专家, 无 MTP, 单机 A3, TP=16); config.json 无 quantization_config, "
        "量化格式仅由 quant_model_description.json 标识",
    ),
    "weight_nz0": FeatureSpec(
        "weight_nz0",
        "Weight NZ(关闭 mode=0)",
        # weight_nz_mode defaults to 1 (NZ on for quantized models), so test the off path.
        # additional_config outranks env (ascend_config._get_config_value), hence extra_config.
        extra_config={"weight_nz_mode": 0},
        note="weight_nz_mode=0; 代码默认 1(量化开 NZ, 默认开启), baseline 不显式配置(走默认 1), "
        "本用例显式关闭测无 NZ 路径与 xlite 量化交互(该特性交互测试测试的是关闭的场景)",
    ),
    "weight_nz2": FeatureSpec(
        "weight_nz2",
        "Weight NZ(mode=2)",
        # mode=2 is not an off path: it matches the online_api_server.sh production config (NZ even for BF16/FP16).
        extra_config={"weight_nz_mode": 2},
        note="weight_nz_mode=2; 代码默认 1(仅量化), mode=2 = BF16/FP16 也开 NZ, "
        "即 online_api_server.sh 生产配置(非默认启用更多路径); 保留验证生产 NZ 路径",
    ),
    # --- speculative decoding ---
    "speculative_mtp": FeatureSpec(
        "speculative_mtp",
        "Speculative Decoding(MTP)",
        extra_cli=["--speculative-config", '{"num_speculative_tokens": 3, "method": "mtp"}'],
        note="GLM-5-w8a8 自带 MTP(num_nextn_predict_layers=1); method=mtp"
        "(deepseek_mtp 为 vLLM 上游已 deprecated 旧写法, 运行时归一化为 mtp); "
        "full_mode+speculative 走 FULL_DECODE_ONLY",
    ),
    "speculative_eagle3": FeatureSpec(
        "speculative_eagle3",
        "Eagle3",
        # target=Qwen3-30B-A3B-Instruct-2507 (BF16 MoE, TP=8: a 30B BF16 needs multiple cards; no
        # quant_model_description.json, hence no --quantization ascend). draft=Qwen3-a3B_eagle3
        # (legacy eagle3, not the speculators interface; single card, draft_tp=1).
        model_override="/mnt/nvme0n1/models/Qwen3-30B-A3B-Instruct-2507",
        tp_override=8,
        disable_quantization=True,
        max_model_len_override=8192,
        scenario_input_override={"long_single": 4096},
        extra_cli=[
            "--speculative-config",
            json.dumps(
                {
                    "method": "eagle3",
                    "model": "/mnt/nvme0n1/models/Qwen3-a3B_eagle3",
                    "draft_tensor_parallel_size": 1,
                    "num_speculative_tokens": 3,
                }
            ),
        ],
        note="Eagle3: target=Qwen3-30B-A3B-Instruct-2507(BF16 MoE, TP=8) + "
        "draft=Qwen3-a3B_eagle3(LlamaForCausalLMEagle3, draft_tp=1, num_speculative_tokens=3); "
        "xlite target 走 SupportsEagle3 接口(set_aux_hidden_state_layers + forward aux 重载返回元组), "
        "aux 捕获第 k 层输入的 raw(未归一化)残差流(对齐 vLLM aux_hidden_state_layers 语义,k=n 捕最终残差)",
    ),
    "speculative_extract_hidden_states": FeatureSpec(
        "speculative_extract_hidden_states",
        "ExtractHiddenStates",
        # extract_hidden_states needs no separate draft model (a lightweight drafter); use_aux=True makes
        # the target return (h, [aux...]) via SupportsEagle3, and the drafter predicts from those aux states.
        model_override="/mnt/nvme0n1/models/Qwen3-30B-A3B-Instruct-2507",
        tp_override=8,
        disable_quantization=True,
        max_model_len_override=8192,
        scenario_input_override={"long_single": 4096},
        extra_cli=[
            "--speculative-config",
            json.dumps(
                {
                    "method": "extract_hidden_states",
                    "num_speculative_tokens": 1,
                    "draft_model_config": {"hf_config": {"eagle_aux_hidden_state_layer_ids": [2, 24, 45]}},
                }
            ),
        ],
        note="ExtractHiddenStates: xlite target 通过 SupportsEagle3 接口提供 aux hidden states; "
        "draft_model_config 配置轻量 drafter(无独立 draft model);",
    ),
    "speculative_dspark": FeatureSpec(
        "speculative_dspark",
        "DSpark",
        # DSpark: use_aux=True -> the target returns (h, [aux...]) via SupportsEagle3; the draft's
        # target_layer_ids=[1,9,17,25,33] map to aux layers +1 = [2,10,18,26,34].
        model_override="/mnt/nvme0n1/models/Qwen3-8B",
        tp_override=2,
        disable_expert_parallel=True,
        disable_quantization=True,
        max_model_len_override=8192,
        scenario_input_override={"long_single": 4096},
        extra_cli=[
            "--speculative-config",
            json.dumps(
                {"method": "dspark", "model": "/mnt/nvme0n1/models/dspark_qwen3_8b_block7", "num_speculative_tokens": 7}
            ),
        ],
        note="DSpark: xlite target 通过 SupportsEagle3 接口提供 aux hidden states(use_aux=True); "
        "draft=Qwen3DSparkModel(target_layer_ids=[1,9,17,25,33], block_size=7); "
        "同 extract_hidden_states 走 aux 路径; Qwen3-8B dense 无 EP",
    ),
    "speculative_dflash": FeatureSpec(
        "speculative_dflash",
        "DFlash",
        # DFlash: use_aux=False (last-layer hidden state only); draft=Qwen3-8B-DFlash-b16.
        model_override="/mnt/nvme0n1/models/Qwen3-8B",
        tp_override=2,
        disable_expert_parallel=True,
        disable_quantization=True,
        max_model_len_override=8192,
        scenario_input_override={"long_single": 4096},
        extra_cli=[
            "--speculative-config",
            json.dumps(
                {"method": "dflash", "model": "/mnt/nvme0n1/models/Qwen3-8B-DFlash-b16", "num_speculative_tokens": 8}
            ),
        ],
        note="DFlash: use_aux=False(只用 last-layer hidden state, 非 aux); draft=Qwen3-8B-DFlash-b16"
        "(DFlashDraftModel, block_size=16, target_layer_ids=[1,9,17,25,33]);",
    ),
    # --- disaggregated ---
    "disaggregated_prefill": FeatureSpec(
        "disaggregated_prefill",
        "Disaggregated Prefill",
        model_override="/mnt/nvme0n1/models/Qwen3-30B-A3B-Instruct-2507",
        tp_override=8,
        disable_quantization=True,  # BF16: no quant_model_description.json
        max_model_len_override=8192,  # PD is memory-tight (like dp/lmhead_tp)
        scenario_input_override={"long_single": 4096},  # fits max_model_len=8192
        needs_kv_transfer=True,
        # instance ports are offsets added to the main port (run_case_multi_instance); kv_port >= 36000
        # dodges the 16-card Mooncake AscendDirectTransport random range [20000,36000).
        instances=[
            InstanceSpec("kv_producer", "0,1,2,3,4,5,6,7", 1, "36000", "0"),
            InstanceSpec("kv_consumer", "8,9,10,11,12,13,14,15", 2, "36100", "1"),
        ],
        proxy_port=0,  # offset 0 = the main port itself serves as the proxy port
        proxy_script=(
            "/vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py"
        ),
        extra_env={
            "HCCL_IF_IP": "127.0.0.1",
            "GLOO_SOCKET_IFNAME": "lo",
            "TP_SOCKET_IFNAME": "lo",
            "HCCL_SOCKET_IFNAME": "lo",
        },
        note="PD分离(P/D disaggregation): prefill(TP=8,kv_producer,卡0-7)+"
        "decode(TP=8,kv_consumer,卡8-15)+load_balance_proxy; "
        "MooncakeConnectorV1 P2P(非layerwise,无mooncake_master); "
        "GLM-5.2-w8a8单机TP=8装不下(721GB/8>61GB)故换Qwen3-30B-A3B(BF16); "
        "max_model_len=8192+long_single降至4096适配显存",
    ),
    # --- multimodal ---
    "multimodal": FeatureSpec(
        "multimodal",
        "Multimodal Inputs",
        # Qwen3-VL-32B-Instruct (dense) doesn't exist; Qwen3-VL-30B-A3B (MoE) stands in, so
        # expert_parallel stays enabled (only dense models must disable it).
        model_override="/mnt/nvme0n1/models/Qwen3-VL-30B-A3B-Instruct",
        tp_override=8,
        multimodal=True,
        max_model_len_override=16384,
        disable_quantization=True,
        extra_cli=[
            "--allowed-local-media-path",
            "/mnt/nvme1n1/models/DeepSeek-V3.2/assets",
            "--limit-mm-per-prompt.image",
            "1",
            "--limit-mm-per-prompt.video",
            "0",
            "--mm-processor-cache-gb",
            "0",
        ],
        extra_env={"OMP_NUM_THREADS": "1"},
        note="Qwen3-VL-30B-A3B-Instruct(MoE, 替代不存在的 32B); 图片输入测试多模态与 xlite 交互; "
        "tp=8 + max_model_len=16384 显存紧张, 设 OMP_NUM_THREADS=1 节省显存",
    ),
}


def case_dir(tag: str) -> str:
    """Get/create the log subdirectory feat_verify_logs/<tag>/."""
    d = os.path.join(LOG_ROOT, tag)
    os.makedirs(d, exist_ok=True)
    return d


def base_env_init() -> dict:
    """Base env init (vllm-ascend feature switches go through additional_config, not here)."""
    env = os.environ.copy()
    env["VLLM_USE_V1"] = "1"
    env["TASK_QUEUE_ENABLE"] = "1"
    env["HCCL_BUFFSIZE"] = "512"
    env["HCCL_OP_EXPANSION_MODE"] = "AIV"
    env["PYTORCH_NPU_ALLOC_CONF"] = "expandable_segments:True"
    env["OMP_PROC_BIND"] = "false"
    # XCCL stays enabled for NPU-SMI >= 25.3.
    env.setdefault("XLITE_DISABLE_XCCL", "False")
    return env


def build_additional_config(mode: str, spec: FeatureSpec) -> dict:
    """
    Build additional_config.

    Minimal baseline: xlite_graph_config (mode-dependent) + enable_cpu_binding=False.
    enable_cpu_binding defaults to True in code, but core pinning shifts scheduling and
    performance baselines, so the baseline turns it off explicitly to keep other cases
    comparable; only the cpu_binding case re-enables it via extra_config.
    """
    base = {}
    if mode != "none":
        base["xlite_graph_config"] = {"enabled": True}
        if mode == "xlite_full_mode":
            base["xlite_graph_config"]["full_mode"] = True
    # Off by default; spec.extra_config can override (e.g. the cpu_binding case enables it).
    base["enable_cpu_binding"] = False
    if spec.extra_config:
        base.update(spec.extra_config)
    return base


def build_launch_cmd(
    spec: FeatureSpec,
    mode: str,
    model_path: str,
    port: int,
    tp: int,
    max_num_batched_tokens: int,
    max_num_seqs: int,
    max_model_len: int,
    instance: "InstanceSpec" = None,
) -> list:
    additional_config = build_additional_config(mode, spec)
    if spec.model_override:
        model_path = spec.model_override
    if spec.tp_override:
        tp = spec.tp_override
    if spec.max_num_batched_tokens_override:
        max_num_batched_tokens = spec.max_num_batched_tokens_override
    if spec.max_model_len_override:
        max_model_len = spec.max_model_len_override
    gpu_mem_util = spec.gpu_memory_utilization_override or 0.93
    # full_mode-only override wins (only full_mode needs the reduction when memory-tight).
    if mode == "xlite_full_mode" and spec.max_model_len_full_override:
        max_model_len = spec.max_model_len_full_override
    # cudagraph_capture_sizes aligned with online_api_server.sh.
    cudagraph_sizes = [1, 4, 8, 12, 16, 24, 32, 48, 64, 96]
    cli = [
        "python",
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        model_path,
        "--tensor-parallel-size",
        str(tp),
        "--gpu-memory-utilization",
        str(gpu_mem_util),
        "--max-num-batched-tokens",
        str(max_num_batched_tokens),
        f"--max-num-seqs={max_num_seqs}",
        "--block-size",
        "128",
        "--max-model-len",
        str(max_model_len),
        "--trust-remote-code",
        f"--served-model-name={SERVED_NAME}",
        "--additional-config",
        json.dumps(additional_config),
        "--compilation-config",
        json.dumps(
            {
                "cudagraph_capture_sizes": cudagraph_sizes,
                "cudagraph_mode": spec.cudagraph_mode_override or "FULL_DECODE_ONLY",
            }
        ),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    # --async-scheduling matches online_api_server.sh (vLLM defaults it on; the flag is alignment only).
    # The async_scheduling case adds --no-async-scheduling via extra_cli, so skip to avoid a conflict.
    if "--no-async-scheduling" not in spec.extra_cli:
        cli.append("--async-scheduling")
    if spec.prefix_caching == "on":
        cli.append("--enable-prefix-caching")
    else:
        cli.append("--no-enable-prefix-caching")
    if spec.disable_chunked_prefill:
        cli.append("--no-enable-chunked-prefill")
    # Add --enable-expert-parallel only for MoE models (detected via config.json);
    # dense models must not receive this flag.
    if not spec.disable_expert_parallel:
        config_file = os.path.join(model_path, "config.json")
        if os.path.isfile(config_file):
            with open(config_file) as f:
                if any(k in f.read() for k in ("num_experts", "moe_intermediate_size")):
                    cli.append("--enable-expert-parallel")
    # Add --quantization ascend when quant_model_description.json exists.
    if not spec.disable_quantization and os.path.exists(os.path.join(model_path, "quant_model_description.json")):
        cli += ["--quantization", "ascend"]
    # PD disaggregation: inject --kv-transfer-config (MooncakeConnectorV1 P2P, non-layerwise,
    # no mooncake_master). kv_port >= 36000 dodges the AscendDirectTransport random range [20000,36000).
    if instance is not None:
        kv_cfg = {
            "kv_connector": "MooncakeConnectorV1",
            "kv_role": instance.role,
            "kv_port": instance.kv_port,
            "kv_connector_extra_config": {
                "prefill": {"dp_size": 1, "tp_size": tp},
                "decode": {"dp_size": 1, "tp_size": tp},
            },
        }
        cli += ["--kv-transfer-config", json.dumps(kv_cfg)]
    cli += spec.extra_cli
    return cli


def wait_for_server(port: int, timeout: int, log_path: str, proc: subprocess.Popen = None) -> tuple:
    """Poll /v1/models; returns (ok, detail). Fails early if proc already exited."""
    url = f"http://127.0.0.1:{port}/v1/models"
    deadline = time.time() + timeout
    last_err = ""
    dead_count = 0
    while time.time() < deadline:
        # A dead parent process shouldn't wait out the timeout, but early forks need a grace period.
        if proc is not None and proc.poll() is not None:
            dead_count += 1
            if dead_count >= 3:  # 3 consecutive dead polls (~45s) before calling it
                return False, "服务进程已退出(启动失败)"
        else:
            dead_count = 0
        try:
            with urllib.request.urlopen(url, timeout=10) as r:
                if r.status == 200:
                    return True, "ready"
        except Exception as e:
            last_err = str(e)[:200]
        time.sleep(15)
    return False, last_err or "timeout"


@dataclass
class Scenario:
    name: str
    num_requests: int = 1  # concurrent requests
    max_tokens: int = 32  # max output tokens
    input_length: int = 0  # pad input to this word count (0 = no padding)
    randomize: bool = False  # random-seed system message, defeating prefix caching
    same_length: bool = False  # with randomize, keep the seed length equal
    system_prompt: bool = False  # add a system prompt
    image: str = ""  # multimodal image path; empty = text-only


# Scenarios: short/long input x single/multi batch, covering chunked prefill, concurrency,
# and prefix-cache avoidance.
TEST_SCENARIOS = [
    Scenario("short_single", num_requests=1, max_tokens=128, input_length=200),
    Scenario("long_single", num_requests=1, max_tokens=2048, input_length=16548),
    Scenario("multi_batch", num_requests=7, max_tokens=1024, input_length=5120, randomize=True, same_length=True),
]

# Multimodal scenarios: image+text, single request and concurrent.
MM_TEST_IMAGE = "/mnt/nvme1n1/models/DeepSeek-V3.2/assets/benchmark.png"
MM_TEST_SCENARIOS = [
    Scenario("mm_single", num_requests=1, max_tokens=256, system_prompt=True, image=MM_TEST_IMAGE),
    Scenario(
        "mm_multi_batch",
        num_requests=4,
        max_tokens=128,
        randomize=True,
        same_length=True,
        system_prompt=True,
        image=MM_TEST_IMAGE,
    ),
]

VERDICT_RANK = {"PASS": 0, "SUSPECT": 1, "FAIL": 2}


def send_requests(
    port: int, model: str, prompt: str, sc: Scenario, temperature: float = 0.3, timeout: float = 900.0
) -> tuple:
    """
    Send sc.num_requests chat requests concurrently (stdlib urllib + thread pool).

    Returns (blocks, error): blocks are [(idx, total, prompt, in_tok, out_tok, result), ...];
    a non-empty error means overall timeout (completed blocks still return). A failed single
    request becomes a block with out_tok=0.
    """
    total = sc.num_requests
    padded = prompt  # padded up to the target word count
    if sc.input_length > 0:
        p_len = len(prompt.strip().split())
        if p_len < sc.input_length:
            filler = " This is filler text to increase the input length for testing purposes."
            filler_len = len(filler.strip().split()) + 1
            padded = prompt + filler * ((sc.input_length - p_len) // filler_len + 1)

    base_url = f"http://127.0.0.1:{port}/v1/chat/completions"

    def do_one(idx: int) -> tuple:
        messages = []
        if sc.system_prompt:
            messages.append(
                {
                    "role": "system",
                    "content": "You are a helpful assistant that answers the question based on the provided text and "
                    "possibly, image content. If the text is not related to the image, just focus on the text. "
                    "Always think first before answering, and provide a detailed response.",
                }
            )
        if sc.randomize:
            if sc.same_length:
                s1, s2 = random.randint(1_000_000, 9_999_999), f"{idx + 1:0{len(str(total))}d}"
            else:
                s1, s2 = random.randint(0, 2**63 - 1), "-".join([str(idx)] * (idx + 1))
            messages.insert(
                0,
                {
                    "role": "system",
                    "content": f"{s1} and {s2} are your random seeds. "
                    f"You must factor them into your answer in a creative way, but they are not the main focus.",
                },
            )
        content = (
            [{"type": "text", "text": padded}, {"type": "image_url", "image_url": {"url": f"file://{sc.image}"}}]
            if sc.image
            else padded
        )
        messages.append({"role": "user", "content": content})
        body = json.dumps(
            {"model": model, "messages": messages, "max_tokens": sc.max_tokens, "temperature": temperature}
        ).encode("utf-8")
        req = urllib.request.Request(
            base_url, data=body, headers={"Content-Type": "application/json", "Authorization": "Bearer master-key"}
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = json.loads(r.read())
            result = (data.get("choices") or [{}])[0].get("message", {}).get("content", "")
            usage = data.get("usage") or {}
            return (
                idx,
                total,
                padded,
                int(usage.get("prompt_tokens", 0) or 0),
                int(usage.get("completion_tokens", 0) or 0),
                str(result).strip(),
            )
        except Exception as e:
            return idx, total, padded, 0, 0, f"<request error: {e}>"

    blocks = []
    error = ""
    ex = concurrent.futures.ThreadPoolExecutor(max_workers=max(total, 1))
    futs = {ex.submit(do_one, i): i for i in range(total)}
    try:
        for fut in concurrent.futures.as_completed(futs, timeout=timeout):
            blocks.append(fut.result())
    except concurrent.futures.TimeoutError:
        error = "TIMEOUT"
        for fut, idx in futs.items():
            if not fut.done():
                blocks.append((idx, total, padded, 0, 0, "TIMEOUT"))
    finally:
        ex.shutdown(wait=False)
    blocks.sort(key=lambda b: b[0])
    return blocks, error


def run_one_scenario(port: int, sc: Scenario, tag: str, prompt: str = TEST_PROMPT) -> tuple:
    """Run one scenario: fire requests, save replies to reply_<name>.log; returns (blocks, error)."""
    cdir = case_dir(tag)
    out_path = os.path.join(cdir, f"reply_{sc.name}.log")
    blocks, error = send_requests(port, SERVED_NAME, prompt, sc, temperature=0.3, timeout=900.0)
    lines = []
    for idx, total, p, in_tok, out_tok, result in blocks:
        model_repr = f" {SERVED_NAME} "
        if total > 1:
            model_repr = f"{model_repr}({idx + 1}/{total}) "
        shown = result if len(result) <= 10000 else f"{result[:5000]}\n... [truncated] ...\n{result[-5000:]}"
        center = f" {in_tok} tks in → {out_tok} tks out "
        lines += [
            f"{model_repr:=^50}",
            f"Prompt: {p}",
            f"Tokens: {in_tok} tokens in → {out_tok} tokens out",
            "-" * 50,
            shown,
            f"{center:=^50}",
        ]
    text = "\n".join(lines) if blocks else (error or "(无响应)")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"[场景 {sc.name}] 回复已保存 {out_path}")
    return blocks, error


def run_test_scenarios(port: int, tag: str, spec: FeatureSpec = None, scenario: str = None) -> tuple:
    """Run test scenarios; a given scenario runs alone, else all; returns (all_ok, [(scenario, verdict, evidence), ...])."""
    results = []
    all_ok = True
    is_mm = bool(spec and spec.multimodal)
    scenarios = MM_TEST_SCENARIOS if is_mm else TEST_SCENARIOS
    prompt = "请描述这张图片的内容" if is_mm else TEST_PROMPT
    for sc in scenarios:
        if scenario and sc.name != scenario:
            continue
        # Shrink long inputs when memory-tight to avoid input-too-long.
        if spec and spec.scenario_input_override and sc.name in spec.scenario_input_override:
            sc = replace(sc, input_length=spec.scenario_input_override[sc.name])
            print(f"[场景 {sc.name}] 输入长度覆盖为 -L {sc.input_length}")
        is_multi = sc.num_requests > 1
        blocks, error = run_one_scenario(port, sc, tag, prompt=prompt)
        if error and not blocks:
            all_ok = False
            results.append((sc.name, "FAIL", f"无响应: {error}"))
            continue
        verdict, evidence = check_output_quality(blocks, multi=is_multi, multimodal=is_mm)
        if error:
            all_ok = False
            results.append((sc.name, "FAIL", f"部分请求超时({error}); {evidence}"))
            continue
        results.append((sc.name, verdict, evidence))
    return all_ok, results


def aggregate_verdicts(results: list) -> tuple:
    """Aggregate scenarios into the worst verdict; returns (overall verdict, combined evidence)."""
    if not results:
        return "FAIL", "无场景结果"
    worst = "PASS"
    for _name, v, _ev in results:
        if VERDICT_RANK.get(v, 2) > VERDICT_RANK.get(worst, 0):
            worst = v
    parts = [f"{n}:{v}({ev[:40]})" for n, v, ev in results]
    # '/' separates scenarios so '|' won't break the markdown table columns.
    return worst, " / ".join(parts)


# Degeneration thresholds calibrated on 396 historical multi_batch logs, inside the
# normal/degenerate separation band. n-grams must contain a CJK char: pure digit strings
# (repeated random-seed numbers) are normal, not degeneration.
_DEGEN_NGRAM_N = 6
_DEGEN_FULL_REPEAT = 12  # full-text n-gram repeat count FAIL threshold
_DEGEN_TAIL_REPEAT = 8  # tail n-gram repeat count FAIL threshold
_DEGEN_TAIL_REPEAT_SOFT = 6  # tail repeat count (joint with low diversity)
_DEGEN_TAIL_DIVERSITY = 0.15  # tail char diversity (joint threshold)
_DEGEN_TAIL_FRACTION = 1 / 3  # degeneration concentrates in the tail; examine the last third


def _cn_ngrams(text: str, n: int = _DEGEN_NGRAM_N) -> list:
    """n-grams of text containing at least one CJK character."""
    return [text[i : i + n] for i in range(len(text) - n + 1) if any("一" <= c <= "鿿" for c in text[i : i + n])]


def _top_ngram(text: str, n: int = _DEGEN_NGRAM_N) -> tuple:
    """Returns (most frequent CJK n-gram, count); ("", 0) when none."""
    grams = _cn_ngrams(text, n)
    if not grams:
        return "", 0
    g, c = collections.Counter(grams).most_common(1)[0]
    return g, c


def _detect_degeneration(text: str) -> tuple:
    """
    Detect output degeneration; returns (reason, detail), empty reason = none.

    Character-level n-grams complement the cross-line check below, which splits on periods
    and newlines and would treat an in-line phrase repeated N times as a single segment.
    """
    full_g, full_c = _top_ngram(text)
    if full_c >= _DEGEN_FULL_REPEAT:
        return ("退化重复", f"全文{_DEGEN_NGRAM_N}-gram'{full_g}'重复{full_c}次(阈值{_DEGEN_FULL_REPEAT})")
    tail = text[-max(int(len(text) * _DEGEN_TAIL_FRACTION), 1) :]
    tail_g, tail_c = _top_ngram(tail)
    tail_div = len(set(tail)) / max(len(tail), 1)
    if tail_c >= _DEGEN_TAIL_REPEAT:
        return (
            "尾部退化重复",
            f"尾部{_DEGEN_NGRAM_N}-gram'{tail_g}'重复{tail_c}次(阈值{_DEGEN_TAIL_REPEAT}), 多样性{tail_div:.2f}",
        )
    if tail_c >= _DEGEN_TAIL_REPEAT_SOFT and tail_div < _DEGEN_TAIL_DIVERSITY:
        return (
            "尾部退化",
            f"尾部{_DEGEN_NGRAM_N}-gram'{tail_g}'重复{tail_c}次, 多样性{tail_div:.2f}<{_DEGEN_TAIL_DIVERSITY}",
        )
    return ("", "")


def _judge_block(block: tuple, multimodal: bool = False) -> tuple:
    """Judge one response block; block=(idx, total, prompt, in_tok, out_tok, result); returns (verdict, evidence)."""
    _, _, _, _, out_tok, result_text = block
    preview = result_text[:60].replace("\n", " ").replace("\r", " ")  # fold newlines to keep table rows intact
    if out_tok == 0:
        return "FAIL", "输出0 token"
    if not result_text:
        return "FAIL", "未提取到结果文本"
    # Garbled output: high non-printable ratio.
    non_printable = sum(1 for c in result_text if not c.isprintable() and c not in "\n\t ")
    if non_printable / max(len(result_text), 1) > 0.1:
        return "FAIL", "疑似乱码, 非可打印字符占比高"
    reason, detail = _detect_degeneration(result_text)
    if reason:
        return "FAIL", f"疑似{reason}: {detail}; 前60字: {preview}"
    # Single-line degeneration: too few distinct chars.
    for ln in result_text.splitlines():
        if len(ln) > 12 and len(set(ln)) < max(len(ln) // 10, 3):
            return "FAIL", f"疑似单行退化重复: {ln[:50]}"
    # Cross-line degeneration: segments (split on ./newline) repeated >= 5 times.
    segs = []
    for line in result_text.splitlines():
        for s in line.replace("。", "\n").split("\n"):
            s = s.strip()
            if len(s) >= 8:
                segs.append(s)
    if segs:
        most_seg, most_cnt = collections.Counter(segs).most_common(1)[0]
        if most_cnt >= 5:
            return "FAIL", f"疑似退化重复: 片段重复{most_cnt}次: {most_seg[:40]}"
    # Topic-relevance keywords.
    if multimodal:
        kw = [
            "图",
            "图示",
            "图表",
            "柱",
            "坐标",
            "轴",
            "曲线",
            "数据",
            "对比",
            "性能",
            "显示",
            "内容",
            "可以看到",
            "图中",
        ]
    else:
        kw = [
            "睡",
            "作息",
            "规律",
            "放松",
            "环境",
            "床",
            "避免",
            "建议",
            "保持",
            "良好",
            "习惯",
            "午",
            "咖啡",
            "屏幕",
            "安静",
            "黑暗",
            "运动",
            "入眠",
        ]
    if not any(k in result_text for k in kw):
        return "SUSPECT", f"未检测到主题关键词; 前60字: {preview}"
    return "PASS", f"tokens={out_tok}; 前60字: {preview}"


def check_output_quality(blocks: list, multi: bool = False, multimodal: bool = False) -> tuple:
    """
    Check whether the output is meaningful (not garbled/empty, on-topic).

    With multi=True every block is judged and the worst verdict wins.
    blocks are [(idx, total, prompt, in_tok, out_tok, result), ...].
    Returns (verdict, evidence). verdict: PASS/SUSPECT/FAIL
    """
    if not blocks:
        return "FAIL", "无响应块"
    verdicts = []
    for idx, block in enumerate(blocks):
        v, ev = _judge_block(block, multimodal=multimodal)
        verdicts.append((idx, v, ev))
    worst = "PASS"
    for _i, v, _ev in verdicts:
        if VERDICT_RANK.get(v, 2) > VERDICT_RANK.get(worst, 0):
            worst = v
    if multi:
        n = len(verdicts)
        bad = [i for i, v, _ in verdicts if v != "PASS"]
        summary = f"{n}个响应, 最差={worst}, 非PASS={bad}"
    else:
        summary = verdicts[0][2]
    return worst, summary


def _procs_alive(patterns) -> bool:
    """
    Whether any target process is still alive (pgrep -f hit -> True).

    Without pgrep, conservatively returns True and lets the caller's timeout cap apply,
    avoiding a false early exit.
    """
    for pat in patterns:
        try:
            r = subprocess.run(["pgrep", "-f", pat], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except FileNotFoundError:
            return True
        if r.returncode == 0:
            return True
    return False


def kill_server(proc: subprocess.Popen, port: int):
    """Stop the server: SIGTERM the process group first, then kill residual processes."""
    if proc.poll() is None:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        for _ in range(10):
            if proc.poll() is not None:
                break
            time.sleep(2)
        if proc.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    # Clean residual vllm worker processes.
    time.sleep(5)
    subprocess.run("pkill -9 -f 'vllm.entrypoints.openai.api_server' || true", shell=True)
    subprocess.run("pkill -9 -f 'vllm_ascend' || true", shell=True)
    # DP runs leave VLLM::DPCoordinator / VLLM::EngineCore_DP* processes that don't match the
    # entrypoint patterns; clean them or the next case OOMs on the leftover HBM.
    subprocess.run("pkill -9 -f 'VLLM::' || true", shell=True)
    subprocess.run("pkill -9 -f 'multiprocessing.resource_tracker' || true", shell=True)
    subprocess.run("pkill -9 -f 'multiprocessing.spawn' || true", shell=True)
    # Poll residual processes instead of a blind 120s sleep (all gone -> exit early), keeping
    # 120s as the ceiling for NPU HBM's asynchronous release after kill -9. Patterns must
    # match the pkill list above.
    residual_patterns = (
        "vllm.entrypoints.openai.api_server",
        "vllm_ascend",
        "VLLM::",
        "multiprocessing.resource_tracker",
        "multiprocessing.spawn",
    )
    deadline = time.time() + 120
    while time.time() < deadline:
        if not _procs_alive(residual_patterns):
            break
        time.sleep(3)


def _find_free_port() -> int:
    """Get a free local TCP port (bind 0, read back)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]
    finally:
        s.close()


def start_mooncake_pool(cdir: str, ready_timeout: int = 60) -> tuple:
    """
    Start a single-node mooncake_master as the KV pool service for AscendStoreConnector.

    mooncake_master runs as the external pool; vllm connects via MOONCAKE_CONFIG_PATH (pointing
    at mooncake.json) and the MOONCAKE_MASTER env. mooncake.json assigns ports at runtime, so
    the kv-transfer-config stays static.
    Returns (proc, env_dict, detail): proc=None means startup failed; env_dict is inherited by vllm.
    """
    master_port = _find_free_port()
    metrics_port = _find_free_port()
    master_addr = f"127.0.0.1:{master_port}"
    cfg = {
        "local_hostname": "localhost",
        "metadata_server": "P2PHANDSHAKE",
        "protocol": "ascend",
        "device_name": "",
        "master_server_address": master_addr,
        "global_segment_size": 8589934592,
    }
    cfg_path = os.path.join(cdir, "mooncake.json")
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    cmd = [
        "mooncake_master",
        "--port",
        str(master_port),
        "--metrics_port",
        str(metrics_port),
        "--eviction_high_watermark_ratio",
        "0.9",
        "--eviction_ratio",
        "0.1",
        "--default_kv_lease_ttl",
        "11000",
    ]
    # The mooncake package dir (with libmooncake_*.so) joins LD_LIBRARY_PATH; find_spec avoids import
    # side effects, and a missing package leaves it empty (the binary may find libs via its RPATH).
    mooncake_dir = ""
    try:
        import importlib.util

        spec = importlib.util.find_spec("mooncake")
        if spec and spec.origin:
            mooncake_dir = os.path.dirname(spec.origin)
    except Exception:
        pass
    ld_paths = [p for p in [mooncake_dir] if p]
    curr_ld = os.environ.get("LD_LIBRARY_PATH", "")
    if curr_ld:
        ld_paths.append(curr_ld)
    ld_path = os.pathsep.join(ld_paths)
    master_env = os.environ.copy()
    if ld_path:
        master_env["LD_LIBRARY_PATH"] = ld_path
    log_path = os.path.join(cdir, "mooncake_master.log")
    try:
        with open(log_path, "w", encoding="utf-8") as logf:
            proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=master_env, start_new_session=True)
    except FileNotFoundError:
        return None, {}, "mooncake_master 二进制未找到(需安装 mooncake)"
    print(
        f"[kv_pool] mooncake_master PID={proc.pid} port={master_port} metrics={metrics_port} (config={cfg_path})",
        flush=True,
    )
    # Wait for the master port (TCP reachability = ready).
    deadline = time.time() + ready_timeout
    ready = False
    while time.time() < deadline:
        if proc.poll() is not None:
            return None, {}, f"mooncake_master 进程退出(code={proc.returncode})"
        try:
            with socket.create_connection(("127.0.0.1", master_port), timeout=2):
                ready = True
                break
        except OSError:
            time.sleep(2)
    if not ready:
        stop_kv_pool(proc)
        return None, {}, f"mooncake_master {ready_timeout}s 未就绪"
    pool_env = {
        "MOONCAKE_CONFIG_PATH": cfg_path,
        "MOONCAKE_MASTER": master_addr,
        "ASCEND_AUTO_CONNECT": "1",
        "ASCEND_ENABLE_USE_FABRIC_MEM": "1",
        # mooncake ascend direct-transfer timeouts (P2P handshake), matching the upstream e2e env
        "ASCEND_CONNECT_TIMEOUT": "10000",
        "ASCEND_TRANSFER_TIMEOUT": "10000",
    }
    if ld_path:
        pool_env["LD_LIBRARY_PATH"] = ld_path
    return proc, pool_env, f"mooncake_master 就绪(port={master_port})"


def start_kv_pool(backend: str, cdir: str) -> tuple:
    """Start the external KV pool service for a backend; returns (proc, env_dict, detail)."""
    if backend == "mooncake":
        return start_mooncake_pool(cdir)
    return None, {}, f"不支持的 kv_pool backend: {backend}(当前仅支持 mooncake)"


def stop_kv_pool(proc):
    """Stop the external KV pool service (process-group SIGTERM then SIGKILL; backend-agnostic)."""
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except ProcessLookupError:
        return
    for _ in range(5):
        if proc.poll() is not None:
            break
        time.sleep(2)
    if proc.poll() is None:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)


def append_result(
    spec: FeatureSpec,
    mode: str,
    port: int,
    startup_ok: bool,
    quality_verdict: str,
    evidence: str,
    elapsed: float,
    note_extra: str,
    log_subdir: str = "",
):
    md_header = "# xlite × vllm-ascend 特性交互验证结果\n\n"
    md_header += "| 特性 | xlite模式 | 启动是否成功 | 输出精度校验 | 问题表现/备注 | 日志目录 | 耗时(分钟) |\n"
    md_header += "|---|---|---|---|---|---|---|\n"
    mode_cn = {"xlite_decode_only": "decode-only", "xlite_full_mode": "full_mode", "none": "none(无xlite)"}[mode]
    log_ref = os.path.relpath(log_subdir, HERE) if log_subdir else ""
    if quality_verdict == "SKIP":
        # Environment-unsupported / needs multi-instance -> mark skipped.
        qual = "N/A(跳过)"
        prob = evidence[:300]
        start_col = "⏭️跳过"
    elif not startup_ok:
        qual = "N/A"
        prob = f"服务启动失败: {evidence[:300]}"
        start_col = "❌失败"
    else:
        qual = quality_verdict
        prob = evidence if quality_verdict != "PASS" else "无"
        if note_extra:
            prob = (prob + "; " + note_extra) if prob != "无" else note_extra
        start_col = "✅成功"
    # Escape raw newlines/'|': markdown cells must not break rows or columns.
    prob = prob.replace("|", "\\|").replace("\r", " ").replace("\n", " ")
    row = f"| {spec.label} | {mode_cn} | {start_col} | {qual} | {prob} | {log_ref} | {elapsed / 60:.1f} |\n"
    os.makedirs(os.path.dirname(RESULT_MD), exist_ok=True)
    if not os.path.exists(RESULT_MD):
        with open(RESULT_MD, "w", encoding="utf-8") as f:
            f.write(md_header + row)
    else:
        with open(RESULT_MD, "a", encoding="utf-8") as f:
            f.write(row)
    new = not os.path.exists(RESULT_CSV)
    with open(RESULT_CSV, "a", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["feature", "xlite_mode", "startup_ok", "quality", "evidence", "log_dir", "elapsed_min"])
        w.writerow([spec.name, mode_cn, startup_ok, quality_verdict, evidence[:500], log_ref, f"{elapsed / 60:.1f}"])
    print(f"[结果已记录] {spec.label} × {mode_cn}: {qual if startup_ok else '启动失败'} (日志: {log_ref})")


def run_case_multi_instance(
    spec: FeatureSpec,
    mode: str,
    port: int,
    model_path: str,
    tp: int,
    max_num_batched_tokens: int,
    max_num_seqs: int,
    max_model_len: int,
    startup_timeout: int,
    scenario: str = None,
):
    """
    Multi-instance launch branch (PD disaggregation etc.).

    Per instance: build_launch_cmd (injecting --kv-transfer-config) -> Popen (ASCEND_RT_VISIBLE_DEVICES
    isolated per instance) -> wait_for_server; once all are ready, start load_balance_proxy (when
    proxy_port>0); requests go to proxy_port (or the first instance port); run_test_scenarios is
    reused for scenarios + quality checks; kill_server stops each instance and the proxy.
    """
    print(f"\n{'=' * 70}\n[用例-多实例] {spec.label} × {mode} (proxy_port={port})\n{'=' * 70}")
    tag = f"{spec.name}_{mode}_{port}"
    cdir = case_dir(tag)
    # Actual instance port = main port + instance.port offset; proxy likewise.
    proxy_port = port + spec.proxy_port
    inst_specs = [replace(i, port=port + i.port) for i in spec.instances]
    with open(os.path.join(cdir, "launch_cmd.txt"), "w", encoding="utf-8") as f:
        f.write(f"[多实例 PD] proxy_port={proxy_port}\n")
        for i in inst_specs:
            f.write(f"  role={i.role} cards={i.cards} port={i.port} kv_port={i.kv_port} engine_id={i.engine_id}\n")
    procs = {}  # name → Popen
    log_paths = {}  # name → log_path
    start = time.time()
    startup_ok = False
    evidence = ""
    quality = "N/A"
    try:
        # Start instances one by one (producer first, consumer last).
        for idx, inst in enumerate(inst_specs):
            name = "prefill" if inst.role == "kv_producer" else "decode"
            env = base_env_init()
            env.update(spec.extra_env)
            env["ASCEND_RT_VISIBLE_DEVICES"] = inst.cards
            # xlite_rt's InitHcclComm broadcasts rootInfo over XSock bound to (127.0.0.1, 10266) with
            # SO_REUSEADDR only; in PD both rank0s bind that tuple and race (connect reset; larger pools
            # sync the two and guarantee the clash), so isolate via per-instance XLITE_PORT
            # (GetNodeIps reads it over _port; spacing 1000 exceeds the offset envelope
            # tp 0 / dp 200 / ep 300 / ccl 400 / portOffset 500).
            env["XLITE_PORT"] = str(10266 + idx * 1000)
            cmd = build_launch_cmd(
                spec,
                mode,
                model_path,
                inst.port,
                tp,
                max_num_batched_tokens,
                max_num_seqs,
                max_model_len,
                instance=inst,
            )
            log_path = os.path.join(cdir, f"{name}_server.log")
            log_paths[name] = log_path
            with open(log_path, "w", encoding="utf-8") as logf:
                procs[name] = subprocess.Popen(
                    cmd, stdout=logf, stderr=subprocess.STDOUT, env=env, start_new_session=True
                )
            print(
                f"[{name}] PID={procs[name].pid} role={inst.role} "
                f"cards={inst.cards} port={inst.port} kv_port={inst.kv_port}",
                flush=True,
            )
        print(f"[等待] {len(inst_specs)} 实例就绪 (timeout={startup_timeout}s)...", flush=True)
        for inst in inst_specs:
            name = "prefill" if inst.role == "kv_producer" else "decode"
            ok, detail = wait_for_server(inst.port, startup_timeout, log_paths[name], procs[name])
            print(f"[{name}] {'✅就绪' if ok else '❌失败'}: {detail}", flush=True)
            if not ok:
                fatal = extract_fatal(log_paths[name])
                evidence = f"{name}启动失败: {fatal or detail}"[:300]
                raise RuntimeError(evidence)
        startup_ok = True
        # Start the proxy when configured (it forwards to prefill/decode); else hit instance 0.
        target_port = inst_specs[0].port
        if spec.proxy_script:
            print(
                f"[proxy] 启动 → prefill:{inst_specs[0].port} decode:{inst_specs[-1].port} (port={proxy_port})",
                flush=True,
            )
            cmd_proxy = [
                "python",
                spec.proxy_script,
                "--host",
                "127.0.0.1",
                "--port",
                str(proxy_port),
                "--prefiller-hosts",
                "127.0.0.1",
                "--prefiller-ports",
                str(inst_specs[0].port),
                "--decoder-hosts",
                "127.0.0.1",
                "--decoder-ports",
                str(inst_specs[-1].port),
            ]
            log_proxy = os.path.join(cdir, "proxy.log")
            log_paths["proxy"] = log_proxy
            with open(log_proxy, "w", encoding="utf-8") as logf:
                procs["proxy"] = subprocess.Popen(
                    cmd_proxy, stdout=logf, stderr=subprocess.STDOUT, env=base_env_init(), start_new_session=True
                )
            ok, detail = wait_for_server(proxy_port, 120, log_proxy, procs["proxy"])
            print(f"[proxy] {'✅就绪' if ok else '❌失败'}: {detail}", flush=True)
            if not ok:
                evidence = f"proxy启动失败: {detail}"[:300]
                startup_ok = False
                raise RuntimeError(evidence)
            target_port = proxy_port
        print(
            f"[就绪] 全部实例就绪, 启动耗时 {time.time() - start:.0f}s. 跑场景(请求 → port={target_port})", flush=True
        )
        all_ok, results = run_test_scenarios(target_port, tag, spec=spec, scenario=scenario)
        if all_ok:
            quality, evidence = aggregate_verdicts(results)
        else:
            quality = "FAIL"
            evidence = aggregate_verdicts(results)[1]
        with open(os.path.join(cdir, "scenario_summary.txt"), "w", encoding="utf-8") as f:
            for name, v, ev in results:
                f.write(f"[{name}] {v}: {ev}\n")
    except Exception as e:
        if not evidence:
            evidence = str(e)[:300]
        # Exceptions after readiness keep startup_ok=True (quality records the actual failure);
        # pre-readiness exceptions set startup_ok=False.
        if not startup_ok:
            quality = "N/A"
    finally:
        elapsed = time.time() - start
        # Stop per instance + proxy via kill_server (process-group stop + residual cleanup).
        for name in ("proxy", "decode", "prefill"):
            p = procs.get(name)
            if p is not None:
                kill_server(p, port + (0 if name == "proxy" else (1 if name == "prefill" else 2)))
    append_result(spec, mode, port, startup_ok, quality, evidence, elapsed, spec.note, cdir)
    return startup_ok


def run_case(
    spec: FeatureSpec,
    mode: str,
    port: int,
    model_path: str,
    tp: int,
    max_num_batched_tokens: int,
    max_num_seqs: int,
    max_model_len: int,
    startup_timeout: int,
    scenario: str = None,
):
    print(f"\n{'=' * 70}\n[用例] {spec.label} × {mode} (port={port})\n{'=' * 70}")
    tag = f"{spec.name}_{mode}_{port}"
    cdir = case_dir(tag)
    # Skip: unsupported environment/missing model/multi-instance-only (skip_reason carries the why).
    skip_msg = spec.skip_reason
    if not skip_msg and spec.needs_multi_instance:
        skip_msg = "该特性需多实例/多节点部署(producer+consumer 或多 DP rank), 本脚本无法自动起, 待后续手动验证"
    if skip_msg:
        with open(os.path.join(cdir, "notes.txt"), "w", encoding="utf-8") as f:
            f.write(skip_msg + "\n" + spec.note)
        append_result(spec, mode, port, False, "SKIP", skip_msg + "; " + spec.note, 0.0, spec.note, cdir)
        print(f"[跳过] {spec.label}: {skip_msg}")
        return False
    # Multi-instance branch (PD disaggregation etc.): non-empty spec.instances bypasses the flow below.
    if spec.instances:
        return run_case_multi_instance(
            spec,
            mode,
            port,
            model_path,
            tp,
            max_num_batched_tokens,
            max_num_seqs,
            max_model_len,
            startup_timeout,
            scenario,
        )
    log_path = os.path.join(cdir, "server.log")
    env = base_env_init()
    env.update(spec.extra_env)
    # External KV pool service (AscendStoreConnector mooncake backend): started before vllm connects,
    # stopped after vllm exits; single-instance kv_both, not the producer+consumer pair.
    pool_proc = None
    if spec.kv_pool:
        pool_proc, pool_env, pool_detail = start_kv_pool(spec.kv_pool, cdir)
        if pool_proc is None:
            append_result(spec, mode, port, False, "N/A", f"KV pool启动失败: {pool_detail}", 0.0, spec.note, cdir)
            print(f"[失败] {spec.label}: KV pool启动失败: {pool_detail}")
            return False
        env.update(pool_env)
    cmd = build_launch_cmd(spec, mode, model_path, port, tp, max_num_batched_tokens, max_num_seqs, max_model_len)
    with open(os.path.join(cdir, "launch_cmd.txt"), "w", encoding="utf-8") as f:
        f.write(
            " ".join(cmd)
            + "\n\n[env diff]\n"
            + "\n".join(
                f"{k}={v}"
                for k, v in sorted(env.items())
                if k not in os.environ or str(env[k]) != str(os.environ.get(k))
            )
        )
    print("[启动命令]", " ".join(cmd[:6]), "...", " ".join(cmd[-4:]))
    print(f"[日志目录] {cdir}")
    start = time.time()
    with open(log_path, "w", encoding="utf-8") as logf:
        proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    startup_ok = False
    evidence = ""
    quality = "N/A"
    try:
        ok, detail = wait_for_server(port, startup_timeout, log_path, proc)
        if ok:
            startup_ok = True
            evidence = "服务就绪"
        else:
            # Startup failure/timeout: pull the key error from the log.
            evidence = extract_fatal(log_path) or detail or "超时/未就绪"
            startup_ok = False
        if startup_ok:
            all_ok, results = run_test_scenarios(port, tag, spec=spec, scenario=scenario)
            if all_ok:
                quality, evidence = aggregate_verdicts(results)
            else:
                quality = "FAIL"
                evidence = aggregate_verdicts(results)[1]
            with open(os.path.join(cdir, "scenario_summary.txt"), "w", encoding="utf-8") as f:
                for name, v, ev in results:
                    f.write(f"[{name}] {v}: {ev}\n")
    finally:
        elapsed = time.time() - start
        kill_server(proc, port)
        # Stop the KV pool after vllm (mooncake_master holds no NPU HBM, only ports/CPU).
        if pool_proc is not None:
            stop_kv_pool(pool_proc)
    append_result(spec, mode, port, startup_ok, quality, evidence, elapsed, spec.note, cdir)
    return startup_ok


def extract_fatal(log_path: str) -> str:
    """Extract fatal error messages from a log."""
    try:
        with open(log_path, encoding="utf-8", errors="ignore") as f:
            content = f.read()
    except Exception:
        return ""
    patterns = [
        r"Error[^\n]*",
        r"AssertionError[^\n]*",
        r"ValueError[^\n]*",
        r"RuntimeError[^\n]*",
        r"raise [^\n]*",
        r"NotImplementedError[^\n]*",
    ]
    hits = []
    for p in patterns:
        for m in re.finditer(p, content):
            hits.append(m.group(0).strip()[:200])
    if hits:
        return " | ".join(hits[:4])
    return ""


def main():
    ap = argparse.ArgumentParser(description="xlite × vllm-ascend 特性交互验证")
    ap.add_argument("--feature", required=True, choices=list(FEATURES.keys()))
    ap.add_argument("--xlite-mode", required=True, choices=["xlite_decode_only", "xlite_full_mode", "none"])
    ap.add_argument("--port", type=int, default=8055)
    ap.add_argument("--model", default=MODEL_DEFAULT)
    ap.add_argument("--tp", type=int, default=16)
    ap.add_argument("--max-num-batched-tokens", type=int, default=8192)
    ap.add_argument("--max-num-seqs", type=int, default=32)
    ap.add_argument("--max-model-len", type=int, default=20480)
    ap.add_argument(
        "--startup-timeout", type=int, default=1500, help="服务启动超时(秒), GLM-5-w8a8 16卡加载较慢, 默认25分钟"
    )
    ap.add_argument("--scenario", default=None, help="只跑指定场景(如 multi_batch); 默认跑全部场景")
    args = ap.parse_args()
    spec = FEATURES[args.feature]
    ok = run_case(
        spec,
        args.xlite_mode,
        args.port,
        args.model,
        args.tp,
        args.max_num_batched_tokens,
        args.max_num_seqs,
        args.max_model_len,
        args.startup_timeout,
        args.scenario,
    )
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
