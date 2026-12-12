#!/usr/bin/env python3
"""
xlite daily automated benchmark bot.

Steps:
1. pull the latest code
2. build the project wheel
3. run the benchmark scripts
4. parse the reports and compare against the baseline
5. detect performance degradations above the threshold
6. send a group notification

Pull, build, and benchmarks all run in a single container; code is pulled from the
remote repo into /workspaces/code/opencode/GVirt.

Usage:
    python3 daily_benchmark_bot.py --online-models moe --receiver "927280411401503971"

    Options:
    --skip-pull: skip the code pull
    --skip-build: skip the build
    --receiver: receiver ID, default 927280411401503971
    --threshold: online degradation threshold, default 0.05 (5%)
    --offline-threshold: offline bench degradation threshold, default 0.025 (2.5%)
    --env-type: environment type (blue/yellow), default yellow
               - yellow: requires `source /home/env.sh`
               - blue: no source needed
    --compare-ttft: compare TTFT metrics (off by default)
    --compare-tpot-p99: compare TPOT P99 metrics (off by default)
    --online-models: online model type (atomics moe/moe_quant/moe_quant_a3/glm5_2_dummy/
                     glm53_flash_dummy/deepseek_v4_1_dummy, presets moe_mix/quant/all, or a
                     comma list like moe,glm5_2_dummy), default moe
    --offline-models: comma-separated offline bench models (e.g. glm5_w8a8,glm53_flash_w8a8,
                      deepseek_v4_w8a8); defaults to all

Exit codes:
    0 - success, no degradation, all scenarios completed
    1 - execution failure (pull/build/install failure, crashed phase, missing comparison
        reports, or failed scenarios such as services down / bench errors -- these also
        trigger a separate warning notification)
    2 - success with detected degradation (only possible when all scenarios completed)

Paths:
    PROJECT_ROOT = /workspaces/code/opencode/GVirt
    REPORT_DIR = /home/daily_reports
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from daily_bot_utils import (
    # path constants
    E2E_DIR,
    XLITE_DIR,
    build_project,
    # environment detection
    detect_model_device,
    get_last_release_tag,
    # version info
    get_vllm_ascend_version,
    # xlite lib path
    get_xlite_lib_path,
    get_xlite_version,
    install_wheel,
    load_metrics_json,
    log_error,
    # logging helpers
    log_info,
    log_success,
    log_warning,
    move_log_file,
    # pull & build
    pull_latest_code,
    # metrics storage
    save_metrics_json,
    # notification
    send_notification,
    # config
    set_env_type,
    set_machine_ip,
    setup_logging,
    should_disable_xccl,
)

# ====================== local config ======================
# Host-side path (reports are consumed outside the container).
REPORT_DIR = Path("/home/daily_reports")

DEGRADATION_THRESHOLD = 0.05
# Offline bench is less noisy and more degradation-sensitive, so its threshold is tighter than the online 5%.
OFFLINE_DEGRADATION_THRESHOLD = 0.025
COMPARE_TTFT_METRICS = True
COMPARE_TPOT_P99_METRICS = False

# ====================== offline bench config ======================
# run.sh bench mode: trimmed layer count, performance-only, compared against a baseline; flow mirrors the online test.


@dataclass(frozen=True)
class OfflineModelConfig:
    """Configuration for one offline bench model.

    Attributes:
        model_name: filename token (offline_bench_<model_name>_...), must match \\w+ with no
            separators; equals the <model_name> in run.sh's run_<model_name> and is the report
            grouping key.
        run_func: model function name in run.sh, e.g. "run_glm5_w8a8" -> env["MODEL"].
        n_layers: layer count to trim to (-> XLITE_N_LAYERS); performance only, no accuracy.
        ckpt_dir: checkpoint dir name (subdirectory of models_base_path).
        ckpt_env_var: checkpoint env var read by the run.sh function (e.g. XLITE_GLM5_W8A8_CKPT).
        scenarios: model-specific scenario list (in, out, bs); may include combos absent from
            the global OFFLINE_BENCH_SCENARIOS (e.g. bs=8 instead of bs=16 on 8-card hosts);
            None falls back to the global list. Memory-constrained models use it to skip
            scenarios that don't fit -- execution and failure checks both follow this list.
    """

    model_name: str
    run_func: str
    n_layers: int
    ckpt_dir: str
    ckpt_env_var: str
    scenarios: list[tuple[int, int, int]] | None = None


def model_scenarios(cfg: OfflineModelConfig) -> list[tuple[int, int, int]]:
    """Effective scenarios for a model: its own list if set, else the global OFFLINE_BENCH_SCENARIOS."""
    return cfg.scenarios if cfg.scenarios is not None else OFFLINE_BENCH_SCENARIOS


# glm5_w8a8's model_name/n_layers are coupled to existing baseline report filenames; changing them breaks baseline matching.
OFFLINE_BENCH_MODELS: list[OfflineModelConfig] = [
    OfflineModelConfig(
        model_name="glm5_w8a8",
        run_func="run_glm5_w8a8",
        n_layers=8,
        ckpt_dir="GLM-5.1-w8a8",
        ckpt_env_var="XLITE_GLM5_W8A8_CKPT",
    ),
    OfflineModelConfig(
        model_name="glm53_flash_w8a8",
        run_func="run_glm53_flash_w8a8",
        n_layers=11,
        ckpt_dir="GLM-5.3-Flash-w8a8",
        ckpt_env_var="XLITE_GLM53_FLASH_W8A8_CKPT",
    ),
    OfflineModelConfig(
        model_name="deepseek_v4_w8a8",
        run_func="run_deepseek_v4_w8a8",
        n_layers=10,
        ckpt_dir="DeepSeek-V4-Flash-w8a8-mtp",
        ckpt_env_var="XLITE_DEEPSEEK_V4_W8A8_CKPT",
    ),
    OfflineModelConfig(
        model_name="deepseek_v4_1_w8a8",
        run_func="run_deepseek_v4_1_w8a8",
        n_layers=7,
        ckpt_dir="DeepSeek-V4.1-Flash-1017-w8a8",
        ckpt_env_var="XLITE_DEEPSEEK_V4_1_W8A8_CKPT",
        scenarios=[
            (512, 512, 1),
            (512, 512, 16),
            (3584, 1536, 1),
            (3584, 1536, 8),
            (8192, 1024, 1),
            (16384, 1536, 1),
            (32768, 3072, 1),
            (512, 1, 1),
            (512, 1, 16),
            (3584, 1, 1),
            (3584, 1, 8),
            (8192, 1, 1),
            (16384, 1, 1),
            (32768, 1, 1),
        ],
    ),
]
# O(1) lookup of n_layers/iters metadata by the model_name parsed from filenames.
OFFLINE_MODEL_CONFIG_MAP: dict[str, OfflineModelConfig] = {c.model_name: c for c in OFFLINE_BENCH_MODELS}
# NPU id list (its length is the card count); moe_ep_size must equal it.
OFFLINE_BENCH_NPUS = "0,1,2,3,4,5,6,7"
OFFLINE_BENCH_MOE_EP_SIZE = 8
OFFLINE_BENCH_ITERS = 10
# Scenario tuple: (input_len, output_len, batch_size)
# output_len==1 marks a prefill scenario.
OFFLINE_BENCH_SCENARIOS = [
    (512, 512, 1),
    (512, 512, 16),
    (512, 512, 32),
    (512, 512, 48),
    (512, 512, 64),
    (3584, 1536, 1),
    (3584, 1536, 16),
    (8192, 1024, 1),
    (16384, 1536, 1),
    (32768, 3072, 1),
    (73728, 8192, 1),
    (512, 1, 1),
    (512, 1, 16),
    (512, 1, 32),
    (512, 1, 48),
    (512, 1, 64),
    (3584, 1, 1),
    (3584, 1, 16),
    (8192, 1, 1),
    (16384, 1, 1),
    (32768, 1, 1),
    (73728, 1, 1),
]


# ====================== online benchmark execution ======================
def update_model_paths(device: str) -> bool:
    """
    Rewrite model paths in online_server_compare.sh to the given device.

    Args:
        device: device name (e.g. 'nvme0n1', 'sdb')

    Returns:
        True on success, False on failure.
    """
    script_path = E2E_DIR / "online_server_compare.sh"

    try:
        content = script_path.read_text(encoding="utf-8")

        # Device-name substitution: /mnt/nvme0n1/models/... -> /mnt/{device}/models/...
        updated = re.sub(r"/mnt/\w+/models/", f"/mnt/{device}/models/", content)

        if updated != content:
            script_path.write_text(updated, encoding="utf-8")
            log_success(f"已更新模型路径为 /mnt/{device}/models/")
        else:
            log_info("模型路径无需更新")

        return True
    except Exception as e:
        log_error(f"更新模型路径失败: {e}")
        return False


def run_benchmark(model_type: str = "moe", report_subdir: Path | None = None) -> Path | None:
    """
    Run the online benchmark script.

    Args:
        model_type: model type (atomics moe/moe_quant/moe_quant_a3/glm5_2_dummy/glm53_flash_dummy/
            deepseek_v4_1_dummy, presets moe_mix/quant/all, or a comma list like
            moe,glm5_2_dummy); passed through verbatim to online_server_compare.sh
        report_subdir: report dir; reused when given, else created as <version>-<date>.

    Returns:
        The report dir, or None on failure. Results land under daily_reports/YYYYMMDD/.
    """
    log_info(f"开始执行基准测试 (模型类型: {model_type})...")

    device = detect_model_device()
    if device:
        update_model_paths(device)
    else:
        log_warning("使用脚本中默认的模型路径")

    if report_subdir is None:
        current_version = get_xlite_version()
        current_date = datetime.now().strftime("%Y%m%d")
        report_subdir = REPORT_DIR / f"xlite-{current_version}-{current_date}"
    report_subdir.mkdir(parents=True, exist_ok=True)

    move_log_file(report_subdir)

    try:
        env = os.environ.copy()
        env["MAIN_OUTPUT_DIR_OVERRIDE"] = str(report_subdir)

        if should_disable_xccl():
            env["XLITE_DISABLE_XCCL"] = "True"

        # online_server_compare.sh runs long and needs live service/progress output, so stream line-by-line instead of capture.
        online_log = report_subdir / "online_server_compare.log"
        log_info(f"在线压测日志: {online_log}")
        with (
            open(online_log, "w", encoding="utf-8") as logf,
            subprocess.Popen(
                ["bash", "online_server_compare.sh", model_type],
                cwd=E2E_DIR,
                env=env,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                bufsize=1,
            ) as proc,
        ):
            assert proc.stdout is not None  # stdout=PIPE guarantees non-None
            for line in proc.stdout:
                print(line, end="", flush=True)
                logf.write(line)
                logf.flush()
            returncode = proc.wait()

        if returncode != 0:
            log_error(f"基准测试执行失败 (返回码 {returncode})，详见: {online_log}")
            return None

        log_success("基准测试执行完成!")
        return report_subdir

    except Exception as e:
        log_error(f"基准测试执行异常: {e}")
        return None


# ====================== offline bench execution ======================
def run_offline_bench(
    report_subdir: Path | None = None,
    models: list[OfflineModelConfig] | None = None,
) -> Path | None:
    """
    Run the offline bench tests (run.sh bench mode).

    For each model in models, run bench mode with its trimmed layer count (performance only)
    and record per-scenario metrics for baseline comparison. Defaults to all
    OFFLINE_BENCH_MODELS.

    Args:
        report_subdir: report dir; reused when given, else created as <version>-<date>.
        models: offline model configs to run, default all OFFLINE_BENCH_MODELS.

    Returns:
        The report dir, or None on failure.

    Each scenario's full stdout is saved as offline_bench_<model>_<scenario>_<date>.log for
    parse_offline_bench_report; models iterate outer, scenarios inner, all sharing one report
    dir distinguished by the <model> filename segment.
    """
    if models is None:
        models = OFFLINE_BENCH_MODELS
    model_names = [c.model_name for c in models]
    log_info(
        f"开始执行离线 bench 测试 (模型: {', '.join(model_names)}, "
        f"场景数/模型见逐模型日志, 默认 {len(OFFLINE_BENCH_SCENARIOS)})..."
    )

    device = detect_model_device()
    if device:
        models_base_path = f"/mnt/{device}/models"
        log_info(f"模型路径: {models_base_path}")
    else:
        models_base_path = "/mnt/nvme0n1/models"
        log_warning(f"未检测到模型设备，使用默认路径: {models_base_path}")

    # When reusing a dir, extract current_date from its name so log filenames carry the same date.
    if report_subdir is None:
        current_version = get_xlite_version()
        current_date = datetime.now().strftime("%Y%m%d")
        report_subdir = REPORT_DIR / f"xlite-{current_version}-{current_date}"
    else:
        match = re.search(r"(\d{8})$", str(report_subdir))
        current_date = match.group(1) if match else datetime.now().strftime("%Y%m%d")
    report_subdir.mkdir(parents=True, exist_ok=True)

    move_log_file(report_subdir)

    # The site-packages PYTHONPATH prefix depends only on the environment (cwd/lib paths), not the model; build once, reuse.
    xlite_lib_path = get_xlite_lib_path()
    base_pythonpath: str | None = None
    if xlite_lib_path and xlite_lib_path.exists():
        site_packages_dir = str(xlite_lib_path.parent)
        existing_pp = os.environ.get("PYTHONPATH", "")
        base_pythonpath = (
            f"{site_packages_dir}:{XLITE_DIR}:{existing_pp}" if existing_pp else f"{site_packages_dir}:{XLITE_DIR}"
        )

    try:
        # run.sh cds to the repo root itself, so launch it with cwd=XLITE_DIR.
        for cfg in models:
            scenarios = model_scenarios(cfg)
            log_info(
                f"离线 bench 模型: {cfg.model_name} (run_func={cfg.run_func}, "
                f"n_layers={cfg.n_layers}, ckpt={cfg.ckpt_dir}, 场景数: {len(scenarios)})"
            )
            for input_len, output_len, bs in scenarios:
                scenario_tag = f"in{input_len}_out{output_len}_bs{bs}"
                log_file = report_subdir / f"offline_bench_{cfg.model_name}_{scenario_tag}_{current_date}.log"
                log_info(
                    f"执行离线 bench: {cfg.model_name} in={input_len} out={output_len} bs={bs} "
                    f"(iters={OFFLINE_BENCH_ITERS}) -> {log_file.name}"
                )

                env = os.environ.copy()
                env["XLITE_N_LAYERS"] = str(cfg.n_layers)
                if base_pythonpath is not None:
                    # Prepend site-packages: the repo-root xlite/ source tree would shadow the installed wheel
                    # (incl. _C); keep XLITE_DIR later so the tests package stays importable.
                    env["PYTHONPATH"] = base_pythonpath
                env["XLITE_NPUS"] = OFFLINE_BENCH_NPUS  # -> ASCEND_RT_VISIBLE_DEVICES
                env["XLITE_MOE_EP_SIZE"] = str(OFFLINE_BENCH_MOE_EP_SIZE)  # must equal the card count
                env[cfg.ckpt_env_var] = cfg.ckpt_dir
                env["RUN_MODE"] = "bench"
                env["MODEL"] = cfg.run_func
                env["BENCH_IT"] = str(OFFLINE_BENCH_ITERS)
                env["BENCH_BS"] = str(bs)
                env["BENCH_N1"] = str(input_len)
                env["BENCH_N2"] = str(output_len)
                if should_disable_xccl():
                    env["XLITE_DISABLE_XCCL"] = "True"

                result = subprocess.run(
                    ["bash", "tests/run.sh", models_base_path],
                    cwd=str(XLITE_DIR),
                    env=env,
                    capture_output=True,
                    text=True,
                )

                # The full stdout (config prints + Iter lines) is parsed later, so persist it all.
                log_file.write_text(result.stdout, encoding="utf-8")

                if result.returncode != 0:
                    log_error(
                        f"离线 bench {cfg.model_name} 场景 {scenario_tag} 执行失败 "
                        f"(返回码 {result.returncode}): {result.stderr[-500:]}"
                    )
                    continue

                # OOM guard: torchrun swallows OOM's SIGTERM(-15) yet exits 0, so require a 'tokens/s' line for success.
                if "tokens/s" not in result.stdout:
                    err_tail = (result.stderr or "")[-800:]
                    log_error(
                        f"离线 bench {cfg.model_name} 场景 {scenario_tag} 未产出有效结果 "
                        f"(返回码 {result.returncode} 但日志无 'tokens/s' 行, 疑似 OOM/崩溃):\n{err_tail}"
                    )
                    continue

                log_success(f"离线 bench {cfg.model_name} 场景 {scenario_tag} 执行完成!")

        log_success("离线 bench 测试执行完成!")
        return report_subdir

    except Exception as e:
        log_error(f"离线 bench 测试执行异常: {e}")
        return None


# ====================== offline bench report parsing ======================
def parse_offline_bench_report(report_path: Path, model_name: str | None = None) -> dict:
    """
    Parse an offline bench report file (stdout of run.sh bench mode).

    Returns a metrics dict (model/input_len/output_len/batch_size from the filename, the rest
    from Iter lines). The warmup round is dropped; total_ms / decode_tps / step_latency_ms are
    arithmetic means over the remaining rounds; generated_tokens is stable across rounds and
    taken from the last one. decode_tps: prefill (output_len==1) reads the log's avg field
    (prefilled/time), decode reads tokens/s (generated/time).

    Args:
        report_path: report file path.
        model_name: explicit model name overriding the filename-derived one; usually empty.
    """
    # n_layers/iters are report metadata (not compared), backfilled from the filename via
    # OFFLINE_MODEL_CONFIG_MAP; unknown models are left empty.
    name_match = re.search(r"offline_bench_(\w+)_in(\d+)_out(\d+)_bs(\d+)", report_path.name)
    derived_model = name_match.group(1) if name_match else ""
    effective_model = model_name or derived_model
    cfg = OFFLINE_MODEL_CONFIG_MAP.get(effective_model) if effective_model else None
    metrics = {
        "model": effective_model,
        "timestamp": "",
        "batch_size": None,
        "input_len": None,
        "output_len": None,
        "n_layers": cfg.n_layers if cfg else None,
        "iters": OFFLINE_BENCH_ITERS,
        "decode_tps": None,
        "step_latency_ms": None,
        "total_ms": None,
    }

    if not report_path.exists():
        return metrics

    content = report_path.read_text(encoding="utf-8")
    metrics["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Filename format: offline_bench_<model>_in<input>_out<output>_bs<bs>_<date>.log
    if name_match:
        metrics["input_len"] = int(name_match.group(2))
        metrics["output_len"] = int(name_match.group(3))
        metrics["batch_size"] = int(name_match.group(4))

    # Iter line: "Iter X/Y: ... generated N tokens in D.DD ms. avg: A.AA | B.BB tokens/s @ C.CC ms step bs: D"
    # g1=generated g2=total_ms g3=avg(prefill) g4=tokens/s(decode) g5=step; .*? tolerates DP's (~... agg)
    iter_pattern = re.compile(
        r"Iter \d+/\d+:.*?generated (\d+).*?tokens in ([\d.]+) ms\."
        r".*?avg: ([\d.]+).*?([\d.]+) tokens/s.*?@ ([\d.]+) ms step bs: (\d+)"
    )
    rounds = list(iter_pattern.finditer(content))

    # Drop the warmup round and average the rest; a single round degrades to that round.
    if rounds:
        stable = rounds[1:] if len(rounds) > 1 else rounds
        metrics["generated_tokens"] = int(rounds[-1].group(1))  # stable across rounds; take the last
        metrics["total_ms"] = sum(float(m.group(2)) for m in stable) / len(stable)
        # prefill (output_len==1) uses avg (g3); decode uses tokens/s (g4).
        tps_group = 3 if metrics.get("output_len") == 1 else 4
        metrics["decode_tps"] = sum(float(m.group(tps_group)) for m in stable) / len(stable)
        metrics["step_latency_ms"] = sum(float(m.group(5)) for m in stable) / len(stable)

    return metrics


# ====================== offline bench comparison ======================
def compare_offline_metrics(current: dict, baseline: dict) -> dict:
    """
    Compare offline bench metrics against the baseline.

    Returns a row_changes-style result (aligned with compare_metrics). decode_tps is
    higher-is-better, step_latency_ms / total_ms lower-is-better; changes beyond
    OFFLINE_DEGRADATION_THRESHOLD count as degradation/improvement (separate from the online
    DEGRADATION_THRESHOLD).
    """
    comparison = {
        "date_current": current.get("timestamp", ""),
        "date_baseline": baseline.get("timestamp", ""),
        "model": current.get("model", ""),
        "row_changes": [],
        # Keep scenario fields so error paths (baseline present but no decode_tps/step_latency_ms)
        # stay attributable in the notification; without them every scenario renders as N/A.
        "input_len": current.get("input_len"),
        "output_len": current.get("output_len"),
        "batch_size": current.get("batch_size"),
    }

    if not baseline.get("decode_tps") and not baseline.get("step_latency_ms"):
        comparison["error"] = "缺少基线对比数据"
        return comparison

    changes = {}
    # decode_tps: higher is better.
    for metric in ["decode_tps", "step_latency_ms", "total_ms"]:
        current_val = current.get(metric)
        baseline_val = baseline.get(metric)

        if current_val is None or baseline_val is None or baseline_val == 0:
            changes[metric] = {
                "current": current_val,
                "baseline": baseline_val,
                "change_ratio": None,
                "is_degradation": False,
                "is_improvement": False,
            }
            continue

        change_ratio = (current_val - baseline_val) / baseline_val
        if metric == "decode_tps":
            is_degradation = change_ratio < -OFFLINE_DEGRADATION_THRESHOLD
            is_improvement = change_ratio > OFFLINE_DEGRADATION_THRESHOLD
        else:
            # Latency metrics: lower is better.
            is_degradation = change_ratio > OFFLINE_DEGRADATION_THRESHOLD
            is_improvement = change_ratio < -OFFLINE_DEGRADATION_THRESHOLD

        changes[metric] = {
            "current": current_val,
            "baseline": baseline_val,
            "change_ratio": change_ratio,
            "is_degradation": is_degradation,
            "is_improvement": is_improvement,
        }

    has_significant_change = any(c.get("is_degradation") or c.get("is_improvement") for c in changes.values())
    if has_significant_change:
        comparison["row_changes"].append(
            {
                "concurrency": current.get("batch_size"),
                "service": "prefill" if current.get("output_len") == 1 else "decode",
                "input_len": current.get("input_len"),
                "output_len": current.get("output_len"),
                "changes": changes,
            }
        )

    return comparison


# ====================== offline bench baseline lookup ======================
def get_previous_offline_report(
    input_len: int, output_len: int, batch_size: int, model_name: str
) -> tuple[Path | None, str | None]:
    """
    Locate the baseline report for a given offline bench scenario.

    Args:
        input_len: input length
        output_len: output length
        batch_size: batch size
        model_name: model name (the filename <model> segment); baselines are keyed by the
            (model, in, out, bs) quadruple

    Returns:
        (report path, version), or (None, None) when absent.

    Baseline dir: xlite-{release_tag} (no date, e.g. xlite-0.2.0rc0) -- keyed by the latest
    release tag so it stays stable across all dev builds between two tags and every daily
    build compares against the same baseline. Current dir: xlite-{dev_version}-{date}.
    """
    baseline_version = get_last_release_tag()

    if baseline_version == "unknown":
        log_warning("无法获取基线版本号")
        return None, None

    baseline_version_dir = REPORT_DIR / f"xlite-{baseline_version}"
    if not baseline_version_dir.exists():
        log_warning(f"基线目录不存在: {baseline_version_dir}")
        return None, baseline_version

    pattern = f"offline_bench_{model_name}_in{input_len}_out{output_len}_bs{batch_size}_*.log"
    reports = list(baseline_version_dir.glob(pattern))
    if reports:
        return reports[0], baseline_version

    log_warning(f"基线目录中未找到离线 bench 场景 {model_name} in={input_len} out={output_len} bs={batch_size} 的报告")
    return None, baseline_version


# ====================== offline bench report generation ======================
def generate_offline_report(
    model_name: str,
    comparisons: list[dict],
    report_dir: Path | None = None,
    model_index: int = 0,
    total_models: int = 1,
) -> str:
    """
    Build the offline bench report for one model.

    Args:
        model_name: model name
        comparisons: comparison dicts for this model
        report_dir: report output directory
        model_index: 0-based model index
        total_models: total number of models

    Returns:
        The formatted report string.
    """
    lines = []

    vllm_ascend_version = get_vllm_ascend_version()
    xlite_version = get_xlite_version()
    baseline_info = get_baseline_info()

    current_date = "unknown"
    if report_dir:
        match = re.search(r"xlite-[\w.\+]+-(\d{8})$", str(report_dir))
        if match:
            current_date = match.group(1)

    lines.append(
        f'<font color="blue"><b>xlite {current_date} 离线 bench 性能测试报告 '
        f"[{model_index + 1}/{total_models}]</b></font>"
    )
    lines.append("")

    total_rows_with_change = 0
    total_degradations = 0
    total_improvements = 0
    # prev-day totals (informational, counted separately from the baseline).
    prev_day_total_degradations = 0
    prev_day_total_improvements = 0
    prev_day_date_label = None  # prev-day date of any scenario (same dir, one date)

    offline_metrics_order = ["decode_tps", "step_latency_ms", "total_ms"]
    offline_table_header = " | 场景 | throughput(tokens/s) | step latency(ms) | total(ms) |"
    offline_table_sep = " |------|------|------|------|"

    detail_lines = []
    scenario_idx = 0
    for comparison in comparisons:
        row_changes = comparison.get("row_changes", [])
        prev_day = comparison.get("prev_day") or {}
        prev_day_rows = prev_day.get("row_changes", [])
        # Detail gate: baseline or prev-day changes, or a baseline error (e.g. missing baseline data).
        if row_changes or comparison.get("error") or prev_day_rows:
            scenario_idx += 1
            input_len = comparison.get("input_len", "N/A")
            output_len = comparison.get("output_len", "N/A")
            bs = comparison.get("batch_size", "N/A")

            if comparison.get("error"):
                # Error rows carry no row_changes; render the comparison's own scenario fields.
                detail_lines.append(f"{scenario_idx}. in={input_len} out={output_len} bs={bs}")
                detail_lines.append(f"  ⚠️  {comparison['error']}")
            elif row_changes:
                for row in row_changes:
                    service = row["service"]
                    concurrency = row["concurrency"]
                    changes = row["changes"]
                    row_input_len = row.get("input_len")
                    row_output_len = row.get("output_len")

                    detail_lines.append(
                        f"{scenario_idx}. {service} in={row_input_len} out={row_output_len} bs={concurrency}"
                    )
                    detail_lines.append(f"  {offline_table_header.strip()}")
                    detail_lines.append(f"  {offline_table_sep.strip()}")

                    total_degradations += sum(1 for c in changes.values() if c.get("is_degradation"))
                    total_improvements += sum(1 for c in changes.values() if c.get("is_improvement"))
                    total_rows_with_change += 1
                    cells = _render_metric_cells(changes, offline_metrics_order, _format_offline_change_value)
                    detail_lines.append(f"  | {service} bs={concurrency} | {' | '.join(cells)} |")
            else:
                # No baseline change/error: still print the scenario title so the prev-day block below has a parent.
                detail_lines.append(f"{scenario_idx}. in={input_len} out={output_len} bs={bs}")

            # prev-day detail (informational)
            if prev_day.get("date"):
                prev_day_date_label = prev_day["date"]
            # date may be None (no prev-day dir); `or` avoids rendering "(None)".
            prev_day_label = prev_day.get("date") or "unknown"
            detail_lines.append(f"  ↳ 与前一天({prev_day_label})对比:")
            if prev_day.get("error"):
                detail_lines.append(f"    ⚠️  {prev_day['error']}")
            elif prev_day_rows:
                for prow in prev_day_rows:
                    pservice = prow["service"]
                    pconcurrency = prow["concurrency"]
                    pchanges = prow["changes"]
                    prev_day_total_degradations += sum(1 for c in pchanges.values() if c.get("is_degradation"))
                    prev_day_total_improvements += sum(1 for c in pchanges.values() if c.get("is_improvement"))
                    detail_lines.append(f"    {offline_table_header.strip()}")
                    detail_lines.append(f"    {offline_table_sep.strip()}")
                    cells = _render_metric_cells(pchanges, offline_metrics_order, _format_offline_change_value)
                    detail_lines.append(f"    | {pservice} bs={pconcurrency} | {' | '.join(cells)} |")
            else:
                detail_lines.append("    无显著变化")
            detail_lines.append("")

    status_icon = "⚠️" if total_degradations > 0 else "✅"
    if total_degradations > 0:
        status_text = f"发现性能劣化(超过{OFFLINE_DEGRADATION_THRESHOLD * 100:.1f}%阈值)，请关注！"
    elif total_improvements > 0:
        status_text = "发现性能优化"
    else:
        status_text = "性能正常，无劣化"

    ip_address = os.environ.get("MACHINE_IP", "")
    report_path = f"{ip_address}:{report_dir}" if report_dir else ""

    lines.append(
        f'📊 <font color="blue"><b>{model_name}</b></font> 离线 bench 性能统计: '
        f"<b>劣化项: {total_degradations} | 提升项: {total_improvements}</b>"
    )
    lines.append(f"【当前版本】 vllm-ascend 版本: {vllm_ascend_version}, xlite 版本: {xlite_version}")
    lines.append(
        f"【对比基线】 vllm-ascend 版本: {baseline_info['vllm_ascend_version']}, xlite 版本: {baseline_info['version']}"
    )
    lines.append(f"{status_icon} {status_text}")
    # prev-day totals (informational; never affect status_icon/exit code).
    prev_day_label = prev_day_date_label or "unknown"
    lines.append(
        f"↳ 与前一天({prev_day_label})对比: 劣化项: {prev_day_total_degradations} | 提升项: {prev_day_total_improvements}"
    )

    if report_path:
        lines.append(f"报告保存路径: {report_path}")
        lines.append("")

    # Include details only on anomalies/improvements or missing-baseline/prev-day errors.
    has_error = any(c.get("error") for c in comparisons)
    has_prev_day_error = any((c.get("prev_day") or {}).get("error") for c in comparisons)
    if (
        total_degradations > 0
        or total_improvements > 0
        or has_error
        or prev_day_total_degradations > 0
        or prev_day_total_improvements > 0
        or has_prev_day_error
    ):
        lines.extend(detail_lines)

    return "\n".join(lines)


# ====================== report parsing ======================
def parse_benchmark_report(report_path: Path) -> dict:
    """
    Parse an online benchmark report file.

    Args:
        report_path: report file path

    Returns:
        Parsed metrics dict:
        {
            "model": "model name",
            "timestamp": "report generation time",
            "scenarios": [
                {
                    "concurrency": concurrency,
                    "baseline": {"ttft_avg": ..., "qps": ..., ...},
                    "xlite_full": {...},
                    "xlite_decode_only": {...}
                },
                ...
            ]
        }

    Metrics parsed: TTFT (time to first token), TPOT (time per output token), QPS (requests
    per second), and output speed (tokens per second).
    """
    metrics = {"model": "", "timestamp": "", "scenarios": []}

    if not report_path.exists():
        return metrics

    content = report_path.read_text(encoding="utf-8")

    model_match = re.search(r"## (.+?) TPS", content)
    if model_match:
        metrics["model"] = model_match.group(1).strip()

    time_match = re.search(r"Report Generated Time: (.+)", content)
    if time_match:
        metrics["timestamp"] = time_match.group(1).strip()

    # Row format: | concurrency | item_type | ttft_avg | ttft_p99 | tpot_avg | tpot_p99 | qps | output_speed |
    table_pattern = re.compile(
        r"\|\s*(\d+)\s*\|\s*(baseline-aclgraph|xlite-full|xlite-decode-only|diff1|diff2)\s*\|"
        r"\s*([\d.]+|N/A)\s*\|\s*([\d.]+|N/A)\s*\|\s*([\d.]+|N/A)\s*\|\s*([\d.]+|N/A)\s*\|"
        r"\s*([\d.]+|N/A)\s*\|\s*([\d.]+|N/A)\s*\|"
    )

    current_scenario = None
    for match in table_pattern.finditer(content):
        concurrency = int(match.group(1))
        item_type = match.group(2)
        ttft_avg = match.group(3)
        ttft_p99 = match.group(4)
        tpot_avg = match.group(5)
        tpot_p99 = match.group(6)
        qps = match.group(7)
        output_speed = match.group(8)

        if item_type in ["baseline-aclgraph", "xlite-full", "xlite-decode-only"]:
            if current_scenario is None or current_scenario["concurrency"] != concurrency:
                if current_scenario:
                    metrics["scenarios"].append(current_scenario)
                current_scenario = {
                    "concurrency": concurrency,
                    "baseline": {},
                    "xlite_full": {},
                    "xlite_decode_only": {},
                }

            def safe_float(val):
                try:
                    return float(val) if val != "N/A" else None
                except Exception:
                    return None

            data = {
                "ttft_avg": safe_float(ttft_avg),
                "ttft_p99": safe_float(ttft_p99),
                "tpot_avg": safe_float(tpot_avg),
                "tpot_p99": safe_float(tpot_p99),
                "qps": safe_float(qps),
                "output_speed": safe_float(output_speed),
            }

            if item_type == "baseline-aclgraph":
                current_scenario["baseline"] = data
            elif item_type == "xlite-full":
                current_scenario["xlite_full"] = data
            elif item_type == "xlite-decode-only":
                current_scenario["xlite_decode_only"] = data

    if current_scenario:
        metrics["scenarios"].append(current_scenario)

    return metrics


# ====================== performance comparison ======================
def compare_metrics(current: dict, baseline: dict) -> dict:
    """
    Compare current metrics against the baseline.

    Args:
        current: current metrics
        baseline: baseline metrics

    Returns:
        Comparison dict:
        {
            "date_current": "current test time",
            "date_baseline": "baseline test time",
            "model": "model name",
            "input_len": input length,
            "output_len": output length,
            "row_changes": [...]  # list of changed rows
        }

    QPS and output speed: a drop beyond the threshold is degradation. TTFT and TPOT
    (latencies): a rise beyond the threshold is degradation. A row is recorded whole
    whenever any single metric crosses the threshold.
    """
    comparison = {
        "date_current": current.get("timestamp", ""),
        "date_baseline": baseline.get("timestamp", ""),
        "model": current.get("model", ""),
        "input_len": current.get("input_len", "N/A"),
        "output_len": current.get("output_len", "N/A"),
        "row_changes": [],
    }

    if not current.get("scenarios") or not baseline.get("scenarios"):
        comparison["error"] = "缺少对比数据"
        return comparison

    current_scenarios = {s["concurrency"]: s for s in current["scenarios"]}
    baseline_scenarios = {s["concurrency"]: s for s in baseline["scenarios"]}

    for concurrency, current_scenario in current_scenarios.items():
        if concurrency not in baseline_scenarios:
            continue

        baseline_scenario = baseline_scenarios[concurrency]

        for service_type in ["xlite_full", "xlite_decode_only"]:
            service_name = "full" if service_type == "xlite_full" else "decode-only"

            current_data = current_scenario.get(service_type, {})
            baseline_data = baseline_scenario.get(service_type, {})

            has_significant_change = False
            changes = {}

            # Always compute every metric; TTFT and TPOT P99 degradation flags are config-gated.
            all_metrics = ["ttft_avg", "ttft_p99", "tpot_avg", "tpot_p99", "output_speed"]
            for metric in all_metrics:
                current_val = current_data.get(metric)
                baseline_val = baseline_data.get(metric)

                if current_val is None or baseline_val is None or baseline_val == 0:
                    changes[metric] = {
                        "current": current_val,
                        "baseline": baseline_val,
                        "change_ratio": None,
                        "is_degradation": False,
                        "is_improvement": False,
                    }
                    continue

                change_ratio = (current_val - baseline_val) / baseline_val

                # QPS/output speed: lower is degradation; TTFT/TPOT (latency): higher is degradation.
                # TTFT and TPOT P99 flags are gated by COMPARE_TTFT_METRICS / COMPARE_TPOT_P99_METRICS.
                is_ttft_metric = metric in ["ttft_avg", "ttft_p99"]
                is_tpot_p99_metric = metric == "tpot_p99"
                if metric in ["qps", "output_speed"]:
                    is_degradation = change_ratio < -DEGRADATION_THRESHOLD
                    is_improvement = change_ratio > DEGRADATION_THRESHOLD
                elif is_ttft_metric and not COMPARE_TTFT_METRICS:  # noqa: SIM114
                    is_degradation = False
                    is_improvement = False
                elif is_tpot_p99_metric and not COMPARE_TPOT_P99_METRICS:
                    is_degradation = False
                    is_improvement = False
                else:
                    is_degradation = change_ratio > DEGRADATION_THRESHOLD
                    is_improvement = change_ratio < -DEGRADATION_THRESHOLD

                changes[metric] = {
                    "current": current_val,
                    "baseline": baseline_val,
                    "change_ratio": change_ratio,
                    "is_degradation": is_degradation,
                    "is_improvement": is_improvement,
                }

                if is_degradation or is_improvement:
                    has_significant_change = True

            if has_significant_change:
                row_change = {"concurrency": concurrency, "service": service_name, "changes": changes}
                comparison["row_changes"].append(row_change)

    return comparison


# ====================== report generation ======================
def generate_model_report(
    model_name: str,
    model_comparisons: list[dict],
    report_dir: Path | None = None,
    model_index: int = 0,
    total_models: int = 1,
) -> str:
    """
    Build the online report for one model.

    Args:
        model_name: model name
        model_comparisons: comparison dicts for this model
        report_dir: report output directory
        model_index: 0-based model index
        total_models: total number of models

    Returns:
        The formatted report string (HTML-styled).
    """
    lines = []

    vllm_ascend_version = get_vllm_ascend_version()
    xlite_version = get_xlite_version()
    baseline_info = get_baseline_info()

    current_date = "unknown"
    if report_dir:
        match = re.search(r"xlite-[\w.\+]+-(\d{8})$", str(report_dir))
        if match:
            current_date = match.group(1)

    lines.append(
        f'<font color="blue"><b>xlite {current_date} 在线性能测试报告 [{model_index + 1}/{total_models}]</b></font>'
    )
    lines.append("")

    total_rows_with_change = 0
    total_degradations = 0
    total_improvements = 0
    # prev-day totals (informational, counted separately from the baseline).
    prev_day_total_degradations = 0
    prev_day_total_improvements = 0
    prev_day_date_label = None  # prev-day date of any scenario (same dir, one date)

    sorted_comparisons = sorted(model_comparisons, key=lambda x: x.get("input_len", 0))

    online_metrics_order = ["ttft_avg", "ttft_p99", "tpot_avg", "tpot_p99", "output_speed"]
    online_table_header = " | 并发 | 服务 | TTFT Avg(ms) | TTFT P99 | TPOT Avg(ms) | TPOT P99 | Throughput(toks/s) |"
    online_table_sep = " |------|------|------|------|------|------|------|"

    detail_lines = []
    scenario_idx = 0
    for comparison in sorted_comparisons:
        row_changes = comparison.get("row_changes", [])
        prev_day = comparison.get("prev_day") or {}
        prev_day_rows = prev_day.get("row_changes", [])
        # Detail gate: baseline or prev-day changes, or a baseline error (e.g. missing baseline data).
        if row_changes or comparison.get("error") or prev_day_rows:
            scenario_idx += 1
            input_len = comparison.get("input_len", "N/A")
            output_len = comparison.get("output_len", "N/A")

            detail_lines.append(f"{scenario_idx}. input={input_len}, output={output_len}")

            if comparison.get("error"):
                detail_lines.append(f"  ⚠️  {comparison['error']}")
            elif row_changes:
                # Only print the baseline table when change rows exist; an empty header
                # before the prev-day block reads as a bug.
                detail_lines.append(online_table_header)
                detail_lines.append(online_table_sep)
                for row in row_changes:
                    changes = row["changes"]
                    total_degradations += sum(1 for c in changes.values() if c.get("is_degradation"))
                    total_improvements += sum(1 for c in changes.values() if c.get("is_improvement"))
                    total_rows_with_change += 1
                    cells = _render_metric_cells(changes, online_metrics_order, _format_change_value)
                    detail_lines.append(f"  | {row['concurrency']} | {row['service']} | {' | '.join(cells)} |")
            # No baseline block when unchanged and error-free; fall through to prev-day.

            # prev-day detail (informational): list change rows when present, one-line notice otherwise.
            if prev_day.get("date"):
                prev_day_date_label = prev_day["date"]
            # date may be None (no prev-day dir); `or` avoids rendering "(None)".
            prev_day_label = prev_day.get("date") or "unknown"
            detail_lines.append(f"  ↳ 与前一天({prev_day_label})对比:")
            if prev_day.get("error"):
                detail_lines.append(f"    ⚠️  {prev_day['error']}")
            elif prev_day_rows:
                detail_lines.append(f"    {online_table_header.strip()}")
                detail_lines.append(f"    {online_table_sep.strip()}")
                for prow in prev_day_rows:
                    pchanges = prow["changes"]
                    prev_day_total_degradations += sum(1 for c in pchanges.values() if c.get("is_degradation"))
                    prev_day_total_improvements += sum(1 for c in pchanges.values() if c.get("is_improvement"))
                    cells = _render_metric_cells(pchanges, online_metrics_order, _format_change_value)
                    detail_lines.append(f"    | {prow['concurrency']} | {prow['service']} | {' | '.join(cells)} |")
            else:
                detail_lines.append("    无显著变化")
            detail_lines.append("")

    status_icon = "⚠️" if total_degradations > 0 else "✅"
    if total_degradations > 0:
        status_text = "发现性能劣化(超过5%阈值)，请关注！"
    elif total_improvements > 0:
        status_text = "发现性能优化"
    else:
        status_text = "性能正常，无劣化"

    ip_address = os.environ.get("MACHINE_IP", "")
    report_path = f"{ip_address}:{report_dir}" if report_dir else ""

    lines.append(
        f'📊 <font color="blue"><b>{model_name}</b></font> 性能统计: <b>劣化项: {total_degradations} | 提升项: {total_improvements}</b>'
    )
    lines.append(f"【当前版本】 vllm-ascend 版本: {vllm_ascend_version}, xlite 版本: {xlite_version}")
    lines.append(
        f"【对比基线】 vllm-ascend 版本: {baseline_info['vllm_ascend_version']}, xlite 版本: {baseline_info['version']}"
    )
    lines.append(f"{status_icon} {status_text}")
    # prev-day totals (informational; never affect status_icon/exit code).
    prev_day_label = prev_day_date_label or "unknown"
    lines.append(
        f"↳ 与前一天({prev_day_label})对比: 劣化项: {prev_day_total_degradations} | 提升项: {prev_day_total_improvements}"
    )

    if report_path:
        lines.append(f"报告保存路径: {report_path}")
        lines.append("")

    # Include details only on anomalies/improvements or missing-baseline/prev-day errors.
    has_error = any(c.get("error") for c in sorted_comparisons)
    has_prev_day_error = any((c.get("prev_day") or {}).get("error") for c in sorted_comparisons)
    if (
        total_degradations > 0
        or total_improvements > 0
        or has_error
        or prev_day_total_degradations > 0
        or prev_day_total_improvements > 0
        or has_prev_day_error
    ):
        lines.extend(detail_lines)

    return "\n".join(lines)


def build_no_change_report(
    report_dir: Path | None,
    model_names: list[str] | None = None,
    is_offline: bool = False,
    failure_count: int = 0,
) -> str:
    """
    Build the summary notification when no model shows significant change.

    Args:
        report_dir: report output directory
        model_names: models tested this run
        is_offline: whether this is the offline bench phase
        failure_count: number of scenarios that failed to complete

    Returns:
        The formatted report string.
    """
    vllm_ascend_version = get_vllm_ascend_version()
    xlite_version = get_xlite_version()
    baseline_info = get_baseline_info()

    current_date = "unknown"
    if report_dir:
        match = re.search(r"xlite-[\w.\+]+-(\d{8})$", str(report_dir))
        if match:
            current_date = match.group(1)

    if is_offline:
        header = f"xlite {current_date} 离线 bench 性能测试报告"
    else:
        header = f"xlite {current_date} 在线性能测试报告"
    lines = [f'<font color="blue"><b>{header}</b></font>', ""]

    lines.append(f"【当前版本】 vllm-ascend 版本: {vllm_ascend_version}, xlite 版本: {xlite_version}")
    lines.append(
        f"【对比基线】 vllm-ascend 版本: {baseline_info['vllm_ascend_version']}, xlite 版本: {baseline_info['version']}"
    )
    models_text = ""
    if model_names:
        models_text = f" (共 {len(model_names)} 个模型: {', '.join(model_names)})"
    if failure_count > 0:
        # With failures, 'no change' covers only completed scenarios; otherwise it would
        # contradict the separate failure notice and mislead debugging.
        lines.append(
            f"✅ 成功完成的场景性能均无变化{models_text} (另有 {failure_count} 个场景未能正常完成, 见单独的失败通知)"
        )
    else:
        lines.append(f"✅ 测试模型性能均无变化{models_text}")

    ip_address = os.environ.get("MACHINE_IP", "")
    report_path = f"{ip_address}:{report_dir}" if report_dir else ""
    if report_path:
        lines.append(f"报告保存路径: {report_path}")
        lines.append("")

    return "\n".join(lines)


# ====================== baseline lookup ======================
def extract_model_info(report_path: Path) -> dict | None:
    """
    Extract model info from a report filename.

    Args:
        report_path: report file path

    Returns:
        Model info dict, or None when extraction fails:
        {
            "model_name": "Qwen3-32B",
            "input_len": 512,
            "output_len": 512
        }

    Filename format: benchmark_comparison_Qwen3-32B_input512_output512_tp8_20260331.log
    """
    match = re.search(r"benchmark_comparison_(.+?)_input(\d+)_output(\d+)", report_path.name)
    if match:
        return {"model_name": match.group(1), "input_len": int(match.group(2)), "output_len": int(match.group(3))}
    return None


def get_previous_version_report(model_name: str, input_len: int, output_len: int) -> tuple[Path | None, str | None]:
    """
    Locate the baseline report for a given model.

    Args:
        model_name: model name (e.g. 'Qwen3-32B')
        input_len: input length
        output_len: output length

    Returns:
        (report path, version), or (None, None) when absent.

    Baseline dir: xlite-{release_tag} (no date, e.g. xlite-0.2.0rc0) -- keyed by the latest
    release tag so every daily build between two tags compares against the same baseline.
    Current dir: xlite-{dev_version}-{date} (e.g. xlite-0.2.0rc1.dev146+...-20260828).
    """
    baseline_version = get_last_release_tag()

    if baseline_version == "unknown":
        log_warning("无法获取基线版本号")
        return None, None

    # Baseline dir is keyed by the latest release tag (no date suffix).
    baseline_version_dir = REPORT_DIR / f"xlite-{baseline_version}"

    if not baseline_version_dir.exists():
        log_warning(f"基线目录不存在: {baseline_version_dir}")
        return None, baseline_version

    pattern = f"benchmark_comparison_{model_name}_input{input_len}_output{output_len}_*.log"
    reports = list(baseline_version_dir.glob(pattern))
    if reports:
        return reports[0], baseline_version

    log_warning(f"基线目录中未找到模型 {model_name} (input={input_len}, output={output_len}) 的报告")
    return None, baseline_version


def get_baseline_info() -> dict:
    """
    Fetch baseline version info.

    Returns:
        Baseline info dict:
        {
            "version": "version",
            "date": "date",
            "vllm_ascend_version": "vllm-ascend version"
        }
    """
    baseline_version = get_last_release_tag()
    baseline_version_dir = REPORT_DIR / f"xlite-{baseline_version}"

    baseline_info = {"version": baseline_version, "date": "unknown", "vllm_ascend_version": "unknown"}

    if not baseline_version_dir.exists():
        return baseline_info

    metrics_files = list(baseline_version_dir.glob("metrics_*.json"))
    if metrics_files:
        try:
            metrics = load_metrics_json(metrics_files[0])
            if metrics.get("timestamp"):
                baseline_info["date"] = metrics["timestamp"]
        except Exception as e:
            log_warning(f"读取基线metrics文件失败: {e}")

    summary_file = baseline_version_dir / "daily_summary.txt"
    if summary_file.exists():
        try:
            content = summary_file.read_text(encoding="utf-8")
            match = re.search(r"vllm-ascend 版本:\s*(\S+)", content)
            if match:
                baseline_info["vllm_ascend_version"] = match.group(1)
        except Exception as e:
            log_warning(f"读取基线summary文件失败: {e}")

    return baseline_info


def seed_baseline_if_release(report_dir: Path) -> None:
    """
    Mirror this run's report dir as the baseline when the build sits exactly on a release tag
    (get_xlite_version() == latest tag, a clean distance==0 build), so daily dev builds until
    the next tag have a baseline to compare against.

    The baseline is refreshed on every tag build (latest run wins). Only tag builds trigger
    it; dev builds only write dated report dirs, keeping unreleased code out of the baseline.

    Args:
        report_dir: this run's report dir (xlite-{dev_version}-{date})
    """
    current_version = get_xlite_version()
    release_tag = get_last_release_tag()

    # Dev builds (version != latest tag) never update the baseline. In tag-less shallow
    # clones get_last_release_tag degrades to the current version, so re-confirm with
    # git describe --exact-match.
    if current_version != release_tag:
        return
    try:
        exact = subprocess.run(
            ["git", "describe", "--tags", "--exact-match"],
            cwd=str(XLITE_DIR),
            capture_output=True,
            text=True,
            timeout=10,
        )
        if exact.returncode != 0:
            # HEAD not on any tag (dev build): skip the baseline update.
            return
    except Exception as e:
        log_warning(f"基线种子: 确认 tag 失败, 跳过基线更新: {e}")
        return

    baseline_dir = REPORT_DIR / f"xlite-{release_tag}"
    log_info(f"检测到发布 tag 构建 ({release_tag})，刷新基线目录: {baseline_dir}")

    # Replace in place: wipe the old baseline before mirroring so it reflects exactly this run.
    if baseline_dir.exists():
        shutil.rmtree(baseline_dir)
    shutil.copytree(report_dir, baseline_dir)
    log_success(f"基线已更新: {baseline_dir}")


# ====================== report processing helpers ======================
# ---- failure collection ----
# online_server_compare.sh neither exits 1 nor emits comparison logs on service/bench failures,
# so scan artifacts for three failure classes: service not ready / bench incomplete (incl. 'fake
# success': completion keyword yet Failed requests != 0 or Mean TPOT == 0) / results present but no comparison log.
_ONLINE_SERVER_READY_KEYWORD = "Application startup complete"
_ONLINE_BENCH_COMPLETE_KEYWORD = "Request throughput (req/s)"


def _bench_log_anomaly(content: str) -> str | None:
    """
    Detect whether an online bench log is a "fake success" (completion keyword present but
    the bench effectively failed).

    Criteria (any hit is anomalous; returns the reason, else None):
    - Failed requests != 0: nonzero means some requests got no response (OOM, timeout,
      connection refused). The bench may error out partway yet still print the full metrics
      block.
    - Mean TPOT (ms) == 0: zero per-token time means the model produced no decode output
      (total generated tokens near zero); the metrics block is a zeroed fallback print, not
      real performance.

    Only meaningful for logs already containing the completion keyword
    (_ONLINE_BENCH_COMPLETE_KEYWORD); the caller classifies the rest as incomplete.
    """
    failed_match = re.search(r"Failed requests:\s+(\d+)", content)
    if failed_match and int(failed_match.group(1)) > 0:
        return f"请求失败 {int(failed_match.group(1))} 个"

    tpot_match = re.search(r"Mean TPOT \(ms\):\s+([\d.]+)", content)
    if tpot_match:
        try:
            if float(tpot_match.group(1)) == 0.0:
                return "Mean TPOT 为 0 (无有效输出)"
        except ValueError:
            pass

    return None


# OOM wording varies across NPU/CUDA/GPU environments; match all variants case-insensitively
# (one compiled scan beats repeated `in`).
_OOM_PATTERN = re.compile(r"(NPU out of memory|CUDA out of memory|OutOfMemoryError|out of memory)", re.IGNORECASE)


def _detect_oom(content: str) -> bool:
    """
    Detect HBM OOM errors in log content.

    Matches vllm-ascend's "NPU out of memory" and the common PyTorch/GPU "CUDA out of
    memory" / "OutOfMemoryError" strings, refining vague failures (service down / bench
    incomplete / no valid result) into "HBM OOM" for direct root-cause visibility in failure
    notifications.
    """
    return bool(_OOM_PATTERN.search(content))


def _collect_online_failures(report_dir: Path) -> list[str]:
    """
    Scan online test artifacts and collect scenarios that didn't complete normally.

    Criteria (aligned with online_server_compare.sh's wait_server_ready /
    is_bench_log_complete):
    1. server_*.log exists but lacks the startup-ready keyword -> service never came up
    2. a concurrency log under result_*/ lacks the completion keyword -> bench incomplete;
       or has it but is a "fake success" (Failed requests != 0 or Mean TPOT == 0) -> anomalous
    3. all three services' result_*/ dirs are complete ("complete" = at least one genuinely
       finished concurrency log each; fake successes don't count) yet no matching
       benchmark_comparison_*.log exists -> process_data.py aborted

    Returns:
        Failure description strings, renderable directly into a notification.
    """
    failures: list[str] = []

    # 1. Service not ready: server_<model>_<service>.log (one per service, not per scenario)
    #    lacking the ready keyword; tag OOM when present to surface the root cause.
    for server_log in sorted(report_dir.glob("server_*_*.log")):
        try:
            content = server_log.read_text(encoding="utf-8", errors="replace")
        except Exception:
            failures.append(f"服务日志读取失败: {server_log.name}")
            continue
        if _ONLINE_SERVER_READY_KEYWORD not in content:
            reason = " (疑似显存 OOM)" if _detect_oom(content) else ""
            failures.append(f"服务未启动就绪{reason}: {server_log.name}")

    # 2. Bench incomplete/anomalous: per-concurrency logs under result_input_<in>_output_<out>_<service>_<model>/
    #    must hold the completion keyword and not be a fake success (Failed requests != 0 or Mean TPOT == 0);
    #    without the keyword, tag OOM if present (bench interrupted by OOM).
    for result_dir in sorted(report_dir.glob("result_input_*_output_*_*_*")):
        if not result_dir.is_dir():
            continue
        for bench_log in sorted(result_dir.glob("input_*_output_*_concurrency*.log")):
            try:
                content = bench_log.read_text(encoding="utf-8", errors="replace")
            except Exception:
                failures.append(f"压测日志读取失败: {result_dir.name}/{bench_log.name}")
                continue
            if _ONLINE_BENCH_COMPLETE_KEYWORD not in content:
                reason = " (疑似显存 OOM)" if _detect_oom(content) else ""
                failures.append(f"压测未完成{reason}: {result_dir.name}/{bench_log.name}")
                continue
            anomaly = _bench_log_anomaly(content)
            if anomaly:
                # Fake-success logs still get an OOM check: many OOM cases show failed
                # requests + TPOT=0 yet contain the OOM string.
                if _detect_oom(content):
                    anomaly = f"{anomaly}, 显存 OOM"
                failures.append(f"压测异常 ({anomaly}): {result_dir.name}/{bench_log.name}")

    # 3. process_data.py abort: all three services' result dirs exist (each with >=1 completed
    #    concurrency log) yet no benchmark_comparison_*.log -> processing failed. Judged per
    #    scenario (model+input+output) with the same completion criteria as class 2.
    completed_by_scenario: dict[tuple[str, int, int], dict[str, int]] = {}
    for result_dir in sorted(report_dir.glob("result_input_*_output_*_*_*")):
        if not result_dir.is_dir():
            continue
        m = re.match(r"result_input_(\d+)_output_(\d+)_(aclgraph|xlite_full|xlite_decode_only)_(.+)", result_dir.name)
        if not m:
            continue
        in_len, out_len, service, model_name = (
            int(m.group(1)),
            int(m.group(2)),
            m.group(3),
            m.group(4),
        )
        # Count only genuinely completed concurrencies (completion keyword, no fake success)
        # so fake-success logs can't mask a process_data.py abort.
        completed = 0
        for log in result_dir.glob("input_*_output_*_concurrency*.log"):
            try:
                content = log.read_text(encoding="utf-8", errors="replace")
            except Exception:
                continue
            if _ONLINE_BENCH_COMPLETE_KEYWORD in content and not _bench_log_anomaly(content):
                completed += 1
        if completed > 0:
            key = (model_name, in_len, out_len)
            completed_by_scenario.setdefault(key, {})[service] = completed

    for (model_name, in_len, out_len), services in completed_by_scenario.items():
        if {"aclgraph", "xlite_full", "xlite_decode_only"}.issubset(services.keys()):
            pattern = f"benchmark_comparison_{model_name}_input{in_len}_output{out_len}_*.log"
            if not list(report_dir.glob(pattern)):
                failures.append(f"对比报告未生成 (process_data.py 中止): {model_name} input={in_len} output={out_len}")

    return failures


def _collect_offline_failures(report_dir: Path, models: list[OfflineModelConfig] | None = None) -> list[str]:
    """
    Scan offline bench artifacts and collect scenarios that didn't complete normally.

    Criteria (aligned with run_offline_bench's "tokens/s" in stdout): every effective
    scenario of each model (model_scenarios: dedicated or global list) must produce an
    offline_bench_<model>_in<in>_out<out>_bs<bs>_*.log containing "tokens/s". A missing log
    (scenario not run, or crashed before flushing) or one without the completion keyword is a
    failure; the latter is tagged as OOM when the OOM string is present.

    Args:
        report_dir: current report dir
        models: offline model configs to check, default all OFFLINE_BENCH_MODELS.
    """
    if models is None:
        models = OFFLINE_BENCH_MODELS
    failures: list[str] = []

    for cfg in models:
        for input_len, output_len, bs in model_scenarios(cfg):
            pattern = f"offline_bench_{cfg.model_name}_in{input_len}_out{output_len}_bs{bs}_*.log"
            logs = list(report_dir.glob(pattern))
            if not logs:
                failures.append(f"离线 bench {cfg.model_name} 场景未产出日志: in={input_len} out={output_len} bs={bs}")
                continue
            log_file = logs[0]
            try:
                content = log_file.read_text(encoding="utf-8", errors="replace")
            except Exception:
                failures.append(f"离线 bench {cfg.model_name} 日志读取失败: {log_file.name}")
                continue
            if "tokens/s" not in content:
                if _detect_oom(content):
                    reason = "显存 OOM"
                else:
                    reason = "无有效结果 (疑似崩溃)"
                failures.append(f"离线 bench {cfg.model_name} 场景{reason}: in={input_len} out={output_len} bs={bs}")

    return failures


def _collect_baseline_missing(comparison_results: list[dict]) -> list[str]:
    """
    Extract scenarios whose comparison carries an error (baseline missing/unparsable) into
    failure description lines.

    Errored comparison_results come from three sources, all "ran fine, comparison didn't
    finish":
      - "无基线数据" (no baseline data): baseline dir missing or no matching
        model x input x output report (the no-baseline branches of _process_online_reports /
        _process_offline_reports)
      - "缺少对比数据" (missing comparison data): baseline report exists but parses to no
        scenarios (compare_metrics early exit)
      - "缺少基线对比数据" (missing baseline comparison data): baseline log exists but has
        no decode_tps/step_latency_ms (compare_offline_metrics early exit)
    In the latter two the baseline actually exists but is unparsable, so the original
    comparison["error"] wording is quoted verbatim rather than a blanket "no baseline" that
    would mislead debugging.

    Doesn't set has_infra_failure (not an execution failure -- the scenario itself ran); it
    only joins failure_count so build_no_change_report / build_failure_report list it
    explicitly, sharing the summary notification channel with execution failures.
    """
    failures: list[str] = []
    for c in comparison_results:
        error = c.get("error")
        if not error:
            continue
        model = c.get("model", "?") or "?"
        in_len = c.get("input_len")
        out_len = c.get("output_len")
        bs = c.get("batch_size")
        # Online scenarios lack batch_size, offline ones have it; phrase the description accordingly.
        if bs is not None:
            failures.append(f"{error}、未对比: {model} in={in_len} out={out_len} bs={bs}")
        else:
            failures.append(f"{error}、未对比: {model} input={in_len} output={out_len}")
    return failures


def build_failure_report(
    report_dir: Path,
    online_failures: list[str],
    offline_failures: list[str],
) -> str:
    """
    Build the standalone warning notification summarizing this run's failed scenarios.

    Only called when failures were actually collected. Sent as its own message, decoupled
    from the per-phase performance reports: failures stay visible even when a phase's
    performance report looks normal.
    """
    vllm_ascend_version = get_vllm_ascend_version()
    xlite_version = get_xlite_version()

    current_date = "unknown"
    match = re.search(r"xlite-[\w.\+]+-(\d{8})$", str(report_dir))
    if match:
        current_date = match.group(1)

    lines = [
        f'<font color="orange"><b>⚠️ xlite {current_date} 测试失败场景汇总</b></font>',
        "",
        f"【当前版本】 vllm-ascend 版本: {vllm_ascend_version}, xlite 版本: {xlite_version}",
    ]

    ip_address = os.environ.get("MACHINE_IP", "")
    report_path = f"{ip_address}:{report_dir}" if report_dir else ""
    if report_path:
        lines.append(f"报告保存路径: {report_path}")
        lines.append("")

    total = len(online_failures) + len(offline_failures)
    lines.append(f"❗ 共发现 <b>{total}</b> 个失败项, 性能报告仅反映成功完成的场景, 请排查以下失败:")
    lines.append("")

    if online_failures:
        lines.append(f"<b>在线性能测试 ({len(online_failures)} 项):</b>")
        for item in online_failures:
            lines.append(f"  • {item}")
        lines.append("")

    if offline_failures:
        lines.append(f"<b>离线 bench 测试 ({len(offline_failures)} 项):</b>")
        for item in offline_failures:
            lines.append(f"  • {item}")
        lines.append("")

    lines.append(
        "提示: 服务未启动就绪请查 server_*.log; 压测未完成请查 result_*/ 下 *concurrency*.log; "
        "对比报告未生成说明 process_data.py 中止, 请查 process_data.py 的报错。"
    )

    return "\n".join(lines)


def _send_phase_crash_notification(report_dir: Path, receiver: str, phase_name: str, reason: str) -> None:
    """
    Notification for a phase-level crash (run_benchmark/run_offline_bench returned None).

    The test script itself failed, so the reporting phase is never reached; send this
    separately so the daily task never dies silently. A send failure is only logged -- the
    already-decided sys.exit(1) stands.
    """
    try:
        vllm_ascend_version = get_vllm_ascend_version()
        xlite_version = get_xlite_version()
    except Exception:
        vllm_ascend_version = "N/A"
        xlite_version = "N/A"

    ip_address = os.environ.get("MACHINE_IP", "")
    report_path = f"{ip_address}:{report_dir}" if report_dir else ""

    lines = [
        f'<font color="red"><b>❌ xlite {phase_name}阶段崩溃，任务终止</b></font>',
        "",
        f"【当前版本】 vllm-ascend 版本: {vllm_ascend_version}, xlite 版本: {xlite_version}",
        f"【失败原因】 {reason}",
    ]
    if report_path:
        lines.append(f"报告保存路径: {report_path}")
    lines.append("")
    lines.append("该阶段未能完成, 未生成性能对比报告, 请查 daily_benchmark 日志排查。")

    try:
        crash_file = report_dir / f"crash_{phase_name}.txt"
        crash_file.write_text("\n".join(lines), encoding="utf-8")
    except Exception:
        pass

    send_notification("\n".join(lines), receiver)


# ====================== previous-day comparison ======================
# Complements the baseline: tag baseline = official regression bar, previous day = day-level
# noise. Data comes from the prior day's metrics_*.json or raw logs, parsed identically. Exit
# code/failure collection look at the baseline only -- a missing previous day is not a failure.
_PREV_DAY_DIR_RE = re.compile(r"xlite-[\w.\+]+-(\d{8})")


def get_previous_day_report_dir(current_report_dir: Path) -> tuple[Path | None, str | None]:
    """
    Find the most recent report dir with data dated strictly before today.

    Scans current_report_dir.parent for xlite-*-{YYYYMMDD} dirs (excluding the undated
    baseline dir xlite-{tag}), takes the max date below today; on same-date ties, the
    lexicographically largest dir name (newest dev version). This skips weekends / failed
    days / maintenance gaps automatically, so comparable data almost always exists.

    Args:
        current_report_dir: this run's report dir (xlite-{dev_version}-{YYYYMMDD})

    Returns:
        (prev-day dir, prev-day date string), or (None, None) if none exists.
    """
    match = _PREV_DAY_DIR_RE.fullmatch(current_report_dir.name)
    if not match:
        # No date suffix (e.g. --report-dir at the baseline dir): no 'today', skip prev-day comparison.
        return None, None
    today = match.group(1)

    parent = current_report_dir.parent
    candidates: list[tuple[str, Path]] = []  # (date string, dir)
    for child in parent.iterdir():
        if not child.is_dir():
            continue
        m = _PREV_DAY_DIR_RE.fullmatch(child.name)
        if not m:
            continue
        day = m.group(1)
        if day < today:  # strictly before today
            candidates.append((day, child))

    if not candidates:
        return None, None

    # Latest date wins; ties take the lexicographically largest dir name (newest dev version).
    candidates.sort(key=lambda x: (x[0], x[1].name))
    prev_day, prev_dir = candidates[-1]
    return prev_dir, prev_day


def _load_prev_day_online_metrics(prev_day_dir: Path, model_name: str, input_len: int, output_len: int) -> dict | None:
    """
    Load the previous day's metrics for an online scenario.

    Prefers metrics_{model}_input{in}_output{out}.json (the current metrics the bot saved
    that day), falling back to benchmark_comparison_{model}_input{in}_output{out}_*.log
    (parse_benchmark_report, same parsing as the baseline path).

    Returns:
        A metrics dict with scenarios, or None if not found.
    """
    json_path = prev_day_dir / f"metrics_{model_name}_input{input_len}_output{output_len}.json"
    if json_path.exists():
        metrics = load_metrics_json(json_path)
        if metrics.get("scenarios"):
            return metrics

    pattern = f"benchmark_comparison_{model_name}_input{input_len}_output{output_len}_*.log"
    reports = list(prev_day_dir.glob(pattern))
    if reports:
        metrics = parse_benchmark_report(reports[0])
        if metrics.get("scenarios"):
            return metrics
    return None


def _load_prev_day_offline_metrics(
    prev_day_dir: Path, input_len: int, output_len: int, batch_size: int, model_name: str
) -> dict | None:
    """
    Load the previous day's metrics for an offline bench scenario (model x in x out x bs).

    Prefers offline_metrics_{model}_in{in}_out{out}_bs{bs}.json, falling back to
    offline_bench_{model}_in{in}_out{out}_bs{bs}_*.log (parse_offline_bench_report).

    Args:
        prev_day_dir: previous day's report dir
        input_len: input length
        output_len: output length
        batch_size: batch size
        model_name: model name (the filename <model> segment)

    Returns:
        A metrics dict with decode_tps, or None if not found.
    """
    scenario_tag = f"in{input_len}_out{output_len}_bs{batch_size}"
    json_path = prev_day_dir / f"offline_metrics_{model_name}_{scenario_tag}.json"
    if json_path.exists():
        metrics = load_metrics_json(json_path)
        if metrics.get("decode_tps") is not None:
            return metrics

    pattern = f"offline_bench_{model_name}_in{input_len}_out{output_len}_bs{batch_size}_*.log"
    reports = list(prev_day_dir.glob(pattern))
    if reports:
        metrics = parse_offline_bench_report(reports[0])
        if metrics.get("decode_tps") is not None:
            return metrics
    return None


def _format_change_value(change_info: dict) -> str:
    """Format one metric's current value + change percent (% on degradation/improvement, else current only)."""
    current = change_info["current"]
    baseline = change_info["baseline"]
    if current is None or baseline is None:
        return "N/A"
    if change_info["is_degradation"] or change_info["is_improvement"]:
        change_percent = change_info["change_ratio"] * 100
        return f"{current:.0f} ({change_percent:+.0f}%)"
    return f"{current:.0f}"


def _format_offline_change_value(change_info: dict) -> str:
    """Offline variant of _format_change_value: two decimals (matches generate_offline_report)."""
    current = change_info["current"]
    baseline = change_info["baseline"]
    if current is None or baseline is None:
        return "N/A"
    if change_info["is_degradation"] or change_info["is_improvement"]:
        change_percent = change_info["change_ratio"] * 100
        return f"{current:.2f} ({change_percent:+.0f}%)"
    return f"{current:.2f}"


def _render_metric_cells(changes: dict, metrics_order: list[str], format_value) -> list[str]:
    """
    Render one row's metric cells (shared by baseline and prev-day paths, online and
    offline).

    Walks metrics_order, merging consecutive same-color cells (red=degradation,
    green=improvement) into one font tag; normal metrics stay single. Returns cell strings
    without the row shell (the caller assembles | concurrency | service | ... |).
    format_value formats a single metric (online/offline differ in precision).
    """
    formatted_parts: list[str] = []
    i = 0
    while i < len(metrics_order):
        change_info = changes[metrics_order[i]]
        if change_info.get("is_degradation"):
            red_parts: list[str] = []
            while i < len(metrics_order) and changes[metrics_order[i]].get("is_degradation"):
                red_parts.append(format_value(changes[metrics_order[i]]))
                i += 1
            formatted_parts.append(f'<font color="red"><b>{" | ".join(red_parts)}</b></font>')
        elif change_info.get("is_improvement"):
            green_parts: list[str] = []
            while i < len(metrics_order) and changes[metrics_order[i]].get("is_improvement"):
                green_parts.append(format_value(changes[metrics_order[i]]))
                i += 1
            formatted_parts.append(f'<font color="green"><b>{" | ".join(green_parts)}</b></font>')
        else:
            formatted_parts.append(format_value(change_info))
            i += 1
    return formatted_parts


def _process_online_reports(report_dir: Path, current_reports: list[Path]) -> list[dict]:
    """
    Parse online benchmark reports and compare against the baseline.

    Args:
        report_dir: current report dir
        current_reports: this run's benchmark_comparison_*.log files

    Returns:
        List of comparison result dicts.
    """
    all_comparison_results = []

    # The prev-day dir is shared across the whole processing phase, so resolve it once outside the loop.
    prev_day_dir, prev_day_date = get_previous_day_report_dir(report_dir)
    if prev_day_dir:
        log_info(f"前一天对比目录: {prev_day_dir} (日期: {prev_day_date})")
    else:
        log_info("未找到前一天报告目录, 跳过前一天对比")

    for current_report in current_reports:
        model_info = extract_model_info(current_report)
        if not model_info:
            log_warning(f"无法从报告文件名提取模型信息: {current_report.name}")
            continue

        model_name = model_info["model_name"]
        input_len = model_info["input_len"]
        output_len = model_info["output_len"]

        log_info(f"处理模型: {model_name} (input={input_len}, output={output_len})")
        log_info(f"当前版本报告: {current_report}")

        current_metrics = parse_benchmark_report(current_report)
        current_metrics["input_len"] = input_len
        current_metrics["output_len"] = output_len
        # Prefer the model name extracted from the filename.
        if not current_metrics.get("model"):
            current_metrics["model"] = model_name

        current_json = report_dir / f"metrics_{model_name}_input{input_len}_output{output_len}.json"
        save_metrics_json(current_metrics, current_json)

        baseline_report, baseline_version = get_previous_version_report(model_name, input_len, output_len)
        comparison_result = {}

        if baseline_report:
            log_info(f"对比基准: {baseline_report} (版本: {baseline_version})")
            baseline_metrics = parse_benchmark_report(baseline_report)
            comparison_result = compare_metrics(current_metrics, baseline_metrics)
        else:
            log_warning(f"未找到模型 {model_name} (input={input_len}, output={output_len}) 的基线测试报告，跳过对比")
            comparison_result = {
                "error": "无基线数据",
                "date_current": current_metrics.get("timestamp", ""),
                "model": current_metrics.get("model", ""),
                "baseline_version": baseline_version or "unknown",
                "input_len": input_len,
                "output_len": output_len,
            }

        # Prev-day comparison is informational (never flips exit code or failure collection):
        # compare_metrics reused with the baseline slot holding the previous day's metrics.
        prev_day_info: dict = {"date": prev_day_date, "row_changes": [], "error": None}
        if prev_day_dir:
            prev_day_metrics = _load_prev_day_online_metrics(prev_day_dir, model_name, input_len, output_len)
            if prev_day_metrics:
                log_info(f"对比前一天: {prev_day_dir} (日期: {prev_day_date})")
                prev_day_comparison = compare_metrics(current_metrics, prev_day_metrics)
                prev_day_info["row_changes"] = prev_day_comparison.get("row_changes", [])
                prev_day_info["error"] = prev_day_comparison.get("error")
            else:
                log_warning(
                    f"前一天目录无模型 {model_name} (input={input_len}, output={output_len}) 的有效指标, 跳过前一天对比"
                )
                prev_day_info["error"] = "无前一天数据"
        else:
            prev_day_info["error"] = "无前一天数据"
        comparison_result["prev_day"] = prev_day_info

        # Write the combined result (baseline + prev_day) once here; the baseline branch
        # must not pre-write it (redundant IO).
        comparison_json = report_dir / f"comparison_{model_name}_input{input_len}_output{output_len}.json"
        save_metrics_json(comparison_result, comparison_json)

        all_comparison_results.append(comparison_result)

    return all_comparison_results


def _process_offline_reports(report_dir: Path) -> list[dict]:
    """
    Parse offline bench reports and compare against the baseline.

    Args:
        report_dir: current report dir

    Returns:
        List of comparison result dicts.
    """
    all_comparison_results = []

    # Loosen the glob to offline_bench_*.log: multi-model artifacts share today's dir, and
    # the parse regex plus the None-field skip below filter non-matching files.
    offline_reports = sorted(report_dir.glob("offline_bench_*.log"))
    if not offline_reports:
        log_error("未找到离线 bench 测试报告文件")
        return all_comparison_results

    # The prev-day dir is shared across the whole processing phase.
    prev_day_dir, prev_day_date = get_previous_day_report_dir(report_dir)
    if prev_day_dir:
        log_info(f"前一天对比目录: {prev_day_dir} (日期: {prev_day_date})")
    else:
        log_info("未找到前一天报告目录, 跳过前一天对比")

    for current_report in offline_reports:
        log_info(f"处理离线 bench 报告: {current_report}")

        # model is extracted from the filename by parse_offline_bench_report.
        current_metrics = parse_offline_bench_report(current_report)
        input_len = current_metrics.get("input_len")
        output_len = current_metrics.get("output_len")
        batch_size = current_metrics.get("batch_size")
        model_name = current_metrics.get("model", "")

        if batch_size is None or input_len is None or output_len is None:
            log_warning(f"无法从报告文件名提取场景信息: {current_report.name}")
            continue

        # Guard against misreads: invalid results (no Iter lines after OOM/crash, decode_tps
        # None) must not emit metrics/comparisons, else nulls would read as 'no degradation'.
        if current_metrics.get("decode_tps") is None:
            log_warning(
                f"离线 bench 场景 {current_report.name} 无有效性能指标 (decode_tps 为空, 疑似 OOM/崩溃), 跳过该场景"
            )
            continue

        scenario_tag = f"in{input_len}_out{output_len}_bs{batch_size}"

        current_json = report_dir / f"offline_metrics_{model_name}_{scenario_tag}.json"
        save_metrics_json(current_metrics, current_json)

        # Baselines are keyed by the (model, in, out, bs) quadruple.
        baseline_report, baseline_version = get_previous_offline_report(input_len, output_len, batch_size, model_name)
        comparison_result = {}

        if baseline_report:
            log_info(f"对比基准: {baseline_report} (版本: {baseline_version}, 场景: {model_name}/{scenario_tag})")
            baseline_metrics = parse_offline_bench_report(baseline_report)
            comparison_result = compare_offline_metrics(current_metrics, baseline_metrics)
        else:
            log_warning(f"未找到离线 bench 场景 {model_name}/{scenario_tag} 的基线报告，跳过对比")
            comparison_result = {
                "error": "无基线数据",
                "date_current": current_metrics.get("timestamp", ""),
                "model": current_metrics.get("model", ""),
                "baseline_version": baseline_version or "unknown",
                "input_len": input_len,
                "output_len": output_len,
                "batch_size": batch_size,
            }

        # Prev-day comparison is informational: compare_offline_metrics reused with the
        # baseline slot holding the prior day's metrics.
        prev_day_info: dict = {"date": prev_day_date, "row_changes": [], "error": None}
        if prev_day_dir:
            prev_day_metrics = _load_prev_day_offline_metrics(
                prev_day_dir, input_len, output_len, batch_size, model_name
            )
            if prev_day_metrics:
                log_info(f"对比前一天: {prev_day_dir} (日期: {prev_day_date}, 场景: {model_name}/{scenario_tag})")
                prev_day_comparison = compare_offline_metrics(current_metrics, prev_day_metrics)
                prev_day_info["row_changes"] = prev_day_comparison.get("row_changes", [])
                prev_day_info["error"] = prev_day_comparison.get("error")
            else:
                log_warning(f"前一天目录无离线 bench 场景 {model_name}/{scenario_tag} 的有效指标, 跳过前一天对比")
                prev_day_info["error"] = "无前一天数据"
        else:
            prev_day_info["error"] = "无前一天数据"
        comparison_result["prev_day"] = prev_day_info

        # Write the combined result (baseline + prev_day) once here; the baseline branch
        # must not pre-write it (redundant IO).
        comparison_json = report_dir / f"offline_comparison_{model_name}_{scenario_tag}.json"
        save_metrics_json(comparison_result, comparison_json)

        all_comparison_results.append(comparison_result)

    return all_comparison_results


def _report_phase(
    report_dir: Path,
    all_comparison_results: list[dict],
    receiver: str,
    is_offline: bool,
    failure_count: int = 0,
) -> bool:
    """
    Generate and send reports for one set of comparison results (online or offline).

    Groups by model -> generates reports -> sends notifications, reused by both phases so
    the default online-then-offline run yields one notification per phase.

    Args:
        report_dir: current report dir
        all_comparison_results: this phase's comparison results
        receiver: notification receiver ID
        is_offline: True = offline phase (generate_offline_report / offline_summary),
                    False = online phase (generate_model_report / daily_summary)
        failure_count: number of failed scenarios folded into the notices

    Returns:
        Whether the phase detected any degradation.
    """
    if not all_comparison_results:
        log_error("没有有效的对比结果")
        return False

    model_groups = {}
    for comparison in all_comparison_results:
        model_name = comparison.get("model", "Unknown") or "Unknown"
        model_groups.setdefault(model_name, []).append(comparison)

    log_info(f"检测到 {len(model_groups)} 个模型:")
    for model_name, comparisons in model_groups.items():
        log_info(f"  - {model_name}: {len(comparisons)} 个测试场景")

    model_names = list(model_groups.keys())
    log_info(f"准备为 {len(model_names)} 个模型生成报告")
    # Generate all model reports first, then send: any change (baseline = official regression
    # bar, prev-day = day-level noise -- either dimension counts) sends one notification per
    # model including unchanged ones; otherwise a single merged no-change notice.
    model_reports = []
    any_change = False
    for idx, model_name in enumerate(model_names):
        model_comparisons = model_groups[model_name]
        log_info(f"正在生成模型 {model_name} 的报告 [{idx + 1}/{len(model_names)}]")
        if is_offline:
            model_report = generate_offline_report(model_name, model_comparisons, report_dir, idx, len(model_names))
            summary_prefix = "offline_summary"
        else:
            model_report = generate_model_report(model_name, model_comparisons, report_dir, idx, len(model_names))
            summary_prefix = "daily_summary"

        model_report_file = report_dir / f"{summary_prefix}_{model_name}_{idx + 1}.txt"
        model_report_file.write_text(model_report, encoding="utf-8")
        log_info(f"模型 {model_name} 的报告已保存至: {model_report_file}")

        print("\n" + "=" * 60)
        print(f"模型 {model_name} 的报告 [{idx + 1}/{len(model_names)}]")
        print("=" * 60)
        print(model_report)
        print("=" * 60 + "\n")

        model_reports.append((model_name, model_report))

    # any_change is data-driven: any baseline or prev-day significant row triggers per-model sending.
    for comparison in all_comparison_results:
        if comparison.get("row_changes"):
            any_change = True
            break
        prev_day = comparison.get("prev_day") or {}
        if prev_day.get("row_changes"):
            any_change = True
            break

    if any_change:
        for idx, (model_name, model_report) in enumerate(model_reports):
            log_info(f"正在发送模型 {model_name} 的通知 [{idx + 1}/{len(model_reports)}]")
            send_notification(model_report, receiver)
    else:
        log_info("测试模型性能均无变化")
        no_change_report = build_no_change_report(report_dir, list(model_groups.keys()), is_offline, failure_count)
        send_notification(no_change_report, receiver)

    has_degradation = False
    for comparison in all_comparison_results:
        for row in comparison.get("row_changes", []):
            for change in row["changes"].values():
                if change.get("is_degradation"):
                    has_degradation = True
                    break
            if has_degradation:
                break
        if has_degradation:
            break
    return has_degradation


# ====================== main ======================
def main():
    """
    Run the full automated test flow.

    Steps:
    1. parse arguments
    2. pull the latest code
    3. build the project
    4. install the wheel
    5. run the benchmarks
    6. parse the reports
    7. compare against the baseline
    8. generate and send reports
    9. return the exit code
    """
    parser = argparse.ArgumentParser(description="xlite 每日自动化测试机器人")
    parser.add_argument("--skip-pull", action="store_true", help="跳过代码拉取")
    parser.add_argument("--skip-build", action="store_true", help="跳过编译")
    parser.add_argument(
        "--receiver", type=str, default="927280411401503971", help="接收者ID (default: 927280411401503971)"
    )
    parser.add_argument("--threshold", type=float, default=0.05, help="性能劣化阈值 (default: 0.05 = 5%%)")
    parser.add_argument(
        "--offline-threshold",
        type=float,
        default=0.025,
        help="离线 bench 性能劣化阈值 (default: 0.025 = 2.5%%); 与在线 --threshold 分离",
    )
    parser.add_argument(
        "--report-dir", type=str, default=None, help="指定已有的报告目录（调试模式，跳过拉取、编译、测试步骤）"
    )
    parser.add_argument(
        "--env-type", type=str, default="yellow", choices=["blue", "yellow"], help="环境类型 (default: yellow)"
    )
    parser.add_argument("--compare-ttft", action="store_true", help="启用TTFT指标作为对比指标（默认不比较TTFT）")
    parser.add_argument(
        "--compare-tpot-p99", action="store_true", help="启用TPOT P99指标作为对比指标（默认不比较TPOT P99）"
    )
    parser.add_argument(
        "--offline-bench",
        action="store_true",
        help="仅跑离线 bench 测试（跳过在线性能测试）。默认流程为: 先在线性能测试, 再离线 bench。",
    )
    parser.add_argument(
        "--skip-offline-bench",
        action="store_true",
        help="跳过离线 bench 阶段, 只跑在线性能测试。",
    )
    # Validation mirrors online_server_compare.sh's accepted range: a single value is an
    # atomic model or a preset (all/moe_mix/quant, expanded in its if/elif chain); comma
    # lists are atomics only (presets can't mix, matching the shell's comma branch).
    _ONLINE_ATOMIC_MODELS = {
        "moe",
        "moe_quant",
        "moe_quant_a3",
        "glm5_2_dummy",
        "glm53_flash_dummy",
        "deepseek_v4_1_dummy",
    }
    _ONLINE_PRESET_MODELS = {"all", "moe_mix", "quant"}
    parser.add_argument(
        "--online-models",
        type=str,
        default=None,
        help=(
            f"在线模型类型: 原子 {sorted(_ONLINE_ATOMIC_MODELS)}, "
            f"预设 {sorted(_ONLINE_PRESET_MODELS)}, 或逗号列表如 moe,glm5_2_dummy; 默认 moe. "
            "原样透传给 online_server_compare.sh (该校验仅 fail-fast, 避免笔误浪费编译)"
        ),
    )
    parser.add_argument(
        "--offline-models",
        type=str,
        default=None,
        help="逗号分隔的离线 bench 模型列表 (如 glm5_w8a8,glm53_flash_w8a8,deepseek_v4_w8a8); "
        f"默认全部 ({[c.model_name for c in OFFLINE_BENCH_MODELS]}); "
        f"可选值: {sorted(OFFLINE_MODEL_CONFIG_MAP.keys())}",
    )

    args = parser.parse_args()

    global DEGRADATION_THRESHOLD, OFFLINE_DEGRADATION_THRESHOLD, COMPARE_TTFT_METRICS, COMPARE_TPOT_P99_METRICS
    DEGRADATION_THRESHOLD = args.threshold
    OFFLINE_DEGRADATION_THRESHOLD = args.offline_threshold
    COMPARE_TTFT_METRICS = args.compare_ttft
    COMPARE_TPOT_P99_METRICS = args.compare_tpot_p99

    # --online-models passes through verbatim; online_server_compare.sh is the single source
    # of truth. This is only a fail-fast check -- the build precedes run_benchmark and a
    # typo would waste minutes of compiling.
    online_models = args.online_models if args.online_models is not None else "moe"
    _tokens = [t.strip() for t in online_models.split(",") if t.strip()]
    if not _tokens:
        log_error("--online-models 不能为空")
        sys.exit(1)
    if len(_tokens) == 1:
        _invalid = [] if _tokens[0] in (_ONLINE_ATOMIC_MODELS | _ONLINE_PRESET_MODELS) else [_tokens[0]]
    else:
        # Comma lists: atomics only (presets can't mix), matching the shell's comma branch.
        _invalid = [t for t in _tokens if t not in _ONLINE_ATOMIC_MODELS]
    if _invalid:
        log_error(
            f"--online-models 含无效模型类型: {_invalid}, "
            f"原子: {sorted(_ONLINE_ATOMIC_MODELS)}, 预设: {sorted(_ONLINE_PRESET_MODELS)}"
        )
        sys.exit(1)
    online_models = ",".join(_tokens)  # normalized (whitespace stripped), passed to the shell
    if args.offline_models is not None:
        offline_model_names = [m.strip() for m in args.offline_models.split(",") if m.strip()]
        invalid = [m for m in offline_model_names if m not in OFFLINE_MODEL_CONFIG_MAP]
        if invalid:
            log_error(f"--offline-models 含无效模型名: {invalid}, 可选: {sorted(OFFLINE_MODEL_CONFIG_MAP.keys())}")
            sys.exit(1)
        offline_models = [OFFLINE_MODEL_CONFIG_MAP[m] for m in offline_model_names]
    else:
        offline_models = OFFLINE_BENCH_MODELS

    set_env_type(args.env_type)
    set_machine_ip(os.environ.get("MACHINE_IP", ""))

    setup_logging(REPORT_DIR, log_prefix="daily_benchmark")
    log_info("日志文件路径已设置")

    log_info("=" * 60)
    log_info("xlite 每日自动化测试机器人启动")
    log_info(f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log_info(f"环境类型: {args.env_type}")
    log_info("=" * 60)

    if args.offline_bench:
        run_online = False
        run_offline = True
        if args.skip_offline_bench:
            log_warning("--offline-bench 与 --skip-offline-bench 同时指定, 互斥, 按 --offline-bench 处理 (仅离线)")
            args.skip_offline_bench = False
    else:
        run_online = True
        run_offline = not args.skip_offline_bench

    if args.report_dir:
        log_info("调试模式：使用指定的报告目录，跳过拉取、编译、测试步骤")
        report_dir = Path(args.report_dir)
        if not report_dir.exists():
            log_error(f"指定的报告目录不存在: {report_dir}")
            sys.exit(1)
        log_info(f"使用报告目录: {report_dir}")
    else:
        if not args.skip_pull:
            if not pull_latest_code():
                log_error("代码拉取失败，终止执行")
                sys.exit(1)

        wheel_path = None
        if not args.skip_build:
            success, wheel_path = build_project(REPORT_DIR)
            if not success:
                log_error("编译失败，终止执行")
                sys.exit(1)

        if wheel_path:
            if not install_wheel(wheel_path):
                log_error("wheel 包安装失败，终止执行")
                sys.exit(1)

        # Fix the report dir (version+date) once for both phases so a midnight-crossing run
        # doesn't split across date dirs.
        current_version = get_xlite_version()
        current_date = datetime.now().strftime("%Y%m%d")
        report_dir = REPORT_DIR / f"xlite-{current_version}-{current_date}"
        report_dir.mkdir(parents=True, exist_ok=True)
        log_info(f"本次测试报告目录: {report_dir}")

        if run_online:
            log_info("=" * 60)
            log_info("阶段 1/2: 在线性能测试")
            log_info("=" * 60)
            online_report_dir = run_benchmark(online_models, report_dir)
            if not online_report_dir:
                log_error("在线基准测试失败，终止执行")
                # Notify before exiting on a phase crash, else the daily task dies silently.
                _send_phase_crash_notification(
                    report_dir, args.receiver, "在线性能测试", "online_server_compare.sh 执行失败"
                )
                sys.exit(1)

        if run_offline:
            log_info("=" * 60)
            log_info(f"阶段 {'2/2' if run_online else '1/1'}: 离线 bench 测试")
            log_info("=" * 60)
            offline_report_dir = run_offline_bench(report_dir, models=offline_models)
            if not offline_report_dir:
                log_error("离线 bench 测试失败，终止执行")
                _send_phase_crash_notification(report_dir, args.receiver, "离线 bench 测试", "run.sh bench 执行异常")
                sys.exit(1)

    has_any_degradation = False
    has_infra_failure = False  # infra faults (missing/invalid reports), distinct from degradation; exits 1
    # Collect per-phase failures (service down / bench error / report missing) for a separate notification.
    online_failures: list[str] = []
    offline_failures: list[str] = []

    if run_online:
        # Collect unconditionally: with every service down there are zero comparison logs yet
        # the shell still exits 0; this still yields a warning notification (mirroring the
        # offline side) instead of silence.
        online_failures = _collect_online_failures(report_dir)
        if online_failures:
            log_warning(f"在线测试发现 {len(online_failures)} 个失败场景")
            has_infra_failure = True
        current_reports = list(report_dir.glob("benchmark_comparison_*.log"))
        if not current_reports:
            log_error("未找到在线测试报告文件")
            has_infra_failure = True
        else:
            all_comparison_results = _process_online_reports(report_dir, current_reports)
            log_info("=" * 60)
            log_info("在线性能测试: 生成报告与通知")
            log_info("=" * 60)
            # Missing baselines fold into failure_count: the scenario ran fine but degradation
            # is unknown, and silence would let 'no change' mask it. Not an infra failure
            # (has_infra_failure unset); the notice just lists the un-compared scenarios.
            baseline_missing = _collect_baseline_missing(all_comparison_results)
            if baseline_missing:
                log_warning(f"在线测试有 {len(baseline_missing)} 个场景无基线数据、未对比")
                online_failures.extend(baseline_missing)
            if _report_phase(
                report_dir,
                all_comparison_results,
                args.receiver,
                is_offline=False,
                failure_count=len(online_failures),
            ):
                has_any_degradation = True

    if run_offline:
        all_comparison_results = _process_offline_reports(report_dir)
        log_info("=" * 60)
        log_info("离线 bench 测试: 生成报告与通知")
        log_info("=" * 60)
        # Collect failures first so the count reaches _report_phase (keeps 'no change'
        # notices consistent with failures).
        offline_failures = _collect_offline_failures(report_dir, models=offline_models)
        if offline_failures:
            log_warning(f"离线 bench 测试发现 {len(offline_failures)} 个失败场景")
            has_infra_failure = True
        # Missing baselines fold into failure_count (same rationale as online; has_infra_failure unset).
        baseline_missing = _collect_baseline_missing(all_comparison_results)
        if baseline_missing:
            log_warning(f"离线 bench 测试有 {len(baseline_missing)} 个场景无基线数据、未对比")
            offline_failures.extend(baseline_missing)
        if not all_comparison_results:
            # Zero valid scenarios = infra failure (single-scenario OOM was already skipped
            # in _process_offline_reports).
            has_infra_failure = True
        elif _report_phase(
            report_dir,
            all_comparison_results,
            args.receiver,
            is_offline=True,
            failure_count=len(offline_failures),
        ):
            has_any_degradation = True

    # The failure summary is its own warning, decoupled from per-phase performance reports:
    # failures stay visible even when a phase reports 'no change'; the scheduler keys off
    # has_infra_failure -> exit 1.
    if online_failures or offline_failures:
        failure_report = build_failure_report(report_dir, online_failures, offline_failures)
        failure_report_file = report_dir / "failure_summary.txt"
        try:
            failure_report_file.write_text(failure_report, encoding="utf-8")
            log_info(f"失败汇总已保存至: {failure_report_file}")
        except Exception as e:
            log_warning(f"保存失败汇总失败: {e}")
        send_notification(failure_report, args.receiver)

    # After reporting: a release-tag build mirrors this run as the baseline for subsequent
    # dev builds. Only in non-debug mode (a real report dir exists).
    if not args.report_dir:
        seed_baseline_if_release(report_dir)

    # Exit code: 0 = clean, no degradation | 1 = infra failure (missing reports/failed
    # scenarios/services down) | 2 = clean but degraded. Failure takes precedence
    # (degradation from failed scenarios is untrustworthy).
    if has_infra_failure:
        if online_failures or offline_failures:
            log_error(
                f"测试存在失败场景 (在线 {len(online_failures)} / 离线 {len(offline_failures)})。"
                f"报告已保存至: {report_dir}"
            )
        else:
            log_error(f"测试基础设施故障。报告已保存至: {report_dir}")
        log_success("自动化测试完成!")
        return 1
    if has_any_degradation:
        log_warning(f"检测到性能劣化。报告已保存至: {report_dir}")
        log_success("自动化测试完成!")
        return 2

    log_success("自动化测试完成!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
