#!/usr/bin/env python3
"""
xlite daily automated accuracy-test bot.

Steps:
1. pull the latest code
2. build the project wheel
3. run the accuracy benchmark (batch_aisbench.py)
4. parse the report and compare accuracies within the single run
5. detect accuracy problems (xlite vs aclgraph gap too large, or accuracy below threshold)
6. send a group notification

Accuracy comparison logic:
- compares one model's accuracy across backends (xlite full, xlite decode-only, aclgraph)
- aclgraph accuracy is the baseline and gets no threshold check itself
- xlite backends warn when accuracy is below the dataset threshold, or lower than aclgraph
  by more than the dataset's allowed gap (thresholds are defined per dataset in
  dataset_spec.py's DatasetSpec)

Pull, build, and the accuracy test all run in a single container; code is pulled from the
remote repo into /workspaces/code/opencode/GVirt.

Usage:
    python3 daily_aisbench_bot.py --receiver "927280411401503971"

    Options:
    --model-args: model argument string passed to batch_aisbench.py (see its arg format)
    --skip-pull: skip the code pull
    --skip-build: skip the build
    --receiver: receiver ID, default 927280411401503971
    --env-type: environment type (blue/yellow), default yellow
               - yellow: requires `source /home/env.sh`
               - blue: no source needed

Exit codes:
    0 - success, no accuracy warnings
    1 - execution failure
    2 - success, but accuracy warnings detected

Paths:
    PROJECT_ROOT = /workspaces/code/opencode/GVirt
    REPORT_DIR = /home/daily_aisbench_reports
"""

import argparse
import math
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from daily_bot_utils import (
    build_project,
    # environment detection
    detect_model_device,
    # version info
    get_last_release_tag,
    get_vllm_ascend_version,
    get_xlite_commit,
    get_xlite_version,
    install_wheel,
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

# Dataset specs (per-dataset accuracy thresholds live here).
from dataset_spec import DATASETS

# ====================== local config ======================
# Host-side path (reports are consumed outside the container).
REPORT_DIR = Path("/home/daily_aisbench_reports")
E2E_DIR = Path(__file__).parent.resolve()


# ====================== accuracy benchmark execution ======================
def run_aisbench_benchmark(
    model_args: str,
    debug: bool = False,
    reference_commit: str | None = None,
    timeout: int = 2 * 3600,
    retry: int = 3,
    vllm_timeout: int = 1800,
) -> Path | None:
    """
    Run the accuracy benchmark script (batch_aisbench.py).

    Args:
        model_args: model argument string, "--models model1 model2 --tps tp1 tp2 --eps ep1 ep2 ...
            --datasets ds1 ds2 ..." (see batch_aisbench.py's argument format)
        debug: debug mode streams the test output to stdout; otherwise errors go to the log file
        reference_commit: xlite commit hash whose earlier results to reuse; only effective when
            model_args contains --reuse or -r
        timeout: ais_bench subprocess timeout (seconds)
        retry: ais_bench retry count on failure
        vllm_timeout: vLLM server startup timeout (seconds)

    Returns:
        The report dir, or None on failure. Results land under daily_aisbench_reports/YYYYMMDD/.
    """
    log_info("开始执行精度基准测试...")

    device = detect_model_device()
    model_dir = f"/mnt/{device}/models" if device else "/mnt/sdb/models"

    last_release_version = get_last_release_tag()
    current_commit = get_xlite_commit() or "unknown"
    current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    aisbench_repo_dir = REPORT_DIR / "benchmark"
    if "--reuse" not in model_args and "-r" not in model_args:
        reference_commit = current_commit
    aisbench_output_dir = REPORT_DIR / "outputs" / (reference_commit or current_commit)
    report_subdir = REPORT_DIR / f"xlite-{last_release_version}" / f"{current_time}-{current_commit}"
    report_subdir.mkdir(parents=True, exist_ok=True)

    move_log_file(report_subdir)

    try:
        aisbench_cmd = [
            "python",
            str(E2E_DIR / "batch_aisbench.py"),
            str(aisbench_repo_dir),
            "--num-prompts 8",
            f'--output-dir "{aisbench_output_dir}"',
            f'--log-file "{report_subdir / "aisbench_results.md"}"',
            f'--model-dir "{model_dir}"',
            f"--timeout {timeout}",
            f"--retry {retry}",
            f"--vllm-timeout {vllm_timeout}",
            str(model_args),
        ]
        if debug:
            aisbench_cmd.append("--debug")

        aisbench_cmd_str = " ".join(aisbench_cmd)
        log_info(f"执行命令: {aisbench_cmd_str}")

        env = os.environ.copy()
        if should_disable_xccl():
            env["XLITE_DISABLE_XCCL"] = "1"
            log_info("已设置环境变量 XLITE_DISABLE_XCCL=1，禁用 XCCL 进行测试")
        else:
            env.pop("XLITE_DISABLE_XCCL", None)
            log_info("未设置环境变量 XLITE_DISABLE_XCCL，使用默认 XCCL 设置进行测试")

        # model_args is a shell-style argument string, hence shell=True.
        result = subprocess.run(
            aisbench_cmd_str, cwd=str(E2E_DIR), env=env, shell=True, capture_output=not debug, text=True, check=False
        )

        if result.returncode != 0:
            log_error(f"精度基准测试执行失败: {result.stderr}")
            return None

        log_success("精度基准测试执行完成!")
        return report_subdir

    except Exception as e:
        log_error(f"精度基准测试执行异常: {e}")
        return None


# ====================== report parsing ======================
def _parse_accuracy(value: object) -> float | None:
    """Parse a report accuracy cell into the tri-state the analysis works on.

    ``n/a``/empty = not run (None); ``nan`` = ran but produced no valid number (NaN);
    anything else parses to a float, with unparseable garbage counted as NaN.
    """
    text = str(value or "").strip().lower()
    if text in ("", "n/a", "n.a.", "na"):
        return None
    try:
        return float(text)
    except ValueError:
        return float("nan")


def _parse_spec_decode(value: object) -> tuple[str, int]:
    """Parse a spec-decode cell into ``(method, num_speculative_tokens)``.

    Accepts the `<method>:<num>` format (e.g. ``mtp:3``) written by current
    batch_aisbench runs, ``n/a`` for runs without spec decode, and a bare integer
    from legacy ``mtp_tokens`` columns (meaning MTP). Empty/invalid cells mean
    spec decode disabled.
    """
    text = str(value or "").strip()
    if text.lower() in ("n/a", "n.a.", "na"):
        return "", 0
    parts = text.split(":")
    if len(parts) >= 2 and parts[0].strip():
        method = parts[0].strip().lower()
        num = parts[1].strip()
        return method, int(num) if num.isdigit() else 0
    return "mtp", int(text) if text.isdigit() else 0


def parse_aisbench_report(report_path: Path) -> dict:
    """
    Parse an accuracy benchmark report file (CSV format).

    Args:
        report_path: report file path (CSV)

    Returns:
        Parsed metrics dict:
        {
            "timestamp": "report generation time",
            "results": [
                {
                    "model_name": "model name",
                    "backend": "backend type (xlite full/xlite decode-only/aclgraph)",
                    "accuracy": accuracy value,
                    "error": "error message"
                },
                ...
            ]
        }
    """
    import csv

    metrics = {"timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "results": []}

    if not report_path.exists():
        log_warning(f"报告文件不存在: {report_path}")
        return metrics

    try:
        with open(report_path, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                xlite = row.get("xlite", "").lower() in ["true", "y", "yes", "1"]
                xlite_full_mode = row.get("xlite_full_mode", "").lower() in ["true", "y", "yes", "1"]

                if xlite:
                    if xlite_full_mode:
                        backend = "xlite full"
                    else:
                        backend = "xlite decode-only"
                else:
                    backend = "aclgraph"

                model_name = row.get("model_name", "unknown-model")
                dataset = row.get("dataset", "")
                tp: int = int(row.get("tp_size", 0))
                ep: bool = row.get("ep", "").strip().lower() in ["true", "y", "yes", "1"]
                dp: int = int(row.get("dp_size", 0))
                # `spec_decode` is the current column; fall back to the legacy `mtp_tokens` column
                spec_method, spec_tokens = _parse_spec_decode(row.get("spec_decode") or row.get("mtp_tokens"))
                result = {
                    "model_name": (
                        f"{model_name}+TP{tp}DP{dp}{'EP' if ep else ''}"
                        f"{f'+{spec_method}{spec_tokens}' if spec_tokens > 0 else ''}"
                    ),
                    "dataset": dataset,
                    "backend": backend,
                    # batch_aisbench writes tri-state cells: `n/a` = not run (None), `nan` =
                    # ran but no valid number, otherwise the measured accuracy
                    "accuracy": _parse_accuracy(row.get("accuracy")),
                    "error": row.get("error", "") if row.get("error") else None,
                }
                metrics["results"].append(result)

        log_info(f"解析报告成功，共 {len(metrics['results'])} 条结果")
    except Exception as e:
        log_error(f"解析报告失败: {e}")

    return metrics


def parse_aisbench_markdown_report(report_path: Path) -> dict:
    """
    Parse an accuracy benchmark report file (Markdown format).

    Args:
        report_path: report file path (Markdown)

    Returns:
        Parsed metrics dict.
    """
    metrics = {"timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "results": []}

    if not report_path.exists():
        log_warning(f"报告文件不存在: {report_path}")
        return metrics

    content = report_path.read_text(encoding="utf-8")

    # Row format: | Model | Dataset | TP | EP | DP | Spec | Backend | Metric | Accuracy | Error |
    # Spec cell is `<method>:<num>` (e.g. mtp:3) or n/a (disabled); legacy reports use a bare integer
    table_pattern = re.compile(
        r"\|\s*([^|]+)\s*\|\s*([^|]+)\s*\|\s*(\d+)\s*\|\s*([YN])\s*\|\s*(\d+)\s*\|"
        r"\s*([A-Za-z_]\w*:\d+|n/a|\d+)\s*\|\s*([^|]+)\s*\|\s*([^|]+)\s*\|\s*([\d.]+|n/a|[Nn]a[Nn])\s*\|\s*([^|]*)\s*\|"
    )

    for match in table_pattern.finditer(content):
        backend = match.group(7).strip()
        model_name = match.group(1).strip()
        dataset = match.group(2).strip()
        tp: int = int(match.group(3).strip())
        ep: bool = match.group(4).strip().upper() == "Y"
        dp: int = int(match.group(5).strip())
        spec_method, spec_tokens = _parse_spec_decode(match.group(6))
        result = {
            "model_name": (
                f"{model_name}+TP{tp}DP{dp}{'EP' if ep else ''}"
                f"{f'+{spec_method}{spec_tokens}' if spec_tokens > 0 else ''}"
            ),
            "dataset": dataset,
            "backend": backend,
            "accuracy": _parse_accuracy(match.group(9)),
            "error": match.group(10).strip() if match.group(10).strip() else None,
        }
        metrics["results"].append(result)

    log_info(f"解析Markdown报告成功，共 {len(metrics['results'])} 条结果")
    return metrics


# ====================== within-run accuracy comparison ======================
def _result_group_key(result: dict) -> str:
    """Group results by model+deployment, plus the dataset when present.

    Without the dataset in the key, results for the same model+backend measured on
    different datasets would overwrite each other in the ``{group: {backend: acc}}`` maps.
    """
    dataset = result.get("dataset", "")
    return f"{result['model_name']}+{dataset}" if dataset else result["model_name"]


def analyze_accuracy_within_run(metrics: dict) -> dict:
    """
    Compare xlite vs aclgraph accuracy within a single run and check dataset thresholds.

    The accuracy column is tri-state (as written by batch_aisbench):
    - None: never actually ran (missing weights, server down, eval timeout) -> n/a, no warning
    - NaN: ran but produced no valid accuracy -> nan_accuracy warning
    - number: aclgraph is the baseline (no threshold check); xlite full/decode-only check
      1) accuracy below the dataset's min_accuracy (low_accuracy)
      2) lower than aclgraph by more than the dataset's gap_threshold (xlite_vs_aclgraph)

    Args:
        metrics: current run metrics

    Returns:
        Analysis dict:
        {
            "timestamp": "test time",
            "warnings": [
                {
                    "type": "xlite_vs_aclgraph" | "low_accuracy" | "nan_accuracy",
                    "model_name": "model name",
                    "backend": "backend type",
                    "xlite_accuracy": accuracy (xlite_vs_aclgraph only),
                    "aclgraph_accuracy": accuracy (xlite_vs_aclgraph only),
                    "difference": gap ratio (xlite_vs_aclgraph only),
                    "gap_threshold": gap threshold (xlite_vs_aclgraph only),
                    "accuracy": accuracy (low_accuracy only),
                    "threshold": min accuracy threshold (low_accuracy only),
                },
                ...
            ]
        }
    """
    analysis = {"timestamp": metrics.get("timestamp", ""), "warnings": []}

    # Group by model (+dataset when present, see _result_group_key); remember each group's dataset.
    model_results: dict[str, dict[str, float | None]] = {}  # {model_name: {backend: accuracy}}
    group_dataset: dict[str, str] = {}
    for result in metrics.get("results", []):
        model_name = _result_group_key(result)
        backend = result["backend"]
        model_results.setdefault(model_name, {})
        model_results[model_name][backend] = result.get("accuracy")  # None / NaN / float
        group_dataset.setdefault(model_name, result.get("dataset", ""))

    for model_name, backends in model_results.items():
        aclgraph_acc = backends.get("aclgraph")
        spec = DATASETS.get(group_dataset.get(model_name, ""))
        if spec is None:
            log_warning(f"{model_name}: 未知数据集 `{group_dataset.get(model_name, '')}`，跳过阈值检查")

        # Check every backend; NaN becomes its own nan_accuracy warning, never a numeric comparison.
        for backend, accuracy in backends.items():
            if accuracy is None:
                continue  # not run -> n/a, not a warning
            if math.isnan(accuracy):
                analysis["warnings"].append(
                    {
                        "type": "nan_accuracy",
                        "model_name": model_name,
                        "backend": backend,
                    }
                )
                log_warning(f"{model_name} ({backend}): accuracy=NaN [警告: 精度结果无效]")
            elif spec is not None and backend != "aclgraph":
                # aclgraph is the baseline and skips threshold checks; only xlite backends are checked.
                if accuracy < spec.min_accuracy:
                    analysis["warnings"].append(
                        {
                            "type": "low_accuracy",
                            "model_name": model_name,
                            "backend": backend,
                            "accuracy": accuracy,
                            "threshold": spec.min_accuracy,
                        }
                    )
                    log_warning(
                        f"{model_name} ({backend}): accuracy={accuracy:.2f}% [警告: 精度低于{spec.min_accuracy:g}%阈值]"
                    )
                if (
                    aclgraph_acc is not None
                    and not math.isnan(aclgraph_acc)
                    and aclgraph_acc > 0
                    and aclgraph_acc - accuracy > spec.gap_threshold
                ):
                    difference = aclgraph_acc - accuracy
                    analysis["warnings"].append(
                        {
                            "type": "xlite_vs_aclgraph",
                            "model_name": model_name,
                            "backend": backend,
                            "xlite_accuracy": accuracy,
                            "aclgraph_accuracy": aclgraph_acc,
                            "difference": difference,
                            "gap_threshold": spec.gap_threshold,
                        }
                    )
                    log_warning(
                        f"{model_name} ({backend}): xlite={accuracy:.2f}%, aclgraph={aclgraph_acc:.2f}%, "
                        f"diff={difference:.2f}% [警告: xlite比aclgraph低超过{spec.gap_threshold:g}%]"
                    )

    return analysis


# ====================== report generation ======================
def generate_accuracy_report(metrics: dict, analysis: dict, report_dir: Path) -> tuple[str, str | None]:
    """
    Build the accuracy test report (HTML-styled, for notification messages).

    Returns two strings sent as two notifications (title lines carry the [i/n] index):
    - first: title + summary + detailed data table (no warning details)
    - second (optional): title + warning details (only when warnings exist)

    Warnings fall into classes: xlite_vs_aclgraph (accuracy regression) / low_accuracy /
    nan_accuracy (ran but NaN). Colors: title/stats match the warning state (red when
    warnings, green when clean), never blue; table values are plain text when normal,
    red with a marker when abnormal, `n/a` (plain) when not run.

    Args:
        metrics: current run metrics
        analysis: analysis result dict
        report_dir: report directory

    Returns:
        (report_main, report_warnings)
        - report_main: title, summary, and the detailed data table
        - report_warnings: title and warning details, None when no warnings
    """
    vllm_ascend_version = get_vllm_ascend_version()
    xlite_version = get_xlite_version()

    current_date = "unknown_date"
    if report_dir:
        match = re.search(r"^(\d{8})", str(report_dir.name))
        if match:
            current_date = match.group(1)

    # Group by model (+dataset when present) as in analyze_accuracy_within_run: None = not run (n/a),
    # NaN = ran but invalid (red NaN).
    model_results: dict[str, dict[str, float | None]] = {}
    for result in metrics.get("results", []):
        model_name = _result_group_key(result)
        backend = result["backend"]
        model_results.setdefault(model_name, {})
        model_results[model_name][backend] = result.get("accuracy")  # type: ignore[assignment]

    warnings = analysis.get("warnings", [])
    xlite_warnings = [w for w in warnings if w["type"] == "xlite_vs_aclgraph"]
    low_acc_warnings = [w for w in warnings if w["type"] == "low_accuracy"]
    nan_warnings = [w for w in warnings if w["type"] == "nan_accuracy"]
    total_warnings = len(warnings)

    # Valid accuracy: both None and NaN count as invalid.
    has_valid_metric = any(
        accuracy is not None and not math.isnan(accuracy)
        for backends in model_results.values()
        for accuracy in backends.values()
    )

    ip_address = os.environ.get("MACHINE_IP", "")
    if not ip_address:
        try:
            result = subprocess.run("hostname -I", shell=True, capture_output=True, text=True)
            if result.returncode == 0:
                ip_address = result.stdout.strip().split()[0]
        except Exception as e:
            log_error(f"获取IP地址失败: {e}")
    ip_address = ip_address or "unknown-ip"
    report_path = f"{ip_address}:{report_dir}" if report_dir else ""

    # Body without the title line (_with_title prepends it); title/stat color matches the warning
    # state, never blue (no valid accuracy data is also an abnormal, red state).
    state_color = "red" if total_warnings > 0 or not has_valid_metric else "green"
    header_lines = [
        "",
        f"📌 vllm-ascend 版本: {vllm_ascend_version} ｜ xlite 版本: {xlite_version}",
    ]

    def _with_title(prefix: str, lines: list[str]) -> str:
        """Prepend the title line with its [i/n] notification index and state color."""
        return "\n".join(
            [f'<font color="{state_color}"><b>{prefix} xlite {current_date} 精度测试报告</b></font>', *lines]
        )

    if total_warnings > 0:
        category_text = " ｜ ".join(
            part
            for part in (
                f"📉 精度回退 {len(xlite_warnings)}" if xlite_warnings else "",
                f"🚫 低精度 {len(low_acc_warnings)}" if low_acc_warnings else "",
                f"❓ NaN {len(nan_warnings)}" if nan_warnings else "",
            )
            if part
        )
        header_lines.append(
            f'📊 <font color="red"><b>精度统计</b></font>: 🔥 <font color="red"><b>警告 {total_warnings} 项</b></font>（{category_text}）'
        )
        header_lines.append('🔥 <font color="red"><b>发现精度问题，请关注！</b></font>')
    else:
        header_lines.append(
            '📊 <font color="green"><b>精度统计</b></font>: 🎉 <font color="green"><b>零警告 · 全线绿灯</b></font> 💯'
        )
        header_lines.append('✅ <font color="green"><b>精度正常</b></font>，所有模型符合要求')
    if report_path:
        header_lines.append(f"报告保存路径: {report_path}")
    header_lines.append("")

    # ====== second notification: warning details (only when warnings exist; NaN items included) ======
    report_warnings: str | None = None
    if total_warnings > 0:
        warning_lines = list(header_lines)

        if xlite_warnings:
            warning_lines.append(
                f'📉 <font color="red"><b>xlite 精度显著低于 aclgraph（{len(xlite_warnings)}项）</b></font> 🔥'
            )
            for w in xlite_warnings:
                warning_lines.append(
                    f"- {w['model_name']} ({str(w['backend']).lstrip('xlite ')}): "
                    f"xlite={w['xlite_accuracy']:.2f}%, aclgraph={w['aclgraph_accuracy']:.2f}%, "
                    f'<font color="red"><b>差异 {w["difference"]:.2f}%</b></font>（阈值 {w["gap_threshold"]:g}%）'
                )
            warning_lines.append("")

        if low_acc_warnings:
            warning_lines.append(f'🚫 <font color="red"><b>精度低于最低阈值（{len(low_acc_warnings)}项）</b></font> ⬇️')
            for w in low_acc_warnings:
                warning_lines.append(
                    f"- {w['model_name']} ({str(w['backend']).lstrip('xlite ')}): "
                    f'accuracy=<font color="red"><b>{w["accuracy"]:.2f}%</b></font>（阈值 {w["threshold"]:g}%）'
                )
            warning_lines.append("")

        if nan_warnings:
            warning_lines.append(f'❓ <font color="red"><b>精度结果为 NaN（{len(nan_warnings)}项）</b></font> 🤖')
            warning_lines.append(
                "> 评测未产生有效精度数值（常见原因：模型输出格式异常、评测解析失败、摘要统计缺失），请检查服务器与评测日志。"
            )
            for w in nan_warnings:
                warning_lines.append(f"- {w['model_name']} ({str(w['backend']).lstrip('xlite ')})")
            warning_lines.append("")

        report_warnings = _with_title("[2/2]", warning_lines)

    # All accuracies n/a or NaN: send a short anomaly note instead of an empty table.
    if not has_valid_metric:
        note_lines = list(header_lines)
        note_lines.append('🚨 <font color="red"><b>未获取到有效精度数据</b></font> 👀')
        note_lines.append(
            "本次测试所有精度指标均为 n/a (未运行) 或 NaN，未产生有效数据，请检查测试日志确认是否存在异常。"
        )
        note_lines.append("")
        report_main = _with_title("[1/2]" if report_warnings else "[1/1]", note_lines)
        return report_main, report_warnings

    main_lines = list(header_lines)
    if model_results:
        main_lines.append("📋【详细数据】")
        main_lines.append(" | 模型 | xlite full | xlite decode-only | aclgraph |")
        main_lines.append(" |------|------|------|------|")

        for model_name in sorted(model_results.keys()):
            backends = model_results[model_name]

            def format_accuracy(value: float | None, backend_name: str, model_name: str) -> str:
                if value is None:
                    return "n/a"  # not run
                if math.isnan(value):
                    return '❓<font color="red"><b>NaN</b></font>'
                has_warning = any(
                    w["model_name"] == model_name
                    and w["backend"] == backend_name
                    and w["type"] in ("xlite_vs_aclgraph", "low_accuracy")
                    for w in warnings
                )
                if has_warning:
                    return f'🔥<font color="red"><b>{value:.2f}</b></font>'
                return f"{value:.2f}"

            xlite_full_str = format_accuracy(backends.get("xlite full"), "xlite full", model_name)
            xlite_decode_str = format_accuracy(backends.get("xlite decode-only"), "xlite decode-only", model_name)
            aclgraph_str = format_accuracy(backends.get("aclgraph"), "aclgraph", model_name)

            main_lines.append(f" | {model_name} | {xlite_full_str} | {xlite_decode_str} | {aclgraph_str} |")
        main_lines.append("")

    report_main = _with_title("[1/2]" if report_warnings else "[1/1]", main_lines)

    return report_main, report_warnings


def generate_summary_report(analysis: dict, report_dir: Path) -> str:
    """
    Build the plain-text accuracy summary (saved to a file).

    Args:
        analysis: analysis result dict
        report_dir: report directory

    Returns:
        The report text.
    """
    current_version = get_xlite_version()
    current_commit = get_xlite_commit()
    vllm_ascend_version = get_vllm_ascend_version()
    current_date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    report_lines = [
        "=" * 60,
        "xlite 每日精度测试报告",
        "=" * 60,
        f"xlite 版本: {current_version}",
        f"xlite commit: {current_commit}",
        f"vllm-ascend 版本: {vllm_ascend_version}",
        f"测试时间: {current_date}",
        "精度阈值: 按数据集定义 (见 dataset_spec.py 的 DatasetSpec)",
        "=" * 60,
    ]

    warnings = analysis.get("warnings", [])
    if warnings:
        report_lines.append("\n[警告] 检测到以下问题:")

        xlite_warnings = [w for w in warnings if w["type"] == "xlite_vs_aclgraph"]
        low_acc_warnings = [w for w in warnings if w["type"] == "low_accuracy"]
        nan_warnings = [w for w in warnings if w["type"] == "nan_accuracy"]

        if xlite_warnings:
            report_lines.append("\n  xlite 精度低于 aclgraph:")
            for w in xlite_warnings:
                report_lines.append(
                    f"    - {w['model_name']} ({w['backend']}): "
                    f"xlite={w['xlite_accuracy']:.2f}%, aclgraph={w['aclgraph_accuracy']:.2f}%, "
                    f"差异 {w['difference']:.2f}% (阈值 {w['gap_threshold']:g}%)"
                )

        if low_acc_warnings:
            report_lines.append("\n  精度低于最低阈值:")
            for w in low_acc_warnings:
                report_lines.append(
                    f"    - {w['model_name']} ({w['backend']}): "
                    f"accuracy={w['accuracy']:.2f}% (低于阈值 {w['threshold']:g}%)"
                )

        if nan_warnings:
            report_lines.append("\n  精度结果为 NaN (未产生有效数值):")
            for w in nan_warnings:
                report_lines.append(f"    - {w['model_name']} ({w['backend']}): accuracy=NaN")
    else:
        report_lines.append("\n[正常] 所有模型精度符合要求")

    report_lines.append("\n" + "=" * 60)
    report_lines.append(f"报告目录: {report_dir}")
    report_lines.append("=" * 60)

    return "\n".join(report_lines)


# ====================== main ======================
def main():
    """
    Run the full automated accuracy-test flow.

    Steps:
    1. parse arguments
    2. pull the latest code
    3. build the project
    4. install the wheel
    5. run the accuracy benchmark
    6. parse the report
    7. compare xlite vs aclgraph accuracy within the run
    8. check the minimum accuracy thresholds
    9. generate and send reports
    10. return the exit code
    """
    default_model_args = (
        "--models Qwen3-30B-A3B --tps 8 --eps 1 --dps 1 --datasets ceval --xlite 2 1 0 --broadcast-xlite"
    )
    parser = argparse.ArgumentParser(description="xlite 每日自动化精度测试机器人")
    parser.add_argument(
        "-args",
        "--model-args",
        type=str,
        default=default_model_args,
        help=f"模型参数字符串，格式参考 batch_aisbench.py 的参数格式 (default: {default_model_args}）",
    )
    parser.add_argument("-p", "--skip-pull", action="store_true", help="跳过代码拉取")
    parser.add_argument("-b", "--skip-build", action="store_true", help="跳过编译")
    parser.add_argument(
        "-r", "--receiver", type=str, default="927280411401503971", help="接收者ID (default: 927280411401503971)"
    )
    parser.add_argument(
        "-rd", "--report-dir", type=str, default=None, help="指定已有的报告目录（调试模式，跳过拉取、编译、测试步骤）"
    )
    parser.add_argument(
        "-e", "--env-type", type=str, default="yellow", choices=["blue", "yellow"], help="环境类型 (default: yellow)"
    )
    parser.add_argument(
        "--reference-commit",
        type=str,
        default=os.environ.get("XLITE_BOT_REFCOMMIT", ""),
        help="指定复用前期某个 xlite commit hash 测试",
    )
    parser.add_argument("-d", "--debug", action="store_true", help="调试模式，直接输出测试过程到stdout")
    parser.add_argument("--timeout", type=int, default=2 * 3600, help="ais_bench 子进程超时时间（秒），默认 2h = 7200s")
    parser.add_argument("--retry", type=int, default=3, help="ais_bench 失败时的重试次数，默认 3")
    parser.add_argument("--vllm-timeout", type=int, default=1800, help="vLLM 服务器启动超时时间（秒），默认 1800s")

    args = parser.parse_args()

    set_env_type(args.env_type)
    set_machine_ip(os.environ.get("MACHINE_IP", ""))

    setup_logging(REPORT_DIR / "daily_logs", log_prefix="daily_aisbench")
    log_info("日志文件路径已设置")

    log_info("=" * 60)
    log_info("xlite 每日自动化精度测试机器人启动")
    log_info(f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log_info(f"环境类型: {args.env_type}")
    log_info("=" * 60)

    if args.report_dir:
        log_info("调试模式：使用指定的报告目录，跳过拉取、编译、测试步骤")
        report_dir = Path(args.report_dir)
        if not report_dir.exists():
            log_error(f"指定的报告目录不存在: {report_dir}")
            sys.exit(1)
        log_info(f"使用报告目录: {report_dir}")
    else:
        if not args.skip_pull and not pull_latest_code():
            log_error("代码拉取失败，终止执行")
            sys.exit(1)

        wheel_path = None
        if not args.skip_build:
            success, wheel_path = build_project(REPORT_DIR)
            if not success:
                log_error("编译失败，终止执行")
                sys.exit(1)

        if wheel_path and not install_wheel(wheel_path):
            log_error("wheel 包安装失败，终止执行")
            sys.exit(1)

        report_dir = run_aisbench_benchmark(
            model_args=args.model_args,
            debug=args.debug,
            reference_commit=args.reference_commit,
            timeout=args.timeout,
            retry=args.retry,
            vllm_timeout=args.vllm_timeout,
        )
        if not report_dir:
            log_error("精度基准测试失败，终止执行")
            sys.exit(1)

    csv_reports = list(report_dir.glob("aisbench_results.csv"))
    md_reports = list(report_dir.glob("aisbench_results.md"))

    if csv_reports:
        current_report = csv_reports[0]
        current_metrics = parse_aisbench_report(current_report)
    elif md_reports:
        current_report = md_reports[0]
        current_metrics = parse_aisbench_markdown_report(md_reports[0])
    else:
        log_error("未找到精度测试报告文件")
        sys.exit(1)

    log_info(f"当前版本报告: {current_report}")

    current_json = report_dir / "metrics_current.json"
    save_metrics_json(current_metrics, current_json)

    analysis_result = analyze_accuracy_within_run(current_metrics)

    analysis_json = report_dir / "analysis.json"
    save_metrics_json(analysis_result, analysis_json)

    summary_report = generate_summary_report(analysis_result, report_dir)
    report_main, report_warnings = generate_accuracy_report(current_metrics, analysis_result, report_dir)

    summary_file = report_dir / "daily_summary.txt"
    summary_file.write_text(summary_report, encoding="utf-8")
    log_info(f"总结报告已保存至: {summary_file}")

    print("\n" + summary_report)

    warnings = analysis_result.get("warnings", [])
    if report_warnings is not None:
        # With warnings: two notifications [1/2] data + [2/2] warning details.
        log_warning("检测到精度警告，发送通知 [1/2] 数据 + [2/2] 警告详情")
        send_notification(report_main, args.receiver)
        send_notification(report_warnings, args.receiver)
    else:
        log_success("所有模型精度符合要求")
        send_notification(report_main, args.receiver)

    has_warnings = len(warnings) > 0

    if has_warnings:
        log_warning(f"检测到精度警告。报告已保存至: {report_dir}")
        log_success("自动化精度测试完成!")
        return 2

    log_success("自动化精度测试完成!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
