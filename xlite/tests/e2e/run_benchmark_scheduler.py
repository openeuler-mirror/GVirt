#!/usr/bin/env python3
"""
GVirt daily test bot scheduler.

Scheduled jobs via the `schedule` library.

Install dependency:
    pip install schedule

Usage:
    python3 run_benchmark_scheduler.py

Features:
    - runs the test automatically every day at 02:00 by default
    - exits cleanly on Ctrl+C
    - logs to a file
    - supports a custom run time
"""

import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Literal

import schedule

# ====================== config ======================
SCRIPT_DIR = Path(__file__).parent
PYTHON_CMD = sys.executable

DEFAULT_RECEIVER = "927280411401503971"
DEFAULT_RUN_TIME = "20:00"


class BenchmarkScheduler:
    """Test job scheduler."""

    def __init__(
        self,
        type: Literal["bench", "accuracy"] = "bench",
        script: Path = SCRIPT_DIR / "daily_benchmark_bot.py",
        online_models: str = "moe",
        receiver: str = DEFAULT_RECEIVER,
        run_time: str = DEFAULT_RUN_TIME,
        log_file: Path = SCRIPT_DIR / "scheduler.log",
        debug: bool = False,
        timeout: int = 4 * 3600,
        retry: int = 3,
        vllm_timeout: int = 1800,
        offline_only: bool = False,
        offline_models: str | None = None,
        model_args: str | None = None,
    ):
        self.type = type
        self.script = script.resolve()
        self.online_models = online_models
        self.receiver = receiver
        self.run_time = run_time
        self.running = True
        self.log_file = log_file
        self.debug = debug
        self.timeout = timeout
        self.retry = retry
        self.vllm_timeout = vllm_timeout
        self.offline_only = offline_only
        self.offline_models = offline_models
        self.model_args = model_args

        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

    def _signal_handler(self, signum, frame):
        """Handle exit signals."""
        self.log(f"收到信号 {signum}，准备退出...")
        self.running = False

    def log(self, message):
        """Log a message."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_line = f"[{timestamp}] {message}"
        print(log_line)

        try:
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(log_line + "\n")
        except Exception as e:
            print(f"写入日志失败: {e}")

    def run_benchmark(self):
        """Run the benchmark task."""
        self.log("=" * 60)
        self.log(f"开始执行每日测试任务 - {self.type.upper()} - 在线模型: {self.online_models}")
        self.log("=" * 60)

        try:
            cmd = [
                PYTHON_CMD,
                str(self.script),
                "--online-models",
                self.online_models,
                "--receiver",
                self.receiver,
            ]
            if self.offline_only:
                # offline_only=True skips online and runs only the offline bench (the bot's --offline-bench)
                cmd.append("--offline-bench")
            if self.offline_models:
                # The offline model list passes through for the bot to validate; omitted = run all
                cmd.extend(["--offline-models", self.offline_models])

            self.log(f"执行命令: {' '.join(cmd)}")

            result = subprocess.run(cmd, cwd=SCRIPT_DIR, capture_output=not self.debug, text=True)

            if result.stdout:
                self.log(f"标准输出:\n{result.stdout}")

            if result.stderr:
                self.log(f"标准错误:\n{result.stderr}")

            if result.returncode == 0:
                self.log("✅ 测试任务执行成功")
            elif result.returncode == 2:
                self.log("⚠️  测试完成但检测到性能劣化")
            else:
                self.log(f"❌ 测试任务执行失败，返回码: {result.returncode}")

        except Exception as e:
            self.log(f"❌ 执行测试任务时发生异常: {e}")

        self.log("=" * 60)
        self.log("测试任务结束")
        self.log("=" * 60)

    def run_accuracy(self):
        """Run the accuracy test task."""
        self.log("=" * 60)
        self.log(f"开始执行每日精度测试任务 - {self.type.upper()}")
        self.log("=" * 60)

        try:
            cmd = [
                PYTHON_CMD,
                str(self.script),
                "--model-args",
                self.model_args,
                "--receiver",
                self.receiver,
                "--timeout",
                str(self.timeout),
                "--retry",
                str(self.retry),
                "--vllm-timeout",
                str(self.vllm_timeout),
            ]
            if self.debug:
                cmd.append("--debug")

            self.log(f"执行命令: {' '.join(cmd)}")

            result = subprocess.run(cmd, cwd=SCRIPT_DIR, capture_output=not self.debug, text=True)

            if result.stdout:
                self.log(f"标准输出:\n{result.stdout}")

            if result.stderr:
                self.log(f"标准错误:\n{result.stderr}")

            if result.returncode == 0:
                self.log("✅ 精度测试任务执行成功，无警告")
            elif result.returncode == 2:
                self.log("⚠️  精度测试完成但检测到精度警告")
            else:
                self.log(f"❌ 精度测试任务执行失败，返回码: {result.returncode}")

        except Exception as e:
            self.log(f"❌ 执行精度测试任务时发生异常: {e}")

        self.log("=" * 60)
        self.log("精度测试任务结束")
        self.log("=" * 60)

    def setup_schedule(self):
        """Set up the scheduled task."""
        self.log(f"设置定时任务: 每天 {self.run_time} 执行")
        task = self.run_benchmark if self.type == "bench" else self.run_accuracy
        schedule.every().day.at(self.run_time).do(task)

        next_run = schedule.next_run()
        if next_run:
            self.log(f"下次执行时间: {next_run.strftime('%Y-%m-%d %H:%M:%S')}")

    def run(self):
        """Run the scheduler."""
        self.log("========================================")
        self.log("GVirt 每日测试机器人调度器启动")
        self.log("========================================")
        self.log(f"Python 解释器: {PYTHON_CMD}")
        self.log(f"测试脚本: {self.script}")
        if self.type == "bench":
            self.log(f"在线模型: {self.online_models}")
        else:
            self.log(f"精度模型参数: {self.model_args}")
        self.log(f"接收者ID: {self.receiver}")
        self.log(f"执行时间: 每天 {self.run_time}")
        self.log(f"日志文件: {self.log_file}")
        if self.type == "bench":
            self.log(f"仅离线 bench: {'是' if self.offline_only else '否 (默认: 在线→离线 两阶段)'}")
        self.log("========================================")

        self.setup_schedule()

        self.log("调度器已启动，等待定时任务...")
        self.log("按 Ctrl+C 退出")

        while self.running:
            try:
                schedule.run_pending()
                time.sleep(60)  # check once a minute
            except KeyboardInterrupt:
                subprocess.run(
                    ["pkill", "-e", "-f", "-9", "VLLM|vllm|ais_bench|aisbench"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                self.log("已终止所有相关进程")
                break
            except Exception as e:
                self.log(f"调度器运行异常: {e}")
                time.sleep(60)

        self.log("调度器已停止")


def main():
    """Entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="GVirt 每日测试机器人调度器")
    parser.add_argument(
        "-s",
        "--script",
        type=str,
        choices=["bench", "accuracy"],
        default="bench",
        help="测试脚本类型，bench: 性能测试，accuracy: 准确率测试，默认 bench",
    )
    parser.add_argument(
        "-l", "--log", type=Path, default=None, help=f"日志文件路径，默认 {SCRIPT_DIR}/scheduler-[bench|accuracy].log"
    )
    parser.add_argument(
        "-m",
        "--online-models",
        type=str,
        default="moe",
        help="*性能*测试在线模型类型 (原子 moe/moe_quant/moe_quant_a3/glm5_2_dummy/glm53_flash_dummy/deepseek_v4_1_dummy, 预设 moe_mix/quant/all, "
        "或逗号列表如 moe,glm5_2_dummy)，默认 moe；仅 bench 模式有效 (透传给 daily_benchmark_bot.py 校验)",
    )
    default_model_args = (
        "--models Qwen3-VL-30B-A3B-Instruct Qwen3-32B-w8a8-nopdmix",
        "2~Qwen3-30B-A3B-Instruct-2507 2~MiniMax-M2.7-w8a8-QuaRot 2~GLM-4.7-W8A8-floatmtp",
        "--tps 2 4 4 2 8 4 8 8",
        "--dps 2 1 1 2 1 2 1 1",
        "--eps 1 0 1",  # will expand the rest of the eps values with 1
        "--specs 7~0 3",  # the last GLM-4.7 run enabled with MTP + 3 speculative tokens
        # per-model dataset entries: the VL model runs mmmu with 256 prompts, the rest default to ceval
        f"--datasets {os.environ.get('XLITE_AISBENCH_DATASETS', 'mmmu:256 ceval')}",
        f"--num-prompts {int(os.environ.get('XLITE_AISBENCH_NUM_PROMPTS', 128))}",
        f"--max-num-seqs {int(os.environ.get('XLITE_AISBENCH_MNS', 512))}",
        f"--max-model-len {int(os.environ.get('XLITE_AISBENCH_MML', 8192))}",
        f"--max-num-batched-tokens {int(os.environ.get('XLITE_AISBENCH_MNT', 8192))}",
        f"--gpu-memory-utilization {float(os.environ.get('XLITE_AISBENCH_GMU', 0.92))}",
        "--xlite 2 1 0",
        "--broadcast-xlite",
    )
    if aisbench_xargs := os.environ.get("XLITE_AISBENCH_EXTRA_ARGS", "").strip().strip('"').strip("'"):
        # `=` form is required: a value starting with `-` (e.g. `--reuse`) would otherwise be
        # parsed as an (unknown) flag of batch_aisbench.py instead of the option's value
        default_model_args += (f'--extra-aisbench-args="{aisbench_xargs}"',)
    parser.add_argument(
        "-args",
        "--model-args",
        type=str,
        default=" ".join(default_model_args),
        help=f"*精度*测试模型参数字符串，格式参考 batch_aisbench.py 的参数格式 (仅 accuracy 模式有效，默认: {default_model_args})",
    )
    parser.add_argument(
        "-r", "--receiver", type=str, default=DEFAULT_RECEIVER, help="接收者ID，默认 927280411401503971"
    )
    parser.add_argument("-rt", "--run-time", type=str, default=DEFAULT_RUN_TIME, help="执行时间 (HH:MM)，默认 02:00")
    parser.add_argument("-rn", "--run-now", action="store_true", help="立即执行一次测试，然后启动调度器")
    parser.add_argument("-d", "--debug", action="store_true", help="调试模式，直接输出测试过程到stdout")
    parser.add_argument(
        "-o",
        "--offline-only",
        action="store_true",
        help="仅跑离线 bench (跳过在线性能测试); 默认为 先在线→再离线 两阶段; 仅 bench 模式有效",
    )
    parser.add_argument(
        "-om",
        "--offline-models",
        type=str,
        default=None,
        help="离线 bench 模型列表 (逗号分隔, 如 glm5_w8a8,deepseek_v4_w8a8); 不传则跑全部 (仅 bench 模式有效)",
    )
    parser.add_argument("--timeout", type=int, default=2 * 3600, help="ais_bench 子进程超时时间（秒），默认 2h = 7200s")
    parser.add_argument("--retry", type=int, default=3, help="ais_bench 失败时的重试次数，默认 3")
    parser.add_argument("--vllm-timeout", type=int, default=1800, help="vLLM 服务器启动超时时间（秒），默认 1800s")

    args = parser.parse_args()

    if args.script == "bench":
        script_path = SCRIPT_DIR / "daily_benchmark_bot.py"
    else:
        script_path = SCRIPT_DIR / "daily_aisbench_bot.py"
    log_file = args.log if args.log else SCRIPT_DIR / f"scheduler-{args.script}.log"

    scheduler = BenchmarkScheduler(
        type=args.script,
        script=script_path,
        online_models=args.online_models,
        receiver=args.receiver,
        run_time=args.run_time,
        log_file=log_file,
        debug=args.debug,
        timeout=args.timeout,
        retry=args.retry,
        vllm_timeout=args.vllm_timeout,
        offline_only=args.offline_only,
        offline_models=args.offline_models,
        model_args=args.model_args,
    )

    if args.run_now:
        scheduler.log("立即执行测试...")
        if args.script == "bench":
            scheduler.run_benchmark()
        else:
            scheduler.run_accuracy()

    scheduler.run()


if __name__ == "__main__":
    main()
