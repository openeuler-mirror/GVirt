#!/usr/bin/env python3
"""
Shared utilities for the xlite daily automation bots.

Provides the base facilities shared by both bot scripts:
- logging helpers
- command execution
- proxy setup (for networked commands)
- code pull and project build
- version info
- notification sending

Usage:
    from daily_bot_utils import (
        Colors, log_info, log_success, log_warning, log_error,
        setup_logging, run_command,
        pull_latest_code, build_project, install_wheel,
        get_xlite_version, get_xlite_commit,
        save_metrics_json, load_metrics_json,
        send_notification, should_disable_xccl, detect_model_device,
        expand_values, pad_to_last, tile_each,
        get_proxy_source_cmd, env_with_proxy
    )
"""

import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

# ====================== path config ======================
PROJECT_ROOT = Path("/workspaces/code/opencode/GVirt")
XLITE_DIR = PROJECT_ROOT / "xlite"
E2E_DIR = XLITE_DIR / "tests" / "e2e"

# ====================== global config ======================
WEBHOOK_URL = "http://cid-service.huawei.com/service-ldap/msg/espace"
# Byte cap per message (UTF-8 bytes after the \n-></br> replacement): beyond it the platform
# reports success but silently drops the message, so send_notification splits at line/scenario
# boundaries. ~4300B is the safe empirical value (4495B delivered, 5055B lost).
MAX_MESSAGE_BYTES = 4300
MACHINE_IP = ""
# Environment type, 'yellow' or 'blue' (overridable via the XLITE_ENV_TYPE env var so child
# processes like batch_aisbench see it too). yellow needs `source /home/env.sh`, blue doesn't.
ENV_TYPE = os.environ.get("XLITE_ENV_TYPE", "yellow")


# ====================== logging helpers ======================
class Colors:
    """Terminal color constants for log pretty-printing."""

    RED = "\033[91m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    BLUE = "\033[94m"
    RESET = "\033[0m"


LOG_FILE: Path | None = None


def setup_logging(report_dir: Path, log_prefix: str = "daily_bot"):
    """
    Set the log file path.

    Args:
        report_dir: report directory
        log_prefix: log filename prefix (e.g. 'daily_benchmark', 'daily_aisbench')
    """
    global LOG_FILE

    report_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    LOG_FILE = report_dir / f"{log_prefix}_{timestamp}.log"


def move_log_file(new_report_dir: Path) -> Path | None:
    """
    Move the log file into a new report directory.

    Args:
        new_report_dir: the new report directory

    Returns:
        The new log file path
    """
    global LOG_FILE
    if LOG_FILE and LOG_FILE.exists():
        old_log_file = LOG_FILE
        new_log_file = new_report_dir / old_log_file.name
        try:
            shutil.move(str(old_log_file), str(new_log_file))
            LOG_FILE = new_log_file
            log_info(f"日志文件已移动到: {LOG_FILE}")
            return new_log_file
        except Exception as e:
            log_warning(f"移动日志文件失败: {e}")
    return None


def _write_to_file(msg: str):
    """
    Append a message to the log file.

    Args:
        msg: message to write
    """
    if LOG_FILE:
        try:
            with open(LOG_FILE, "a", encoding="utf-8") as f:
                f.write(msg + "\n")
        except Exception as e:
            print(f"写入日志文件失败: {e}")


def log_info(msg: str):
    """Log at info level (blue)."""
    formatted_msg = f"[INFO] {msg}"
    print(f"{Colors.BLUE}{formatted_msg}{Colors.RESET}")
    _write_to_file(formatted_msg)


def log_success(msg: str):
    """Log a success (green)."""
    formatted_msg = f"[SUCCESS] {msg}"
    print(f"{Colors.GREEN}{formatted_msg}{Colors.RESET}")
    _write_to_file(formatted_msg)


def log_warning(msg: str):
    """Log a warning (yellow)."""
    formatted_msg = f"[WARNING] {msg}"
    print(f"{Colors.YELLOW}{formatted_msg}{Colors.RESET}")
    _write_to_file(formatted_msg)


def log_error(msg: str):
    """Log an error (red)."""
    formatted_msg = f"[ERROR] {msg}"
    print(f"{Colors.RED}{formatted_msg}{Colors.RESET}")
    _write_to_file(formatted_msg)


# ====================== list-parameter helpers ======================
# List helpers shared by batch_aisbench.py's per-model parameters (--models/--tps/--datasets etc.).

_RE_REPEAT_ENTRY = re.compile(r"^([1-9]\d*)\s*[~\*]\s*(.+)\s*$")


def expand_values(values: list[str], cast: Callable[[str], Any] = str, name: str = "entry") -> list[Any]:
    """
    Expand `N~<value>` / `N*<value>` entries to N copies and cast each value.

    The `N~` prefix is optional (defaults to 1 copy). For example:
        ["3~Qwen3-30B", "Qwen3-32B"] -> ["Qwen3-30B"] * 3 + ["Qwen3-32B"]
        (["2~4", "8"], int) -> [4, 4, 8]

    Note: `*` also works as the separator, but `~` is less confusable with shell globs.
    """
    expanded: list[str] = []
    for entry in values:
        match = _RE_REPEAT_ENTRY.match(entry)
        if match:
            expanded.extend([match.group(2)] * int(match.group(1)))
        else:
            expanded.append(entry)
    try:
        return [cast(v) for v in expanded]
    except ValueError as e:
        raise ValueError(f"Invalid {name} value: {e}") from e


def pad_to_last(values: list[Any], n: int) -> list[Any]:
    """Pad the list to length n by repeating the last entry."""
    return values + [values[-1]] * (n - len(values))


def tile_each(values: list[Any], n: int) -> list[Any]:
    """Repeat every entry n times: [A, B] with n=2 -> [A, A, B, B]"""
    return [v for v in values for _ in range(n)]


# ====================== config setters ======================
def set_env_type(env_type: str):
    """
    Set the environment type.

    Args:
        env_type: environment type ('blue' or 'yellow')
    """
    global ENV_TYPE
    ENV_TYPE = env_type
    # Mirror to the env var so child processes (e.g. batch_aisbench.py) see the type too.
    os.environ["XLITE_ENV_TYPE"] = env_type
    # Cached proxy vars are stale after an env-type change.
    global _PROXY_ENV_VARS
    _PROXY_ENV_VARS = None


def set_machine_ip(ip: str):
    """
    Set the machine IP address.

    Args:
        ip: IP address
    """
    global MACHINE_IP
    MACHINE_IP = ip


# ====================== proxy helpers ======================
# Proxy script path for the yellow env; blue reaches the internet directly.
PROXY_ENV_SCRIPT = "/home/env.sh"

_PROXY_ENV_VARS: dict[str, str] | None = None


def get_proxy_source_cmd() -> str:
    """
    Shell command prefix: sources the proxy script in the yellow env, empty elsewhere.

    Used to inject the proxy when running networked commands in a local bash subprocess
    (git clone etc.):
    ``run_command(["bash", "-c", f"{get_proxy_source_cmd()}git clone ..."])``
    """
    if ENV_TYPE == "yellow" and os.path.exists(PROXY_ENV_SCRIPT):
        return f"source {PROXY_ENV_SCRIPT} && "
    return ""


def proxy_env() -> dict[str, str]:
    """
    Env vars set by the proxy script (merged by env_with_proxy(); rarely used directly).

    In the yellow env with the script present, sources it in bash and extracts the
    added/changed variables (result cached); otherwise returns an empty dict.
    """
    global _PROXY_ENV_VARS
    if _PROXY_ENV_VARS is None:
        _PROXY_ENV_VARS = {}
        if ENV_TYPE == "yellow" and os.path.exists(PROXY_ENV_SCRIPT):
            try:
                res = subprocess.run(
                    ["bash", "-c", f"set -a; source {PROXY_ENV_SCRIPT} >/dev/null 2>&1; env -0"],
                    capture_output=True,
                )
                if res.returncode == 0:
                    current = dict(os.environ)
                    for entry in res.stdout.split(b"\0"):
                        key, sep, value = entry.partition(b"=")
                        if sep:
                            key_s = key.decode(errors="replace")
                            value_s = value.decode(errors="replace")
                            # `_` is the child bash's last-command artifact, not proxy config
                            if key_s != "_" and current.get(key_s) != value_s:
                                _PROXY_ENV_VARS[key_s] = value_s
            except Exception as e:
                log_warning(f"解析代理脚本 {PROXY_ENV_SCRIPT} 失败: {e}")
                _PROXY_ENV_VARS = {}
    return dict(_PROXY_ENV_VARS)


def env_with_proxy() -> dict[str, str]:
    """
    Current env vars plus the proxy script's additions, for use as a subprocess env.

    Proxy vars merge via setdefault: variables already present in the caller's
    environment win (e.g. a proxy set at process start is kept), the script only fills
    gaps. Loopback addresses never go through the proxy (eval clients must reach the
    local vLLM servers directly)::

        subprocess.run(["git", "clone", url], env=env_with_proxy())
    """
    env = dict(os.environ)
    for key, value in proxy_env().items():
        env.setdefault(key, value)
    env.setdefault("no_proxy", "localhost,127.0.0.1,::1")
    env.setdefault("NO_PROXY", "localhost,127.0.0.1,::1")
    return env


# ====================== command execution ======================
def run_command(
    cmd: list[str], cwd: Path | None = None, check: bool = True, show_output: bool = False
) -> tuple[int, str, str]:
    """
    Run a shell command and return the result.

    Args:
        cmd: command and argument list
        cwd: working directory
        check: when True, a non-zero exit code raises
        show_output: stream the command's output live

    Returns:
        (return code, stdout, stderr)
    """
    log_info(f"执行命令: {' '.join(cmd)}")

    if show_output:
        result = subprocess.run(cmd, cwd=cwd, text=True)
        if check and result.returncode != 0:
            log_error(f"命令执行失败，返回码: {result.returncode}")
            raise subprocess.CalledProcessError(result.returncode, cmd)
        return result.returncode, result.stdout or "", result.stderr or ""
    else:
        result = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
        if check and result.returncode != 0:
            log_error(f"命令执行失败: {result.stderr}")
            raise subprocess.CalledProcessError(result.returncode, cmd)
        return result.returncode, result.stdout, result.stderr


def check_subprocess_result(res: subprocess.CompletedProcess, error_message: str):
    """Raise with the captured stderr when a subprocess exited non-zero."""
    if res.returncode != 0:
        raise RuntimeError(f"{error_message}: {res.stderr.decode('utf-8') if res.stderr else 'No error message'}")


# ====================== local command execution ======================
def run_local(cmd: str, check: bool = True, show_output: bool = False) -> tuple[int, str, str]:
    """
    Run a shell command locally.

    Args:
        cmd: command to run
        check: when True, a non-zero exit code raises
        show_output: stream the command's output live

    Returns:
        (return code, stdout, stderr)
    """
    log_info(f"在本地执行: {cmd}")
    return run_command(["bash", "-c", cmd], check=check, show_output=show_output)


def copy_local(src: str, dst: Path) -> bool:
    """
    Copy a file locally.

    Args:
        src: source file path
        dst: destination file path

    Returns:
        True on success, False on failure
    """
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        log_info(f"复制 {src} 到 {dst}")
        run_command(["cp", src, str(dst)])
        return True
    except Exception as e:
        log_error(f"复制文件失败: {e}")
        return False


# ====================== code pull ======================
def pull_latest_code() -> bool:
    """
    Pull the latest code from the remote repo locally.

    Steps:
    1. remove the project root and clone the remote repo
    2. optionally check out a given commit/branch/tag

    Returns:
        True on success, False on failure
    """
    log_info("开始拉取最新代码...")

    REPO_URL = os.environ.get("XLITE_REPO_URL", "https://atomgit.com/openeuler/GVirt.git")
    REPO_BRANCH = os.environ.get("XLITE_REPO_BRANCH", "master")
    # Optional post-pull checkout of a commit/branch/tag; defaults to latest master.
    REPO_COMMIT = os.environ.get("XLITE_REPO_COMMIT", "")

    # Source env.sh only in the yellow env.
    env_prefix = get_proxy_source_cmd()

    try:
        log_info("在本地拉取代码...")
        run_local(f"rm -rf {PROJECT_ROOT}")
        run_local(f"mkdir -p {PROJECT_ROOT.parent}")
        run_local(f"{env_prefix}git clone -b {REPO_BRANCH} {REPO_URL} {PROJECT_ROOT}")
        if REPO_COMMIT:
            run_local(f"{env_prefix}git -C {PROJECT_ROOT} checkout {REPO_COMMIT}")
        log_success("仓库克隆成功!")
        return True
    except Exception as e:
        log_error(f"仓库克隆失败: {e}")
        return False


# ====================== project build ======================
def get_python_version() -> str:
    """
    Get the current Python version.

    Returns:
        Version string (e.g. '3.11.13')
    """
    return f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"


def get_xlite_lib_path() -> Path:
    """
    Locate the xlite library path.

    Returns:
        The xlite library path
    """
    xlite_path = None

    for path in sys.path:
        if "site-packages" in path:
            current_path = Path(path) / "xlite"
            if current_path.exists() and current_path.is_dir():
                xlite_path = current_path
                log_success(f"成功找到 xlite 路径: {xlite_path}")
                break

    if not xlite_path:
        log_warning("未在 sys.path 中找到 xlite 库")
        full_ver = get_python_version()
        ver = f"{sys.version_info.major}.{sys.version_info.minor}"
        xlite_path = Path(f"/usr/local/python{full_ver}/lib/python{ver}/site-packages/xlite")
        log_warning(f"使用默认备用路径: {xlite_path}")

    # Add the parent to sys.path so xlite imports resolve.
    if xlite_path.exists():
        sys.path.append(str(xlite_path.parent))
    else:
        log_error(f"最终路径仍不存在: {xlite_path}")

    return xlite_path


def build_project(report_dir: Path) -> tuple[bool, Path | None]:
    """
    Build the xlite project locally and copy the wheel into the report dir.

    Steps:
    1. clean Python caches from the project dir
    2. uninstall the old version
    3. build the wheel in a standalone dir
    4. clean build caches
    5. copy the wheel into the report dir

    Args:
        report_dir: report directory (stores the wheel)

    Returns:
        (success flag, wheel path)
    """
    log_info("开始编译项目...")
    try:
        # Source env.sh only in the yellow env.
        env_prefix = get_proxy_source_cmd()

        log_info("清理项目目录中的 Python 缓存...")
        run_local(
            f"find {XLITE_DIR} -type d -name '__pycache__' -exec rm -rf {{}} + 2>/dev/null || true",
            check=False,
        )
        run_local(f"find {XLITE_DIR} -name '*.pyc' -delete 2>/dev/null || true", check=False)
        run_local(
            f"rm -rf {XLITE_DIR}/build {XLITE_DIR}/dist {XLITE_DIR}/*.egg-info 2>/dev/null || true",
            check=False,
        )

        run_local("pip uninstall --yes xlite", check=False)

        build_dir = "/tmp/xlite_build"

        log_info(f"使用独立构建目录: {build_dir}")
        run_local(f"rm -rf {build_dir} && mkdir -p {build_dir}", check=False)

        ascend_lib_path = "/usr/local/Ascend/ascend-toolkit/8.3.RC2/fwkacllib/lib64:/usr/local/Ascend/ascend-toolkit/8.3.RC2/atc/lib64:/usr/local/Ascend/ascend-toolkit/8.3.RC2/aarch64-linux/lib64:/usr/local/Ascend/ascend-toolkit/8.3.RC2/runtime/lib64:/usr/local/Ascend/ascend-toolkit/8.3.RC2/aarch64-linux/devlib"
        ascend_bin_path = "/usr/local/Ascend/ascend-toolkit/8.3.RC2/atc/bin:/usr/local/Ascend/ascend-toolkit/8.3.RC2/aarch64-linux/bin:/usr/local/Ascend/ascend-toolkit/8.3.RC2/compiler/bin:/usr/local/Ascend/ascend-toolkit/8.3.RC2/aarch64-linux/ccec_compiler/bin"
        run_local(
            f"{env_prefix}cd {XLITE_DIR} && PATH={ascend_bin_path}:$PATH LD_LIBRARY_PATH={ascend_lib_path}:$LD_LIBRARY_PATH PYTHONPYCACHEPREFIX={build_dir}/pycache python setup.py bdist_wheel --dist-dir {build_dir}/dist",
            show_output=True,
        )

        exitcode, stdout, _ = run_local(f"ls {build_dir}/dist/xlite-*.whl 2>/dev/null || echo 'NOT_FOUND'")

        if "NOT_FOUND" in stdout or not stdout.strip():
            log_error("未找到生成的 wheel 文件")
            return False, None

        wheel_name = stdout.strip().split("/")[-1]
        wheel_src_path = f"{build_dir}/dist/{wheel_name}"

        local_wheel_path = Path(report_dir) / "wheels" / wheel_name
        if not copy_local(wheel_src_path, local_wheel_path):
            log_error("复制 wheel 包失败")
            return False, None

        run_local(f"rm -rf {build_dir}", check=False)

        log_success(f"项目编译成功! wheel 包: {local_wheel_path}")
        return True, local_wheel_path
    except Exception as e:
        log_error(f"项目编译失败: {e}")
        return False, None


def install_wheel(wheel_path: Path) -> bool:
    """
    Install a wheel package locally.

    Args:
        wheel_path: wheel package path

    Returns:
        True on success, False on failure
    """
    log_info(f"安装 {wheel_path.name}...")
    try:
        run_command(["pip", "uninstall", "--yes", "xlite"], check=False)

        run_command(["pip", "install", str(wheel_path)])

        log_success("wheel 包安装成功!")
        return True
    except Exception as e:
        log_error(f"wheel 包安装失败: {e}")
        return False


# ====================== version info ======================
def get_xlite_version() -> str:
    """
    Get the current xlite version.

    Returns:
        Version string (e.g. '0.1.0rc4')
    """
    try:
        xlite_lib_path = get_xlite_lib_path()
        if xlite_lib_path.exists():
            sys.path.insert(0, str(xlite_lib_path.parent))

        try:
            import xlite

            if hasattr(xlite, "__version__"):
                return xlite.__version__
        except ImportError:
            pass

        setup_py = XLITE_DIR / "setup.py"
        if setup_py.exists():
            content = setup_py.read_text(encoding="utf-8")
            match = re.search(r"version\s*=\s*['\"]([^'\"]+)['\"]", content)
            if match:
                return match.group(1)
    except Exception as e:
        log_warning(f"获取版本号失败: {e}")

    return "unknown"


def get_xlite_commit() -> str:
    """
    Get the current xlite commit hash.

    Returns:
        Commit hash string
    """
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=XLITE_DIR, capture_output=True, text=True)
        if result.returncode == 0:
            return result.stdout.strip()[:8]
    except Exception:
        pass
    return "N/A"


def get_last_release_tag() -> str:
    """
    Get the latest released tag (i.e. the baseline version).

    Uses `git describe --tags --abbrev=0`: the nearest reachable tag without the
    distance/node suffix, a pure release version (e.g. '0.2.0rc0'). It stays stable
    across all dev commits between two tags, which makes it the right key for the
    baseline directory -- every daily build between two tags compares against the
    same baseline.

    Difference vs get_xlite_version():
        get_xlite_version()      returns the dev string (e.g. 0.2.0rc1.dev146+g...),
                                 changing on every commit; used to name this run's
                                 report dir (guarantees uniqueness).
        get_last_release_tag()   returns the latest tag (e.g. 0.2.0rc0), stable; used
                                 to find/name the baseline dir.

    With no reachable tag (e.g. shallow clone) it degrades to get_xlite_version() so
    baseline lookup degrades gracefully instead of returning "unknown".

    Returns:
        Latest release tag string
    """
    try:
        result = subprocess.run(
            ["git", "describe", "--tags", "--abbrev=0"],
            cwd=XLITE_DIR,
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
    except Exception as e:
        log_warning(f"获取最近发布 tag 失败: {e}")
    # No reachable tag (e.g. shallow clone): fall back to the current version so baseline
    # lookup degrades gracefully.
    return get_xlite_version()


def get_vllm_ascend_version() -> str:
    """
    Get the vllm-ascend version.

    Returns:
        Version string, "N/A" on failure
    """
    try:
        result = subprocess.run(["pip", "show", "vllm_ascend"], capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            for line in result.stdout.split("\n"):
                if line.startswith("Version:"):
                    return line.split(":", 1)[1].strip()
        return "N/A"
    except Exception as e:
        log_warning(f"获取 vllm-ascend 版本失败: {e}")
        return "N/A"


# ====================== environment detection ======================
def detect_model_device() -> str | None:
    """
    Detect the device name hosting the models.

    Returns:
        Device name (e.g. 'nvme0n1', 'sdb'), None when not found
    """
    log_info("检测模型存储设备...")

    possible_devices = ["nvme0n1", "nvme1n1", "sdb", "sdc", "sdd"]

    for device in possible_devices:
        mount_path = Path(f"/mnt/{device}/models")
        if mount_path.exists():
            if any(mount_path.iterdir()):
                log_success(f"检测到模型设备: {device}")
                return device

    log_warning("未检测到模型存储设备")
    return None


def get_npu_smi_version() -> str | None:
    """
    Get the NPU-SMI version.

    Returns:
        Version string (e.g. '25.2.1'), None on failure
    """
    try:
        result = subprocess.run(["npu-smi", "info"], capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            # Parse 'Version: 25.2.1'.
            match = re.search(r"Version:\s*([\d.]+)", result.stdout)
            if match:
                return match.group(1)
    except Exception as e:
        log_warning(f"获取 NPU-SMI 版本失败: {e}")
    return None


def should_disable_xccl() -> bool:
    """
    Decide whether to disable XCCL based on the NPU-SMI version.

    Rules:
    - Version >= 25.3: keep enabled (fixed in newer versions)
    - Version < 25.3: disable (old versions need XCCL off)
    - Version unknown: disable by default

    Returns:
        True -> set XLITE_DISABLE_XCCL=True; False -> leave unset
    """
    version = get_npu_smi_version()

    if version is None:
        log_warning("无法获取 NPU-SMI 版本，默认禁用 XCCL")
        return True

    log_info(f"NPU-SMI 版本: {version}")

    parts = version.split(".")
    if len(parts) >= 2:
        try:
            major = int(parts[0])
            minor = int(parts[1])
            version_num = major + minor / 10

            if version_num < 25.3:
                log_info(f"版本 {version} < 25.3，禁用 XCCL")
                return True
            else:
                log_info(f"版本 {version} >= 25.3，不禁用 XCCL")
                return False
        except ValueError:
            pass

    log_warning(f"无法解析版本号 {version}，默认禁用 XCCL")
    return True


# ====================== metrics storage ======================
def save_metrics_json(metrics: dict, json_path: Path):
    """
    Save metrics data as a JSON file.

    Args:
        metrics: metrics dict
        json_path: JSON file path
    """
    try:
        json_path.parent.mkdir(parents=True, exist_ok=True)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
        log_info(f"指标数据已保存至: {json_path}")
    except Exception as e:
        log_error(f"保存指标数据失败: {e}")


def load_metrics_json(json_path: Path) -> dict:
    """
    Load metrics data from a JSON file.

    Args:
        json_path: JSON file path

    Returns:
        Metrics dict
    """
    try:
        with open(json_path, encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        log_error(f"加载指标数据失败: {e}")
        return {}


# ====================== notification ======================
# Scenario title lines ('N. input=..., output=...' online / 'N. ... in=... out=... bs=...'
# offline) mark scenario-block boundaries; header lines never start with this pattern.
_SCENARIO_TITLE_RE = re.compile(r"^\d+\. ")


def _wire_bytes(s: str) -> int:
    """UTF-8 byte length of s after the \n-></br> replacement (the content bytes the platform sees)."""
    return len(s.replace("\n", "</br>").encode("utf-8"))


def _split_into_atomic_units(message: str) -> list[str]:
    """
    Split a message into indivisible atomic units.

    Performance reports (online/offline) have scenario structure: each scenario starts
    with "N. " and holds title + table header + data rows + the prev-day sub-block.
    Splitting at scenario boundaries keeps a scenario whole within one message. Messages
    without scenario structure (e.g. failure reports) fall back to line-level splitting.
    """
    lines = message.split("\n")
    has_scenarios = any(_SCENARIO_TITLE_RE.match(line) for line in lines)
    if not has_scenarios:
        return lines  # line-level atomic units
    # Scenario-level: header (everything before the first title) + one block per scenario.
    blocks: list[list[str]] = []
    cur: list[str] = []
    for line in lines:
        if _SCENARIO_TITLE_RE.match(line) and cur:
            blocks.append(cur)
            cur = [line]
        else:
            cur.append(line)
    if cur:
        blocks.append(cur)
    return ["\n".join(b) for b in blocks]


def _truncate_to_wire(text: str, budget: int) -> str:
    """
    Truncate text to wire bytes <= budget, appending an ellipsis marker at the end.

    Last-resort fallback for a single line still over budget: deliver something rather
    than let the platform silently drop the whole message. Truncation respects UTF-8
    character boundaries, never splitting a multi-byte character.
    """
    suffix = "…(已截断)"
    suffix_bytes = _wire_bytes(suffix)
    if _wire_bytes(text) <= budget:
        return text
    target = budget - suffix_bytes
    if target <= 0:
        return suffix[:budget]  # budget can't even fit the suffix
    encoded = text.replace("\n", "</br>").encode("utf-8")
    cut = encoded[:target]
    # errors=ignore drops a trailing multi-byte char cut in half
    truncated = cut.decode("utf-8", errors="ignore")
    return truncated + suffix


def _split_oversized_unit(unit: str, budget: int) -> list[str]:
    """
    Degraded splitting for a single atomic unit (one scenario block) over budget; each
    emitted part stays <= budget.

    Degradation order:
      1. re-split the unit by lines (\n), breaking when the budget is reached;
      2. a single line still over budget gets hard-truncated with an ellipsis suffix.

    This is the splitting path's last resort: better to break a scenario or truncate
    content than have an oversized message silently dropped. Typical scenario blocks are
    ~1.5KB against the 4300B budget, so this path almost never triggers; it only guards
    delivery when a single block abnormally inflates.
    """
    parts: list[str] = []
    cur: list[str] = []
    cur_bytes = 0
    for line in unit.split("\n"):
        line_bytes = _wire_bytes(line)
        # joining costs a 5B </br> separator when cur is non-empty
        add = line_bytes + (5 if cur else 0)
        # An oversized line flushes cur and becomes its own hard-truncated segment.
        if line_bytes > budget:
            if cur:
                parts.append("\n".join(cur))
                cur = []
                cur_bytes = 0
            parts.append(_truncate_to_wire(line, budget))
            continue
        if cur and cur_bytes + add > budget:
            parts.append("\n".join(cur))
            cur = [line]
            cur_bytes = line_bytes
        else:
            cur.append(line)
            cur_bytes += add
    if cur:
        parts.append("\n".join(cur))
    return parts


def _split_message_for_wire(message: str, max_wire_bytes: int) -> list[str]:
    """
    Split a message into segments at atomic-unit boundaries so each segment (marker
    included) stays within max_wire_bytes after the \n-></br> replacement.

    An atomic unit is one whole scenario (performance reports) or one line (other
    reports); split points never fall inside a scenario, so no scenario straddles two
    messages. A single unit over budget degrades to line-level re-splitting (then hard
    truncation), so content always arrives instead of being silently dropped.
    """
    # Reserve wire budget for the '(part i/N)</br>' marker (~15B for two-digit numbering)
    marker_reserve = 20
    budget = max_wire_bytes - marker_reserve
    units = _split_into_atomic_units(message)
    segments: list[str] = []
    cur: list[str] = []
    cur_bytes = 0
    for unit in units:
        unit_bytes = _wire_bytes(unit)
        # An oversized unit degrades to line/hard splits; sending it whole would be silently dropped
        if unit_bytes > budget:
            if cur:
                segments.append("\n".join(cur))
                cur = []
                cur_bytes = 0
            log_warning(f"单个原子单元 wire 字节数 {unit_bytes}B 超预算 {budget}B, 降级按行切分")
            segments.extend(_split_oversized_unit(unit, budget))
            continue
        # joining costs a 5B </br> separator when cur is non-empty
        add = unit_bytes + (5 if cur else 0)
        if cur and cur_bytes + add > budget:
            segments.append("\n".join(cur))
            cur = [unit]
            cur_bytes = unit_bytes
        else:
            cur.append(unit)
            cur_bytes += add
    if cur:
        segments.append("\n".join(cur))
    return segments


def send_notification(message: str, receiver_id: str | None = None):
    """
    Send a notification (splitting into multiple messages at scenario boundaries when
    oversized).

    The platform caps the bytes of a single message: oversized sends report success but
    are silently dropped. So when the actual wire bytes (UTF-8 after the \n-></br>
    replacement) exceed MAX_MESSAGE_BYTES, the message is split at scenario boundaries
    and sent piece by piece, each with a "(part i/N)" marker; messages without scenario
    structure fall back to line-level splitting.

    Args:
        message: notification content (HTML supported)
        receiver_id: receiver ID
    """
    log_info("发送通知到...")

    if not receiver_id:
        log_warning("未指定接收者ID，跳过通知发送")
        print("\n" + message)
        return

    try:
        import urllib.request

        # A no-proxy opener avoids mutating os.environ permanently.
        proxy_handler = urllib.request.ProxyHandler({})
        opener = urllib.request.build_opener(proxy_handler)

        wire_bytes = _wire_bytes(message)

        if wire_bytes <= MAX_MESSAGE_BYTES:
            contents = [message.replace("\n", "</br>")]
        else:
            segments = _split_message_for_wire(message, MAX_MESSAGE_BYTES)
            total = len(segments)
            log_info(f"消息超长 ({wire_bytes}B > {MAX_MESSAGE_BYTES}B), 切分为 {total} 条发送")
            contents = []
            for i, seg in enumerate(segments, 1):
                seg_html = seg.replace("\n", "</br>")
                if total > 1:
                    seg_html = f"(第{i}/{total}段)</br>" + seg_html
                contents.append(seg_html)

        total = len(contents)
        for i, content in enumerate(contents, 1):
            data = json.dumps({"content": content, "receiver": receiver_id}).encode("utf-8")
            req = urllib.request.Request(WEBHOOK_URL, data=data, headers={"Content-Type": "application/json"})
            opener.open(req, timeout=60)
            if i < total:
                time.sleep(0.3)  # avoid rate limiting
        if total > 1:
            log_success(f"通知发送成功! (共 {total} 段)")
        else:
            log_success("通知发送成功!")
    except Exception as e:
        log_warning(f"通知发送失败: {e}")
        print("\n" + message)
