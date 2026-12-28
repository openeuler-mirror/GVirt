#!/usr/bin/env python3
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
"""Pure-host tests for the on-device kernel coverage runner and converter."""

from __future__ import annotations

import hashlib
import json
import os
import runpy
import struct
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from unittest import mock

import pytest

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO / "tests"))
SCRIPT = REPO / "tests" / "kernel_coverage.py"
RUN = runpy.run_path(str(SCRIPT))
ADD_FILE = "tests/kernels/test_add.py"
MULS_FILE = "tests/kernels/test_muls.py"
ADD_NODES = [f"{ADD_FILE}::test_add[{index}]" for index in range(4)]
MULS_NODES = [f"{MULS_FILE}::test_muls[{index}]" for index in range(2)]
NODEIDS = ADD_NODES + MULS_NODES


def install_mock_tools(base: Path) -> tuple[Path, Path]:
    base.mkdir(parents=True)
    python = base / "python"
    python.write_text(
        f"#!{sys.executable}\n"
        """import json
import os
import sys
from pathlib import Path

if sys.argv[1:3] == ["-m", "pytest"]:
    args = sys.argv[3:]
elif len(sys.argv) > 2 and sys.argv[2] == "--pytest":
    args = sys.argv[3:]
else:
    real = os.environ["REAL_PYTHON"]
    os.execv(real, [real, *sys.argv[1:]])
if "--collect-only" in args:
    output = Path(os.environ["XLITE_COVERAGE_COLLECT_FILE"])
    output.write_text(Path(os.environ["MOCK_COLLECTION"]).read_text(encoding="utf-8"), encoding="utf-8")
    raise SystemExit(0)
nodeids = [arg for arg in args if "::" in arg]
failed = os.environ.get("MOCK_FAIL_TEST")
events = [{"event": "started", "nodeid": nodeid} for nodeid in nodeids]
if failed in nodeids:
    events.append({"event": "failed", "nodeid": failed, "when": "call"})
event_file = Path(os.environ["XLITE_COVERAGE_EVENT_FILE"])
event_file.write_text("".join(json.dumps(event) + "\\n" for event in events), encoding="utf-8")
(event_file.parent / "pytest-args.json").write_text(json.dumps(args), encoding="utf-8")
raise SystemExit(1 if failed in nodeids else int(os.environ.get("MOCK_PYTEST_RC", "0")))
""",
        encoding="utf-8",
    )
    python.chmod(0o755)

    msprof = base / "msprof"
    msprof.write_text(
        f"#!{sys.executable}\n"
        """import json
import os
import struct
import subprocess
import sys
from pathlib import Path

output = Path(next(arg.split("=", 1)[1] for arg in sys.argv if arg.startswith("--output=")))
launch_count = int(next(arg.split("=", 1)[1] for arg in sys.argv if arg.startswith("--launch-count=")))
child = subprocess.run([sys.argv[-1]], check=False)
event_file = Path(os.environ["XLITE_COVERAGE_EVENT_FILE"])
events = [json.loads(line) for line in event_file.read_text(encoding="utf-8").splitlines()]
started = [event["nodeid"] for event in events if event.get("event") == "started"]
empty_file = os.environ.get("MOCK_EMPTY_FILE")
malformed_file = os.environ.get("MOCK_MALFORMED_FILE")
input_count = 0 if empty_file and any(nodeid.startswith(empty_file + "::") for nodeid in started) else (
    len(started) * int(os.environ.get("MOCK_INPUTS_PER_TEST", "1"))
)
for index in range(input_count):
    path = output / "OPPROF_TEST" / "demo" / str(index) / "visualize_data.bin"
    path.parent.mkdir(parents=True, exist_ok=True)
    document = {"Files": [{"Source": os.environ["MOCK_SOURCE"], "Lines": [
        {"Line": 10, "Instructions Executed": [2]},
        {"Line": 11, "Instructions Executed": [0]},
    ]}]}
    payload = json.dumps(document).encode()
    padding = (-len(payload)) % 4
    header = struct.pack("<QBBBB", len(payload) + padding, 3, padding, 0x5A, 0x5A)
    if malformed_file and any(nodeid.startswith(malformed_file + "::") for nodeid in started):
        path.write_bytes(b"bad")
    else:
        path.write_bytes(header + payload + bytes(padding))
record = {
    "device": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
    "launch_count": launch_count,
    "started": started,
    "input_count": input_count,
}
(output.parent / "mock.json").write_text(json.dumps(record), encoding="utf-8")
if os.environ.get("MOCK_MSPROF_MATCH_PYTEST"):
    raise SystemExit(child.returncode)
raise SystemExit(int(os.environ.get("MOCK_MSPROF_RC", "0")))
""",
        encoding="utf-8",
    )
    msprof.chmod(0o755)
    return python, msprof


def write_manifest(base: Path) -> Path:
    names = ("add_float16_t", "add_bfloat16_t", "muls_float16_t", "muls_bfloat16_t")
    for test_file in (ADD_FILE, MULS_FILE):
        prefixes = RUN["read_kernel_prefixes"](REPO / test_file)
        assert all(any(name.startswith(prefix) for name in names) for prefix in prefixes)
    manifest = base / "aclrtlaunch_all.h"
    manifest.write_text("".join(f'#include "aclrtlaunch_{name}.h"\n' for name in names), encoding="utf-8")
    return manifest


def run_coverage(
    base: Path,
    nodeids: list[str],
    *,
    inputs_per_test: int = 2,
    launch_count: int = 3,
    shard_size: int = 2,
    emit_test_coverage: bool = False,
    emit_work_coverage: bool = False,
    duplicate: bool = False,
    pytest_args: list[str] | None = None,
    **overrides: str,
) -> tuple[subprocess.CompletedProcess, Path]:
    base.mkdir(parents=True, exist_ok=True)
    python, msprof = install_mock_tools(base / "tools")
    manifest = write_manifest(base)
    records = [
        {
            "nodeid": nodeid,
            "path": str(REPO / nodeid.split("::", 1)[0]),
            "multi_npu": False,
        }
        for nodeid in nodeids
    ]
    if duplicate:
        records.extend(records[:2])
    collection = base / "mock-collection.json"
    collection.write_text(json.dumps(records), encoding="utf-8")
    run_dir = base / "run"
    env = os.environ.copy()
    env.update(
        {
            "REAL_PYTHON": sys.executable,
            "MOCK_COLLECTION": str(collection),
            "MOCK_INPUTS_PER_TEST": str(inputs_per_test),
            "MOCK_SOURCE": str(REPO / "csrc" / "kernels" / "kernel_macro.h"),
        }
    )
    env.update(overrides)
    selectors = list(dict.fromkeys(nodeid.split("::", 1)[0] for nodeid in nodeids))
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--run-dir",
            str(run_dir),
            "--manifest",
            str(manifest),
            "--python",
            str(python),
            "--devices",
            "0,1",
            "--launch-count",
            str(launch_count),
            "--shard-size",
            str(shard_size),
            *(["--emit-test-coverage"] if emit_test_coverage else []),
            *(["--emit-work-coverage"] if emit_work_coverage else []),
            "--msprof",
            str(msprof),
            "--",
            *(selectors if pytest_args is None else pytest_args),
        ],
        cwd=REPO,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    return result, run_dir


def summary(run_dir: Path) -> dict:
    return json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))


def test_per_file_sharding_cap_split_merge_and_devices() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        result, run_dir = run_coverage(Path(tmp), NODEIDS, duplicate=True)
        assert result.returncode == 0, result.stdout + result.stderr
        document = summary(run_dir)
        assert document["collected_tests"] == document["completed_tests"] == len(NODEIDS)
        assert set(document["kernel_prefixes"]) == {ADD_FILE, MULS_FILE}
        assert (document["accepted_attempts"], document["capped_attempts"]) == (6, 3)
        assert document["accepted_inputs"] == 12
        assert document["run_errors"] == []
        assert document["report_rc"] == 0
        assert {record["device"] for record in document["attempts"]} == {"0", "1"}
        assert all(record["test_count"] == 2 for record in document["attempts"] if record["capped"])
        assert all(record["test_count"] == 1 for record in document["attempts"] if record["accepted"])
        for record in document["attempts"]:
            attempt_dir = run_dir / "attempts" / record["attempt"]
            work = json.loads((attempt_dir / "work.json").read_text(encoding="utf-8"))
            args = json.loads((attempt_dir / "pytest-args.json").read_text(encoding="utf-8"))
            assert [arg for arg in args if "::" in arg] == work["nodeids"]
            assert record["profile_removed"] == record["accepted"]
            assert (attempt_dir / "profile").exists() != record["accepted"]

        assert not (run_dir / "accepted").exists()
        report = json.loads((run_dir / "report" / "coverage.json").read_text(encoding="utf-8"))
        assert report["schema_version"] == 2
        assert report["profile_files"] == report["launches"] == 12
        assert len(report["input_paths"]) == 12
        assert report["files"][0]["path"] == "csrc/kernels/kernel_macro.h"
        assert report["files"][0]["lines"] == [{"line": 10, "count": 24}, {"line": 11, "count": 0}]
        assert (run_dir / "report" / "coverage.lcov").is_file()


def test_per_test_coverage_attribution() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        result, run_dir = run_coverage(
            base / "attributed",
            ADD_NODES[:2],
            inputs_per_test=1,
            shard_size=1,
            emit_test_coverage=True,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        document = summary(run_dir)
        assert (
            document["collection_sha256"] == hashlib.sha256((run_dir / "collected-tests.json").read_bytes()).hexdigest()
        )
        assert document["test_coverage_records"] == 2
        assert document["test_coverage"] == str(run_dir / "test-coverage.jsonl")
        assert (
            document["test_coverage_sha256"]
            == hashlib.sha256((run_dir / "test-coverage.jsonl").read_bytes()).hexdigest()
        )
        records = [json.loads(line) for line in (run_dir / "test-coverage.jsonl").read_text().splitlines()]
        assert [record["nodeid"] for record in records] == ADD_NODES[:2]
        assert [record["filter_id"] for record in records] == ["f01", "f01"]
        assert all(record["path"] == ADD_FILE for record in records)
        assert all(record["pytest_rc"] == 0 for record in records)
        assert all(record["elapsed_seconds"] >= 0 for record in records)
        assert all(
            record["covered_lines"] == [{"path": "csrc/kernels/kernel_macro.h", "lines": [10]}] for record in records
        )
        assert all(
            (run_dir / "attempts" / record["attempt"] / "profile").exists() is False for record in document["attempts"]
        )

        result, invalid_dir = run_coverage(
            base / "invalid",
            ADD_NODES[:1],
            inputs_per_test=1,
            shard_size=2,
            emit_test_coverage=True,
        )
        assert result.returncode == 2
        assert "requires shard_size=1" in result.stderr
        assert not invalid_dir.exists()


def test_work_coverage_group_records() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        result, run_dir = run_coverage(
            Path(tmp),
            NODEIDS,
            inputs_per_test=1,
            shard_size=2,
            emit_work_coverage=True,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        document = summary(run_dir)
        assert document["work_coverage_records"] == 3
        assert document["test_coverage_records"] == 0
        work_path = run_dir / "work-coverage.jsonl"
        assert document["work_coverage_sha256"] == hashlib.sha256(work_path.read_bytes()).hexdigest()
        records = [json.loads(line) for line in work_path.read_text().splitlines()]
        assert all(record["pytest_rc"] == 0 for record in records)
        assert all(len(record["nodeids"]) == 2 for record in records)
        assert {nodeid for record in records for nodeid in record["nodeids"]} == set(NODEIDS)
        assert all(
            record["covered_lines"] == [{"path": "csrc/kernels/kernel_macro.h", "lines": [10]}] for record in records
        )


def test_pytest_failure_with_successful_msprof_returns_one() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        failed = ADD_NODES[1]
        result, run_dir = run_coverage(Path(tmp), NODEIDS, inputs_per_test=1, MOCK_FAIL_TEST=failed)
        assert result.returncode == 1, result.stdout + result.stderr
        document = summary(run_dir)
        assert document["pytest_failed"]
        assert document["failed_tests"] == [failed]
        assert document["run_errors"] == []
        assert (run_dir / "report" / "coverage.json").is_file()


def test_equal_pytest_msprof_failure_exposes_msprof_error() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        failed = ADD_NODES[0]
        result, run_dir = run_coverage(
            Path(tmp),
            ADD_NODES[:2],
            inputs_per_test=1,
            MOCK_FAIL_TEST=failed,
            MOCK_MSPROF_MATCH_PYTEST="1",
        )
        assert result.returncode == 2, result.stdout + result.stderr
        document = summary(run_dir)
        assert document["attempts"][0]["pytest_rc"] == document["attempts"][0]["msprof_rc"] == 1
        assert document["attempts"][0]["error"] == "msprof exited with status 1"
        assert not document["attempts"][0]["profile_removed"]
        assert (run_dir / "attempts" / document["attempts"][0]["attempt"] / "profile").is_dir()
        assert any("msprof exited with status 1" in error for error in document["run_errors"])
        assert document["failed_tests"] == [failed]


def test_malformed_profile_is_not_removed() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        result, run_dir = run_coverage(Path(tmp), NODEIDS, inputs_per_test=1, MOCK_MALFORMED_FILE=MULS_FILE)
        assert result.returncode == 2, result.stdout + result.stderr
        document = summary(run_dir)
        malformed = [record for record in document["attempts"] if record["path"] == MULS_FILE]
        assert malformed
        assert all(not record["accepted"] and not record["profile_removed"] for record in malformed)
        assert all((run_dir / "attempts" / record["attempt"] / "profile").is_dir() for record in malformed)
        assert any("cannot accept profile" in error for error in document["run_errors"])
        assert all(record["profile_removed"] for record in document["attempts"] if record["accepted"])


def test_singleton_cap_and_empty_per_file_inputs() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        result, run_dir = run_coverage(base / "singleton", ADD_NODES[:1], inputs_per_test=3)
        assert result.returncode == 2, result.stdout + result.stderr
        document = summary(run_dir)
        assert (document["accepted_attempts"], document["capped_attempts"]) == (0, 1)
        assert any("one test reached the 3-launch cap" in error for error in document["run_errors"])

        result, run_dir = run_coverage(base / "empty", NODEIDS, inputs_per_test=1, MOCK_EMPTY_FILE=MULS_FILE)
        assert result.returncode == 2, result.stdout + result.stderr
        document = summary(run_dir)
        assert document["accepted_inputs"] == len(ADD_NODES)
        assert document["missing_tests"] == []
        assert (
            f"{MULS_FILE}: no accepted Source inputs; check kernel prefixes and test selection"
            in document["run_errors"]
        )
        assert (run_dir / "report" / "coverage.json").is_file()


def test_direct_cli_and_default_run_directory() -> None:
    args = RUN["parse_run_args"](["-q", "-k", "add or muls", ADD_FILE])
    assert args.run_dir is None
    assert args.pytest_args == ["-k", "add or muls", "-q", ADD_FILE]
    run_dir = RUN["default_run_dir"]()
    assert run_dir.parent == REPO / "tests" / "test_output" / "kernel-coverage"
    timestamp, pid = run_dir.name.removeprefix("run-").rsplit("-", 1)
    assert datetime.strptime(timestamp, "%Y%m%d-%H%M%S")
    assert pid == str(os.getpid())
    assert not run_dir.exists()


def test_nodeid_file_accepts_json_and_smoke_list() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        json_path = base / "candidate.json"
        json_path.write_text(json.dumps(ADD_NODES), encoding="utf-8")
        assert RUN["read_nodeid_file"](json_path) == ADD_NODES

        text_path = base / "smoke.txt"
        text_path.write_text(f"# editable selection\n\n{ADD_NODES[0]}\n{ADD_NODES[1]}\n", encoding="utf-8")
        assert RUN["read_nodeid_file"](text_path) == ADD_NODES[:2]
        text_path.write_text(f"{ADD_NODES[0]}\n{ADD_NODES[0]}\n", encoding="utf-8")
        with pytest.raises(RUN["CoverageError"], match="duplicate smoke test"):
            RUN["read_nodeid_file"](text_path)


def test_unsupported_pytest_args_are_rejected() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        result, run_dir = run_coverage(Path(tmp), ADD_NODES[:1], pytest_args=["-qnauto", ADD_FILE])
        assert result.returncode == 2
        assert "argument" in result.stderr
        assert not run_dir.exists()


def test_metadata_parser_rejects_invalid_definitions() -> None:
    cases = {
        "missing": ("OTHER = ('add',)\n", "must define exactly one"),
        "invalid": ("XLITE_COVERAGE_KERNEL_PREFIXES = ('add-float',)\n", "invalid kernel prefixes"),
        "dynamic": ("XLITE_COVERAGE_KERNEL_PREFIXES = tuple(['add'])\n", "must be a literal tuple"),
        "duplicate": ("XLITE_COVERAGE_KERNEL_PREFIXES = ('add', 'add')\n", "duplicate kernel prefixes"),
        "redundant": (
            "XLITE_COVERAGE_KERNEL_PREFIXES = ('add', 'add_float16_t')\n",
            "redundant kernel prefixes",
        ),
    }
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "test_metadata.py"
        for source, message in cases.values():
            path.write_text(source, encoding="utf-8")
            with pytest.raises(RUN["CoverageError"], match=message):
                RUN["read_kernel_prefixes"](path)


def test_empty_metadata_is_declared_but_not_profiled() -> None:
    path = "tests/kernels/test_alltoallv.py"
    assert RUN["read_kernel_prefixes"](REPO / path) == ()
    with tempfile.TemporaryDirectory() as tmp:
        runner = RUN["CoverageRunner"](Path("unused"), [], manifest=write_manifest(Path(tmp)), devices=["0"])
        with pytest.raises(RUN["CoverageError"], match="declares no AscendC kernels"):
            runner.build_work([{"nodeid": f"{path}::test_alltoallv", "path": path}])


def test_normalize_and_filter_length_units() -> None:
    normalize = RUN["normalize_prefixes"]
    assert normalize(("add_float16_t", "add", "add_bfloat16_t", "muls", "muls")) == ("add", "muls")
    filter_groups = RUN["filter_groups"]
    assert filter_groups(()) == []
    groups = filter_groups(("a" * 500, "b" * 523, "c"))
    assert [name for name, _ in groups] == ["f01", "f02"]
    assert groups[0][1] == "|".join(("a" * 500, "b" * 523))
    assert len(groups[0][1]) == RUN["MAX_FILTER_LENGTH"]
    assert groups[1][1] == "c"
    with pytest.raises(RUN["CoverageError"], match="kernel prefix exceeds"):
        filter_groups(("x" * (RUN["MAX_FILTER_LENGTH"] + 1),))


def test_all_tracked_kernel_tests_have_valid_metadata() -> None:
    paths = subprocess.check_output(
        ["git", "-C", str(REPO), "ls-files", "tests/kernels/test_*.py"], text=True
    ).splitlines()
    assert paths
    errors = []
    for path in paths:
        try:
            RUN["read_kernel_prefixes"](REPO / path)
        except RUN["CoverageError"] as exc:
            errors.append(str(exc))
    assert not errors, "\n".join(errors)


def test_real_pytest_plugin_collection_and_events() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        test_file = base / "test_plugin_smoke.py"
        test_file.write_text(
            "import pytest\n"
            "FakeDType = type('dtype', (), {'__module__': 'torch', '__str__': lambda self: 'torch.float16'})\n"
            "def test_pass():\n"
            "    pass\n"
            "@pytest.mark.parametrize('value', ['a b'])\n"
            "def test_param(value):\n"
            "    pass\n"
            "@pytest.mark.parametrize('dtype', [FakeDType()], ids=['fake16'])\n"
            "def test_dtype(dtype):\n"
            "    pass\n"
            "@pytest.mark.smoke\n"
            "def test_required():\n"
            "    pass\n"
            "def test_fail():\n"
            "    assert False\n",
            encoding="utf-8",
        )
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env["PYTEST_ADDOPTS"] = ""
        env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
        env["XLITE_COVERAGE_COLLECT_FILE"] = str(base / "collected.json")
        result = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--pytest",
                test_file.name,
                "--collect-only",
                "-q",
            ],
            cwd=base,
            env=env,
            check=False,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        records = json.loads((base / "collected.json").read_text(encoding="utf-8"))
        assert [record["nodeid"] for record in records] == [
            "test_plugin_smoke.py::test_pass",
            "test_plugin_smoke.py::test_param[a b]",
            "test_plugin_smoke.py::test_dtype[fake16]",
            "test_plugin_smoke.py::test_required",
            "test_plugin_smoke.py::test_fail",
        ]
        assert all(Path(record["path"]) == test_file.resolve() for record in records)
        assert all(not record["multi_npu"] for record in records)
        dtype_record = records[2]
        assert dtype_record["definition"] == "test_plugin_smoke.py::test_dtype"
        assert dtype_record["dtype_signature"] == [["dtype", ["torch.float16"]]]
        assert not dtype_record["smoke"]
        assert records[3]["smoke"]

        env.pop("XLITE_COVERAGE_COLLECT_FILE")
        env["XLITE_COVERAGE_EVENT_FILE"] = str(base / "events.jsonl")
        result = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--pytest",
                "-q",
                "test_plugin_smoke.py::test_pass",
                "test_plugin_smoke.py::test_fail",
            ],
            cwd=base,
            env=env,
            check=False,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 1, result.stdout + result.stderr
        events = [json.loads(line) for line in (base / "events.jsonl").read_text(encoding="utf-8").splitlines()]
        assert events == [
            {"event": "started", "nodeid": "test_plugin_smoke.py::test_pass"},
            {"event": "started", "nodeid": "test_plugin_smoke.py::test_fail"},
            {"event": "failed", "nodeid": "test_plugin_smoke.py::test_fail", "when": "call"},
        ]


def block(block_type: int, payload: bytes) -> bytes:
    padding = (-len(payload)) % 4
    return struct.pack("<QBBBB", len(payload) + padding, block_type, padding, 0x5A, 0x5A) + payload + bytes(padding)


def source_block(path: Path, text: bytes) -> bytes:
    padding = (-len(text)) % 4
    header = struct.pack("<QBBBB", len(text) + padding, 1, padding, 0x5A, 0x5A)
    return header + str(path).encode().ljust(4096, b"\0") + text + bytes(padding)


def make_source(base: Path) -> tuple[Path, Path]:
    source_root = base / "xlite"
    source = source_root / "csrc" / "kernels" / "demo.h"
    source.parent.mkdir(parents=True)
    source.write_text("// synthetic source\n", encoding="utf-8")
    return source_root, source


def write_api_profile(path: Path, document) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(block(3, json.dumps(document).encode()))


def write_source_profile(path: Path, source: Path, first_count: int, recorded_source: str = "") -> None:
    api_file = {
        "Cores": ["ALL"],
        "Files": [
            {
                "Source": recorded_source or str(source),
                "Lines": [
                    {"Line": 10, "Instructions Executed": [first_count, 0]},
                    {"Line": 11, "Instructions Executed": [0]},
                    {"Line": 12, "Instructions Executed": [1]},
                ],
            },
            {"Source": "/usr/local/Ascend/toolkit.h", "Lines": [{"Line": 99, "Instructions Executed": [100]}]},
        ],
    }
    payload = json.dumps(api_file).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(source_block(source, b"// source\n") + block(3, payload))


def run_report(profile: Path, source_root: Path, output: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "convert",
            "--profile",
            str(profile),
            "--source-root",
            str(source_root),
            "--output",
            str(output),
        ],
        check=False,
        capture_output=True,
        text=True,
    )


def assert_cli_error(result: subprocess.CompletedProcess, message: str = "") -> None:
    assert result.returncode == 2, result.stdout + result.stderr
    assert message in result.stderr
    assert "Traceback" not in result.stderr


def test_all_kernel_baseline_emits_unlaunched_files_with_zero_hits() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        source_root, source = make_source(base)
        unlaunched = source_root / "csrc" / "kernels" / "never.cpp"
        unlaunched.write_text("// never launched\n", encoding="utf-8")
        profile = base / "OPPROF_TEST"
        write_source_profile(profile / "demo" / "0" / "visualize_data.bin", source, 2)
        device = base / "device.o"
        device.write_bytes(b"synthetic device")

        data = RUN["CoverageData"]()
        baseline = RUN["DwarfBaseline"](
            {
                "csrc/kernels/demo.h": {11},
                "csrc/kernels/never.cpp": {1, 2},
            },
            [device],
        )
        data.add_baseline(baseline)
        inputs = RUN["read_profile"](profile, source_root, data)
        output = base / "report"
        RUN["write_reports"](output, profile, source_root, [str(path) for path in inputs], data)

        report = json.loads((output / "coverage.json").read_text(encoding="utf-8"))
        assert report["schema_version"] == 3
        assert report["baseline"]["files"] == 2
        assert report["baseline"]["lines"] == 3
        assert report["baseline"]["objects"][0]["sha256"] == hashlib.sha256(device.read_bytes()).hexdigest()
        assert report["zero_coverage_files"] == ["csrc/kernels/never.cpp"]
        assert (report["covered_lines"], report["total_lines"]) == (2, 5)
        never = next(file for file in report["files"] if file["path"] == "csrc/kernels/never.cpp")
        assert never["lines"] == [{"line": 1, "count": 0}, {"line": 2, "count": 0}]
        lcov = (output / "coverage.lcov").read_text(encoding="utf-8")
        assert f"SF:{unlaunched}\nDA:1,0\nDA:2,0\nLF:2\nLH:0\nend_of_record\n" in lcov


def test_kernel_coverage_report() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        source_root, source = make_source(base)
        profile = base / "OPPROF_TEST"
        write_source_profile(profile / "demo" / "0" / "visualize_data.bin", source, 2)
        write_source_profile(profile / "demo" / "1" / "visualize_data.bin", source, 3)

        output = base / "report"
        result = run_report(profile, source_root, output)
        assert result.returncode == 0, result.stdout + result.stderr
        report = json.loads((output / "coverage.json").read_text(encoding="utf-8"))
        assert report["schema_version"] == 2
        assert report["kind"] == "ascend-msprof-source-basic-block-line-coverage"
        assert "conversion_git" in report and "source_git" not in report
        assert report["launches"] == 2
        assert report["profile_files"] == 2
        assert report["line_records"] == 6
        assert (report["covered_lines"], report["total_lines"]) == (2, 3)
        assert report["files"][0]["source_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
        assert [(line["line"], line["count"]) for line in report["files"][0]["lines"]] == [
            (10, 5),
            (11, 0),
            (12, 2),
        ]
        assert len(report["input_paths"]) == 2
        assert "DA:10,5\nDA:11,0\nDA:12,2\n" in (output / "coverage.lcov").read_text(encoding="utf-8")
        assert "mapped-line coverage: 2/3 (66.67%)" in result.stdout

        original_json = (output / "coverage.json").read_bytes()
        original_lcov = (output / "coverage.lcov").read_bytes()
        result = run_report(profile, source_root, output)
        assert_cli_error(result, "output already exists")
        assert (output / "coverage.json").read_bytes() == original_json
        assert (output / "coverage.lcov").read_bytes() == original_lcov
        assert not list(base.glob(".report.*"))

        dangling_output = base / "dangling-report"
        dangling_target = base / "dangling-target"
        dangling_output.symlink_to(dangling_target, target_is_directory=True)
        result = run_report(profile, source_root, dangling_output)
        assert_cli_error(result, "output already exists")
        assert dangling_output.is_symlink() and not dangling_target.exists()

        # Source-less launches (for example torch_npu references without -g)
        # must be explicit in the report instead of silently disappearing.
        incomplete = base / "incomplete"
        write_source_profile(incomplete / "demo" / "0" / "visualize_data.bin", source, 2)
        missing_source = incomplete / "demo" / "1" / "visualize_data.bin"
        missing_source.parent.mkdir(parents=True)
        missing_source.write_bytes(block(4, b"{}"))
        result = run_report(incomplete, source_root, base / "incomplete-report")
        assert result.returncode == 0, result.stdout + result.stderr
        incomplete_report = json.loads((base / "incomplete-report" / "coverage.json").read_text(encoding="utf-8"))
        assert incomplete_report["launches"] == 1
        assert incomplete_report["profile_files"] == 1
        assert incomplete_report["ignored_source_less_inputs"] == [str(missing_source)]
        assert len(incomplete_report["input_paths"]) == 2
        assert "WARNING: ignored 1 Source-less inputs" in result.stderr


def test_execution_count_overflow_marks_line_covered() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        source_root, source = make_source(base)
        profile = base / "overflow" / "visualize_data.bin"
        write_api_profile(
            profile,
            {
                "Files": [
                    {
                        "Source": str(source),
                        "Lines": [
                            {"Line": 1, "Instructions Executed": [-2139290594]},
                            {"Line": 2, "Instructions Executed": [0]},
                        ],
                    }
                ]
            },
        )
        output = base / "report"
        result = run_report(profile, source_root, output)
        assert result.returncode == 0, result.stdout + result.stderr
        assert "1 execution counters overflowed" in result.stderr
        report = json.loads((output / "coverage.json").read_text())
        assert report["execution_count_overflow_records"] == 1
        assert (report["covered_lines"], report["total_lines"]) == (1, 2)
        assert report["files"][0]["lines"] == [{"line": 1, "count": 1}, {"line": 2, "count": 0}]


def test_malformed_api_file_schemas() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        source_root, source = make_source(base)
        documents = [
            None,
            [],
            1,
            "scalar",
            True,
            {},
            {"Files": None},
            {"Files": [None]},
            {"Files": [{}]},
            {"Files": [{"Source": None, "Lines": []}]},
        ]
        invalid_lines = [
            None,
            {},
            [None],
            [{}],
            [{"Line": 0, "Instructions Executed": [1]}],
            [{"Line": True, "Instructions Executed": [1]}],
            [{"Line": 1, "Instructions Executed": None}],
            [{"Line": 1, "Instructions Executed": [True]}],
        ]
        documents.extend({"Files": [{"Source": str(source), "Lines": lines}]} for lines in invalid_lines)

        for index, document in enumerate(documents):
            profile = base / f"profile-{index}" / "visualize_data.bin"
            output = base / f"report-{index}"
            write_api_profile(profile, document)
            result = run_report(profile, source_root, output)
            assert_cli_error(result)
            assert not output.exists()


def test_malformed_blocks() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        source_root, _ = make_source(base)
        bad_padding = bytearray(block(4, b"12345678"))
        bad_padding[9] = 4
        source_underflow = struct.pack("<QBBBB", 0, 1, 3, 0x5A, 0x5A) + bytes(4096 + 3)
        cases = {
            "truncated-header": b"\x01",
            "padding": bytes(bad_padding),
            "zero-size": struct.pack("<QBBBB", 0, 3, 0, 0x5A, 0x5A),
            "unaligned-size": struct.pack("<QBBBB", 5, 3, 1, 0x5A, 0x5A) + b"1234\0",
            "source-size-before-path": source_underflow,
            "truncated-payload": block(4, b"1234")[:-1],
            "truncated-source-path": struct.pack("<QBBBB", 4, 1, 0, 0x5A, 0x5A) + b"path",
        }
        for name, contents in cases.items():
            profile = base / name / "visualize_data.bin"
            output = base / f"{name}-report"
            profile.parent.mkdir(parents=True)
            profile.write_bytes(contents)
            result = run_report(profile, source_root, output)
            assert_cli_error(result, "block")
            assert not output.exists()


def test_source_paths_and_direct_input() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        source_root, source = make_source(base)
        relative_paths = ["csrc/kernels/demo.h", f"{source_root.name}/csrc/kernels/demo.h"]
        for index, recorded_source in enumerate(relative_paths):
            profile = base / f"direct-{index}" / "visualize_data.bin"
            output = base / f"direct-report-{index}"
            write_source_profile(profile, source, 2, recorded_source)
            result = run_report(profile, source_root, output)
            assert result.returncode == 0, result.stdout + result.stderr
            report = json.loads((output / "coverage.json").read_text(encoding="utf-8"))
            assert report["profile_files"] == 1
            assert report["files"][0]["path"] == "csrc/kernels/demo.h"

        missing_profile = base / "missing" / "visualize_data.bin"
        write_source_profile(missing_profile, source, 2)
        source.unlink()
        result = run_report(missing_profile, source_root, base / "missing-report")
        assert_cli_error(result, "not an existing regular file")

        source.mkdir(parents=True)
        result = run_report(missing_profile, source_root, base / "directory-report")
        assert_cli_error(result, "not an existing regular file")


def test_empty_coverage_and_ignored_external_sources() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        source_root, source = make_source(base)
        all_zero = base / "all-zero" / "visualize_data.bin"
        write_api_profile(
            all_zero,
            {"Files": [{"Source": str(source), "Lines": [{"Line": 1, "Instructions Executed": [0, 0]}]}]},
        )
        result = run_report(all_zero, source_root, base / "all-zero-report")
        assert_cli_error(result, "all xlite source lines have zero executions")
        assert not (base / "all-zero-report").exists()

        no_xlite = base / "no-xlite" / "visualize_data.bin"
        write_api_profile(
            no_xlite,
            {
                "Files": [
                    {
                        # External schemas are irrelevant and ignored before Lines validation.
                        "Source": "/nonexistent/toolkit/generated.h",
                    },
                    {"Source": "??", "Lines": [{"Line": 1, "Instructions Executed": [1]}]},
                ]
            },
        )
        result = run_report(no_xlite, source_root, base / "no-xlite-report")
        assert_cli_error(result, "no xlite kernel source mappings")
        assert not (base / "no-xlite-report").exists()

        source_less = base / "source-less" / "visualize_data.bin"
        source_less.parent.mkdir(parents=True)
        source_less.write_bytes(block(4, b"{}"))
        result = run_report(source_less, source_root, base / "source-less-report")
        assert_cli_error(result, "no on-device Source API_FILE records found under")
        assert not (base / "source-less-report").exists()


def test_temporary_output_cleanup() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        source_root, source = make_source(base)
        profile = base / "profile" / "visualize_data.bin"
        write_source_profile(profile, source, 2)
        data = RUN["CoverageData"]()
        inputs = RUN["read_profile"](profile, source_root.resolve(), data)
        input_paths = [str(path) for path in inputs]
        output = base / "atomic-report"
        with mock.patch.object(Path, "write_text", side_effect=OSError("injected write failure")):
            try:
                RUN["write_reports"](output, profile, source_root, input_paths, data)
            except OSError as error:
                assert "injected write failure" in str(error)
            else:
                raise AssertionError("write_reports did not propagate the write failure")
        assert not output.exists()
        assert not list(base.glob(".atomic-report.*"))
