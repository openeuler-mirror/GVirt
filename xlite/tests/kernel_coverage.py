#!/usr/bin/env python3
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
"""Run kernel tests under msprof and write Source JSON/LCOV coverage."""

from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import os
import queue
import re
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from contextlib import redirect_stderr, redirect_stdout, suppress
from dataclasses import dataclass, field
from datetime import datetime
from itertools import count
from pathlib import Path

import pytest
from kernel_dwarf_coverage import DwarfBaseline, DwarfError, load_dwarf_baseline
from kernel_dwarf_coverage import source_relative_path as dwarf_source_relative_path
from kernel_smoke_list import SmokeListError, load_smoke_cases


class CoverageError(RuntimeError):
    """The input cannot produce a complete, trustworthy coverage result."""


def _append_event(event: dict) -> None:
    event_file = os.environ.get("XLITE_COVERAGE_EVENT_FILE")
    if event_file:
        with Path(event_file).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event) + "\n")


def _is_torch_dtype(value) -> bool:
    value_type = type(value)
    return value_type.__module__ == "torch" and value_type.__name__ == "dtype"


def _dtype_names(value) -> list[str]:
    if _is_torch_dtype(value):
        return [str(value)]
    if isinstance(value, (list, tuple)):
        return [name for item in value for name in _dtype_names(item)]
    if isinstance(value, dict):
        return [name for key in sorted(value, key=repr) for name in _dtype_names(value[key])]
    return []


def _definition_nodeid(item) -> str:
    originalname = getattr(item, "originalname", None)
    if originalname and item.nodeid.endswith(item.name):
        return item.nodeid[: -len(item.name)] + originalname
    return item.nodeid


def _collection_metadata(item) -> dict:
    callspec = getattr(item, "callspec", None)
    parameters = getattr(callspec, "params", {})
    dtype_signature = []
    for name, value in sorted(parameters.items()):
        dtypes = _dtype_names(value)
        if dtypes:
            dtype_signature.append([name, dtypes])
    return {
        "definition": _definition_nodeid(item),
        "dtype_signature": dtype_signature,
        "smoke": item.get_closest_marker("smoke") is not None,
        "markers": sorted({marker.name for marker in item.iter_markers()}),
    }


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(items):
    collect_file = os.environ.get("XLITE_COVERAGE_COLLECT_FILE")
    if collect_file:
        records = [
            {
                "nodeid": item.nodeid,
                "path": str(item.path.resolve()),
                "multi_npu": item.get_closest_marker("multi_npu") is not None,
                **_collection_metadata(item),
            }
            for item in items
        ]
        Path(collect_file).write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")


def pytest_runtest_logstart(nodeid):
    _append_event({"event": "started", "nodeid": nodeid})


def pytest_runtest_logreport(report):
    if report.failed:
        _append_event({"event": "failed", "nodeid": report.nodeid, "when": report.when})


HEADER_SIZE = 12
SOURCE_BLOCK = 1
API_FILE_BLOCK = 3
SOURCE_PATH_SIZE = 4096


class CoverageData:
    def __init__(self) -> None:
        self.mapped: dict[str, set[int]] = defaultdict(set)
        self.hits: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))
        self.baseline: dict[str, set[int]] = defaultdict(set)
        self.baseline_provenance: dict | None = None
        self.profile_files = 0
        self.line_records = 0
        self.execution_count_overflow_records = 0
        self.launches: set[Path] = set()
        self.ignored_inputs: list[Path] = []

    def add_mapped(self, relative_path: str, line: int) -> None:
        self.mapped[relative_path].add(line)

    def add_hit(self, relative_path: str, line: int, count: int) -> None:
        self.hits[relative_path][line] += count

    def add_baseline(self, baseline: DwarfBaseline) -> None:
        for path, lines in baseline.lines.items():
            self.baseline[path].update(lines)
        self.baseline_provenance = {
            "kind": "ascend-device-dwarf-line-and-subprogram-declaration-mappings",
            "objects": [{"path": str(path), "sha256": binary_sha256(path)} for path in baseline.objects],
            "files": baseline.file_count,
            "lines": baseline.line_count,
        }

    def file_lines(self, relative_path: str) -> set[int]:
        return (
            self.baseline.get(relative_path, set())
            | self.mapped.get(relative_path, set())
            | self.hits.get(relative_path, {}).keys()
        )

    def files(self) -> list[str]:
        return sorted(self.baseline.keys() | self.mapped.keys() | self.hits.keys())

    def totals(self) -> tuple[int, int]:
        covered = 0
        total = 0
        for path in self.files():
            lines = self.file_lines(path)
            total += len(lines)
            covered += sum(self.hits.get(path, {}).get(line, 0) > 0 for line in lines)
        return covered, total


def merge_coverage(target: CoverageData, source: CoverageData) -> None:
    for path, lines in source.baseline.items():
        target.baseline[path].update(lines)
    for path, lines in source.mapped.items():
        target.mapped[path].update(lines)
    for path, lines in source.hits.items():
        for line, hits in lines.items():
            target.hits[path][line] += hits
    target.profile_files += source.profile_files
    target.line_records += source.line_records
    target.execution_count_overflow_records += source.execution_count_overflow_records
    target.launches.update(source.launches)
    target.ignored_inputs.extend(source.ignored_inputs)


def covered_line_files(data: CoverageData) -> list[dict]:
    return [
        {"path": path, "lines": sorted(line for line, count in data.hits[path].items() if count > 0)}
        for path in sorted(data.hits)
        if any(count > 0 for count in data.hits[path].values())
    ]


def source_relative_path(raw_path: str, source_root: Path) -> str | None:
    try:
        return dwarf_source_relative_path(raw_path, source_root)
    except DwarfError as exc:
        raise CoverageError(str(exc)) from exc


def iter_visualize_blocks(path: Path) -> Iterator[tuple[int, bytes]]:
    """Yield (type, unpadded payload) using msopprof's packed block format."""
    contents = path.read_bytes()
    offset = 0
    while offset < len(contents):
        if len(contents) - offset < HEADER_SIZE:
            raise CoverageError(f"truncated block header in {path} at byte {offset}")
        data_size = struct.unpack_from("<Q", contents, offset)[0]
        block_type = contents[offset + 8]
        padding = contents[offset + 9]
        if padding > 3 or data_size == 0 or data_size % 4 != 0 or data_size < padding:
            raise CoverageError(f"invalid/truncated block in {path} at byte {offset}")
        # SOURCE has a fixed-size path field omitted from dataSize, matching
        # MindStudio Insight SourceFileParser::ParseDataBlocks.
        allocated_size = data_size + (SOURCE_PATH_SIZE if block_type == SOURCE_BLOCK else 0)
        end = offset + HEADER_SIZE + allocated_size
        if end > len(contents):
            raise CoverageError(f"invalid/truncated block in {path} at byte {offset}")
        yield block_type, contents[offset + HEADER_SIZE : end - padding]
        offset = end


def read_source_file_lines(payload: bytes, profile: Path, source_root: Path, data: CoverageData) -> None:
    """Aggregate one API_FILE JSON payload, retaining zero-execution lines."""
    try:
        document = json.loads(payload.rstrip(b"\0"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CoverageError(f"invalid API_FILE JSON in {profile}") from exc
    if not isinstance(document, dict):
        raise CoverageError(f"API_FILE root is not an object in {profile}")
    files = document.get("Files")
    if not isinstance(files, list):
        raise CoverageError(f"API_FILE has no Files array in {profile}")

    for source_file in files:
        if not isinstance(source_file, dict):
            raise CoverageError(f"invalid Files entry in {profile}")
        source = source_file.get("Source")
        if not isinstance(source, str):
            raise CoverageError(f"invalid Source path in {profile}")
        relative_path = source_relative_path(source, source_root)
        if relative_path is None:
            continue
        lines = source_file.get("Lines")
        if not isinstance(lines, list):
            raise CoverageError(f"source file has no Lines array in {profile}: {source}")
        for line in lines:
            if not isinstance(line, dict):
                raise CoverageError(f"invalid Lines entry in {profile}: {source}")
            number = line.get("Line")
            counts = line.get("Instructions Executed")
            if not isinstance(number, int) or isinstance(number, bool) or number <= 0:
                raise CoverageError(f"invalid source line number in {profile}: {source}")
            if not isinstance(counts, list) or any(
                not isinstance(count, int) or isinstance(count, bool) for count in counts
            ):
                raise CoverageError(f"invalid Instructions Executed in {profile}: {source}:{number}")
            data.add_mapped(relative_path, number)
            if any(count < 0 for count in counts):
                # msprof wraps hot-loop counters through int32; a negative value
                # still proves execution, but its exact hit count is unrecoverable.
                data.execution_count_overflow_records += 1
                data.add_hit(relative_path, number, 1)
            else:
                data.add_hit(relative_path, number, sum(counts))
            data.line_records += 1


def validate_coverage(profile: Path, data: CoverageData) -> None:
    if not data.profile_files:
        raise CoverageError(f"no on-device Source API_FILE records found under {profile}")
    if not data.mapped:
        raise CoverageError(f"no xlite kernel source mappings found under {profile}")
    if not any(count > 0 for lines in data.hits.values() for count in lines.values()):
        raise CoverageError(f"all xlite source lines have zero executions under {profile}")


def read_profile(profile: Path, source_root: Path, data: CoverageData, *, validate: bool = True) -> list[Path]:
    inputs = [profile] if profile.is_file() else sorted(profile.rglob("visualize_data.bin"))
    if not inputs:
        raise CoverageError(f"no visualize_data.bin files found under {profile}")

    for input_path in inputs:
        found = False
        for block_type, payload in iter_visualize_blocks(input_path):
            if block_type != API_FILE_BLOCK:
                continue
            found = True
            read_source_file_lines(payload, input_path, source_root, data)
        if not found:
            # Torch reference kernels often lack -g; keep omissions auditable.
            data.ignored_inputs.append(input_path)
            continue
        data.profile_files += 1
        data.launches.add(input_path.parent)
    if validate:
        validate_coverage(profile, data)
    return inputs


def source_provenance(source_root: Path) -> dict[str, str | bool | None]:
    result: dict[str, str | bool | None] = {"revision": None, "kernels_dirty": None}
    try:
        revision = subprocess.run(
            ["git", "-C", str(source_root), "rev-parse", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        status = subprocess.run(
            ["git", "-C", str(source_root), "status", "--porcelain", "--", "csrc/kernels"],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return result
    if revision.returncode == 0:
        result["revision"] = revision.stdout.strip()
    if status.returncode == 0:
        result["kernels_dirty"] = bool(status.stdout.strip())
    return result


def binary_sha256(binary: Path) -> str:
    digest = hashlib.sha256()
    with binary.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_reports(output: Path, profile: Path, source_root: Path, input_paths: list[str], data: CoverageData) -> None:
    if output.exists() or output.is_symlink():
        raise CoverageError(f"output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    covered, total = data.totals()
    files = []
    for relative_path in data.files():
        lines = data.file_lines(relative_path)
        file_hits = data.hits.get(relative_path, {})
        file_covered = sum(file_hits.get(line, 0) > 0 for line in lines)
        files.append(
            {
                "path": relative_path,
                "source_sha256": binary_sha256(source_root / relative_path),
                "covered_lines": file_covered,
                "total_lines": len(lines),
                "percent": 100.0 * file_covered / len(lines) if lines else 100.0,
                "lines": [{"line": line, "count": file_hits.get(line, 0)} for line in sorted(lines)],
            }
        )

    report = {
        "schema_version": 3 if data.baseline_provenance else 2,
        "kind": "ascend-msprof-source-basic-block-line-coverage",
        "profile": str(profile),
        "source_root": str(source_root),
        "conversion_git": source_provenance(source_root),
        "scope": (
            "compiled-kernel DWARF mappings plus observed Source mappings; includes unlaunched files"
            if data.baseline_provenance
            else "only kernels selected in each Source profile; includes their zero-count mapped lines"
        ),
        "baseline": data.baseline_provenance,
        "zero_coverage_files": [file_report["path"] for file_report in files if file_report["covered_lines"] == 0],
        "launches": len(data.launches),
        "profile_files": data.profile_files,
        "ignored_source_less_inputs": [str(path) for path in data.ignored_inputs],
        "line_records": data.line_records,
        "execution_count_overflow_records": data.execution_count_overflow_records,
        "covered_lines": covered,
        "total_lines": total,
        "percent": 100.0 * covered / total if total else 0.0,
        "input_paths": input_paths,
        "files": files,
    }
    with tempfile.TemporaryDirectory(prefix=f".{output.name}.", dir=output.parent) as temporary:
        temporary_output = Path(temporary)
        (temporary_output / "coverage.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        with (temporary_output / "coverage.lcov").open("w", encoding="utf-8") as stream:
            stream.write("TN:xlite-msprof-source\n")
            for file_report in files:
                stream.write(f"SF:{source_root / file_report['path']}\n")
                for line_report in file_report["lines"]:
                    stream.write(f"DA:{line_report['line']},{line_report['count']}\n")
                stream.write(f"LF:{file_report['total_lines']}\n")
                stream.write(f"LH:{file_report['covered_lines']}\n")
                stream.write("end_of_record\n")
        temporary_output.rename(output)


def print_summary(output: Path, data: CoverageData) -> None:
    covered, total = data.totals()
    percent = 100.0 * covered / total if total else 0.0
    print(f"msprof Source mapped-line coverage: {covered}/{total} ({percent:.2f}%)")
    if data.baseline_provenance:
        baseline = data.baseline_provenance
        print(f"Compiled-kernel DWARF baseline: {baseline['files']} files; {baseline['lines']} lines")
        zero_files = sum(not any(count > 0 for count in data.hits.get(path, {}).values()) for path in data.files())
        print(f"Files with no executed lines: {zero_files}")
    print(f"Launches: {len(data.launches)}; Source profiles: {data.profile_files}; line records: {data.line_records}")
    if data.execution_count_overflow_records:
        print(
            f"WARNING: {data.execution_count_overflow_records} execution counters overflowed; "
            "their hit counts are recorded as 1",
            file=sys.stderr,
        )
    if data.ignored_inputs:
        print(
            f"WARNING: ignored {len(data.ignored_inputs)} Source-less inputs; "
            "the report may be incomplete (see ignored_source_less_inputs in coverage.json)",
            file=sys.stderr,
        )
    for relative_path in data.files():
        lines = data.file_lines(relative_path)
        file_covered = sum(data.hits[relative_path].get(line, 0) > 0 for line in lines)
        print(f"  {file_covered:4d}/{len(lines):<4d} {relative_path}")
    print(f"JSON: {output / 'coverage.json'}")
    print(f"LCOV: {output / 'coverage.lcov'}")


MAX_FILTER_LENGTH = 1024
METADATA_NAME = "XLITE_COVERAGE_KERNEL_PREFIXES"
KERNEL_NAME_RE = re.compile(r"aclrtlaunch_([A-Za-z0-9_]+)\.h")
PREFIX_RE = re.compile(r"[A-Za-z0-9_]+")


@dataclass(frozen=True)
class PytestSelection:
    selectors: tuple[str, ...]
    keyword: str | None
    marker: str | None
    quiet: int
    verbose: int

    @staticmethod
    def add_arguments(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("-k", dest="keyword")
        parser.add_argument("-m", dest="marker")
        parser.add_argument("-q", dest="quiet", action="count", default=0)
        parser.add_argument("-v", dest="verbose", action="count", default=0)
        parser.add_argument("selectors", nargs="*")

    @classmethod
    def from_namespace(cls, namespace: argparse.Namespace) -> PytestSelection:
        return cls(tuple(namespace.selectors), namespace.keyword, namespace.marker, namespace.quiet, namespace.verbose)

    @classmethod
    def parse(cls, args: Sequence[str]) -> PytestSelection:
        parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        cls.add_arguments(parser)
        return cls.from_namespace(parser.parse_args(list(args)))

    def collection_args(self) -> list[str]:
        args = []
        if self.keyword is not None:
            args.extend(("-k", self.keyword))
        if self.marker is not None:
            args.extend(("-m", self.marker))
        args.extend(["-q"] * self.quiet)
        args.extend(["-v"] * self.verbose)
        args.extend(self.selectors)
        return args

    def verbosity_args(self) -> list[str]:
        return ["-q"] * self.quiet + ["-v"] * self.verbose


@dataclass(frozen=True)
class WorkItem:
    name: str
    path: str
    filter_id: str
    kernel_filter: str
    nodeids: tuple[str, ...]


@dataclass
class Attempt:
    name: str
    work: WorkItem
    directory: Path
    device: str
    pytest_rc: int | None
    msprof_rc: int
    input_count: int
    elapsed_seconds: float
    accepted: bool = False
    capped: bool = False
    profile_removed: bool = False
    error: str | None = None
    events: list[dict] = field(default_factory=list)


def normalize_prefixes(prefixes: Sequence[str]) -> tuple[str, ...]:
    """Remove duplicates and prefixes already covered by a broader entry."""
    unique = sorted(set(prefixes), key=lambda prefix: (len(prefix), prefix))
    normalized = []
    for prefix in unique:
        if not any(prefix.startswith(existing) for existing in normalized):
            normalized.append(prefix)
    return tuple(sorted(normalized))


def filter_groups(prefixes: Sequence[str]) -> list[tuple[str, str]]:
    groups = []
    current: list[str] = []
    for prefix in prefixes:
        candidate = "|".join([*current, prefix])
        if current and len(candidate) > MAX_FILTER_LENGTH:
            groups.append("|".join(current))
            current = [prefix]
        else:
            current.append(prefix)
        if len("|".join(current)) > MAX_FILTER_LENGTH:
            raise CoverageError(f"kernel prefix exceeds {MAX_FILTER_LENGTH} characters: {prefix}")
    if current:
        groups.append("|".join(current))
    return [(f"f{index:02d}", value) for index, value in enumerate(groups, start=1)]


def read_kernel_names(manifest: Path) -> tuple[str, ...]:
    if not manifest.is_file():
        raise CoverageError(f"kernel manifest not found: {manifest}; build xlite first")
    names = tuple(sorted(set(KERNEL_NAME_RE.findall(manifest.read_text(encoding="utf-8")))))
    if not names:
        raise CoverageError(f"no kernel names found in {manifest}")
    return names


def default_run_dir() -> Path:
    repo = Path(__file__).resolve().parent.parent
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return repo / "tests" / "test_output" / "kernel-coverage" / f"run-{timestamp}-{os.getpid()}"


def read_kernel_prefixes(path: Path) -> tuple[str, ...]:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (OSError, SyntaxError) as exc:
        raise CoverageError(f"cannot parse coverage metadata in {path}: {exc}") from exc
    assignments = []
    for node in tree.body:
        is_assignment = isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == METADATA_NAME for target in node.targets
        )
        is_annotation = (
            isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == METADATA_NAME
        )
        if is_assignment or is_annotation:
            assignments.append(node.value)
    if len(assignments) != 1 or assignments[0] is None:
        raise CoverageError(f"{path} must define exactly one top-level {METADATA_NAME} tuple")
    try:
        prefixes = ast.literal_eval(assignments[0])
    except (ValueError, TypeError) as exc:
        raise CoverageError(f"{METADATA_NAME} in {path} must be a literal tuple of strings") from exc
    if not isinstance(prefixes, tuple) or any(not isinstance(item, str) for item in prefixes):
        raise CoverageError(f"{METADATA_NAME} in {path} must be a tuple of strings")
    invalid = [prefix for prefix in prefixes if PREFIX_RE.fullmatch(prefix) is None]
    if invalid:
        raise CoverageError(f"invalid kernel prefixes in {path}: {invalid}")
    if len(set(prefixes)) != len(prefixes):
        raise CoverageError(f"duplicate kernel prefixes in {path}")
    normalized = normalize_prefixes(prefixes)
    if len(normalized) != len(prefixes):
        raise CoverageError(f"redundant kernel prefixes in {path}: use the broader prefix only")
    return normalized


class CoverageRunner:
    def __init__(
        self,
        run_dir: Path,
        pytest_args: Sequence[str],
        *,
        manifest: Path | None = None,
        python: str | None = None,
        devices: Sequence[str] | None = None,
        launch_count: int = 5000,
        shard_size: int = 50,
        msprof: str = "msprof",
        emit_test_coverage: bool = False,
        emit_work_coverage: bool = False,
        baseline: DwarfBaseline | None = None,
    ) -> None:
        self.run_dir = run_dir.resolve()
        self.repo = Path(__file__).resolve().parent.parent
        self.manifest = (manifest or self.repo / "build" / "aclrtlaunch_all.h").resolve()
        self.python = python or sys.executable
        self.msprof = msprof
        self.msprof_version: str | None = None
        self.selection = PytestSelection.parse(pytest_args)
        if not 1 <= launch_count <= 5000:
            raise CoverageError("launch_count must be from 1 to 5000")
        if shard_size <= 0:
            raise CoverageError("shard_size must be greater than zero")
        if emit_test_coverage and shard_size != 1:
            raise CoverageError("per-test coverage attribution requires shard_size=1")
        if emit_test_coverage and emit_work_coverage:
            raise CoverageError("test and work coverage attribution are mutually exclusive")
        self.launch_count = launch_count
        self.shard_size = shard_size
        self.emit_test_coverage = emit_test_coverage
        self.emit_work_coverage = emit_work_coverage
        self.devices = list(devices) if devices is not None else self.visible_devices()
        if not self.devices or len(set(self.devices)) != len(self.devices):
            raise CoverageError("visible NPU IDs must be nonempty and unique")
        self.attempt_ids = count(1)
        self.id_lock = threading.Lock()
        self.print_lock = threading.Lock()
        self.records_lock = threading.Lock()
        self.records: list[dict] = []
        self.completed_coverage: set[tuple[str, str]] = set()
        self.collected_tests: dict[str, str] = {}
        self.collected_metadata: dict[str, dict] = {}
        self.test_coverage_records: list[dict] = []
        self.work_coverage_records: list[dict] = []
        self.expected_filters: dict[str, list[str]] = {}
        self.metadata: dict[str, list[str]] = {}
        self.file_inputs: Counter[str] = Counter()
        self.failed_tests: set[str] = set()
        self.run_errors: list[str] = []
        self.accepted_inputs = 0
        self.coverage = CoverageData()
        if baseline is not None:
            self.coverage.add_baseline(baseline)
        self.input_paths: list[str] = []
        self.pytest_failed = False

    def visible_devices(self) -> list[str]:
        raw = os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
        if raw is not None:
            devices = [device.strip() for device in raw.split(",") if device.strip()]
            if not devices:
                raise CoverageError("ASCEND_RT_VISIBLE_DEVICES is empty")
            return devices
        command = [self.python, "-c", "import torch, torch_npu; print(torch.npu.device_count())"]
        result = subprocess.run(command, check=False, capture_output=True, text=True)
        if result.returncode != 0:
            raise CoverageError(f"cannot enumerate NPUs: {result.stdout}{result.stderr}")
        try:
            device_count = int(result.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError) as exc:
            raise CoverageError(f"cannot parse NPU count: {result.stdout!r}") from exc
        if device_count <= 0:
            raise CoverageError("no usable NPUs are visible")
        return [str(device) for device in range(device_count)]

    def inspect_profiler(self) -> None:
        for flag in ("--version", "-V"):
            try:
                result = subprocess.run([self.msprof, flag], check=False, capture_output=True, text=True, timeout=10)
            except (OSError, subprocess.TimeoutExpired):
                return
            if result.returncode == 0:
                self.msprof_version = (result.stdout or result.stderr).strip()
                return

    def log(self, message: str) -> None:
        with self.print_lock:
            print(message, flush=True)

    def child_env(self) -> dict[str, str]:
        env = os.environ.copy()
        env["PYTEST_ADDOPTS"] = ""
        env["PYTHONPATH"] = str(self.repo / "tests") + os.pathsep + env.get("PYTHONPATH", "")
        env.pop("XLITE_COVERAGE_COLLECT_FILE", None)
        env.pop("XLITE_COVERAGE_EVENT_FILE", None)
        return env

    def collect(self) -> list[dict]:
        collect_file = self.run_dir / "collected-tests.json"
        command = [
            self.python,
            str(Path(__file__).resolve()),
            "--pytest",
            *self.selection.collection_args(),
            "--collect-only",
            "--color=no",
        ]
        log_path = self.run_dir / "collection.log"
        env = self.child_env()
        env["XLITE_COVERAGE_COLLECT_FILE"] = str(collect_file)
        with log_path.open("w", encoding="utf-8") as stream:
            result = subprocess.run(
                command, cwd=self.repo, env=env, check=False, stdout=stream, stderr=subprocess.STDOUT, text=True
            )
        if result.returncode != 0:
            raise CoverageError(f"pytest collection failed with status {result.returncode}; see {log_path}")
        try:
            records = json.loads(collect_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise CoverageError(f"pytest did not write valid collection records: {collect_file}") from exc
        if not isinstance(records, list) or not records:
            raise CoverageError(f"pytest selected no tests; see {log_path}")

        selected = {}
        metadata = {}
        for record in records:
            if not isinstance(record, dict) or not isinstance(record.get("nodeid"), str):
                raise CoverageError("invalid pytest collection record")
            nodeid = record["nodeid"]
            try:
                path = Path(record["path"]).resolve().relative_to(self.repo).as_posix()
            except (TypeError, ValueError) as exc:
                raise CoverageError(f"selected test is outside the repository: {record}") from exc
            if not path.startswith("tests/kernels/") or not Path(path).name.startswith("test_"):
                raise CoverageError(f"selected test is outside tests/kernels: {path}")
            if record.get("multi_npu"):
                raise CoverageError(f"coordinated multi-NPU tests are not supported: {nodeid}")
            if nodeid in selected and selected[nodeid] != path:
                raise CoverageError(f"node ID maps to multiple files: {nodeid}")
            selected.setdefault(nodeid, path)
            metadata.setdefault(
                nodeid,
                {
                    "definition": record.get("definition", nodeid),
                    "dtype_signature": record.get("dtype_signature", []),
                    "smoke": bool(record.get("smoke", False)),
                    "markers": record.get("markers", []),
                },
            )
        self.collected_tests = selected
        self.collected_metadata = metadata
        return [{"nodeid": nodeid, "path": path} for nodeid, path in selected.items()]

    def build_work(self, records: list[dict]) -> list[WorkItem]:
        kernel_names = read_kernel_names(self.manifest)
        by_file: dict[str, list[str]] = defaultdict(list)
        for record in records:
            by_file[record["path"]].append(record["nodeid"])

        work = []
        for path in sorted(by_file):
            prefixes = read_kernel_prefixes(self.repo / path)
            if not prefixes:
                raise CoverageError(f"{path} declares no AscendC kernels and cannot be profiled")
            unmatched = [prefix for prefix in prefixes if not any(name.startswith(prefix) for name in kernel_names)]
            if unmatched:
                raise CoverageError(f"kernel prefixes do not match {self.manifest}: {path}: {unmatched}")
            self.metadata[path] = list(prefixes)
            filters = filter_groups(prefixes)
            self.expected_filters[path] = [filter_id for filter_id, _ in filters]
            for filter_id, kernel_filter in filters:
                nodeids = by_file[path]
                for offset in range(0, len(nodeids), self.shard_size):
                    work.append(
                        WorkItem(
                            f"task-{len(work) + 1:04d}",
                            path,
                            filter_id,
                            kernel_filter,
                            tuple(nodeids[offset : offset + self.shard_size]),
                        )
                    )
        return work

    def write_wrapper(self, directory: Path, rc_file: Path, nodeids: tuple[str, ...]) -> Path:
        wrapper = directory / "pytest.sh"
        command = [
            self.python,
            str(Path(__file__).resolve()),
            "--pytest",
            "--color=no",
            # Collection already applied markers; explicit selected node IDs must not be deselected again.
            "-m",
            "",
            *self.selection.verbosity_args(),
            *nodeids,
        ]
        wrapper.write_text(
            "#!/usr/bin/env bash\n"
            "set -uo pipefail\n"
            f"cd {shlex.quote(str(self.repo))}\n"
            f"{shlex.join(command)}\n"
            "rc=$?\n"
            f"printf '%s\\n' \"$rc\" > {shlex.quote(str(rc_file))} 2>/dev/null || true\n"
            'exit "$rc"\n',
            encoding="utf-8",
        )
        wrapper.chmod(0o755)
        return wrapper

    def read_events(self, path: Path) -> list[dict]:
        if not path.is_file():
            return []
        events = []
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError as exc:
                raise CoverageError(f"invalid pytest event record in {path}") from exc
            if (
                not isinstance(event, dict)
                or not isinstance(event.get("nodeid"), str)
                or event.get("event") not in ("started", "failed")
            ):
                raise CoverageError(f"invalid pytest event record in {path}")
            events.append(event)
        return events

    def profile(self, work: WorkItem, attempt_name: str, device: str) -> Attempt:
        directory = self.run_dir / "attempts" / attempt_name
        profile_out = directory / "profile"
        directory.mkdir(parents=True)
        rc_file = directory / "pytest.rc"
        event_file = directory / "events.jsonl"
        wrapper = self.write_wrapper(directory, rc_file, work.nodeids)
        env = self.child_env()
        env["ASCEND_RT_VISIBLE_DEVICES"] = device
        env["XLITE_COVERAGE_EVENT_FILE"] = str(event_file)
        command = [
            self.msprof,
            "op",
            "--aic-metrics=Source",
            f"--output={profile_out}",
            f"--launch-count={self.launch_count}",
            "--warm-up=0",
            f"--kernel-name={work.kernel_filter}",
            str(wrapper),
        ]
        (directory / "command.json").write_text(json.dumps(command, indent=2) + "\n", encoding="utf-8")
        (directory / "work.json").write_text(json.dumps(work.__dict__, indent=2) + "\n", encoding="utf-8")
        log_path = directory / "msprof.log"
        started = time.monotonic()
        with log_path.open("w", encoding="utf-8") as stream:
            result = subprocess.run(
                command, cwd=self.repo, env=env, check=False, stdout=stream, stderr=subprocess.STDOUT
            )
        elapsed_seconds = time.monotonic() - started
        pytest_rc = None
        if rc_file.is_file():
            with suppress(ValueError):
                pytest_rc = int(rc_file.read_text(encoding="utf-8").strip())
        profiles = [path for path in profile_out.glob("OPPROF_*") if path.is_dir()]
        inputs = sorted(profiles[0].rglob("visualize_data.bin")) if len(profiles) == 1 else []
        error = None
        if result.returncode != 0:
            error = f"msprof exited with status {result.returncode}"
        elif pytest_rc is None:
            error = "pytest did not report a valid exit status"
        elif pytest_rc not in (0, 1):
            error = f"pytest exited with infrastructure status {pytest_rc}"
        elif len(profiles) > 1:
            error = f"expected at most one OPPROF_* directory, found {len(profiles)}"
        attempt = Attempt(
            attempt_name,
            work,
            directory,
            device,
            pytest_rc,
            result.returncode,
            len(inputs),
            elapsed_seconds,
            error=error,
        )
        try:
            attempt.events = self.read_events(event_file)
        except CoverageError as exc:
            attempt.error = attempt.error or str(exc)
        return attempt

    def accept(self, attempt: Attempt, profiles: list[Path]) -> None:
        started = [event["nodeid"] for event in attempt.events if event["event"] == "started"]
        selected = set(attempt.work.nodeids)
        started_set = set(started)
        event_tests = {event["nodeid"] for event in attempt.events}
        if len(started) != len(started_set) or started_set != selected or event_tests != selected:
            raise CoverageError(
                f"started {len(started_set)} unique tests for {len(selected)} selected tests; "
                "duplicate or unexpected test events are not supported"
            )
        inputs = sorted(profiles[0].rglob("visualize_data.bin")) if profiles else []
        data = CoverageData()
        if inputs:
            read_profile(profiles[0], self.repo, data, validate=False)
        test_coverage_record = None
        if self.emit_test_coverage:
            if len(selected) != 1:
                raise CoverageError("per-test coverage attribution requires exactly one selected test per attempt")
            nodeid = attempt.work.nodeids[0]
            test_coverage_record = {
                "schema_version": 1,
                "nodeid": nodeid,
                "path": attempt.work.path,
                "filter_id": attempt.work.filter_id,
                "kernel_name": attempt.work.kernel_filter,
                "pytest_rc": attempt.pytest_rc,
                "elapsed_seconds": attempt.elapsed_seconds,
                "covered_lines": covered_line_files(data),
                **self.collected_metadata[nodeid],
            }
        work_coverage_record = None
        if self.emit_work_coverage:
            work_coverage_record = {
                "schema_version": 1,
                "work": attempt.work.name,
                "path": attempt.work.path,
                "filter_id": attempt.work.filter_id,
                "kernel_name": attempt.work.kernel_filter,
                "nodeids": list(attempt.work.nodeids),
                "pytest_rc": attempt.pytest_rc,
                "elapsed_seconds": attempt.elapsed_seconds,
                "covered_lines": covered_line_files(data),
            }
        profile_dir = attempt.directory / "profile"
        if profile_dir.exists():
            shutil.rmtree(profile_dir)
        attempt.profile_removed = True
        attempt.accepted = True
        attempt.input_count = len(inputs)
        with self.records_lock:
            merge_coverage(self.coverage, data)
            if test_coverage_record is not None:
                with (self.run_dir / "test-coverage.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(test_coverage_record, sort_keys=True) + "\n")
                self.test_coverage_records.append(test_coverage_record)
            if work_coverage_record is not None:
                with (self.run_dir / "work-coverage.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(work_coverage_record, sort_keys=True) + "\n")
                self.work_coverage_records.append(work_coverage_record)
            self.input_paths.extend(str(path) for path in inputs)
            for nodeid in selected:
                self.completed_coverage.add((nodeid, attempt.work.filter_id))
            self.file_inputs[attempt.work.path] += len(inputs)
            self.accepted_inputs += len(inputs)

    def record(self, attempt: Attempt) -> None:
        failed = {event["nodeid"] for event in attempt.events if event.get("event") == "failed"}
        record = {
            "attempt": attempt.name,
            "task": attempt.work.name,
            "path": attempt.work.path,
            "filter_id": attempt.work.filter_id,
            "kernel_name": attempt.work.kernel_filter,
            "test_count": len(attempt.work.nodeids),
            "device": attempt.device,
            "pytest_rc": attempt.pytest_rc,
            "msprof_rc": attempt.msprof_rc,
            "input_count": attempt.input_count,
            "elapsed_seconds": attempt.elapsed_seconds,
            "accepted": attempt.accepted,
            "capped": attempt.capped,
            "profile_removed": attempt.profile_removed,
            "error": attempt.error,
            "log": str(attempt.directory / "msprof.log"),
            "work": str(attempt.directory / "work.json"),
        }
        with self.records_lock:
            if attempt.pytest_rc == 1:
                self.pytest_failed = True
                if not failed:
                    self.run_errors.append(f"{attempt.name}: pytest failed without identifiable failed-test events")
            self.failed_tests.update(failed)
            self.records.append(record)
        status = "accepted" if attempt.accepted else "capped" if attempt.capped else "failed"
        self.log(
            f"{attempt.name}: {status}; tests={len(attempt.work.nodeids)} inputs={attempt.input_count} "
            f"pytest={attempt.pytest_rc} msprof={attempt.msprof_rc}"
        )

    def process(self, work: WorkItem, device: str, work_queue: queue.Queue) -> None:
        with self.id_lock:
            attempt_name = f"attempt-{next(self.attempt_ids):04d}"
        try:
            attempt = self.profile(work, attempt_name, device)
        except Exception as exc:
            with self.records_lock:
                self.run_errors.append(f"{attempt_name}: {exc}")
            self.log(f"{attempt_name}: failed before profiling: {exc}")
            return
        if attempt.error:
            with self.records_lock:
                self.run_errors.append(f"{attempt.name}: {attempt.error}")
            self.record(attempt)
            return
        profiles = [path for path in (attempt.directory / "profile").glob("OPPROF_*") if path.is_dir()]
        attempt.capped = attempt.input_count >= self.launch_count
        if attempt.capped:
            self.record(attempt)
            if len(work.nodeids) == 1:
                with self.records_lock:
                    self.run_errors.append(
                        f"{attempt.name}: one test reached the {self.launch_count}-launch cap; "
                        "its profile cannot be completed by splitting"
                    )
                return
            midpoint = len(work.nodeids) // 2
            self.log(f"{attempt.name}: launch cap reached; splitting {work.name}")
            work_queue.put(
                WorkItem(work.name + "-a", work.path, work.filter_id, work.kernel_filter, work.nodeids[:midpoint])
            )
            work_queue.put(
                WorkItem(work.name + "-b", work.path, work.filter_id, work.kernel_filter, work.nodeids[midpoint:])
            )
            return
        try:
            self.accept(attempt, profiles)
        except Exception as exc:
            attempt.error = f"cannot accept profile: {exc}"
            with self.records_lock:
                self.run_errors.append(f"{attempt.name}: {attempt.error}")
            self.record(attempt)
            return
        self.record(attempt)

    def worker(self, device: str, work_queue: queue.Queue) -> None:
        while True:
            work = work_queue.get()
            try:
                if work is None:
                    return
                self.process(work, device, work_queue)
            except Exception as exc:
                with self.records_lock:
                    self.run_errors.append(f"{work.name}: unhandled worker failure: {exc}")
            finally:
                work_queue.task_done()

    def expected_coverage(self) -> set[tuple[str, str]]:
        return {
            (nodeid, filter_id)
            for nodeid, path in self.collected_tests.items()
            for filter_id in self.expected_filters.get(path, [])
        }

    def convert(self) -> int | None:
        if not self.accepted_inputs:
            return None
        stdout = io.StringIO()
        stderr = io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            try:
                validate_coverage(self.run_dir / "attempts", self.coverage)
                write_reports(
                    self.run_dir / "report",
                    self.run_dir / "attempts",
                    self.repo,
                    self.input_paths,
                    self.coverage,
                )
                print_summary(self.run_dir / "report", self.coverage)
            except (CoverageError, OSError, KeyError) as error:
                print(f"error: {error}", file=sys.stderr)
                report_rc = 2
            else:
                report_rc = 0
        (self.run_dir / "converter.log").write_text(stdout.getvalue() + stderr.getvalue(), encoding="utf-8")
        sys.stdout.write(stdout.getvalue())
        sys.stderr.write(stderr.getvalue())
        return report_rc

    def write_test_coverage(self) -> Path | None:
        if not self.emit_test_coverage:
            return None
        output = self.run_dir / "test-coverage.jsonl"
        records = sorted(
            self.test_coverage_records,
            key=lambda record: (record["nodeid"], record["filter_id"]),
        )
        with output.open("w", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, sort_keys=True) + "\n")
        return output

    def write_work_coverage(self) -> Path | None:
        if not self.emit_work_coverage:
            return None
        output = self.run_dir / "work-coverage.jsonl"
        records = sorted(
            self.work_coverage_records,
            key=lambda record: (record["path"], record["work"], record["filter_id"]),
        )
        with output.open("w", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, sort_keys=True) + "\n")
        return output

    def write_summary(self, report_rc: int | None) -> None:
        test_coverage_path = self.write_test_coverage()
        work_coverage_path = self.write_work_coverage()
        expected = self.expected_coverage()
        missing_coverage = sorted(expected - self.completed_coverage)
        missing_tests = sorted({nodeid for nodeid, _ in missing_coverage})
        summary = {
            "collected_tests": len(self.collected_tests),
            "completed_tests": len(self.collected_tests) - len(missing_tests),
            "missing_tests": missing_tests,
            "missing_coverage": [{"nodeid": nodeid, "filter_id": filter_id} for nodeid, filter_id in missing_coverage],
            "workers": len(self.devices),
            "devices": self.devices,
            "initial_shard_size": self.shard_size,
            "launch_count": self.launch_count,
            "collection_sha256": hashlib.sha256((self.run_dir / "collected-tests.json").read_bytes()).hexdigest(),
            "manifest": str(self.manifest),
            "manifest_sha256": hashlib.sha256(self.manifest.read_bytes()).hexdigest(),
            "msprof": self.msprof,
            "msprof_version": self.msprof_version,
            "kernel_prefixes": self.metadata,
            "accepted_inputs": self.accepted_inputs,
            "accepted_attempts": sum(record["accepted"] for record in self.records),
            "capped_attempts": sum(record["capped"] for record in self.records),
            "test_coverage": str(test_coverage_path) if test_coverage_path else None,
            "test_coverage_records": len(self.test_coverage_records),
            "test_coverage_sha256": hashlib.sha256(test_coverage_path.read_bytes()).hexdigest()
            if test_coverage_path
            else None,
            "work_coverage": str(work_coverage_path) if work_coverage_path else None,
            "work_coverage_records": len(self.work_coverage_records),
            "work_coverage_sha256": hashlib.sha256(work_coverage_path.read_bytes()).hexdigest()
            if work_coverage_path
            else None,
            "pytest_failed": self.pytest_failed,
            "failed_tests": sorted(self.failed_tests),
            "run_errors": self.run_errors,
            "baseline": self.coverage.baseline_provenance,
            "report_rc": report_rc,
            "attempts": self.records,
        }
        (self.run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    def run(self) -> int:
        self.run_dir.mkdir(parents=True, exist_ok=False)
        self.inspect_profiler()
        records = self.collect()
        work_items = self.build_work(records)
        self.log(
            f"Collected {len(self.collected_tests)} unique tests in {len(self.expected_filters)} files; "
            f"workers={len(self.devices)}; shard size={self.shard_size}; launch cap={self.launch_count}"
        )

        work_queue: queue.Queue = queue.Queue()
        for work in work_items:
            work_queue.put(work)
        threads = [
            threading.Thread(target=self.worker, args=(device, work_queue), daemon=True) for device in self.devices
        ]
        for thread in threads:
            thread.start()
        work_queue.join()
        for _ in threads:
            work_queue.put(None)
        work_queue.join()
        for thread in threads:
            thread.join()

        missing_coverage = self.expected_coverage() - self.completed_coverage
        if missing_coverage:
            self.run_errors.append(f"{len(missing_coverage)} test/filter pairs have no complete profile")
        for path in self.expected_filters:
            if self.file_inputs[path] == 0:
                self.run_errors.append(f"{path}: no accepted Source inputs; check kernel prefixes and test selection")
        if not self.accepted_inputs:
            self.run_errors.append("no accepted Source profiles were produced")
        report_rc = self.convert()
        self.write_summary(report_rc)
        self.log(f"Run summary: {self.run_dir / 'summary.json'}")
        if self.run_errors or report_rc not in (None, 0):
            return 2
        if self.pytest_failed:
            self.log("pytest failed; valid coverage reports are still available")
            return 1
        return 0


def _load_baseline(build_dir: Path, source_root: Path, readelf: str) -> DwarfBaseline:
    try:
        return load_dwarf_baseline(build_dir, source_root, readelf=readelf)
    except DwarfError as exc:
        raise CoverageError(str(exc)) from exc


def parse_convert_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True, help="Source OPPROF_* directory or visualize_data.bin")
    parser.add_argument("--source-root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--output", type=Path, required=True, help="directory for coverage.json and coverage.lcov")
    parser.add_argument("--all-kernels", action="store_true", help="include all compiled kernels with zero-hit lines")
    parser.add_argument("--build-dir", type=Path, help="CANN build tree containing merged device objects")
    parser.add_argument("--readelf", default="readelf", help="readelf binary used with --all-kernels")
    return parser.parse_args(argv)


def convert_main(argv: list[str] | None = None) -> int:
    args = parse_convert_args(sys.argv[1:] if argv is None else argv)
    source_root = args.source_root.resolve()
    profile = args.profile.resolve()
    output = args.output.absolute()
    data = CoverageData()
    if args.build_dir and not args.all_kernels:
        raise CoverageError("--build-dir requires --all-kernels")
    if args.all_kernels:
        build_dir = (args.build_dir or source_root / "build").resolve()
        data.add_baseline(_load_baseline(build_dir, source_root, args.readelf))
    inputs = read_profile(profile, source_root, data)
    input_paths = [str(path) for path in inputs]
    write_reports(output, profile, source_root, input_paths, data)
    print_summary(output, data)
    return 0


def read_nodeid_file(path: Path) -> list[str]:
    if path.suffix != ".json":
        try:
            return load_smoke_cases(path)
        except SmokeListError as exc:
            raise CoverageError(f"cannot load candidate node IDs: {exc}") from exc
    try:
        nodeids = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CoverageError(f"cannot load candidate node IDs: {exc}") from exc
    if (
        not isinstance(nodeids, list)
        or not nodeids
        or any(not isinstance(nodeid, str) or not nodeid for nodeid in nodeids)
        or len(set(nodeids)) != len(nodeids)
    ):
        raise CoverageError("candidate node ID file must be a nonempty list of unique strings")
    return nodeids


def parse_run_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    PytestSelection.add_arguments(parser)
    parser.add_argument("--run-dir", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--nodeid-file", type=Path, help="JSON list or newline-delimited pytest node IDs")
    parser.add_argument("--all-kernels", action="store_true", help="include all compiled kernels with zero-hit lines")
    parser.add_argument("--build-dir", type=Path, help="CANN build tree containing merged device objects")
    parser.add_argument("--readelf", default="readelf", help="readelf binary used with --all-kernels")
    parser.add_argument("--manifest", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--python", help=argparse.SUPPRESS)
    parser.add_argument("--devices", help=argparse.SUPPRESS)
    parser.add_argument("--launch-count", type=int, default=5000, help=argparse.SUPPRESS)
    parser.add_argument(
        "--shard-size", type=int, default=50, help="tests per profile (default: 50); attribution requires 1"
    )
    parser.add_argument(
        "--emit-test-coverage",
        action="store_true",
        help="write per-test line fingerprints; requires --shard-size 1",
    )
    parser.add_argument(
        "--emit-work-coverage",
        action="store_true",
        help="write accepted-work line fingerprints for group-based selection",
    )
    parser.add_argument("--msprof", default="msprof", help=argparse.SUPPRESS)
    namespace = parser.parse_args(list(argv))
    namespace.pytest_args = PytestSelection.from_namespace(namespace).collection_args()
    return namespace


def run_main(argv: Sequence[str] | None = None) -> int:
    args = parse_run_args(sys.argv[1:] if argv is None else argv)
    if args.nodeid_file:
        args.pytest_args.extend(read_nodeid_file(args.nodeid_file))
    run_dir = (args.run_dir or default_run_dir()).resolve()
    if run_dir.exists():
        raise CoverageError(f"output directory already exists: {run_dir}")
    repo = Path(__file__).resolve().parent.parent
    baseline = None
    if args.build_dir and not args.all_kernels:
        raise CoverageError("--build-dir requires --all-kernels")
    if args.all_kernels:
        baseline = _load_baseline((args.build_dir or repo / "build").resolve(), repo, args.readelf)
    manifest = (args.manifest or repo / "build" / "aclrtlaunch_all.h").resolve()
    read_kernel_names(manifest)
    if shutil.which(args.msprof) is None:
        raise CoverageError(f"msprof not found: {args.msprof}")
    devices = None
    if args.devices is not None:
        devices = [device.strip() for device in args.devices.split(",") if device.strip()]
    runner = CoverageRunner(
        run_dir,
        args.pytest_args,
        manifest=manifest,
        python=args.python,
        devices=devices,
        launch_count=args.launch_count,
        shard_size=args.shard_size,
        msprof=args.msprof,
        emit_test_coverage=args.emit_test_coverage,
        emit_work_coverage=args.emit_work_coverage,
        baseline=baseline,
    )
    return runner.run()


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "--pytest":
        # Direct execution avoids depending on PYTHONPATH for pytest's -p import.
        return pytest.main(args[1:], plugins=[sys.modules[__name__]])
    if args and args[0] == "convert":
        return convert_main(args[1:])
    return run_main(args)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (CoverageError, OSError, KeyError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2) from None
