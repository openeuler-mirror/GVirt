#!/usr/bin/env python3
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
"""Select a small kernel-test set with dtype, semantic, and line-coverage constraints."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, replace
from pathlib import Path

from kernel_smoke_list import SmokeListError, write_smoke_cases
from kernel_smoke_manifest import KIND, SCHEMA_VERSION, SmokeManifestError, write_manifest

REPO = Path(__file__).resolve().parent.parent
EXCLUDED_MARKERS = frozenset({"flaky", "broken", "multi_npu", "slow"})
Line = tuple[str, int]


class SelectionError(RuntimeError):
    """The input cannot produce a complete, deterministic smoke selection."""


@dataclass(frozen=True)
class Candidate:
    nodeid: str
    path: str
    definition: str
    dtype_signature: str
    smoke: bool
    lines: frozenset[Line]
    elapsed_seconds: float


def _definition(nodeid: str) -> str:
    name = nodeid.rsplit("::", 1)[-1]
    if "[" not in name:
        return nodeid
    return nodeid[: -len(name)] + name.split("[", 1)[0]


def read_collection(path: Path) -> dict[str, dict]:
    try:
        records = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SelectionError(f"cannot load collection {path}: {exc}") from exc
    if not isinstance(records, list) or not records:
        raise SelectionError(f"collection must be a nonempty JSON list: {path}")
    selected = {}
    for record in records:
        if not isinstance(record, dict) or not isinstance(record.get("nodeid"), str):
            raise SelectionError(f"invalid collection record in {path}: {record!r}")
        nodeid = record["nodeid"]
        path_string = nodeid.split("::", 1)[0]
        if not path_string.startswith("tests/kernels/test_") or not path_string.endswith(".py"):
            raise SelectionError(f"collected test is outside tests/kernels: {nodeid}")
        markers = record.get("markers", [])
        if not isinstance(markers, list) or any(not isinstance(marker, str) for marker in markers):
            raise SelectionError(f"invalid markers for collected test: {nodeid}")
        if EXCLUDED_MARKERS.intersection(markers):
            continue
        signature = record.get("dtype_signature", [])
        if not isinstance(signature, list):
            raise SelectionError(f"invalid dtype signature for collected test: {nodeid}")
        normalized = {
            "nodeid": nodeid,
            "path": path_string,
            "definition": record.get("definition") or _definition(nodeid),
            "dtype_signature": json.dumps(signature, sort_keys=True, separators=(",", ":")),
            "smoke": bool(record.get("smoke", False)),
        }
        if not isinstance(normalized["definition"], str):
            raise SelectionError(f"invalid definition for collected test: {nodeid}")
        if nodeid in selected and selected[nodeid] != normalized:
            raise SelectionError(f"conflicting collection records for test: {nodeid}")
        selected[nodeid] = normalized
    if not selected:
        raise SelectionError(f"collection has no stable single-NPU kernel tests: {path}")
    return selected


def _read_covered_lines(record: dict, source: Path) -> frozenset[Line]:
    files = record.get("covered_lines")
    if not isinstance(files, list):
        raise SelectionError(f"invalid covered_lines in {source}: {record.get('nodeid')}")
    lines = set()
    for file_record in files:
        if not isinstance(file_record, dict) or not isinstance(file_record.get("path"), str):
            raise SelectionError(f"invalid covered source file in {source}: {file_record!r}")
        path = file_record["path"]
        numbers = file_record.get("lines")
        if not path.startswith("csrc/kernels/") or not isinstance(numbers, list):
            raise SelectionError(f"invalid covered source file in {source}: {file_record!r}")
        for number in numbers:
            if not isinstance(number, int) or isinstance(number, bool) or number <= 0:
                raise SelectionError(f"invalid covered line in {source}: {path}:{number}")
            line = (path, number)
            if line in lines:
                raise SelectionError(f"duplicate covered line in one test record: {path}:{number}")
            lines.add(line)
    return frozenset(lines)


def read_test_coverage(path: Path) -> dict[str, dict]:
    merged = {}
    filter_ids = set()
    try:
        stream = path.open(encoding="utf-8")
    except OSError as exc:
        raise SelectionError(f"cannot load per-test coverage {path}: {exc}") from exc
    with stream:
        for line_number, text in enumerate(stream, start=1):
            if not text.strip():
                continue
            try:
                record = json.loads(text)
            except json.JSONDecodeError as exc:
                raise SelectionError(f"invalid JSON in {path}:{line_number}: {exc}") from exc
            if not isinstance(record, dict) or record.get("schema_version") != 1:
                raise SelectionError(f"invalid per-test coverage record in {path}:{line_number}")
            nodeid = record.get("nodeid")
            filter_id = record.get("filter_id")
            if not isinstance(nodeid, str) or not isinstance(filter_id, str):
                raise SelectionError(f"invalid test/filter identity in {path}:{line_number}")
            identity = (nodeid, filter_id)
            if identity in filter_ids:
                raise SelectionError(f"duplicate per-test coverage for {nodeid} filter {filter_id}")
            filter_ids.add(identity)
            if record.get("pytest_rc") != 0:
                raise SelectionError(
                    f"cannot select from a run with failed test {nodeid}; rerun the passing full suite"
                )
            elapsed = record.get("elapsed_seconds")
            if (
                not isinstance(elapsed, (int, float))
                or isinstance(elapsed, bool)
                or not math.isfinite(elapsed)
                or elapsed < 0
            ):
                raise SelectionError(f"invalid elapsed time for per-test coverage: {nodeid}")
            lines = _read_covered_lines(record, path)
            current = merged.setdefault(nodeid, {"lines": set(), "elapsed_seconds": 0.0})
            current["lines"].update(lines)
            current["elapsed_seconds"] = max(current["elapsed_seconds"], float(elapsed))
    if not merged:
        raise SelectionError(f"per-test coverage is empty: {path}")
    return merged


def validate_coverage_run(coverage_path: Path, collection_path: Path, collected_tests: int) -> dict:
    summary_path = coverage_path.parent / "summary.json"
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SelectionError(f"cannot validate coverage run summary {summary_path}: {exc}") from exc
    if not isinstance(summary, dict):
        raise SelectionError(f"coverage run summary must contain a JSON object: {summary_path}")
    problems = []
    if summary.get("collected_tests") != collected_tests or summary.get("completed_tests") != collected_tests:
        problems.append(
            f"completed tests {summary.get('completed_tests')}/{summary.get('collected_tests')} "
            f"do not match collection size {collected_tests}"
        )
    if summary.get("missing_coverage"):
        problems.append(f"{len(summary['missing_coverage'])} test/filter pairs are missing")
    if summary.get("pytest_failed"):
        problems.append("pytest failed")
    if summary.get("run_errors"):
        problems.append(f"runner reported {len(summary['run_errors'])} errors")
    if summary.get("report_rc") != 0:
        problems.append(f"coverage report status is {summary.get('report_rc')}")
    recorded_coverage = summary.get("test_coverage")
    if not isinstance(recorded_coverage, str) or not recorded_coverage:
        problems.append("per-test coverage attribution was not enabled")
    else:
        recorded_path = Path(recorded_coverage)
        if not recorded_path.is_absolute():
            recorded_path = summary_path.parent / recorded_path
        if recorded_path.name != coverage_path.name or (
            recorded_path.exists() and recorded_path.resolve() != coverage_path.resolve()
        ):
            problems.append("recorded fingerprint path does not match the supplied coverage file")
    try:
        with coverage_path.open(encoding="utf-8") as stream:
            coverage_records = sum(1 for line in stream if line.strip())
    except OSError as exc:
        raise SelectionError(f"cannot inspect per-test coverage {coverage_path}: {exc}") from exc
    if summary.get("test_coverage_records") != coverage_records:
        problems.append(
            f"fingerprint count {coverage_records} does not match run summary {summary.get('test_coverage_records')}"
        )
    coverage_sha256 = hashlib.sha256(coverage_path.read_bytes()).hexdigest()
    if summary.get("test_coverage_sha256") != coverage_sha256:
        problems.append("fingerprint hash does not match this run")
    collection_sha256 = hashlib.sha256(collection_path.read_bytes()).hexdigest()
    if summary.get("collection_sha256") != collection_sha256:
        problems.append("collection hash does not match this run")
    if problems:
        raise SelectionError(f"incomplete per-test coverage run: {'; '.join(problems)}")
    return summary


def _coverage_source_provenance(coverage_path: Path) -> dict:
    report_path = coverage_path.parent / "report" / "coverage.json"
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        provenance = report["conversion_git"]
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
        raise SelectionError(f"cannot read coverage source provenance {report_path}: {exc}") from exc
    if not isinstance(provenance, dict) or not isinstance(provenance.get("revision"), str):
        raise SelectionError(f"coverage source provenance has no revision: {report_path}")
    return provenance


def read_target_lines(path: Path) -> tuple[frozenset[Line], int]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SelectionError(f"cannot load coverage target {path}: {exc}") from exc
    if not isinstance(document, dict) or not isinstance(document.get("full_tests"), int):
        raise SelectionError(f"coverage target must contain full_tests and lines: {path}")
    full_tests = document["full_tests"]
    records = document.get("lines")
    if full_tests <= 0 or not isinstance(records, list):
        raise SelectionError(f"coverage target has invalid full_tests or lines: {path}")
    lines = set()
    for record in records:
        if not isinstance(record, dict) or not isinstance(record.get("path"), str):
            raise SelectionError(f"invalid target line in {path}: {record!r}")
        source_path = record["path"]
        line = record.get("line")
        if (
            not source_path.startswith("csrc/kernels/")
            or not isinstance(line, int)
            or isinstance(line, bool)
            or line <= 0
        ):
            raise SelectionError(f"invalid target line in {path}: {record!r}")
        item = (source_path, line)
        if item in lines:
            raise SelectionError(f"duplicate target line in {path}: {source_path}:{line}")
        lines.add(item)
    return frozenset(lines), full_tests


def make_candidates(collection: dict[str, dict], coverage: dict[str, dict] | None) -> dict[str, Candidate]:
    if coverage is not None:
        missing = sorted(collection.keys() - coverage.keys())
        extra = sorted(coverage.keys() - collection.keys())
        if missing or extra:
            details = []
            if missing:
                details.append(f"missing {len(missing)} tests, including {missing[:3]}")
            if extra:
                details.append(f"unexpected {len(extra)} tests, including {extra[:3]}")
            raise SelectionError("collection and per-test coverage differ: " + "; ".join(details))
    candidates = {}
    for nodeid, record in collection.items():
        measured = coverage.get(nodeid, {}) if coverage is not None else {}
        candidates[nodeid] = Candidate(
            nodeid=nodeid,
            path=record["path"],
            definition=record["definition"],
            dtype_signature=record["dtype_signature"],
            smoke=record["smoke"],
            lines=frozenset(measured.get("lines", ())),
            elapsed_seconds=float(measured.get("elapsed_seconds", 0.0)),
        )
    return candidates


def _prune_redundant(selected: set[str], required: set[str], candidates: dict[str, Candidate]) -> set[str]:
    counts = Counter(line for nodeid in selected for line in candidates[nodeid].lines)
    optional = sorted(selected - required, key=lambda nodeid: (-candidates[nodeid].elapsed_seconds, nodeid))
    for nodeid in optional:
        lines = candidates[nodeid].lines
        if all(counts[line] > 1 for line in lines):
            selected.remove(nodeid)
            counts.subtract(lines)
    return selected


def select_candidates(
    candidates: dict[str, Candidate],
    *,
    with_coverage: bool,
    target_lines: frozenset[Line] | None = None,
) -> tuple[set[str], dict]:
    required = {nodeid for nodeid, candidate in candidates.items() if candidate.smoke}
    baselines = set(required)
    function_baselines = set()
    reasons = defaultdict(list)
    for nodeid in required:
        reasons[nodeid].append("smoke-marker")

    groups = defaultdict(list)
    for nodeid, candidate in candidates.items():
        groups[(candidate.definition, candidate.dtype_signature)].append(nodeid)
    for group in groups.values():
        existing = [nodeid for nodeid in group if nodeid in baselines]
        representative = min(
            existing or group,
            key=lambda nodeid: (candidates[nodeid].elapsed_seconds, nodeid),
        )
        baselines.add(representative)
        signature = candidates[representative].dtype_signature
        if signature != "[]":
            required.add(representative)
            reasons[representative].append("dtype-baseline")
        else:
            function_baselines.add(representative)
            reasons[representative].append("function-baseline")

    selected = set(baselines)
    gains = {}
    if with_coverage:
        # Empty fingerprints can be host-only contracts. Keep their representative;
        # device-executing function baselines are only seeds and may be pruned.
        required.update(nodeid for nodeid in function_baselines if not candidates[nodeid].lines)
        universe = (
            target_lines
            if target_lines is not None
            else frozenset().union(*(candidate.lines for candidate in candidates.values()))
        )
        covered = frozenset().union(*(candidates[nodeid].lines for nodeid in selected))
        uncovered = universe - covered
        while uncovered:
            nodeid, gain = min(
                ((nodeid, len(candidates[nodeid].lines & uncovered)) for nodeid in candidates.keys() - selected),
                key=lambda item: (-item[1], candidates[item[0]].elapsed_seconds, item[0]),
            )
            if gain == 0:
                raise SelectionError(f"cannot cover {len(uncovered)} full-suite lines with the remaining tests")
            selected.add(nodeid)
            reasons[nodeid].append("unique-coverage")
            gains[nodeid] = gain
            uncovered -= candidates[nodeid].lines
        selected = _prune_redundant(selected, required, candidates)
    return selected, {"reasons": reasons, "gains": gains}


def _source_revision() -> str | None:
    result = subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def _line_counts(lines: Iterable[Line]) -> dict[str, int]:
    counts = Counter(path for path, _ in lines)
    return dict(sorted(counts.items()))


def build_manifest(
    collection: dict[str, dict],
    coverage: dict[str, dict] | None = None,
    *,
    target_lines: frozenset[Line] | None = None,
    full_suite_tests: int | None = None,
) -> dict:
    candidates = make_candidates(collection, coverage)
    if target_lines is not None:
        candidates = {
            nodeid: replace(candidate, lines=candidate.lines & target_lines) for nodeid, candidate in candidates.items()
        }
    selected, details = select_candidates(candidates, with_coverage=coverage is not None, target_lines=target_lines)
    reasons = details["reasons"]
    gains = details["gains"]
    entries = []
    for nodeid in sorted(selected):
        candidate = candidates[nodeid]
        entry = {
            "nodeid": nodeid,
            "reasons": sorted(set(reasons[nodeid])),
        }
        if coverage is not None:
            entry["covered_line_count"] = len(candidate.lines)
            if nodeid in gains:
                entry["coverage_gain"] = gains[nodeid]
        entries.append(entry)

    equivalent = False
    coverage_report = {
        "status": "baseline-only",
        "full_tests": full_suite_tests if full_suite_tests is not None else len(candidates),
        "selected_tests": len(selected),
    }
    if coverage is not None:
        universe = (
            target_lines
            if target_lines is not None
            else frozenset().union(*(candidate.lines for candidate in candidates.values()))
        )
        retained = frozenset().union(*(candidates[nodeid].lines for nodeid in selected)) & universe
        missing = sorted(universe - retained)
        equivalent = not missing
        coverage_report.update(
            {
                "status": "equivalent" if equivalent else "incomplete",
                "full_covered_lines": len(universe),
                "selected_covered_lines": len(retained),
                "full_covered_lines_by_file": _line_counts(universe),
                "selected_covered_lines_by_file": _line_counts(retained),
                "uncovered_lines": [{"path": path, "line": line} for path, line in missing],
            }
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": KIND,
        "source_revision": _source_revision(),
        "coverage_equivalent": equivalent,
        "coverage": coverage_report,
        "selected": entries,
    }


def collect_tests(python: str) -> dict[str, dict]:
    with tempfile.TemporaryDirectory(prefix="xlite-smoke-collect-") as temporary:
        output = Path(temporary) / "collected.json"
        env = os.environ.copy()
        env["PYTEST_ADDOPTS"] = ""
        env["XLITE_COVERAGE_COLLECT_FILE"] = str(output)
        result = subprocess.run(
            [
                python,
                str(REPO / "tests" / "kernel_coverage.py"),
                "--pytest",
                "--collect-only",
                "--color=no",
                "tests/kernels",
            ],
            cwd=REPO,
            env=env,
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise SelectionError(f"pytest collection failed ({result.returncode}):\n{result.stdout}{result.stderr}")
        return read_collection(output)


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--collection", type=Path, help="collected-tests.json from the coverage run")
    parser.add_argument("--coverage", type=Path, help="test-coverage.jsonl from singleton profiling")
    parser.add_argument("--target-lines", type=Path, help="fixed full-suite positive-line target from group selection")
    parser.add_argument(
        "--baseline-only", action="store_true", help="select dtype/function baselines without coverage data"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO / "tests" / "kernel_smoke_cases.txt",
        help="output node-ID list (default: tests/kernel_smoke_cases.txt)",
    )
    parser.add_argument("--report-output", type=Path, help="optional JSON selection and coverage report")
    parser.add_argument("--force", action="store_true", help="replace the output files")
    parser.add_argument("--python", default=sys.executable, help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.baseline_only == (args.coverage is not None):
        raise SelectionError("choose exactly one of --baseline-only and --coverage")
    coverage_path = args.coverage.resolve() if args.coverage else None
    collection_path = args.collection.resolve() if args.collection else None
    if coverage_path and collection_path is None:
        inferred = coverage_path.parent / "collected-tests.json"
        if not inferred.is_file():
            raise SelectionError(f"--collection is required; inferred collection does not exist: {inferred}")
        collection_path = inferred
    collection = read_collection(collection_path) if collection_path else collect_tests(args.python)
    if coverage_path:
        validate_coverage_run(coverage_path, collection_path, len(collection))
    coverage = read_test_coverage(coverage_path) if coverage_path else None
    target_lines = None
    full_suite_tests = None
    if args.target_lines:
        if coverage is None:
            raise SelectionError("--target-lines requires --coverage")
        target_lines, full_suite_tests = read_target_lines(args.target_lines.resolve())
    document = build_manifest(
        collection,
        coverage,
        target_lines=target_lines,
        full_suite_tests=full_suite_tests,
    )
    if coverage_path:
        provenance = _coverage_source_provenance(coverage_path)
        document["source_revision"] = provenance["revision"]
        document["coverage"]["source_kernels_dirty"] = provenance.get("kernels_dirty")
    if coverage is not None and not document["coverage_equivalent"]:
        missing = len(document["coverage"]["uncovered_lines"])
        raise SelectionError(f"internal selection error: {missing} full-suite lines remain uncovered")
    write_smoke_cases(args.output, (entry["nodeid"] for entry in document["selected"]), force=args.force)
    if args.report_output:
        write_manifest(args.report_output, document, force=args.force)
    report = document["coverage"]
    print(f"Selected {report['selected_tests']} of {report['full_tests']} kernel tests: {args.output.resolve()}")
    if args.report_output:
        print(f"Selection report: {args.report_output.resolve()}")
    if document["coverage_equivalent"]:
        print(
            f"Retained all {report['full_covered_lines']} lines covered by the full suite "
            f"({report['full_covered_lines']} positive-line target)."
        )
    else:
        print("WARNING: baseline-only smoke list; coverage equivalence has not been established.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (SelectionError, SmokeListError, SmokeManifestError, OSError, subprocess.TimeoutExpired) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2) from None
