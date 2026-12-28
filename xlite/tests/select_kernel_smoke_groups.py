#!/usr/bin/env python3
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
"""Reduce profiled work groups before running expensive per-test attribution."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from kernel_smoke_manifest import KIND, SCHEMA_VERSION, SmokeManifestError, write_manifest
from select_kernel_smoke import (
    Line,
    SelectionError,
    _coverage_source_provenance,
    _line_counts,
    _read_covered_lines,
    make_candidates,
    read_collection,
    select_candidates,
)


@dataclass(frozen=True)
class WorkGroup:
    path: str
    nodeids: tuple[str, ...]
    lines: frozenset[Line]
    elapsed_seconds: float


def validate_work_run(work_path: Path, collection_path: Path, collected_tests: int) -> None:
    summary_path = work_path.parent / "summary.json"
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SelectionError(f"cannot validate work coverage summary {summary_path}: {exc}") from exc
    if not isinstance(summary, dict):
        raise SelectionError(f"work coverage summary must contain a JSON object: {summary_path}")
    problems = []
    if summary.get("collected_tests") != collected_tests or summary.get("completed_tests") != collected_tests:
        problems.append("not all collected tests completed")
    if summary.get("missing_coverage"):
        problems.append(f"{len(summary['missing_coverage'])} test/filter pairs are missing")
    if summary.get("pytest_failed"):
        problems.append("pytest failed")
    if summary.get("run_errors"):
        problems.append(f"runner reported {len(summary['run_errors'])} errors")
    if summary.get("report_rc") != 0:
        problems.append(f"coverage report status is {summary.get('report_rc')}")
    recorded = summary.get("work_coverage")
    if not isinstance(recorded, str) or not recorded:
        problems.append("work coverage attribution was not enabled")
    elif Path(recorded).name != work_path.name:
        problems.append("recorded work coverage path does not match")
    try:
        with work_path.open(encoding="utf-8") as stream:
            records = sum(1 for line in stream if line.strip())
    except OSError as exc:
        raise SelectionError(f"cannot inspect work coverage {work_path}: {exc}") from exc
    if summary.get("work_coverage_records") != records:
        problems.append("work coverage record count does not match the summary")
    if summary.get("work_coverage_sha256") != hashlib.sha256(work_path.read_bytes()).hexdigest():
        problems.append("work coverage hash does not match the summary")
    if summary.get("collection_sha256") != hashlib.sha256(collection_path.read_bytes()).hexdigest():
        problems.append("collection hash does not match the summary")
    if problems:
        raise SelectionError(f"incomplete work coverage run: {'; '.join(problems)}")


def read_work_coverage(path: Path, collection: dict[str, dict]) -> dict[tuple[str, tuple[str, ...]], WorkGroup]:
    groups = {}
    attempts = set()
    try:
        stream = path.open(encoding="utf-8")
    except OSError as exc:
        raise SelectionError(f"cannot load work coverage {path}: {exc}") from exc
    with stream:
        for line_number, text in enumerate(stream, start=1):
            if not text.strip():
                continue
            try:
                record = json.loads(text)
            except json.JSONDecodeError as exc:
                raise SelectionError(f"invalid JSON in {path}:{line_number}: {exc}") from exc
            if not isinstance(record, dict) or record.get("schema_version") != 1:
                raise SelectionError(f"invalid work coverage record in {path}:{line_number}")
            work = record.get("work")
            filter_id = record.get("filter_id")
            nodeids = record.get("nodeids")
            source_path = record.get("path")
            if (
                not isinstance(work, str)
                or not isinstance(filter_id, str)
                or not isinstance(source_path, str)
                or not isinstance(nodeids, list)
                or not nodeids
                or any(not isinstance(nodeid, str) for nodeid in nodeids)
                or len(set(nodeids)) != len(nodeids)
            ):
                raise SelectionError(f"invalid work coverage identity in {path}:{line_number}")
            identity = (work, filter_id)
            if identity in attempts:
                raise SelectionError(f"duplicate work coverage for {work} filter {filter_id}")
            attempts.add(identity)
            if record.get("pytest_rc") != 0:
                raise SelectionError(f"cannot select from a run with failed work item {work}")
            if any(nodeid not in collection or collection[nodeid]["path"] != source_path for nodeid in nodeids):
                raise SelectionError(f"work item {work} contains a test outside its collection path")
            elapsed = record.get("elapsed_seconds")
            if not isinstance(elapsed, (int, float)) or isinstance(elapsed, bool) or elapsed < 0:
                raise SelectionError(f"invalid elapsed time for work item {work}")
            key = (source_path, tuple(sorted(nodeids)))
            lines = _read_covered_lines(record, path)
            current = groups.get(key)
            if current is None:
                groups[key] = WorkGroup(source_path, key[1], lines, float(elapsed))
            else:
                groups[key] = WorkGroup(
                    source_path,
                    key[1],
                    current.lines | lines,
                    max(current.elapsed_seconds, float(elapsed)),
                )
    if not groups:
        raise SelectionError(f"work coverage is empty: {path}")

    by_path = defaultdict(list)
    for group in groups.values():
        by_path[group.path].extend(group.nodeids)
    expected_by_path = defaultdict(list)
    for nodeid, record in collection.items():
        expected_by_path[record["path"]].append(nodeid)
    for source_path in set(by_path) | set(expected_by_path):
        actual = by_path[source_path]
        expected = expected_by_path[source_path]
        if len(actual) != len(set(actual)) or set(actual) != set(expected):
            raise SelectionError(f"work groups do not partition collected tests for {source_path}")
    return groups


def select_groups(
    groups: dict[tuple[str, tuple[str, ...]], WorkGroup],
) -> tuple[set[tuple[str, tuple[str, ...]]], frozenset[Line]]:
    universe = frozenset().union(*(group.lines for group in groups.values()))
    uncovered = set(universe)
    selected = set()
    while uncovered:
        key, gain = min(
            ((key, len(group.lines & uncovered)) for key, group in groups.items() if key not in selected),
            key=lambda item: (-item[1], groups[item[0]].elapsed_seconds, item[0]),
        )
        if gain == 0:
            raise SelectionError(f"cannot cover {len(uncovered)} lines with the remaining work groups")
        selected.add(key)
        uncovered -= groups[key].lines

    counts = Counter(line for key in selected for line in groups[key].lines)
    for key in sorted(selected, key=lambda item: (-groups[item].elapsed_seconds, item)):
        lines = groups[key].lines
        if all(counts[line] > 1 for line in lines):
            selected.remove(key)
            counts.subtract(lines)
    retained = frozenset().union(*(groups[key].lines for key in selected))
    if retained != universe:
        raise SelectionError("internal group pruning error: full-suite positive lines were lost")
    return selected, universe


def write_json(path: Path, document, *, force: bool) -> None:
    if path.exists() and not force:
        raise SelectionError(f"output already exists: {path}; pass --force to replace it")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--work-coverage", type=Path, required=True)
    parser.add_argument("--collection", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--nodeids-output", type=Path, required=True)
    parser.add_argument("--target-output", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    work_path = args.work_coverage.resolve()
    collection_path = args.collection.resolve() if args.collection else work_path.parent / "collected-tests.json"
    collection = read_collection(collection_path)
    validate_work_run(work_path, collection_path, len(collection))
    groups = read_work_coverage(work_path, collection)
    selected_groups, universe = select_groups(groups)

    candidates = make_candidates(collection, None)
    baselines, details = select_candidates(candidates, with_coverage=False)
    baseline_reasons = details["reasons"]
    selected_nodeids = set(baselines)
    for key in selected_groups:
        selected_nodeids.update(key[1])
    reasons = defaultdict(set)
    for nodeid, values in baseline_reasons.items():
        reasons[nodeid].update(values)
    for key in selected_groups:
        for nodeid in key[1]:
            reasons[nodeid].add("coverage-group")
    entries = [{"nodeid": nodeid, "reasons": sorted(reasons[nodeid])} for nodeid in sorted(selected_nodeids)]
    provenance = _coverage_source_provenance(work_path)
    document = {
        "schema_version": SCHEMA_VERSION,
        "kind": KIND,
        "source_revision": provenance["revision"],
        "coverage_equivalent": True,
        "coverage": {
            "status": "group-equivalent",
            "full_tests": len(collection),
            "selected_tests": len(selected_nodeids),
            "full_covered_lines": len(universe),
            "selected_covered_lines": len(universe),
            "full_covered_lines_by_file": _line_counts(universe),
            "selected_covered_lines_by_file": _line_counts(universe),
            "uncovered_lines": [],
            "source_kernels_dirty": provenance.get("kernels_dirty"),
            "total_groups": len(groups),
            "selected_groups": len(selected_groups),
        },
        "selected": entries,
    }
    write_manifest(args.output, document, force=args.force)
    write_json(args.nodeids_output, sorted(selected_nodeids), force=args.force)
    write_json(
        args.target_output,
        {
            "schema_version": 1,
            "full_tests": len(collection),
            "lines": [{"path": path, "line": line} for path, line in sorted(universe)],
        },
        force=args.force,
    )
    print(
        f"Selected {len(selected_groups)}/{len(groups)} groups and {len(selected_nodeids)}/{len(collection)} tests; "
        f"retained {len(universe)} positive lines"
    )
    print(f"Group manifest: {args.output.resolve()}")
    print(f"Refinement candidates: {args.nodeids_output.resolve()}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (SelectionError, SmokeManifestError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2) from None
