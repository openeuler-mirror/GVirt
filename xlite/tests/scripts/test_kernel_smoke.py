#!/usr/bin/env python3
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
"""Pure-host tests for reduced kernel-suite selection and execution."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import runpy
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent.parent
TESTS = REPO / "tests"
sys.path.insert(0, str(TESTS))
SELECT = runpy.run_path(str(TESTS / "select_kernel_smoke.py"))
GROUP = runpy.run_path(str(TESTS / "select_kernel_smoke_groups.py"))
MANIFEST = runpy.run_path(str(TESTS / "kernel_smoke_manifest.py"))
SMOKE_SCRIPT = TESTS / "kernel_smoke.py"
FP16 = [["dtype", ["torch.float16"]]]
BF16 = [["dtype", ["torch.bfloat16"]]]


def collected(nodeid: str, *, definition: str, dtype=None, smoke: bool = False) -> dict:
    return {
        "nodeid": nodeid,
        "path": str(REPO / nodeid.split("::", 1)[0]),
        "definition": definition,
        "dtype_signature": dtype or [],
        "smoke": smoke,
        "markers": ["smoke"] if smoke else [],
        "multi_npu": False,
    }


def coverage_record(nodeid: str, lines: set[tuple[str, int]], elapsed: float) -> dict:
    by_file = {}
    for path, line in sorted(lines):
        by_file.setdefault(path, []).append(line)
    return {
        "schema_version": 1,
        "nodeid": nodeid,
        "path": nodeid.split("::", 1)[0],
        "filter_id": "f01",
        "pytest_rc": 0,
        "elapsed_seconds": elapsed,
        "covered_lines": [{"path": path, "lines": numbers} for path, numbers in sorted(by_file.items())],
    }


def load_collection(base: Path, records: list[dict]) -> dict:
    path = base / "collected-tests.json"
    path.write_text(json.dumps(records), encoding="utf-8")
    return SELECT["read_collection"](path)


def test_baseline_selects_one_per_dtype_and_function() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        definition = "tests/kernels/test_demo.py::test_op"
        records = [
            collected(f"{definition}[fp16-a]", definition=definition, dtype=FP16),
            collected(f"{definition}[fp16-b]", definition=definition, dtype=FP16),
            collected(f"{definition}[bf16]", definition=definition, dtype=BF16),
            collected(
                "tests/kernels/test_demo.py::test_contract[a]", definition="tests/kernels/test_demo.py::test_contract"
            ),
            collected(
                "tests/kernels/test_demo.py::test_contract[b]", definition="tests/kernels/test_demo.py::test_contract"
            ),
            collected(
                "tests/kernels/test_demo.py::test_regression[fp16]",
                definition="tests/kernels/test_demo.py::test_regression",
                dtype=FP16,
                smoke=True,
            ),
        ]
        collection = load_collection(Path(tmp), records)
        durations = {
            f"{definition}[fp16-a]": 3.0,
            f"{definition}[fp16-b]": 1.0,
            f"{definition}[bf16]": 2.0,
        }
        coverage = {
            record["nodeid"]: {"lines": set(), "elapsed_seconds": durations.get(record["nodeid"], 0.0)}
            for record in records
        }
        candidates = SELECT["make_candidates"](collection, coverage)
        selected, _ = SELECT["select_candidates"](candidates, with_coverage=False)
        assert f"{definition}[fp16-b]" in selected
        assert f"{definition}[fp16-a]" not in selected
        assert f"{definition}[bf16]" in selected
        assert len({nodeid for nodeid in selected if "::test_contract" in nodeid}) == 1
        assert "tests/kernels/test_demo.py::test_regression[fp16]" in selected
        assert len(selected) == 4


def test_coverage_adds_unique_cases_and_prunes_redundancy() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        definition = "tests/kernels/test_demo.py::test_op"
        names = {
            "first": f"{definition}[first-fp16]",
            "second": f"{definition}[second-fp16]",
            "corner": f"{definition}[corner-fp16]",
            "unique": f"{definition}[unique-fp16]",
            "redundant": f"{definition}[redundant-fp16]",
            "bf16": f"{definition}[bf16]",
        }
        records = [
            collected(
                names[name], definition=definition, dtype=BF16 if name == "bf16" else FP16, smoke=name == "corner"
            )
            for name in names
        ]
        collection = load_collection(Path(tmp), records)
        source = "csrc/kernels/demo.h"
        line_sets = {
            "first": {(source, 1), (source, 2)},
            "second": {(source, 8)},
            "corner": {(source, 4)},
            "unique": {(source, 5)},
            "redundant": {(source, 2)},
            "bf16": {(source, 3)},
        }
        elapsed = {"first": 0.1, "second": 1.0, "corner": 2.0, "unique": 3.0, "redundant": 0.0, "bf16": 1.0}
        coverage = {names[name]: {"lines": line_sets[name], "elapsed_seconds": elapsed[name]} for name in names}
        document = SELECT["build_manifest"](collection, coverage)
        selected = {entry["nodeid"]: entry for entry in document["selected"]}
        assert set(selected) == {names[name] for name in ("first", "second", "corner", "unique", "bf16")}
        assert names["redundant"] not in selected
        assert "unique-coverage" in selected[names["second"]]["reasons"]
        assert "unique-coverage" in selected[names["unique"]]["reasons"]
        assert "smoke-marker" in selected[names["corner"]]["reasons"]
        assert document["coverage_equivalent"]
        assert document["coverage"]["full_covered_lines"] == 6
        assert document["coverage"]["selected_covered_lines"] == 6
        assert document["coverage"]["uncovered_lines"] == []
        assert document["coverage"]["selected_tests"] == 5


def test_device_function_baselines_are_prunable_but_host_contracts_stay() -> None:
    source = "csrc/kernels/demo.h"
    candidate_type = SELECT["Candidate"]
    definitions = {
        "dtype": "tests/kernels/test_demo.py::test_matmul",
        "large": "tests/kernels/test_demo.py::test_matmul_large",
        "host": "tests/kernels/test_demo.py::test_invalid_shape",
        "tail": "tests/kernels/test_demo.py::test_tail",
    }
    lines = {"dtype": {1, 2}, "large": {2}, "host": set(), "tail": {3}}
    candidates = {
        name: candidate_type(
            nodeid=f"tests/kernels/test_demo.py::{name}",
            path="tests/kernels/test_demo.py",
            definition=definitions[name],
            dtype_signature='[["dtype",["torch.float16"]]]' if name == "dtype" else "[]",
            smoke=False,
            lines=frozenset((source, line) for line in lines[name]),
            elapsed_seconds=0.0,
        )
        for name in definitions
    }
    selected, _ = SELECT["select_candidates"](candidates, with_coverage=True)
    assert selected == {"dtype", "host", "tail"}
    assert "large" not in selected

    baseline, _ = SELECT["select_candidates"](candidates, with_coverage=False)
    assert baseline == set(candidates)


def test_group_selection_prunes_redundant_groups() -> None:
    source = "csrc/kernels/demo.h"
    group_type = GROUP["WorkGroup"]
    groups = {
        ("a", ("a", "b")): group_type("a", ("a", "b"), frozenset((source, line) for line in (1, 2, 3)), 1.0),
        ("a", ("c", "d")): group_type("a", ("c", "d"), frozenset((source, line) for line in (2, 3, 4)), 1.0),
        ("a", ("e", "f")): group_type("a", ("e", "f"), frozenset((source, line) for line in (4, 5)), 1.0),
    }
    selected, universe = GROUP["select_groups"](groups)
    assert selected == {("a", ("a", "b")), ("a", ("e", "f"))}
    assert len(universe) == 5


def test_work_coverage_merges_filters_and_validates_partition() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        definition = "tests/kernels/test_demo.py::test_op"
        records = [collected(f"{definition}[{name}]", definition=definition) for name in "abcd"]
        collection = load_collection(base, records)
        source = "csrc/kernels/demo.h"
        work_records = [
            {
                "schema_version": 1,
                "work": "task1",
                "path": "tests/kernels/test_demo.py",
                "filter_id": "f01",
                "nodeids": [records[0]["nodeid"], records[1]["nodeid"]],
                "pytest_rc": 0,
                "elapsed_seconds": 1.0,
                "covered_lines": [{"path": source, "lines": [1]}],
            },
            {
                "schema_version": 1,
                "work": "task2",
                "path": "tests/kernels/test_demo.py",
                "filter_id": "f02",
                "nodeids": [records[0]["nodeid"], records[1]["nodeid"]],
                "pytest_rc": 0,
                "elapsed_seconds": 2.0,
                "covered_lines": [{"path": source, "lines": [2]}],
            },
            {
                "schema_version": 1,
                "work": "task3",
                "path": "tests/kernels/test_demo.py",
                "filter_id": "f01",
                "nodeids": [records[2]["nodeid"], records[3]["nodeid"]],
                "pytest_rc": 0,
                "elapsed_seconds": 1.0,
                "covered_lines": [{"path": source, "lines": [3]}],
            },
        ]
        path = base / "work.jsonl"
        path.write_text("\n".join(json.dumps(record) for record in work_records) + "\n", encoding="utf-8")
        groups = GROUP["read_work_coverage"](path, collection)
        assert len(groups) == 2
        first = groups[("tests/kernels/test_demo.py", tuple(sorted((records[0]["nodeid"], records[1]["nodeid"]))))]
        assert first.lines == frozenset(((source, 1), (source, 2)))
        assert first.elapsed_seconds == 2.0

        work_records.pop()
        path.write_text("\n".join(json.dumps(record) for record in work_records) + "\n", encoding="utf-8")
        with pytest.raises(GROUP["SelectionError"], match="partition"):
            GROUP["read_work_coverage"](path, collection)


def test_external_target_controls_coverage_and_original_test_count() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        definition = "tests/kernels/test_demo.py::test_op"
        records = [collected(f"{definition}[{name}]", definition=definition, dtype=FP16) for name in "ab"]
        collection = load_collection(base, records)
        source = "csrc/kernels/demo.h"
        coverage = {
            records[0]["nodeid"]: {"lines": {(source, 1)}, "elapsed_seconds": 0.0},
            records[1]["nodeid"]: {"lines": {(source, 2)}, "elapsed_seconds": 0.0},
        }
        target_path = base / "target.json"
        target_path.write_text(
            json.dumps({"schema_version": 1, "full_tests": 100, "lines": [{"path": source, "line": 1}]}),
            encoding="utf-8",
        )
        target, full_tests = SELECT["read_target_lines"](target_path)
        document = SELECT["build_manifest"](collection, coverage, target_lines=target, full_suite_tests=full_tests)
        assert document["coverage_equivalent"]
        assert document["coverage"]["full_tests"] == 100
        assert document["coverage"]["selected_tests"] == 1
        assert document["selected"][0]["nodeid"] == records[0]["nodeid"]

        target_path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "full_tests": 100,
                    "lines": [{"path": source, "line": 1}, {"path": source, "line": 3}],
                }
            ),
            encoding="utf-8",
        )
        target, full_tests = SELECT["read_target_lines"](target_path)
        with pytest.raises(SELECT["SelectionError"], match="cannot cover 1 full-suite lines"):
            SELECT["build_manifest"](collection, coverage, target_lines=target, full_suite_tests=full_tests)


def test_reverse_deletion_removes_newly_redundant_early_choice() -> None:
    source = "csrc/kernels/demo.h"
    candidate_type = SELECT["Candidate"]
    sets = {
        "a": {1, 2, 3, 4},
        "b": {1, 2, 5},
        "c": {3, 6},
        "d": {4, 7},
    }
    candidates = {
        name: candidate_type(
            nodeid=name,
            path="tests/kernels/test_demo.py",
            definition="tests/kernels/test_demo.py::test_op",
            dtype_signature="[]",
            smoke=False,
            lines=frozenset((source, line) for line in lines),
            elapsed_seconds=0.0,
        )
        for name, lines in sets.items()
    }
    selected = SELECT["_prune_redundant"](set(candidates), set(), candidates)
    assert selected == {"b", "c", "d"}


def test_test_coverage_merges_filters_and_rejects_failures() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "test-coverage.jsonl"
        nodeid = "tests/kernels/test_demo.py::test_op"
        first = coverage_record(nodeid, {("csrc/kernels/demo.h", 1)}, 1.0)
        second = coverage_record(nodeid, {("csrc/kernels/demo.h", 2)}, 2.0)
        second["filter_id"] = "f02"
        path.write_text("\n".join(json.dumps(record) for record in (first, second)) + "\n", encoding="utf-8")
        merged = SELECT["read_test_coverage"](path)
        assert merged[nodeid]["lines"] == {("csrc/kernels/demo.h", 1), ("csrc/kernels/demo.h", 2)}
        assert merged[nodeid]["elapsed_seconds"] == 2.0

        second["pytest_rc"] = 1
        path.write_text(json.dumps(second) + "\n", encoding="utf-8")
        with pytest.raises(SELECT["SelectionError"], match="failed test"):
            SELECT["read_test_coverage"](path)


def test_run_validation_requires_complete_filters_and_matching_collection() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        coverage_path = base / "test-coverage.jsonl"
        coverage_path.write_text("{}\n", encoding="utf-8")
        collection_path = base / "collected-tests.json"
        collection_path.write_text("[]", encoding="utf-8")
        summary = {
            "collected_tests": 1,
            "completed_tests": 1,
            "missing_coverage": [],
            "pytest_failed": False,
            "run_errors": [],
            "report_rc": 0,
            "test_coverage": str(coverage_path),
            "test_coverage_records": 1,
            "test_coverage_sha256": hashlib.sha256(coverage_path.read_bytes()).hexdigest(),
            "collection_sha256": hashlib.sha256(collection_path.read_bytes()).hexdigest(),
        }
        (base / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        assert SELECT["validate_coverage_run"](coverage_path, collection_path, 1)["completed_tests"] == 1

        summary["missing_coverage"] = [{"nodeid": "test", "filter_id": "f02"}]
        (base / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        with pytest.raises(SELECT["SelectionError"], match="test/filter pairs are missing"):
            SELECT["validate_coverage_run"](coverage_path, collection_path, 1)

        summary["missing_coverage"] = []
        (base / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        coverage_path.write_text("[]\n", encoding="utf-8")
        with pytest.raises(SELECT["SelectionError"], match="fingerprint hash does not match"):
            SELECT["validate_coverage_run"](coverage_path, collection_path, 1)


def test_collection_and_coverage_must_match() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        definition = "tests/kernels/test_demo.py::test_op"
        records = [
            collected(f"{definition}[a]", definition=definition),
            collected(f"{definition}[b]", definition=definition),
        ]
        collection = load_collection(base, records)
        with pytest.raises(SELECT["SelectionError"], match="missing 1 tests"):
            SELECT["make_candidates"](collection, {f"{definition}[a]": {"lines": set(), "elapsed_seconds": 0.0}})


def test_selector_cli_generates_verified_manifest_from_complete_run() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        definition = "tests/kernels/test_demo.py::test_op"
        names = [f"{definition}[a]", f"{definition}[b]"]
        records = [collected(nodeid, definition=definition) for nodeid in names]
        collection_path = base / "collected-tests.json"
        collection_path.write_text(json.dumps(records), encoding="utf-8")
        coverage_path = base / "test-coverage.jsonl"
        coverage_path.write_text(
            "\n".join(
                json.dumps(coverage_record(nodeid, {("csrc/kernels/demo.h", index)}, 1.0))
                for index, nodeid in enumerate(names, start=1)
            )
            + "\n",
            encoding="utf-8",
        )
        summary = {
            "collected_tests": 2,
            "completed_tests": 2,
            "missing_coverage": [],
            "pytest_failed": False,
            "run_errors": [],
            "report_rc": 0,
            "test_coverage": str(coverage_path),
            "test_coverage_records": 2,
            "test_coverage_sha256": hashlib.sha256(coverage_path.read_bytes()).hexdigest(),
            "collection_sha256": hashlib.sha256(collection_path.read_bytes()).hexdigest(),
        }
        (base / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        report = base / "report" / "coverage.json"
        report.parent.mkdir()
        report.write_text(
            json.dumps({"conversion_git": {"revision": "deadbeef", "kernels_dirty": False}}),
            encoding="utf-8",
        )
        output = base / "smoke.json"
        result = subprocess.run(
            [
                sys.executable,
                str(TESTS / "select_kernel_smoke.py"),
                "--coverage",
                str(coverage_path),
                "--collection",
                str(collection_path),
                "--output",
                str(output),
            ],
            cwd=REPO,
            check=False,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        document = MANIFEST["load_manifest"](output)
        assert document["coverage_equivalent"]
        assert document["source_revision"] == "deadbeef"
        assert document["coverage"]["source_kernels_dirty"] is False
        assert document["coverage"]["full_covered_lines"] == 2
        assert document["coverage"]["selected_covered_lines"] == 2
        assert len(document["selected"]) == 2


@pytest.mark.parametrize("workers", [0, 2])
def test_smoke_runner_selects_manifest_and_new_marked_cases(workers: int) -> None:
    if workers and importlib.util.find_spec("xdist") is None:
        pytest.skip("pytest-xdist is not installed")
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        test_file = base / "test_cases.py"
        test_file.write_text(
            "import pytest\n"
            "@pytest.mark.parametrize('value', [1, 2])\n"
            "def test_param(value):\n"
            "    pass\n"
            "@pytest.mark.smoke\n"
            "def test_new_corner():\n"
            "    pass\n"
            "def test_other():\n"
            "    pass\n",
            encoding="utf-8",
        )
        selected = "test_cases.py::test_param[1]"
        manifest_path = base / "smoke.json"
        MANIFEST["write_manifest"](
            manifest_path,
            {
                "schema_version": 1,
                "kind": "xlite-kernel-smoke-selection",
                "coverage_equivalent": False,
                "selected": [{"nodeid": selected, "reasons": ["dtype-baseline"]}],
            },
        )
        env = os.environ.copy()
        env["PYTEST_ADDOPTS"] = ""
        env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
        command = [
            sys.executable,
            str(SMOKE_SCRIPT),
            "--manifest",
            str(manifest_path),
            "--test-path",
            test_file.name,
            *(["-p", "xdist.plugin", "-n", str(workers)] if workers else []),
            "--collect-only",
            "--strict-markers",
            "-q",
        ]
        result = subprocess.run(command, cwd=base, env=env, check=False, capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr
        assert selected in result.stdout
        assert "test_cases.py::test_new_corner" in result.stdout
        assert "test_cases.py::test_param[2]" not in result.stdout
        assert "test_cases.py::test_other" not in result.stdout

        document = json.loads(manifest_path.read_text(encoding="utf-8"))
        document["selected"].append({"nodeid": "test_cases.py::test_missing", "reasons": ["unique-coverage"]})
        manifest_path.write_text(json.dumps(document), encoding="utf-8")
        result = subprocess.run(command, cwd=base, env=env, check=False, capture_output=True, text=True)
        assert result.returncode != 0
        assert "smoke manifest is stale" in result.stdout + result.stderr
        assert "test_cases.py::test_missing" in result.stdout + result.stderr


def test_checked_in_default_manifest_is_valid() -> None:
    document = MANIFEST["load_manifest"](TESTS / "kernel_smoke_cases.json")
    assert document["selected"]
    assert document["coverage"]["selected_tests"] == len(document["selected"])
    assert document["coverage"]["full_tests"] >= len(document["selected"])
    assert all(entry["nodeid"].startswith("tests/kernels/test_") for entry in document["selected"])


def test_manifest_rejects_duplicate_nodeids() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "smoke.json"
        path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "kind": "xlite-kernel-smoke-selection",
                    "coverage_equivalent": True,
                    "selected": [
                        {"nodeid": "tests/kernels/test_a.py::test_a", "reasons": ["dtype-baseline"]},
                        {"nodeid": "tests/kernels/test_a.py::test_a", "reasons": ["unique-coverage"]},
                    ],
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(MANIFEST["SmokeManifestError"], match="duplicate selected test"):
            MANIFEST["load_manifest"](path)
