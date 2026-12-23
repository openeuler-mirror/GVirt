#!/usr/bin/env python3
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
"""Run the checked-in kernel smoke manifest, plus explicitly marked corner cases."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pytest
from kernel_smoke_manifest import SmokeManifestError, load_manifest

REPO = Path(__file__).resolve().parent.parent
MANIFEST_ENV = "XLITE_SMOKE_MANIFEST"


class SmokeSelector:
    def __init__(self, manifest_path: Path) -> None:
        self.manifest = load_manifest(manifest_path)
        self.selected_nodeids: set[str] = set()

    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(self, config, items) -> None:
        collected = {item.nodeid: item for item in items}
        missing = sorted(self.manifest["nodeids"] - collected.keys())
        if missing:
            preview = "\n  ".join(missing[:10])
            remainder = f"\n  ... and {len(missing) - 10} more" if len(missing) > 10 else ""
            raise pytest.UsageError(
                f"smoke manifest is stale or does not match this collection; missing {len(missing)} tests:\n"
                f"  {preview}{remainder}\nRegenerate it with tests/select_kernel_smoke.py."
            )
        selected = set(self.manifest["nodeids"])
        selected.update(item.nodeid for item in items if item.get_closest_marker("smoke") is not None)
        retained = [item for item in items if item.nodeid in selected]
        if not retained:
            raise pytest.UsageError("the smoke manifest and smoke markers selected no tests")
        deselected = [item for item in items if item.nodeid not in selected]
        if deselected:
            config.hook.pytest_deselected(items=deselected)
        items[:] = retained
        self.selected_nodeids = selected

    def pytest_report_header(self, config) -> str:
        status = self.manifest.get("coverage", {}).get("status", "unknown")
        equivalence = "verified" if self.manifest["coverage_equivalent"] else f"NOT VERIFIED ({status})"
        return f"xlite kernel smoke manifest: {self.manifest['path']}; coverage equivalence: {equivalence}"


def pytest_configure(config) -> None:
    config.addinivalue_line("markers", "smoke: required semantic case in the reduced kernel-test job")
    manifest = os.environ.get(MANIFEST_ENV)
    if manifest:
        config.pluginmanager.register(SmokeSelector(Path(manifest)), "xlite-smoke-selector")


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        allow_abbrev=False,
        epilog="All other arguments are forwarded to pytest, for example -n auto or --collect-only.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=REPO / "tests" / "kernel_smoke_cases.json",
        help="selection manifest (default: tests/kernel_smoke_cases.json)",
    )
    parser.add_argument(
        "--test-path",
        dest="test_paths",
        action="append",
        help=argparse.SUPPRESS,
    )
    args, args.pytest_args = parser.parse_known_args(argv)
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    manifest = load_manifest(args.manifest)
    paths = args.test_paths or ["tests/kernels"]
    previous = os.environ.get(MANIFEST_ENV)
    os.environ[MANIFEST_ENV] = manifest["path"]
    try:
        return pytest.main(["-p", "kernel_smoke", *paths, *args.pytest_args])
    finally:
        if previous is None:
            os.environ.pop(MANIFEST_ENV, None)
        else:
            os.environ[MANIFEST_ENV] = previous


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SmokeManifestError as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2) from None
