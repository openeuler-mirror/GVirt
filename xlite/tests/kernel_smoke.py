#!/usr/bin/env python3
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
"""Run the exact pytest node IDs listed in tests/kernel_smoke_cases.txt."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pytest
from kernel_smoke_list import SmokeListError, load_smoke_cases

REPO = Path(__file__).resolve().parent.parent


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        allow_abbrev=False,
        epilog="All other arguments are forwarded to pytest, for example -n auto or --collect-only.",
    )
    parser.add_argument(
        "--cases",
        type=Path,
        default=REPO / "tests" / "kernel_smoke_cases.txt",
        help="node-ID list (default: tests/kernel_smoke_cases.txt)",
    )
    args, args.pytest_args = parser.parse_known_args(argv)
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    nodeids = load_smoke_cases(args.cases)
    return pytest.main([*nodeids, *args.pytest_args])


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SmokeListError as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2) from None
