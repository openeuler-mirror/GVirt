#!/usr/bin/env python3
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
"""Read and write the human-editable kernel smoke node-ID list."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

HEADER = """# Exact pytest node IDs for the xlite kernel smoke suite.
# Edit this file directly; blank lines and lines beginning with # are ignored.
"""


class SmokeListError(RuntimeError):
    """The smoke list cannot be loaded or written safely."""


def load_smoke_cases(path: Path) -> list[str]:
    path = path.resolve()
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise SmokeListError(f"cannot load smoke list {path}: {exc}") from exc
    nodeids = []
    seen = set()
    for line_number, text in enumerate(lines, start=1):
        nodeid = text.strip()
        if not nodeid or nodeid.startswith("#"):
            continue
        if nodeid in seen:
            raise SmokeListError(f"duplicate smoke test in {path}:{line_number}: {nodeid}")
        seen.add(nodeid)
        nodeids.append(nodeid)
    if not nodeids:
        raise SmokeListError(f"smoke list is empty: {path}")
    return nodeids


def write_smoke_cases(path: Path, nodeids: Iterable[str], *, force: bool = False) -> None:
    path = path.resolve()
    if path.exists() and not force:
        raise SmokeListError(f"output already exists: {path}; pass --force to replace it")
    nodeids = list(nodeids)
    if not nodeids or any(not isinstance(nodeid, str) or not nodeid for nodeid in nodeids):
        raise SmokeListError("smoke selection must contain nonempty node-ID strings")
    if len(set(nodeids)) != len(nodeids):
        raise SmokeListError("smoke selection contains duplicate node IDs")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        temporary.write_text(HEADER + "\n".join(nodeids) + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()
