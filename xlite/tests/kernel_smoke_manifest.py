#!/usr/bin/env python3
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
"""Shared schema validation for the kernel smoke-test manifest."""

from __future__ import annotations

import json
from pathlib import Path

SCHEMA_VERSION = 1
KIND = "xlite-kernel-smoke-selection"


class SmokeManifestError(RuntimeError):
    """The smoke selection cannot be loaded safely."""


def load_manifest(path: Path) -> dict:
    path = path.resolve()
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SmokeManifestError(f"cannot load smoke manifest {path}: {exc}") from exc
    if not isinstance(document, dict):
        raise SmokeManifestError(f"smoke manifest must contain a JSON object: {path}")
    if document.get("schema_version") != SCHEMA_VERSION or document.get("kind") != KIND:
        raise SmokeManifestError(f"unsupported smoke manifest schema: {path}")
    selected = document.get("selected")
    if not isinstance(selected, list):
        raise SmokeManifestError(f"smoke manifest has no selected list: {path}")
    nodeids = set()
    for entry in selected:
        if not isinstance(entry, dict) or not isinstance(entry.get("nodeid"), str) or not entry["nodeid"]:
            raise SmokeManifestError(f"invalid selected test entry in {path}: {entry!r}")
        nodeid = entry["nodeid"]
        if nodeid in nodeids:
            raise SmokeManifestError(f"duplicate selected test in {path}: {nodeid}")
        reasons = entry.get("reasons")
        if not isinstance(reasons, list) or not reasons or any(not isinstance(reason, str) for reason in reasons):
            raise SmokeManifestError(f"selected test has no valid reasons in {path}: {nodeid}")
        nodeids.add(nodeid)
    if not isinstance(document.get("coverage_equivalent"), bool):
        raise SmokeManifestError(f"smoke manifest has no coverage_equivalent boolean: {path}")
    document["path"] = str(path)
    document["nodeids"] = nodeids
    return document


def write_manifest(path: Path, document: dict, *, force: bool = False) -> None:
    path = path.resolve()
    if path.exists() and not force:
        raise SmokeManifestError(f"output already exists: {path}; pass --force to replace it")
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(document, indent=2, sort_keys=True) + "\n"
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        temporary.write_text(serialized, encoding="utf-8")
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()
