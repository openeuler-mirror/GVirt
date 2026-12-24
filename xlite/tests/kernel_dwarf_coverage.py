#!/usr/bin/env python3
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
"""Build an all-compiled-kernel line baseline from CANN device DWARF data."""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

SOURCE_PREFIX = "csrc/kernels/"
DIE_RE = re.compile(r"^\s*<\d+><[0-9a-f]+>:.*\((DW_TAG_[^)]+)\)")
ATTR_RE = re.compile(r"^\s*<[0-9a-f]+>\s+(DW_AT_\w+)\s*:.*?\)\s+(0x[0-9a-f]+|\d+)\s*$")
STMT_LIST_RE = re.compile(r"DW_AT_stmt_list.*\(sec_offset\)\s+(0x[0-9a-f]+|\d+)")


class DwarfError(RuntimeError):
    """The device objects cannot provide a trustworthy line baseline."""


@dataclass
class DwarfBaseline:
    lines: dict[str, set[int]]
    objects: list[Path]

    @property
    def file_count(self) -> int:
        return len(self.lines)

    @property
    def line_count(self) -> int:
        return sum(len(lines) for lines in self.lines.values())


def source_relative_path(raw_path: str, source_root: Path) -> str | None:
    """Return an existing in-tree kernel file, ignoring external sources."""
    raw_path = raw_path.strip()
    if not raw_path or raw_path.startswith("??"):
        return None
    source_root = source_root.resolve()
    path = Path(raw_path)
    candidates = [path] if path.is_absolute() else [source_root / path, source_root.parent / path]
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
            relative = resolved.relative_to(source_root)
        except (OSError, ValueError):
            continue
        posix = relative.as_posix()
        if posix.startswith(SOURCE_PREFIX):
            if not resolved.is_file():
                raise DwarfError(f"kernel source is not an existing regular file: {resolved}")
            return posix
    return None


def _merge_lines(target: dict[str, set[int]], source: dict[str, set[int]]) -> None:
    for path, lines in source.items():
        target.setdefault(path, set()).update(lines)


def parse_decoded_lines(text: str, source_root: Path) -> dict[str, set[int]]:
    """Extract positive line-program rows from readelf's decodedline output."""
    result: dict[str, set[int]] = {}
    current = None
    for row in text.splitlines():
        if row.endswith(":") and not row.startswith("CU:"):
            current = row[:-1].strip()
            continue
        parts = row.split()
        if not current or len(parts) < 4 or not parts[1].isdigit():
            continue
        number = int(parts[1])
        if number <= 0:
            continue
        relative = source_relative_path(current, source_root)
        if relative is not None:
            result.setdefault(relative, set()).add(number)
    return result


def _parse_table_entry(line: str) -> tuple[int, int | None, str] | None:
    """Parse both binutils' legacy and typed DWARF table-entry formats."""
    if "): " not in line:
        return None
    prefix, name = line.split("): ", 1)
    first = re.match(r"\s*(\d+)", prefix)
    if not first:
        return None
    index = int(first.group(1))
    typed_directory = re.search(r"\(udata\)\s+(\d+)", prefix)
    if typed_directory:
        directory = int(typed_directory.group(1))
    else:
        remainder = prefix[first.end() :].lstrip()
        second = re.match(r"(\d+)", remainder)
        directory = int(second.group(1)) if second else None
    return index, directory, name.strip()


def parse_line_tables(text: str) -> dict[int, tuple[dict[int, str], dict[int, str]]]:
    """Return (directory, file) tables keyed by DW_AT_stmt_list offset."""
    tables = {}
    offset = None
    mode = None
    directories = files = None
    for line in text.splitlines():
        if line.startswith("  Offset:"):
            offset = int(line.split(":", 1)[1].strip(), 0)
            directories, files = {}, {}
            tables[offset] = (directories, files)
            mode = None
        elif line.startswith(" The Directory Table"):
            mode = "directories"
        elif line.startswith(" The File Name Table"):
            mode = "files"
        elif line.startswith(" Line Number Statements"):
            mode = None
        elif mode:
            entry = _parse_table_entry(line)
            if entry is None:
                continue
            index, directory, name = entry
            if mode == "directories":
                directories[index] = name
            else:
                path = Path(name)
                if not path.is_absolute():
                    path = Path(directories.get(directory, "")) / path
                files[index] = str(path)
    return tables


def parse_declaration_lines(
    text: str,
    tables: dict[int, tuple[dict[int, str], dict[int, str]]],
    source_root: Path,
) -> dict[str, set[int]]:
    """Extract subprogram declarations, including optimized launch wrappers."""
    result: dict[str, set[int]] = {}
    statement_offset = None
    tag = declaration_file = declaration_line = None

    def flush() -> None:
        nonlocal tag, declaration_file, declaration_line
        if (
            tag == "DW_TAG_subprogram"
            and statement_offset in tables
            and declaration_line is not None
            and declaration_line > 0
        ):
            path = tables[statement_offset][1].get(declaration_file)
            if path:
                relative = source_relative_path(path, source_root)
                if relative is not None:
                    result.setdefault(relative, set()).add(declaration_line)
        tag = declaration_file = declaration_line = None

    for line in text.splitlines():
        if line.startswith("  Compilation Unit @"):
            flush()
            statement_offset = None
            continue
        statement = STMT_LIST_RE.search(line)
        if statement:
            statement_offset = int(statement.group(1), 0)
            continue
        die = DIE_RE.match(line)
        if die:
            flush()
            tag = die.group(1)
            continue
        attribute = ATTR_RE.match(line)
        if not attribute:
            continue
        name, value = attribute.groups()
        if name == "DW_AT_decl_file":
            declaration_file = int(value, 0)
        elif name == "DW_AT_decl_line":
            declaration_line = int(value, 0)
    flush()
    return result


def _readelf(readelf: str, dump: str, path: Path) -> str:
    try:
        result = subprocess.run(
            [readelf, "--wide", f"--debug-dump={dump}", str(path)],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError as exc:
        raise DwarfError(f"cannot execute readelf {readelf}: {exc}") from exc
    if result.returncode != 0:
        raise DwarfError(f"readelf {dump} failed for {path}: {result.stderr.strip()}")
    return result.stdout


def load_dwarf_baseline(build_dir: Path, source_root: Path, *, readelf: str = "readelf") -> DwarfBaseline:
    build_dir = build_dir.resolve()
    source_root = source_root.resolve()
    objects = sorted(build_dir.glob("xlite_kernels_*_merge_obj_dir/device*.o"))
    if not objects:
        raise DwarfError(f"no merged CANN device objects found under {build_dir}")
    if shutil.which(readelf) is None:
        raise DwarfError(f"readelf not found: {readelf}")

    lines: dict[str, set[int]] = {}
    for path in objects:
        decoded = _readelf(readelf, "decodedline", path)
        raw = _readelf(readelf, "rawline", path)
        info = _readelf(readelf, "info", path)
        _merge_lines(lines, parse_decoded_lines(decoded, source_root))
        _merge_lines(lines, parse_declaration_lines(info, parse_line_tables(raw), source_root))
    if not lines:
        raise DwarfError(f"no in-tree kernel DWARF mappings found under {build_dir}")
    return DwarfBaseline(lines, objects)
