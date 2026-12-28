#!/usr/bin/env python3
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
"""Pure-host tests for compiled-kernel DWARF line baselines."""

from __future__ import annotations

import runpy
import sys
import tempfile
from pathlib import Path
from unittest import mock

import pytest

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO / "tests"))
DWARF = runpy.run_path(str(REPO / "tests" / "kernel_dwarf_coverage.py"))


def make_kernel_tree(base: Path) -> Path:
    root = base / "xlite"
    kernels = root / "csrc" / "kernels"
    kernels.mkdir(parents=True)
    for name in ("add.h", "add_bfloat16_t.cpp"):
        (kernels / name).write_text("// synthetic kernel\n", encoding="utf-8")
    return root


def test_decoded_lines_keep_only_positive_in_tree_rows() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = make_kernel_tree(Path(tmp))
        text = f"""Contents of the .debug_line section:

CU: /tmp/build/auto_gen_add.cpp:
File name Line number Starting address View Stmt

{root}/csrc/kernels/add.h:
add.h 0 0x90 7
add.h 14 0x58 2 x
add.h 21 0x60 3
add.h - 0x70

/usr/local/Ascend/toolkit.h:
toolkit.h 99 0x80 4 x
"""
        assert DWARF["parse_decoded_lines"](text, root) == {"csrc/kernels/add.h": {14, 21}}


def test_declaration_lines_support_typed_and_legacy_tables() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = make_kernel_tree(Path(tmp))
        raw = f"""  Offset:                      0
 The Directory Table (offset 0x22, lines 1, columns 1):
  0\t(line_strp)\t(offset: 0x1): {root}
 The File Name Table (offset 0x7c, lines 1, columns 2):
  Entry\tDir\tName
  40\t(udata)\t0\t(line_strp)\t(offset: 0x2): csrc/kernels/add_bfloat16_t.cpp
 Line Number Statements:
  Offset:                      0x3e6
 The Directory Table (offset 0x408, lines 1, columns 1):
  0\t(indirect line string, offset: 0x3): {root}
 The File Name Table (offset 0x466, lines 1, columns 2):
  Entry\tDir\tName
  0\t0\t(indirect line string, offset: 0x4): csrc/kernels/add.h
 Line Number Statements:
"""
        tables = DWARF["parse_line_tables"](raw)
        info = """  Compilation Unit @ offset 0:
 <0><c>: Abbrev Number: 1 (DW_TAG_compile_unit)
    <15>   DW_AT_stmt_list   : (sec_offset) 0
 <1><31d5>: Abbrev Number: 82 (DW_TAG_subprogram)
    <31d8>   DW_AT_decl_file   : (data1) 40
    <31d9>   DW_AT_decl_line   : (data1) 6
 <2><31db>: Abbrev Number: 62 (DW_TAG_formal_parameter)
  Compilation Unit @ offset 0x443e:
 <0><443e>: Abbrev Number: 1 (DW_TAG_compile_unit)
    <4453>   DW_AT_stmt_list   : (sec_offset) 0x3e6
 <1><5000>: Abbrev Number: 82 (DW_TAG_subprogram)
    <5001>   DW_AT_decl_file   : (data1) 0
    <5002>   DW_AT_decl_line   : (data1) 14
"""
        assert DWARF["parse_declaration_lines"](info, tables, root) == {
            "csrc/kernels/add.h": {14},
            "csrc/kernels/add_bfloat16_t.cpp": {6},
        }


def test_load_baseline_merges_device_objects() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        root = make_kernel_tree(base)
        build = base / "build"
        object_dir = build / "xlite_kernels_mock_merge_obj_dir"
        object_dir.mkdir(parents=True)
        for name in ("device_aic.o", "device_aiv.o"):
            (object_dir / name).write_bytes(name.encode())
        decoded = f"""{root}/csrc/kernels/add.h:
add.h 14 0x58 2 x
"""
        raw = f"""  Offset:                      0
 The Directory Table (offset 0x22, lines 1, columns 1):
  0\t(line_strp)\t(offset: 0x1): {root}
 The File Name Table (offset 0x7c, lines 1, columns 2):
  0\t(udata)\t0\t(line_strp)\t(offset: 0x2): csrc/kernels/add_bfloat16_t.cpp
 Line Number Statements:
"""
        info = """  Compilation Unit @ offset 0:
    <15>   DW_AT_stmt_list   : (sec_offset) 0
 <1><31d5>: Abbrev Number: 82 (DW_TAG_subprogram)
    <31d8>   DW_AT_decl_file   : (data1) 0
    <31d9>   DW_AT_decl_line   : (data1) 6
"""
        outputs = {"decodedline": decoded, "rawline": raw, "info": info}

        def fake_run(args, **kwargs):
            return mock.Mock(returncode=0, stdout=outputs[args[2].split("=", 1)[1]], stderr="")

        with mock.patch.object(DWARF["subprocess"], "run", side_effect=fake_run):
            baseline = DWARF["load_dwarf_baseline"](build, root)
        assert baseline.lines == {
            "csrc/kernels/add.h": {14},
            "csrc/kernels/add_bfloat16_t.cpp": {6},
        }
        assert baseline.objects == [object_dir / "device_aic.o", object_dir / "device_aiv.o"]
        assert (baseline.file_count, baseline.line_count) == (2, 2)


def test_load_baseline_requires_device_objects() -> None:
    with (
        tempfile.TemporaryDirectory() as tmp,
        pytest.raises(DWARF["DwarfError"], match="no merged CANN device objects"),
    ):
        DWARF["load_dwarf_baseline"](Path(tmp), Path(tmp))
