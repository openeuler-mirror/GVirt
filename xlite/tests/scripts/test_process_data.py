#!/usr/bin/env python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
# ===============================================================================
"""Host-only regression test for tests/e2e/process_data.py.

The comparison report must only combine concurrency logs that exist in all
three result folders. A log present in one folder but missing from another must
not crash report generation (the old union-of-files path formatted the 'N/A'
fallback with `.2f`).
"""

import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
SCRIPT = REPO / "tests" / "e2e" / "process_data.py"

LOG = """Mean TTFT (ms): 10.00
P99 TTFT (ms): 20.00
Mean TPOT (ms): 30.00
P99 TPOT (ms): 40.00
Request throughput (req/s): 5.00
Output token throughput (tok/s): 100.00
"""


def write_log(folder: Path, name: str, text: str = LOG) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(text, encoding="utf-8")


def run_compare(base, folders, report_name="report.log"):
    report = base / report_name
    return subprocess.run(
        [sys.executable, str(SCRIPT), *(str(folder) for folder in folders), "-o", str(report)],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        a, b, c = base / "aclgraph", base / "full", base / "decode"
        for folder in (a, b, c):
            write_log(folder, "concurrency1.log")
        # Only one folder has this extra log: it must be ignored, not crash.
        write_log(c, "concurrency2.log")

        result = run_compare(base, [a, b, c], "common.log")
        assert result.returncode == 0, result.stderr
        report = (base / "common.log").read_text(encoding="utf-8")
        assert report.count("| baseline-aclgraph |") == 1, report
        assert "| 10.00 | 20.00 | 30.00 | 40.00 |" in report, report

        # A measured zero counts as data, while a log without metrics still does not.
        for folder in (a, b, c):
            write_log(folder, "concurrency3.log")
            write_log(folder, "concurrency4.log")
        write_log(b, "concurrency3.log", "Request throughput (req/s): 0.00\n")
        write_log(b, "concurrency4.log", "No results\n")
        result = run_compare(base, [a, b, c], "zero.log")
        assert result.returncode == 0, result.stderr
        report = (base / "zero.log").read_text(encoding="utf-8")
        assert "| 3 | xlite-full | N/A | N/A | N/A | N/A | 0.00 | N/A |" in report, report
        assert "| 3 | diff1 | N/A | N/A | N/A | N/A | -100.00% | N/A |" in report, report
        assert "| 4 | baseline-aclgraph |" not in report, report

        # Three folders with no shared log produce the clear "no common logs"
        # message instead of a formatting traceback.
        only_a, only_b, only_c = base / "a2", base / "b2", base / "c2"
        write_log(only_a, "concurrency1.log")
        write_log(only_b, "concurrency3.log")
        write_log(only_c, "concurrency4.log")
        result = run_compare(base, [only_a, only_b, only_c], "none.log")
        assert result.returncode == 0, result.stderr
        assert "未找到三个文件夹共有的log文件" in result.stdout, result.stdout
        assert not (base / "none.log").exists()

        # Same log filename exists in all three folders, but one side can miss a
        # single metric line. Missing values must render as N/A, not crash on None
        # formatting.
        partial_base = LOG.replace("P99 TPOT (ms): 40.00\n", "")
        partial_full = LOG.replace("Request throughput (req/s): 5.00\n", "")
        partial_decode = LOG.replace("P99 TTFT (ms): 20.00\n", "")
        pa, pb, pc = base / "partial-a", base / "partial-b", base / "partial-c"
        write_log(pa, "concurrency5.log", partial_base)
        write_log(pb, "concurrency5.log", partial_full)
        write_log(pc, "concurrency5.log", partial_decode)
        result = run_compare(base, [pa, pb, pc], "partial.log")
        assert result.returncode == 0, result.stderr
        report = (base / "partial.log").read_text(encoding="utf-8")
        assert "| 5 | baseline-aclgraph | 10.00 | 20.00 | 30.00 | N/A | 5.00 | 100.00 |" in report, report
        assert "| 5 | xlite-full | 10.00 | 20.00 | 30.00 | 40.00 | N/A | 100.00 |" in report, report
        assert "| 5 | xlite-decode-only | 10.00 | N/A | 30.00 | 40.00 | 5.00 | 100.00 |" in report, report

    print("PASS: process_data.py compares common logs and renders missing metric lines as N/A")


if __name__ == "__main__":
    main()
