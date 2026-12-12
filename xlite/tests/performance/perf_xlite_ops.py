#!/usr/bin/env python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even warranties of any kind.
# ===============================================================================
"""xlite single-op profiling tool: instruments existing test scripts to time xlite op calls
without touching the tests.

Usage (the env must import xlite._C; note running from the xlite repo root imports the
source-tree package — run from another directory unless the source tree is built):
    python tests/performance/prof_xlite_ops.py tests/kernels/test_dequant.py

Designed around tests/kernels single-op tests; any python test script works. Two metrics:
  1) wall-clock per call: patches every xlite._C exported op, times each python call
     (pybind + host dispatch + launch + kernel + the op's internal Synchronize), and
     records the input shapes. DEVICE_TIME=True inflates wall with profiler overhead
     (~100us/call measured); run DEVICE_TIME=False separately for clean wall numbers.
  2) device kernel time: torch_npu.profiler collection with a
     record_function("xlite::<op>") wrapper per call, attributed per call from the
     chrome trace (torch.profiler CUDA activity is unavailable in the CPU torch build;
     torch_npu.profiler is required). Device numbers are unaffected by collection
     overhead. Attribution is three steps (see attribute_device): nearest-window vote ->
     kernel/op name shared-prefix check -> same-name kernels paired by time order to call
     order; ts containment is not used because trace kernel ts is suspected to sit
     systematically ~30us late (profiler-side, not device) — tight-window containment
     attribution would fail.

Output: one per-op summary table (wall/device med/min/max + launch+sync) and a CSV
     OUT_DIR/xlite_ops_<ts>.csv with per-call detail rows (pandas-ready); trailing
     # comment lines carry per-op summaries (pd.read_csv(comment='#') reads the detail
     rows only); the CSV is always kept. KEEP_PROF_DIR=False (default) cleans the CANN
     profiling dump dir export_only_prof_dir/ at exit; True keeps it for triage.

Limits: single-process/single-thread assumption (calls and marker windows pair by time
     order); device attribution assumes single-stream in-order execution (same-name
     kernel event order == call order) and xlite kernel names derived from op names —
     exceptions go in KERNEL_OP_OVERRIDES in the config section. Attribution failures
     warn and leave wall unaffected.

All experiment knobs live in the config section; the CLI takes only the target script.
"""

import argparse
import bisect
import contextlib
import csv
import functools
import inspect
import json
import os
import runpy
import shutil
import statistics
import sys
import tempfile
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime

import torch
import torch_npu

import xlite._C as _C

try:
    from torch.profiler import record_function
    from torch_npu.profiler import ProfilerActivity as NpuActivity
    from torch_npu.profiler import profile as npu_profile

    PROFILER_OK = True
except ImportError:
    PROFILER_OK = False

# ============================== config region: all experiment knobs live here ==============================

DEVICE_TIME = True  # collect device kernel time (torch_npu.profiler, ~+3s parse overhead)
EXCLUDE_FIRST_CALL = False  # the first call per op includes lazy init (module
# load, descriptor setup); True drops it from summaries (per-call CSV keeps it)
EXCLUDE_OPS = set()  # op names to skip patching/timing (e.g. to focus on a subset)
OUT_DIR = "xlite_prof_results"  # CSV output dir (always kept)
KEEP_PROF_DIR = False  # remove the CANN profiling scratch dir export_only_prof_dir/
# at exit (raw profiler data, accumulates across runs); True keeps it for debugging
MAX_ARG_REPR = 96  # per-call CSV arg-repr truncation (64 would cut the trailing
# bytes/iters/block_num scalars of bench_mte, which --analyze [8] parses)

# ---- device attribution parameters (see attribute_device) ----
# torch_npu chrome traces show kernel ts sitting systematically ~30us late (suspected
# profiler-side rather than device execution), so strict window containment fails; hence
# nearest window (ATTR_GAP_US tolerance) -> name majority vote + prefix check -> time pairing.
ATTR_GAP_US = 200  # a kernel ts may lag the window end by up to this many us and still belong
ATTR_VOTE_MIN = 0.8  # name->op majority-vote acceptance threshold
ATTR_PREFIX_MIN = 5  # minimum shared kernel/op-name prefix (anti-cross-talk, e.g. aclnn* -> op)
KERNEL_OP_OVERRIDES = (
    {  # manual kernel-name -> op-name map (wins over auto discovery); keys are full names or prefixes
        # bench_timed kernel names derive per variant (scalar_add_aiv_timed, ...)
        # and share no prefix with the op name, so auto step 2 rejects them; map them back
        f"scalar_{op}_{ct}_timed": "bench_timed"
        for op in ("add", "xor", "mul", "div", "fadd", "add_unroll4")
        for ct in ("aiv", "aic")
    }
    | {
        # bench_scalar likewise: untimed variant names map back to the single entry point
        f"scalar_{op}_{ct}": "bench_scalar"
        for op in ("add", "xor", "mul", "div", "fadd", "add_unroll4")
        for ct in ("aiv", "aic")
    }
    | {
        # bench_empty likewise
        f"empty_{ct}": "bench_empty"
        for ct in ("aiv", "aic", "mix")
    }
    | {
        # bench_mte likewise: mte_read_aiv-style derived names map back
        f"mte_{op}_aiv": "bench_mte"
        for op in ("read", "write", "copy", "chase")
    }
    | {
        # bench_vec likewise: vec_add_f32_aiv-style derived names map back
        f"vec_{op}_aiv": "bench_vec"
        for op in ("add_f32", "mul_f32", "add_i32", "add_f16", "sqrt_f32", "exp_f32")
    }
    | {
        # mla_v2(dense=True) internally launches gather_sparse_kv_cache + mla_v2;
        # the gather kernel shares no prefix with mla_v2, so auto attribution drops
        # it and device_us misses the gather cost — map it to mla_v2 (einsum appears
        # in both arms and cancels); guarded on mla_v2 having a window (Step 2).
        "gather_sparse_kv_cache": "mla_v2",
        "flash_mla_v2": "mla_v2",
        # the fused gather_mla_v2 kernel likewise maps to the gather_mla_v2 op so
        # its device_us covers the full fused device time (serial mla_v2 already
        # includes its gather).
        "gather_mla_v2": "gather_mla_v2",
    }
)

# Anti-cross-talk: device events with clearly non-xlite names (trailing torch
# kernels after a window land in the just-ended window) don't vote, only count
NON_XLITE_KERNEL_PATTERNS = ("aten::", "Memcpy", "Memset", "Distribution", "TransData", "aclnn")

# torch_npu profiler drops raw CANN data into export_only_prof_dir/ under cwd
# and never cleans it (accumulates across runs); removed by default.
_PROF_SCRATCH_ROOT = "export_only_prof_dir"

# =========================================================================================


@dataclass
class Call:
    seq: int
    op: str
    wall_us: float
    args: str
    error: str = ""
    device_us: float = 0.0
    kernels: list = field(default_factory=list)  # [(kernel name, dur_us)]


CALLS: list[Call] = []


def fmt_us(us):
    if us != us:  # NaN
        return "-"
    return f"{us:.1f}us" if us < 10000 else f"{us / 1000:.2f}ms"


def describe_args(args, kwargs):
    """入参摘要: tensor 记 shape×dtype, 标量/字符串记值, 其余记类型名."""
    parts = []
    for a in args:
        if isinstance(a, torch.Tensor):
            shape = "x".join(str(d) for d in a.shape)
            parts.append(f"{shape}:{str(a.dtype).removeprefix('torch.')}")
        elif isinstance(a, str):
            parts.append(repr(a))  # e.g. bench_timed's variant; analysis groups by name
        elif isinstance(a, (bool, int, float)):
            parts.append(str(a))
        else:
            parts.append(type(a).__name__)
    for k, v in kwargs.items():
        if isinstance(v, str):
            parts.append(f"{k}={v!r}")
        elif isinstance(v, (bool, int, float)):
            parts.append(f"{k}={v}")
        else:
            parts.append(f"{k}={type(v).__name__}")
    return ", ".join(parts)[:MAX_ARG_REPR]


def make_wrapper(orig, name):
    @functools.wraps(orig)
    def wrapper(*args, **kwargs):
        t0 = time.perf_counter_ns()
        err = ""
        try:
            if DEVICE_TIME:
                # The annotation window covers the whole orig call; the op's built-in
                # Synchronize keeps its kernels inside the window for device attribution.
                with record_function(f"xlite::{name}"):
                    return orig(*args, **kwargs)
            return orig(*args, **kwargs)
        except Exception as e:
            err = type(e).__name__
            raise
        finally:
            wall = (time.perf_counter_ns() - t0) / 1e3
            CALLS.append(Call(len(CALLS) + 1, name, wall, describe_args(args, kwargs), err))

    return wrapper


def patch_xlite_ops():
    """patch xlite._C 全部导出算子(在 runpy 执行测试前完成, 测试内的
    `from xlite._C import x` 与 `xlite._C.x(...)` 两种调用方式均被覆盖)."""
    patched = []
    for name in dir(_C):
        if name.startswith("_") or name in EXCLUDE_OPS:
            continue
        obj = getattr(_C, name)
        if not callable(obj) or inspect.isclass(obj):
            continue
        setattr(_C, name, make_wrapper(obj, name))
        patched.append(name)
    return patched


def parse_trace(path):
    """chrome trace → (标注窗口, device 事件).

    标注窗口: record_function 产生 cat=cpu_op 的 "xlite::<op>" 事件;
    device 事件: args 带 "Task Type" 的 kernel/memcpy 事件(cat 为 "?").
    """
    with open(path) as f:
        raw = json.load(f)
    events = raw.get("traceEvents", raw) if isinstance(raw, dict) else raw
    anns, devs = [], []
    for e in events:
        if e.get("ph") != "X":
            continue
        name = e.get("name", "")
        ts, dur = e.get("ts"), e.get("dur")
        if ts is None or dur is None:
            continue
        if name.startswith("xlite::"):
            anns.append((name.removeprefix("xlite::"), float(ts), float(ts) + float(dur)))
        elif "Task Type" in (e.get("args") or {}):
            devs.append((name, float(ts), float(dur)))
    return anns, devs


def _nearest_window(anns_sorted, starts, ts):
    """ts 所属/紧随的窗口下标: 先找最后一个 start<=ts 的窗口(窗口互不重叠);
    ts 在其 [start,end] 内 → 即所属; ts 超出其 end 且延迟 <= ATTR_GAP_US → 也认
    belong 该窗口(吸收 trace ts 偏晚偏差); 否则返回 None."""
    i = bisect.bisect_right(starts, ts) - 1
    if i < 0:
        return None
    if ts <= anns_sorted[i][2] or ts - anns_sorted[i][2] <= ATTR_GAP_US:
        return i
    return None


def attribute_device(anns, devs):
    """把 device 事件归因到调用, 三步:

    1) 就近投票: 每个事件找最近前置窗口(容忍 ATTR_GAP_US 偏晚), 得到每个 kernel
       名对 op 的得票; 名字命中 NON_XLITE_KERNEL_PATTERNS 的事件不投票;
    2) name→op 映射: KERNEL_OP_OVERRIDES 优先(仅当目标 op 在本次 profile 有
       窗口); 否则要求得票率 >= ATTR_VOTE_MIN
       且 kernel 名与 op 名共享前缀 >= ATTR_PREFIX_MIN(xlite kernel 名由算子名
       派生, 如 matmul_dequant→matmul_int8_t_5 共享 "matmul"; aclnn* 等无共享
       前缀, 天然被拒);
    3) 配对: 映射成功的 kernel 名按 ts 排序与该 op 的调用序 zip(k-th ↔ k-th,
       单 stream 按序执行); 数量不匹配时该名退回逐事件就近归因并告警.

    返回 (per_call: (op, 第几次调用) -> [(kernel, dur)], 诊断信息 dict).
    """
    diag = {"excluded": [], "unattributed": [], "vote_failed": Counter(), "count_mismatch": []}
    anns_sorted = sorted(anns, key=lambda a: a[1])
    starts = [a[1] for a in anns_sorted]
    op_ann_idx, win_key = Counter(), []
    for op, _ts, _end in anns_sorted:
        win_key.append((op, op_ann_idx[op]))
        op_ann_idx[op] += 1

    # step 1: nearest-window voting
    votes = {}  # kernel name -> Counter(op)
    near_owner = []  # (dev event, nearest window index or None), len == devs
    for name, ts, _dur in devs:
        i = _nearest_window(anns_sorted, starts, ts)
        near_owner.append(i)
        if i is None:
            diag["unattributed"].append(name)
            continue
        if any(p in name for p in NON_XLITE_KERNEL_PATTERNS):
            diag["excluded"].append(name)
            continue
        votes.setdefault(name, Counter())[win_key[i][0]] += 1

    # Step 2: name->op mapping. KERNEL_OP_OVERRIDES wins, but only when the target
    # op has a window in this profile: with no mla_v2 window, a global gather->
    # mla_v2 redirect misattributes every gather kernel; the auto vote handles it.
    active_overrides = {k: v for k, v in KERNEL_OP_OVERRIDES.items() if op_ann_idx[v] > 0}
    name_to_op = {}
    for name, counter in votes.items():
        op, cnt = counter.most_common(1)[0]
        overridden = any(name.startswith(k) or k == name for k in active_overrides)
        if overridden:
            name_to_op[name] = next(v for k, v in active_overrides.items() if name.startswith(k) or k == name)
            continue
        if cnt / sum(counter.values()) >= ATTR_VOTE_MIN and len(os.path.commonprefix([name, op])) >= ATTR_PREFIX_MIN:
            name_to_op[name] = op
        else:
            diag["vote_failed"][name] += cnt

    # Step 3: merge to op, then pair by time order with call order. An op derives
    # multiple kernel names by dtype (matmul -> matmul_float16_t_4 / ..._bfloat16_t_4);
    # exact when 1 kernel/call, else per-event nearest-window fallback.
    per_call = {}
    by_op = {}  # op -> [(ts, dur, name, devs index)]
    for idx, (name, ts, dur) in enumerate(devs):
        op = name_to_op.get(name)
        if op is not None:
            by_op.setdefault(op, []).append((ts, dur, name, idx))
    for op, evs in by_op.items():
        n_calls = op_ann_idx[op]
        if len(evs) == n_calls:
            for k, (_ts, dur, name, _idx) in enumerate(sorted(evs)):
                per_call.setdefault((op, k), []).append((name, dur))
        else:
            # count mismatch (several kernels per call, or stray/missed events): per-event fallback
            diag["count_mismatch"].append(f"{op}: {len(evs)} kernels vs {n_calls} calls")
            for _ts, dur, name, idx in evs:
                i = near_owner[idx]
                if i is not None and win_key[i][0] == op:
                    per_call.setdefault(win_key[i], []).append((name, dur))
                else:
                    diag["unattributed"].append(name)
    return per_call, diag


def fill_calls_with_device(per_call):
    """把归因结果回填到 CALLS(同算子第 k 个窗口 ↔ 第 k 次调用)."""
    idx_by_op = Counter()
    for c in CALLS:
        k = idx_by_op[c.op]
        idx_by_op[c.op] += 1
        kers = per_call.get((c.op, k), [])
        c.kernels = kers
        c.device_us = sum(d for _, d in kers)


def summarize_calls(calls):
    """(统计口径调用集, wall 统计, device 统计, kernel 计数).
    wall 统计 = (med, mean, min, max, sum); device 统计 = (med, mean, max, sum)."""
    stat = calls[1:] if EXCLUDE_FIRST_CALL and len(calls) > 1 else calls
    walls = [c.wall_us for c in stat]
    devs = [c.device_us for c in stat if c.kernels]
    kers = Counter(name for c in stat for name, _ in c.kernels)
    return (
        stat,
        (statistics.median(walls), statistics.mean(walls), min(walls), max(walls), sum(walls)),
        (statistics.median(devs), statistics.mean(devs), max(devs), sum(devs)) if devs else None,
        kers,
    )


def print_summary():
    """单张紧凑表: wall(pybind+launch+sync+kernel) 与 device(kernel) 并排,
    w-d 即 launch+sync+采集开销; mean/sum 只落 CSV, 终端留 med/min/max."""
    by_op = {}
    for c in CALLS:
        by_op.setdefault(c.op, []).append(c)

    print("\n== per-op: wall=pybind+launch+sync+kernel | dev=kernel | w-d≈launch+sync ==")
    name_w = min(40, max(len(op) for op in by_op)) + 1
    hdr = f"{'op':<{name_w}}{'n':>5}{'wall_med':>11}{'wall_min':>11}{'wall_max':>11}"
    if DEVICE_TIME:
        hdr += f"{'dev_med':>11}{'dev_max':>11}{'w-d':>10}  kernels"
    print(hdr)
    rows = sorted(by_op.items(), key=lambda kv: -sum(c.wall_us for c in kv[1]))
    for op, calls in rows:
        _, (w_med, _w_mean, w_min, w_max, _w_sum), dev, kers = summarize_calls(calls)
        line = f"{op:<{name_w}}{len(calls):>5}{fmt_us(w_med):>11}{fmt_us(w_min):>11}{fmt_us(w_max):>11}"
        if DEVICE_TIME:
            if dev is None:
                line += f"{'-':>11}{'-':>11}{'-':>10}"
            else:
                d_med, _d_mean, d_max, _d_sum = dev
                line += f"{fmt_us(d_med):>11}{fmt_us(d_max):>11}{fmt_us(w_med - d_med):>10}"
            line += "  " + ", ".join(f"{n}x{cnt}" for n, cnt in kers.most_common())
        print(line)
        # attribution completeness: wall calls vs calls with attributed kernels
        n_attr = len([c for c in calls if c.kernels])
        if DEVICE_TIME and n_attr < len(calls):
            print(
                f"[warn] {op}: {n_attr}/{len(calls)} 调用归因到 device kernel"
                f"(调用抛异常, 或封装无内建 Synchronize; wall 口径不受影响)"
            )


def write_csv():
    """单文件输出: 逐调用明细为主体(标准 CSV, pandas 可直接读), 尾部以 # 注释行
    附每算子汇总(pd.read_csv(path, comment='#') 只读明细, 汇总行供人看/grep)."""
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"xlite_ops_{datetime.now():%Y%m%d_%H%M%S}.csv")
    by_op = {}
    for c in CALLS:
        by_op.setdefault(c.op, []).append(c)
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["seq", "op", "wall_us", "device_us", "kernels", "args", "error"])
        for c in CALLS:
            w.writerow(
                [
                    c.seq,
                    c.op,
                    f"{c.wall_us:.1f}",
                    f"{c.device_us:.1f}",
                    ";".join(f"{n}:{d:.1f}" for n, d in c.kernels),
                    c.args,
                    c.error,
                ]
            )
        f.write("\n# ---- summary per op (comment lines) ----\n")
        f.write(
            "# op,calls,wall_med_us,wall_mean_us,wall_min_us,wall_max_us,"
            "wall_total_ms,device_calls,device_med_us,device_mean_us,"
            "device_max_us,device_total_ms,launch_sync_med_us,kernels\n"
        )
        for op, calls in sorted(by_op.items()):
            _, (w_med, w_mean, w_min, w_max, w_sum), dev, kers = summarize_calls(calls)
            if dev is None:
                f.write(
                    f"# {op},{len(calls)},{w_med:.1f},{w_mean:.1f},{w_min:.1f},"
                    f"{w_max:.1f},{w_sum / 1000:.3f},0,-,-,-,-,-,-\n"
                )
                continue
            d_med, d_mean, d_max, d_sum = dev
            f.write(
                f"# {op},{len(calls)},{w_med:.1f},{w_mean:.1f},{w_min:.1f},"
                f"{w_max:.1f},{w_sum / 1000:.3f},"
                f"{len([c for c in calls if c.kernels])},"
                f"{d_med:.1f},{d_mean:.1f},{d_max:.1f},{d_sum / 1000:.3f},"
                f"{w_med - d_med:.1f},"
                f"{';'.join(f'{n}x{cnt}' for n, cnt in kers.most_common())}\n"
            )
    return path


def main():
    parser = argparse.ArgumentParser(description="抓取现成测试用例中 xlite 算子的执行耗时(变量见脚本内配置区)")
    parser.add_argument("script", help="被测测试脚本路径, 如 tests/kernels/test_dequant.py")
    opts = parser.parse_args()
    script = os.path.abspath(opts.script)
    if not os.path.isfile(script):
        sys.exit(f"test script not found: {script}")

    global DEVICE_TIME
    if DEVICE_TIME and not PROFILER_OK:
        print("[warn] torch_npu.profiler 不可用, 关闭 device-time 采集")
        DEVICE_TIME = False

    patched = patch_xlite_ops()
    print(
        f"[prof] {len(patched)} xlite ops | device_time={DEVICE_TIME} "
        f"excl_first={EXCLUDE_FIRST_CALL} keep_prof_dir={KEEP_PROF_DIR}"
    )
    if DEVICE_TIME:
        print("[prof] 注: profiler 使 wall +~100us/调用, 干净 wall 请置 DEVICE_TIME=False 再跑")

    trace_path = os.path.join(tempfile.gettempdir(), f"xlite_prof_trace_{os.getpid()}.json")
    prof, test_exc, status = None, None, "OK"
    t0 = time.perf_counter()
    try:
        if DEVICE_TIME:
            prof = npu_profile(activities=[NpuActivity.CPU, NpuActivity.NPU])
            prof.start()
        sys.argv = [script]
        sys.path.insert(0, os.path.dirname(script))  # test scripts import same-dir helpers
        try:
            runpy.run_path(script, run_name="__main__")
        except SystemExit as e:
            status = f"exit({e.code})"
        except BaseException as e:  # produce results even when the test raises; re-raise after output
            status = f"{type(e).__name__}: {str(e).splitlines()[0]}"
            test_exc = e
    finally:
        if prof is not None:
            prof.stop()
            prof.export_chrome_trace(trace_path)
    elapsed = time.perf_counter() - t0

    if DEVICE_TIME:
        try:
            anns, devs = parse_trace(trace_path)
            per_call, diag = attribute_device(anns, devs)
            fill_calls_with_device(per_call)
            n_attr = sum(len(v) for v in per_call.values())
            print(
                f"[prof] device: {len(devs)} events → {n_attr} kernels 归因 | "
                f"排除非 xlite {len(diag['excluded'])} | "
                f"未归因 {len(diag['unattributed'])}(torch 侧)"
            )
            if diag["vote_failed"]:
                print(f"[prof] [warn] 投票未过阈值不归因: {diag['vote_failed'].most_common(3)}")
            for msg in diag["count_mismatch"]:
                print(f"[prof] [warn] kernel 数≠调用数, 逐事件归因: {msg}")
        except Exception as e:
            print(f"[warn] trace 解析失败({type(e).__name__}: {e}), device 口径缺失")

    print(f"\n[prof] {os.path.basename(script)} | {status} | {elapsed:.2f}s | {len(CALLS)} calls")
    if CALLS:
        print_summary()
        print(f"[prof] csv: {write_csv()}")

    if not KEEP_PROF_DIR and os.path.isdir(_PROF_SCRATCH_ROOT):
        # raw CANN profiling dir: never auto-cleaned, accumulates across runs
        shutil.rmtree(_PROF_SCRATCH_ROOT, ignore_errors=True)
        print(f"[prof] 已清理 {_PROF_SCRATCH_ROOT}/ (保留请置 KEEP_PROF_DIR=True)")
    with contextlib.suppress(OSError):
        os.remove(trace_path)
    if test_exc is not None:
        raise test_exc


if __name__ == "__main__":
    main()
