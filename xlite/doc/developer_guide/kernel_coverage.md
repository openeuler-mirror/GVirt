# Kernel coverage on a physical NPU

`python tests/kernel_coverage.py` runs selected kernel tests under on-device
`msprof op --aic-metrics=Source` and converts the captured source mappings into
JSON and LCOV reports. It measures AscendC kernels under `csrc/kernels/`;
host C++ and Python coverage are outside its scope.

The fixed container workflow requires a physical NPU, a CANN/msopprof version
that supports on-device Source metrics, and the generated manifest at
`build/aclrtlaunch_all.h`. The runner does not support the camodel simulator,
CPU/gcov, xdist, or coordinated multi-NPU pytest cases.

## Build with source mappings

A Release build may not contain the device `debug_line` information that
msprof needs. Reconfigure the fixed build tree with `RelWithDebInfo` and install
it before collecting coverage:

```bash
cd /path/to/xlite
# A clean tree avoids mixing objects when changing from another build type.
rm -rf build
export XLITE_BUILD_TEMP="$PWD/build"
export CMAKE_BUILD_TYPE=RelWithDebInfo
python -m pip install --force-reinstall --no-deps --no-build-isolation -v -e .
```

Keep this build separate from performance builds. Use the same source revision,
CANN version, and build configuration when comparing reports.

## Test-file kernel metadata

Every `tests/kernels/test_*.py` file declares the msprof kernel-name prefixes it
can exercise:

```python
XLITE_COVERAGE_KERNEL_PREFIXES = ("add_",)
```

A test file that calls several xlite operators must list all of them. For
example, a test of a fused operator and its serial reference chain declares the
prefixes for both paths. Use the narrowest stable prefix that covers the
intended generated dtype variants; a prefix also matches longer kernel names.

The runner parses this constant with Python's AST and `ast.literal_eval` without
importing the test module. It must be a literal tuple placed at module scope.
Missing metadata, dynamic values, redundant prefixes, and prefixes that do not
match the manifest are errors reported before NPU profiling. An empty tuple is
allowed only to declare that a file has no AscendC kernel to profile (for
example, an HCCL-only test); selecting such a file for coverage is an error.

Metadata is a maintained coverage-selection contract. Review it when test
dispatch changes, especially for secondary xlite operators used as references
or setup. A representative match-all profiler run can be used periodically to
audit that the declared prefixes match observed launches.

## Run pytest

Run the default stable kernel-test gate:

```bash
python tests/kernel_coverage.py
```

Or select files, node IDs, and pytest `-k`/`-m` expressions:

```bash
python tests/kernel_coverage.py tests/kernels/test_add.py
python tests/kernel_coverage.py tests/kernels/test_muls.py::test_muls
python tests/kernel_coverage.py -k "add or muls"
python tests/kernel_coverage.py -m "not multi_npu" tests/kernels
```

Other pytest options are intentionally outside the supported interface. The
runner rejects parallel-plugin and early-stopping options. `ASCEND_RT_VISIBLE_DEVICES`
controls the available NPUs; every visible device gets one worker. If it is unset,
the runner uses `torch.npu.device_count()` to enumerate devices. Coordinated
multi-NPU tests are rejected even when a marker expression selects them.

Duplicate selections of the same node ID are collapsed: repeating a
deterministic test does not add line-coverage information and cannot be used to
identify distinct collected occurrences reliably.

## Collection, filtering, and sharding

The runner performs one pytest collection and deduplicates the selected node
IDs. It then groups tests by file and applies that file's kernel prefixes. Tests
are never matched to kernels by guessing from their names.

Each file's tests are split into contiguous shards of at most 50 node IDs. A
work queue feeds one worker per visible NPU. Each work item runs only its
explicit node IDs under msprof with the file's kernel filter. Thus unrelated
test files are not rerun for every manifest filter.

If a file's combined filter exceeds msprof's 1,024-character limit, it is split
deterministically into multiple filters and each shard runs once per filter.
Completion accounting retains the filter identity, so one successful filter pass
cannot hide another missing pass.

If an attempt reaches the launch cap, its profile is excluded and its shard is
split in half and returned to the shared queue. This continues until every
required test/filter pair has a complete profile. A single test that reaches the
cap is an explicit error because it cannot be split internally. An exact-at-cap
attempt is conservatively rejected because file counts cannot distinguish an
exact fit from truncation.

Individual shards may produce no matching launches. If an entire selected test
file produces no accepted Source inputs, the run fails: check its metadata and
whether the selection contains only host-side validation. Use ordinary pytest
for intentionally host-only runs.

## Artifacts and exit status

Every invocation creates a fresh `run-YYYYMMDD-HHMMSS-PID/` directory under the
bind-mounted, gitignored `tests/test_output/kernel-coverage/`:

```text
run-YYYYMMDD-HHMMSS-PID/
├── attempts/             # commands, logs, events, and rejected raw profiles
├── collected-tests.json
├── collection.log
├── report/coverage.json
├── report/coverage.lcov
├── converter.log
└── summary.json
```

Accepted attempts are parsed and hashed as soon as their msprof process exits,
merged into the run-level coverage data, and their raw `profile/` directories
are removed before the worker starts another attempt. Rejected or capped raw
profiles remain available for diagnosis. The summary records each attempt's
`profile_removed` state. Accepted and Source-less input paths remain in the
final report after the raw inputs are removed.

The summary records test/filter completion, missing tests, failed tests, every
attempt's pytest and msprof statuses, manifest hash, per-file prefixes, and
detailed run errors. Reports are still generated when test assertions fail but
profiling and conversion are valid.

| Status | Meaning |
| --- | --- |
| `0` | Selected tests, profiling, completeness checks, and conversion succeeded |
| `1` | Pytest reported test failures; valid coverage reports are available |
| `2` | Collection, metadata, profiling, completeness, or report generation failed |

Pytest infrastructure statuses and every nonzero msprof status are runner
errors. Return-code equality is not used to assume that msprof propagated a
pytest failure.

## Convert an existing profile

The converter can regenerate a report without rerunning pytest:

```bash
python tests/kernel_coverage.py convert \
  --profile /path/to/OPPROF_... \
  --source-root /path/to/xlite \
  --output /path/to/new-report
```

The output directory must not exist. JSON and LCOV are written to a temporary
sibling and moved into place together, so failed conversion does not leave a
stale or partially updated report.

The converter recursively discovers `visualize_data.bin` files, combines line
counts across launches, and includes only existing paths under
`csrc/kernels/`. Malformed profiles, missing in-tree source files, no Source
records, no xlite mappings, and all-zero xlite records are errors. Source-less
inputs are listed and surfaced as a warning when other valid inputs exist.

`conversion_git` describes the checkout at conversion time; it does not prove
which source or binary produced an old profile. Per-file source hashes help
detect mismatches, and input paths identify the profiler inputs. The runner
additionally records the manifest and per-file metadata used for collection.

To generate browsable HTML when `genhtml` is installed:

```bash
genhtml /path/to/report/coverage.lcov --output-directory /path/to/report/html
```

## Coverage semantics and limitations

- This is source-mapped basic-block/instruction **line coverage**, not language
  statement, branch, condition, or MC/DC coverage. Treat counts primarily as
  covered/not covered rather than performance measurements.
- msprof execution counters can wrap through signed int32 on hot loops. Negative
  values are retained as overflowed executions with hit count 1 and surfaced in
  `execution_count_overflow_records`; their exact counts are unrecoverable.
- The denominator contains source mappings emitted for selected kernels. A
  kernel never selected by msprof contributes no lines, so this is not an
  all-compiled-kernels percentage.
- Prefixes are intentionally fuzzy. Use per-file ownership and prefix
  normalization to keep profiling focused without claiming exact-name filters.
- Optimization, inlining, and compiler-eliminated code affect source mappings.
- Source profiling may replay kernels and change execution time. Keep numerical
  assertions enabled, especially for stateful and in-place operators.
- Tests must have deterministic collection and independent single-NPU
  execution. Sharding changes process/fixture scope and test order.
- The `visualize_data.bin` layout is an internal msopprof/MindStudio Insight
  format. Validate compatibility when changing CANN/msopprof versions.

## Host regression tests

The metadata parser, converter, collection plugin, scheduler, and failure paths
can be tested without CANN or an NPU:

```bash
python -m pytest -q tests/scripts/test_kernel_coverage.py
```

The tests use synthetic Source records and mocked msprof/pytest executables,
including forced launch-cap splits and multi-worker merging. Real NPU validation
still requires the fixed `RelWithDebInfo` build and allocated physical devices.
