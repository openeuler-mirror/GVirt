# xlite development guidelines

The core of the project is `csrc/`, containing the C++ model/runtime code and kernel implementations under `csrc/kernels/`.

`csrc/kernels/kernel_macro.h` contains shared kernel macros, wrappers, constants, and utilities. `csrc/kernels/cce_stub.h` contains lower-level CCE stub interfaces. Consult existing implementations before adding new kernel infrastructure.

If a local version of agent instructions is present as `AGENTS.local.md` and not included in the context, read it before proceeding.

## Development requirements

- Work primarily under `<repo_root>/xlite` unless specified otherwise.
- Do not preserve obsolete internal APIs, paths, fallbacks, or compatibility layers unless explicitly required. Preserve documented public APIs/ABIs unless a breaking change is intentional.
- Prefer existing kernels, utilities, abstractions, and dependencies over reimplementing equivalent functionality.
- Keep changes narrowly scoped. Do not modify unrelated code or discard pre-existing user changes.

## Build environment

- Use a container with the appropriate CANN installation for NPU development. If on host, check if an existing container is specified and available before proceeding in the host environment.
- Use `pip install --force-reinstall --no-deps --no-build-isolation -v -e .` to install the package in editable mode, optionally with `XLITE_BUILD_TEMP=~/.cache/xlite/build` to reuse a stable build tree across editable installs (wheel builds ignore it and always build fresh; if failed due to missing dependencies, run `pip install -r requirements-build.txt --extra-index-url https://download.pytorch.org/whl/cpu`).
- For a git worktree (no `.git` at repo root) or clean CMake build, use `rm -rf build && cmake -B build && cmake --build build -j "${MAX_JOBS:-128}" && cmake --install build` for isolated builds (never bare `-j` or `$(nproc)`: unbounded MAKEFLAGS hits EMFILE on shared hosts, and nproc honors OMP_NUM_THREADS, which is 1 in the vllm-ascend container images), and run with `PYTHONPATH` environment variable set accordingly.
- Incremental rebuilds in an existing build dir are supported: the build precleans device objects that CANN's in-place obj-text merge poisoned on the previous run (`scripts/preclean_poisoned_device_objs.cmake`), so no manual build-dir wipe is needed between builds.

## Testing

- `tests/kernels/` contains kernel correctness tests. Update relevant tests when modifying or adding kernels.
- `tests/kernels/test_*.py` are migrated single-NPU tests collected by pytest (`pytest tests/kernels` = the stable gate; promotion bar and migration recipe in `doc/developer_guide/contributing.md`). Plain-name kernel scripts are legacy loop scripts run directly with `python`; write new kernel tests pytest-style.
- `tests/funcs/`, `tests/models/`, and `tests/e2e/` contain functional, model, and end-to-end tests.
- `tests/performance/` contains performance tooling.
- `tests/perf/` corresponds to `tests/kernels/` for `msprof` related performance tests.
- Test the narrowest relevant target first, then expand coverage as appropriate.
- Do not claim tests or benchmarks passed unless they were actually run.
- For performance changes, measure before/after performance rather than relying on code inspection.

## Static checks

Linting runs through `pre-commit` (`xlite/.pre-commit-config.yaml`; a symlink at the repo root keeps standard pre-commit commands working). Install once with `pre-commit install` — environments build lazily per stage, so the CI-only hooks (markdownlint, clang-tidy) never build locally.
Run before submitting a PR: `python .gitcode/run_static_checks.py` (CI parity). Use `--cpp-only` or `--python-only` for targeted checks when appropriate.
Only run after concluding the current task and before submitting a PR. Do not run on the fly during development unless necessary to verify a specific change.

## Documentation

- `doc/` contains project documentation; kernel documentation is under `doc/developer_guide/kernels/`.
- Update documentation when behavior, interfaces, configuration, or supported functionality changes.
- Prefer function names and descriptions over exact source line numbers.
- Comments should explain non-obvious logic, invariants, hardware assumptions, or synchronization requirements. Avoid comments that merely restate the code.

## Commit/PR conventions

PR title format: `xlite: <type>: <short description>`. Typical types include `feat`, `bugfix`, `refactor`, `test`, `doc`, `perf`, and `ci`.
