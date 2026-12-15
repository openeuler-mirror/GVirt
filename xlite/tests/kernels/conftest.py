#!/usr/bin/python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
"""Shared fixtures for the pytest kernel suite.

pytest collects only ``test_*.py`` (the stable gate); the leftover
``glm5_native_handoff.py`` still runs via python directly. Multi-NPU cases
re-run their worker through ``tests.kernels.distributed.run_ranks`` and are
run with ``pytest tests/kernels -m multi_npu``. Fixtures use the first visible NPU. With pytest-xdist, every worker is restricted to a
different visible NPU and continues to address it as logical device 0.
"""

import multiprocessing as mp
import os
import zlib

import pytest
import torch
import torch_npu  # noqa: F401

# CANN's TBE repository manager lazily spawns a multiprocessing.Manager on the
# process's first GE op-compile (e.g. the NZ->ND transdata when an NZ-format tensor
# is copied back to CPU). Forking a process already running torch_npu/driver threads
# is warned about by Python 3.12 and can genuinely deadlock in the child, so switch
# to spawn before the first compile happens.
if mp.get_start_method(allow_none=True) is None:
    mp.set_start_method("spawn")


def _visible_npus():
    """Return logical IDs without initializing an NPU context."""
    visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
    if visible is not None:
        return [device.strip() for device in visible.split(",") if device.strip()]
    return [str(device) for device in range(torch.npu.device_count())]


def pytest_xdist_auto_num_workers(config):
    """Size ``pytest -n auto`` from the NPUs visible to this test run."""
    count = len(_visible_npus())
    if count == 0:
        raise pytest.UsageError("pytest -n auto found no visible NPUs for the kernel tests")
    return count


def pytest_configure(config):
    """Pin each xdist worker to a different NPU before test collection."""
    workerinput = getattr(config, "workerinput", None)
    if workerinput is None:
        if config.getvalue("collectonly"):
            return
        # xdist resolves -n/--maxprocesses into tx in pytest_cmdline_main, which
        # runs before this hook. Reject oversubscription once on the controller
        # instead of crashing every excess worker and restarting it repeatedly.
        worker_count = len(getattr(config.option, "tx", ())) if config.getoption("dist", "no") != "no" else 0
        devices = _visible_npus() if worker_count else []
        if worker_count > len(devices):
            raise pytest.UsageError(
                f"pytest-xdist requested {worker_count} workers, but only {len(devices)} NPU(s) are visible. "
                "Use a smaller -n value or make more NPUs visible."
            )
        return

    worker_id = workerinput["workerid"]
    worker_index = int(worker_id.removeprefix("gw"))
    devices = _visible_npus()
    if worker_index >= len(devices):
        raise pytest.UsageError(
            f"xdist worker {worker_id} has no NPU: {len(devices)} visible NPU(s) for "
            f"{worker_index + 1} or more workers. Use '-n {len(devices)}' or fewer workers."
        )

    # CANN filters its logical device enumeration through this variable. Tests,
    # session Runtime fixtures, and subprocesses therefore all keep using 0.
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = devices[worker_index]


@pytest.fixture(scope="session", autouse=True)
def npu_session():
    """Session-wide torch_npu setup shared by every collected test.

    ``allow_internal_format`` matches the vllm-ascend model runner, which
    sets it process-wide in production: with it off, ``npu_format_cast(y, 29)``
    writes a different physical NZ layout than the one xlite NZ kernels
    consume (the contract documented in test_matmul.py).
    """
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = True
    yield


@pytest.fixture(scope="session", autouse=True)
def default_device(npu_session):
    """Default tensor device for the suite.

    Factories without an explicit ``device=`` allocate on the first visible
    NPU, so tests omit the ``device="npu:0"`` boilerplate. Explicit
    ``device=`` arguments (e.g. ``device="cpu"`` reference tensors) override.
    """
    with torch.device("npu:0"):
        yield


@pytest.fixture(scope="session")
def runtime(npu_session):
    """Session-wide xlite Runtime for single-NPU kernel tests.

    Tests exercising Runtime lifecycle itself (test_runtime_recycle.py) create
    their own Runtime instead of using this fixture. Raise the pool size for
    a whole run via XLITE_TEST_RUNTIME_MB if a migrated test needs more
    device memory.
    """
    from xlite._C import Runtime

    return Runtime(0, size=int(os.environ.get("XLITE_TEST_RUNTIME_MB", "512")))


@pytest.fixture(scope="session")
def runtime_large(npu_session):
    """Session-wide Runtime for kernels needing a larger workspace pool.

    A few migrated scripts created a Runtime with a 2048/3000 MB pool; their
    kernel workspace does not fit the default pool. Override with
    XLITE_TEST_RUNTIME_LARGE_MB when sharing the device.
    """
    from xlite._C import Runtime

    return Runtime(0, size=int(os.environ.get("XLITE_TEST_RUNTIME_LARGE_MB", "3000")))


@pytest.fixture(scope="session")
def distributed_world_size(npu_session):
    """Rank count for ``multi_npu`` tests (default 2, XLITE_TEST_WORLD_SIZE override); skips if too few NPUs."""
    world = int(os.environ.get("XLITE_TEST_WORLD_SIZE", "2"))
    visible = int(torch.npu.device_count())
    if world < 2:
        pytest.skip("multi-NPU test needs at least 2 ranks")
    if world > visible:
        pytest.skip(f"multi-NPU test needs {world} visible NPUs, found {visible}")
    return world


@pytest.fixture(autouse=True)
def reproducible_rng(request):
    """Seed the RNG per test case so any failure reproduces on rerun.

    Legacy scripts call ``torch.randn`` unseeded, so tolerance near-ties (see
    ATOL_RTOL in test_matmul.py) fire at random between runs. The seed derives
    from the test id via CRC32, which is stable across processes unlike
    hash(). Tests needing specific data reseed inside the test body afterwards.

    The default dtype is restored as well: a few migrated helpers call
    ``torch.set_default_dtype`` for implicit reference tensors, and that
    process-wide state must not leak into later cases.
    """
    default_dtype = torch.get_default_dtype()
    torch.manual_seed(zlib.crc32(request.node.nodeid.encode()))
    yield
    torch.set_default_dtype(default_dtype)
