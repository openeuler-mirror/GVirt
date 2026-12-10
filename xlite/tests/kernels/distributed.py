#!/usr/bin/env python3
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
"""Launcher for the ``multi_npu`` kernel tests.

``run_ranks`` re-runs a module-level worker ``fn(rank, world_size, ...)`` once
per rank via ``torch.multiprocessing.spawn`` and re-raises the first failure.
"""

import multiprocessing as mp
import os
import socket
import sys
import time
from contextlib import contextmanager

import torch
import torch.distributed as dist
import torch.multiprocessing as tmp
import torch_npu  # noqa: F401

# fork of a process running driver threads deadlocks CANN's TBE manager.
if mp.get_start_method(allow_none=True) is None:
    mp.set_start_method("spawn")

# <repo>/xlite, needed on the children's PYTHONPATH to import the worker.
REPO_XLITE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

_RENDEZVOUS_KEYS = ("MASTER_ADDR", "MASTER_PORT", "WORLD_SIZE", "RANK", "LOCAL_RANK")
_RUN_TIMEOUT_S = float(os.environ.get("XLITE_TEST_TIMEOUT", "600"))


def _ensure_importable():
    if REPO_XLITE not in sys.path:
        sys.path.insert(0, REPO_XLITE)
    entries = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    if REPO_XLITE not in entries:
        os.environ["PYTHONPATH"] = os.pathsep.join([REPO_XLITE, *entries])


def _pick_free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def _spawn_target(rank, fn, world_size, args):
    # init_process_group reads these from the environment.
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    fn(rank, world_size, *args)


def run_ranks(fn, world_size, *args):
    """Run ``fn(rank, world_size, *args)`` on ``world_size`` NPUs.

    ``fn`` must be a module-level callable. Raises on any rank failure or deadlock.
    """
    _ensure_importable()
    saved = {key: os.environ.get(key) for key in _RENDEZVOUS_KEYS}
    try:
        # single-node: pin HCCL to loopback so HcclGetRootInfo skips hostname resolution.
        os.environ.setdefault("HCCL_IF_IP", "127.0.0.1")
        os.environ.setdefault("HCCL_SOCKET_IFNAME", "lo")
        os.environ["MASTER_ADDR"] = os.environ.get("MASTER_ADDR") or "127.0.0.1"
        if not os.environ.get("MASTER_PORT"):
            os.environ["MASTER_PORT"] = str(_pick_free_port())
        ctx = tmp.spawn(_spawn_target, args=(fn, world_size, args), nprocs=world_size, join=False)
        deadline = time.monotonic() + _RUN_TIMEOUT_S
        while not ctx.join(timeout=max(1.0, deadline - time.monotonic())):
            if time.monotonic() >= deadline:
                # a rank hung (collective deadlock): kill stragglers and fail.
                for p in ctx.processes:
                    if p.is_alive():
                        p.terminate()
                for p in ctx.processes:
                    p.join(30)
                for p in ctx.processes:
                    if p.is_alive():
                        p.kill()
                        p.join()
                raise TimeoutError(f"multi-NPU test hung after {_RUN_TIMEOUT_S:.0f}s")
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@contextmanager
def hccl_context(rank):
    """Set device and init the HCCL process group on ``rank``; tear down on exit."""
    torch.npu.set_device(rank)
    dist.init_process_group("hccl")
    try:
        yield
    finally:
        dist.destroy_process_group()


def comm_sizes(comm_type, world_size):
    """(tp, dp, moe_tp, moe_ep) sizes for the TP/DP/EP domain."""
    if comm_type == 2:  # EP
        return 1, 1, 1, world_size
    if comm_type == 1:  # DP
        return 1, world_size, 1, 1
    return world_size, 1, 1, 1  # TP
