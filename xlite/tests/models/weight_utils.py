# Copyright (c) Huawei Technologies Co., Ltd. 2024-2024. All rights reserved.

"""Utilities for downloading and initializing model weights."""

import glob
import importlib.util
import json
import logging
import os
import stat
import sys
from collections import defaultdict
from collections.abc import Iterator
from typing import Any

import filelock
import numpy as np
import torch
import torch_npu
from huggingface_hub import snapshot_download
from safetensors.torch import load_file, safe_open, save_file
from tqdm.auto import tqdm

ACL_FORMAT_FRACTAL_NZ = 29


def _hbm_trace(tag: str, start_pos: int = 0):
    """Per-forward HBM 占用打点"""
    alloc = torch.npu.memory_allocated()
    reserved = torch.npu.memory_reserved()
    free, total = torch.npu.mem_get_info()
    print(
        f"[HBM_TRACE] tag={tag:16s} pos={start_pos:5d} "
        f"alloc={alloc / 1024 / 1024:9.1f}MB reserved={reserved / 1024 / 1024:9.1f}MB "
        f"free={free / 1024 / 1024:9.1f}MB total={total / 1024 / 1024:9.1f}MB",
        flush=True,
    )


def rearrange_matrix(matrix, n0, k_block_size=16):
    """nd2nz"""
    assert matrix.size(0) % n0 == 0, f"matrix.size0: {matrix.size(0)} n0: {n0}"
    assert matrix.size(1) % k_block_size == 0, f"matrix.size1: {matrix.size(1)} k_block_size: {k_block_size}"

    reshaped = matrix.view(matrix.size(0) // n0, n0, matrix.size(1) // k_block_size, k_block_size)
    final_reshaped = reshaped.permute(0, 2, 1, 3).contiguous()
    return final_reshaped.view(matrix.size(0), matrix.size(1))


_ge_paths_probed = False


def _ensure_cann_ge_paths():
    """Restore te/tbe importability; `PYTHONPATH=<repo>` invocations strip the CANN python dirs."""
    global _ge_paths_probed
    # find_spec, never an actual import: te/__init__ pulls CANN shared libs and
    # a sick install raises (OSError/RuntimeError), which would crash the bare
    # matrix_nd2nz callers in the model tests. One attempt per process: model
    # loads call matrix_nd2nz per layer/expert.
    if _ge_paths_probed or importlib.util.find_spec("te") is not None:
        _ge_paths_probed = True
        return
    homes = [
        *filter(None, (os.environ.get("ASCEND_HOME_PATH"), os.environ.get("ASCEND_TOOLKIT_HOME"))),
        "/usr/local/Ascend/ascend-toolkit/latest",
    ]
    for home in homes:
        pkg_dir = os.path.join(home, "python", "site-packages")
        if pkg_dir in sys.path or not os.path.isdir(os.path.join(pkg_dir, "te")):
            continue
        sys.path.append(pkg_dir)
        if importlib.util.find_spec("te") is not None:
            _ge_paths_probed = True
            return
        sys.path.remove(pkg_dir)
    print(f"weight_utils: no site-packages under {', '.join(homes)} provides te; NZ casts will fail")
    _ge_paths_probed = True


def matrix_nd2nz(matrix, strict=False):
    """nd2nz"""
    # GE stays broken for the whole process once a cast failed without te/tbe;
    # torch_npu 2.9 leaves ALLOW_INTERNAL_FORMAT unset (casts silently no-op).
    _ensure_cann_ge_paths()
    torch.npu.config.allow_internal_format = True
    # torch_npu 2.10.post7 regression: npu_format_cast on a tensor derived via
    # a view/reshape/contiguous() chain -- even a .contiguous() result with
    # _base=None and storage_offset 0 -- builds a TransData whose lazily-deferred
    # build fails ("groups should be greater than 1, but now is 1", EZ3002);
    # the error pops at the next unrelated H2D copy and, once popped, poisons
    # every later cast/copy in the process. No clone defense here (same
    # exposure as master, not a PR regression); on 2.10.post7 pass tensors
    # that are not view-derived, or clone before calling.
    out = torch_npu.npu_format_cast(matrix, ACL_FORMAT_FRACTAL_NZ)
    # strict=True fails loudly on the silent-no-op shape: post !703 the
    # kernels detect NZ solely by the format tag, so a no-op cast would fake
    # ND coverage while the caller's weight_nz says True (the kernels still
    # run correctly on the mistagged ND tensor -- the failure is coverage,
    # not correctness). strict=True is for coverage-sensitive callers
    # (nd2nz_or_skip); the default keeps the historical permissive behavior
    # for the model weight-load paths (llama/qwen3_moe/...): those would
    # otherwise crash at load time on containers where the cast no-ops.
    # Failure inventory (when matrix_nd2nz(strict=True) fails and what you
    # will see):
    #   1. te/tbe not importable (PYTHONPATH stripped the CANN python dirs):
    #      RuntimeError AclSetCompileopt ... 500001 raised AT the cast.
    #   2. torch_npu >= 2.10.post7 casting a reshape/transpose view: deferred
    #      EZ3002 "TransData groups should be greater than 1" popping at the
    #      next unrelated H2D copy (misleading stack).
    #   3. npu_format_cast silently no-ops (returns input, tag stays ND):
    #      this RuntimeError right here.
    if strict and not is_nz_format(out):
        raise RuntimeError(
            "matrix_nd2nz unavailable: npu_format_cast silently no-oped (FRACTAL_NZ tag"
            " did not land) -- see the failure inventory in weight_utils.matrix_nd2nz"
        )
    return out


def is_nz_format(tensor):
    """Whether the tensor actually carries the ACL FRACTAL_NZ format tag.

    Some containers' npu_format_cast silently no-ops (returns the input
    unchanged, tag stays ND); post !703 the kernels detect NZ solely by
    this tag, so an untagged "NZ" case would silently exercise ND."""
    return torch_npu.get_npu_format(tensor) == ACL_FORMAT_FRACTAL_NZ


# One-shot NPU SoC-name probe. Cached per process so a whole pytest session
# queries the driver once. torch_npu itself gates its test suite on this name
# (torch_npu/testing/common_utils.py's SupportedDevices), so the string is the
# stable cross-version contract: 'Ascend910_9382', 'Ascend950PR_9599', ...
_npu_soc_name: str | None = None
_npu_soc_name_probed = False


def npu_soc_name() -> str | None:
    """Current visible NPU's SoC name (e.g. 'Ascend910_9382'), or None.

    None means the driver query itself failed (deviceless container, broken
    runtime). Callers treat None as "do not skip": an unidentified SoC must
    surface the test's real result, not silently swallow it."""
    global _npu_soc_name_probed, _npu_soc_name
    if not _npu_soc_name_probed:
        _npu_soc_name_probed = True
        try:
            _npu_soc_name = torch_npu.npu.get_device_name(0)
        except Exception as e:  # environmental by construction; cache the failure
            first_line = str(e).strip().splitlines()
            reason = f"{type(e).__name__}: {first_line[0]}" if first_line else type(e).__name__
            print(f"npu_soc_name: device-name query failed ({reason}); SoC-aware skips stay inactive")
    return _npu_soc_name


def int4_matmul_skip_reason() -> str | None:
    """Why the INT4 matmul/group_matmul kernels cannot run here, or None.

    A5 (Ascend950*, dav_3510 / __NPU_ARCH__ 3510): CANN's LoadData 2dv2 rejects
    int4b_t, so the int4 kernel TUs compile empty and CMake compiles the host
    INT4 dispatch out (XLITE_DISABLE_INT4_MATMUL) — an INT4 request fails with
    RuntimeError "... not supported!" instead of running. Bound to the exact
    Ascend950 prefix (the CMake gate's own SOC_VERSION match) so no other
    platform's genuine failure can be swallowed. The way back is the A5-native
    4-bit load path (issue #47 T5).
    """
    soc = npu_soc_name()
    if soc is not None and soc.startswith("Ascend950"):
        return (
            f"SoC {soc}: A5 (dav_3510) cube rejects int4b_t loads, so the int4 "
            "matmul/group_matmul kernels and their host dispatch are compiled out "
            "(XLITE_DISABLE_INT4_MATMUL) and INT4 requests fail fast with "
            "'not supported' (issue #47; restore via the T5 A5-native 4-bit load path)"
        )
    return None


def require_nz_format(tensor, context):
    """Verify the tag right after an NZ cast; report the skip loudly otherwise.

    Composes the is_nz_format probe with the one shared SKIPPED notice for the
    tests/kernels NZ cases: when npu_format_cast silently no-oped (tag stays
    ND) the case would exercise the ND path and read green without covering
    NZ, so callers pass their own print-style context label and use the
    return value to skip the case."""
    if is_nz_format(tensor):
        return True
    print(f"{context} SKIPPED: FRACTAL_NZ tag unavailable (npu_format_cast silent no-op) — would fake ND coverage")
    return False


# One-shot matrix_nd2nz availability sentinel. Two environment shapes leave
# an "NZ" case unable to actually cover NZ: npu_format_cast either silently
# no-ops (caught per case by is_nz_format) or, with the GE op-compile
# infrastructure missing (te/tbe not importable), raises RuntimeError
# (AclSetCompileopt ... error code 500001) for every dtype x option
# combination — before any tag probe could run. The sentinel probes that
# second shape lazily, once per process, with a dedicated small tensor whose
# only failure mode is environmental; per-case casts after a passing sentinel
# are deliberately NOT wrapped, so genuine non-compile exceptions still
# propagate.
_nd2nz_unavailable_reason: str | None = None
_nd2nz_probe_done = False


def _nd2nz_sentinel_reason():
    """Probe matrix_nd2nz availability once per process; None when it works."""
    global _nd2nz_probe_done, _nd2nz_unavailable_reason
    if not _nd2nz_probe_done:
        _nd2nz_probe_done = True
        try:
            matrix_nd2nz(torch.zeros(32, 32, dtype=torch.float16, device="npu"))
        except Exception as e:  # environment failure by construction; cache the reason
            first_line = str(e).strip().splitlines()
            _nd2nz_unavailable_reason = f"{type(e).__name__}: {first_line[0]}" if first_line else type(e).__name__
    return _nd2nz_unavailable_reason


def nd2nz_or_skip(tensor, context):
    """Cast tensor to FRACTAL_NZ, or loudly report the skip and return None.

    Wraps the two NZ-unavailable shapes described at the sentinel above: a
    cached sentinel failure prints the environmental reason (so the test file
    does not crash at the cast line on a GE-less container), and the
    silent-no-op shape raises inside matrix_nd2nz (which fails loudly on the
    untagged result) -- caught here and reported as the same skip instead of
    crashing the case. Post !703 the kernels detect NZ solely by the tag
    of the tensor they actually receive, so either shape would otherwise
    fake ND coverage while weight_nz says True.

    Returns the tagged NZ tensor, or None when the case must be skipped (the
    SKIPPED notice has already been printed with the caller's context)."""
    reason = _nd2nz_sentinel_reason()
    if reason is not None:
        print(
            f"{context} SKIPPED: FRACTAL_NZ cast unavailable ({reason}) — skipping instead of crashing at npu_format_cast"
        )
        return None
    try:
        return matrix_nd2nz(tensor, strict=True)
    except RuntimeError as e:
        if "silently no-oped" not in str(e):
            raise  # a genuine cast failure -- crash loudly, not a skip shape
        print(f"{context} SKIPPED: FRACTAL_NZ tag unavailable (npu_format_cast silent no-op) — would fake ND coverage")
        return None


def load_tensor(path: str):
    data = torch.jit.load(path)
    return data.state_dict()["0"].to("npu")


def setup_logger():
    """init logger"""
    _logger = logging.getLogger(__name__)

    _logger.setLevel(logging.DEBUG)

    logfmt = "%(levelname)s %(asctime)s.%(msecs)03d %(filename)s:%(lineno)d] %(message)s"
    datefmt = "%m-%d %H:%M:%S"

    log_format = logging.Formatter(logfmt, datefmt=datefmt)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.flush = sys.stdout.flush
    console_handler.setFormatter(log_format)

    _logger.addHandler(console_handler)

    return _logger


logger = setup_logger()


class Disabledtqdm(tqdm):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs, disable=True)


def get_lock(model_name_or_path: str, cache_dir: str | None = None):
    lock_dir = cache_dir if cache_dir is not None else "/tmp"
    lock_file_name = model_name_or_path.replace("/", "-") + ".lock"
    lock = filelock.FileLock(os.path.join(lock_dir, lock_file_name))
    return lock


def _shared_pointers(tensors):
    ptrs = defaultdict(list)
    for k, v in tensors.items():
        ptrs[v.data_ptr()].append(k)
    failing = []
    for _, names in ptrs.items():
        if len(names) > 1:
            failing.append(names)
    return failing


def convert_bin_to_safetensor_file(
    pt_filename: str,
    sf_filename: str,
) -> None:
    loaded = torch.load(pt_filename, map_location="cpu")
    if "state_dict" in loaded:
        loaded = loaded["state_dict"]
    shared = _shared_pointers(loaded)
    for shared_weights in shared:
        for name in shared_weights[1:]:
            loaded.pop(name)

    # For tensors to be contiguous
    loaded = {k: v.contiguous() for k, v in loaded.items()}

    dirname = os.path.dirname(sf_filename)
    os.makedirs(dirname, exist_ok=True)
    save_file(loaded, sf_filename, metadata={"format": "pt"})

    # check file size
    sf_size = os.stat(sf_filename).st_size
    pt_size = os.stat(pt_filename).st_size
    if (sf_size - pt_size) / pt_size > 0.01:
        raise RuntimeError(f"""The file size different is more than 1%:
         - {sf_filename}: {sf_size}
         - {pt_filename}: {pt_size}
         """)

    # check if the tensors are the same
    reloaded = load_file(sf_filename)
    for k in loaded:
        pt_tensor = loaded[k]
        sf_tensor = reloaded[k]
        if not torch.equal(pt_tensor, sf_tensor):
            raise RuntimeError(f"The output tensors do not match for key {k}")


def prepare_hf_model_weights(
    model_name_or_path: str,
    cache_dir: str | None = None,
    use_safetensors: bool = False,
    fall_back_to_pt: bool = True,
    revision: str | None = None,
) -> tuple[str, list[str], bool]:
    # Download model weights from huggingface.
    is_local = os.path.isdir(model_name_or_path)
    if use_safetensors:
        allow_patterns = ["*.safetensors"]
    else:
        # Some quantized models use .pt files for storing the weights.
        allow_patterns = ["*.bin", "*.pt"]
    hf_folder = model_name_or_path
    if not is_local:
        # Use file lock to prevent multiple processes from
        # downloading the same model weights at the same time.
        with get_lock(model_name_or_path, cache_dir):
            hf_folder = snapshot_download(
                model_name_or_path,
                allow_patterns=allow_patterns,
                cache_dir=cache_dir,
                tqdm_class=Disabledtqdm,
                revision=revision,
            )
    hf_weights_files: list[str] = []
    for pattern in allow_patterns:
        hf_weights_files += glob.glob(os.path.join(hf_folder, pattern))
    if not use_safetensors:
        hf_weights_files = [x for x in hf_weights_files if not x.endswith("training_args.bin")]

    if len(hf_weights_files) == 0 and use_safetensors and fall_back_to_pt:
        out = prepare_hf_model_weights(
            model_name_or_path, cache_dir=cache_dir, use_safetensors=False, fall_back_to_pt=False, revision=revision
        )
    else:
        out = (hf_folder, hf_weights_files, use_safetensors)
    return out


def hf_model_weights_iterator(
    model_name_or_path: str,
    cache_dir: str | None = None,
    load_format: str = "auto",
    revision: str | None = None,
) -> Iterator[tuple[str, torch.Tensor]]:
    use_safetensors = False
    use_np_cache = False
    fall_back_to_pt = False
    if load_format == "auto":
        use_safetensors = True
        fall_back_to_pt = True
    elif load_format == "safetensors":
        use_safetensors = True
    elif load_format == "pt":
        pass
    elif load_format == "npcache":
        use_np_cache = True
    else:
        raise ValueError(f"Unknown load_format: {load_format}")

    hf_folder, hf_weights_files, use_safetensors = prepare_hf_model_weights(
        model_name_or_path,
        cache_dir=cache_dir,
        use_safetensors=use_safetensors,
        fall_back_to_pt=fall_back_to_pt,
        revision=revision,
    )

    if use_np_cache:
        # Currently np_cache only support *.bin checkpoints
        assert use_safetensors is False

        # Convert the model weights from torch tensors to numpy arrays for
        # faster loading.
        np_folder = os.path.join(hf_folder, "np")
        os.makedirs(np_folder, exist_ok=True)
        weight_names_file = os.path.join(np_folder, "weight_names.json")
        # Use file lock to prevent multiple processes from
        # dumping the same model weights to numpy at the same time.
        with get_lock(model_name_or_path, cache_dir):
            if not os.path.exists(weight_names_file):
                weight_names = []
                for bin_file in hf_weights_files:
                    state = torch.load(bin_file, map_location="cpu")
                    for name, param in state.items():
                        param_path = os.path.join(np_folder, name)

                        with os.fdopen(os.open(param_path, os.O_WRONLY, stat.S_IWUSR), "w") as f:
                            np.save(f, param.cpu().detach().numpy())
                        weight_names.append(name)
                with os.fdopen(os.open(weight_names_file, os.O_WRONLY, stat.S_IWUSR), "w") as f:
                    json.dump(weight_names, f)

        with open(weight_names_file) as f:
            weight_names = json.load(f)

        for name in weight_names:
            param_path = os.path.join(np_folder, name)
            with open(param_path, "rb") as f:
                param = np.load(f)
            yield name, torch.from_numpy(param)
    elif use_safetensors:
        for st_file in hf_weights_files:
            with safe_open(st_file, framework="pt") as f:
                # safe_open is not iterable (SIM118's autofix would break it).
                for name in f.keys():  # noqa: SIM118
                    param = f.get_slice(name)
                    yield name, param
    else:
        for bin_file in hf_weights_files:
            state = torch.load(bin_file, map_location="cpu")
            for name, param in state.items():
                yield name, param
            del state


def convert_pyslice_to_tensor(x: Any) -> torch.Tensor:
    """convert PySafeSlice object from safetensors to torch.Tensor

    PySafeSlice object supports indexing, which is done before loading the
    actual tensor and can reduce the amount of memory being read into the
    memory. However, it does not support more advanced functionalities
    like `.view()` or `.t()`. Therefore, if we need to modify the loaded
    tensor with these more complicated operators, we need to convert to
    tensor first.
    """
    if not isinstance(x, torch.Tensor):
        x = x[:]
    return x


def load_tensor_parallel_weights(
    param: torch.Tensor,
    loaded_weight: Any,  # `torch.Tensor` or `PySafeSlice`
    m: int,
    n: int,
    param_name: str,
    is_row_parallel: bool,
    is_transpose: bool,
    tp_rank: int,
    tp_size: int,
) -> None:
    """load tensor parallel weights"""
    m_shard = m
    n_shard = n
    if is_row_parallel:
        m_shard = m // tp_size
    else:
        n_shard = n // tp_size

    if is_row_parallel:
        start_idx = tp_rank * m_shard
        end_idx = (tp_rank + 1) * m_shard
        if is_transpose:
            loaded_weight_slice = loaded_weight[:, start_idx:end_idx]
        else:
            loaded_weight_slice = loaded_weight[start_idx:end_idx]
    else:
        start_idx = tp_rank * n_shard
        end_idx = (tp_rank + 1) * n_shard
        if is_transpose:
            loaded_weight_slice = loaded_weight[start_idx:end_idx]
        else:
            loaded_weight_slice = loaded_weight[:, start_idx:end_idx]

    loaded_weight_slice = convert_pyslice_to_tensor(loaded_weight_slice)
    if param.shape != loaded_weight_slice.shape:
        logger.warning(
            "%s model shape(%s) mismatch checkpoint shape(%s)", param_name, param.shape, loaded_weight_slice.shape
        )

    if is_row_parallel:
        if is_transpose:
            param.data[:, : loaded_weight_slice.shape[1]].copy_(loaded_weight_slice)
        else:
            param.data[: loaded_weight_slice.shape[0]].copy_(loaded_weight_slice)
    else:
        if is_transpose:
            param.data[: loaded_weight_slice.shape[0]].copy_(loaded_weight_slice)
        else:
            param.data[:, : loaded_weight_slice.shape[1]].copy_(loaded_weight_slice)
