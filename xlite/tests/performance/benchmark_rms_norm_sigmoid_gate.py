# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
"""Compare fused KDA output postprocessing with the existing two-kernel path.

Uses generated ACL launchers on the current torch stream. Graph replay timing
includes both old kernels, excludes input setup and avoids public binding syncs.
The standalone library must contain norm, sigmoid_gate_mul and the fused kernel.
"""

import argparse
import ctypes as C
import json
import statistics
from pathlib import Path

import torch
import torch_npu  # noqa: F401


class Kernels:
    def __init__(self, library, vector_cores):
        self.library = C.CDLL(str(Path(library).resolve()))
        self.vector_cores = vector_cores
        self.functions = {}
        for suffix in ("bfloat16_t", "float16_t"):
            fused = getattr(self.library, f"aclrtlaunch_rms_norm_sigmoid_gate_{suffix}")
            fused.argtypes = [C.c_uint32, C.c_void_p] + [C.c_void_p] * 4 + [C.c_uint64, C.c_uint32, C.c_float]
            norm = getattr(self.library, f"aclrtlaunch_norm_{suffix}")
            norm.argtypes = (
                [C.c_uint32, C.c_void_p]
                + [C.c_void_p] * 5
                + [C.c_uint32] * 2
                + [C.c_float, C.c_int]
                + [C.c_uint32] * 5
                + [C.c_bool, C.c_void_p, C.c_uint32, C.c_bool]
            )
            gate = getattr(self.library, f"aclrtlaunch_sigmoid_gate_mul_{suffix}")
            gate.argtypes = [C.c_uint32, C.c_void_p] + [C.c_void_p] * 4 + [C.c_uint32] * 3
            self.functions[suffix] = fused, norm, gate

    def calls(self, x, gate, weight, out, intermediate, head_dim=128, eps=1e-6):
        fused, norm, mul = self.functions["bfloat16_t" if x.dtype == torch.bfloat16 else "float16_t"]
        tokens, width = x.shape
        rows = tokens * (width // head_dim)
        tile_rows = min(32, 4096 // head_dim)
        rows_per_tile = 1 if rows <= 256 else (8 if rows <= 768 else tile_rows)
        blocks = min(self.vector_cores, (rows + rows_per_tile - 1) // rows_per_tile)

        def fused_call():
            if rows:
                status = fused(
                    blocks,
                    torch.npu.current_stream().npu_stream,
                    x.data_ptr(),
                    gate.data_ptr(),
                    weight.data_ptr(),
                    out.data_ptr(),
                    rows,
                    head_dim,
                    eps,
                )
                if status:
                    raise RuntimeError(f"fused launch failed: {status}")

        def split_call():
            if not rows:
                return
            stream = torch.npu.current_stream().npu_stream
            blocks = min(self.vector_cores, tokens)
            status = norm(
                blocks,
                stream,
                x.data_ptr(),
                None,
                weight.data_ptr(),
                None,
                intermediate.data_ptr(),
                tokens,
                head_dim,
                eps,
                0,
                width // head_dim,
                width,
                width,
                0,
                0,
                True,
                None,
                1,
                False,
            )
            if status:
                raise RuntimeError(f"norm launch failed: {status}")
            status = mul(
                blocks, stream, intermediate.data_ptr(), gate.data_ptr(), out.data_ptr(), None, tokens, width, width
            )
            if status:
                raise RuntimeError(f"gate launch failed: {status}")

        return fused_call, split_call


def check(kernels):
    count = 0
    for dtype in (torch.bfloat16, torch.float16):
        for dim in (64, 128, 256):
            for tokens, heads in ((0, 8), (1, 1), (1, 8), (7, 3), (33, 8), (97, 8), (129, 8), (2049, 8)):
                for inplace in (False, True):
                    xc = torch.randn(tokens, heads * dim, dtype=dtype)
                    gc = (torch.randn(tokens, heads * dim) * 4).to(dtype)
                    wc = torch.randn(dim, dtype=dtype)
                    if tokens and tokens % 2:
                        gc[0, ::2] = 30
                        gc[0, 1::2] = -30
                        xc[0, :dim] = 0
                    xf = xc.float().reshape(tokens, heads, dim)
                    ref = (
                        xf
                        * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-6)
                        * wc.float()
                        * gc.float().reshape(tokens, heads, dim).sigmoid()
                    )
                    ref = ref.reshape_as(xc).to(dtype)
                    x, g, w = [t.to("npu") for t in (xc, gc, wc)]
                    storage = torch.full((x.numel() + 32,), -33333, dtype=dtype, device="npu")
                    out = x if inplace else storage[16:-16].reshape_as(x)
                    intermediate = torch.empty_like(x)
                    torch.npu.synchronize()
                    fused, _ = kernels.calls(x, g, w, out, intermediate, dim)
                    fused()
                    torch.npu.synchronize()
                    torch.testing.assert_close(
                        out.cpu(), ref, rtol=1e-2 if dtype == torch.bfloat16 else 2e-3, atol=1e-5
                    )
                    assert not (out == -33333).any().item()
                    assert (storage[:16] == -33333).all().item()
                    assert (storage[-16:] == -33333).all().item()
                    count += 1
    print(json.dumps({"correctness_cases": count, "status": "passed"}), flush=True)
    graph_cases = 0
    for dtype in (torch.bfloat16, torch.float16):
        x = torch.zeros(129, 3 * 128, dtype=dtype, device="npu")
        g = torch.zeros_like(x)
        w = torch.randn(128, dtype=dtype, device="npu")
        out, intermediate = torch.empty_like(x), torch.empty_like(x)
        torch.npu.synchronize()
        fused, _ = kernels.calls(x, g, w, out, intermediate, eps=1e-3)
        graph = capture(fused, 1)
        for scale in (0.0, 0.01, 10.0):
            xc = (torch.randn(x.shape) * scale).to(dtype)
            gc = (torch.randn(g.shape) * 4).to(dtype)
            x.copy_(xc)
            g.copy_(gc)
            out.fill_(float("nan"))
            torch.npu.synchronize()
            graph.replay()
            torch.npu.synchronize()
            xf = xc.float().reshape(129, 3, 128)
            ref = (
                (
                    xf
                    * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-3)
                    * w.cpu().float()
                    * gc.float().reshape_as(xf).sigmoid()
                )
                .reshape_as(xc)
                .to(dtype)
            )
            torch.testing.assert_close(out.cpu(), ref, rtol=1e-2 if dtype == torch.bfloat16 else 2e-3, atol=1e-5)
            graph_cases += 1
    print(json.dumps({"graph_correctness_cases": graph_cases, "status": "passed"}), flush=True)


def capture(call, inner_repeat):
    for _ in range(3):
        call()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        for _ in range(inner_repeat):
            call()
    return graph


def measure(graph, repetitions, inner_repeat):
    for _ in range(3):
        graph.replay()
    torch.npu.synchronize()
    samples = []
    for _ in range(repetitions):
        begin, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        begin.record()
        graph.replay()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end) * 1000 / inner_repeat)
    return statistics.median(samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True)
    parser.add_argument("--vector-cores", type=int, default=40)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--lengths", nargs="+", type=int, default=[4096, 8192, 16384, 65536])
    parser.add_argument("--repetitions", type=int, default=20)
    parser.add_argument(
        "--inner-repeat",
        type=int,
        default=128,
        help="Calls inside each graph; amortizes CPU graph submission/event gaps",
    )
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--native-source", help="Optional vllm-ascend source for fused native postprocessing")
    args = parser.parse_args()
    if args.inner_repeat < 1 or args.repetitions < 1:
        parser.error("inner-repeat and repetitions must be positive")
    if args.heads < 1 or any(tokens < 1 for tokens in args.lengths):
        parser.error("heads and benchmark lengths must be positive; zero-token correctness is checked separately")
    torch.npu.set_device(0)
    torch.manual_seed(20261204)
    kernels = Kernels(args.library, args.vector_cores)
    check(kernels)
    if args.check_only:
        return
    native = None
    if args.native_source:
        import sys

        sys.path.insert(0, args.native_source)
        from vllm_ascend.ops.triton.kda.kda import rms_norm_gated

        native = rms_norm_gated
    for tokens in args.lengths:
        shape = (tokens, args.heads * 128)
        x, gate = [torch.randn(shape, dtype=torch.bfloat16, device="npu") for _ in range(2)]
        weight = torch.randn(128, dtype=x.dtype, device="npu")
        output, intermediate = torch.empty_like(x), torch.empty_like(x)
        fused, split = kernels.calls(x, gate, weight, output, intermediate)
        # Direct ACL launchers bypass torch's host task queue. Finish input
        # initialization before launching them, and materialize the old output
        # before another launcher can overwrite its storage.
        torch.npu.synchronize()
        split()
        torch.npu.synchronize()
        old_output = output.cpu()
        fused()
        torch.npu.synchronize()
        fused_output = output.cpu()
        torch.testing.assert_close(fused_output, old_output, rtol=2e-2, atol=1e-4)
        graphs = {"fused": capture(fused, args.inner_repeat), "split": capture(split, args.inner_repeat)}
        if native:
            native_out = torch.empty_like(x).reshape(tokens, args.heads, 128)

            def native_call(x=x, gate=gate, weight=weight, native_out=native_out, tokens=tokens):
                return native(
                    x.reshape(tokens, args.heads, 128),
                    gate.reshape(tokens, args.heads, 128),
                    weight,
                    None,
                    activation="sigmoid",
                    eps=1e-6,
                    out=native_out,
                )

            native_call()
            torch.npu.synchronize()
            torch.testing.assert_close(fused_output.reshape_as(native_out), native_out.cpu(), rtol=1e-2, atol=1e-5)
            graphs["native"] = capture(native_call, args.inner_repeat)
        times = {name: [] for name in graphs}
        order = list(graphs) + list(reversed(graphs))
        for name in order:
            times[name].append(measure(graphs[name], args.repetitions, args.inner_repeat))
        result = {name + "_us": statistics.median(values) for name, values in times.items()}
        result.update(
            tokens=tokens,
            heads=args.heads,
            inner_repeat=args.inner_repeat,
            speedup=result["split_us"] / result["fused_us"],
            latency_reduction=1 - result["fused_us"] / result["split_us"],
        )
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
