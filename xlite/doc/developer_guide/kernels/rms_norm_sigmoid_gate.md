# rms_norm_sigmoid_gate

Computes per-head RMSNorm and the elementwise sigmoid output gate in one AIV
kernel:

```text
out[t,h,d] = input[t,h,d]
             / sqrt(mean_d(input[t,h,d]^2) + eps)
             * weight[d] * sigmoid(gate[t,h,d])
```

## Interface

Python: `rms_norm_sigmoid_gate(rt, in_, gate, weight, out, head_dim, norm_eps=1e-6)`.
C++: `XliteOpRmsNormSigmoidGate`.

| Argument | Shape / type | Contract |
| --- | --- | --- |
| input, gate, output | `[T, H*D]`, BF16 or FP16 | Dense ND, matching shape and dtype |
| weight | `[D]`, same dtype | Shared by all token/head rows |
| head_dim | Integer | 64, 128 or 256 |
| norm_eps | Float | Finite and positive |

The public binding requires all tensors on the runtime's NPU. Empty token
batches do not launch a kernel. Output may alias input exactly. Arbitrary
overlapping views are unsupported. Gate broadcasting, bias and residual
addition are not part of this operator.

## Implementation

Each logical row is one `(token, head)` pair. No reduction or synchronization
across heads is needed. Prefill tiles contain up to 32 rows, limited to 4096
elements (16 rows for D=256). Small batches use 1- or 8-row tiles to distribute
work over the vector cores. Supported device channels are C220 and C310 vector.

Inputs and weights are converted to FP32 in UB. The kernel squares the input,
folds each head into 64 lanes, and reduces the tile's rows with WholeReduceSum.
It broadcasts denominators with Brcb, avoiding per-head scalar GetValue calls.
Normalization, affine multiplication and the sigmoid gate stay in FP32. Only
the final output is rounded to the input dtype.

Input and output DMA use two slots. V/MTE2 events protect input slot reuse;
MTE3/V events protect output slot reuse. The FP32 compute buffers are shared
between iterations, with explicit vector barriers. All UB offsets are constexpr
and statically checked against UB_SIZE. At D=128, the buffers occupy 100864
bytes on C220: 49152 bytes for DMA slots, 49152 bytes for three FP32 tiles,
512 bytes for phase padding, and 2048 bytes for weights/statistics/broadcasts.
No GM workspace is required.

## KDA integration and timing boundary

`XModel::ForwardAttnLinearKda` calls this operator after either the prefill or
decode KDA core and before output projection. It replaces the separate RMSNorm
and SigmoidGateMul launches and removes the full-sized `normed` intermediate.
The existing general-purpose operators retain their APIs and other callers.

For an activation of S bytes, the output postprocessing's logical GM traffic
changes from 5S to 3S, excluding the small shared weight. Actual HBM traffic
depends on caching. This postprocessing lies outside the ChunkKDA operator
benchmark; its improvement must not be reported as a measured TTFT improvement.
The previous two-kernel path rounds the intermediate norm output to BF16/FP16;
the fused path rounds only once, so validation uses an FP32 oracle rather than
requiring bit identity with the old result.

## Validation

Correctness tests: `tests/kernels/test_rms_norm_sigmoid_gate.py`. They cover
both dtypes, all supported head dimensions, empty batches, small decode and
prefill batches, tile tails, output guards, in-place output, zero input,
saturated gates and invalid host arguments.

Performance tool: `tests/performance/benchmark_rms_norm_sigmoid_gate.py`. Supply
a standalone AscendC library containing both dtype variants of `norm`,
`sigmoid_gate_mul` and `rms_norm_sigmoid_gate`. It checks 96 configurations
against FP32 CPU computation and times graph replay of the old and fused
paths on the same stream, using forward/reverse order. Each graph contains
128 calls to amortize host submission and event gaps; the reported time is
divided by 128. Optional
`--native-source` compares against vLLM-Ascend's fused output postprocessing.

```bash
python -m pytest -q tests/kernels/test_rms_norm_sigmoid_gate.py
python tests/performance/benchmark_rms_norm_sigmoid_gate.py \
  --library /path/to/librmsgate.so --vector-cores 40 --heads 8
```

## Measured validation (2026-12-04)

The standalone six-kernel library compiled on blueMc's two Ascend 910B4-1
devices with CANN 9.2.1 and torch/torch_npu 2.10. Each card passed 96 CPU FP32
reference configurations and 6 graph replay configurations. The changed host
operator and binding functions also passed syntax-only compilation against the
real XLite declarations, Torch/CANN headers and generated launchers. The final
formatted source was rebuilt in a fresh directory and rechecked on both cards.
The complete XLite library, public-binding pytest and model TTFT were not tested.

BF16, 8 local heads, D=128; medians over two cards and two graph sizes:

| Tokens | Previous two kernels (us) | Fused kernel (us) | Speedup |
| --- | --- | --- | --- |
| 4,096 | 126.29 | 31.86 | 3.96x |
| 8,192 | 241.07 | 60.57 | 3.98x |
| 16,384 | 515.28 | 118.31 | 4.36x |
| 65,536 | 2189.82 | 464.25 | 4.72x |

Each timing round uses 20 samples and forward/reverse path order. Comparing
128 versus 256 calls per graph changed fused timings by at most 0.39% and
the old path by at most 1.00%. These numbers describe output postprocessing
only. In addition to removing the intermediate GM round trip, the fused kernel
batches the reductions instead of taking per-head scalar round trips.
