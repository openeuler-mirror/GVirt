# Hybrid MTP recurrent state contract

The paired GVirt/vllm-ascend `mtp` branches use this contract as their active
integration design. A separate accepted-state/2D-table experiment is not a
drop-in replacement for this Python adapter. Do not mix its C++ artifacts with
these branches; this work does not modify or remove other experimental branches.

The Python adapter resolves scheduler metadata into ONE widened INT32 device
table per recurrent cache group, carried by the family `block_tables` slot
itself (no separate metadata fields). Buffers retain their addresses across
graph capture and replay. C++ and kernels consume addresses and column roles;
they do not interpret acceptance.

## 1. Acceptance and pages

`num_accepted_tokens` counts accepted drafts **plus one sampled token**, with
domain `[1, num_spec + 1]`. One is the neutral non-speculative value. The
converter subtracts one internally; callers must pass the original counts.
`spec_state_indices_tensor` has shape `[spec_rows, num_spec + 1]`: column j
stores the state after token j of the verify span. Page zero is null and must
never be read or written. Non-speculative rows use their live page in column
zero of the scheduler block table. Masked scatter preserves builder row order.

## 2. Widened mamba state table

`block_tables[1+g]` is `[rows >= B, C]` int32 with contiguous rows
(`stride == {C, 1}`). `C == 1` is the non-speculative live-page table. `C >= 5`
is the MTP layout (`W = C-4` snapshot columns, so
`C = 1 + num_spec+1 + 1 + 2`):

| Column | Content | Speculative row | Non-speculative row |
| --- | --- | --- | --- |
| `0` | SSM read page (resolved before each forward) | snapshot column `accepted - 1` | live page |
| `1..C-4` | per-span-token SSM snapshot write pages | token j writes column `1+j` | column 1 = live page; rest zero |
| `C-3` | conv page | live page | live page |
| `C-2` | conv readRow | `accepted - 1` | `0` |
| `C-1` | conv writeRows | `K-1+span-1` | `K-1` |

Rules: the adapter rewrites column 0 (and the snapshot columns) before every
forward via masked scatter; entries hold page ids where page zero is null.
Kernels: token `t` of span `[start, end)` writes column `1+(t-start)` while it
lies within `[1, C-4]` (zero = skip); the span-final token beyond those columns
commits to the column-0 page (this is exactly the `C == 1` legacy behavior for
long prefills). Column `C-3` is never a snapshot target: the conv rolling
window must stay on the live page, because under `mamba_cache_mode "none"`
the scheduler never promotes accepted pages, so a window that followed
`accepted - 1` would jump pages whenever acceptance varies between steps and
read stale or uninitialised conv history. Columns past the active span length
are never read, so stale capacity is safe. Rows may exceed B. `C` must be
fixed per deployment so addresses stay stable across graph capture.

## 3. Conv shift by one

Read `K-1` history rows from the live page (`C-3`) at
`[accepted-1, accepted-1+K-2]`, then stage the verify inputs after that
history. Outputs use the usual causal conv window. For speculative spans,
commit `new[i] = staged[i+1]` for `0 <= i < K+span-2`; write rows are
`[0, K+span-2)`. This drops staged row zero and retains candidate history
windows for the next acceptance: the next step reads `[accepted_next-1, ...]`
of the same live page, so the window never leaves the page regardless of how
acceptance varies. Non-speculative spans commit only the final `K-1` history
rows.

Each kernel task owns one sequence/channel tile throughout the span. It loads
the initial history before overwriting any row of that page. Single-token
spans have identical final-history and shift-by-one behavior.

## 4. Family order and idle ranks

`block_tables = [main_KV, mamba_0, ..., mamba_n, optional_kpool_tail]`.
The tail exists for compressed KDA kpool (`indexKpool > 1`). Linear layer p
uses group `p % nMambaTables`; full-attention layers get empty placeholders.
The adapter checks that metadata object identities follow this order. The
mamba slots carry the widened descriptors of section 2; replacing them must
preserve the tail: kpool consumes `blockTables.back()` independently. Losing
it can hang the device stream.

DP idle ranks can enter a real runtime. Their widened rows are all zero per
mamba group. These are null operations. Standalone dummy runtimes skip kernel
dispatch.

## 5. Pool capacity

Conv pools require at least `K-1+num_spec` rows per page; `K-1` rows alone
cannot hold verify-span history. Descriptor checks permit rows >= `K-1`, so
the allocator must provide this speculative margin. SSM pools provide
`num_spec+1` snapshot columns per speculative request. Pitched page storage is
allowed, but each page's rows/elements follow the native SD layout.

GLM5 passes the full native SD pool `[pages, rows, 3*localProj]` with
`state_layout=2`. Channel offsets are `0`, `localProj`, `2*localProj`, and
the row stride is `3*localProj`. The accepted read window and shifted writes
both use this row stride. This preserves native prefill to xlite decode/verify
handoff. Do not reinterpret the interleaved pool as three contiguous stream
segments. Layout 1 retains the standard `[pages, rows, channels]` contract.
Kpool tails are
FP32 `[tail_blocks, ring_rows, 2*index_head_dim]` with
`ring_rows >= indexKpool`, normally `indexKpool+num_spec`.

## 6. Deployment validation

Build GVirt/xlite against CANN 9.2.0 and deploy both its extension and
`libxlite.so`, then deploy the matching vllm-ascend sources. Target environment:
vLLM 0.32.0 (empty target), torch 2.10.0, torch_npu 2.10.0.post7.
Run `tests/kernels/gdn_prefill_paged.py`, the kpool chain test, and GLM5 KDA
tests on NPU before end-to-end validation. GLM-5.3-Flash w8a8 TP8 acceptance
uses eager MTP with num_spec=1, xlite graph enabled and full_mode=false.
Check startup without shims, accepted/drafts metrics, precision_short.py
(10 questions twice), and absence of Tracebacks. Hardware results must be
reported separately from source/static checks.
