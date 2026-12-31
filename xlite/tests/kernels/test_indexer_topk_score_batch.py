"""GLM BF16 prefill score-bank boundaries and packed top-k correctness."""

import pytest
import torch
import torch_npu  # noqa: F401

from xlite._C import indexer_topk, plan_indexer_query_rows

XLITE_COVERAGE_KERNEL_PREFIXES = ("indexer_topk_",)


@pytest.mark.parametrize("query_len", [1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 23, 24, 25])
@pytest.mark.parametrize("block_size,prefix,relu,split", [(32, 8191, 0, 0), (128, 2047, 1, 0), (32, 16383, 0, 1)])
def test_glm_prefill_score_batch(runtime, query_len, block_size, prefix, relu, split):
    pages = ((prefix + query_len) // 4 + block_size - 1) // block_size
    q = torch.randn(query_len, 32, 128, dtype=torch.bfloat16) * 0.1
    weights = torch.randn(query_len, 32, dtype=torch.bfloat16) * 0.1
    cache = torch.randn(pages, block_size, 128, dtype=torch.bfloat16) * 0.1
    table = torch.randperm(pages, dtype=torch.int64).int().unsqueeze(0)
    starts = torch.tensor([0], dtype=torch.int32)
    lens = torch.tensor([query_len], dtype=torch.int32)
    cached = torch.tensor([prefix], dtype=torch.int32)
    output = torch.full((query_len, 2176), -12345, dtype=torch.int32)
    torch.npu.synchronize()

    def run():
        indexer_topk(
            runtime,
            q,
            cache,
            weights,
            output,
            starts,
            lens,
            cached,
            table,
            32,
            128,
            block_size,
            1,
            512,
            compress_ratio=4,
            kv_split=split,
            q_tile=24,
            pack_tail=1,
            relu_qk=relu,
        )

    run()
    first = output.cpu()
    run()
    assert torch.equal(first, output.cpu())
    assert torch.all(first[:, 2051:] == -1)

    qc, wc, kc, tc = [x.cpu() for x in (q, weights, cache, table)]
    for row in sorted({0, query_len // 2, query_len - 1}):
        # A one-query task bypasses score batching and provides a bitwise oracle
        # using the original GEMM/write path with the same causal position.
        reference = torch.empty((1, 2176), dtype=torch.int32)
        one = torch.tensor([1], dtype=torch.int32)
        row_cached = torch.tensor([prefix + row], dtype=torch.int32)
        torch.npu.synchronize()
        indexer_topk(
            runtime,
            q[row : row + 1],
            cache,
            weights[row : row + 1],
            reference,
            starts,
            one,
            row_cached,
            table,
            32,
            128,
            block_size,
            1,
            512,
            compress_ratio=4,
            kv_split=split,
            q_tile=24,
            pack_tail=1,
            relu_qk=relu,
        )
        assert torch.equal(first[row], reference.cpu()[0])
        visible = prefix + row + 1
        pool_count = visible // 4
        logical = torch.arange(pool_count, device="cpu")
        keys = kc[tc[0, logical // block_size].long(), logical % block_size].float()
        qk = qc[row].float() @ keys.T
        if relu:
            qk = qk.relu()
        scores = (qk.bfloat16().float() * wc[row].float()[:, None]).sum(0)
        ids = first[row, :2051].long()
        selected = ids[(ids >= 0) & (ids < pool_count * 4)]
        pools = (selected // 4).unique()
        expected_count = min(512, pool_count)
        assert pools.numel() == expected_count
        assert selected.numel() == expected_count * 4
        if expected_count:
            target = scores.topk(expected_count).values.sum()
            regret = (target - scores[pools].sum()) / target.abs().clamp_min(1e-8)
            assert regret < 0.025
        tail = ids[(ids >= pool_count * 4) & (ids < visible)]
        assert torch.equal(tail.sort().values, torch.arange(pool_count * 4, visible, device="cpu"))


@pytest.mark.parametrize("query_len", [5, 25])
@pytest.mark.parametrize("heads", [16, 32, 64])
@pytest.mark.parametrize(
    "block_size,prefix,split,pack_tail,relu,topk,cr",
    [
        # compact output with relu on: the old gate excluded pack_tail=0 && relu_qk=1
        (128, 2047, 0, 0, 1, 512, 4),
        # topK != 512 and kv_split: the old dense arm pinned topK == 512
        (32, 16383, 1, 0, 0, 2048, 4),
        # packed output with kpool=2: compressRatio is decoupled from the gate
        (128, 8190, 0, 1, 1, 512, 2),
    ],
)
def test_score_batch_gate_relaxed(runtime, query_len, heads, block_size, prefix, split, pack_tail, relu, topk, cr):
    """The batched score write is a pure shape gate (bf16 && queryLen>1; the
    heads<=64/headDim<=128 caps are host-validated); packTail/topK/reluQk/compressRatio
    no longer route it. Every arm here was on the per-row path before the gate was
    relaxed. Oracle: multi-query rows must match one-query runs (per-row path)
    bitwise, plus the generic-kpool pool-selection reference."""
    kpool = cr if pack_tail else 0
    out_width = topk * kpool + kpool - 1 if pack_tail else topk
    out_stride = ((out_width + 127) // 128) * 128 if pack_tail else topk
    pool_rows = (prefix + query_len) // cr + 1
    pages = (pool_rows + block_size - 1) // block_size
    q = torch.randn(query_len, heads, 128, dtype=torch.bfloat16) * 0.1
    weights = torch.randn(query_len, heads, dtype=torch.bfloat16) * 0.1
    cache = torch.randn(pages, block_size, 128, dtype=torch.bfloat16) * 0.1
    table = torch.randperm(pages, dtype=torch.int64).int().unsqueeze(0)
    starts = torch.tensor([0], dtype=torch.int32)
    lens = torch.tensor([query_len], dtype=torch.int32)
    cached = torch.tensor([prefix], dtype=torch.int32)
    output = torch.full((query_len, out_stride), -12345, dtype=torch.int32)
    torch.npu.synchronize()

    def run():
        indexer_topk(
            runtime,
            q,
            cache,
            weights,
            output,
            starts,
            lens,
            cached,
            table,
            heads,
            128,
            block_size,
            1,
            topk,
            compress_ratio=cr,
            kv_split=split,
            q_tile=24,
            pack_tail=pack_tail,
            relu_qk=relu,
        )

    run()
    first = output.cpu()
    run()
    assert torch.equal(first, output.cpu())
    if pack_tail:
        assert torch.all(first[:, out_width:] == -1)

    qc, wc, kc, tc = [x.cpu() for x in (q, weights, cache, table)]
    for row in sorted({0, query_len // 2, query_len - 1}):
        # A one-query task bypasses score batching and provides a bitwise oracle
        # using the original GEMM/write path with the same causal position.
        reference = torch.full((1, out_stride), -12345, dtype=torch.int32)
        one = torch.tensor([1], dtype=torch.int32)
        row_cached = torch.tensor([prefix + row], dtype=torch.int32)
        torch.npu.synchronize()
        indexer_topk(
            runtime,
            q[row : row + 1],
            cache,
            weights[row : row + 1],
            reference,
            starts,
            one,
            row_cached,
            table,
            heads,
            128,
            block_size,
            1,
            topk,
            compress_ratio=cr,
            kv_split=split,
            q_tile=24,
            pack_tail=pack_tail,
            relu_qk=relu,
        )
        assert torch.equal(first[row], reference.cpu()[0])
        visible = prefix + row + 1
        pool_count = visible // cr
        logical = torch.arange(pool_count, device="cpu")
        keys = kc[tc[0, logical // block_size].long(), logical % block_size].float()
        qk = qc[row].float() @ keys.T
        if relu:
            qk = qk.relu()
        scores = (qk.bfloat16().float() * wc[row].float()[:, None]).sum(0)
        ids = first[row, :out_width].long()
        limit = pool_count * cr if pack_tail else pool_count
        selected = ids[(ids >= 0) & (ids < limit)]
        pools = (selected // cr).unique() if pack_tail else selected.unique()
        expected_count = min(topk, pool_count)
        assert pools.numel() == expected_count
        assert selected.numel() == expected_count * (cr if pack_tail else 1)
        if expected_count:
            target = scores.topk(expected_count).values.sum()
            regret = (target - scores[pools].sum()) / target.abs().clamp_min(1e-8)
            assert regret < 0.025
        if pack_tail:
            tail = ids[(ids >= pool_count * cr) & (ids < visible)]
            assert torch.equal(tail.sort().values, torch.arange(pool_count * cr, visible, device="cpu"))


def test_glm_score_batch_mixed_requests(runtime):
    lengths = [25, 1, 9, 3]
    prefixes = [16383, 8191, 2047, 57341]
    pages = (max(p + n for p, n in zip(prefixes, lengths)) // 4 + 31) // 32
    total = sum(lengths)
    q = torch.randn(total, 32, 128, dtype=torch.bfloat16) * 0.1
    weights = torch.randn(total, 32, dtype=torch.bfloat16) * 0.1
    cache = torch.randn(4 * pages, 32, 128, dtype=torch.bfloat16) * 0.1
    table = torch.randperm(4 * pages).int().reshape(4, pages)
    starts = torch.tensor([0, 25, 26, 35], dtype=torch.int32)
    lens = torch.tensor(lengths, dtype=torch.int32)
    cached = torch.tensor(prefixes, dtype=torch.int32)
    out = torch.empty(total, 2176, dtype=torch.int32)
    torch.npu.synchronize()
    indexer_topk(
        runtime,
        q,
        cache,
        weights,
        out,
        starts,
        lens,
        cached,
        table,
        32,
        128,
        32,
        4,
        512,
        compress_ratio=4,
        kv_split=0,
        q_tile=24,
        pack_tail=1,
        relu_qk=0,
    )
    actual = out.cpu()
    offset = 0
    for request, length in enumerate(lengths):
        for local in range(length):
            row = offset + local
            ref = torch.empty(1, 2176, dtype=torch.int32)
            zero = torch.tensor([0], dtype=torch.int32)
            one = torch.tensor([1], dtype=torch.int32)
            prefix = torch.tensor([prefixes[request] + local], dtype=torch.int32)
            torch.npu.synchronize()
            indexer_topk(
                runtime,
                q[row : row + 1],
                cache,
                weights[row : row + 1],
                ref,
                zero,
                one,
                prefix,
                table[request : request + 1],
                32,
                128,
                32,
                1,
                512,
                compress_ratio=4,
                kv_split=0,
                q_tile=24,
                pack_tail=1,
                relu_qk=0,
            )
            assert torch.equal(actual[row], ref.cpu()[0])
        offset += length


class TestPlanIndexerQueryRows:
    """Host cost-balanced query-row boundaries for GLM Indexer TP sharding."""

    @staticmethod
    def plan(lens, cached_lens, ranks, pool=4):
        bounds = plan_indexer_query_rows(
            lens=torch.tensor(lens, dtype=torch.int64, device="cpu"),
            cached_lens=torch.tensor(cached_lens, dtype=torch.int64, device="cpu"),
            ranks=ranks,
            pool=pool,
        )
        assert isinstance(bounds, torch.Tensor)
        assert bounds.device.type == "cpu" and bounds.dtype == torch.int64
        return bounds.tolist()

    def test_invalid_geometry_and_row_bounds(self):
        lens, cached = [1024, 1024], [40000, 40000]
        assert self.plan(lens, cached, 1) == []
        assert self.plan(lens, cached, 9) == []
        assert self.plan(lens, cached, 2, pool=0) == []
        assert self.plan(lens, [40000], 2) == []
        # Fewer than 1024 rows per rank on average.
        assert self.plan([1023, 1024], cached, 2) == []
        # The uint64 row total must fit the uint32 boundary representation.
        assert self.plan([0xFFFFFFFF, 1], [0, 0], 2) == []

    @pytest.mark.parametrize("ranks", [2, 3, 4, 5, 6, 7, 8])
    def test_rank_scaled_tp_rows(self, ranks):
        rows = max(4096, 1024 * ranks)
        bounds = self.plan([rows], [40000], ranks)
        assert len(bounds) == ranks + 1 and bounds[0] == 0 and bounds[-1] == rows
        assert all(right > left for left, right in zip(bounds, bounds[1:]))

    def test_pooled_work_threshold(self):
        # Both cases meet the row threshold; only the second reaches 16 Mi
        # accumulated pooled-candidate work.
        assert self.plan([1024, 1024], [30000, 30000], 2) == []
        assert self.plan([1024, 1024], [40000, 40000], 2) == [0, 1023, 2048]

    def test_uniform_requests_balance_cumulative_cost(self):
        # Later tokens see more causal history, so equal row counts are not
        # equal cost; boundaries follow the cumulative cost quantiles.
        assert self.plan([1024] * 4, [16384] * 4, 4) == [0, 1023, 2047, 3071, 4096]

    def test_single_request_and_zero_length_requests(self):
        assert self.plan([4096], [16384], 2) == [0, 2161, 4096]
        assert self.plan([0, 2048, 0, 2048], [0, 16384, 0, 16384], 2) == [0, 2047, 4096]
        assert self.plan([2048, 0], [40000, 0], 2) == [0, 1036, 2048]

    def test_skewed_cost_split_is_used_within_cap(self):
        # The expensive first request gets fewer rows (1070), while the cheap
        # remainder still fits the 2x equal-row capacity cap.
        assert self.plan([2048, 2048], [32768, 0], 2) == [0, 1070, 4096]

    def test_extreme_skew_falls_back_to_uniform_rows(self):
        # Cost balancing would give the last rank more than cap=2*1024 rows;
        # the planner must fall back to uniform row boundaries.
        assert self.plan([1000, 3096], [100000, 0], 4) == [0, 1024, 2048, 3072, 4096]
