"""GLM BF16 prefill score-bank boundaries and packed top-k correctness."""

import pytest
import torch
import torch_npu  # noqa: F401

from xlite._C import indexer_topk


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
