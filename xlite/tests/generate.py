#!/usr/bin/python3
#
# Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# ===============================================================================
import json
import os
import random
import time
from argparse import ArgumentParser
from pathlib import Path
from typing import Literal

# expandable_segments lets the caching allocator reclaim the blocks freed by
# the weight-build w13 expert merge (w1+w3 -> w13); without it they stay
# stranded and the build OOMs. Both gate_run_v41_*.py scripts set this; the
# harness must match. Must be set before the first NPU allocation.
os.environ.setdefault("PYTORCH_NPU_ALLOC_CONF", "expandable_segments:True")

# V4.1 needs a marker after <｜Assistant｜> to begin generation: 128821
# (thinking_start) = thinking mode -- reasoning trace before the answer;
# 128822 (thinking_end) = chat mode -- answers directly. Default is
# thinking; XLITE_V41_THINKING=0 switches to chat for short-gen tests.
# Test-harness-only (gate_run / vllm-serve path unaffected).
_V41_THINKING = os.environ.get("XLITE_V41_THINKING", "1") != "0"
_V41_GEN_TOKEN = 128821 if _V41_THINKING else 128822  # thinking_start vs thinking_end

import torch  # noqa: E402  # PYTORCH_NPU_ALLOC_CONF above must precede the first NPU import
import torch.distributed as dist  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch_npu  # noqa: E402, F401
from transformers import AutoTokenizer  # noqa: E402


def sample(logits, temperature: float = 1.0):
    """
    Samples a token from the logits using temperature scaling.

    Args:
        logits (torch.Tensor): The logits tensor for token predictions.
        temperature (float, optional): Temperature for scaling logits. Defaults to 1.0.

    Returns:
        torch.Tensor: The sampled token.
    """
    logits = logits / max(temperature, 1e-5)
    probs = torch.softmax(logits, dim=-1)
    return probs.div_(torch.empty_like(probs).exponential_(1)).argmax(dim=-1)


def apply_qwen_chat_template(tokenizer, messages, model_type: str):
    """Apply Qwen chat template; disable thinking for Qwen3/3.5 short-gen tests."""
    kwargs = {"add_generation_prompt": True, "return_dict": False}
    if model_type in {"qwen3", "qwen3_moe", "qwen3_5", "qwen3_5_moe"}:
        kwargs["enable_thinking"] = False
    try:
        return tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking", None)
        return tokenizer.apply_chat_template(messages, **kwargs)


@torch.inference_mode()
def generate(
    model: nn.Module, prompt_tokens: list[list[int]], max_new_tokens: int, eos_id, temperature: float = 1.0
) -> tuple[list[list[int]], int]:
    """
    Generates new tokens based on the given prompt tokens using the specified model.

    Args:
        model (nn.Module): The model used for token generation.
        prompt_tokens (list[list[int]]): A list of lists containing the prompt tokens for each sequence.
        max_new_tokens (int): The maximum number of new tokens to generate.
        eos_id (int | list[int]): The end-of-sequence token ID, or a list of them.
        temperature (float, optional): The temperature value for sampling. Defaults to 1.0.

    Returns:
        list[list[int]]: A list of lists containing the generated tokens for each sequence.
    """
    eos_set = {eos_id} if isinstance(eos_id, int) else set(eos_id)

    prompt_lens = [len(t) for t in prompt_tokens]
    assert max(prompt_lens) <= model.max_seq_len, (
        f"Prompt length exceeds model maximum sequence length (max_seq_len={model.max_seq_len})"
    )
    total_len = min(model.max_seq_len, max_new_tokens + max(prompt_lens))
    tokens_cpu = torch.full((len(prompt_tokens), total_len), -1, dtype=torch.int32, device="cpu")
    for i, t in enumerate(prompt_tokens):
        tokens_cpu[i, : len(t)] = torch.tensor(t, dtype=torch.int32, device="cpu")
    prev_pos = 0
    finished = torch.tensor([False] * len(prompt_tokens), device="npu")
    prompt_mask = tokens_cpu != -1
    prompt_mask = prompt_mask.to("npu")
    tokens = tokens_cpu.to("npu")

    step = 0
    start = min(prompt_lens)
    for cur_pos in range(start, total_len):
        logits = model.forward(tokens[:, prev_pos:cur_pos], prev_pos)
        if temperature > 0:
            next_token = sample(logits, temperature)
        else:
            next_token = logits.argmax(dim=-1)
        next_token = torch.where(prompt_mask[:, cur_pos], tokens[:, cur_pos], next_token)
        tokens[:, cur_pos] = next_token
        is_eos = torch.zeros_like(next_token, dtype=torch.bool)
        for _e in eos_set:
            is_eos |= next_token == _e
        finished |= torch.logical_and(~prompt_mask[:, cur_pos], is_eos)
        prev_pos = cur_pos
        step = step + 1
        if finished.all():
            break
    completion_tokens = []
    for i, toks in enumerate(tokens.tolist()):
        toks = toks[prompt_lens[i] : prompt_lens[i] + max_new_tokens]
        cut = next((j for j, t in enumerate(toks) if t in eos_set), len(toks))
        toks = toks[:cut]
        completion_tokens.append(toks)
    return (completion_tokens, step)


def main(
    model_type: str,
    ckpt_path: str,
    config: str,
    input_file: str = "",
    mode: Literal["single", "interactive", "bench"] = "single",
    max_new_tokens: int = 100,
    temperature: float = 1.0,
    no_prefix: bool = False,
    bench_batch_size: int = 16,
    bench_iters: int = 4,
    bench_prompt_len: int = 2048,
    bench_new_tokens: int = 1024,
) -> None:
    """
    Main function to load the model and perform interactive or batch text generation.

    Args:
        ckpt_path (str): Path to the model checkpoint directory; should also contain the configuration ``config.json``.
        config (str): Path to the model configuration file.
        input_file (str, optional): Path to a file containing input prompts. Defaults to "".
        mode (Literal["single", "interactive", "bench"], optional): Generation mode. Defaults to "single".
        max_new_tokens (int, optional): Maximum number of new tokens to generate. Defaults to 100.
        temperature (float, optional): Temperature for sampling. Defaults to 1.0.
        no_prefix (bool, optional): Whether to skip adding prefix/suffix to prompts. Defaults to False.
        bench_batch_size (int, optional): Batch size for bench serve. Defaults to 16.
        bench_iters (int, optional): Number of iterations for bench serve. Defaults to 4.
        bench_prompt_len (int, optional): Length of prompts for bench serve. Defaults to 2048.
        bench_new_tokens (int, optional): Number of new tokens to generate for bench serve. Defaults to 1024.
    """
    if model_type == "deepseek_v3" or model_type == "deepseek_v32" or model_type == "glm5":
        from tests.models.deepseek_v3 import DeepSeek_V3 as Transformer
        from tests.models.deepseek_v3 import ModelArgs
    elif model_type == "glm5_next":
        from tests.models.glm5_next import GLM5Next as Transformer
        from tests.models.glm5_next import ModelArgs
    elif model_type == "deepseek_v4":
        from tests.models.deepseek_v4 import ModelArgs, Transformer
    elif model_type == "deepseek_v4_1":
        from tests.models.deepseek_v4_1 import ModelArgs, Transformer
    elif model_type == "llama":
        from tests.models.llama import Llama as Transformer
        from tests.models.llama import ModelArgs
    elif model_type == "qwen2":
        from tests.models.llama import Llama as Transformer
        from tests.models.qwen2 import Qwen2ModelArgs as ModelArgs
    elif model_type == "qwen3":
        from tests.models.llama import Llama as Transformer
        from tests.models.qwen3 import Qwen3ModelArgs as ModelArgs
    elif model_type == "qwen3_moe":
        from tests.models.qwen3_moe import ModelArgs
        from tests.models.qwen3_moe import Qwen3MoE as Transformer
    elif model_type == "qwen3_5":
        from tests.models.qwen3_5 import ModelArgs
        from tests.models.qwen3_5 import Qwen3_5 as Transformer
    elif model_type == "qwen3_5_moe":
        from tests.models.qwen3_5_moe import ModelArgs
        from tests.models.qwen3_5_moe import Qwen3_5MoE as Transformer
    elif model_type == "glm4_moe":
        from tests.models.glm4_moe import GLM4MoE as Transformer
        from tests.models.glm4_moe import ModelArgs
    elif model_type == "glm4_moe_flash":
        from tests.models.glm4_moe_lite import GLM4MoELite as Transformer
        from tests.models.glm4_moe_lite import ModelArgs
    elif model_type == "minimax_m2":
        from tests.models.glm4_moe import GLM4MoE as Transformer
        from tests.models.minimax_m2 import ModelArgs
    else:
        return

    world_size = int(os.getenv("WORLD_SIZE", "1"))
    rank = int(os.getenv("RANK", "0"))
    local_rank = int(os.getenv("LOCAL_RANK", "0"))
    if world_size > 1:
        dist.init_process_group("hccl")

    # DP deployment: world_size = tp_size * dp_size. tp_rank = rank % tp_size,
    # dp_rank = rank // tp_size (matches C++ XRuntime). Weights replicated across
    # DP groups, sharded within TP; each DP rank serves a disjoint prompt subset.
    # The C++ engine handles MoE DP AllGather/ReduceScatter; dense layers per-DP.
    dp_size = int(os.getenv("XLITE_DP_SIZE", "1"))
    assert world_size % dp_size == 0, f"WORLD_SIZE ({world_size}) must be divisible by XLITE_DP_SIZE ({dp_size})"
    # DP: xlite native (C++ engine MoE DP collectives). torch_npu: no DP
    # except deepseek_v4_1, whose Transformer routes dense collectives
    # through a TP-only group and MoE/engram reduce through the global group.
    _fb = os.getenv("FORWARD_BACKEND", "torch_npu")
    if dp_size > 1 and _fb != "xlite" and model_type != "deepseek_v4_1":
        raise NotImplementedError(
            f"XLITE_DP_SIZE>1 requires FORWARD_BACKEND=xlite (got {_fb!r}); torch_npu does not support DP."
        )
    tp_size = world_size // dp_size
    os.environ["XLITE_TP_SIZE"] = str(tp_size)
    dp_rank = rank // tp_size
    explicit_tp = os.getenv("XLITE_TP_SIZE")  # sanity-check if explicitly overridden
    if explicit_tp is not None and int(explicit_tp) != tp_size:
        raise ValueError(f"XLITE_TP_SIZE ({explicit_tp}) != world_size/dp_size ({tp_size})")
    if dp_size > 1 and mode == "interactive":
        raise NotImplementedError(
            "DP (XLITE_DP_SIZE>1) is not supported in interactive mode; "
            "use single/bench mode, or run DP groups as separate processes."
        )

    # DP subgroup: ranks sharing tp_rank across DP groups (dst=0 = dp_rank=0).
    # Kept narrow so gather_object runs only over the dp_size real DP ranks,
    # not the full world_size default group.
    if dp_size > 1 and world_size > 1:
        tp_rank = rank % tp_size
        dp_group_ranks = [g * tp_size + tp_rank for g in range(dp_size)]
        dist.new_group(ranks=dp_group_ranks)

    # DP: each DP group's root (tp_rank==0) prints its shard, prefixed [rankN]
    # so concurrent output stays readable; global summaries use _raw_print.
    # Non-DP: only rank 0 prints, as before.
    global print
    _raw_print = print  # unprefixed, for global summaries
    _is_dp_printer = (dp_size == 1 and rank == 0) or (dp_size > 1 and rank % tp_size == 0)
    if not _is_dp_printer:
        print = lambda *_, **__: None
    elif dp_size > 1:
        _rk = rank

        def _print(*a, **kw):
            _raw_print(f"[rank{_rk}]", *a, **kw)

        print = _print
    torch.npu.set_device(local_rank)
    torch.npu.config.allow_internal_format = True
    torch.set_num_threads(8)
    torch.manual_seed(965)
    with open(config) as f:
        config = json.load(f)
        config["config_path"] = Path(ckpt_path) / "config.json"
        if mode == "bench":
            config["max_batch_size"] = max(config.get("max_batch_size", 1), bench_batch_size)
            config["max_seq_len"] = max(config.get("max_seq_len", 1024), bench_prompt_len + bench_new_tokens)
        # Filter config to only ModelArgs fields to avoid TypeError from extra keys
        from dataclasses import fields as _dc_fields

        _valid_keys = {f.name for f in _dc_fields(ModelArgs)}
        args = ModelArgs(**{k: v for k, v in config.items() if k in _valid_keys})
    print(args)
    dtype = torch.float16 if args.dtype == "float16" else torch.bfloat16
    torch.set_default_dtype(dtype)
    with torch.device("npu"):
        model = Transformer(args)
    model.load_weights(ckpt_path)
    tokenizer = AutoTokenizer.from_pretrained(ckpt_path, trust_remote_code=True)
    completion_tokens, _ = generate(model, [tokenizer.encode("Warn up")], 2, -1, 1.0)
    tokenizer.decode(completion_tokens[0])

    import json as _json

    _eos_ids = [tokenizer.eos_token_id]
    try:
        _gc_path = os.path.join(ckpt_path, "generation_config.json")
        with open(_gc_path, encoding="utf-8") as _f:
            _gc = _json.load(_f)
        _gc_eos = _gc.get("eos_token_id")
        if isinstance(_gc_eos, list):
            _eos_ids = _gc_eos
        elif isinstance(_gc_eos, int):
            _eos_ids = [_gc_eos]
    except (FileNotFoundError, OSError, ValueError):
        pass
    eos_ids = _eos_ids

    if mode == "bench":
        vocab_size = getattr(tokenizer, "vocab_size", None)
        if vocab_size is None:
            try:
                vocab_size = len(tokenizer.get_vocab())
            except Exception:
                vocab_size = 200000

        eos_id = -1  # no eos token for bench, generate until bench_new_tokens

        if bench_prompt_len > model.max_seq_len:
            raise ValueError(f"bench_prompt_len ({bench_prompt_len}) > model.max_seq_len ({model.max_seq_len})")

        if bench_prompt_len + bench_new_tokens > model.max_seq_len:
            print(
                f"Warning: model.max_seq_len ({model.max_seq_len}) < prompt_len+new_tokens ("
                f"{bench_prompt_len + bench_new_tokens}), truncating max_new_tokens to fit"
            )
            effective_max_new_tokens = max(0, model.max_seq_len - bench_prompt_len)
        else:
            effective_max_new_tokens = bench_new_tokens

        def make_prompt():
            return [random.randrange(vocab_size) for _ in range(bench_prompt_len)]

        # DP: split bench_batch_size evenly so every DP rank gets the same local_bs
        # (uniform m for MoE DP AllGather); rank 0 reports aggregate (× dp_size).
        if dp_size > 1 and bench_batch_size % dp_size != 0:
            print(
                f"Warning: bench_batch_size ({bench_batch_size}) not divisible by dp_size "
                f"({dp_size}); rounding local batch down to {bench_batch_size // dp_size}"
            )
        local_bs = max(1, bench_batch_size // dp_size)

        print(
            f"Running bench: batch_size={bench_batch_size}"
            + (f" (={local_bs}/rank × {dp_size} DP)" if dp_size > 1 else "")
            + f", iters={bench_iters}, prompt_len={bench_prompt_len}, "
            f"decode={effective_max_new_tokens}"
        )
        for it in range(bench_iters):
            prompts = [make_prompt() for _ in range(local_bs)]
            s = time.monotonic_ns()
            completion_tokens_batch, step = generate(model, prompts, effective_max_new_tokens, eos_id, temperature)
            c = time.monotonic_ns()
            d = (c - s) / 1e6
            num_prefill = sum(len(p) for p in prompts)
            num_completion = sum(len(completion_tokens_batch[i]) for i in range(len(prompts)))
            agg_prefill = num_prefill * dp_size
            agg_completion = num_completion * dp_size
            print(
                f"Iter {it + 1}/{bench_iters}: prefilled {num_prefill}"
                + (f" (≈{agg_prefill} agg)" if dp_size > 1 else "")
                + f" | generated {num_completion}"
                + (f" (≈{agg_completion} agg)" if dp_size > 1 else "")
                + f" tokens in {d:.2f} ms. avg: {num_prefill / d * 1e3:.2f} | "
                f"{num_completion / d * 1e3:.2f} tokens/s"
                + (f" (≈{agg_completion / d * 1e3:.2f} agg tokens/s)" if dp_size > 1 else "")
                + f" @ {d / step:.2f} ms step bs: {len(prompts)}"
            )
    elif mode == "interactive":
        messages = []
        while True:
            if world_size == 1:
                prompt = input(">>> ")
            elif rank == 0:
                prompt = input(">>> ")
                objects = [prompt]
                dist.broadcast_object_list(objects, 0)
            else:
                objects = [None]
                dist.broadcast_object_list(objects, 0)
                prompt = objects[0]
            if prompt == "/exit":
                break
            elif prompt == "/clear":
                messages.clear()
                continue
            messages.append({"role": "user", "content": prompt})
            if model_type in {
                "deepseek_v3",
                "deepseek_v4",
                "deepseek_v4_1",
                "glm4_moe",
                "glm4_moe_flash",
                "glm5",
                "glm5_next",
                "minimax_m2",
            }:
                try:
                    prompt_tokens = tokenizer.apply_chat_template(
                        messages, add_generation_prompt=True, return_dict=False
                    )
                except (ValueError, TypeError):
                    # Tokenizer has no chat_template (e.g. DeepSeek-V4-Flash ckpt);
                    # see the single-mode fallback below for the rationale.
                    bos = tokenizer.bos_token_id
                    bos_list = [bos] if bos is not None else []
                    if model_type in {"deepseek_v3", "deepseek_v4", "deepseek_v4_1"}:
                        wrapped = "<｜User｜>" + prompt + "<｜Assistant｜>"
                        prompt_tokens = bos_list + tokenizer.encode(wrapped, add_special_tokens=False)
                        # V4.1 (reasoning model) EOSes immediately on the bare
                        # <｜Assistant｜> template: append a thinking_start token.
                        # The special id is hardcoded — convert_tokens_to_ids
                        # returns the BPE word 'think' (62589) instead.
                        if model_type == "deepseek_v4_1":
                            # thinking_start (128821) or thinking_end (128822,
                            # chat; XLITE_V41_THINKING=0) — see _V41_GEN_TOKEN.
                            prompt_tokens = prompt_tokens + [_V41_GEN_TOKEN]
                    else:
                        prompt_tokens = bos_list + tokenizer.encode(prompt)
            elif model_type == "llama":
                formatted_prompt = ""
                for message in messages:
                    if message["role"] == "user":
                        formatted_prompt += f"<s>[INST] {message['content']} [/INST]"
                    elif message["role"] == "assistant":
                        formatted_prompt += f" {message['content']} </s><s>[INST] "
                if formatted_prompt.endswith("<s>[INST] "):
                    formatted_prompt = formatted_prompt[:-8]
                formatted_prompt += " "
                prompt_tokens = tokenizer.encode(formatted_prompt)
            elif model_type in {"qwen2", "qwen3", "qwen3_moe", "qwen3_5", "qwen3_5_moe"}:
                prompt_tokens = apply_qwen_chat_template(tokenizer, messages, model_type)
            else:
                prompt_tokens = tokenizer.encode(prompt)
            completion_tokens, _ = generate(model, [prompt_tokens], max_new_tokens, eos_ids, temperature)
            completion = tokenizer.decode(completion_tokens[0], skip_special_tokens=True)
            completion = completion.replace("Ġ", " ").replace("Ċ", "\n").replace("▁", " ")
            print(completion)
            messages.append({"role": "assistant", "content": completion})
    else:
        if rank == 0:
            _raw_print("start to run")
        with open(input_file, encoding="utf-8") as file:
            data = json.load(file)

        def process_batch(batch, tokenizer, model, max_new_tokens, eos_token_id, temperature, no_prefix):
            if no_prefix:
                prompts_tokens_batch = [tokenizer.encode(item["query"]) for item in batch]
            elif model_type in {
                "deepseek_v3",
                "deepseek_v4",
                "deepseek_v4_1",
                "glm4_moe",
                "glm4_moe_flash",
                "glm5",
                "glm5_next",
                "minimax_m2",
            }:
                prompts_tokens_batch = []
                for item in batch:
                    try:
                        toks = tokenizer.apply_chat_template(
                            [{"role": "user", "content": item["query"]}], add_generation_prompt=True, return_dict=False
                        )
                    except (ValueError, TypeError):
                        # No chat_template: wrap DeepSeek-V3/V4 queries in <｜User｜>/<｜Assistant｜> delimiters.
                        bos = tokenizer.bos_token_id
                        bos_list = [bos] if bos is not None else []
                        if model_type in {"deepseek_v3", "deepseek_v4", "deepseek_v4_1"}:
                            wrapped = "<｜User｜>" + item["query"] + "<｜Assistant｜>"
                            toks = bos_list + tokenizer.encode(wrapped, add_special_tokens=False)
                            # V4.1 (reasoning model) EOSes immediately on the bare
                            # <｜Assistant｜> template: append a thinking_start token.
                            # The special id is hardcoded — convert_tokens_to_ids
                            # returns the BPE word 'think' (62589) instead.
                            if model_type == "deepseek_v4_1":
                                # thinking_start (128821) or thinking_end (128822,
                                # chat; XLITE_V41_THINKING=0) — see _V41_GEN_TOKEN.
                                toks = toks + [_V41_GEN_TOKEN]
                        else:
                            toks = bos_list + tokenizer.encode(item["query"])
                    prompts_tokens_batch.append(toks)
            elif model_type == "llama":
                prompts_tokens_batch = [tokenizer.encode(f"<s>[INST] {item['query']} [/INST] ") for item in batch]
            elif model_type in {"qwen2", "qwen3", "qwen3_moe", "qwen3_5", "qwen3_5_moe"}:
                prompts_tokens_batch = [
                    apply_qwen_chat_template(tokenizer, [{"role": "user", "content": item["query"]}], model_type)
                    for item in batch
                ]
            else:
                prompts_tokens_batch = [tokenizer.encode(item["query"]) for item in batch]

            s = time.monotonic_ns()
            completion_tokens_batch, step = generate(model, prompts_tokens_batch, max_new_tokens, eos_ids, temperature)
            c = time.monotonic_ns()
            d = (c - s) / 1e6

            completions_batch = tokenizer.batch_decode(completion_tokens_batch, skip_special_tokens=True)
            num = 0
            for idx, item in enumerate(batch):
                item["response"] = completions_batch[idx].replace("Ġ", " ").replace("Ċ", "\n").replace("▁", " ")
                num += len(completion_tokens_batch[idx]) + len(prompts_tokens_batch[idx]) - 1
            if dp_size > 1:
                stats = {"num": num, "d": d, "step": step, "bs": len(batch)}
                for item in batch:
                    item["_stats"] = stats
            else:
                for item in batch:
                    print(f"Query: {item['query']}")
                    print(f"Completion: {item['response']}")
                print(
                    f"generate {num} tokens take {d:.2f} ms. avg: {num / d * 1e3:.2f} tokens/s @ {d / step:.2f} ms bs: {len(batch)}"
                )
            return num, d, step

        # DP shard: round-robin striping so every DP rank serves a disjoint,
        # equal-sized slice (uniform m for MoE DP AllGather); the last rank is
        # padded with sentinels whose responses are dropped on gather.
        local_batch_size = args.max_batch_size
        if dp_size > 1:
            n = len(data)
            per_rank = (n + dp_size - 1) // dp_size
            local_data = []
            for i in range(per_rank):
                idx = i * dp_size + dp_rank
                if idx < n:
                    local_data.append(data[idx])
                else:
                    local_data.append({"query": "", "_pad": True})  # sentinel, dropped on gather
            dist.barrier()  # keep DP ranks lock-stepped per batch (identical m)
        else:
            local_data = data

        local_stats = []
        for i in range(0, len(local_data), local_batch_size):
            batch = local_data[i : i + local_batch_size]
            local_stats.append(
                process_batch(batch, tokenizer, model, max_new_tokens, tokenizer.eos_token_id, temperature, no_prefix)
            )
            if dp_size > 1:
                dist.barrier()

        if dp_size > 1:
            # Gather local_data back to rank 0 on the default group (torch_npu's
            # gather_object needs dst as a global rank, no group= on non-dst).
            # rank 0 picks the dp_rank=0 member of each DP group (global ranks
            # 0, tp_size, 2*tp_size, ...) — the real shards; TP ranks are replicas.
            gathered = [None] * world_size if rank == 0 else None
            dist.gather_object(local_data, object_gather_list=gathered if rank == 0 else None, dst=0)
            if rank == 0:
                merged = [None] * n
                for src_dp in range(dp_size):
                    src_global_rank = src_dp * tp_size  # dp_rank=0 of DP group src_dp
                    shard = gathered[src_global_rank]
                    for i, item in enumerate(shard):
                        idx = i * dp_size + src_dp
                        if idx < n:
                            merged[idx] = item
                data = merged
                for src_dp in range(dp_size):
                    shard = [it for it in merged[src_dp::dp_size] if it and not it.get("_pad")]
                    if not shard:
                        continue
                    _raw_print(f"----- [DP{src_dp}] (global rank {src_dp * tp_size}) -----")
                    for item in shard:
                        _raw_print(f"[DP{src_dp}] Query: {item['query']}")
                        _raw_print(f"[DP{src_dp}] Completion: {item['response']}")
                    seen = []
                    for item in shard:
                        s = item.get("_stats")
                        if s is not None and s not in seen:
                            seen.append(s)
                    for s in seen:
                        _raw_print(
                            f"[DP{src_dp}] generate {s['num']} tokens take {s['d']:.2f} ms. "
                            f"avg: {s['num'] / s['d'] * 1e3:.2f} tokens/s @ {s['d'] / s['step']:.2f} ms bs: {s['bs']}"
                        )
                    tot = sum(s["num"] for s in seen)
                    agg_d = max((s["d"] for s in seen), default=0.0)
                    agg_step = max((s["step"] for s in seen), default=1)
                    _raw_print(
                        f"[DP{src_dp}] total {tot} tokens, {len(shard)} queries "
                        f"(parallel {agg_d:.2f} ms, {tot / agg_d * 1e3:.2f} tokens/s @ {agg_d / agg_step:.2f} ms)"
                    )
            else:
                data = local_data
            if rank == 0:
                total_tokens = sum(s[0] for s in local_stats) * dp_size
                _raw_print(f"[DP] aggregate {total_tokens} tokens across {dp_size} DP ranks")
        else:
            data = local_data

        if rank == 0:
            for item in data:
                if isinstance(item, dict):
                    item.pop("_stats", None)
            with open(input_file, "w", encoding="utf-8") as file:
                json.dump(data, file, ensure_ascii=False, indent=4)
            _raw_print("The results have been written into the input_file.")

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    """
    Command-line interface for distributed text generation.

    Arguments:
        --ckpt-path (str): Path to the model checkpoint directory.
        --config (str): Path to the model configuration file.
        --input-file (str, optional): File containing prompts for batch processing.
        --interactive (bool, optional): Enable interactive mode for generating text.
        --max-new-tokens (int, optional): Maximum number of new tokens to generate. Defaults to 1000.
        --temperature (float, optional): Temperature for sampling. Defaults to 0.0.

    Raises:
        AssertionError: If neither input-file nor interactive mode is specified.
    """
    parser = ArgumentParser()
    parser.add_argument("--model", type=str, default="deepseek_v3")
    parser.add_argument("--ckpt-path", type=str, required=True)
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--input-file", type=str, default="")
    parser.add_argument("--mode", type=str, default="single", choices=["single", "interactive", "bench"])
    parser.add_argument("--max-new-tokens", type=int, default=1000)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--no-prefix", action="store_true")
    parser.add_argument("--bench-batch-size", type=int, default=16, help="Batch size/concurrency for bench serve")
    parser.add_argument("--bench-iters", type=int, default=4, help="Number of iterations for bench serve")
    parser.add_argument("--bench-prompt-len", type=int, default=2048, help="Prompt length (tokens) for bench serve")
    parser.add_argument("--bench-new-tokens", type=int, default=1024, help="New tokens to generate for bench serve")

    args = parser.parse_args()
    assert args.model in [
        "deepseek_v3",
        "deepseek_v32",
        "deepseek_v4",
        "deepseek_v4_1",
        "glm5",
        "glm5_next",
        "minimax_m2",
        "llama",
        "qwen2",
        "qwen3",
        "qwen3_moe",
        "qwen3_5",
        "qwen3_5_moe",
        "glm4_moe",
        "glm4_moe_flash",
    ], f"{args.model} not supported!"
    assert args.input_file or args.mode != "single", "Either input-file or interactive mode must be specified"
    main(
        model_type=args.model,
        ckpt_path=args.ckpt_path,
        config=args.config,
        input_file=args.input_file,
        mode=args.mode,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        no_prefix=args.no_prefix,
        bench_batch_size=args.bench_batch_size,
        bench_iters=args.bench_iters,
        bench_prompt_len=args.bench_prompt_len,
        bench_new_tokens=args.bench_new_tokens,
    )
