export FORWARD_BACKEND=${FORWARD_BACKEND:-xlite}
cd "$(dirname "$0")/.."
models_base_path=${1:-/mnt/nvme0n1/models}
test_config_path=tests/test_config.json
test_input_path=tests/test_input_default.json

if [ -n "${XLITE_NPUS:-}" ]; then
    export ASCEND_RT_VISIBLE_DEVICES=$XLITE_NPUS
fi
if [ -n "${ASCEND_RT_VISIBLE_DEVICES:-}" ]; then
    export XLITE_DEVS_PER_NODE=$(echo $ASCEND_RT_VISIBLE_DEVICES | tr ',' '\n' | wc -l)
fi
export XLITE_DP_SIZE=${XLITE_DP_SIZE:-1}
export MASTER_PORT=${MASTER_PORT:-$((29600 + RANDOM % 399))}

# Usage (env-driven):
#   XLITE_NPUS=<devs>    NPU ids (e.g. 0,1,...,15); -> ASCEND_RT_VISIBLE_DEVICES
#   XLITE_DP_SIZE=<dp>   DP size (default 1 = pure TP)
#   XLITE_ENABLE_GRAPH_COMM=<0|1>  1 = in-graph HCCL (ag/rs/ar; default unset = eager)
#   MODEL=<func>         run.sh function; omit for the default sweep
#   MAX_NEW_TOKENS, TEMPERATURE, RUN_MODE, FORWARD_BACKEND also apply
# Example: XLITE_NPUS=0,1,...,15 XLITE_ENABLE_GRAPH_COMM=1 XLITE_DP_SIZE=2 \
#          MAX_NEW_TOKENS=16 MODEL=run_deepseek_v3_w8a8 bash tests/run.sh /mnt/sdb/models
#
# DP layout: world_size = tp_size * dp_size; contiguous tp_size ranks form a TP
# group, same tp_rank across groups a DP group. Dense shards within TP; MoE
# spans the full world (moe_ep*moe_tp == world_size). Interactive rejects DP>1.

RUN_ARGS=(--config "$test_config_path")
max_new_tokens=${MAX_NEW_TOKENS:-128}
RUN_ARGS+=(--max-new-tokens "$max_new_tokens")
temperature=${TEMPERATURE:-0.0}
RUN_ARGS+=(--temperature "$temperature")

# RUN_MODE selects single/interactive/bench (default single).
run_mode=${RUN_MODE:-single}
if [ "$run_mode" = "bench" ]; then
    # bench mode skips the deterministic-HCCL env vars
    RUN_ARGS+=(--mode bench)
    bench_batch_size=${BENCH_BS:-16}
    bench_iters=${BENCH_IT:-4}
    bench_prompt_len=${BENCH_N1:-2048}
    bench_new_tokens=${BENCH_N2:-1024}
    RUN_ARGS+=(--bench-batch-size "$bench_batch_size" --bench-iters "$bench_iters" --bench-prompt-len "$bench_prompt_len" --bench-new-tokens "$bench_new_tokens")
elif [ "$run_mode" = "interactive" ]; then
    export HCCL_DETERMINISTIC=true
    export LCCL_DETERMINISTIC=true
    RUN_ARGS+=(--mode interactive)
else
    export HCCL_DETERMINISTIC=true
    export LCCL_DETERMINISTIC=true
    RUN_ARGS+=(--mode single)
    # DP>1 needs a multiple of dp_size IDENTICAL queries so every DP rank gets
    # the same row count (uniform m for MoE AllGather/ReduceScatter); an
    # empty-query sentinel would corrupt the real queries via the DP AllGather.
    _dp_n=${XLITE_DP_SIZE:-1}
    if [ -n "${XLITE_INPUT_FILE:-}" ] && [ -f "${XLITE_INPUT_FILE}" ]; then
        # External multi-query input file (correctness multi-batch). Copy into the
        # default path so the trailing `rm $test_input_path` cleanup stays safe.
        cp "$XLITE_INPUT_FILE" "$test_input_path"
    elif [ "$_dp_n" -gt 1 ]; then
        _nrows=$(python -c "import sys; dp=int(sys.argv[1]); print(((dp+dp-1)//dp)*dp)" "$_dp_n")
        python - "$test_input_path" "$_nrows" <<'PY'
import json, sys
path, n = sys.argv[1], int(sys.argv[2])
item = {"query": "How to sleep well at night?", "response": ""}
json.dump([item for _ in range(n)], open(path, "w"), ensure_ascii=False, indent=4)
PY
    else
        echo '[
            {
                "query": "How to sleep well at night?",
                "response": ""
            }
        ]' > $test_input_path
    fi
    RUN_ARGS+=(--input-file "$test_input_path")
fi

function run_qwen2.5_0.5B()
{
    echo '{
        "vocab_size": 151936,
        "dim": 896,
        "inter_dim": 4864,
        "n_layers": 24,
        "n_heads": 14,
        "n_kv_heads": 2,
        "norm_eps": 1e-06,
        "rope_theta": 1000000.0,
        "dtype": "bfloat16",
        "tie_word_embeddings": true,
        "max_batch_size": 1,
        "max_seq_len": 1024
    }' > $test_config_path
    python tests/generate.py --model qwen2 --ckpt-path $models_base_path/Qwen2.5-0.5B-Instruct/ ${RUN_ARGS[@]}
    rm $test_config_path
}

function run_qwen2_32B()
{
    echo '{
        "vocab_size": 152064,
        "dim": 5120,
        "inter_dim": 27648,
        "n_layers": 64,
        "n_heads": 40,
        "n_kv_heads": 8,
        "norm_eps": 1e-05,
        "rope_theta": 1000000.0,
        "dtype": "bfloat16",
        "max_batch_size": 1,
        "max_seq_len": 1024
    }' > $test_config_path
    torchrun --nproc_per_node=${XLITE_DEVS_PER_NODE:-8} --nnodes=1 --node_rank=0 --master_addr=127.0.0.1 tests/generate.py --model qwen2 --ckpt-path $models_base_path/qwen32b/ ${RUN_ARGS[@]}
    rm $test_config_path
}

function run_qwen3_32B()
{
    local _mb=$(python -c "import sys; print(max(1, int(sys.argv[1])))" "${XLITE_DP_SIZE:-1}")
    echo '{
        "vocab_size": 151936,
        "dim": 5120,
        "head_dim": 128,
        "inter_dim": 25600,
        "n_layers": 64,
        "n_heads": 64,
        "n_kv_heads": 8,
        "norm_eps": 1e-06,
        "rope_theta": 1000000.0,
        "dtype": "bfloat16",
        "max_batch_size": '"$_mb"',
        "max_seq_len": 1024
    }' > $test_config_path
    torchrun --nproc_per_node=${XLITE_DEVS_PER_NODE:-8} --nnodes=1 --node_rank=0 --master_addr=127.0.0.1 tests/generate.py --model qwen3 --ckpt-path $models_base_path/Qwen3-32B/ ${RUN_ARGS[@]}
    rm $test_config_path
}

function run_qwen3_moe_30B()
{
    echo '{
        "vocab_size": 151936,
        "dim": 2048,
        "head_dim": 128,
        "inter_dim": 6144,
        "moe_inter_dim": 768,
        "decoder_sparse_step": 1,
        "mlp_only_layers": [],
        "n_routed_experts": 128,
        "n_activated_experts": 8,
        "n_layers": 48,
        "n_heads": 32,
        "n_kv_heads": 4,
        "norm_eps": 1e-06,
        "rope_theta": 10000000.0,
        "moe_ep_size": 8,
        "moe_tp_size": 1,
        "dtype": "bfloat16",
        "max_batch_size": 64,
        "max_seq_len": 1024
    }' > $test_config_path
    torchrun --nproc_per_node=${XLITE_DEVS_PER_NODE:-8} --nnodes=1 --node_rank=0 --master_addr=127.0.0.1 tests/generate.py --model qwen3_moe --ckpt-path $models_base_path/Qwen3-30B-A3B-Instruct-2507/ ${RUN_ARGS[@]}
    rm $test_config_path
}

function run_llama_7B()
{
    local dp=${XLITE_DP_SIZE:-1}
    echo '{
        "vocab_size": 32000,
        "dim": 4096,
        "inter_dim": 11008,
        "n_layers": 32,
        "n_heads": 32,
        "n_kv_heads": 32,
        "norm_eps": 1e-05,
        "dtype": "float16",
        "max_batch_size": '"$dp"',
        "max_seq_len": 1024
    }' > $test_config_path
    XLITE_DP_SIZE=$dp torchrun --nproc_per_node=${XLITE_DEVS_PER_NODE:-2} --nnodes=1 --node_rank=0 --master_addr=127.0.0.1 tests/generate.py --model llama --ckpt-path $models_base_path/Llama-2-7b-chat-hf/ ${RUN_ARGS[@]}
    rm $test_config_path
}

function run_llama_13B()
{
    echo '{
        "vocab_size": 32000,
        "dim": 5120,
        "inter_dim": 13824,
        "n_layers": 40,
        "n_heads": 40,
        "n_kv_heads": 40,
        "norm_eps": 1e-05,
        "dtype": "float16",
        "max_batch_size": 1,
        "max_seq_len": 1024
    }' > $test_config_path
    torchrun --nproc_per_node=${XLITE_DEVS_PER_NODE:-2} --nnodes=1 --node_rank=0 --master_addr=127.0.0.1 tests/generate.py --model llama --ckpt-path $models_base_path/Llama2-Chinese-13b-Chat/ ${RUN_ARGS[@]}
    rm $test_config_path
}

function run_llama_34B()
{
    echo '{
        "vocab_size": 32000,
        "dim": 8192,
        "inter_dim": 22016,
        "n_layers": 48,
        "n_heads": 64,
        "n_kv_heads": 8,
        "norm_eps": 1e-05,
        "dtype": "bfloat16",
        "max_batch_size": 1,
        "max_seq_len": 1024
    }' > $test_config_path
    torchrun --nproc_per_node=${XLITE_DEVS_PER_NODE:-8} --nnodes=1 --node_rank=0 --master_addr=127.0.0.1 tests/generate.py --model llama --ckpt-path $models_base_path/codellama34B/ ${RUN_ARGS[@]}
    rm $test_config_path
}

function run_deepseek_v3_w8a8()
{
    echo '{
        "vocab_size": 129280,
        "dim": 7168,
        "inter_dim": 18432,
        "moe_inter_dim": 2048,
        "n_layers": 61,
        "n_dense_layers": 3,
        "n_heads": 128,
        "n_routed_experts": 256,
        "n_shared_experts": 1,
        "n_activated_experts": 8,
        "n_expert_groups": 8,
        "n_limited_groups": 4,
        "route_scale": 2.5,
        "score_func": "sigmoid",
        "q_lora_rank": 1536,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "original_seq_len": 4096,
        "rope_theta": 10000.0,
        "rope_factor": 40,
        "beta_fast": 32,
        "beta_slow": 1,
        "mscale": 1.0,
        "dtype": "bf16",
        "quantization": "w8a8",
        "moe_ep_size": 16,
        "moe_tp_size": 1,
        "max_batch_size": 1,
        "max_seq_len": 1024
    }' > $test_config_path
    torchrun --nproc_per_node=${XLITE_DEVS_PER_NODE:-16} --nnodes=1 --node_rank=0 --master_addr=127.0.0.1 tests/generate.py --model deepseek_v3 --ckpt-path $models_base_path/DeepSeek-V3.1-w8a8-mtp-QuaRot ${RUN_ARGS[@]}
    rm $test_config_path
}

function run_deepseek_v4_w8a8()
{
    # layer count (offline bench may trim, e.g. 10 for perf-only); 43 = full model.
    local _n_layers=${XLITE_N_LAYERS:-43}
    # checkpoint dir name (mounts differ per environment); default DeepSeek-V4-Flash-w8a8-mtp.
    local _ckpt_dir=${XLITE_DEEPSEEK_V4_W8A8_CKPT:-DeepSeek-V4-Flash-w8a8-mtp}
    local _mb=${XLITE_MAX_BATCH_SIZE:-1}
    echo '{
        "vocab_size": 129280,
        "dim": 4096,
        "moe_inter_dim": 2048,
        "n_layers": '"$_n_layers"',
        "n_hash_layers": 3,
        "n_mtp_layers": 0,
        "n_heads": 64,
        "norm_eps": 1e-06,
        "n_routed_experts": 256,
        "n_shared_experts": 1,
        "n_activated_experts": 6,
        "score_func": "sqrtsoftplus",
        "route_scale": 1.5,
        "swiglu_limit": 10.0,
        "q_lora_rank": 1024,
        "head_dim": 512,
        "rope_head_dim": 64,
        "o_groups": 8,
        "o_lora_rank": 1024,
        "window_size": 128,
        "compress_ratios": [0, 0, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 0],
        "compress_rope_theta": 160000.0,
        "original_seq_len": 65536,
        "rope_theta": 10000.0,
        "rope_factor": 16,
        "beta_fast": 32,
        "beta_slow": 1,
        "index_n_heads": 64,
        "index_head_dim": 128,
        "index_topk": 512,
        "hc_mult": 4,
        "hc_sinkhorn_iters": 20,
        "hc_eps": 1e-06,
        "temperature": 1.0,
        "dtype": "bf16",
        "quantization": "w8a8",
        "moe_ep_size": 8,
        "moe_tp_size": 1,
        "max_batch_size": '"$_mb"',
        "max_seq_len": 2048
    }' > $test_config_path
    torchrun --nproc_per_node=${XLITE_DEVS_PER_NODE:-8} --nnodes=1 --node_rank=0 --master_addr=127.0.0.1 tests/generate.py --model deepseek_v4 --ckpt-path $models_base_path/$_ckpt_dir/ ${RUN_ARGS[@]}
    rm $test_config_path
}

function run_deepseek_v4_1_w8a8()
{
    # DeepSeek-V4.1-Flash (deepseek_v4_1): CxA attention + MoE + engram + MHC;
    # full 40 layers need EP16 — 8-card setups trim layers (XLITE_N_LAYERS) and
    # EP (XLITE_MOE_EP_SIZE) to fit HBM; layer ids filter by n_layers.
    local _n_layers=${XLITE_N_LAYERS:-40}
    local _moe_ep_size=${XLITE_MOE_EP_SIZE:-16}
    local _ckpt_dir=${XLITE_DEEPSEEK_V4_1_W8A8_CKPT:-DeepSeek-V4.1-Flash-1017-w8a8}
    local _mb=${XLITE_MAX_BATCH_SIZE:-1}
    # max_seq_len sizes the C++ tensor pool (aclrtMalloc, max_batch*max_seq_len) and
    # the kvcache: under TP8+DP2+EP16 the device is ~99% full — a 2048 pool leaves
    # <1 GiB for HCCL's workspaces (OOM at the first collective), so shrink it.
    local _msl=${XLITE_MAX_SEQ_LEN:-2048}
    echo '{
        "dtype": "bf16",
        "quantization": "w8a8",
        "num_hidden_layers": '"$_n_layers"',
        "moe_ep_size": '"$_moe_ep_size"',
        "moe_tp_size": 1,
        "max_batch_size": '"$_mb"',
        "max_seq_len": '"$_msl"'
    }' > $test_config_path
    torchrun --nproc_per_node="$_moe_ep_size" --nnodes=1 --node_rank=0 \
        --master_addr=127.0.0.1 --master_port="$MASTER_PORT" \
        tests/generate.py --model deepseek_v4_1 \
        --ckpt-path $models_base_path/$_ckpt_dir/ ${RUN_ARGS[@]}
    rm $test_config_path
}

function run_glm4_moe()
{
    echo '{
        "moe_ep_size": 16,
        "moe_tp_size": 1,
        "dtype": "bfloat16",
        "max_batch_size": 1,
        "max_seq_len": 1024
    }' > $test_config_path
    torchrun --nproc_per_node=${XLITE_DEVS_PER_NODE:-16} --nnodes=1 --node_rank=0 --master_addr=127.0.0.1 tests/generate.py --model glm4_moe --ckpt-path $models_base_path/GLM-4.7/ ${RUN_ARGS[@]}
    rm $test_config_path
}

function run_glm4_moe_flash()
{
    # GLM-4.7-Flash has 20 attention heads: TP size (= XLITE_DEVS_PER_NODE, or
    # split by XLITE_DP_SIZE) must divide 20 (4 or 5 per rank on 4 cards); MoE
    # uses EP across the same world.
    local devs=${XLITE_DEVS_PER_NODE:-4}
    # Path must be container-visible: the podman mount maps
    # /mnt/nvme1/home/kylin/GVirt_test -> /workspace/GVirt_test, so the host
    # path does not exist inside the container.
    local glm47_flash_ckpt=${GLM47_FLASH_CKPT:-/workspace/GVirt_test/models/GLM-4.7-Flash}
    echo "{
        \"moe_ep_size\": $devs,
        \"moe_tp_size\": 1,
        \"dtype\": \"bfloat16\",
        \"max_batch_size\": 1,
        \"max_seq_len\": 1024
    }" > $test_config_path
    torchrun --nproc_per_node=$devs --nnodes=1 --node_rank=0 --master_addr=127.0.0.1 tests/generate.py --model glm4_moe_flash --ckpt-path $glm47_flash_ckpt ${RUN_ARGS[@]}
    rm $test_config_path
}

function run_glm4_moe_flash_w8a8moe()
{
    # Mixed quantization: routed experts W8A8_DYNAMIC int8, attention/dense/shared
    # bf16. Produce with xlite/tools/quantize_moe_w8a8.py --input <bf16 GLM-4.7-Flash
    # dir> --output <dir>; point GLM47_FLASH_W8A8MOE_CKPT at it (same mount caveat
    # as run_glm4_moe_flash).
    local devs=${XLITE_DEVS_PER_NODE:-4}
    local glm47_flash_w8a8moe_ckpt=${GLM47_FLASH_W8A8MOE_CKPT:-/workspace/GVirt_test/models/GLM-4.7-Flash-w8a8-moe}
    echo "{
        \"moe_ep_size\": $devs,
        \"moe_tp_size\": 1,
        \"dtype\": \"bfloat16\",
        \"max_batch_size\": 1,
        \"max_seq_len\": 1024,
        \"quantization\": \"w8a8_moe\"
    }" > $test_config_path
    torchrun --nproc_per_node=$devs --nnodes=1 --node_rank=0 --master_addr=127.0.0.1 tests/generate.py --model glm4_moe_flash --ckpt-path $glm47_flash_w8a8moe_ckpt ${RUN_ARGS[@]}
    rm $test_config_path
}

function run_glm4_moe_flash_a2a()
{
    # MoE AllToAll on GLM-4.7-Flash, 4 devs. XLITE_DP_SIZE=2 (set at invocation,
    # no in-function default) runs TP2+DP2+EP4, the row-sliced combo that needs
    # shared experts on every TP rank; XLITE_DP_SIZE=4 covers the TP1+DP4 layout.
    # run.sh reads XLITE_DP_SIZE at startup to replicate queries per DP rank:
    #   XLITE_NPUS=0,1,2,3 XLITE_DP_SIZE=2 MODEL=run_glm4_moe_flash_a2a bash tests/run.sh
    # Regression reference without AllToAll: XLITE_DP_SIZE=2 MODEL=run_glm4_moe_flash.
    if [ "${XLITE_DP_SIZE:-1}" -le 1 ]; then
        echo "run_glm4_moe_flash_a2a: set XLITE_DP_SIZE=2 (TP2+DP2+EP4) or 4 (TP1+DP4); running TP${XLITE_DEVS_PER_NODE:-4}+DP1 + AllToAll instead" >&2
    fi
    export XLITE_MOE_ALLTOALL=1
    run_glm4_moe_flash
}

function run_deepseek_v32()
{
    echo '{
        "vocab_size": 129280,
        "dim": 7168,
        "inter_dim": 18432,
        "moe_inter_dim": 2048,
        "n_layers": 61,
        "n_dense_layers": 3,
        "n_heads": 128,
        "norm_eps": 1e-06,
        "n_routed_experts": 256,
        "n_shared_experts": 1,
        "n_activated_experts": 8,
        "n_expert_groups": 8,
        "n_limited_groups": 4,
        "score_func": "sigmoid",
        "route_scale": 2.5,
        "q_lora_rank": 1536,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "original_seq_len": 4096,
        "rope_theta": 10000.0,
        "rope_factor": 40,
        "beta_fast": 32,
        "beta_slow": 1,
        "mscale": 1.0,
        "index_n_heads": 64,
        "index_head_dim": 128,
        "index_topk": 2048,
        "quantization": "none",
        "model_type": "deepseek_v32",
        "dtype": "bf16",
        "moe_ep_size": 16,
        "moe_tp_size": 1,
        "max_batch_size": 1,
        "max_seq_len": 1024
    }' > $test_config_path
    torchrun --nproc_per_node=${XLITE_DEVS_PER_NODE:-16} --nnodes=1 --node_rank=0 --master_addr=127.0.0.1 tests/generate.py --model deepseek_v32 --ckpt-path $models_base_path/DeepSeek-V3.2-bf16/ ${RUN_ARGS[@]}
    rm $test_config_path
}

function run_glm5()
{
    echo '{
        "vocab_size": 154880,
        "dim": 6144,
        "inter_dim": 12288,
        "moe_inter_dim": 2048,
        "n_layers": 78,
        "n_dense_layers": 3,
        "n_heads": 64,
        "norm_eps": 1e-05,
        "n_routed_experts": 256,
        "n_shared_experts": 1,
        "n_activated_experts": 8,
        "n_expert_groups": 1,
        "n_limited_groups": 1,
        "score_func": "sigmoid",
        "route_scale": 2.5,
        "q_lora_rank": 2048,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 192,
        "qk_rope_head_dim": 64,
        "v_head_dim": 256,
        "original_seq_len": 4096,
        "rope_theta": 1000000.0,
        "rope_factor": 40,
        "beta_fast": 32,
        "beta_slow": 1,
        "mscale": 1.0,
        "max_batch_size": 1,
        "max_seq_len": 1024,
        "index_n_heads": 32,
        "index_head_dim": 128,
        "index_topk": 2048,
        "indexer_rope_interleave": true,
        "quantization": "none",
        "model_type": "glm5",
        "dtype": "bfloat16",
        "moe_ep_size": 16,
        "moe_tp_size": 1,
        "max_batch_size": 1,
        "max_seq_len": 1024
    }' > $test_config_path
    torchrun --nproc_per_node=${XLITE_DEVS_PER_NODE:-16} --nnodes=1 --node_rank=0 --master_addr=127.0.0.1 tests/generate.py --model glm5 --ckpt-path $models_base_path/GLM-5/ ${RUN_ARGS[@]}
    rm $test_config_path
}

function run_glm5_w8a8()
{
    # layer count (offline bench may trim, e.g. 8 for perf-only); 78 = full model.
    local _n_layers=${XLITE_N_LAYERS:-78}
    # moe_ep_size must equal the card count; 16 default, 8 for offline 8-card runs.
    local _moe_ep_size=${XLITE_MOE_EP_SIZE:-16}
    # checkpoint dir name (mounts differ per environment); default GLM-5-w8a8.
    local _ckpt_dir=${XLITE_GLM5_W8A8_CKPT:-GLM-5-w8a8}
    echo '{
        "vocab_size": 154880,
        "dim": 6144,
        "inter_dim": 12288,
        "moe_inter_dim": 2048,
        "n_layers": '"$_n_layers"',
        "n_dense_layers": 3,
        "n_heads": 64,
        "norm_eps": 1e-05,
        "n_routed_experts": 256,
        "n_shared_experts": 1,
        "n_activated_experts": 8,
        "n_expert_groups": 1,
        "n_limited_groups": 1,
        "score_func": "sigmoid",
        "route_scale": 2.5,
        "q_lora_rank": 2048,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 192,
        "qk_rope_head_dim": 64,
        "v_head_dim": 256,
        "original_seq_len": 4096,
        "rope_theta": 1000000.0,
        "rope_factor": 40,
        "beta_fast": 32,
        "beta_slow": 1,
        "mscale": 1.0,
        "max_batch_size": 1,
        "max_seq_len": 1024,
        "index_n_heads": 32,
        "index_head_dim": 128,
        "index_topk": 2048,
        "indexer_rope_interleave": true,
        "quantization": "w8a8",
        "model_type": "glm5",
        "dtype": "bfloat16",
        "moe_ep_size": '"$_moe_ep_size"',
        "moe_tp_size": 1
    }' > $test_config_path
    torchrun --nproc_per_node="$_moe_ep_size" --nnodes=1 --node_rank=0 --master_addr=127.0.0.1 tests/generate.py --model glm5 --ckpt-path $models_base_path/$_ckpt_dir/ ${RUN_ARGS[@]}
    rm $test_config_path
}

function run_glm5_w4a8()
{
    local _n_layers=${XLITE_N_LAYERS:-78}
    local _moe_ep_size=${XLITE_MOE_EP_SIZE:-16}
    local _ckpt_dir=${XLITE_GLM5_W4A8_CKPT:-GLM-5-w4a8}
    echo '{
        "vocab_size": 154880,
        "dim": 6144,
        "inter_dim": 12288,
        "moe_inter_dim": 2048,
        "n_layers": '"$_n_layers"',
        "n_dense_layers": 3,
        "n_heads": 64,
        "norm_eps": 1e-05,
        "n_routed_experts": 256,
        "n_shared_experts": 1,
        "n_activated_experts": 8,
        "n_expert_groups": 1,
        "n_limited_groups": 1,
        "score_func": "sigmoid",
        "route_scale": 2.5,
        "q_lora_rank": 2048,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 192,
        "qk_rope_head_dim": 64,
        "v_head_dim": 256,
        "original_seq_len": 4096,
        "rope_theta": 1000000.0,
        "rope_factor": 40,
        "beta_fast": 32,
        "beta_slow": 1,
        "mscale": 1.0,
        "max_batch_size": 1,
        "max_seq_len": 1024,
        "index_n_heads": 32,
        "index_head_dim": 128,
        "index_topk": 2048,
        "indexer_rope_interleave": true,
        "quantization": "w4a8",
        "model_type": "glm5",
        "dtype": "bfloat16",
        "moe_ep_size": '"$_moe_ep_size"',
        "moe_tp_size": 1
    }' > $test_config_path
    torchrun --nproc_per_node=${XLITE_DEVS_PER_NODE:-16} --nnodes=1 --node_rank=0 --master_addr=127.0.0.1 tests/generate.py --model glm5 --ckpt-path $models_base_path/$_ckpt_dir/ ${RUN_ARGS[@]}
    rm $test_config_path
}

function run_glm53_w8a8c8()
{
    # GLM-5.3 (glm_moe_dsa; dims field-identical to GLM-5/5.1/5.2, plain rope theta 8e6,
    # full/shared indexers auto-derived from the checkpoint config's indexer_types) on the
    # W8A8 checkpoint with the C8 A/B: XLITE_TEST_C8 defaults to 1 inside this leg (LI-C8
    # on full-indexer layers + SFA-C8 on every layer, see tests/models/deepseek_v3.py);
    # export XLITE_TEST_C8=0 for the float baseline. Checkpoint:
    # modelscope Eco-Tech/GLM-5.3-w8a8c8.
    local _n_layers=${XLITE_N_LAYERS:-78}
    local _moe_ep_size=${XLITE_MOE_EP_SIZE:-16}
    local _ckpt_dir=${XLITE_GLM53_W8A8C8_CKPT:-GLM-5.3-w8a8c8}
    echo '{
        "vocab_size": 154880,
        "dim": 6144,
        "inter_dim": 12288,
        "moe_inter_dim": 2048,
        "n_layers": '"$_n_layers"',
        "n_dense_layers": 3,
        "n_heads": 64,
        "norm_eps": 1e-05,
        "n_routed_experts": 256,
        "n_shared_experts": 1,
        "n_activated_experts": 8,
        "n_expert_groups": 1,
        "n_limited_groups": 1,
        "score_func": "sigmoid",
        "route_scale": 2.5,
        "q_lora_rank": 2048,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 192,
        "qk_rope_head_dim": 64,
        "v_head_dim": 256,
        "original_seq_len": 4096,
        "rope_theta": 8000000.0,
        "rope_type": "default",
        "max_batch_size": 1,
        "max_seq_len": 1024,
        "index_n_heads": 32,
        "index_head_dim": 128,
        "index_topk": 2048,
        "indexer_rope_interleave": true,
        "quantization": "w8a8",
        "model_type": "glm5",
        "dtype": "bfloat16",
        "moe_ep_size": '"$_moe_ep_size"',
        "moe_tp_size": 1
    }' > $test_config_path
    XLITE_TEST_C8="${XLITE_TEST_C8:-1}" torchrun --nproc_per_node="$_moe_ep_size" --nnodes=1 --node_rank=0 --master_addr=127.0.0.1 tests/generate.py --model glm5 --ckpt-path $models_base_path/$_ckpt_dir/ ${RUN_ARGS[@]}
    rm $test_config_path
}

function run_glm53_flash_w8a8()
{
    # GLM-5.3-Flash (glm5_next): hybrid MHC + linear attention (KDA) + sparse MLA + MoE.
    # 45 layers default (MTP layer 45 excluded); offline bench may trim.
    local _n_layers=${XLITE_N_LAYERS:-45}
    # moe_ep_size must equal the card count; 16 default, 8 for offline 8-card runs.
    local _moe_ep_size=${XLITE_MOE_EP_SIZE:-16}
    # checkpoint dir name (mounts differ per environment); default GLM-5.3-Flash-w8a8.
    local _ckpt_dir=${XLITE_GLM53_FLASH_W8A8_CKPT:-GLM-5.3-Flash-w8a8}
    # Greedy decoding (temp=0, via run.sh global RUN_ARGS); fp32 KDA recurrent state
    # (glm5_next.py LinearAttention) keeps greedy from falling into repetition loops.
    echo '{
        "vocab_size": 154880,
        "dim": 4096,
        "inter_dim": 12288,
        "moe_inter_dim": 2048,
        "n_layers": '"$_n_layers"',
        "n_dense_layers": 3,
        "n_heads": 64,
        "norm_eps": 1e-05,
        "n_routed_experts": 288,
        "n_shared_experts": 1,
        "n_activated_experts": 8,
        "n_expert_groups": 1,
        "n_limited_groups": 1,
        "score_func": "sigmoid",
        "route_scale": 2.5,
        "swiglu_limit": 10.0,
        "q_lora_rank": 1536,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 256,
        "qk_rope_head_dim": 0,
        "v_head_dim": 256,
        "original_seq_len": 4096,
        "rope_theta": 1000000.0,
        "rope_type": "default",
        "mscale": 1.0,
        "la_num_heads": 64,
        "la_head_dim": 128,
        "short_conv_kernel_size": 4,
        "gate_lower_bound": -5.0,
        "hc_mult": 4,
        "hc_sinkhorn_iters": 20,
        "hc_eps": 1e-06,
        "index_n_heads": 32,
        "index_head_dim": 128,
        "index_topk": 2048,
        "index_kpool": 4,
        "index_kpool_compress": true,
        "index_kpool_always_select_tail": true,
        "indexer_rope_interleave": true,
        "max_batch_size": 1,
        "max_seq_len": 1024,
        "quantization": "w8a8",
        "model_type": "glm5_next",
        "dtype": "bfloat16",
        "moe_ep_size": '"$_moe_ep_size"',
        "moe_tp_size": 1
    }' > $test_config_path
    torchrun --nproc_per_node="$_moe_ep_size" --nnodes=1 --node_rank=0 \
        --master_addr=127.0.0.1 --master_port="$MASTER_PORT" \
        tests/generate.py --model glm5_next --ckpt-path $models_base_path/$_ckpt_dir/ \
        ${RUN_ARGS[@]}
    rm $test_config_path
}

function run_glm53_flash_w8a8_sp()
{
    export XLITE_MHC_COMM_OPTIMIZE_LEN=1
    export XLITE_SP_DENSE_REPLICATED=1
    run_glm53_flash_w8a8
}

function run_minimax_m2()
{
    echo '{
        "moe_ep_size": 16,
        "moe_tp_size": 1,
        "dtype": "bfloat16",
        "max_batch_size": 1,
        "max_seq_len": 1024
    }' > $test_config_path
    torchrun --nproc_per_node=${XLITE_DEVS_PER_NODE:-16} --nnodes=1 --node_rank=0 --master_addr=127.0.0.1 tests/generate.py --model minimax_m2 --ckpt-path $models_base_path/MiniMax-M2.7-bf16/ ${RUN_ARGS[@]}
    rm $test_config_path
}

function run_qwen3_5_0.8B()
{
    echo '{
        "vocab_size": 248320,
        "dim": 1024,
        "head_dim": 256,
        "inter_dim": 3584,
        "n_layers": 24,
        "n_heads": 8,
        "n_kv_heads": 2,
        "norm_eps": 1e-06,
        "rope_theta": 10000000.0,
        "dtype": "bfloat16",
        "tie_word_embeddings": true,
        "qkv_bias": false,
        "qk_norm": true,
        "full_attention_interval": 4,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 16,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "partial_rotary_factor": 0.25,
        "max_batch_size": 1,
        "max_seq_len": 1024
    }' > $test_config_path
    python tests/generate.py --model qwen3_5 --ckpt-path $models_base_path/Qwen3.5-0.8B/ --config $test_config_path ${RUN_ARGS[@]}
    rm $test_config_path
}

function run_qwen3_5_27B()
{
    echo '{
        "vocab_size": 248320,
        "dim": 5120,
        "head_dim": 256,
        "inter_dim": 17408,
        "n_layers": 64,
        "n_heads": 24,
        "n_kv_heads": 4,
        "norm_eps": 1e-06,
        "rope_theta": 10000000.0,
        "dtype": "bfloat16",
        "tie_word_embeddings": false,
        "qkv_bias": false,
        "qk_norm": true,
        "full_attention_interval": 4,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 48,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "partial_rotary_factor": 0.25,
        "max_batch_size": 1,
        "max_seq_len": 1024
    }' > $test_config_path
    python tests/generate.py --model qwen3_5 --ckpt-path $models_base_path/Qwen3.5-27B/ --config $test_config_path ${RUN_ARGS[@]}
    rm $test_config_path
}

function run_qwen3_5_moe_35B()
{
    echo '{
        "vocab_size": 248320,
        "dim": 2048,
        "head_dim": 256,
        "inter_dim": 6144,
        "moe_inter_dim": 512,
        "shared_expert_inter_dim": 512,
        "decoder_sparse_step": 1,
        "mlp_only_layers": [],
        "n_routed_experts": 256,
        "n_shared_experts": 1,
        "n_activated_experts": 8,
        "n_layers": 40,
        "n_heads": 16,
        "n_kv_heads": 2,
        "norm_eps": 1e-06,
        "rope_theta": 10000000.0,
        "full_attention_interval": 4,
        "moe_ep_size": 8,
        "moe_tp_size": 1,
        "dtype": "bfloat16",
        "max_batch_size": 1,
        "max_seq_len": 1024
    }' > $test_config_path
    torchrun --nproc_per_node=${XLITE_DEVS_PER_NODE:-8} --nnodes=1 --node_rank=0 --master_addr=127.0.0.1 tests/generate.py --model qwen3_5_moe --ckpt-path $models_base_path/Qwen3.5-35B-A3B/ ${RUN_ARGS[@]}
    rm $test_config_path
}

function run_qwen3_5_moe_122B()
{
    echo '{
        "vocab_size": 248320,
        "dim": 3072,
        "head_dim": 256,
        "inter_dim": 9216,
        "moe_inter_dim": 1024,
        "shared_expert_inter_dim": 1024,
        "decoder_sparse_step": 1,
        "mlp_only_layers": [],
        "n_routed_experts": 256,
        "n_shared_experts": 1,
        "n_activated_experts": 8,
        "n_layers": 48,
        "n_heads": 32,
        "n_kv_heads": 2,
        "norm_eps": 1e-06,
        "rope_theta": 10000000.0,
        "full_attention_interval": 4,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 64,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "partial_rotary_factor": 0.25,
        "moe_ep_size": 16,
        "moe_tp_size": 1,
        "dtype": "bfloat16",
        "max_batch_size": 1,
        "max_seq_len": 1024
    }' > $test_config_path
    torchrun --nproc_per_node=${XLITE_DEVS_PER_NODE:-16} --nnodes=1 --node_rank=0 --master_addr=127.0.0.1 tests/generate.py --model qwen3_5_moe --ckpt-path $models_base_path/Qwen3.5-122B-A10B/ ${RUN_ARGS[@]}
    rm $test_config_path
}

model_func=${MODEL:-}

if [ -n "$model_func" ]; then
    $model_func
else
    run_llama_7B
    run_llama_13B
    run_qwen3_32B
    run_qwen3_moe_30B

    npu_count=$(python -c "import torch; print(torch.npu.device_count())")
    if [ $npu_count -ge 16 ]; then
        run_glm4_moe
        run_deepseek_v3_w8a8
        run_glm5_w8a8
        run_glm5_w4a8
        run_glm53_flash_w8a8
        #run_glm53_w8a8c8  # needs the GLM-5.3-w8a8c8 checkpoint under $models_base_path
        run_minimax_m2
    fi
fi

if [ -f "$test_input_path" ]; then
    rm $test_input_path
fi
