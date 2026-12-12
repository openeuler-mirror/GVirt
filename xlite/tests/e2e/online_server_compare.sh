#!/bin/bash
set -uo pipefail

# ====================== Argument parsing ======================
# A pre-existing non-empty output_dir resumes: finished scenario×service×concurrency
# runs are skipped. MAIN_OUTPUT_DIR_OVERRIDE ranks below the positional arg.
MODEL_TYPE=${1:-moe}
RESUME_DIR_ARG=${2:-}

# <served_name>|<model_path>|<n_layers>; n_layers>0 runs only the first n layers via
# load_format=dummy (N_LAYERS/LF in online_api_server.sh), 0 = full load.
declare -A MODELS
MODELS[moe]="Qwen3-30B-A3B-Instruct-2507|/mnt/nvme0n1/models/Qwen3-30B-A3B-Instruct-2507"
MODELS[moe_quant]="Qwen3-30B-A3B-Instruct-2507-w8a8|/mnt/nvme0n1/models/Qwen3-30B-A3B-Instruct-2507-w8a8"
MODELS[moe_quant_a3]="GLM-5.2-w8a8|/mnt/nvme0n1/models/GLM-5.2-w8a8/"
# Dummy smoke variant: 910B3(A2), DEFAULT scenarios; -dummy suffix avoids clashing
# with full-load runs.
MODELS[glm5_2_dummy]="GLM-5.2-w8a8-dummy|/mnt/nvme0n1/models/GLM-5.2-w8a8/|10"
# V4.1 layer pruning must also strip cross-layer ids via hf-overrides (see
# N_LAYERS handling in online_api_server.sh).
MODELS[glm53_flash_dummy]="GLM-5.3-Flash-w8a8-dummy|/mnt/nvme0n1/models/GLM-5.3-Flash-w8a8/|11"
MODELS[deepseek_v4_1_dummy]="DeepSeek-V4.1-Flash-w8a8-dummy|/mnt/nvme0n1/models/DeepSeek-V4.1-Flash-1017-w8a8/|7"

declare -a TEST_MODELS
if [ "${MODEL_TYPE}" = "all" ]; then
    TEST_MODELS=("moe" "moe_quant" "moe_quant_a3" "glm5_2_dummy" "glm53_flash_dummy" "deepseek_v4_1_dummy")
elif [ "${MODEL_TYPE}" = "moe_mix" ]; then
    TEST_MODELS=("moe" "moe_quant")
elif [ "${MODEL_TYPE}" = "quant" ]; then
    TEST_MODELS=("moe_quant" "moe_quant_a3")
elif [ "${MODEL_TYPE}" = "moe" ] || [ "${MODEL_TYPE}" = "moe_quant" ] || [ "${MODEL_TYPE}" = "moe_quant_a3" ] || [ "${MODEL_TYPE}" = "glm5_2_dummy" ] || [ "${MODEL_TYPE}" = "glm53_flash_dummy" ] || [ "${MODEL_TYPE}" = "deepseek_v4_1_dummy" ]; then
    TEST_MODELS=("${MODEL_TYPE}")
elif [[ "${MODEL_TYPE}" == *,* ]]; then
    # Comma-separated model list: expand into TEST_MODELS to reuse the loop below.
    IFS=',' read -ra _list <<< "${MODEL_TYPE}"
    TEST_MODELS=()
    for _m in "${_list[@]}"; do
        if [[ -z "${MODELS[$_m]:-}" ]]; then
            echo "错误：无效的模型类型 '${_m}'（在逗号列表 '${MODEL_TYPE}' 中），请使用 'moe'、'moe_quant'、'moe_quant_a3'、'glm5_2_dummy'、'glm53_flash_dummy' 或 'deepseek_v4_1_dummy'"
            exit 1
        fi
        TEST_MODELS+=("$_m")
    done
else
    echo "错误：无效的模型类型 '${MODEL_TYPE}'，请使用 'moe'、'moe_quant'、'moe_quant_a3'、'glm5_2_dummy'、'glm53_flash_dummy'、'deepseek_v4_1_dummy'、'moe_mix'、'quant' 或 'all'"
    echo "用法：$0 [model_type] [output_dir]"
    echo "  model_type（可选，默认 moe）："
    echo "  moe                 - 测试 Qwen3-30B-A3B-Instruct-2507 模型（默认）"
    echo "  moe_quant           - 测试 Qwen3-30B-A3B-Instruct-2507-w8a8 模型"
    echo "  moe_quant_a3        - 测试 GLM-5.2-w8a8 模型（全量加载）"
    echo "  glm5_2_dummy        - 测试 GLM-5.2-w8a8 模型（dummy 加载，只跑前 10 层）"
    echo "  glm53_flash_dummy   - 测试 GLM-5.3-Flash-w8a8 模型（dummy 加载，只跑前 11 层）"
    echo "  deepseek_v4_1_dummy - 测试 DeepSeek-V4.1-Flash-w8a8 模型（dummy 加载，只跑前 7 层）"
    echo "  moe_mix             - 测试 moe + moe_quant（量化前后对比）"
    echo "  quant               - 测试所有量化模型（moe_quant + moe_quant_a3，不含 dummy 变体）"
    echo "  all                 - 测试所有模型（含 dummy 变体）"
    echo "  <a,b,...>           - 逗号分隔的模型列表，自定义组合（如 moe,glm5_2_dummy）"
    echo "  output_dir（可选）：主输出目录；传入已存在且非空的目录即进入断点续测模式"
    exit 1
fi

echo "======================================"
echo "测试模型类型：${MODEL_TYPE}"
echo "======================================"

# ====================== Shared functions ======================
wait_10s() {
    local stage_desc=$1
    echo -e "\n======================================"
    echo "${stage_desc}"
    echo "等待 10 秒..."
    echo "======================================"
    sleep 10
}

# Args: server script, log file, model path, max_num_batched_tokens, max_num_seqs, max_model_len, tp size, mode
start_server() {
    local server_script=$1
    local log_file=$2
    local model_path=$3
    local max_num_batched_tokens=$4
    local max_num_seqs=$5
    local max_model_len=$6
    local tensor_parallel_size=$7
    local mode=$8
    # Old logs with stale keywords would corrupt ready detection.
    rm -f "${log_file}"
    echo -e "\n======================================"
    echo "启动服务：${server_script} 8080 ${log_file} ${model_path} ${max_num_batched_tokens} ${max_num_seqs} ${max_model_len} ${tensor_parallel_size} ${mode}"
    echo "日志文件：${log_file}（独立日志）"
    echo "======================================"
    # Launch in background and record the PID.
    bash "${server_script}" 8080 "${log_file}" "${model_path}" "${max_num_batched_tokens}" "${max_num_seqs}" "${max_model_len}" "${tensor_parallel_size}" "${mode}" &
    SERVER_PID=$!
    echo "服务进程PID：${SERVER_PID}"
}

wait_server_ready() {
    local log_file=$1
    TARGET_KEYWORD="Application startup complete"
    TIMEOUT=600  # 超时时间（秒），0 表示不超时
    CHECK_INTERVAL=5  # 检查间隔（秒）

    echo "等待服务启动完成（关键字：${TARGET_KEYWORD}）..."
    echo "超时时间：${TIMEOUT} 秒，检查间隔：${CHECK_INTERVAL} 秒"

    local elapsed_time=0
    while [ $elapsed_time -lt $TIMEOUT ]; do
        if [ -f "$log_file" ]; then
            if grep -q "$TARGET_KEYWORD" "$log_file" 2>/dev/null; then
                echo -e "\n成功匹配到关键字：$TARGET_KEYWORD"
                echo "等待 10 秒让服务稳定..."
                sleep 10
                return 0
            fi
        fi

        sleep $CHECK_INTERVAL
        elapsed_time=$((elapsed_time + CHECK_INTERVAL))
    done

    echo -e "\n错误：监控超时（超过 ${TIMEOUT} 秒未找到关键字：${TARGET_KEYWORD}）"
    if [ -f "$log_file" ]; then
        echo "日志文件最后 20 行："
        tail -n 20 "$log_file"
    else
        echo "日志文件不存在：${log_file}"
    fi
    return 1
}

run_bench_scripts_sequential() {
    local bench_script=$1
    shift
    local script_args=("$@")

    echo -e "\n======================================"
    echo "执行压测脚本：${bench_script}"
    echo "脚本参数：${script_args[@]}"
    echo "======================================"

    # Array keeps the arguments intact through forwarding.
    echo -e "\n启动压测：${bench_script} ${script_args[@]}"
    bash "${bench_script}" "${script_args[@]}" || echo "${bench_script} 执行返回非零状态码（不影响后续流程）"
    echo -e "\n压测脚本执行完成！"
}

# ====================== Resume support ======================
# vllm bench prints "Request throughput (req/s):" only on a clean finish, so its
# absence reliably distinguishes interrupted runs.
is_bench_log_complete() {
    local log_file=$1
    [ -f "$log_file" ] && grep -q "Request throughput (req/s)" "$log_file" 2>/dev/null
}

# Keep (concurrency, multiplier) pairs 1:1; outputs globals FILTERED_CONCURRENCY /
# FILTERED_MULTIPLIER (incomplete only), returns the count still to run (0 = done).
filter_incomplete_concurrencies() {
    local concurrency_list=$1
    local multiplier_list=$2
    local result_dir=$3
    local input_len=$4
    local output_len=$5
    FILTERED_CONCURRENCY=""
    FILTERED_MULTIPLIER=""
    local c_arr=($concurrency_list)
    local m_arr=($multiplier_list)
    local need_count=0
    local i=0
    for c in "${c_arr[@]}"; do
        local m=${m_arr[$i]:-}
        local log_file="${result_dir}/input_${input_len}_output_${output_len}_concurrency${c}.log"
        if is_bench_log_complete "$log_file"; then
            echo "    [续测] 复用已完成: concurrency${c}"
        else
            FILTERED_CONCURRENCY="${FILTERED_CONCURRENCY}${FILTERED_CONCURRENCY:+ }${c}"
            FILTERED_MULTIPLIER="${FILTERED_MULTIPLIER}${FILTERED_MULTIPLIER:+ }${m}"
            need_count=$((need_count+1))
        fi
        i=$((i+1))
    done
    return ${need_count}
}

# All concurrencies of one service complete? (drives whole-service skip)
is_service_bench_complete() {
    local result_dir=$1
    local concurrency_list=$2
    local input_len=$3
    local output_len=$4
    [ -d "$result_dir" ] || return 1
    for c in $concurrency_list; do
        local log_file="${result_dir}/input_${input_len}_output_${output_len}_concurrency${c}.log"
        if ! is_bench_log_complete "$log_file"; then
            return 1
        fi
    done
    return 0
}

# Service-level resume predicate: uses globals SCENARIOS and MODEL_SCENARIO_LIMIT.
# 0 = every scenario and concurrency done, else 1.
is_service_all_scenarios_complete() {
    local service_tag=$1
    local model_name=$2
    local main_output_dir=$3
    for ((i=1; i<=MODEL_SCENARIO_LIMIT; i++)); do
        IFS='|' read -r input_len output_len concurrency_list _mult <<< "${SCENARIOS[$i]}"
        local result_dir="${main_output_dir}/result_input_${input_len}_output_${output_len}_${service_tag}_${model_name}"
        if ! is_service_bench_complete "${result_dir}" "${concurrency_list}" "${input_len}" "${output_len}"; then
            return 1
        fi
    done
    return 0
}

# Run all scenarios of one service; the server starts once and is killed after the last.
# $9 model_name must be the served_name (not path basename) so artifact names match
# process_scenario_data — glm5_2_dummy's served_name differs from its basename.
# $1 mode / $2 tag / $3 path / $4 mnbt / $5 mns / $6 mml / $7 tp / $8 main_output_dir.
run_service_all_scenarios() {
    local service_mode=$1
    local service_tag=$2
    local model_path=$3
    local max_num_batched_tokens=$4
    local max_num_seqs=$5
    local max_model_len=$6
    local tensor_parallel_size=$7
    local main_output_dir=$8
    local model_name=$9



    # Human-readable service name for logs.
    local service_cn="未知服务"
    case "${service_tag}" in
        xlite_decode_only) service_cn="Xlite Decode Only" ;;
        xlite_full)        service_cn="Xlite Full" ;;
        aclgraph)          service_cn="Aclgraph" ;;
    esac
    # Show the layer count only under dummy layer-wise loading.
    local load_info="全量加载"
    if [ "${LF:-auto}" = "dummy" ] && [ -n "${N_LAYERS:-}" ] && [ "${N_LAYERS}" -gt 0 ]; then
        load_info="dummy 加载, 只跑前 ${N_LAYERS} 层"
    fi

    echo "======================================"
    echo "服务：${service_cn}（tag=${service_tag}, mode=${service_mode}）"
    echo "模型：${model_name}（${load_info}）"
    echo "max_num_batched_tokens：${max_num_batched_tokens}"
    echo "max_num_seqs：${max_num_seqs}"
    echo "max_model_len：${max_model_len}"
    echo "tensor_parallel_size：${tensor_parallel_size}"
    echo "场景数：${MODEL_SCENARIO_LIMIT}"
    echo "======================================"

    # Service-level resume: skip launching if everything is already done.
    if is_service_all_scenarios_complete "${service_tag}" "${model_name}" "${main_output_dir}"; then
        echo "[续测] ${service_cn} 所有场景均已完成，跳过服务启动与压测"
        return 0
    fi

    local service_log="${main_output_dir}/server_${model_name}_${service_tag}.log"
    start_server "online_api_server.sh" "${service_log}" "${model_path}" "${max_num_batched_tokens}" "${max_num_seqs}" "${max_model_len}" "${tensor_parallel_size}" "${service_mode}"
    if ! wait_server_ready "${service_log}"; then
        echo "警告：${service_cn} 服务启动失败，跳过此服务"
        cleanup_all_processes
        return 1
    fi
    echo ">>> ${service_cn} 服务已就绪，开始压测 ${MODEL_SCENARIO_LIMIT} 个场景"

    # Per-scenario loop; filter_incomplete skips finished concurrencies.
    for ((i=1; i<=MODEL_SCENARIO_LIMIT; i++)); do
        IFS='|' read -r input_len output_len concurrency_list multiplier_list <<< "${SCENARIOS[$i]}"
        local result_dir="${main_output_dir}/result_input_${input_len}_output_${output_len}_${service_tag}_${model_name}"
        echo -e "\n>>> [场景${i}/${MODEL_SCENARIO_LIMIT}] ${service_cn}：input=${input_len}, output=${output_len}, 并发=[${concurrency_list}], multiplier=[${multiplier_list}]"
        filter_incomplete_concurrencies "${concurrency_list}" "${multiplier_list}" "${result_dir}" "${input_len}" "${output_len}"
        local need=$?
        if [ ${need} -eq 0 ]; then
            echo "    [续测] 全部并发已完成，跳过压测"
            continue
        fi
        echo "    待补跑并发度(${need})：${FILTERED_CONCURRENCY}"
        run_bench_scripts_sequential "online_server_test.sh" "${service_tag}_${model_name}" \
            "${input_len}" "${output_len}" "qwen" "${model_path}" "127.0.0.1" "8080" \
            "${FILTERED_CONCURRENCY}" "${FILTERED_MULTIPLIER}" "${main_output_dir}"
    done

    wait_10s "${service_cn} 压测完成，准备清理进程"
    cleanup_all_processes
}

# Kill matching processes (empty match must not error).
cleanup_single_process() {
    local process_name=$1
    local grep_pattern=$2
    echo -e "\n正在清理 ${process_name} 进程..."
    # Must not kill the orchestrators daily_benchmark_bot.py / run_benchmark_scheduler.py.
    PIDS=$(ps -ef | grep "${grep_pattern}" | grep -v grep | grep -v "daily_benchmark_bot" | grep -v "run_benchmark_scheduler" | awk '{print $2}')
    if [ -n "${PIDS}" ]; then
        echo "找到进程PID：${PIDS}"
        echo "${PIDS}" | xargs kill -9
        echo "${process_name} 进程已终止"
    else
        echo "未找到 ${process_name} 相关进程，无需清理"
    fi
}

# Sequential cleanup with a 10s gap between the two sweeps.
cleanup_all_processes() {
    cleanup_single_process "Python" "python"
    wait_10s "Python进程清理完成，准备清理VLLM进程"
    cleanup_single_process "VLLM" "VLLM"
}

process_scenario_data() {
    local scenario_desc=$1
    local input_len=$2
    local output_len=$3
    local model_name=$4
    local tensor_parallel_size=$5
    local main_output_dir=$6
    local device_type=${7:-910B3(A2)}

    echo -e "\n======================================"
    echo "处理场景数据：${scenario_desc}"
    echo "======================================"

    local aclgraph_dir="${main_output_dir}/result_input_${input_len}_output_${output_len}_aclgraph_${model_name}"
    local xlite_full_dir="${main_output_dir}/result_input_${input_len}_output_${output_len}_xlite_full_${model_name}"
    local xlite_decode_only_dir="${main_output_dir}/result_input_${input_len}_output_${output_len}_xlite_decode_only_${model_name}"

    if [ ! -d "${aclgraph_dir}" ]; then
        echo "警告：目录 ${aclgraph_dir} 不存在，跳过数据处理"
        return 1
    fi
    if [ ! -d "${xlite_full_dir}" ]; then
        echo "警告：目录 ${xlite_full_dir} 不存在，跳过数据处理"
        return 1
    fi
    if [ ! -d "${xlite_decode_only_dir}" ]; then
        echo "警告：目录 ${xlite_decode_only_dir} 不存在，跳过数据处理"
        return 1
    fi

    local date_suffix=$(date +%Y%m%d)
    local output_file="${main_output_dir}/benchmark_comparison_${model_name}_input${input_len}_output${output_len}_tp${tensor_parallel_size}_${date_suffix}.log"

    # Resume: an existing non-empty report must not be overwritten.
    if [ -s "${output_file}" ]; then
        echo "[续测] 对比报告已存在，跳过数据处理：${output_file}"
        return 0
    fi

    echo "调用 process_data.py 处理数据..."
    echo "  baseline-aclgraph: ${aclgraph_dir}"
    echo "  xlite-full: ${xlite_full_dir}"
    echo "  xlite-decode-only: ${xlite_decode_only_dir}"
    echo "  输出文件: ${output_file}"
    echo "  模型名称: ${model_name}"
    echo "  测试环境型号: ${device_type}"

    python process_data.py \
        "${aclgraph_dir}" \
        "${xlite_full_dir}" \
        "${xlite_decode_only_dir}" \
        -o "${output_file}" \
        -m "${model_name}" \
        -d "${device_type}"

    if [ $? -eq 0 ]; then
        echo -e "\n数据处理完成！报告已生成：${output_file}"
        return 0
    else
        echo -e "\n错误：数据处理失败"
        return 1
    fi
}

# ====================== Scenario tests ======================

echo -e "\n清理代理环境变量..."
unset https_proxy && unset http_proxy && unset HTTPS_PROXY && unset HTTP_PROXY
echo "代理环境变量已清理"

# Priority: arg2 > MAIN_OUTPUT_DIR_OVERRIDE > new timestamped dir; existing non-empty
# dir switches to resume mode.
if [[ -n "${RESUME_DIR_ARG}" ]]; then
    MAIN_OUTPUT_DIR="${RESUME_DIR_ARG}"
elif [[ -n "${MAIN_OUTPUT_DIR_OVERRIDE:-}" ]]; then
    MAIN_OUTPUT_DIR="${MAIN_OUTPUT_DIR_OVERRIDE}"
else
    MAIN_OUTPUT_DIR="benchmark_results_$(date +%Y%m%d_%H%M%S)"
fi
mkdir -p "${MAIN_OUTPUT_DIR}"

# Existing non-empty dir means resume mode.
RESUME_MODE=0
if [ -d "${MAIN_OUTPUT_DIR}" ] && [ -n "$(ls -A "${MAIN_OUTPUT_DIR}" 2>/dev/null)" ]; then
    RESUME_MODE=1
fi

echo -e "\n======================================"
echo "主输出目录：${MAIN_OUTPUT_DIR}"
if [ ${RESUME_MODE} -eq 1 ]; then
    echo "运行模式：断点续测（跳过已完成的 场景×服务×并发度，仅补跑未完成项）"
else
    echo "运行模式：全新测试"
fi
echo "======================================"

total_start_time=$(date +%s)
total_start_time_formatted=$(date "+%Y-%m-%d %H:%M:%S")

# Model-level server params (one server covers all scenarios, so mml/mns take the
# max; paged KV makes them upper bounds only — no pre-allocation). DEFAULT: 910B3(A2).
DEFAULT_MNBT=8192
DEFAULT_MNS=96
DEFAULT_MML=89600
DEFAULT_TP=8
# moe_quant_a3 on Ascend910(A3).
A3_MNBT=8192
A3_MNS=32
A3_MML=22768
A3_TP=16

# input_len|output_len|concurrency_list|multiplier_list (last two 1:1).
declare -A SCENARIOS_DEFAULT
SCENARIOS_DEFAULT[1]="512|512|1 16 32 48 64|10 10 10 10 10"
SCENARIOS_DEFAULT[2]="3584|1536|1 16 32|10 10 10"
SCENARIOS_DEFAULT[3]="8192|1024|1 16 32|10 10 10"
SCENARIOS_DEFAULT[4]="16384|1536|1 16|10 10"
SCENARIOS_DEFAULT[5]="32768|3072|1 8|10 10"
SCENARIOS_DEFAULT[6]="65536|6144|1 4|10 10"

declare -A SCENARIOS_A3
SCENARIOS_A3[1]="3584|1536|1 16 32|8 4 4"
SCENARIOS_A3[2]="8192|1024|1 16 32|8 4 4"
SCENARIOS_A3[3]="16384|1536|1 16 32|8 4 4"

# Re-selected per model inside the loop so all/quant modes keep A3-specific params.
declare -A SCENARIOS

declare -A MODEL_SCENARIO_COUNT
MODEL_SCENARIO_COUNT[moe]=6
MODEL_SCENARIO_COUNT[moe_quant]=6
MODEL_SCENARIO_COUNT[moe_quant_a3]=3
MODEL_SCENARIO_COUNT[glm5_2_dummy]=6
MODEL_SCENARIO_COUNT[glm53_flash_dummy]=6
MODEL_SCENARIO_COUNT[deepseek_v4_1_dummy]=6

declare -A MODEL_TEST_RESULTS

for model_type in "${TEST_MODELS[@]}"; do
    IFS='|' read -r TEST_MODEL TEST_MODEL_PATH TEST_N_LAYERS <<< "${MODELS[$model_type]}"
    TEST_N_LAYERS=${TEST_N_LAYERS:-0}

    MODEL_SCENARIO_LIMIT=${MODEL_SCENARIO_COUNT[$model_type]}

    SCENARIOS=()
    device_type="910B3(A2)"
    if [ "${model_type}" = "moe_quant_a3" ]; then
        for k in "${!SCENARIOS_A3[@]}"; do SCENARIOS[$k]="${SCENARIOS_A3[$k]}"; done
        MNBT=${A3_MNBT}; MNS=${A3_MNS}; MML=${A3_MML}; TP=${A3_TP}
        device_type="Ascend910(A3)"
    else
        for k in "${!SCENARIOS_DEFAULT[@]}"; do SCENARIOS[$k]="${SCENARIOS_DEFAULT[$k]}"; done
        MNBT=${DEFAULT_MNBT}; MNS=${DEFAULT_MNS}; MML=${DEFAULT_MML}; TP=${DEFAULT_TP}
    fi

    # N_LAYERS/LF are read by online_api_server.sh; save/restore around this
    # iteration so later models are not affected.
    SAVED_N_LAYERS="${N_LAYERS:-}"
    SAVED_LF="${LF:-}"
    if [ "${TEST_N_LAYERS}" -gt 0 ]; then
        export N_LAYERS="${TEST_N_LAYERS}"
        export LF="dummy"
        echo "[dummy] ${TEST_MODEL}: 只跑前 ${TEST_N_LAYERS} 层"
    else
        unset N_LAYERS LF
    fi

    echo "======================================"
    echo "开始测试模型：${TEST_MODEL}"
    echo "测试场景数量：${MODEL_SCENARIO_LIMIT}"
    echo "服务启动参数：mnbt=${MNBT} mns=${MNS} mml=${MML} tp=${TP}"
    echo "======================================"

    MODEL_TEST_RESULTS[$TEST_MODEL]=""

    # Each service starts once; artifacts use ${TEST_MODEL} (served_name) so
    # process_scenario_data can find them.
    run_service_all_scenarios "xlite_decode_only" "xlite_decode_only" "${TEST_MODEL_PATH}" \
        "${MNBT}" "${MNS}" "${MML}" "${TP}" "${MAIN_OUTPUT_DIR}" "${TEST_MODEL}"
    wait_10s "xlite_decode_only 完成，准备 xlite_full_mode"

    run_service_all_scenarios "xlite_full_mode" "xlite_full" "${TEST_MODEL_PATH}" \
        "${MNBT}" "${MNS}" "${MML}" "${TP}" "${MAIN_OUTPUT_DIR}" "${TEST_MODEL}"
    wait_10s "xlite_full_mode 完成，准备 aclgraph"

    run_service_all_scenarios "aclgraph" "aclgraph" "${TEST_MODEL_PATH}" \
        "${MNBT}" "${MNS}" "${MML}" "${TP}" "${MAIN_OUTPUT_DIR}" "${TEST_MODEL}"

    # Top-level loop (not in a function): `local` is unusable here and would exit
    # under set -u as an unbound variable.
    for ((i=1; i<=MODEL_SCENARIO_LIMIT; i++)); do
        IFS='|' read -r input_len output_len concurrency_list num_prompts_multiplier_list <<< "${SCENARIOS[$i]}"
        if ! process_scenario_data "${TEST_MODEL}_场景${i}：输入${input_len}token,输出${output_len}token" \
            "${input_len}" "${output_len}" "${TEST_MODEL}" "${TP}" "${MAIN_OUTPUT_DIR}" "${device_type}"; then
            echo -e "\n警告：场景${i}数据处理失败，继续下一个场景"
            MODEL_TEST_RESULTS[$TEST_MODEL]="${MODEL_TEST_RESULTS[$TEST_MODEL]}场景${i}：输入${input_len}token,输出${output_len}token,并发数：${concurrency_list},tensor_parallel_size：${TP} - 数据处理失败\n"
        else
            MODEL_TEST_RESULTS[$TEST_MODEL]="${MODEL_TEST_RESULTS[$TEST_MODEL]}场景${i}：输入${input_len}token,输出${output_len}token,并发数：${concurrency_list},tensor_parallel_size：${TP} - 数据对比成功\n"
        fi
    done

    echo -e "\n======================================"
    echo "模型 ${TEST_MODEL} 的测试场景全部执行完成！"
    echo "======================================"

    if [ -n "${SAVED_N_LAYERS}" ]; then
        export N_LAYERS="${SAVED_N_LAYERS}"
    else
        unset N_LAYERS
    fi
    if [ -n "${SAVED_LF}" ]; then
        export LF="${SAVED_LF}"
    else
        unset LF
    fi
done

total_end_time=$(date +%s)
total_end_time_formatted=$(date "+%Y-%m-%d %H:%M:%S")
total_duration=$((total_end_time - total_start_time))
total_hours=$((total_duration / 3600))
total_minutes=$(((total_duration % 3600) / 60))
total_seconds=$((total_duration % 60))

# ====================== End of run ======================
echo -e "\n======================================"
echo "所有测试完成！"
echo "开始时间：${total_start_time_formatted}"
echo "结束时间：${total_end_time_formatted}"
echo "总耗时：${total_hours}小时 ${total_minutes}分钟 ${total_seconds}秒（${total_duration}秒）"
echo ""
echo "======================================"
echo "测试结果汇总："
echo "======================================"
for model_type in "${TEST_MODELS[@]}"; do
    IFS='|' read -r TEST_MODEL TEST_MODEL_PATH <<< "${MODELS[$model_type]}"
    MODEL_SCENARIO_LIMIT=${MODEL_SCENARIO_COUNT[$model_type]}

    echo ""
    echo "模型：${TEST_MODEL}"
    echo "测试场景数量：${MODEL_SCENARIO_LIMIT}"
    echo "场景测试结果："
    echo -e "${MODEL_TEST_RESULTS[$TEST_MODEL]}"
done
echo ""
echo "======================================"
echo "每个场景都测试了三种服务：Xlite Decode Only、Xlite Full、Aclgraph"
echo "======================================"
echo ""
echo "生成的对比报告文件："
date_suffix=$(date +%Y%m%d)
for model_type in "${TEST_MODELS[@]}"; do
    IFS='|' read -r TEST_MODEL TEST_MODEL_PATH <<< "${MODELS[$model_type]}"
    MODEL_SCENARIO_LIMIT=${MODEL_SCENARIO_COUNT[$model_type]}
    # SCENARIOS still holds the previous model's table here.
    declare -A _SUMMARY_SCENARIOS=()
    if [ "${model_type}" = "moe_quant_a3" ]; then
        for k in "${!SCENARIOS_A3[@]}"; do _SUMMARY_SCENARIOS[$k]="${SCENARIOS_A3[$k]}"; done
        _SUMMARY_TP=${A3_TP}
    else
        for k in "${!SCENARIOS_DEFAULT[@]}"; do _SUMMARY_SCENARIOS[$k]="${SCENARIOS_DEFAULT[$k]}"; done
        _SUMMARY_TP=${DEFAULT_TP}
    fi
    for ((i=1; i<=MODEL_SCENARIO_LIMIT; i++)); do
        IFS='|' read -r input_len output_len concurrency_list num_prompts_multiplier_list <<< "${_SUMMARY_SCENARIOS[$i]}"
        echo "  - ${MAIN_OUTPUT_DIR}/benchmark_comparison_${TEST_MODEL}_input${input_len}_output${output_len}_tp${_SUMMARY_TP}_${date_suffix}.log"
    done
done
echo ""
echo "======================================"
echo "所有测试结果已保存到主输出目录：${MAIN_OUTPUT_DIR}"
echo "======================================"
