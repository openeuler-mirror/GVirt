import argparse
import os
import re
from collections import defaultdict
from datetime import datetime


def extract_metrics_from_log(log_path):
    """Extract the key metrics from a single log file."""
    metrics = {
        "ttft_avg": None,
        "ttft_p99": None,
        "tpot_avg": None,
        "tpot_p99": None,
        "qps": None,
        "output_speed": None,
    }

    with open(log_path, encoding="utf-8") as f:
        content = f.read()

        ttft_avg_match = re.search(r"Mean TTFT \(ms\):\s+(\d+\.\d+)", content)
        ttft_p99_match = re.search(r"P99 TTFT \(ms\):\s+(\d+\.\d+)", content)
        tpot_avg_match = re.search(r"Mean TPOT \(ms\):\s+(\d+\.\d+)", content)
        tpot_p99_match = re.search(r"P99 TPOT \(ms\):\s+(\d+\.\d+)", content)
        qps_match = re.search(r"Request throughput \(req/s\):\s+(\d+\.\d+)", content)
        output_speed_match = re.search(r"Output token throughput \(tok/s\):\s+(\d+\.\d+)", content)

        if ttft_avg_match:
            metrics["ttft_avg"] = float(ttft_avg_match.group(1))
        if ttft_p99_match:
            metrics["ttft_p99"] = float(ttft_p99_match.group(1))
        if tpot_avg_match:
            metrics["tpot_avg"] = float(tpot_avg_match.group(1))
        if tpot_p99_match:
            metrics["tpot_p99"] = float(tpot_p99_match.group(1))
        if qps_match:
            metrics["qps"] = float(qps_match.group(1))
        if output_speed_match:
            metrics["output_speed"] = float(output_speed_match.group(1))

    return metrics


def parse_concurrency_from_filename(filename):
    """Extract the number after `concurrency` in a filename (used for sorting)."""
    match = re.search(r"concurrency(\d+)\.log", filename)
    return int(match.group(1)) if match else 0


def calculate_diff(new_val, base_val):
    """Compute the percentage difference (2 decimals)."""
    if base_val == 0 or new_val is None or base_val is None:
        return "N/A"
    diff = ((new_val - base_val) / base_val) * 100
    return f"{diff:.2f}%"


def format_metric(metrics, key):
    """Format a metric cell, using N/A when the log line is absent."""
    value = metrics.get(key)
    return f"{value:.2f}" if value is not None else "N/A"


def validate_folder_path(path):
    """Validate that a folder path exists."""
    if not os.path.isdir(path):
        raise argparse.ArgumentTypeError(f"无效的文件夹路径：{path}（路径不存在或不是文件夹）")
    return path


def main():
    parser = argparse.ArgumentParser(description="提取三个文件夹的日志指标并对比，生成汇总log")

    # Required: the three folder paths (baseline, xlite-full, xlite-decode-only in order).
    parser.add_argument("folder1", type=validate_folder_path, help="基准文件夹（对应 item: baseline-aclgraph）")
    parser.add_argument("folder2", type=validate_folder_path, help="对比文件夹1（对应 item: xlite-full）")
    parser.add_argument("folder3", type=validate_folder_path, help="对比文件夹2（对应 item: xlite-decode-only）")

    parser.add_argument(
        "-o",
        "--output",
        default="./benchmark_comparison.log",
        help="输出对比结果的log文件路径（默认：./benchmark_comparison.log）",
    )

    parser.add_argument("-m", "--model", default="Qwen3 32B", help="模型名称（默认：Qwen3 32B）")

    parser.add_argument("-d", "--device", default="910B3(A2)", help="测试环境型号（默认：910B3(A2)）")

    args = parser.parse_args()

    FOLDER1 = args.folder1
    FOLDER2 = args.folder2
    FOLDER3 = args.folder3
    OUTPUT_LOG = args.output
    MODEL_NAME = args.model
    DEVICE_TYPE = args.device

    # Collect log files across folders (key: filename, value: {folder: metrics}).
    file_metrics = defaultdict(dict)
    folders = [FOLDER1, FOLDER2, FOLDER3]

    for folder in folders:
        for filename in os.listdir(folder):
            if filename.endswith(".log") and "concurrency" in filename:
                log_path = os.path.join(folder, filename)
                metrics = extract_metrics_from_log(log_path)
                if any(value is not None for value in metrics.values()):
                    file_metrics[filename][folder] = metrics

    valid_files = [
        filename for filename, folder_data in file_metrics.items() if all(folder in folder_data for folder in folders)
    ]

    if not valid_files:
        print("错误：未找到三个文件夹共有的log文件（需文件名完全一致，且包含concurrency关键字）")
        return

    valid_files.sort(key=parse_concurrency_from_filename)

    table_lines = []
    table_lines.append("| maxconcurrency | item | TTFT(ms) |  | TPOT(ms) |  | QPS (req/s) | OutputSpeed (token/s) |")
    table_lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    table_lines.append("|  |  | Avg | P99 | Avg | P99 |  |  |")

    for filename in valid_files:
        concurrency = parse_concurrency_from_filename(filename)
        folder_data = file_metrics[filename]

        base_metrics = folder_data.get(FOLDER1, {})
        full_metrics = folder_data.get(FOLDER2, {})
        decode_only_metrics = folder_data.get(FOLDER3, {})

        table_lines.append(
            f"| {concurrency} | baseline-aclgraph | "
            f"{format_metric(base_metrics, 'ttft_avg')} | {format_metric(base_metrics, 'ttft_p99')} | "
            f"{format_metric(base_metrics, 'tpot_avg')} | {format_metric(base_metrics, 'tpot_p99')} | "
            f"{format_metric(base_metrics, 'qps')} | {format_metric(base_metrics, 'output_speed')} |"
        )

        table_lines.append(
            f"| {concurrency} | xlite-full | "
            f"{format_metric(full_metrics, 'ttft_avg')} | {format_metric(full_metrics, 'ttft_p99')} | "
            f"{format_metric(full_metrics, 'tpot_avg')} | {format_metric(full_metrics, 'tpot_p99')} | "
            f"{format_metric(full_metrics, 'qps')} | {format_metric(full_metrics, 'output_speed')} |"
        )

        table_lines.append(
            f"| {concurrency} | xlite-decode-only | "
            f"{format_metric(decode_only_metrics, 'ttft_avg')} | "
            f"{format_metric(decode_only_metrics, 'ttft_p99')} | "
            f"{format_metric(decode_only_metrics, 'tpot_avg')} | "
            f"{format_metric(decode_only_metrics, 'tpot_p99')} | "
            f"{format_metric(decode_only_metrics, 'qps')} | "
            f"{format_metric(decode_only_metrics, 'output_speed')} |"
        )

        diff1_ttft_avg = calculate_diff(full_metrics.get("ttft_avg"), base_metrics.get("ttft_avg"))
        diff1_ttft_p99 = calculate_diff(full_metrics.get("ttft_p99"), base_metrics.get("ttft_p99"))
        diff1_tpot_avg = calculate_diff(full_metrics.get("tpot_avg"), base_metrics.get("tpot_avg"))
        diff1_tpot_p99 = calculate_diff(full_metrics.get("tpot_p99"), base_metrics.get("tpot_p99"))
        diff1_qps = calculate_diff(full_metrics.get("qps"), base_metrics.get("qps"))
        diff1_output_speed = calculate_diff(full_metrics.get("output_speed"), base_metrics.get("output_speed"))

        table_lines.append(
            f"| {concurrency} | diff1 | "
            f"{diff1_ttft_avg} | {diff1_ttft_p99} | "
            f"{diff1_tpot_avg} | {diff1_tpot_p99} | "
            f"{diff1_qps} | {diff1_output_speed} |"
        )

        diff2_ttft_avg = calculate_diff(decode_only_metrics.get("ttft_avg"), base_metrics.get("ttft_avg"))
        diff2_ttft_p99 = calculate_diff(decode_only_metrics.get("ttft_p99"), base_metrics.get("ttft_p99"))
        diff2_tpot_avg = calculate_diff(decode_only_metrics.get("tpot_avg"), base_metrics.get("tpot_avg"))
        diff2_tpot_p99 = calculate_diff(decode_only_metrics.get("tpot_p99"), base_metrics.get("tpot_p99"))
        diff2_qps = calculate_diff(decode_only_metrics.get("qps"), base_metrics.get("qps"))
        diff2_output_speed = calculate_diff(decode_only_metrics.get("output_speed"), base_metrics.get("output_speed"))

        table_lines.append(
            f"| {concurrency} | diff2 | "
            f"{diff2_ttft_avg} | {diff2_ttft_p99} | "
            f"{diff2_tpot_avg} | {diff2_tpot_p99} | "
            f"{diff2_qps} | {diff2_output_speed} |"
        )

        table_lines.append("|  |  |  |  |  |  |  |  |")

    with open(OUTPUT_LOG, "w", encoding="utf-8") as f:
        current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        f.write(f"## {MODEL_NAME} TPS {DEVICE_TYPE} Online Inference Performance Comparison\n")
        f.write(f"- Report Generated Time: {current_time}\n")
        f.write("- aclgraph: main\n")
        f.write("- xlite-full: main + xlite-full\n")
        f.write("- xlite-decode-only: main + xlite-decode-only\n")
        f.write("- diff1: Performance comparison between xlite-full and aclgraph\n")
        f.write("- diff2: Performance comparison between xlite-decode-only and aclgraph\n\n")
        f.write("\n".join(table_lines).rstrip("\n"))

    print(f"对比结果已成功写入：{OUTPUT_LOG}")
    print(f"共处理 {len(valid_files)} 组同名文件")
    print("文件夹对应关系：")
    print(f"   - baseline-aclgraph: {FOLDER1}")
    print(f"   - xlite-full: {FOLDER2}")
    print(f"   - xlite-decode-only: {FOLDER3}")


if __name__ == "__main__":
    main()
