#!/usr/bin/env bash
# Build with msprof source mappings and run coverage for the reduced kernel smoke suite.
# Example: GRES=npu:8 TIME=02:00:00 COVERAGE_TIMEOUT=100m ./job_smoke_coverage.sh
# Additional arguments are forwarded to tests/kernel_coverage.py.
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PARTITION=${PARTITION:-batch}
GRES=${GRES:-npu:2}
MEM=${MEM:-64G}
TIME=${TIME:-01:30:00}
IMAGE=${IMAGE:-192.168.0.223:5000/base/vllm-ascend:v0.30.0rc2-a3}
MAX_JOBS=${MAX_JOBS:-16}
BUILD_DIR=${BUILD_DIR:-$REPO/build-coverage}
BUILD_TIMEOUT=${BUILD_TIMEOUT:-20m}
COVERAGE_TIMEOUT=${COVERAGE_TIMEOUT:-60m}
BIND=${BIND:-/mnt/sdb/ipr}
READELF=${READELF:-/mnt/sdb/ipr/.linuxbrew/bin/readelf}
export REPO IMAGE MAX_JOBS BUILD_DIR BUILD_TIMEOUT COVERAGE_TIMEOUT BIND MEM READELF

QUOTED_ARGS=""
for arg in "$@"; do
    printf -v quoted '%q' "$arg"
    QUOTED_ARGS+="$quoted "
done
export QUOTED_ARGS

# Exact device binds are required: exposing unallocated chips makes CANN enumerate zero NPUs.
# shellcheck disable=SC2016,SC2046
slurm-docker-shell --partition="$PARTITION" --gres="$GRES" --time="$TIME" -- bash -c '
set -euo pipefail
: "${ASCEND_SLURM_ALLOCATED_NPUS:?missing Slurm NPU allocation}"
echo "Allocated NPUs: $ASCEND_SLURM_ALLOCATED_NPUS"
if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    docker pull "$IMAGE"
fi

docker run --rm \
    $(slurm-docker-binds -d "$ASCEND_SLURM_ALLOCATED_NPUS") \
    -e ASCEND_SLURM_ALLOCATED_NPUS="$ASCEND_SLURM_ALLOCATED_NPUS" \
    -e REPO="$REPO" \
    -e MAX_JOBS="$MAX_JOBS" \
    -e BUILD_DIR="$BUILD_DIR" \
    -e BUILD_TIMEOUT="$BUILD_TIMEOUT" \
    -e COVERAGE_TIMEOUT="$COVERAGE_TIMEOUT" \
    -e READELF="$READELF" \
    -e QUOTED_ARGS="$QUOTED_ARGS" \
    -m "$MEM" \
    -v "$BIND:$BIND" \
    "$IMAGE" bash -c "
set -euo pipefail
cd \"$REPO\"
export ASCEND_RT_VISIBLE_DEVICES=\$(slurm-docker-npumgr)
echo \"Visible logical NPUs: \$ASCEND_RT_VISIBLE_DEVICES\"
python -c \"import torch, torch_npu; count = torch.npu.device_count(); print(f\\\"torch NPU count: {count}\\\"); assert count > 0\"

export XLITE_BUILD_TEMP=\"$BUILD_DIR\"
export CMAKE_BUILD_TYPE=RelWithDebInfo
timeout --kill-after=30s \"$BUILD_TIMEOUT\" \
    python -m pip install --force-reinstall --no-deps --no-build-isolation -v -e .

timeout --kill-after=1m \"$COVERAGE_TIMEOUT\" \
    python tests/kernel_coverage.py \
    --manifest \"$BUILD_DIR/aclrtlaunch_all.h\" \
    --all-kernels \
    --build-dir \"$BUILD_DIR\" \
    --readelf \"$READELF\" \
    --nodeid-file \"$REPO/tests/kernel_smoke_cases.txt\" \
    $QUOTED_ARGS
"
'
