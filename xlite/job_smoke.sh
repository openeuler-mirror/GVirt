#!/usr/bin/env bash
# Run the reduced kernel suite. Example: GRES=npu:8 TIME=01:00:00 ./job_smoke.sh -n auto
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PARTITION=${PARTITION:-batch}
GRES=${GRES:-npu:1}
MEM=${MEM:-64G}
TIME=${TIME:-00:40:00}
IMAGE=${IMAGE:-192.168.0.223:5000/base/vllm-ascend:v0.30.0rc2-a3}
export IMAGE MEM REPO

QUOTED_ARGS=""
for arg in "$@"; do
    printf -v quoted '%q' "$arg"
    QUOTED_ARGS+="$quoted "
done
export QUOTED_ARGS

# shellcheck disable=SC2016,SC2046
slurm-docker-shell --partition="$PARTITION" --gres="$GRES" --time="$TIME" -- bash -c '
set -euo pipefail
: "${ASCEND_SLURM_ALLOCATED_NPUS:?missing Slurm NPU allocation}"
echo "Allocated NPUs: $ASCEND_SLURM_ALLOCATED_NPUS"
if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    docker pull "$IMAGE"
fi

docker run --rm \
    $(ascend-npu-binds "$ASCEND_SLURM_ALLOCATED_NPUS") \
    -e ASCEND_SLURM_ALLOCATED_NPUS="$ASCEND_SLURM_ALLOCATED_NPUS" \
    -e QUOTED_ARGS="$QUOTED_ARGS" \
    -m "$MEM" \
    -v /mnt/sdb/ipr:/mnt/sdb/ipr \
    "$IMAGE" bash -c "
set -euo pipefail
cd \"$REPO\"
python -m pip install --force-reinstall --no-deps --no-build-isolation -v -e .
python tests/kernel_smoke.py $QUOTED_ARGS
"
'
