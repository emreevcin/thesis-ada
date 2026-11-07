#!/usr/bin/env bash
# Stage 1 confirmation runner on Mac M3 Pro (MPS FP32)
# Executes confirmation repeats 76965 and 76966 (2 repeats x 3 conditions x 250 = 1,500 trajectories)

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_DIR"

PYTHON="${HOME}/Projects/active_learning_pipeline/.venv/bin/python"
if [ ! -f "$PYTHON" ]; then
    PYTHON="python3"
fi

export PYTHONPATH="$REPO_DIR:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

LOG_DIR="$REPO_DIR/results/confirmation/stage_1"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/mac_stage1.log"

echo "=========================================================="
echo "Launching Stage 1 on Mac M3 Pro MPS (Trials 76965, 76966)"
echo "Log file: $LOG_FILE"
echo "Timestamp: $(date '+%Y-%m-%d %H:%M:%S')"
echo "=========================================================="

"$PYTHON" -u scripts/confirmation/run_stage1.py \
    --preset mac \
    "$@" 2>&1 | tee -a "$LOG_FILE"
