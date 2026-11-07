#!/usr/bin/env bash
# Stage 1 confirmation runner on GB10 (CUDA FP32)
# Executes confirmation repeats 76960..76963 (4 repeats x 3 conditions x 250 = 3,000 trajectories)
# Respects AGENTS.md §4: thermal watcher running, ~/al_runs/STOP check, deterministic FP32.

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_DIR"

STOP_FILE="${HOME}/al_runs/STOP"
if [ -f "$STOP_FILE" ]; then
    echo "ERROR: STOP file present at $STOP_FILE. Aborting."
    exit 1
fi

PYTHON="${HOME}/al_0073/.venv/bin/python"
if [ ! -f "$PYTHON" ]; then
    PYTHON="${HOME}/Projects/active_learning_pipeline/.venv/bin/python"
fi
if [ ! -f "$PYTHON" ]; then
    PYTHON="python3"
fi

export CUBLAS_WORKSPACE_CONFIG=":4096:8"
export PYTHONPATH="$REPO_DIR:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4

LOG_DIR="$REPO_DIR/results/confirmation/stage_1"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/gb10_stage1.log"

echo "=========================================================="
echo "Launching Stage 1 on GB10 CUDA (Trials 76960..76964)"
echo "Log file: $LOG_FILE"
echo "Timestamp: $(date '+%Y-%m-%d %H:%M:%S')"
echo "=========================================================="

"$PYTHON" -u scripts/confirmation/run_stage1.py \
    --preset gb10 \
    --stop-file "$STOP_FILE" \
    "$@" 2>&1 | tee -a "$LOG_FILE"
