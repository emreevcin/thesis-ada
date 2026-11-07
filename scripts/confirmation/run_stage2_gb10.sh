#!/usr/bin/env bash
# Stage 2 confirmation runner on GB10 (CUDA FP32)
# Supports Stage 2A, 2B, or full Stage 2 across non-uniform drift conditions.
# Respects thermal watcher, ~/al_runs/STOP, and deterministic FP32.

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

LOG_DIR="$REPO_DIR/results/confirmation/stage_2"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/gb10_stage2.log"

echo "=========================================================="
echo "Launching Stage 2 on GB10 CUDA"
echo "Log file: $LOG_FILE"
echo "Timestamp: $(date '+%Y-%m-%d %H:%M:%S')"
echo "=========================================================="

"$PYTHON" -u scripts/confirmation/run_stage2.py \
    --preset gb10 \
    --stop-file "$STOP_FILE" \
    "$@" 2>&1 | tee -a "$LOG_FILE"
