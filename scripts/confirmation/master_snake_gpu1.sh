#!/usr/bin/env bash
# ==============================================================================
# Master Pipeline Orchestrator for Snake GPU 2 (Linux GPU 1)
# Slot: Sunday 08 Nov 09:00 CET -> Sunday 08 Nov 18:00 CET (9 continuous hours)
# Soft stop: 17:50 CET Sunday (10 min buffer)
# Hard deadline: 18:00 CET Sunday
#
# Workload Pipeline:
#   1. Stage 2A: Non-uniform drift baselines trial 76963 (1,400 traj, ~7.8h -> finish ~16:45)
#   2. Stage 3: Source exposure ablation trial 76963 (500 traj, ~2.8h -> runs until 17:50 soft stop)
# ==============================================================================

set -euo pipefail

export TZ="Europe/Rome"
export CUDA_VISIBLE_DEVICES="1"
export CUBLAS_WORKSPACE_CONFIG=":4096:8"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_DIR"

PYTHON="/experiments/emree00/conda_envs/thesis_cuda/bin/python"
if [ ! -f "$PYTHON" ]; then
    PYTHON="python3"
fi

STOP_FILE="${HOME}/al_runs/STOP_GPU1"
mkdir -p "$(dirname "$STOP_FILE")"
rm -f "$STOP_FILE"

LOG_DIR="$REPO_DIR/results/confirmation/orchestration"
mkdir -p "$LOG_DIR"
MASTER_LOG="$LOG_DIR/snake_gpu1_session_20261108_0900.log"

START_EPOCH=$(date -d "2026-11-08 09:00:00" +%s)
SOFT_STOP_EPOCH=$(date -d "2026-11-08 17:50:00" +%s)
HARD_DEADLINE_EPOCH=$(date -d "2026-11-08 18:00:00" +%s)

echo "=========================================================="
echo "Master Snake GPU 1 Runner (Slot: Sun 09:00 -> Sun 18:00)"
echo "Current Time:       $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "Scheduled Start:    $(date -d @$START_EPOCH '+%Y-%m-%d %H:%M:%S %Z')"
echo "Soft Stop:          $(date -d @$SOFT_STOP_EPOCH '+%Y-%m-%d %H:%M:%S %Z')"
echo "Hard Deadline:      $(date -d @$HARD_DEADLINE_EPOCH '+%Y-%m-%d %H:%M:%S %Z')"
echo "Python:             $PYTHON"
echo "Master Log:         $MASTER_LOG"
echo "=========================================================="

# Sleep until start time if invoked early
NOW=$(date +%s)
if [ "$START_EPOCH" -gt "$NOW" ]; then
    WAIT_SECS=$(( START_EPOCH - NOW ))
    echo "Waiting $WAIT_SECS seconds until Sunday 09:00 CET start time..."
    sleep "$WAIT_SECS"
    echo "[$(date '+%H:%M:%S')] Start time reached! Waking up."
fi

# Launch background watchdog
(
    while true; do
        NOW=$(date +%s)
        if [ "$NOW" -ge "$SOFT_STOP_EPOCH" ]; then
            echo "[WATCHDOG $(date '+%H:%M:%S')] Soft deadline reached. Creating STOP file: $STOP_FILE" >> "$MASTER_LOG"
            touch "$STOP_FILE"
            break
        fi
        sleep 20
    done

    while true; do
        NOW=$(date +%s)
        if [ "$NOW" -ge "$HARD_DEADLINE_EPOCH" ]; then
            echo "[WATCHDOG $(date '+%H:%M:%S')] HARD DEADLINE REACHED! Freeing GPU." >> "$MASTER_LOG"
            pkill -P $$ || true
            break
        fi
        sleep 10
    done
) &
WATCHDOG_PID=$!
trap "kill $WATCHDOG_PID 2>/dev/null || true" EXIT

# ------------------------------------------------------------------------------
# STEP 1: Stage 2A (Trial 76963 Equal Baselines)
# ------------------------------------------------------------------------------
if [ ! -f "$STOP_FILE" ]; then
    echo "==========================================================" | tee -a "$MASTER_LOG"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] LAUNCHING STEP 1: Stage 2A Trial 76963 (Equal Baselines)" | tee -a "$MASTER_LOG"
    echo "==========================================================" | tee -a "$MASTER_LOG"
    "$PYTHON" -u scripts/confirmation/run_stage2.py \
        --substage 2a \
        --trials 76963 \
        --device cuda \
        --stop-file "$STOP_FILE" \
        2>&1 | tee -a "$MASTER_LOG" || true
fi

# ------------------------------------------------------------------------------
# STEP 2: Stage 2B (Trial 76963 Full Weighting) - Attacking Stage 2 Bottleneck
# ------------------------------------------------------------------------------
if [ ! -f "$STOP_FILE" ]; then
    echo "==========================================================" | tee -a "$MASTER_LOG"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] LAUNCHING STEP 2: Stage 2B Trial 76963 (Full Weighting)" | tee -a "$MASTER_LOG"
    echo "==========================================================" | tee -a "$MASTER_LOG"
    "$PYTHON" -u scripts/confirmation/run_stage2.py \
        --substage 2b \
        --trials 76963 \
        --device cuda \
        --stop-file "$STOP_FILE" \
        2>&1 | tee -a "$MASTER_LOG" || true
fi

echo "==========================================================" | tee -a "$MASTER_LOG"
echo "Session completed at: $(date '+%Y-%m-%d %H:%M:%S %Z')" | tee -a "$MASTER_LOG"
echo "==========================================================" | tee -a "$MASTER_LOG"
