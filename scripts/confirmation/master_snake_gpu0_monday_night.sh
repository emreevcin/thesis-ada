#!/usr/bin/env bash
# ==============================================================================
# Master Pipeline Orchestrator for Snake GPU 1 (Linux GPU 0) - Monday Night / Tuesday Slot
# Slot: Monday 09 Nov 19:30 CET -> Tuesday 10 Nov 18:00 CET (22.5 continuous hours)
# Soft stop: 17:50 CET Tuesday (10 min buffer)
# Hard deadline: 18:00 CET Tuesday
#
# Workload Pipeline:
#   1. Stage 2B: Full Weighting trial 76961 remainder (~1,965 traj, ~10.85h -> finish ~06:20 Tue)
#   2. Stage 2B: Full Weighting trial 76962 (2,100 traj, ~11.60h -> finish ~17:50 Tue)
#
# Completion Milestone:
#   Completes the entire 23,750 confirmation matrix of the MSc thesis!
# ==============================================================================

set -euo pipefail

export TZ="Europe/Rome"
export CUDA_VISIBLE_DEVICES="0"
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

STOP_FILE="${HOME}/al_runs/STOP"
mkdir -p "$(dirname "$STOP_FILE")"
rm -f "$STOP_FILE"

LOG_DIR="$REPO_DIR/results/confirmation/orchestration"
mkdir -p "$LOG_DIR"
MASTER_LOG="$LOG_DIR/snake_gpu0_session_20261109_1930.log"

START_EPOCH=$(date -d "2026-11-09 19:30:00" +%s)
SOFT_STOP_EPOCH=$(date -d "2026-11-10 17:50:00" +%s)
HARD_DEADLINE_EPOCH=$(date -d "2026-11-10 18:00:00" +%s)

echo "=========================================================="
echo "Master Snake GPU 0 Runner (Slot: Mon 19:30 -> Tue 18:00)"
echo "Current Time:       $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "Scheduled Start:    $(date -d @$START_EPOCH '+%Y-%m-%d %H:%M:%S %Z')"
echo "Soft Stop:          $(date -d @$SOFT_STOP_EPOCH '+%Y-%m-%d %H:%M:%S %Z')"
echo "Hard Deadline:      $(date -d @$HARD_DEADLINE_EPOCH '+%Y-%m-%d %H:%M:%S %Z')"
echo "Python:             $PYTHON"
echo "Master Log:         $MASTER_LOG"
echo "=========================================================="

NOW=$(date +%s)
if [ "$START_EPOCH" -gt "$NOW" ]; then
    WAIT_SECS=$(( START_EPOCH - NOW ))
    echo "Waiting $WAIT_SECS seconds until start time (Monday 19:30 CET)..."
    sleep "$WAIT_SECS"
    echo "[$(date '+%H:%M:%S')] Start time reached! Waking up."
fi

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
# STEP 1: Stage 2B (Trial 76961 Full Weighting remainder)
# ------------------------------------------------------------------------------
if [ ! -f "$STOP_FILE" ]; then
    echo "==========================================================" | tee -a "$MASTER_LOG"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] LAUNCHING STEP 1: Stage 2B Trial 76961 (Full Weighting remainder)" | tee -a "$MASTER_LOG"
    echo "==========================================================" | tee -a "$MASTER_LOG"
    "$PYTHON" -u scripts/confirmation/run_stage2.py \
        --substage 2b \
        --trials 76961 \
        --device cuda \
        --stop-file "$STOP_FILE" \
        2>&1 | tee -a "$MASTER_LOG" || true
fi

# ------------------------------------------------------------------------------
# STEP 2: Stage 2B (Trial 76962 Full Weighting)
# ------------------------------------------------------------------------------
if [ ! -f "$STOP_FILE" ]; then
    echo "==========================================================" | tee -a "$MASTER_LOG"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] LAUNCHING STEP 2: Stage 2B Trial 76962 (Full Weighting)" | tee -a "$MASTER_LOG"
    echo "==========================================================" | tee -a "$MASTER_LOG"
    "$PYTHON" -u scripts/confirmation/run_stage2.py \
        --substage 2b \
        --trials 76962 \
        --device cuda \
        --stop-file "$STOP_FILE" \
        2>&1 | tee -a "$MASTER_LOG" || true
fi

echo "==========================================================" | tee -a "$MASTER_LOG"
echo "All Confirmation Experiments Finished: $(date '+%Y-%m-%d %H:%M:%S %Z')" | tee -a "$MASTER_LOG"
echo "==========================================================" | tee -a "$MASTER_LOG"
