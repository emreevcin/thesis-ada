#!/usr/bin/env bash
# ==============================================================================
# Master Pipeline Orchestrator for Snake GPU 1 (Linux GPU 0)
# Slot: Saturday 07 Nov 15:00 CET -> Sunday 08 Nov 15:30 CET (24.5 continuous hours)
# Soft stop: 15:20 CET Sunday (10 min buffer)
# Hard deadline: 15:30 CET Sunday
#
# Workload Pipeline:
#   1. Stage 1: Complete remaining 495 traj of trial 76964 (~2.75h -> finish ~17:45)
#   2. Stage 2A: Non-uniform drift baselines trial 76964 (1,400 traj, ~7.8h -> finish ~01:30 Sun)
#   3. Stage 2B: Non-uniform drift weighting trial 76964 (2,100 traj, ~11.7h -> finish ~13:10 Sun)
#   4. Stage 3: Source exposure ablation trial 76964 (500 traj, ~2.8h -> runs until 15:20)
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
MASTER_LOG="$LOG_DIR/snake_gpu0_session_20261107_1500.log"

START_EPOCH=$(date -d "2026-11-07 15:00:00" +%s)
SOFT_STOP_EPOCH=$(date -d "2026-11-08 15:20:00" +%s)
HARD_DEADLINE_EPOCH=$(date -d "2026-11-08 15:30:00" +%s)

echo "=========================================================="
echo "Master Snake GPU 0 Runner (Slot: Sat 15:00 -> Sun 15:30)"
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
    echo "Waiting $WAIT_SECS seconds until start time (15:00 CET)..."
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
# STEP 1: Stage 1 (Trial 76964 finish remaining)
# ------------------------------------------------------------------------------
if [ ! -f "$STOP_FILE" ]; then
    echo "==========================================================" | tee -a "$MASTER_LOG"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] LAUNCHING STEP 1: Stage 1 Trial 76964" | tee -a "$MASTER_LOG"
    echo "==========================================================" | tee -a "$MASTER_LOG"
    "$PYTHON" -u scripts/confirmation/run_stage1.py \
        --trials 76964 \
        --device cuda \
        --stop-file "$STOP_FILE" \
        2>&1 | tee -a "$MASTER_LOG" || true
fi

# ------------------------------------------------------------------------------
# STEP 2: Stage 2A (Trial 76964 Equal Baselines)
# ------------------------------------------------------------------------------
if [ ! -f "$STOP_FILE" ]; then
    echo "==========================================================" | tee -a "$MASTER_LOG"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] LAUNCHING STEP 2: Stage 2A Trial 76964 (Equal Baselines)" | tee -a "$MASTER_LOG"
    echo "==========================================================" | tee -a "$MASTER_LOG"
    "$PYTHON" -u scripts/confirmation/run_stage2.py \
        --substage 2a \
        --trials 76964 \
        --device cuda \
        --stop-file "$STOP_FILE" \
        2>&1 | tee -a "$MASTER_LOG" || true
fi

# ------------------------------------------------------------------------------
# STEP 3: Stage 2B (Trial 76964 Full Weighting)
# ------------------------------------------------------------------------------
if [ ! -f "$STOP_FILE" ]; then
    echo "==========================================================" | tee -a "$MASTER_LOG"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] LAUNCHING STEP 3: Stage 2B Trial 76964 (Full Weighting)" | tee -a "$MASTER_LOG"
    echo "==========================================================" | tee -a "$MASTER_LOG"
    "$PYTHON" -u scripts/confirmation/run_stage2.py \
        --substage 2b \
        --trials 76964 \
        --device cuda \
        --stop-file "$STOP_FILE" \
        2>&1 | tee -a "$MASTER_LOG" || true
fi

# ------------------------------------------------------------------------------
# STEP 4: Stage 2A (Trial 76961 Equal Baselines) - Attacking Stage 2 Bottleneck
# ------------------------------------------------------------------------------
if [ ! -f "$STOP_FILE" ]; then
    echo "==========================================================" | tee -a "$MASTER_LOG"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] LAUNCHING STEP 4: Stage 2A Trial 76961 (Equal Baselines)" | tee -a "$MASTER_LOG"
    echo "==========================================================" | tee -a "$MASTER_LOG"
    "$PYTHON" -u scripts/confirmation/run_stage2.py \
        --substage 2a \
        --trials 76961 \
        --device cuda \
        --stop-file "$STOP_FILE" \
        2>&1 | tee -a "$MASTER_LOG" || true
fi

echo "==========================================================" | tee -a "$MASTER_LOG"
echo "Session completed at: $(date '+%Y-%m-%d %H:%M:%S %Z')" | tee -a "$MASTER_LOG"
echo "==========================================================" | tee -a "$MASTER_LOG"
