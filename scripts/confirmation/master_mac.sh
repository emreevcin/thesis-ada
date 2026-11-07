#!/usr/bin/env bash
# ==============================================================================
# Master Pipeline Orchestrator for Mac M3 Pro (MPS FP32)
# Waits for active Stage 1 (PID 10003) to complete, then automatically executes:
#   1. Train source exposure checkpoints for k=10 and k=20 (~40 mins on MPS)
#   2. Stage 3 Source Exposure for trial 76962 (500 traj, ~12.6h)
#   3. Stage 3 Source Exposure for trial 76964 (500 traj, ~12.6h)
#   4. Stage 3 Source Exposure for trial 76960 (500 traj, ~12.6h)
# ==============================================================================

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_DIR"

PYTHON="/Users/emreevcin/Projects/active_learning_pipeline/.venv/bin/python"
LOG_DIR="$REPO_DIR/results/confirmation/orchestration"
mkdir -p "$LOG_DIR"
MASTER_LOG="$LOG_DIR/mac_session_$(date '+%Y%m%d_%H%M%S').log"

echo "=========================================================="
echo "Master Mac M3 Pro Runner"
echo "Current Time: $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "Python:       $PYTHON"
echo "Master Log:   $MASTER_LOG"
echo "=========================================================="

# Wait for PID 10003 if still alive
ACTIVE_PID="10003"
if ps -p "$ACTIVE_PID" > /dev/null 2>&1; then
    echo "Waiting for active Stage 1 process (PID $ACTIVE_PID) to complete..." | tee -a "$MASTER_LOG"
    while ps -p "$ACTIVE_PID" > /dev/null 2>&1; do
        sleep 30
    done
    echo "[$(date '+%H:%M:%S')] Stage 1 PID $ACTIVE_PID finished!" | tee -a "$MASTER_LOG"
fi

# Step 1: Train exposure checkpoints k=10
echo "[$(date '+%H:%M:%S')] Training Source Exposure Checkpoints (k=10)..." | tee -a "$MASTER_LOG"
"$PYTHON" -u scripts/cifar_source_validation/train_exposure_checkpoints.py \
    --variant limited_k10 \
    --device mps \
    2>&1 | tee -a "$MASTER_LOG"

# Step 2: Train exposure checkpoints k=20
echo "[$(date '+%H:%M:%S')] Training Source Exposure Checkpoints (k=20)..." | tee -a "$MASTER_LOG"
"$PYTHON" -u scripts/cifar_source_validation/train_exposure_checkpoints.py \
    --variant limited_k20 \
    --device mps \
    2>&1 | tee -a "$MASTER_LOG"

# Step 3: Run Exposure trial 76962
echo "[$(date '+%H:%M:%S')] LAUNCHING Stage 3 Exposure Trial 76962..." | tee -a "$MASTER_LOG"
"$PYTHON" -u scripts/confirmation/run_source_exposure.py \
    --trials 76962 \
    --device mps \
    2>&1 | tee -a "$MASTER_LOG"

# Step 4: Run Exposure trial 76964
echo "[$(date '+%H:%M:%S')] LAUNCHING Stage 3 Exposure Trial 76964..." | tee -a "$MASTER_LOG"
"$PYTHON" -u scripts/confirmation/run_source_exposure.py \
    --trials 76964 \
    --device mps \
    2>&1 | tee -a "$MASTER_LOG"

# Step 5: Run Exposure trial 76960
echo "[$(date '+%H:%M:%S')] LAUNCHING Stage 3 Exposure Trial 76960..." | tee -a "$MASTER_LOG"
"$PYTHON" -u scripts/confirmation/run_source_exposure.py \
    --trials 76960 \
    --device mps \
    2>&1 | tee -a "$MASTER_LOG"

echo "==========================================================" | tee -a "$MASTER_LOG"
echo "Mac Master Session completed at: $(date '+%Y-%m-%d %H:%M:%S %Z')" | tee -a "$MASTER_LOG"
echo "==========================================================" | tee -a "$MASTER_LOG"
