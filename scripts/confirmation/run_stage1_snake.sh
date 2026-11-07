#!/usr/bin/env bash
# Stage 1 confirmation runner on Snake (PoliMi DEIB - 2x NVIDIA RTX A6000)
# Supports time-window / booked slot execution with automatic graceful stop.
# All times are interpreted in Europe/Rome (CET / UTC+1) timezone.
#
# Usage examples:
#   # Slot 1: Starts at 03:30 AM CET, stops at 09:30 AM CET (10 min buffer -> 09:20):
#   ./scripts/confirmation/run_stage1_snake.sh --gpu 1 --trials 76964 --start-at "03:30" --end-at "09:30"
#
#   # Slot 2: Starts at 15:00 today, runs until Monday morning 09:00 AM CET:
#   ./scripts/confirmation/run_stage1_snake.sh --gpu 0 --trials "76964 76967" --start-at "15:00" --end-at "2026-11-09 09:00"

set -euo pipefail

export TZ="Europe/Rome"

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_DIR"

GPU_ID="1"
DURATION_HOURS=""
START_AT=""
END_AT=""
BUFFER_MINUTES=10
TRIALS="76964 76967"
STOP_FILE="${HOME}/al_runs/STOP"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpu)
            GPU_ID="$2"
            shift 2
            ;;
        --start-at)
            START_AT="$2"
            shift 2
            ;;
        --end-at)
            END_AT="$2"
            shift 2
            ;;
        --duration-hours)
            DURATION_HOURS="$2"
            shift 2
            ;;
        --buffer-minutes)
            BUFFER_MINUTES="$2"
            shift 2
            ;;
        --trials)
            TRIALS="$2"
            shift 2
            ;;
        --stop-file)
            STOP_FILE="$2"
            shift 2
            ;;
        -h|--help)
            echo "Usage: $0 [--gpu 0|1] [--trials '76964 ...'] [--start-at 'HH:MM'] [--end-at 'HH:MM'|'YYYY-MM-DD HH:MM'] [--buffer-minutes 10]"
            exit 0
            ;;
        *)
            echo "Unknown argument: $1"
            exit 1
            ;;
    esac
done

export CUDA_VISIBLE_DEVICES="$GPU_ID"
export CUBLAS_WORKSPACE_CONFIG=":4096:8"
export PYTHONPATH="$REPO_DIR:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

mkdir -p "$(dirname "$STOP_FILE")"
rm -f "$STOP_FILE"

PYTHON="/experiments/emree00/conda_envs/thesis_cuda/bin/python"
if [ ! -f "$PYTHON" ]; then
    PYTHON="python3"
fi

LOG_DIR="$REPO_DIR/results/confirmation/stage_1"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/snake_gpu${GPU_ID}_stage1.log"

echo "=========================================================="
echo "Stage 1 Snake Slot Runner (PoliMi DEIB)"
echo "Current Time (Rome/Milan): $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "GPU Selected:              $GPU_ID"
echo "Trials:                    $TRIALS"
echo "Python Env:                $PYTHON"
echo "Log File:                  $LOG_FILE"

# Handle --start-at
if [ -n "$START_AT" ]; then
    START_EPOCH=$(date -d "$START_AT" +%s 2>/dev/null || python3 -c "
import datetime, sys
now = datetime.datetime.now()
try:
    target = datetime.datetime.strptime('$START_AT', '%Y-%m-%d %H:%M')
except ValueError:
    t = datetime.datetime.strptime('$START_AT', '%H:%M').time()
    target = datetime.datetime.combine(now.date(), t)
    if target < now:
        target += datetime.timedelta(days=1)
print(int(target.timestamp()))
")
    NOW=$(date +%s)
    if [ "$START_EPOCH" -gt "$NOW" ]; then
        WAIT_SECS=$(( START_EPOCH - NOW ))
        echo "Scheduled Start:           $(date -d @$START_EPOCH '+%Y-%m-%d %H:%M:%S %Z')"
        echo "Waiting $WAIT_SECS seconds ($(( WAIT_SECS / 60 )) minutes) until start time..."
        sleep "$WAIT_SECS"
        echo "[$(date '+%H:%M:%S')] Start time reached! Waking up."
    fi
fi

# Calculate deadline
DEADLINE_EPOCH=""
if [ -n "$DURATION_HOURS" ]; then
    DURATION_SECS=$(python3 -c "print(int(float('$DURATION_HOURS') * 3600))")
    ACTUAL_START=$(date +%s)
    DEADLINE_EPOCH=$(( ACTUAL_START + DURATION_SECS ))
elif [ -n "$END_AT" ]; then
    DEADLINE_EPOCH=$(date -d "$END_AT" +%s 2>/dev/null || python3 -c "
import datetime, sys
now = datetime.datetime.now()
try:
    target = datetime.datetime.strptime('$END_AT', '%Y-%m-%d %H:%M')
except ValueError:
    t = datetime.datetime.strptime('$END_AT', '%H:%M').time()
    target = datetime.datetime.combine(now.date(), t)
    if target < now:
        target += datetime.timedelta(days=1)
print(int(target.timestamp()))
")
fi

if [ -n "$DEADLINE_EPOCH" ]; then
    BUFFER_SECS=$(( BUFFER_MINUTES * 60 ))
    SOFT_STOP_EPOCH=$(( DEADLINE_EPOCH - BUFFER_SECS ))
    echo "Hard Deadline (Lab):       $(date -d @$DEADLINE_EPOCH '+%Y-%m-%d %H:%M:%S %Z')"
    echo "Soft Stop (Graceful):      $(date -d @$SOFT_STOP_EPOCH '+%Y-%m-%d %H:%M:%S %Z') ($BUFFER_MINUTES min buffer)"
fi
echo "=========================================================="

# Launch background watchdog if deadline specified
if [ -n "$DEADLINE_EPOCH" ]; then
    (
        while true; do
            NOW=$(date +%s)
            if [ "$NOW" -ge "$SOFT_STOP_EPOCH" ]; then
                echo "[WATCHDOG $(date '+%H:%M:%S')] Soft deadline reached ($BUFFER_MINUTES min buffer). Creating STOP file: $STOP_FILE" >> "$LOG_FILE"
                touch "$STOP_FILE"
                break
            fi
            sleep 20
        done

        # Wait until hard deadline, if process still alive, kill it
        while true; do
            NOW=$(date +%s)
            if [ "$NOW" -ge "$DEADLINE_EPOCH" ]; then
                echo "[WATCHDOG $(date '+%H:%M:%S')] HARD DEADLINE REACHED! Terminating runner process to free GPU." >> "$LOG_FILE"
                pkill -P $$ || true
                break
            fi
            sleep 10
        done
    ) &
    WATCHDOG_PID=$!
    trap "kill $WATCHDOG_PID 2>/dev/null || true" EXIT
fi

# Run the confirmation stage 1 runner
# shellcheck disable=SC2086
"$PYTHON" -u scripts/confirmation/run_stage1.py \
    --trials $TRIALS \
    --output-root "$LOG_DIR" \
    --stop-file "$STOP_FILE" \
    2>&1 | tee -a "$LOG_FILE"

echo "=========================================================="
echo "Execution finished at: $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "=========================================================="
