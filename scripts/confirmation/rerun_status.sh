#!/usr/bin/env bash
# Read-only progress report of the official-test rerun on Snake and GB10 (run from the Mac).
# Usage: bash scripts/confirmation/rerun_status.sh
report='
ST=results/confirmation_repaired/_state
cd "$1" || exit 1
total=$(python3 -c "import json;print(sum(j[\"expected\"] for j in json.load(open(\"$ST/queue.json\"))))")
pk=$(python3 -c "import json;print(len(json.load(open(\"$ST/queue.json\"))))")
done_traj=$(find -L results/confirmation_repaired -name complete.json -not -path "*/_state/*" | wc -l)
echo "  packages done: $(ls $ST/done 2>/dev/null | wc -l)/$pk   trajectories done: $done_traj/$total"
echo "  set aside (failed): $(ls $ST/failed 2>/dev/null | grep -c json)   failure.json: $(find -L results/confirmation_repaired -name failure.json | wc -l)   HALT: $([ -e $ST/HALT ] && echo YES || echo no)   STOP: $([ -e ~/al_runs/STOP ] && echo YES || echo no)"
echo "  last hour: $(find -L results/confirmation_repaired -name complete.json -mmin -60 | wc -l) trajectories"
tail -q -n 2 $ST/worker_gpu*.log | sed "s/^/  /"
tmux has-session -t thesis_rerun 2>/dev/null && echo "  tmux session thesis_rerun: running" || echo "  tmux session thesis_rerun: NOT RUNNING"
if [ -e $ST/HALT ]; then cat $ST/HALT; fi
'
echo "== Snake (seeds 76963 76960 76962 76964)"
ssh -o BatchMode=yes snake "bash -c '$report' _ /experiments/emree00/thesis-ada-rerun"
echo "== GB10 (seed 76961)"
ssh -o BatchMode=yes promax1.kayrhos.com "bash -c '$report' _ /home/emreevcin/thesis-ada-rerun"
echo "== Rental 1, Vast m:26031 RTX 4080S (groups G2-G4 of seeds 76962 76964)"
ssh -o BatchMode=yes -o ConnectTimeout=15 vast-r1 "bash -c '$report' _ /workspace/thesis-ada-rerun" 2>/dev/null | grep -vE "^Welcome|^Have fun" || echo "  rental not reachable"
echo "== Rental 2, Vast m:55547 RTX 4080 (groups G3-G4 of seeds 76963 76960 76961)"
ssh -o BatchMode=yes -o ConnectTimeout=15 vast-r2 "bash -c '$report' _ /workspace/thesis-ada-rerun" 2>/dev/null | grep -vE "^Welcome|^Have fun" || echo "  rental not reachable"
echo "== Rental 3, Vast m:31700 RTX 4070 Ti Super, 400 GB (Stage 5, all seeds)"
ssh -o BatchMode=yes -o ConnectTimeout=15 vast-r3 "bash -c '$report' _ /workspace/thesis-ada-rerun" 2>/dev/null | grep -vE "^Welcome|^Have fun" || echo "  rental not reachable"
echo "== Rental 4, Vast m:56698 RTX 3090 (exposure groups 76960 76964, then Stage 5 rare_2)"
ssh -o BatchMode=yes -o ConnectTimeout=15 vast-r4 "bash -c '$report' _ /workspace/thesis-ada-rerun" 2>/dev/null | grep -vE "^Welcome|^Have fun" || echo "  rental not reachable"
for h in vast-r1 vast-r2 vast-r3 vast-r4; do
  echo "  $h Drive: $(ssh -o BatchMode=yes -o ConnectTimeout=15 $h 'L=/workspace/thesis-ada-rerun/results/confirmation_repaired/_state/drive_archive.log; echo verified=$(grep -c "archived on Drive and verified" $L 2>/dev/null) failed_passes=$(grep -cE "failed|differs" $L 2>/dev/null) free=$(df -h / | tail -1 | awk "{print \$4}")' 2>/dev/null | grep -vE '^Welcome|^Have fun')"
done
echo "== Archivers on this Mac (verified copies to Snake)"
pgrep -fl "offload_gb10_checkpoints.py" | grep -v caffeinate | sed -E "s/.*--source-host ([^ ]+).*/  running for \1/; s/.*offload_gb10_checkpoints.py --no-prune --deep-verify --also-outputs --archive.*/  running for gb10/"
tail -q -n 1 results/summary/confirmation_repaired/*_log.jsonl 2>/dev/null | cut -c1-170 | sed "s/^/  /"
