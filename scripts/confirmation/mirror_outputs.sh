#!/usr/bin/env bash
# Mirror every small output file of the rerun (everything except final checkpoints) from the four
# hosts to this Mac, so that logits, held-out files, ledgers, selections and metadata survive the loss
# of any single host. Read-only on the hosts. Run: bash scripts/confirmation/mirror_outputs.sh [seconds]
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; DEST="$ROOT/results/confirmation_repaired_mirror"
INTERVAL="${1:-900}"; mkdir -p "$DEST"
while true; do
  for pair in "snake:/experiments/emree00/thesis-ada-rerun" "gb10:promax1.kayrhos.com:/home/emreevcin/thesis-ada-rerun" "rental1:vast-r1:/workspace/thesis-ada-rerun" "rental2:vast-r2:/workspace/thesis-ada-rerun" "rental3:vast-r3:/workspace/thesis-ada-rerun" "rental4:vast-r4:/workspace/thesis-ada-rerun"; do
    name=${pair%%:*}; rest=${pair#*:}; case "$rest" in /*) host=$name; root=$rest;; *) host=${rest%%:*}; root=${rest#*:};; esac
    mkdir -p "$DEST/$name"
    if rsync -aL --exclude '*.pt' --exclude '.*.tmp' --exclude '.package.lock' -e "ssh -o BatchMode=yes -o ConnectTimeout=20" "$host:$root/results/confirmation_repaired/" "$DEST/$name/" 2>/dev/null; then
      echo "[$(date '+%F %T')] $name mirrored: $(find "$DEST/$name" -name complete.json | wc -l | tr -d ' ') complete trajectories, $(du -sh "$DEST/$name" | cut -f1)"
    else echo "[$(date '+%F %T')] $name mirror FAILED (will retry)"; fi
  done
  sleep "$INTERVAL"
done
