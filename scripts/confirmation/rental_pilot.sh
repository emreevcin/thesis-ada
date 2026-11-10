#!/usr/bin/env bash
# Pilot on a rented GPU host: environment, inputs, tests, one real package slice end to end,
# checkpoint reload parity, deterministic replay, measured throughput. Nothing here reads a test label.
#
# Run inside the unpacked bundle (the folder that holds src/, scripts/, results/, data/):
#   bash scripts/confirmation/rental_pilot.sh            # full pilot
#   bash scripts/confirmation/rental_pilot.sh --two      # also time two processes on one GPU
# Exit code 0 only if every check passes. Output: pilot/pilot_report.json and pilot/pilot.log
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; cd "$ROOT"
PY="${PY:-python3}"; TWO="${1:-}"
export CUBLAS_WORKSPACE_CONFIG=":4096:8" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
mkdir -p pilot; exec > >(tee -a pilot/pilot.log) 2>&1
echo "== $(date -u '+%Y-%m-%d %H:%M:%S UTC') pilot start on $(hostname)"

echo "== 1. inputs: SHA-256 of every bundled file"
sha256sum --quiet -c INPUT_SHA256SUMS && echo "inputs OK ($(wc -l < INPUT_SHA256SUMS) files)"

echo "== 2. environment (must equal the Snake environment of the running rerun)"
$PY - <<'EOF'
import sys, torch, torchvision, numpy, scipy, sklearn, pyarrow, PIL
want = {"torch": "2.6.0+cu124", "torchvision": "0.21.0+cu124", "numpy": "2.2.6", "scipy": "1.15.3",
        "sklearn": "1.7.2", "pyarrow": "25.0.1", "PIL": "12.3.0"}
have = {"torch": torch.__version__, "torchvision": torchvision.__version__, "numpy": numpy.__version__,
        "scipy": scipy.__version__, "sklearn": sklearn.__version__, "pyarrow": pyarrow.__version__, "PIL": PIL.__version__}
print("python", sys.version.split()[0], "| cuda", torch.version.cuda, "| cudnn", torch.backends.cudnn.version(),
      "| gpu", torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
bad = {k: (have[k], want[k]) for k in want if have[k] != want[k]}
assert torch.cuda.is_available(), "CUDA not available"
assert not bad, f"package versions differ (have, want): {bad}"
print("environment OK")
EOF
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader; nproc; free -g | sed -n 2p; df -h . | tail -1

echo "== 3. code tree hash"
$PY - <<'EOF'
import hashlib
from pathlib import Path
d = hashlib.sha256()
for f in sorted([*Path(".").glob("src/**/*.py"), *Path(".").glob("scripts/**/*.py")]):
    d.update(str(f).encode()); d.update(f.read_bytes())
assert d.hexdigest() == "a7bdd2d19453522bf1f6d63d6bfdaa286e2c4f5b8de060f1c37daea5f0d2a039", d.hexdigest()
print("code tree OK", d.hexdigest())
EOF

echo "== 4. tests (preprocessing regression, safety, checkpoint reload, weights, loss, selection)"
# Single-threaded: these known-answer tests compare two CPU computations at rtol 1e-4, and on some
# CPUs threaded MKL convolutions differ by a few 1e-5 between the two (seen on an EPYC 7282 host:
# 4 threads fail one comparison at 3.8e-5, 1 thread passes). Production trains on the GPU; its
# determinism on this host is checked by the bit-exact replay in step 6, not by these tests.
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $PY -m unittest tests.test_rerun_safety tests.test_checkpoint_reproducibility tests.test_weights \
  tests.test_weighted_loss tests.test_update_loop tests.test_select tests.test_access tests.test_acquired_only \
  tests.test_drift_modes_and_r13 2>&1 | grep -vE "step=|SKIP|Unified package|^FAILED /" | tail -4

SEED="${PILOT_SEED:-76962}"
run_slice() {  # $1 = output root ; one real package slice: 2 budgets x 5 arms = 10 production trajectories
  $PY scripts/confirmation/run_stage1.py --trials "$SEED" --conditions input_rho_1.0 --output-root "$1" \
    --methods random --budget-fractions 0.01 0.20 --device cuda \
    --train-parquet "$ROOT/data/train-00000-of-00001.parquet" --test-parquet "$ROOT/data/test-00000-of-00001.parquet" \
    --stop-file "$ROOT/pilot/STOP" > "$1.log" 2>&1
}
echo "== 5. production slice A (10 trajectories, checkpoints on)"
T0=$(date +%s); run_slice pilot/A; T1=$(date +%s); echo "slice A wall time: $((T1-T0)) s"
echo "== 6. deterministic replay B of the same slice"
run_slice pilot/B
PKG="trial_${SEED}_input_rho_1.0"
echo "== 7. checkpoint reload parity for every trajectory of slice A (atol 0)"
$PY scripts/confirmation/verify_checkpoint_inference.py "pilot/A/$PKG" --train-parquet "$ROOT/data/train-00000-of-00001.parquet" \
  --test-parquet "$ROOT/data/test-00000-of-00001.parquet" \
  --source-manifest "results/cifar_data_design/thesis/trial_${SEED}/split_ids.npz" \
  --update-manifest "results/cifar_data_design/thesis/trial_${SEED}/update_development_main_pool_ids.npz" \
  --device cuda --atol 0.0 --out-json pilot/reload_parity.json | tail -3
if [ "$TWO" = "--two" ]; then
  echo "== 8. two processes on one GPU (aggregate throughput)"
  T2=$(date +%s); run_slice pilot/C & P1=$!; PILOT_SEED_SAVE=$SEED; SEED=76964; run_slice pilot/D & P2=$!; SEED=$PILOT_SEED_SAVE
  wait $P1; wait $P2; T3=$(date +%s); echo "two concurrent slices wall time: $((T3-T2)) s"
fi
echo "== 9. report"
$PY - "$PKG" "$((T1-T0))" "${T3:-0}" "${T2:-0}" <<'EOF'
import json, sys
from pathlib import Path
import numpy as np
pkg, wall_a, t3, t2 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
a, b = Path("pilot/A") / pkg, Path("pilot/B") / pkg
files = sorted(a.rglob("*_step_*.npz"))
replay = max(float(np.abs(np.load(f)["logits"] - np.load(b / f.relative_to(a))["logits"]).max()) for f in files)
completes = [json.loads(c.read_text()) for c in sorted(a.rglob("complete.json"))]
params_equal = all(json.loads((b / c.relative_to(a)).read_text())["final_parameter_sha256"] == json.loads(c.read_text())["final_parameter_sha256"]
                   for c in a.rglob("complete.json"))
elapsed = [json.loads(e.read_text().splitlines()[-1])["elapsed_seconds"] for e in sorted(a.rglob("evaluations.jsonl"))]
spa = [json.loads(e.read_text().splitlines()[-1])["elapsed_seconds"] for e in sorted(a.rglob("source_plus_acquired/*/evaluations.jsonl"))]
reload = json.loads(Path("pilot/reload_parity.json").read_text())
meta = json.loads((a / "metadata.json").read_text())
# a full package is 250 trajectories: 200 SPA and 50 AO; AO at small budgets is faster, so SPA time is the planning figure
per_traj = float(np.mean(spa)) + 3.0  # + save, reload-free finalisation and file writes, measured margin
report = dict(
    host=meta["device_identity"], deterministic=meta["deterministic_algorithms"],
    trajectories=len(completes), failures=len(list(Path("pilot").rglob("failure.json"))),
    guard_max=max(c["inference_guard_max_abs_diff"] for c in completes),
    replay_max_abs_logit_diff=replay, replay_parameters_equal=params_equal, replay_files=len(files),
    reload_parity_all_passed=reload.get("all_passed"), reload_trajectories=reload.get("trajectories_checked"),
    slice_wall_seconds=wall_a, spa_seconds_mean=float(np.mean(spa)), spa_seconds_max=float(np.max(spa)),
    est_trajectories_per_hour_single=round(3600.0 / per_traj, 1),
    two_process_wall_seconds=(t3 - t2) if t3 else None,
    # two equal slices at once took (t3 - t2) s against wall_a s for one: aggregate speed-up = 2 * wall_a / (t3 - t2)
    est_trajectories_per_hour_two=(round(3600.0 / per_traj * 2 * wall_a / (t3 - t2), 1) if t3 else None),
    checkpoint_bytes=completes[0]["final_checkpoint_bytes"],
)
report["PASS"] = bool(report["deterministic"] and report["failures"] == 0 and report["guard_max"] == 0.0
                      and replay == 0.0 and params_equal and report["reload_parity_all_passed"])
Path("pilot/pilot_report.json").write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))
sys.exit(0 if report["PASS"] else 1)
EOF
