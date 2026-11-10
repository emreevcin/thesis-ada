#!/usr/bin/env python3
"""Independent, label-blind verification of every finished rerun trajectory.

This check shares no code with the runner or the worker audit. It recomputes each recorded hash
from the saved files and compares the recorded inputs with the input files on disk. It never reads
a test label; the held-out development labels stored beside the held-out logits are used only to
recompute the held-out accuracy that the runner logged.

Per trajectory:
  test logits     file exists, shape (2500, 5), finite, image IDs equal the manifest test inventory,
                  SHA-256 of the logits equals complete.json, predicted-class counts equal complete.json
  held-out        every milestone file exists; step-512 accuracy recomputed from the saved logits
                  equals the last evaluations.jsonl row; evaluation steps are 0, 64, 128, 256, 512 once
  optimiser log   512 lines, steps 1..512
  inference guard recorded difference is exactly 0 on CUDA
  weights         SHA-256 of the FP32 weights rebuilt from weight_ledger.csv equals complete.json (SPA)
  selection       SHA-256 of selection.json IDs equals the recorded provenance; count equals the budget
  inputs          recorded checkpoint, manifest and parquet hashes equal the files on disk
  identity        folder path equals the recorded method, budget, regime and arm; deterministic FP32;
                  one code tree hash and one initial-parameter hash per package
  checkpoint      when kept locally: size (and, with --hash-checkpoints, SHA-256) equals complete.json;
                  when offloaded: checkpoints_offloaded.json lists its verified hash
Run on the host that holds the results:  python verify_rerun_artifacts.py <rerun root> [--hash-checkpoints]
"""

import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

MILESTONES = [0, 64, 128, 256, 512]


def file_sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    root = Path(sys.argv[1]).resolve()
    hash_checkpoints = "--hash-checkpoints" in sys.argv
    # an archive holds results only; manifests, parquet files and source checkpoints are read from --inputs-root
    inputs = Path(sys.argv[sys.argv.index("--inputs-root") + 1]).resolve() if "--inputs-root" in sys.argv else root
    only = sys.argv[sys.argv.index("--package") + 1] if "--package" in sys.argv else None
    results = root / "results/confirmation_repaired"
    problems, checked, packages = [], 0, 0
    input_hash_cache, code_trees, kept, offloaded, absent = {}, Counter(), 0, 0, 0

    def input_sha(path):
        path = str(path)
        if path not in input_hash_cache:
            input_hash_cache[path] = file_sha(path)
        return input_hash_cache[path]

    def bad(where, what):
        problems.append(f"{where}: {what}")

    for meta_path in sorted(results.glob("*/*/metadata.json")):
        pkg = meta_path.parent
        if pkg.parent.name.startswith("_") or (only and str(pkg.relative_to(root)) != only):
            continue
        meta = json.loads(meta_path.read_text())
        packages += 1
        name = str(pkg.relative_to(results))
        if meta.get("deterministic_algorithms") is not True or meta.get("tf32") is not False or meta.get("precision") != "FP32":
            bad(name, "not deterministic FP32")
        code_trees[meta.get("code_tree_sha256")] += 1
        # recorded inputs against the files on disk
        ckpt = Path(meta["checkpoint_path"])
        if not ckpt.exists():  # recorded on another host: same relative location under the inputs root
            ckpt = inputs / "results" / str(ckpt).split("/results/", 1)[-1]
        variant = "thesis"
        for v in ("limited_k10", "limited_k20"):
            if v in pkg.name:
                variant = v
        manifest_dir = inputs / f"results/cifar_data_design/{variant}/trial_{meta['trial']}"
        for key, path in (("checkpoint_sha256", ckpt), ("source_manifest_sha256", manifest_dir / "split_ids.npz"),
                          ("update_manifest_sha256", manifest_dir / "update_development_main_pool_ids.npz"),
                          ("parquet_sha256", inputs / "data/train-00000-of-00001.parquet"),
                          ("test_parquet_sha256", inputs / "data/test-00000-of-00001.parquet")):
            if meta.get(key) != input_sha(path):
                bad(name, f"recorded {key} differs from {path}")
        if variant != "thesis" and f"/{variant}/" not in str(ckpt):
            bad(name, "exposure package does not use the exposure checkpoint")
        if variant == "thesis" and "limited_k" in str(ckpt):
            bad(name, "k = 0 package uses an exposure checkpoint")
        test_inventory = np.load(manifest_dir / "split_ids.npz")["test_inventory"]
        offload_file = pkg / "checkpoints_offloaded.json"
        offload = json.loads(offload_file.read_text()) if offload_file.exists() else None
        initial = set()
        for complete_path in sorted(pkg.rglob("complete.json")):
            traj = complete_path.parent
            rel = traj.relative_to(pkg)
            where = f"{name}/{rel}"
            info = json.loads(complete_path.read_text())
            checked += 1
            initial.add(info.get("initial_parameter_sha256"))
            parts = rel.parts
            if info.get("regime") != parts[-2] or parts[-1] != f"{info.get('arm')}_lr_0.0003":
                bad(where, "regime/arm differ from the folder")
            if parts[0] != "shared_full_pool" and (info.get("method") != parts[0] or parts[1] != f"acquired_{info.get('budget'):04}"):
                bad(where, "method/budget differ from the folder")
            if info.get("trial") != meta["trial"] or info.get("condition") != meta["condition"]:
                bad(where, "trial/condition differ from the package")
            # test logits
            with np.load(traj / "test_inventory_logits_step_0512.npz") as saved:
                logits, ids = saved["logits"], saved["image_ids"]
            if logits.shape != (2500, 5) or logits.dtype != np.float32 or not np.isfinite(logits).all():
                bad(where, f"test logits shape/dtype/finite {logits.shape} {logits.dtype}")
            if not np.array_equal(ids, test_inventory):
                bad(where, "test logits image IDs differ from the manifest test inventory")
            if hashlib.sha256(logits.tobytes()).hexdigest() != info.get("test_inventory_logits_sha256"):
                bad(where, "test logits SHA-256 differs from complete.json")
            if [int(v) for v in np.bincount(logits.argmax(1), minlength=5)] != info.get("test_predicted_class_counts"):
                bad(where, "predicted-class counts differ from complete.json")
            if info.get("inference_guard_max_abs_diff") != 0.0:
                bad(where, f"inference guard {info.get('inference_guard_max_abs_diff')}")
            # held-out files and log
            rows = [json.loads(line) for line in (traj / "evaluations.jsonl").read_text().splitlines() if line.strip()]
            if [r["step"] for r in rows] != MILESTONES:
                bad(where, f"evaluation steps {[r['step'] for r in rows]}")
            for group in ("seen", "unseen"):
                for step in MILESTONES:
                    if not (traj / f"{group}_step_{step:04}.npz").exists():
                        bad(where, f"missing {group}_step_{step:04}.npz")
                with np.load(traj / f"{group}_step_0512.npz") as saved:
                    accuracy = float((saved["logits"].argmax(1) == saved["labels"]).mean())
                if abs(accuracy - rows[-1][f"{group}_accuracy"]) > 1e-12:
                    bad(where, f"{group} accuracy recomputed {accuracy} vs logged {rows[-1][f'{group}_accuracy']}")
            steps = [json.loads(line)["step"] for line in (traj / "steps.jsonl").read_text().splitlines() if line.strip()]
            if steps != list(range(1, 513)):
                bad(where, f"steps.jsonl has {len(steps)} lines")
            # weights and selection
            base = traj.parents[1]
            selection = json.loads((base / "selection.json").read_text())
            selected = np.asarray(selection["selected_ids"], dtype=np.int64)
            if hashlib.sha256(selected.tobytes()).hexdigest() != info["provenance"]["selected_ids_sha256"]:
                bad(where, "selected IDs differ from the recorded provenance")
            if len(selected) != info.get("budget") or len(set(selected.tolist())) != len(selected):
                bad(where, "selection size differs from the budget or holds duplicates")
            if info["regime"] == "source_plus_acquired":
                with (base / "weight_ledger.csv").open() as stream:
                    ledger = list(csv.DictReader(stream))
                weights = np.array([float(r[info["arm"]]) for r in ledger], dtype=np.float64).astype(np.float32)
                if hashlib.sha256(weights.tobytes()).hexdigest() != info.get("weights_sha256"):
                    bad(where, "weights rebuilt from the ledger differ from the recorded hash")
                if [r["group"] for r in ledger].count("acquired") != info.get("budget"):
                    bad(where, "ledger acquired rows differ from the budget")
            # checkpoint
            ckpt_name = info.get("final_checkpoint")
            if ckpt_name is None:
                absent += 1
            elif (traj / ckpt_name).exists():
                kept += 1
                if (traj / ckpt_name).stat().st_size != info["final_checkpoint_bytes"]:
                    bad(where, "checkpoint size differs from complete.json")
                if hash_checkpoints and file_sha(traj / ckpt_name) != info["final_checkpoint_sha256"]:
                    bad(where, "checkpoint SHA-256 differs from complete.json")
            elif offload and offload["sha256"].get(str(rel / ckpt_name)) == info["final_checkpoint_sha256"]:
                offloaded += 1
            else:
                bad(where, "checkpoint neither kept locally nor recorded as offloaded and verified")
        if len(initial) > 1:
            bad(name, f"{len(initial)} different initial-parameter hashes in one package")
    if len(code_trees) > 1:
        bad("all", f"more than one code tree hash: {dict(code_trees)}")
    print(json.dumps(dict(root=str(root), packages=packages, trajectories=checked, problems=len(problems),
                          code_tree_sha256=list(code_trees), checkpoints_kept=kept, checkpoints_offloaded=offloaded,
                          checkpoints_never_written=absent, first_problems=problems[:15]), indent=1))


if __name__ == "__main__":
    main()
