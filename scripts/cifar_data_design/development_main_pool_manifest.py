"""D-13 option B: development manifests that use each development trial's main-design pools.

Pools: the trial's own 2,500-image input-drift pools (rho 0, 0.6, 1) and its label-shift and
posterior pools, exactly as in the main design, so budgets and pool fractions match the main
experiment. Evaluation: the reserved target-development rows (200 seen-type and 1,000 unseen-type
images), which lie outside every pool, the source, the source validation and the official test.
Keys follow the D-06 update-development manifest, so the update runner reads either.

python -m scripts.cifar_data_design.development_main_pool_manifest
"""

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TRIALS = (*range(6960, 6970), *range(76960, 76970))


def build(split):
    """Return the option-B manifest from a trial's split_ids arrays; raise on any overlap."""
    manifest = {f"input_rho_{rho}_pool": split[f"rho_{rho}_target_pool"] for rho in ("0", "0.6", "1")}
    for key in split:
        if (key.startswith("label_") or key.startswith("posterior_") or key.startswith("input_")) and key.endswith("_target_pool"):
            manifest[key.replace("_target_pool", "_pool")] = split[key]
    manifest["seen_evaluation"] = split["target_development_seen"]
    manifest["unseen_evaluation"] = split["target_development_unseen"]
    evaluation = np.r_[manifest["seen_evaluation"], manifest["unseen_evaluation"]]
    held = np.r_[evaluation, split["source_train"], split["source_validation"], split["test_inventory"]]
    if len(np.unique(evaluation)) != len(evaluation):
        raise ValueError("duplicate evaluation IDs")
    for key, ids in manifest.items():
        if key.endswith("_pool") and (np.isin(ids, held).any() or len(np.unique(ids)) != len(ids)):
            raise ValueError(f"{key} overlaps evaluation, source, validation or test, or repeats an ID")
    return manifest


def main():
    for trial in TRIALS:
        folder = ROOT / f"results/cifar_data_design/thesis/trial_{trial}"
        if not (folder / "split_ids.npz").exists():
            continue
        with np.load(folder / "split_ids.npz") as split:
            manifest = build({key: split[key] for key in split.files})
        np.savez_compressed(folder / "update_development_main_pool_ids.npz", **manifest)
        print(trial, {k: len(v) for k, v in manifest.items() if not k.startswith("label_")})


if __name__ == "__main__":
    main()
