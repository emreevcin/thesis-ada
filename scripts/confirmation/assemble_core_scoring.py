"""Assemble the 45 primary core packages from the Mac mirror into one scoring root (symlinks), label-blind.

Primary copy: the only finished copy; for the three rho = 1 duplicates, the device that ran the seed's
k = 10/20 packages (comparison group G1 never spans devices, D-28); Snake's copy is the backup.
Checks before any label is read: 250 complete.json per package, logits SHA-256 equal complete.json,
recorded parquet and source-manifest hashes equal the local files.
"""
import hashlib, json, sys
from pathlib import Path
import numpy as np

repo = Path(sys.argv[1]); mirror = repo / "results/confirmation_repaired_mirror"; out = Path(sys.argv[2])
seeds = [76960, 76961, 76962, 76963, 76964]
core = ([f"s1_{s}_input_rho_{r}" for s in seeds for r in ("0", "0.6", "1.0")]
        + [f"s3_{s}_limited_k{k}" for s in seeds for k in (10, 20)]
        + [f"s2_{s}_{c}" for s in seeds for c in ("posterior_swap", "input_class_dependent", "label_common_10", "label_common_10_control")])

def folder(job):
    kind, seed, cond = job.split("_", 2)
    if kind == "s1": return f"stage_1/trial_{seed}_{cond}"
    if kind == "s2": return f"stage_2/trial_{seed}_{cond}"
    return f"source_exposure/trial_{seed}_{cond}_input_rho_1"

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

where = {}
for host_dir in sorted(mirror.iterdir()):
    for d in (host_dir / "_state/done").glob("*.json"):
        where.setdefault(d.stem, []).append(host_dir.name)
primary = {}
for job in core:
    hosts = where.get(job, [])
    assert hosts, f"not done anywhere: {job}"
    if len(hosts) > 1:
        seed = job.split("_")[1]
        group_hosts = set(where[f"s3_{seed}_limited_k10"]) & set(where[f"s3_{seed}_limited_k20"])
        assert job.endswith("rho_1.0") and len(group_hosts) == 1 and group_hosts <= set(hosts), (job, hosts)
        primary[job] = group_hosts.pop()
    else:
        primary[job] = hosts[0]

parquet = {"parquet_sha256": sha(repo / "results/rental_bundle/stage/data/train-00000-of-00001.parquet"),
           "test_parquet_sha256": sha(repo / "results/rental_bundle/stage/data/test-00000-of-00001.parquet")}
plan = []
for job in core:
    src = mirror / primary[job] / folder(job)
    meta = json.loads((src / "metadata.json").read_text())
    variant = "limited_k10" if "_k10" in job else "limited_k20" if "_k20" in job else "thesis"
    manifest = repo / f"results/cifar_data_design/{variant}/trial_{meta['trial']}/split_ids.npz"
    for k, v in parquet.items():
        assert meta[k] == v, (job, k)
    assert meta["source_manifest_sha256"] == sha(manifest), (job, "manifest")
    assert meta["code_tree_sha256"].startswith("a7bdd2d1"), job
    completes = sorted(src.rglob("complete.json"))
    assert len(completes) == 250, (job, len(completes))
    for c in completes:
        info = json.loads(c.read_text())
        with np.load(c.parent / "test_inventory_logits_step_0512.npz") as z:
            assert hashlib.sha256(z["logits"].tobytes()).hexdigest() == info["test_inventory_logits_sha256"], c
    link = out / folder(job)
    link.parent.mkdir(parents=True, exist_ok=True)
    if not link.exists():
        link.symlink_to(src.resolve())
    plan.append(dict(job=job, device=primary[job], package=str(link), split_manifest=str(manifest),
                     backups=[h for h in where[job] if h != primary[job]]))
(out / "scoring_plan.json").write_text(json.dumps(plan, indent=1) + "\n")
print("packages", len(plan), "trajectories", 250 * len(plan))
print({h: sum(p["device"] == h for p in plan) for h in sorted(set(primary.values()))})
print("duplicates:", {p["job"]: (p["device"], p["backups"]) for p in plan if p["backups"]})
