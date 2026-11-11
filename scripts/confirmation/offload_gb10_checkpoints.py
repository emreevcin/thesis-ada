#!/usr/bin/env python3
"""Verified offload of GB10 final checkpoints to the Snake archive, relayed through this Mac.

GB10 cannot reach Snake, so the files are streamed GB10 -> Mac -> Snake without touching the Mac
disk. For every package that the GB10 worker has marked done and that still holds checkpoints:

  1. stream `final_model_step_*.pt`, `complete.json` and `metadata.json` to
     `<archive>/<package path>` on Snake;
  2. on Snake, recompute the SHA-256 and size of every archived checkpoint and compare them with
     `final_checkpoint_sha256` / `final_checkpoint_bytes` in the archived `complete.json`;
  3. only if every checkpoint of the package matches: on GB10, re-hash each local checkpoint,
     delete it if it still equals the recorded hash, and write `checkpoints_offloaded.json`
     (archive location and the verified hashes) into the package folder.

Nothing is deleted when a count or a hash disagrees. Only `final_model_step_*.pt` files inside the
rerun folder are ever removed. No label is read.
"""

import argparse
import datetime
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GB10 = "promax1.kayrhos.com"
GB10_ROOT = "/home/emreevcin/thesis-ada-rerun"
SNAKE = "snake"
ARCHIVE = "/experiments/emree00/thesis-ada-rerun/gb10_checkpoint_archive"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20"]
ALSO_OUTPUTS = False
DEEP = False
SECOND_COPY = True
ONLY = None
PRUNE_BELOW_GB = 0.0
SNAKE_PY = "/experiments/emree00/conda_envs/thesis_cuda/bin/python"
SNAKE_INPUTS = "/experiments/emree00/thesis-ada-rerun"
BACKUP = "/data/emree00/thesis_rerun_backup"

LIST_REMOTE = r'''
import json, sys
from pathlib import Path
root = Path(sys.argv[1]); state = root / "results/confirmation_repaired/_state"
queue = json.loads((state / "queue.json").read_text())
out = []
for job in queue:
    if not (state / "done" / f"{job['id']}.json").exists():
        continue
    pkg = root / job["output"]
    n = sum(1 for _ in pkg.rglob("final_model_step_*.pt"))
    if n:
        out.append(dict(id=job["id"], output=job["output"], checkpoints=n))
print(json.dumps(out))
'''

VERIFY_REMOTE = r'''
import hashlib, json, sys
from pathlib import Path
pkg = Path(sys.argv[1])
ok, bad = {}, []
for complete in sorted(pkg.rglob("complete.json")):
    info = json.loads(complete.read_text())
    name = info.get("final_checkpoint")
    if not name:
        continue
    ckpt = complete.parent / name
    rel = str(ckpt.relative_to(pkg))
    if not ckpt.exists():
        bad.append([rel, "missing"]); continue
    digest = hashlib.sha256()
    with ckpt.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != info["final_checkpoint_sha256"] or ckpt.stat().st_size != info["final_checkpoint_bytes"]:
        bad.append([rel, "hash or size mismatch"]); continue
    ok[rel] = info["final_checkpoint_sha256"]
print(json.dumps(dict(ok=ok, bad=bad)))
'''

DEEP_VERIFY_REMOTE = r'''
# Runs on Snake with the project environment: every archived checkpoint must load, and the
# parameters it holds must hash to the final_parameter_sha256 recorded when training ended.
import hashlib, json, sys
from pathlib import Path
import torch
from torchvision.models import resnet18
pkg = Path(sys.argv[1]); ok, bad = 0, []
for complete in sorted(pkg.rglob("complete.json")):
    info = json.loads(complete.read_text())
    if not info.get("final_checkpoint"):
        continue
    try:
        payload = torch.load(complete.parent / info["final_checkpoint"], weights_only=True, map_location="cpu")
        state = payload["model_state_dict"]
        model = resnet18(weights=None, num_classes=state["fc.weight"].shape[0]); model.load_state_dict(state)
        flat = torch.cat([p.detach().flatten() for p in model.parameters()])
        digest = hashlib.sha256(flat.contiguous().numpy().tobytes()).hexdigest()
        same = (digest == info["final_parameter_sha256"] and payload["final_parameter_sha256"] == info["final_parameter_sha256"]
                and payload["batch_order_sha256"] == info["batch_order_sha256"] and payload["weights_sha256"] == info["weights_sha256"])
        ok += same
        if not same:
            bad.append(str(complete.parent.relative_to(pkg)))
    except Exception as error:
        bad.append(f"{complete.parent.relative_to(pkg)}: {type(error).__name__}")
print(json.dumps(dict(loadable=ok, bad=bad[:5])))
'''

PRUNE_REMOTE = r'''
import datetime, hashlib, json, sys
from pathlib import Path
pkg = Path(sys.argv[1]); verified_file = pkg / ".offload_verified.json"
verified = json.loads(verified_file.read_text()); verified_file.unlink()
assert "thesis-ada-rerun/results/confirmation_repaired" in str(pkg)
removed, kept = [], []
for rel, sha in verified["ok"].items():
    ckpt = pkg / rel
    assert ckpt.name.startswith("final_model_step_") and ckpt.suffix == ".pt"
    if not ckpt.exists():
        continue
    digest = hashlib.sha256()
    with ckpt.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() == sha:
        ckpt.unlink(); removed.append(rel)
    else:
        kept.append(rel)
(pkg / "checkpoints_offloaded.json").write_text(json.dumps(dict(
    archive_host=verified["archive_host"], archive_path=verified["archive_path"],
    verified_at=datetime.datetime.now().isoformat(timespec="seconds"),
    sha256=verified["ok"], removed_local=len(removed), kept_local=kept), indent=1) + "\n")
print(json.dumps(dict(removed=len(removed), kept=kept)))
'''


def remote_python(host, code, *argv):
    """Run `code` with python3 on `host` (code on stdin) and parse the last output line as JSON."""
    out = subprocess.run([*SSH, host, "python3", "-", *argv], input=code, capture_output=True, text=True, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def offload_package(job, log, prune=True):
    rel = job["output"]
    archive_pkg = f"{ARCHIVE}/{rel}"
    marker = subprocess.run([*SSH, SNAKE, f"cat {archive_pkg}/archive_verified.json 2>/dev/null"], capture_output=True, text=True)
    if marker.returncode == 0 and marker.stdout.strip():
        verified = json.loads(marker.stdout)   # archived and verified in an earlier pass: do not transfer again
        return _maybe_prune(job, verified, log, prune)
    subprocess.run([*SSH, SNAKE, "mkdir", "-p", ARCHIVE], check=True)
    send = subprocess.Popen(
        [*SSH, "-o", "Compression=no", GB10,
         (f"cd {GB10_ROOT} && tar -cf - {rel}" if ALSO_OUTPUTS else
          f"cd {GB10_ROOT} && find {rel} \\( -name 'final_model_step_*.pt' -o -name complete.json -o -name metadata.json \\) -print0 | tar --null -cf - -T -")],
        stdout=subprocess.PIPE)
    receive = subprocess.run([*SSH, "-o", "Compression=no", SNAKE, f"tar -xf - -C {ARCHIVE}"], stdin=send.stdout)
    send.stdout.close()
    if send.wait() != 0 or receive.returncode != 0:
        log(dict(job=job["id"], status="transfer failed", send=send.returncode, receive=receive.returncode))
        return False
    verified = remote_python(SNAKE, VERIFY_REMOTE, archive_pkg)
    if verified["bad"] or len(verified["ok"]) != job["checkpoints"]:
        log(dict(job=job["id"], status="verification failed, nothing deleted", archived_ok=len(verified["ok"]),
                 expected=job["checkpoints"], bad=verified["bad"][:5]))
        return False
    verified.update(archive_host=SNAKE, archive_path=archive_pkg)
    if DEEP:
        # (a) every archived checkpoint loads and holds the recorded final parameters
        deep = json.loads(subprocess.run([*SSH, SNAKE, SNAKE_PY, "-", archive_pkg], input=DEEP_VERIFY_REMOTE,
                                         capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1])
        if deep["bad"] or deep["loadable"] != job["checkpoints"]:
            log(dict(job=job["id"], status="loadability check failed, nothing deleted", **deep)); return False
        # (b) logits, held-out files, ledgers, selections, inputs and provenance of the archived copy
        verifier = (ROOT / "scripts/confirmation/verify_rerun_artifacts.py").read_text()
        report = json.loads(subprocess.run([*SSH, SNAKE, SNAKE_PY, "-", ARCHIVE, "--inputs-root", SNAKE_INPUTS,
                                            "--package", rel, "--hash-checkpoints"], input=verifier,
                                           capture_output=True, text=True, check=True).stdout)
        if report["problems"] or report["trajectories"] != job["checkpoints"]:
            log(dict(job=job["id"], status="artifact verification of the archive failed, nothing deleted",
                     problems=report["first_problems"][:5], trajectories=report["trajectories"])); return False
        # (c) independent second copy on another physical disk of Snake, compared by checksum
        #     (skipped with --no-second-copy: Snake's per-user quota is about 100 GB per disk)
        if not SECOND_COPY:
            verified.update(deep_verified=True, loadable=deep["loadable"], backup_path=None)
            subprocess.run([*SSH, SNAKE, f"cat > {archive_pkg}/archive_verified.json"], input=json.dumps(verified), text=True, check=True)
            log(dict(job=job["id"], status="archived and verified on Snake (single copy)", checkpoints=len(verified["ok"]), archive=archive_pkg))
            return _maybe_prune(job, verified, log, prune)
        backup_pkg = f"{BACKUP}/{rel}"
        copy = subprocess.run([*SSH, SNAKE, f"mkdir -p {backup_pkg} && rsync -a {archive_pkg}/ {backup_pkg}/ && "
                               f"rsync -anc --out-format=%n {archive_pkg}/ {backup_pkg}/ | wc -l"],
                              capture_output=True, text=True)
        if copy.returncode != 0 or copy.stdout.strip().splitlines()[-1] != "0":
            log(dict(job=job["id"], status="second copy failed or differs, nothing deleted", detail=copy.stdout[-200:] + copy.stderr[-200:])); return False
        verified.update(deep_verified=True, loadable=deep["loadable"], backup_path=backup_pkg)
    subprocess.run([*SSH, SNAKE, f"cat > {archive_pkg}/archive_verified.json"], input=json.dumps(verified), text=True, check=True)
    log(dict(job=job["id"], status="archived and verified on Snake", checkpoints=len(verified["ok"]), deep=DEEP,
             archive=archive_pkg, backup=verified.get("backup_path")))
    return _maybe_prune(job, verified, log, prune)


def _maybe_prune(job, verified, log, prune):
    """Delete local checkpoint copies only if allowed, deep-verified and needed for disk headroom."""
    rel = job["output"]
    free_gb = float(subprocess.run([*SSH, GB10, f"df -BG --output=avail {GB10_ROOT} | tail -1"], capture_output=True,
                                   text=True, check=True).stdout.strip().rstrip("G"))
    if not prune or not verified.get("deep_verified") or free_gb >= PRUNE_BELOW_GB:
        return True
    # Immediately before deleting: both copies on Snake are hashed again against complete.json.
    for copy_path in [c for c in (verified["archive_path"], verified.get("backup_path")) if c]:
        again = remote_python(SNAKE, VERIFY_REMOTE, copy_path)
        if again["bad"] or again["ok"] != verified["ok"]:
            log(dict(job=job["id"], status="re-check before deletion failed, nothing deleted", copy=copy_path, bad=again["bad"][:5]))
            return False
    subprocess.run([*SSH, GB10, f"cat > {GB10_ROOT}/{rel}/.offload_verified.json"], input=json.dumps(verified), text=True, check=True)
    pruned = remote_python(GB10, PRUNE_REMOTE, f"{GB10_ROOT}/{rel}")
    log(dict(job=job["id"], status="local checkpoints deleted after verified archive and second copy",
             free_gb_before=free_gb, removed_local=pruned["removed"], kept_local=pruned["kept"],
             archive=verified["archive_path"], backup=verified.get("backup_path")))
    return True


def main():
    global GB10, GB10_ROOT, ARCHIVE, ALSO_OUTPUTS, DEEP, PRUNE_BELOW_GB, BACKUP, SECOND_COPY, ONLY
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interval", type=float, default=600.0)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--source-host", default=GB10, help="ssh host that holds the checkpoints")
    parser.add_argument("--source-root", default=GB10_ROOT, help="rerun folder on that host")
    parser.add_argument("--archive", default=ARCHIVE, help="archive folder on Snake for this source")
    parser.add_argument("--deep-verify", action="store_true",
                        help="on Snake: load every archived checkpoint, run the artifact verifier on the archive, "
                             "and make a second copy on /data; required before any deletion")
    parser.add_argument("--prune-below-gb", type=float, default=0.0,
                        help="delete verified local checkpoints only while the source has less free disk than this")
    parser.add_argument("--backup", default=BACKUP, help="second-copy folder on Snake's /data disk for this source")
    parser.add_argument("--no-second-copy", action="store_true", help="keep one verified copy on Snake (quota)")
    parser.add_argument("--only", default=None, help="comma-separated job ids; archive nothing else")
    parser.add_argument("--also-outputs", action="store_true",
                        help="also archive every small output file of the package (rented hosts are not permanent)")
    parser.add_argument("--no-prune", action="store_true",
                        help="archive and verify only; never delete a local checkpoint")
    parser.add_argument("--log", type=Path, default=ROOT / "results/summary/confirmation_repaired/gb10_checkpoint_offload_log.jsonl")
    args = parser.parse_args()
    GB10, GB10_ROOT, ARCHIVE, ALSO_OUTPUTS = args.source_host, args.source_root, args.archive, args.also_outputs
    DEEP, PRUNE_BELOW_GB, BACKUP = args.deep_verify, args.prune_below_gb, args.backup
    SECOND_COPY, ONLY = not args.no_second_copy, (set(args.only.split(",")) if args.only else None)
    args.log.parent.mkdir(parents=True, exist_ok=True)

    def log(record):
        record = dict(time=datetime.datetime.now().isoformat(timespec="seconds"), **record)
        print(json.dumps(record), flush=True)
        with args.log.open("a") as stream:
            stream.write(json.dumps(record) + "\n")

    while True:
        try:
            for job in remote_python(GB10, LIST_REMOTE, GB10_ROOT):
                if ONLY is None or job["id"] in ONLY:
                    offload_package(job, log, prune=not args.no_prune)
        except (subprocess.CalledProcessError, json.JSONDecodeError, IndexError, OSError) as error:
            log(dict(status="pass failed, will retry", error=str(error)[:300]))
        if args.once:
            return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
