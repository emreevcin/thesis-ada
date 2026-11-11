#!/usr/bin/env python3
"""Rolling, verified archive of finished rerun packages from this host to Google Drive (rclone).

Runs on the host that holds the packages and uploads directly to Drive. The rclone remote is
configured by the owner (OAuth in their own browser); this script never reads, prints or copies the
rclone configuration.

For every finished package (worker `done` marker present) that has no `drive_archived.json` yet:
  1. manifest   SHA-256 and size of every file of the package (`SHA256SUMS.txt`)
  2. outputs    all files except checkpoints packed into `outputs.tar` (logits, held-out files,
                ledgers, selections, step logs, metadata, complete.json)
  3. upload     checkpoints as individual files, `outputs.tar` and the manifest
  4. verify     Drive's own listing: every remote checkpoint must have the size and SHA-256 recorded
                in `complete.json` (Google computes the hash on the stored object), the count must be
                complete, and `outputs.tar` and the manifest must match their local hashes
  5. restore    download `outputs.tar` and a random sample of checkpoints into a scratch folder,
                compare every extracted file with the manifest, load each sampled checkpoint with
                torch and compare its parameter hash with `final_parameter_sha256`
  6. marker     `drive_archived.json` in the package folder records what was verified

Local checkpoints are deleted only with `--prune-below-gb N`, only for packages with a marker, only
while the disk has less than N GB free, and only after the remote listing has been verified again
immediately before deletion. Small outputs are never deleted. A failed step deletes nothing.
Upload-limit and network errors are logged and retried on the next pass.
"""

import argparse
import datetime
import hashlib
import json
import random
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rclone(*args, check=True, capture=True):
    return subprocess.run(["rclone", *args], check=check, capture_output=capture, text=True)


def remote_listing(remote_pkg):
    out = rclone("lsjson", "-R", "--files-only", "--hash", remote_pkg).stdout
    return {e["Path"]: e for e in json.loads(out)}


def expected_checkpoints(pkg):
    """{relative path: (sha256, bytes, final_parameter_sha256)} from complete.json files."""
    out = {}
    for complete in sorted(pkg.rglob("complete.json")):
        info = json.loads(complete.read_text())
        if info.get("final_checkpoint"):
            rel = str((complete.parent / info["final_checkpoint"]).relative_to(pkg))
            out[rel] = (info["final_checkpoint_sha256"], info["final_checkpoint_bytes"], info["final_parameter_sha256"])
    return out


def verify_remote(remote_pkg, expected, tar_sha, manifest_sha):
    """Compare Drive's listing (size and SHA-256 computed by Google) with the recorded values."""
    listing = remote_listing(remote_pkg)
    problems = []
    for rel, (sha, size, _) in expected.items():
        entry = listing.get(rel)
        if entry is None:
            problems.append(f"missing {rel}")
        elif entry["Size"] != size or (entry.get("Hashes") or {}).get("sha256") != sha:
            problems.append(f"size or sha256 differs: {rel}")
    for name, sha in (("outputs.tar", tar_sha), ("SHA256SUMS.txt", manifest_sha)):
        entry = listing.get(name)
        if entry is None or (entry.get("Hashes") or {}).get("sha256") != sha:
            problems.append(f"missing or differs: {name}")
    return problems, len(listing)


def restore_test(remote_pkg, expected, manifest, scratch, sample):
    """Download outputs.tar and a sample of checkpoints, and check that they are usable."""
    import torch
    from torchvision.models import resnet18

    shutil.rmtree(scratch, ignore_errors=True)
    scratch.mkdir(parents=True)
    rclone("copy", f"{remote_pkg}/outputs.tar", str(scratch))
    extracted = scratch / "outputs"
    with tarfile.open(scratch / "outputs.tar") as tar:
        tar.extractall(extracted)
    checked = 0
    for rel, (sha, size) in manifest.items():
        if rel.endswith(".pt"):
            continue
        f = extracted / rel
        if not f.exists() or f.stat().st_size != size or sha256_file(f) != sha:
            return f"restored output differs from the manifest: {rel}", checked, 0
        checked += 1
    picks = random.Random(len(expected)).sample(sorted(expected), min(sample, len(expected)))
    for rel in picks:
        sha, size, param_sha = expected[rel]
        target = scratch / "ckpt" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        rclone("copyto", f"{remote_pkg}/{rel}", str(target))
        if target.stat().st_size != size or sha256_file(target) != sha:
            return f"downloaded checkpoint differs: {rel}", checked, 0
        payload = torch.load(target, weights_only=True, map_location="cpu")
        state = payload["model_state_dict"]
        model = resnet18(weights=None, num_classes=state["fc.weight"].shape[0])
        model.load_state_dict(state)
        flat = torch.cat([p.detach().flatten() for p in model.parameters()])
        if hashlib.sha256(flat.contiguous().numpy().tobytes()).hexdigest() != param_sha:
            return f"restored checkpoint parameters differ: {rel}", checked, 0
    shutil.rmtree(scratch, ignore_errors=True)
    return None, checked, len(picks)


def archive_package(job, root, remote_root, host, state, log, sample, transfers):
    pkg = root / job["output"]
    remote_pkg = f"{remote_root}/{host}/{job['output']}"
    expected = expected_checkpoints(pkg)
    if len(expected) != job["expected"]:
        log(dict(job=job["id"], status="skipped: not every trajectory has a local checkpoint", checkpoints=len(expected)))
        return False
    work = state / "drive_work" / job["id"]
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    t0 = time.time()
    # 1. manifest of every file
    manifest = {}
    for f in sorted(p for p in pkg.rglob("*") if p.is_file() and p.name not in ("drive_archived.json", ".package.lock")):
        manifest[str(f.relative_to(pkg))] = (sha256_file(f), f.stat().st_size)
    manifest_path = work / "SHA256SUMS.txt"
    manifest_path.write_text("".join(f"{sha}  {size}  {rel}\n" for rel, (sha, size) in manifest.items()))
    for rel, (sha, size, _) in expected.items():
        if manifest[rel] != (sha, size):
            log(dict(job=job["id"], status="local checkpoint differs from complete.json; nothing uploaded", file=rel))
            return False
    # 2. small outputs in one tar
    tar_path = work / "outputs.tar"
    with tarfile.open(tar_path, "w") as tar:
        for rel in manifest:
            if not rel.endswith(".pt"):
                tar.add(pkg / rel, arcname=rel)
    tar_sha, manifest_sha = sha256_file(tar_path), sha256_file(manifest_path)
    # 3. upload
    up = rclone("copy", str(pkg), remote_pkg, "--include", "*.pt", "--transfers", str(transfers), "--checkers", "8",
                "--drive-chunk-size", "64M", "--drive-stop-on-upload-limit", "--retries", "3", "--low-level-retries", "10",
                "--stats", "0", check=False)
    up2 = rclone("copy", str(work), remote_pkg, "--include", "outputs.tar", "--include", "SHA256SUMS.txt",
                 "--drive-stop-on-upload-limit", "--retries", "3", check=False)
    seconds = time.time() - t0
    if up.returncode != 0 or up2.returncode != 0:
        log(dict(job=job["id"], status="upload failed; will retry", detail=(up.stderr + up2.stderr)[-300:]))
        return False
    # 4. remote verification against Google's hashes
    problems, n_remote = verify_remote(remote_pkg, expected, tar_sha, manifest_sha)
    if problems:
        log(dict(job=job["id"], status="remote verification failed; nothing deleted", problems=problems[:5], remote_files=n_remote))
        return False
    # 5. restoration test
    error, outputs_checked, restored = restore_test(remote_pkg, expected, manifest, work / "restore", sample)
    if error:
        log(dict(job=job["id"], status="restore test failed; nothing deleted", error=error))
        return False
    size_gb = sum(size for _, size in manifest.values()) / 1e9
    marker = dict(remote=remote_pkg, archived_at=datetime.datetime.now().isoformat(timespec="seconds"),
                  checkpoints=len(expected), files_in_manifest=len(manifest), outputs_tar_sha256=tar_sha,
                  manifest_sha256=manifest_sha, restored_outputs_checked=outputs_checked, restored_checkpoints=restored,
                  size_gb=round(size_gb, 2), upload_seconds=round(seconds), mb_per_s=round(size_gb * 1000 / max(seconds, 1), 1))
    (pkg / "drive_archived.json").write_text(json.dumps(marker, indent=1) + "\n")
    shutil.rmtree(work, ignore_errors=True)
    log(dict(job=job["id"], status="archived on Drive and verified", **marker))
    return True


def prune_package(job, root, log):
    """Delete local checkpoints of an archived package after re-verifying the remote copy."""
    pkg = root / job["output"]
    marker = json.loads((pkg / "drive_archived.json").read_text())
    expected = expected_checkpoints(pkg)
    local = [rel for rel in expected if (pkg / rel).exists()]
    if not local:
        return 0
    problems, _ = verify_remote(marker["remote"], expected, marker["outputs_tar_sha256"], marker["manifest_sha256"])
    if problems:
        log(dict(job=job["id"], status="re-check before deletion failed; nothing deleted", problems=problems[:5]))
        return 0
    removed = 0
    for rel in local:
        f = pkg / rel
        if f.name.startswith("final_model_step_") and f.suffix == ".pt" and sha256_file(f) == expected[rel][0]:
            f.unlink()
            removed += 1
    marker.update(local_checkpoints_removed=removed, removed_at=datetime.datetime.now().isoformat(timespec="seconds"))
    (pkg / "drive_archived.json").write_text(json.dumps(marker, indent=1) + "\n")
    log(dict(job=job["id"], status="local checkpoints deleted after verified Drive archive", removed=removed))
    return removed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--remote", required=True, help="rclone remote and folder, for example gdrive:thesis-ada-rerun-archive")
    parser.add_argument("--host", required=True, help="name of this host inside the archive")
    parser.add_argument("--prune-below-gb", type=float, default=0.0)
    parser.add_argument("--sample", type=int, default=3, help="checkpoints downloaded and loaded per package")
    parser.add_argument("--transfers", type=int, default=6)
    parser.add_argument("--only", default=None)
    parser.add_argument("--interval", type=float, default=300.0)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    state = args.root / "results/confirmation_repaired/_state"
    log_path = state / "drive_archive.log"
    only = set(args.only.split(",")) if args.only else None

    def log(record):
        record = dict(time=datetime.datetime.now().isoformat(timespec="seconds"), **record)
        print(json.dumps(record), flush=True)
        with log_path.open("a") as stream:
            stream.write(json.dumps(record) + "\n")

    while True:
        try:
            queue = json.loads((state / "queue.json").read_text())
            for job in queue:
                if only and job["id"] not in only:
                    continue
                pkg = args.root / job["output"]
                if not (state / "done" / f"{job['id']}.json").exists() or (pkg / ".package.lock").exists():
                    continue
                if not (pkg / "drive_archived.json").exists():
                    archive_package(job, args.root, args.remote, args.host, state, log, args.sample, args.transfers)
                if (pkg / "drive_archived.json").exists() and args.prune_below_gb:
                    if shutil.disk_usage(args.root).free / 1e9 < args.prune_below_gb:
                        prune_package(job, args.root, log)
        except Exception as error:  # network, quota, API: log and retry on the next pass; nothing is deleted
            log(dict(status="pass failed; will retry", error=f"{type(error).__name__}: {str(error)[:300]}"))
        if args.once:
            return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
