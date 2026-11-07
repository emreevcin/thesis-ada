"""Build a minimal self-contained tar.gz bundle for Google Colab verification and benchmarking.

Includes:
  - Code, scripts, docs, tests and tracked summaries from the working tree
  - CIFAR-100 train-00000-of-00001.parquet (verified SHA-256)
  - Development split manifests (trial_6960..6964: split_ids.npz and update_development_main_pool_ids.npz)
  - Frozen development source checkpoints (source_split_01_6960..05_6964: config.json, development_ids.npz,
    source_2000/best.pt, source_2000/result.json)
  - code_manifest.json: git HEAD, dirty flag and per-file SHA-256 of the bundled code (the bundle has no .git)

Every member is stored as a regular file. The Hugging Face cache keeps the parquet as a relative symlink
into ../../../blobs/; adding that path directly stores the link, not the data, and Colab's tar `data`
filter correctly rejects it (LinkOutsideDestinationError). Symlinks are therefore resolved to their
targets before archiving, and the finished archive is checked: regular files only, safe relative names,
extraction under the `data` filter, and SHA-256 equality of every extracted data file with its source.
"""

import hashlib
import io
import json
import subprocess
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = Path.home() / "Projects/active_learning_pipeline"
TRIALS = (6960, 6961, 6962, 6963, 6964)
CONFIRMATION_TRIALS = (76960, 76961, 76962, 76963, 76964, 76965, 76966, 76967, 76968, 76969)
EXPECTED_PARQUET_SHA256 = "694865d6b990e234804f01268586c41e88bcbbb75e20858432c05ad4081aca23"
EXPECTED_TEST_PARQUET_SHA256 = "98776c529bb146a9c791229df74a5cf076be9b43d82dbbd334b6a7788d73dc68"
CODE_FOLDERS = ("src", "scripts", "tests")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def add_regular(tar: tarfile.TarFile, path: Path, arcname: str) -> str:
    """Add the file a path points to as a regular member (symlinks resolved); return its SHA-256."""
    real = path.resolve(strict=True)
    if not real.is_file():
        raise ValueError(f"{path} does not resolve to a regular file")
    info = tar.gettarinfo(str(real), arcname=arcname)
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    info.mode = 0o644
    with real.open("rb") as stream:
        tar.addfile(info, stream)
    return sha256(real)


def git_identity() -> dict:
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, check=True)
    return {"git_head": head.stdout.strip(), "working_tree_dirty": bool(status.stdout.strip())}


def verify_archive(bundle_path: Path, expected: dict) -> int:
    """Check member types and names, extract with the `data` filter, and compare every hash."""
    with tarfile.open(bundle_path, "r:gz") as tar:
        members = tar.getmembers()
        bad = [m.name for m in members if not m.isfile()]
        if bad:
            raise ValueError(f"non-regular members in bundle: {bad[:10]}")
        unsafe = [m.name for m in members
                  if PurePosixPath(m.name).is_absolute() or ".." in PurePosixPath(m.name).parts]
        if unsafe:
            raise ValueError(f"unsafe member names in bundle: {unsafe[:10]}")
        with tempfile.TemporaryDirectory() as folder:
            tar.extractall(folder, filter="data")
            mismatched = [rel for rel, digest in expected.items() if sha256(Path(folder) / rel) != digest]
    if mismatched:
        raise ValueError(f"extracted files differ from their sources: {mismatched[:10]}")
    if sorted(m.name for m in members) != sorted([*expected, "code_manifest.json"]):
        raise ValueError("bundle members differ from the planned file list")
    return len(members)


def find_parquet(split: str) -> Path:
    name = f"{split}-00000-of-00001.parquet"
    candidates = [
        *ARCHIVE.glob(f"image/.cache/hf/datasets--uoft-cs--cifar100/snapshots/*/cifar100/{name}"),
        *Path.home().glob(f".cache/huggingface/hub/datasets--uoft-cs--cifar100/snapshots/*/cifar100/{name}"),
        *(ROOT / "data").glob(f"**/{name}"),
    ]
    if candidates:
        return candidates[0]
    raise FileNotFoundError(f"{name} not found.")


def main():
    out_dir = ROOT / "results/colab"
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = out_dir / "thesis_ada_colab_bundle.tar.gz"
    parquet = find_parquet("train")
    parquet_hash = sha256(parquet.resolve(strict=True))
    if parquet_hash != EXPECTED_PARQUET_SHA256:
        raise ValueError(f"train parquet SHA-256 mismatch: {parquet_hash}")
    test_parquet = find_parquet("test")
    test_parquet_hash = sha256(test_parquet.resolve(strict=True))
    if test_parquet_hash != EXPECTED_TEST_PARQUET_SHA256:
        raise ValueError(f"test parquet SHA-256 mismatch: {test_parquet_hash}")

    planned = {}  # arcname -> source path
    for folder in (*CODE_FOLDERS, "docs", "results/summary"):
        base = ROOT / folder
        if base.exists():
            for path in sorted(base.rglob("*")):
                if path.is_file() and "__pycache__" not in path.parts and not path.name.startswith("."):
                    planned[str(path.relative_to(ROOT))] = path
    for top_file in ("CLAUDE.md", "AGENTS.md", "PLAN.md", ".gitignore"):
        if (ROOT / top_file).exists():
            planned[top_file] = ROOT / top_file
    planned["train-00000-of-00001.parquet"] = parquet
    planned["test-00000-of-00001.parquet"] = test_parquet
    for idx, trial in enumerate(TRIALS, start=1):
        for m_name in ("split_ids.npz", "update_development_main_pool_ids.npz"):
            m_path = ROOT / f"results/cifar_data_design/thesis/trial_{trial}/{m_name}"
            planned[str(m_path.relative_to(ROOT))] = m_path
        ckpt_base = ROOT / f"results/cifar_source_validation/learning_rate/source_split_{idx:02d}_{trial}/lr_0.003"
        for c_name in ("config.json", "development_ids.npz", "source_2000/best.pt", "source_2000/result.json"):
            c_path = ckpt_base / c_name
            if c_path.exists():
                planned[str(c_path.relative_to(ROOT))] = c_path

    for trial in CONFIRMATION_TRIALS:
        idx = trial - 76960 + 1
        for m_name in ("split_ids.npz", "update_development_main_pool_ids.npz"):
            m_path = ROOT / f"results/cifar_data_design/thesis/trial_{trial}/{m_name}"
            planned[str(m_path.relative_to(ROOT))] = m_path
        ckpt_base = ROOT / f"results/cifar_source_validation/learning_rate/confirmation_split_{idx:02d}_{trial}/lr_0.003"
        for c_name in ("config.json", "development_ids.npz", "source_2000/best.pt", "source_2000/result.json"):
            c_path = ckpt_base / c_name
            if c_path.exists():
                planned[str(c_path.relative_to(ROOT))] = c_path

    hashes = {}
    with tarfile.open(bundle_path, "w:gz") as tar:
        for arcname, path in planned.items():
            hashes[arcname] = add_regular(tar, path, arcname)
        code_files = {rel: digest for rel, digest in hashes.items() if rel.split("/")[0] in CODE_FOLDERS}
        tree = hashlib.sha256("".join(f"{rel}\0{code_files[rel]}\n" for rel in sorted(code_files)).encode())
        code_manifest = {**git_identity(), "code_tree_sha256": tree.hexdigest(), "files": code_files}
        payload = (json.dumps(code_manifest, indent=2) + "\n").encode()
        info = tarfile.TarInfo("code_manifest.json")
        info.size, info.mode = len(payload), 0o644
        tar.addfile(info, io.BytesIO(payload))

    member_count = verify_archive(bundle_path, hashes)
    manifest = {
        "bundle_path": str(bundle_path),
        "bundle_size_mb": round(bundle_path.stat().st_size / (1024 * 1024), 2),
        "bundle_sha256": sha256(bundle_path),
        "train_parquet_sha256": parquet_hash,
        "train_parquet_bytes": parquet.resolve().stat().st_size,
        "git_head": code_manifest["git_head"],
        "working_tree_dirty": code_manifest["working_tree_dirty"],
        "code_tree_sha256": code_manifest["code_tree_sha256"],
        "trials_included": list(TRIALS),
        "confirmation_trials_included": list(CONFIRMATION_TRIALS),
        "file_count": member_count,
        "verified": "regular files only; data-filter extraction; all extracted SHA-256 match sources",
    }
    (out_dir / "bundle_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
