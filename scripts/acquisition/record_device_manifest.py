"""Record hardware, determinism, data hashes, and code identity for Stage B."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
TRIALS = (6960, 6961, 6962, 6963, 6964)
CODE_FOLDERS = ("src", "scripts", "tests")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def compute_code_tree_hash() -> tuple[dict, str]:
    files = {}
    for folder in CODE_FOLDERS:
        base = ROOT / folder
        if base.exists():
            for p in sorted(base.rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts and not p.name.startswith("."):
                    rel = str(p.relative_to(ROOT))
                    files[rel] = sha256(p)
    tree = hashlib.sha256("".join(f"{rel}\0{files[rel]}\n" for rel in sorted(files)).encode()).hexdigest()
    return files, tree


def get_git_info() -> dict:
    res = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False)
    if res.returncode == 0:
        status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, check=False)
        return {"git_head": res.stdout.strip(), "working_tree_dirty": bool(status.stdout.strip())}
    manifest = ROOT / "code_manifest.json"
    if manifest.exists():
        data = json.loads(manifest.read_text())
        return {"git_head": data.get("git_head"), "working_tree_dirty": data.get("working_tree_dirty")}
    return {"git_head": "unknown", "working_tree_dirty": True}


def main():
    if len(sys.argv) < 3:
        print("Usage: python -m scripts.acquisition.record_device_manifest PARQUET_PATH OUTPUT_FILE [EXTRA_JSON]")
        sys.exit(1)

    parquet = Path(sys.argv[1])
    out_file = Path(sys.argv[2])
    extra = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True, warn_only=(not torch.cuda.is_available()))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False

    # SMI info
    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,uuid,driver_version,memory.total,power.limit", "--format=csv,noheader"],
        capture_output=True, text=True, check=False,
    )

    _, tree_hash = compute_code_tree_hash()
    git_info = get_git_info()

    # Checkpoint & split hashes (development 6960-6964 and confirmation 76960-76967)
    ckpt_hashes = {}
    split_hashes = {}
    pool_hashes = {}
    for trial in TRIALS:
        repeat = trial - 6959
        ckpt = ROOT / f"results/cifar_source_validation/learning_rate/source_split_{repeat:02d}_{trial}/lr_0.003/source_2000/best.pt"
        manifest_dir = ROOT / f"results/cifar_data_design/thesis/trial_{trial}"
        split = manifest_dir / "split_ids.npz"
        pool = manifest_dir / "update_development_main_pool_ids.npz"
        if ckpt.exists():
            ckpt_hashes[trial] = sha256(ckpt)
        if split.exists():
            split_hashes[trial] = sha256(split)
        if pool.exists():
            pool_hashes[trial] = sha256(pool)
    for trial in range(76960, 76968):
        repeat = trial - 76959
        ckpt = ROOT / f"results/cifar_source_validation/learning_rate/confirmation_split_{repeat:02d}_{trial}/lr_0.003/source_2000/best.pt"
        manifest_dir = ROOT / f"results/cifar_data_design/thesis/trial_{trial}"
        split = manifest_dir / "split_ids.npz"
        pool = manifest_dir / "update_development_main_pool_ids.npz"
        if ckpt.exists():
            ckpt_hashes[trial] = sha256(ckpt)
        if split.exists():
            split_hashes[trial] = sha256(split)
        if pool.exists():
            pool_hashes[trial] = sha256(pool)

    manifest = {
        "device_identity": smi.stdout.strip() if smi.returncode == 0 else "nvidia-smi failed",
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "No CUDA",
        "cuda_version": torch.version.cuda,
        "torch_version": torch.__version__,
        "deterministic_fp32": {
            "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "torch_num_threads": torch.get_num_threads(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cuda_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
        },
        "git_commit": git_info["git_head"],
        "working_tree_dirty": git_info["working_tree_dirty"],
        "code_tree_sha256": tree_hash,
        "train_parquet_sha256": sha256(parquet) if parquet.exists() else None,
        "checkpoints_sha256": ckpt_hashes,
        "split_manifests_sha256": split_hashes,
        "pool_manifests_sha256": pool_hashes,
        **extra,
    }

    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Device manifest written to {out_file}")


if __name__ == "__main__":
    main()
