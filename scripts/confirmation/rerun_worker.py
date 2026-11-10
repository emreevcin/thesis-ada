#!/usr/bin/env python3
"""Queue worker for the official-test rerun (one worker per GPU).

Runs the package jobs of a queue file in priority order, one at a time, on one GPU.

Sharing rule (`--yield-to-others`, used on Snake where GPUs are booked by several people):
  * a job starts only while no other user's process is on this GPU;
  * if another user's process appears, the running job receives SIGTERM, finishes its current
    optimiser step, removes its partial trajectory and exits (the runner's cooperative stop);
    if it has not exited after `--grace` seconds, that exact PID is killed;
  * the job is resumed, trajectory by trajectory, once the GPU has been free for three checks.
Only this worker's own child PID is ever signalled.

A package is done when it holds the expected number of complete.json files, no failure.json, and
passes the structural audit below. The audit uses no label.

Stop everything: `touch <stop-file>` (default ~/al_runs/STOP). A failed inference guard or a failed
audit writes `<state-dir>/HALT`, which stops every worker until the owner has looked at it.
"""

import argparse
import datetime
import getpass
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
YIELD_EXIT, LOCKED_EXIT = 75, 76
MILESTONES = [0, 64, 128, 256, 512]


def log(state_dir: Path, gpu, message: str) -> None:
    line = f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] gpu={gpu} {message}"
    print(line, flush=True)
    with (state_dir / f"worker_gpu{gpu}.log").open("a") as stream:
        stream.write(line + "\n")


def gpu_uuid(index: str) -> str | None:
    rows = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
                          capture_output=True, text=True, check=False).stdout.strip().splitlines()
    for row in rows:
        idx, uuid = [c.strip() for c in row.split(",")]
        if idx == str(index):
            return uuid
    return None


def other_users_on_gpu(uuid: str, me: str) -> list[str]:
    """Owners of compute processes on this GPU that are not `me` ('?' when the owner is hidden)."""
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
                         capture_output=True, text=True, check=False)
    if out.returncode != 0:
        return ["nvidia-smi-error"]  # be conservative: treat as busy
    others = []
    for row in out.stdout.strip().splitlines():
        parts = [c.strip() for c in row.split(",")]
        if len(parts) != 2 or parts[0] != uuid:
            continue
        owner = subprocess.run(["ps", "-o", "user=", "-p", parts[1]], capture_output=True, text=True,
                               check=False).stdout.strip()
        if owner != me:
            others.append(owner or "?")
    return others


def audit_package(output: Path, expected: int, needs_checkpoint: bool) -> list[str]:
    """Label-free structural audit of one finished package. Returns a list of problems."""
    problems = []
    failures = list(output.rglob("failure.json"))
    if failures:
        problems.append(f"{len(failures)} failure.json, first: {failures[0]}")
    completes = list(output.rglob("complete.json"))
    if len(completes) != expected:
        problems.append(f"{len(completes)} complete.json, expected {expected}")
    meta = json.loads((output / "metadata.json").read_text())
    deterministic = meta.get("deterministic_algorithms") is True
    if not deterministic:
        problems.append("deterministic_algorithms is not True")
    for complete in completes:
        traj = complete.parent
        info = json.loads(complete.read_text())
        rel = traj.relative_to(output)
        steps = [json.loads(line)["step"] for line in (traj / "evaluations.jsonl").read_text().splitlines() if line.strip()]
        if steps != MILESTONES:
            problems.append(f"{rel}: evaluation steps {steps}")
        n_steps = sum(1 for _ in (traj / "steps.jsonl").open())
        if n_steps != 512:
            problems.append(f"{rel}: steps.jsonl has {n_steps} lines")
        if not (traj / "test_inventory_logits_step_0512.npz").exists() or not info.get("test_inventory_logits_sha256"):
            problems.append(f"{rel}: test logits missing")
        guard = info.get("inference_guard_max_abs_diff")
        if guard is None or guard > (0.0 if meta.get("device") == "cuda" else 1e-3):
            problems.append(f"{rel}: inference guard diff {guard}")
        if needs_checkpoint and not (traj / "final_model_step_0512.pt").exists():
            problems.append(f"{rel}: final checkpoint missing")
        parts = rel.parts
        if info.get("regime") != parts[-2] or not parts[-1].startswith(f"{info.get('arm')}_lr_"):
            problems.append(f"{rel}: complete.json regime/arm do not match the folder")
        if parts[0] != "shared_full_pool" and (info.get("method") != parts[0] or f"acquired_{info.get('budget'):04}" != parts[1]):
            problems.append(f"{rel}: complete.json method/budget do not match the folder")
        if len(problems) > 20:
            break
    return problems


def job_done(state_dir: Path, job: dict) -> bool:
    return (state_dir / "done" / f"{job['id']}.json").exists()


def attempts(state_dir: Path, job: dict) -> int:
    path = state_dir / "failed" / f"{job['id']}.count"
    return int(path.read_text()) if path.exists() else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--gpu", required=True, help="GPU index used for CUDA_VISIBLE_DEVICES")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--stop-file", type=Path, default=Path.home() / "al_runs/STOP")
    parser.add_argument("--yield-to-others", action="store_true")
    parser.add_argument("--grace", type=float, default=45.0)
    parser.add_argument("--poll", type=float, default=3.0)
    parser.add_argument("--max-attempts", type=int, default=2)
    args = parser.parse_args()

    state = args.state_dir
    for sub in ("done", "failed", "logs"):
        (state / sub).mkdir(parents=True, exist_ok=True)
    halt = state / "HALT"
    me = getpass.getuser()
    uuid = gpu_uuid(args.gpu)
    if uuid is None:
        raise SystemExit(f"GPU {args.gpu} not found")
    log(state, args.gpu, f"worker start host={socket.gethostname()} uuid={uuid} yield={args.yield_to_others} pid={os.getpid()}")

    free_checks = 0
    child = None

    def stop_child(reason: str):
        """Cooperative stop of our own child, then kill that exact PID after the grace period."""
        if child is None or child.poll() is not None:
            return
        log(state, args.gpu, f"stopping child pid={child.pid}: {reason}")
        child.send_signal(signal.SIGTERM)
        try:
            child.wait(timeout=args.grace)
        except subprocess.TimeoutExpired:
            log(state, args.gpu, f"child pid={child.pid} still alive after {args.grace}s, killing it")
            child.kill()
            child.wait()

    def on_term(signum, frame):
        stop_child("worker received a termination signal")
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)

    while True:
        if args.stop_file.exists() or halt.exists():
            log(state, args.gpu, f"exit: {'STOP file' if args.stop_file.exists() else 'HALT'} present")
            return
        if args.yield_to_others:
            others = other_users_on_gpu(uuid, me)
            if others:
                free_checks = 0
                time.sleep(15)
                continue
            free_checks += 1
            if free_checks < 3:
                time.sleep(10)
                continue

        queue = json.loads(args.queue.read_text())
        job = None
        for candidate in queue:
            if job_done(state, candidate) or attempts(state, candidate) >= args.max_attempts:
                continue
            lock = ROOT / candidate["output"] / ".package.lock"
            if lock.exists():
                try:
                    owner = json.loads(lock.read_text())
                    if owner.get("host") != socket.gethostname() or Path(f"/proc/{owner.get('pid')}").exists():
                        continue  # another worker has it
                except (OSError, json.JSONDecodeError):
                    continue
            job = candidate
            break
        if job is None:
            remaining = [j["id"] for j in queue if not job_done(state, j)]
            if not remaining:
                log(state, args.gpu, "queue finished")
                return
            if all(attempts(state, j) >= args.max_attempts for j in queue if not job_done(state, j)):
                log(state, args.gpu, f"exit: only failed jobs remain: {remaining}")
                return
            time.sleep(30)  # the remaining jobs are held by the other worker
            continue

        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu), CUBLAS_WORKSPACE_CONFIG=":4096:8",
                   OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTHONUNBUFFERED="1")
        command = [args.python, str(ROOT / "scripts/confirmation" / job["runner"]), *job["args"],
                   "--stop-file", str(args.stop_file)]
        log_path = state / "logs" / f"{job['id']}.log"
        log(state, args.gpu, f"start {job['id']}")
        with log_path.open("a") as stream:
            stream.write(f"\n=== {datetime.datetime.now():%Y-%m-%d %H:%M:%S} gpu={args.gpu} {' '.join(command)}\n")
            stream.flush()
            child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
            yielded = False
            while child.poll() is None:
                time.sleep(args.poll)
                if args.stop_file.exists() or halt.exists():
                    stop_child("STOP or HALT")
                    break
                if args.yield_to_others:
                    others = other_users_on_gpu(uuid, me)
                    if others:
                        yielded = True
                        stop_child(f"GPU needed by {sorted(set(others))}")
                        break
            code = child.wait()
        child = None
        free_checks = 0
        output = ROOT / job["output"]
        if code == 0:
            problems = audit_package(output, job["expected"], job.get("checkpoint", True))
            recorded_failures = list(output.rglob("failure.json"))
            if recorded_failures:
                # A trajectory that failed for a real reason (for example a zero-weight batch) is a
                # recorded outcome, not a pipeline fault: keep it, do not retry, report it, go on.
                (state / "failed" / f"{job['id']}.count").write_text(str(args.max_attempts))
                (state / "failed" / f"{job['id']}.json").write_text(json.dumps(
                    dict(job=job["id"], failures=[str(f.relative_to(ROOT)) for f in recorded_failures], problems=problems[:20]), indent=2))
                log(state, args.gpu, f"ATTENTION {job['id']}: {len(recorded_failures)} trajectories recorded a failure; job set aside")
                continue
            if problems:
                halt.write_text(json.dumps(dict(job=job["id"], problems=problems[:20]), indent=2))
                log(state, args.gpu, f"HALT: audit of {job['id']} failed: {problems[:3]}")
                return
            (state / "done" / f"{job['id']}.json").write_text(json.dumps(
                dict(job=job["id"], finished=f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}", gpu=args.gpu,
                     host=socket.gethostname(), trajectories=job["expected"])))
            log(state, args.gpu, f"done {job['id']} ({job['expected']} trajectories, audit clean)")
        elif code in (YIELD_EXIT, LOCKED_EXIT, -signal.SIGTERM, -signal.SIGKILL) or yielded:
            log(state, args.gpu, f"yielded {job['id']} (exit {code})")
        else:
            tail = log_path.read_text()[-3000:]
            if "InferenceGuardError" in tail:
                halt.write_text(json.dumps(dict(job=job["id"], problems=["inference guard failed"], log=str(log_path))))
                log(state, args.gpu, f"HALT: inference guard failed in {job['id']}")
                return
            count = attempts(state, job) + 1
            (state / "failed" / f"{job['id']}.count").write_text(str(count))
            log(state, args.gpu, f"FAILED {job['id']} exit {code}, attempt {count}; see {log_path}")


if __name__ == "__main__":
    main()
