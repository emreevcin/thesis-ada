#!/usr/bin/env python3
"""Bounded final-checkpoint retention on a host with little free disk (GB10).

Runs beside the rerun worker and never touches a running job. Every `--interval` seconds it reads
the free space of the results disk and edits only the jobs of the live queue that have not started:

  free >= --min-free-gb   pending jobs keep their final checkpoints (about 11.2 GB per package)
  free <  --min-free-gb   pending jobs get `--no-final-checkpoint`
  free <  --stop-free-gb  the owner STOP file is created, so our own jobs stop cooperatively

A package is decided when it starts, so the worst case after a start at exactly `--min-free-gb`
leaves `--min-free-gb` minus one package of checkpoints free. Checkpoints leave the host only
through `offload_gb10_checkpoints.py`, which deletes a local file after the archived copy has
been verified against the SHA-256 recorded in `complete.json`.

The worker re-reads `queue.json` before every job; the file is replaced atomically.
"""

import argparse
import datetime
import json
import os
import shutil
import time
from pathlib import Path

FLAG = "--no-final-checkpoint"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="rerun folder that holds results/")
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--min-free-gb", type=float, default=35.0)
    parser.add_argument("--stop-free-gb", type=float, default=5.0)
    parser.add_argument("--stop-file", type=Path, default=Path.home() / "al_runs/STOP")
    parser.add_argument("--interval", type=float, default=120.0)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    queue_path = args.state_dir / "queue.json"
    log_path = args.state_dir / "checkpoint_retention.log"

    def log(message):
        line = f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {message}"
        print(line, flush=True)
        with log_path.open("a") as stream:
            stream.write(line + "\n")

    last = None
    while True:
        free_gb = shutil.disk_usage(args.root).free / 1e9
        if free_gb < args.stop_free_gb and not args.stop_file.exists():
            args.stop_file.parent.mkdir(parents=True, exist_ok=True)
            args.stop_file.touch()
            log(f"free {free_gb:.1f} GB < {args.stop_free_gb} GB: STOP file created")
        keep = free_gb >= args.min_free_gb
        queue = json.loads(queue_path.read_text())
        changed = []
        for job in queue:
            if (args.root / job["output"]).exists():
                continue  # started or finished: never edited
            has_flag = FLAG in job["args"]
            if keep and has_flag:
                job["args"] = [a for a in job["args"] if a != FLAG]
            elif not keep and not has_flag:
                job["args"] = [*job["args"], FLAG]
            else:
                continue
            job["checkpoint"] = keep
            changed.append(job["id"])
        if changed:
            tmp = queue_path.with_name(".queue.json.retention.tmp")
            tmp.write_text(json.dumps(queue, indent=1) + "\n")
            os.replace(tmp, queue_path)
        if changed or keep != last:
            log(f"free {free_gb:.1f} GB: pending jobs {'keep' if keep else 'omit'} final checkpoints"
                + (f"; edited {len(changed)} pending job(s)" if changed else ""))
        last = keep
        if args.once:
            return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
