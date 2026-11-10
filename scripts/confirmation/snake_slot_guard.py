#!/usr/bin/env python3
"""Switch each Snake GPU worker between yielding and non-yielding mode by our booked slots.

Outside our bookings a worker runs with `--yield-to-others`: it uses the GPU only while nobody else
does and steps aside when another user starts. Inside a slot booked under our name the GPU is ours:
the worker runs without that flag and keeps going even if another user's job is still on the GPU.
Other users' processes are never signalled; only our own worker PIDs are.

The slots file is JSON: {"0": [["2026-11-11T05:00", "2026-11-11T09:00"], ...], "1": [...]}, GPU index
as used by nvidia-smi, local time Europe/Rome (the booking calendars "Snake GPU 1" and "Snake GPU 2"
are indices 0 and 1). The file is re-read every cycle, so bookings can be edited while this runs.

Switching sends SIGTERM to our worker; it stops its child after the current optimiser step (the
partial trajectory is removed and rerun) and exits, then the worker is started again in the other
mode. This script does not change any pipeline code and is not part of the code tree hash.
"""

import argparse
import datetime
import json
import os
import signal
import subprocess
import time
from pathlib import Path
from zoneinfo import ZoneInfo

ROME = ZoneInfo("Europe/Rome")


def in_slot(slots, now):
    for start, end in slots:
        a = datetime.datetime.fromisoformat(start).replace(tzinfo=ROME)
        b = datetime.datetime.fromisoformat(end).replace(tzinfo=ROME)
        if a <= now < b:
            return True
    return False


def our_workers(gpu):
    """PIDs and yield mode of our rerun_worker.py processes for this GPU."""
    out = subprocess.run(["pgrep", "-u", str(os.getuid()), "-af", "rerun_worker.py"], capture_output=True, text=True).stdout
    found = []
    for line in out.splitlines():
        pid, _, cmd = line.partition(" ")
        args = cmd.split()
        if "rerun_worker.py" not in cmd or "--gpu" not in args or "python" not in args[0]:
            continue
        if args[args.index("--gpu") + 1] == str(gpu):
            found.append((int(pid), "--yield-to-others" in args))
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--slots", type=Path, required=True)
    parser.add_argument("--python", required=True)
    parser.add_argument("--session", default="thesis_rerun")
    parser.add_argument("--stop-file", type=Path, default=Path.home() / "al_runs/STOP")
    parser.add_argument("--interval", type=float, default=30.0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    state = args.root / "results/confirmation_repaired/_state"
    log_path = state / "slot_guard.log"

    def log(message):
        line = f"[{datetime.datetime.now(ROME):%Y-%m-%d %H:%M:%S %Z}] {message}"
        print(line, flush=True)
        with log_path.open("a") as stream:
            stream.write(line + "\n")

    log(f"slot guard start dry_run={args.dry_run}")
    while True:
        if args.stop_file.exists() or (state / "HALT").exists():
            time.sleep(args.interval)
            continue
        slots = json.loads(args.slots.read_text())
        now = datetime.datetime.now(ROME)
        queue = json.loads((state / "queue.json").read_text())
        work_left = any(not (state / "done" / f"{j['id']}.json").exists() for j in queue)
        for gpu, gpu_slots in sorted(slots.items()):
            ours = in_slot(gpu_slots, now)
            workers = our_workers(gpu)
            wrong = [pid for pid, yields in workers if yields == ours]   # in our slot a yielding worker is wrong, and vice versa
            right = [pid for pid, yields in workers if yields != ours]
            if wrong:
                log(f"gpu {gpu}: {'our slot' if ours else 'not our slot'}; stopping our worker pid {wrong} to switch mode")
                if not args.dry_run:
                    for pid in wrong:
                        os.kill(pid, signal.SIGTERM)
                    time.sleep(60)   # cooperative stop of the child (the worker waits up to 45 s)
                    workers = our_workers(gpu)
                    right = [pid for pid, yields in workers if yields != ours]
            if not right and work_left and not [pid for pid, yields in our_workers(gpu) if yields == ours]:
                flag = "" if ours else " --yield-to-others"
                window = f"{'own' if ours else 'yield'}{gpu}_{now:%d%H%M}"
                command = (f"cd {args.root} && {args.python} scripts/confirmation/rerun_worker.py --queue {state}/queue.json "
                           f"--state-dir {state} --gpu {gpu} --python {args.python}{flag} 2>&1 | tee -a {state}/tmux_gpu{gpu}.out")
                log(f"gpu {gpu}: starting worker in {'non-yielding (our slot)' if ours else 'yielding'} mode")
                if not args.dry_run:
                    subprocess.run(["tmux", "new-window", "-d", "-t", args.session, "-n", window, command], check=False)
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
