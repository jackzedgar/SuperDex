"""Stage 3: retarget every candidate of the frozen pool with the registered builder (scripts/a1_prepare_task.py, velocity-
constrained version 2), then build the collision SDF of every object with a kinematically qualified task
(scripts/a1_prepare_geometry.py --object). CPU only, one process per task; reruns skip finished tasks and grids.

Usage: s3_retarget.py CANDIDATES_JSON [--workers 160]
"""
import argparse
import ast
import concurrent.futures
import json
import os
import subprocess
import time
from pathlib import Path

R = Path(os.environ["SUPERDEX_ROOT"])
TASKS = R / "data/a1_processed/tasks"
LOGS = R / "runs/stage3_20261107/retarget_logs"
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")


def run(args, log):
    with log.open("a") as f:
        return subprocess.run(args, cwd=R, env=ENV, stdout=f, stderr=subprocess.STDOUT).returncode


def main():
    p = argparse.ArgumentParser()
    p.add_argument("candidates")
    p.add_argument("--workers", type=int, default=160)
    a = p.parse_args()
    manifest = Path(a.candidates).resolve()
    rows = json.loads(manifest.read_text())["candidates"]
    LOGS.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()

    def task(i):
        t = rows[i]["task_id"]
        if not (TASKS / t / "qualification.json").exists():
            run([str(R / ".venv-mjw/bin/python"), "-u", "scripts/a1_prepare_task.py", "--manifest", str(manifest), "--index", str(i)], LOGS / f"{t}.log")
        q = TASKS / t / "qualification.json"
        return t, json.loads(q.read_text())["kinematic_candidate"] if q.exists() else None

    def seconds(r):
        if r["source"] == "hot3d":
            return (r["end_frame"] - r["start_frame"]) / 30
        lo, hi = ast.literal_eval(r["interval"])[1]
        return (hi - lo) / 120

    # Longest sources last would idle the pool at the end; start them first.
    order = sorted(range(len(rows)), key=lambda i: -seconds(rows[i]))
    status = {}
    with concurrent.futures.ThreadPoolExecutor(a.workers) as ex:
        for t, ok in ex.map(task, order):
            status[t] = ok
            if len(status) % 20 == 0 or len(status) == len(rows):
                print(json.dumps(dict(event="retarget", done=len(status), qualified=sum(v is True for v in status.values()), failed_gates=sum(v is False for v in status.values()),
                                      errors=sum(v is None for v in status.values()), seconds=round(time.monotonic() - start))), flush=True)
    keys = sorted({r["object_key"] for r in rows if status.get(r["task_id"])})

    def grid(key):
        if not (R / f"data/a1_geometry/objects/{key}/grid.json").exists():
            run([str(R / ".venv-mjw/bin/python"), "-u", "scripts/a1_prepare_geometry.py", "--object", key], LOGS / f"geometry_{key}.log")
        return key, (R / f"data/a1_geometry/objects/{key}/grid.json").exists()

    with concurrent.futures.ThreadPoolExecutor(min(a.workers, 64)) as ex:
        grids = dict(ex.map(grid, keys))
    summary = dict(event="end", tasks=len(rows), qualified=sum(v is True for v in status.values()), failed_gates=sum(v is False for v in status.values()), errors=sum(v is None for v in status.values()),
                   objects_with_qualified_task=len(keys), grids_ready=sum(grids.values()), seconds=round(time.monotonic() - start))
    (R / "runs/stage3_20261107/retarget_summary.json").write_text(json.dumps(dict(summary=summary, status=status, grids=grids), indent=1))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
