"""Stage 3 reference-replay data: stage 1's collector (s1_collect.ReplayCollector, unchanged: u_base + N(0, sigma^2),
sigma in {0.05, 0.1, 0.2}, 2 s segments from uniformly drawn bins, settled anchors where they exist) on the frozen
Stage 3 dataset tasks. Only the task list, the context-table seed (sha256 of the task id instead of the Probe-40 index)
and the per-task quota differ.

Usage: s3_collect.py --selection SELECTION_JSON --rank R --world W [--quota 60000] [--worlds-per-task 128]
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

R = Path(os.environ["SUPERDEX_ROOT"])
sys.path.insert(0, str(R / "stage012_20261103"))
import s1_collect  # noqa: E402  (imports s1_patches: paths, segment_end, document SDF)
from s1_collect import ReplayCollector  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import warp as wp  # noqa: E402

from a1_batched_env import BatchedTaskEnv, SharedState, shared_wp_stream  # noqa: E402


def seed_of(text, size=8):
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:size], "big")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--selection", type=Path, required=True)
    p.add_argument("--rank", type=int, required=True)
    p.add_argument("--world", type=int, required=True)
    p.add_argument("--worlds-per-task", type=int, default=128)
    p.add_argument("--quota", type=int, default=60000)
    p.add_argument("--data-root", default="data/stage3/refreplay")
    p.add_argument("--anchors", default="runs/stage3_20261107/anchors")
    p.add_argument("--max-seconds", type=float, default=21600)
    a = p.parse_args()
    torch.set_num_threads(2)
    wp.init()
    wp.set_device("cuda:0")
    torch.cuda.set_stream(torch.cuda.Stream())
    stream = torch.cuda.current_stream()
    wp.set_stream(shared_wp_stream(stream))
    torch.manual_seed(31103 + a.rank)
    selection = json.loads(a.selection.read_text())
    every = sorted(t for v in selection["dataset_tasks"].values() for t in v)
    tasks = every[a.rank::a.world]
    tables = [[int(x) for x in np.random.default_rng(seed_of(f"s3_context:{t}", 4)).integers(0, 2**31, size=2048)] for t in tasks]
    shared = SharedState(a.worlds_per_task * len(tasks), len(tasks))
    collectors = []
    for lane, task in enumerate(tasks):
        env = BatchedTaskEnv(R / "data/a1_processed/tasks" / task, a.worlds_per_task, stream, tables[lane], [], shared, lane, nconmax=96, njmax=512, endpoint_forward=True)
        anchors = dict(np.load(R / a.anchors / f"{task}.npz"))
        collectors.append(ReplayCollector(env, tables[lane], task, R / a.data_root / task, a.quota, seed_of(f"s3_refreplay:{task}"), anchors))
        torch.cuda.synchronize()
    shared.flush_resets()
    print(json.dumps(dict(event="built", rank=a.rank, tasks=len(tasks), mem_mib=torch.cuda.memory_reserved() // 2**20)), flush=True)
    start, tick = time.monotonic(), 0
    stats = dict(episodes=0, dropped_nonfinite=0)
    with torch.no_grad():
        while any(c.total < c.quota for c in collectors) and time.monotonic() - start < a.max_seconds:
            for c in collectors:  # every lane steps, as in stage 1 (lanes share one SharedState)
                c.env.step(c.actions())
            torch.cuda.synchronize()
            for c in collectors:
                ended = c.after_step(stats)
                if ended:
                    c.reset(torch.tensor(ended, device="cuda"))
                    c.first_contacts()
            shared.pending = []  # Perception is not part of reference-replay data.
            tick += 1
            if tick % 100 == 0:
                os.sync()
                print(json.dumps(dict(event="progress", rank=a.rank, tick=tick, seconds=round(time.monotonic() - start), done=sum(c.total >= c.quota for c in collectors),
                                      controls=sum(min(c.total, c.quota) for c in collectors), stats=stats)), flush=True)
    os.sync()
    summary = dict(status="quota_complete" if all(c.total >= c.quota for c in collectors) else "budget_stop", rank=a.rank, seconds=time.monotonic() - start, controls={c.env.task.meta["task_id"]: c.total for c in collectors}, stats=stats)
    (R / a.data_root / f"summary_rank{a.rank}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
