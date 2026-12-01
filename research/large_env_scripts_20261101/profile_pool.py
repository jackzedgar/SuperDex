"""Segment timing for one training tick on a single GPU (no distributed)."""
import os
import sys
import time
from pathlib import Path

R = Path(os.environ["SUPERDEX_ROOT"])
sys.path[:0] = [str(R / "large_env_scripts_20261101"), str(R / "collection_v4_r2_runtime_20261101")]

import json
import torch
import warp as wp

import a1_policy
from a1_policy import CollectorPolicy
from a1_batched_env import shared_wp_stream
from train_large_ppo import Pool, DocumentPolicy

wp.init()
wp.set_device("cuda:0")
torch.cuda.set_stream(torch.cuda.Stream())
wp.set_stream(shared_wp_stream(torch.cuda.current_stream()))
a1_policy.set_time_mode("remaining")
torch.set_num_threads(2)
nworld = int(sys.argv[1])
manifest = json.loads((R / "configs/a1_probe40_v1.json").read_text())
rows = sorted(manifest["tasks"], key=lambda r: (r["stratum"], r["task_id"]))
tasks = [r["task_id"] for r in rows][0::4]
policy = DocumentPolicy(1).cuda()
pool = Pool(tasks, nworld, policy, 0, 64, 1, 64, 256)
print("mem", os.popen(f"nvidia-smi -i {os.environ['SUPERDEX_GPU_INDEX']} --query-gpu=memory.used --format=csv,noheader").read().strip(), flush=True)
seg = dict(inputs=0., policy=0., physics=0., done_scan=0., reset=0.)
sync = torch.cuda.synchronize


@torch.no_grad()
def tick():
    sync(); t = time.monotonic()
    obs, goal, value = pool.inputs()
    sync(); seg["inputs"] += time.monotonic() - t; t = time.monotonic()
    action, logp, v = policy.act(obs, goal, value, pool.mask)
    sync(); seg["policy"] += time.monotonic() - t; t = time.monotonic()
    pool.physics(action)
    sync(); seg["physics"] += time.monotonic() - t; t = time.monotonic()
    work = [(i, e, e.done.nonzero().flatten()) for i, e in enumerate(pool.envs)]
    sync(); seg["done_scan"] += time.monotonic() - t; t = time.monotonic()
    for i, e, ended in work:
        if len(ended):
            pool.reset(i, ended)
    pool.shared.flush_resets()
    sync(); seg["reset"] += time.monotonic() - t


for _ in range(3):
    tick()
for k in seg:
    seg[k] = 0.
N = 20
t0 = time.monotonic()
for _ in range(N):
    tick()
wall = time.monotonic() - t0
print("worlds", pool.N, "ticks/s", round(N / wall, 3), "controls/s", round(N * pool.N / wall), {k: round(v / N * 1000, 1) for k, v in seg.items()}, "ms/tick", flush=True)
