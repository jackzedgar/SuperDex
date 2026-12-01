"""Time rollout and evaluation on one GPU, with per-tick timing to find a stall."""
import json
import os
import sys
import time
from pathlib import Path

R = Path(os.environ["SUPERDEX_ROOT"])
sys.path[:0] = [str(R / "large_env_scripts_20261101"), str(R / "collection_v4_r2_runtime_20261101")]

import torch
import warp as wp

import a1_policy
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
t = time.monotonic()
d = pool.rollout(32)
torch.cuda.synchronize()
print("rollout32", round(time.monotonic() - t, 1), "lengths", [e.task.length for e in pool.envs], flush=True)
del d

seg = dict(inputs=0., policy=0., physics=0., scan=0., reset=0., flush=0.)
sync = torch.cuda.synchronize
with torch.no_grad():
    for e in pool.envs:
        k = e.n
        e.reset_worlds(e.all_ids, torch.zeros(k, dtype=torch.long, device="cuda"), e.n_train_contexts + torch.arange(k, device="cuda"))
    pool.shared.flush_resets()
    resets = 0
    for tick in range(30):
        sync(); t = time.monotonic()
        obs, goal, _ = pool.inputs()
        sync(); seg["inputs"] += time.monotonic() - t; t = time.monotonic()
        a = policy.distribution(obs, goal).mean * pool.mask.repeat_interleave(26, -1)
        sync(); seg["policy"] += time.monotonic() - t; t = time.monotonic()
        pool.physics(a)
        sync(); seg["physics"] += time.monotonic() - t; t = time.monotonic()
        work = [(e, e.done.nonzero().flatten()) for e in pool.envs]
        sync(); seg["scan"] += time.monotonic() - t; t = time.monotonic()
        for e, ended in work:
            if len(ended):
                resets += len(ended)
                e.reset_worlds(ended, torch.zeros(len(ended), dtype=torch.long, device="cuda"), e.n_train_contexts + torch.remainder(ended, e.n))
        sync(); seg["reset"] += time.monotonic() - t; t = time.monotonic()
        pool.shared.flush_resets()
        sync(); seg["flush"] += time.monotonic() - t
print("eval-like ms/tick", {k: round(v / 30 * 1000) for k, v in seg.items()}, "resets/tick", resets / 30, flush=True)
t = time.monotonic()
records = pool.evaluate(policy)
print("evaluate seconds", round(time.monotonic() - t, 1), "regular", [round(x["regular"], 3) for x in records], flush=True)
