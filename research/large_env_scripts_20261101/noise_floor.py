"""Simulator repeatability floor: paired worlds with identical xi, state and actions; object divergence after 8 and 32 steps."""
import json
import os
import sys
from pathlib import Path

R = Path(os.environ["SUPERDEX_ROOT"])
sys.path[:0] = [str(R / "large_env_scripts_20261101"), str(R / "collection_v4_r2_runtime_20261101")]

import numpy as np
import torch
import warp as wp

import a1_policy
from a1_batched_env import shared_wp_stream
from train_large_ppo import Pool, DocumentPolicy
from world_model_mini import qmul, qconj, qlog

wp.init()
wp.set_device("cuda:0")
torch.cuda.set_stream(torch.cuda.Stream())
wp.set_stream(shared_wp_stream(torch.cuda.current_stream()))
a1_policy.set_time_mode("remaining")
torch.set_num_threads(2)
checkpoint, out_path = sys.argv[1], sys.argv[2]
rows = sorted(json.loads((R / "configs/a1_probe40_v1.json").read_text())["tasks"], key=lambda r: (r["stratum"], r["task_id"]))
tasks = [r["task_id"] for r in rows]
policy = DocumentPolicy(1).cuda()
policy.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["policy"])
policy.eval()
NW = 128
results = {8: dict(pos=[], rot=[]), 32: dict(pos=[], rot=[])}
per_task = {}
for rank in range(3):
    chunk = tasks[rank::3]
    pool = Pool(chunk, NW, policy, rank, 64, 7, 64, 256)
    with torch.no_grad():
        for repeat in range(3):
            alive = []
            for e in pool.envs:
                pairs = NW // 2
                phase = torch.randint(0, e.task.length - 2, (pairs,), device="cuda").repeat_interleave(2)
                ctx = torch.randint(0, e.n_train_contexts, (pairs,), device="cuda").repeat_interleave(2)
                e.reset_worlds(e.all_ids, phase, ctx)
                alive.append(torch.ones(pairs, dtype=torch.bool, device="cuda"))
            pool.shared.flush_resets()
            for step in range(1, 33):
                obs, goal, _ = pool.inputs()
                a = policy.distribution(obs, goal).mean + .1 * torch.randn(pool.N, 52, device="cuda")
                a = a * pool.mask.repeat_interleave(26, -1)
                # The second world of each pair repeats the first world's action exactly.
                a[1::2] = a[0::2]
                pool.physics(a)
                for i, (e, task) in enumerate(zip(pool.envs, chunk)):
                    alive[i] &= ~(e.done[0::2] | e.done[1::2])
                    if step in results:
                        nu = e.task.nu
                        p = e.qpos[:, nu:nu + 3]
                        q = e.qpos[:, nu + 3:nu + 7]
                        dp = torch.linalg.vector_norm(p[0::2] - p[1::2], dim=-1) * 1000
                        dr = torch.linalg.vector_norm(qlog(qmul(qconj(q[1::2]), q[0::2])), dim=-1) * 180 / np.pi
                        keep = alive[i]
                        results[step]["pos"] += dp[keep].cpu().tolist()
                        results[step]["rot"] += dr[keep].cpu().tolist()
                        row = per_task.setdefault(task, {8: [], 32: []})
                        row[step] += dp[keep].cpu().tolist()
    print("rank", rank, "done", flush=True)
    del pool


def describe(values):
    v = np.asarray(values)
    return dict(n=int(len(v)), median=round(float(np.median(v)), 3), p90=round(float(np.quantile(v, .9)), 3), le15=round(float(np.mean(v <= 15)), 3)) if len(v) else dict(n=0)


summary = {str(h): dict(position_mm=describe(results[h]["pos"]), orientation_deg=describe(results[h]["rot"])) for h in results}
summary["per_task_position_median_mm"] = {t[:44]: {str(h): describe(v[h]).get("median") for h in v} for t, v in per_task.items()}
with open(out_path, "w") as f:
    json.dump(summary, f, indent=1)
print(json.dumps({k: v for k, v in summary.items() if k != "per_task_position_median_mm"}), flush=True)
