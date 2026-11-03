"""Document settling anchors: per 25-step bin, hold the reference with PD for 20 controls, object free.
Reject on penetration > 2 mm or object drift > 1 cm, then try later frames in the bin. Reports |A|/B for all tasks given.
"""
import json
import os
import sys
from pathlib import Path

R = Path(os.environ["SUPERDEX_ROOT"])
sys.path[:0] = [str(R / "large_env_scripts_20261101"), str(R / "collection_v4_r2_runtime_20261101")]

import numpy as np
import torch
import warp as wp

from a1_batched_env import BatchedTaskEnv, SharedState, draw_context, shared_wp_stream, DR_FIELDS, DERIVED_FIELDS

wp.init()
wp.set_device("cuda:0")
torch.cuda.set_stream(torch.cuda.Stream())
stream = torch.cuda.current_stream()
wp.set_stream(shared_wp_stream(stream))
torch.set_num_threads(2)
out_path = sys.argv[1]
manifest = json.loads((R / "configs/a1_probe40_v1.json").read_text())
tasks = sys.argv[2:] or [r["task_id"] for r in manifest["tasks"]]
if tasks == ["ALL"]:
    tasks = sorted(p.name for p in (R / "data/a1_processed/tasks").iterdir() if (p / "reference.npz").exists() and (p / "qualification.json").exists())
meta = {t: json.loads((R / "data/a1_processed/tasks" / t / "qualification.json").read_text()) for t in tasks}
strata = {t: m.get("stratum") for t, m in meta.items()}
missing = sorted({m["object"]["object_key"] for m in meta.values() if not (R / f"data/a1_geometry/objects/{m['object']['object_key']}/sdf.npz").exists()})
print("objects without SDF", len(missing), missing, flush=True)
tasks = [t for t in tasks if meta[t]["object"]["object_key"] not in missing]
print("scanning", len(tasks), flush=True)
BIN, OFFSETS = 25, [0, 5, 10, 15, 20]
results = json.load(open(out_path)) if os.path.exists(out_path) else {}


def settle(env, phases):
    """Returns (drift_m, penetration_m) per world after holding each start phase for 20 controls with nominal xi."""
    n = env.n
    env.reset_worlds(env.all_ids, phases, torch.zeros(n, dtype=torch.long, device="cuda"))
    env.shared.flush_resets()
    m = env.m
    nominal = {k: np.array(getattr(m, k)) for k in DR_FIELDS}
    context = draw_context(m, env.task, nominal, 0, env.hand_geom, env.floor_geom, env.object_body, enabled=False)
    for name in DR_FIELDS + DERIVED_FIELDS:
        env.fields[name][:] = torch.as_tensor(np.array(getattr(m, name), dtype=np.float32), device="cuda")
    env.context[:] = torch.as_tensor(context, device="cuda")
    for k, v in nominal.items():
        getattr(m, k)[:] = v
    start = env.qpos[:, env.task.nu:env.task.nu + 3].clone()
    zero = torch.zeros(n, 52, device="cuda")
    with torch.no_grad():
        for _ in range(20):
            env.phase.copy_(phases)  # Hold the reference: the command stays at this bin frame.
            env.step(zero)
    torch.cuda.synchronize()
    drift = torch.linalg.vector_norm(env.qpos[:, env.task.nu:env.task.nu + 3] - start, dim=-1)
    c = env.wd.contact
    total = int(wp.to_torch(env.wd.nacon).max())
    penetration = torch.zeros(n, device="cuda")
    if total:
        world = wp.to_torch(c.worldid)[:total].long()
        penetration.scatter_reduce_(0, world, (-wp.to_torch(c.dist)[:total]).clamp_min(0), "amax", include_self=True)
    finite = torch.isfinite(env.qpos).all(-1)
    return drift, penetration, finite


for index, task in enumerate(tasks):
    if task in results:
        continue
    length = len(np.load(R / "data/a1_processed/tasks" / task / "reference.npz")["qpos"])
    bins = list(range(0, length - 1, BIN))
    starts = [min(b + o, length - 2) for b in bins for o in OFFSETS]
    n = len(starts)
    shared = SharedState(n, 1)
    env = BatchedTaskEnv(R / "data/a1_processed/tasks" / task, n, stream, [1], [], shared, 0, nconmax=192, njmax=768)
    drift, penetration, finite = settle(env, torch.tensor(starts, device="cuda"))
    ok = ((drift <= .01) & (penetration <= .002) & finite).reshape(len(bins), len(OFFSETS))
    anchored = ok.any(1)
    results[task] = dict(stratum=strata.get(task), frames=length, bins=len(bins), anchored_bins=int(anchored.sum()), first_bin_anchored=bool(anchored[0]), frame0_ok=bool(ok[0, 0]), frame0_drift_mm=round(float(drift[0]) * 1000, 1), frame0_penetration_mm=round(float(penetration[0]) * 1000, 2), median_drift_mm=round(float(drift.median()) * 1000, 1))
    print(task[:48].ljust(48), json.dumps({k: v for k, v in results[task].items() if k != "stratum"}), flush=True)
    del env, shared
    torch.cuda.empty_cache()
    if True:
        with open(out_path, "w") as f:
            json.dump(results, f, indent=1)
with open(out_path, "w") as f:
    json.dump(results, f, indent=1)
summary = {}
for row in results.values():
    s = summary.setdefault(row["stratum"], dict(tasks=0, bins=0, anchored=0, first_bin=0, frame0=0))
    s["tasks"] += 1
    s["bins"] += row["bins"]
    s["anchored"] += row["anchored_bins"]
    s["first_bin"] += row["first_bin_anchored"]
    s["frame0"] += row["frame0_ok"]
print("SUMMARY", json.dumps(summary), flush=True)
