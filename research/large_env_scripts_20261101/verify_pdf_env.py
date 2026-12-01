"""Checks against the PDFs before any long run: scene settings on all 40 tasks and perception statistics."""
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
from a1_policy import policy_inputs
from a1_state import encode
from a1_portable_model import load_task_model
from a1_batched_env import BatchedTaskEnv, shared_wp_stream
from a1_perception import segment_distance_squared

manifest = json.loads((R / "configs/a1_probe40_v1.json").read_text())
report = dict(problems=[])
ts, hulls, voxels, margins, strata = set(), [], [], [], {}
for row in manifest["tasks"]:
    task = R / "data/a1_processed/tasks" / row["task_id"]
    m = load_task_model(task)
    ts.add(round(float(m.opt.timestep), 6))
    body = m.body("object").id
    collide = [g for g in np.flatnonzero(m.geom_bodyid == body) if m.geom_contype[g] or m.geom_conaffinity[g]]
    hulls.append(len(collide))
    q = json.loads((task / "qualification.json").read_text())
    key = q["object"]["object_key"]
    d = np.load(R / f"data/a1_geometry/objects/{key}/sdf.npz")
    voxels.append(float(np.max(d["spacing"])))
    pos = np.array(m.mesh_vert)
    strata[row["stratum"]] = strata.get(row["stratum"], 0) + 1
report.update(timesteps=sorted(ts), hulls_max=max(hulls), hulls_min=min(hulls), voxel_max_mm=max(voxels) * 1000, strata=strata)
if ts != {0.002}:
    report["problems"].append("timestep differs from 2 ms")
if max(hulls) > 16:
    report["problems"].append(f"object has {max(hulls)} convex pieces, document allows 16")
if max(voxels) > .003 + 1e-6:
    report["problems"].append(f"voxel {max(voxels)*1000:.2f} mm exceeds 3 mm")
print(json.dumps(report), flush=True)

# Segment distance against a brute-force sample.
torch.manual_seed(0)
a = torch.rand(2000, 4, 3)
sampled = torch.linspace(0, 1, 201)
p = a[:, 0, None] + sampled[:, None] * (a[:, 1] - a[:, 0])[:, None]
q = a[:, 2, None] + sampled[:, None] * (a[:, 3] - a[:, 2])[:, None]
brute = torch.cdist(p, q).square().flatten(1).min(1).values
exact = segment_distance_squared(a[:, 0], a[:, 1], a[:, 2], a[:, 3])
print("segment distance: max overestimate", float((exact - brute).max()), "max brute excess", float((brute - exact).max()), flush=True)

wp.init()
wp.set_device("cuda:0")
torch.cuda.set_stream(torch.cuda.Stream())
stream = torch.cuda.current_stream()
wp.set_stream(shared_wp_stream(stream))
a1_policy.set_time_mode("remaining")
task = R / "data/a1_processed/tasks" / manifest["tasks"][0]["task_id"]
nworld = 64
env = BatchedTaskEnv(task, nworld, stream, list(range(1, 33)), [])
env.capture_perception()
env.capture_inputs(policy_inputs, encode)
torch.cuda.synchronize()
perc = env.perception
ids = env.all_ids
# Random numbers must change between graph replays or the noise would be frozen.
env.reset_worlds(ids, torch.zeros(nworld, dtype=torch.long, device="cuda"), torch.zeros(nworld, dtype=torch.long, device="cuda"))
history, eps_hist = [], []
frames = 0
for step in range(40):
    before = perc.ring_time[:, 0].clone()
    env.step(torch.zeros(nworld, 52, device="cuda"))
    torch.cuda.synchronize()
    frames += float((perc.ring_time[:, 0] != before).float().mean())
    eps_hist.append(perc.eps.clone())
    history.append(env.noisy_sh[:, -1, :20].clone() - env.sh[:, -1, :20])
    obs, goal, value = env.inputs()
    ended = env.done.nonzero().flatten()
    if len(ended):
        env.reset_worlds(ended, torch.zeros(len(ended), dtype=torch.long, device="cuda"), torch.zeros(len(ended), dtype=torch.long, device="cuda"))
noise = torch.stack(history)
print(dict(
    camera_frames_per_control=round(frames / 40, 3), expected=round(30 * .02, 3),
    proprio_noise_abs_max=float(noise.abs().max()), proprio_noise_changes=float((noise[1:] - noise[:-1]).abs().mean()),
    eps_changes=float((eps_hist[-1] - eps_hist[0]).abs().mean()), obs_dim=obs.shape[1], goal_dim=goal.shape[1], value_dim=value.shape[1],
    obs_finite=bool(torch.isfinite(obs).all()), age_range=[float(perc.age.min()), float(perc.age.max())], valid_mean=float(perc.valid.mean()),
    occ_mean=float(perc.occlusion(env.current_state, env.mask).mean()),
    base_command_tracks_reference=float((env.base_command[:, 6:26] - env.task.qpos[(torch.arange(env.task.length, device="cuda") + 1).clamp(max=env.task.length - 1), 6:26]).abs().max()),
), flush=True)
print("mem_mib", torch.cuda.max_memory_reserved() // 2**20, flush=True)
