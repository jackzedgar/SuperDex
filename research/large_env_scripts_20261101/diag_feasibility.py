"""Why do tasks terminate within a few controls? Termination reason, step, and reference-state contact on 40 tasks."""
import json
import os
import sys
from pathlib import Path

R = Path(os.environ["SUPERDEX_ROOT"])
sys.path[:0] = [str(R / "large_env_scripts_20261101"), str(R / "collection_v4_r2_runtime_20261101")]

import mujoco
import numpy as np
import torch
import warp as wp

import a1_policy
from a1_batched_env import shared_wp_stream
from a1_portable_model import load_task_model
from train_large_ppo import Pool, DocumentPolicy

wp.init()
wp.set_device("cuda:0")
torch.cuda.set_stream(torch.cuda.Stream())
wp.set_stream(shared_wp_stream(torch.cuda.current_stream()))
a1_policy.set_time_mode("remaining")
torch.set_num_threads(2)
checkpoint = sys.argv[1]
out_path = sys.argv[2]
rows = sorted(json.loads((R / "configs/a1_probe40_v1.json").read_text())["tasks"], key=lambda r: (r["stratum"], r["task_id"]))
tasks = [r["task_id"] for r in rows]
ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
policy = DocumentPolicy(1).cuda()
policy.load_state_dict(ck["policy"])
policy.eval()
REASONS = {0: "timeout", 1: "object_position", 2: "object_orientation", 3: "wrist", 4: "nonfinite"}


def cpu_reference(task):
    """Reference contact at sampled frames: deepest hand-object and object-floor penetration."""
    path = R / "data/a1_processed/tasks" / task
    m = load_task_model(path)
    d = mujoco.MjData(m)
    raw = dict(np.load(path / "reference.npz"))
    q = json.loads((path / "qualification.json").read_text())
    body = m.body("object").id
    n = len(raw["qpos"])
    deepest_hand, deepest_floor, in_contact = [], [], []
    for f in np.linspace(0, n - 1, min(n, 12)).astype(int):
        d.qpos[:] = raw["qpos"][f]
        d.qvel[:] = raw["qvel"][f]
        mujoco.mj_forward(m, d)
        hand, floor = 0., 0.
        touching = 0
        for c in d.contact[:d.ncon]:
            bodies = {m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]}
            if body in bodies:
                if m.geom("floor").id in (c.geom1, c.geom2):
                    floor = min(floor, c.dist)
                else:
                    hand = min(hand, c.dist)
                    touching += 1
        deepest_hand.append(hand)
        deepest_floor.append(floor)
        in_contact.append(touching)
    return dict(frames=n, frame0_hand_mm=round(-deepest_hand[0] * 1000, 1), worst_hand_mm=round(-min(deepest_hand) * 1000, 1), worst_floor_mm=round(-min(deepest_floor) * 1000, 1), contacts_frame0=in_contact[0], qualification_max_penetration_mm=q.get("max_penetration_mm"), object_mass_g=round(float(m.body_mass[body]) * 1000, 1))


results = {}
for rank in range(3):
    chunk = tasks[rank::3]
    pool = Pool(chunk, 32, policy, rank, 64, 1, 64, 256)
    stats = {}
    with torch.no_grad():
        for e in pool.envs:
            k = e.n
            # Half the worlds start at frame 0, half across the trajectory.
            phases = torch.zeros(k, dtype=torch.long, device="cuda")
            phases[k // 2:] = torch.linspace(0, e.task.length - 2, k - k // 2, device="cuda").long()
            e.reset_worlds(e.all_ids, phases, torch.arange(k, device="cuda") % e.n_train_contexts)
        pool.shared.flush_resets()
        done = [torch.zeros(e.n, dtype=torch.bool, device="cuda") for e in pool.envs]
        reason = [torch.zeros(e.n, dtype=torch.long, device="cuda") for e in pool.envs]
        steps = [torch.zeros(e.n, device="cuda") for e in pool.envs]
        for tick in range(64):
            obs, goal, _ = pool.inputs()
            action = policy.distribution(obs, goal).mean * pool.mask.repeat_interleave(26, -1)
            pool.physics(action)
            for i, e in enumerate(pool.envs):
                newly = e.done & ~done[i]
                reason[i] = torch.where(newly, e.info["reason"], reason[i])
                steps[i] = torch.where(newly, e.count, steps[i])
                done[i] |= e.done
                ended = e.done.nonzero().flatten()
                if len(ended):
                    pool.reset(i, ended)
            pool.shared.flush_resets()
    for i, (e, task) in enumerate(zip(pool.envs, chunk)):
        h = e.n // 2
        survive = lambda m: float((~done[i][m] | (steps[i][m] >= 32)).float().mean())
        counts = {REASONS[int(v)]: int(c) for v, c in zip(*reason[i][:h].unique(return_counts=True)) if int(v) in REASONS}
        results[task] = dict(start0_median_steps=float(steps[i][:h][done[i][:h]].median()) if bool(done[i][:h].any()) else None, start0_survive32=round(survive(slice(0, h)), 2), start0_reasons=counts, uniform_survive32=round(survive(slice(h, e.n)), 2), **cpu_reference(task))
    print("rank", rank, "done", flush=True)
    del pool
    torch.cuda.synchronize()
    wp.synchronize()
with open(out_path, "w") as f:
    json.dump(results, f, indent=1)
for task, row in results.items():
    print(task[:40].ljust(40), json.dumps(row), flush=True)
