"""Stage 2 diagnostic (plan: model-exploitation monitor): imagined vs simulated return of the same policy.

From one checkpoint: reset Probe-12 worlds with the run's start distribution, then run the deterministic actor closed
loop for H = 32 controls twice from identical starts: in the simulator, and in the frozen world model (imagined
observations through C_zeta, analytic reward and soft survival). Reports the discounted H-step returns (no bootstrap),
the relative gap (alarm above 10 %), and the object position error between the two trajectories at h = 8, 16, 32,
per task.

Usage: s2_gap.py CHECKPOINT OUT_JSON [--worlds-per-task 64]
"""
import argparse
import json
import os
from pathlib import Path

import s1_patches  # noqa: F401

R = Path(os.environ["SUPERDEX_ROOT"])

import numpy as np
import torch
import warp as wp

import a1_policy
from a1_batched_env import shared_wp_stream, proprio_noisy
from a1_world_model import A1WorldModel
from a1_window_pool import load_model_state
from a1_geometry import A1Geometry
from a1_policy_legacy import OFFSETS
from train_large_ppo import Pool, DocumentPolicy
from s2_imagine import LaneTables, PerceptionZ, actor_inputs, proprio_noise, soft_survival, GAMMA
import s2_superdex  # noqa: F401  (perception occlusion buffer patch)
from s2_superdex import SuperDexPool, StartDistribution

H = 32


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("out")
    p.add_argument("--worlds-per-task", type=int, default=64)
    a = p.parse_args()
    wp.init()
    wp.set_device("cuda:0")
    torch.cuda.set_stream(torch.cuda.Stream())
    wp.set_stream(shared_wp_stream(torch.cuda.current_stream()))
    a1_policy.set_time_mode("remaining")
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    args = ck["args"]
    tasks = json.loads((R / "stage012_20261103/probe12.json").read_text())["tasks"]
    policy = DocumentPolicy(1).cuda()
    policy.load_state_dict(ck["policy"])
    policy.eval()
    n_all = a.worlds_per_task * len(tasks)
    pool = SuperDexPool.__new__(SuperDexPool)
    for name, dtype in [("track_bin", torch.long), ("track_t0", torch.long), ("track_h", torch.long), ("track_acc", torch.float32), ("track_open", torch.bool), ("k", torch.long), ("ep", torch.long)]:
        setattr(pool, name, torch.zeros(n_all, dtype=dtype, device="cuda"))
    pool.next_ep = 0
    Pool.__init__(pool, tasks, a.worlds_per_task, policy, 0, 2048, 777, 128, 256)
    pool.starts = StartDistribution(pool.envs, R / args["anchors"])
    for d, s in zip(pool.starts.lanes, ck["starts"]):
        for k, v in s.items():
            d[k] = v.cuda()
    pool.starts.tick()
    for i, e in enumerate(pool.envs):
        pool.reset(i, e.all_ids)
    pool.shared.flush_resets()
    lane_of_world = torch.cat([torch.full((e.n,), i, device="cuda") for i, e in enumerate(pool.envs)])
    object_keys = sorted({e.task.meta["object"]["object_key"] for e in pool.envs})
    kin = [dict(np.load(R / f"data/a1_processed/assets/hands/{side}/kinematics.npz")) for side in ["right", "left"]]
    geom = A1Geometry(kin, [dict(np.load(R / f"data/a1_geometry/objects/{k}/sdf.npz")) for k in object_keys]).cuda()
    tables = LaneTables(pool.envs, [object_keys.index(e.task.meta["object"]["object_key"]) for e in pool.envs])
    context_table = torch.stack([e.context_table for e in pool.envs])
    model = A1WorldModel(args["wm"], geom if args["wm"] == "W1" else None, 0).cuda()
    load_model_state(model, ck["model"])
    model.eval()
    mask = tables.mask[lane_of_world]
    amask = mask.repeat_interleave(26, -1)
    batch = tables.batch(lane_of_world)
    batch.policy_time_constants = torch.tensor([.04, .02, 0., 1., 1., 1.], device="cuda")
    batch.policy_offsets = torch.tensor(OFFSETS, device="cuda")

    with torch.no_grad():
        # Common start: the current (freshly reset) worlds, their context, perception state and observation history.
        s0 = pool.shared.sh[:, -1].clone()
        sh0 = [x.clone() for x in pool.shared.noisy_sh.unbind(1)]
        ah0 = [x.clone() for x in pool.shared.ah.unbind(1)]
        pz0 = PerceptionZ.pack(pool.perception)
        phase0 = pool.shared.phase.clone()
        ctx = context_table[lane_of_world, torch.cat([e.context_index for e in pool.envs])]
        last_index = tables.length[lane_of_world] - 1
        # Simulator rollout.
        J_sim = torch.zeros(n_all, device="cuda")
        alive = torch.ones(n_all, dtype=torch.bool, device="cuda")
        obj_sim, occ = [], []
        for h in range(H):
            obs, goal, _ = pool.inputs()
            act = policy.distribution(obs, goal).mean * amask
            pool.physics(act)
            r = torch.cat([e.reward for e in pool.envs])
            done = torch.cat([e.done for e in pool.envs])
            J_sim += torch.where(alive, GAMMA ** h * r, 0.)
            alive &= ~done
            obj_sim.append(torch.cat([e.current_state for e in pool.envs])[:, 274:277].clone())
            occ.append(pool.perception.occ_buf.clone())
        # World-model rollout from the identical starts.
        perc = PerceptionZ(pz0)
        s, sh, ah, last = s0, sh0, ah0, ah0[-1]
        J_wm = torch.zeros(n_all, device="cuda")
        c = torch.ones(n_all, device="cuda")
        obj_wm = []
        for h in range(H):
            ph = phase0 + h
            ups = (ph < last_index).float()
            obs, g = actor_inputs(batch, torch.stack(sh, 1), torch.stack(ah, 1), ph, perc)
            act = policy.distribution(obs, g).mean * amask
            u = batch.commands(act, ph, s)
            s = model(s, u, mask, ctx, batch.object_id)
            r, info = batch.reward(s, act, last, ph + 1, geom)
            J_wm += GAMMA ** h * c * ups * r
            c = c * soft_survival(info)
            perc.step(s[:, 274:281], occ[h])
            obj_wm.append(s[:, 274:277].clone())
            sh = [sh[1], sh[2], proprio_noise(s)]
            ah = [ah[1], ah[2], act]
            last = act
    err = {h: (torch.linalg.vector_norm(obj_wm[h - 1] - obj_sim[h - 1], dim=-1) * 1000) for h in (8, 16, 32)}
    rows = {}
    for i, e in enumerate(pool.envs):
        sel = lane_of_world == i
        js, jw = float(J_sim[sel].mean()), float(J_wm[sel].mean())
        rows[e.task.meta["task_id"]] = dict(J_sim=js, J_wm=jw, relative_gap=(jw - js) / max(abs(js), 1e-9), **{f"object_error_mm_h{h}_median": float(err[h][sel].median()) for h in err})
    js, jw = float(J_sim.mean()), float(J_wm.mean())
    out = dict(checkpoint=a.checkpoint, iteration=ck["iteration"], H=H, worlds=n_all, J_sim=js, J_wm=jw, relative_gap=(jw - js) / max(abs(js), 1e-9), alarm_over_10pct=abs(jw - js) > .1 * abs(js),
               **{f"object_error_mm_h{h}_median": float(err[h].median()) for h in err}, per_task=rows)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "per_task"}, indent=1))


if __name__ == "__main__":
    main()
