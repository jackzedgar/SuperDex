"""Stage 0: settling anchors with their states saved, plus open-loop base-action replay from every bin.

Anchor rule (algorithm page): per 25-step bin, hold the reference with PD for 20 controls, object free, nominal xi;
reject on penetration > 2 mm or object drift > 1 cm, then try later frames in the bin (offsets 0/5/10/15/20).
The settled physical state is saved for reset: qpos, qvel, ctrl, command history, wrist servo, held frame.

Replay pass (feasibility statistic used to rank Probe-12 candidates, not a plan criterion): from every bin start
(anchor if one exists, else the raw reference frame), execute u_base (zero residual) for up to 100 controls with
nominal xi and record the first termination step and its reason.

Usage: s0_anchors.py OUT_DIR [TASK ...]   (default: all Probe-40 tasks)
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

BIN, OFFSETS, HOLD, REPLAY = 25, [0, 5, 10, 15, 20], 20, 100


def nominal_context(env):
    m = env.m
    nominal = {k: np.array(getattr(m, k)) for k in DR_FIELDS}
    context = draw_context(m, env.task, nominal, 0, env.hand_geom, env.floor_geom, env.object_body, enabled=False)
    for name in DR_FIELDS + DERIVED_FIELDS:
        env.fields[name][:] = torch.as_tensor(np.array(getattr(m, name), dtype=np.float32), device="cuda")
    env.context[:] = torch.as_tensor(context, device="cuda")
    for k, v in nominal.items():
        getattr(m, k)[:] = v


def penetration(env):
    c = env.wd.contact
    total = int(wp.to_torch(env.wd.nacon).max())
    out = torch.zeros(env.n, device="cuda")
    if total:
        world = wp.to_torch(c.worldid)[:total].long()
        out.scatter_reduce_(0, world, (-wp.to_torch(c.dist)[:total]).clamp_min(0), "amax", include_self=True)
    return out


def main():
    wp.init()
    wp.set_device("cuda:0")
    torch.cuda.set_stream(torch.cuda.Stream())
    stream = torch.cuda.current_stream()
    wp.set_stream(shared_wp_stream(stream))
    torch.set_num_threads(2)
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((R / "configs/a1_probe40_v1.json").read_text())
    strata = {r["task_id"]: r["stratum"] for r in manifest["tasks"]}
    tasks = sys.argv[2:] or sorted(strata, key=lambda t: (strata[t], t))
    summary_path = out / "anchors_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    for task in tasks:
        if task in summary:
            continue
        length = len(np.load(R / "data/a1_processed/tasks" / task / "reference.npz")["qpos"])
        bins = list(range(0, length - 1, BIN))
        starts = torch.tensor([min(b + o, length - 2) for b in bins for o in OFFSETS], device="cuda")
        n = len(starts)
        shared = SharedState(n, 1)
        env = BatchedTaskEnv(R / "data/a1_processed/tasks" / task, n, stream, [1], [], shared, 0, nconmax=192, njmax=768)
        zero = torch.zeros(n, 52, device="cuda")

        # Pass 1: settle.
        env.reset_worlds(env.all_ids, starts, torch.zeros(n, dtype=torch.long, device="cuda"))
        env.shared.flush_resets()
        nominal_context(env)
        start_obj = env.qpos[:, env.task.nu:env.task.nu + 3].clone()
        with torch.no_grad():
            for _ in range(HOLD):
                env.phase.copy_(starts)
                env.step(zero)
        torch.cuda.synchronize()
        drift = torch.linalg.vector_norm(env.qpos[:, env.task.nu:env.task.nu + 3] - start_obj, dim=-1)
        pen = penetration(env)
        finite = torch.isfinite(env.qpos).all(-1) & torch.isfinite(env.qvel).all(-1)
        ok = ((drift <= .01) & (pen <= .002) & finite).reshape(len(bins), len(OFFSETS))
        settled = dict(qpos=env.qpos.clone(), qvel=env.qvel.clone(), ctrl=env.ctrl.clone(), history=env.history.clone(), servo=env.servo.clone())
        anchored = ok.any(1)
        first = ok.float().argmax(1)
        chosen_world = torch.arange(len(bins), device="cuda") * len(OFFSETS) + first  # offset 0 when none is ok
        bin_start_world = torch.arange(len(bins), device="cuda") * len(OFFSETS)
        world = torch.where(anchored, chosen_world, bin_start_world)
        frame = starts[world]

        # Pass 2: replay u_base from each bin start (anchor, or raw reference frame without one).
        ids = torch.arange(len(bins), device="cuda")
        override = dict(mask=anchored, qpos=settled["qpos"][world[anchored]], qvel=settled["qvel"][world[anchored]], ctrl=settled["ctrl"][world[anchored]], history=settled["history"][world[anchored]], servo=settled["servo"][world[anchored]])
        env.reset_worlds(ids, frame, torch.zeros(len(bins), dtype=torch.long, device="cuda"), override)
        env.shared.flush_resets()
        nominal_context(env)
        failed_at = torch.full((n,), REPLAY, dtype=torch.long, device="cuda")
        reason = torch.zeros(n, dtype=torch.long, device="cuda")
        ended = torch.zeros(n, dtype=torch.bool, device="cuda")
        pos_err = torch.zeros(n, REPLAY, device="cuda")
        with torch.no_grad():
            for k in range(REPLAY):
                _, _, done, info = env.step(zero)
                pos_err[:, k] = info["pos_error"]
                fail = info["failure"] & ~ended
                failed_at = torch.where(fail, torch.full_like(failed_at, k + 1), failed_at)
                reason = torch.where(fail, info["reason"], reason)
                timeout_now = env.timeout & ~ended & ~info["failure"]
                failed_at = torch.where(timeout_now, torch.full_like(failed_at, -(k + 1)), failed_at)  # negative: reached the reference end
                ended |= done
        b = len(bins)
        survive = failed_at[:b]
        np.savez_compressed(out / f"{task}.npz", bins=np.array(bins), anchored=anchored.cpu().numpy(), frame=frame.cpu().numpy(),
                            qpos=settled["qpos"][world].cpu().numpy(), qvel=settled["qvel"][world].cpu().numpy(), ctrl=settled["ctrl"][world].cpu().numpy(),
                            history=settled["history"][world].cpu().numpy(), servo=settled["servo"][world].cpu().numpy(),
                            drift_mm=(drift[world] * 1000).cpu().numpy(), penetration_mm=(pen[world] * 1000).cpu().numpy(),
                            replay_end=survive.cpu().numpy(), replay_reason=reason[:b].cpu().numpy(), replay_pos_err_mm=(pos_err[:b] * 1000).cpu().numpy())
        steps = survive.abs().float()
        reached_end = survive < 0
        summary[task] = dict(stratum=strata.get(task), frames=length, bins=b, anchored_bins=int(anchored.sum()), anchored_fraction=round(float(anchored.float().mean()), 3),
                             replay_median_steps=float(steps.median()), replay_survive32=round(float(((steps >= 32) | reached_end).float().mean()), 3),
                             replay_survive100=round(float(((steps >= REPLAY) | reached_end).float().mean()), 3),
                             replay_anchor_median_steps=float(steps[anchored].median()) if anchored.any() else None,
                             replay_reasons={str(int(r)): int((reason[:b] == r).sum()) for r in torch.unique(reason[:b])})
        print(task[:52].ljust(52), json.dumps({k: v for k, v in summary[task].items() if k != "stratum"}), flush=True)
        summary_path.write_text(json.dumps(summary, indent=1))
        del env, shared
        torch.cuda.empty_cache()
    agg = {}
    for row in summary.values():
        s = agg.setdefault(row["stratum"], dict(tasks=0, bins=0, anchored=0))
        s["tasks"] += 1
        s["bins"] += row["bins"]
        s["anchored"] += row["anchored_bins"]
    print("SUMMARY", json.dumps(agg), flush=True)


if __name__ == "__main__":
    main()
