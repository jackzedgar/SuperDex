"""Stage 1 reference-replay data on Probe-12: no policy is trained or used.

Plan: from each bin's settling anchor, replay the retargeted base action u_base with action noise
sigma in {0.05, 0.1, 0.2}; each segment at most 2 s, then reset; about 3 million transitions in total.
Execution choices recorded in every episode's metadata:
- Bins are drawn uniformly per task. A bin without an anchor starts from its raw reference frame (start_kind
  'reference'); the plan's fallback for such bins (buffer states that survived 0.5 s) needs a policy buffer,
  which stage 1 does not have.
- One sigma per segment, uniform over the three values; noise i.i.d. per control in normalized action units.
- xi per segment from the task's fixed 2048-context table (same table rule as the PPO-Sim collectors), so a
  family (source sequence, context seed) keeps one train/development/test split.
- Contact summaries are stored (phase labels need them); per-contact details are not, to save disk.

Usage: s1_collect.py --rank R --world W --quota CONTROLS_PER_TASK --data-root data/stage012/s1_refreplay
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import s1_patches  # noqa: F401  (paths, segment_end, document SDF)

R = Path(os.environ["SUPERDEX_ROOT"])

import numpy as np
import torch
import warp as wp
import mujoco_warp as mjw

from a1_batched_env import BatchedTaskEnv, SharedState, shared_wp_stream
from a1_episode_data import EpisodeWriter, pack_state
from a1_episode_contract import is_complete_episode
import a1_episode_data as _episode_data
from collect_large import BatchContacts, _NoPerEpisodeFsync

_episode_data.os = _NoPerEpisodeFsync()
SIGMAS = (.05, .1, .2)
SEGMENT = 100
EMPTY_DETAILS = np.zeros((0, 16), dtype=np.float32)


class ReplayCollector:
    def __init__(self, env, table, task_id, output, quota, rng_seed, anchors):
        self.env, self.table, self.quota = env, table, quota
        self.contacts = BatchContacts(env)
        self.rng = np.random.default_rng(rng_seed)
        self.anchor = {k: torch.as_tensor(v, device="cuda") for k, v in anchors.items() if k in ("qpos", "qvel", "ctrl", "history", "servo", "frame")}
        self.anchored = torch.as_tensor(anchors["anchored"], device="cuda")
        self.bins = torch.as_tensor(anchors["bins"], device="cuda")
        source = json.loads((R / "data/a1_processed/tasks" / task_id / "source_selection.json").read_text())
        if source["source"] == "hot3d":
            definitions = json.loads((R / "data/raw/hot3d/clip_definitions.json").read_text())
            family = definitions[str(int(source["clip"].split("-")[1]))]["sequence_id"]
        else:
            family = source["sequence"]
        self.writer = EpisodeWriter(output, env.task, "refreplay", dict(path="none: reference replay, no policy", sha256=None), family)
        self.total = sum(e["controls"] for e in self.writer.entries if is_complete_episode(e))
        n = env.n
        self.sigma = torch.zeros(n, device="cuda")
        self.steps = torch.zeros(n, dtype=torch.long, device="cuda")
        self.kind = ["reference"] * n
        self.open = [None] * n
        self.reset(env.all_ids)
        self.first_contacts()

    def reset(self, ids):
        e = self.env
        k = len(ids)
        ctx = torch.as_tensor(self.rng.integers(0, len(self.table), size=k), device="cuda")
        b = torch.as_tensor(self.rng.integers(0, len(self.bins), size=k), device="cuda")
        anchored = self.anchored[b]
        phase = torch.where(anchored, self.anchor["frame"][b], self.bins[b]).long()
        override = dict(mask=anchored, **{key: self.anchor[key][b[anchored]] for key in ("qpos", "qvel", "ctrl", "history", "servo")})
        e.reset_worlds(ids, phase, ctx, override)
        self.sigma[ids] = torch.as_tensor(self.rng.choice(SIGMAS, size=k), device="cuda", dtype=torch.float32)
        self.steps[ids] = 0
        for w, a in zip(ids.cpu().tolist(), anchored.cpu().tolist()):
            self.kind[w] = "anchor" if a else "reference"
        self.pending_reset = ids

    @torch.no_grad()
    def first_contacts(self):
        e = self.env
        ids = self.pending_reset
        mjw.forward(e.wm, e.wd)
        summary, _, _ = self.contacts.step()
        host = {k: v[ids].cpu().numpy() for k, v in dict(state=pack_state(e.state()), generalized=torch.cat([e.qpos, e.qvel], -1), contact=summary, phase=e.phase, context=e.context, history=e.history).items()}
        for row, w in enumerate(ids.cpu().tolist()):
            self.open[w] = dict(state=[host["state"][row]], generalized=[host["generalized"][row]], contact=[host["contact"][row]], phase=[int(host["phase"][row])], contact_ranges=[[0, 0]], request=[], action=[], applied=[], reward_terms=[], terminated=[], context=[host["context"][row]], initial_history=[host["history"][row].reshape(156)], start_phase=int(host["phase"][row]), seed=self.table[int(e.context_index[w])])

    def actions(self):
        e = self.env
        noise = self.sigma[:, None] * torch.randn(e.n, 52, device="cuda")
        return noise * e.task.mask.repeat_interleave(26, -1)

    @torch.no_grad()
    def after_step(self, stats):
        e = self.env
        self.steps += 1
        summary, _, _ = self.contacts.step()
        info = e.info
        ov = e.overflow()
        assert ov["nefc_max"] < ov["njmax"], f"Constraint capacity reached: {ov}"
        segment_end = (self.steps >= SEGMENT) & ~e.done
        done = e.done | segment_end
        fields = dict(state=pack_state(e.current_state), generalized=torch.cat([e.qpos, e.qvel], -1), request=e.requested, action=e.actions, applied=e.applied, reward_terms=info["terms"], contact=summary)
        host = {k: v.cpu().numpy() for k, v in fields.items()}
        phase, done_np, seg = e.phase.cpu().numpy(), done.cpu().numpy(), segment_end.cpu().numpy()
        failure, reason, finite = info["failure"].cpu().numpy(), info["reason"].cpu().numpy(), info["finite"].cpu().numpy()
        sigma = self.sigma.cpu().numpy()
        ended = []
        for w in range(e.n):
            ep = self.open[w]
            if not finite[w]:
                stats["dropped_nonfinite"] += 1
                ended.append(w)
                continue
            ep["contact_ranges"].append([0, 0])
            for key in ["state", "generalized", "request", "action", "applied", "reward_terms", "contact"]:
                ep[key].append(host[key][w])
            ep["phase"].append(int(phase[w]))
            ep["terminated"].append(int(done_np[w]))
            if done_np[w]:
                ended.append(w)
                if self.total < self.quota:
                    termination = "segment_end" if seg[w] else ("physics_failure_" + str(int(reason[w])) if failure[w] else "reference_end")
                    arrays = {k: np.asarray(ep[k]) for k in ["state", "generalized", "request", "action", "applied", "reward_terms", "contact", "phase", "terminated", "contact_ranges", "context", "initial_history"]}
                    arrays["contact_details"] = EMPTY_DETAILS
                    entry = self.writer.append(arrays, ep["seed"], ep["start_phase"], termination, metadata=dict(formal=True, method="stage1_reference_replay", policy="none", action="u_base + N(0, sigma^2) per control", policy_noise_sigma=float(sigma[w]), start_kind=self.kind[w], segment_limit_controls=SEGMENT, xi="per-segment draw from fixed 2048-context table", contact_details="not stored", execution="batched_mjw_world"))
                    self.total += entry["controls"]
                    stats["episodes"] += 1
                    stats[termination] = stats.get(termination, 0) + 1
                    stats["controls_" + self.kind[w]] = stats.get("controls_" + self.kind[w], 0) + entry["controls"]
        return ended


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rank", type=int, required=True)
    p.add_argument("--world", type=int, default=4)
    p.add_argument("--worlds-per-task", type=int, default=128)
    p.add_argument("--quota", type=int, default=250000)
    p.add_argument("--data-root", default="data/stage012/s1_refreplay")
    p.add_argument("--anchors", default="runs/stage012_20261103/s0_anchors")
    p.add_argument("--max-seconds", type=float, default=21600)
    a = p.parse_args()
    torch.set_num_threads(2)
    wp.init()
    wp.set_device("cuda:0")
    torch.cuda.set_stream(torch.cuda.Stream())
    stream = torch.cuda.current_stream()
    wp.set_stream(shared_wp_stream(stream))
    torch.manual_seed(1103 + a.rank)
    probe = json.loads((R / "stage012_20261103/probe12.json").read_text())
    ordered = [r["task_id"] for r in json.loads((R / "configs/a1_probe40_v1.json").read_text())["tasks"]]
    tasks = probe["tasks"][a.rank::a.world]
    tables = [[int(x) for x in np.random.default_rng(1800043000 + ordered.index(t) * 100000).integers(0, 2**31, size=2048)] for t in tasks]
    shared = SharedState(a.worlds_per_task * len(tasks), len(tasks))
    collectors = []
    for lane, task in enumerate(tasks):
        env = BatchedTaskEnv(R / "data/a1_processed/tasks" / task, a.worlds_per_task, stream, tables[lane], [], shared, lane, nconmax=96, njmax=512, endpoint_forward=True)
        anchors = dict(np.load(R / a.anchors / f"{task}.npz"))
        seed = int.from_bytes(hashlib.sha256(f"s1_refreplay:{task}".encode()).digest()[:8], "big")
        collectors.append(ReplayCollector(env, tables[lane], task, R / a.data_root / task, a.quota, seed, anchors))
        torch.cuda.synchronize()
    shared.flush_resets()
    print(json.dumps(dict(event="built", rank=a.rank, tasks=tasks, mem_mib=torch.cuda.memory_reserved() // 2**20)), flush=True)
    start, tick = time.monotonic(), 0
    stats = dict(episodes=0, dropped_nonfinite=0)
    with torch.no_grad():
        while any(c.total < c.quota for c in collectors) and time.monotonic() - start < a.max_seconds:
            for c in collectors:
                c.env.step(c.actions())
            torch.cuda.synchronize()
            for c in collectors:
                ended = c.after_step(stats)
                if ended:
                    c.reset(torch.tensor(ended, device="cuda"))
                    c.first_contacts()
            shared.pending = []  # Perception is not part of stage-1 data.
            tick += 1
            if tick % 100 == 0:
                os.sync()
                print(json.dumps(dict(event="progress", rank=a.rank, tick=tick, seconds=round(time.monotonic() - start), controls=[c.total for c in collectors], stats=stats)), flush=True)
    os.sync()
    summary = dict(status="quota_complete" if all(c.total >= c.quota for c in collectors) else "budget_stop", rank=a.rank, seconds=time.monotonic() - start, controls={c.env.task.meta["task_id"]: c.total for c in collectors}, stats=stats)
    (R / a.data_root / f"summary_rank{a.rank}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
