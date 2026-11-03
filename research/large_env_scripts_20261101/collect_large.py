"""Batched PPO-Sim noisy collection writing the registered EpisodeWriter format.

Protocol is the frozen one: uniform reference reset, original reset memory, policy noise sigma 0.1,
actual GPU endpoint contacts, whole-episode family splits. Only execution is batched.
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

R = Path(os.environ["SUPERDEX_ROOT"])
sys.path[:0] = [str(R / "large_env_scripts_20261101"), str(R / "collection_v4_r2_runtime_20261101")]

import numpy as np
import torch
import warp as wp
import mujoco_warp as mjw

import a1_policy
from a1_policy import CollectorPolicy, policy_inputs
from a1_state import encode
from a1_batched_env import BatchedTaskEnv, shared_wp_stream
from train_large_ppo import DocumentPolicy, Pool
from a1_episode_data import EpisodeWriter, pack_state
from a1_episode_contract import is_complete_episode


# The registered writer syncs 16 files per episode, which dominates at thousands of episodes per second of physics.
# A periodic filesystem sync keeps the same on-disk format; its recovery logic still trims uncommitted tails.
import a1_episode_data as _episode_data


class _NoPerEpisodeFsync:
    def __getattr__(self, name):
        return getattr(os, name)

    @staticmethod
    def fsync(fd):
        return None


_episode_data.os = _NoPerEpisodeFsync()


class BatchContacts:
    """World-resolved version of a1_contacts.ContactDiagnostics."""

    def __init__(self, env):
        self.e = env
        self.cap = len(env.wd.contact.dist)
        device = env.device
        self.ids = wp.array(np.arange(self.cap, dtype=np.int32), device=device)
        self.force = wp.zeros(self.cap, dtype=wp.spatial_vector, device=device)
        m = env.m
        self.types = torch.tensor(m.geom_contype, device=device)
        self.bodies = torch.tensor(m.geom_bodyid, device=device, dtype=torch.long)
        self.roots = torch.tensor(m.body_rootid, device=device, dtype=torch.long)
        hand = []
        for g in range(m.ngeom):
            name = m.body(int(m.geom_bodyid[g])).name or ""
            hand.append(1 if name.startswith("right_") else 2 if name.startswith("left_") else 0)
        self.hands = torch.tensor(hand, device=device)

    @torch.no_grad()
    def step(self):
        """Returns per-world summaries [n,10] and (world index, details [k,16]) for valid contacts."""
        e = self.e
        c = e.wd.contact
        mjw.contact_force(e.wm, e.wd, self.ids, False, self.force)
        n_total = int(wp.to_torch(e.wd.nacon).item() if wp.to_torch(e.wd.nacon).numel() == 1 else wp.to_torch(e.wd.nacon).max().item())
        assert n_total <= self.cap, "contact capacity overflow"
        pair = wp.to_torch(c.geom)[:n_total].long().clamp(0, e.m.ngeom - 1)
        world = wp.to_torch(c.worldid)[:n_total].long()
        types = self.types[pair]
        hand = (types == 1).any(-1) & (types == 2).any(-1)
        support = (types == 4).any(-1) & (types == 2).any(-1)
        force = wp.to_torch(self.force)[:n_total]
        dist = wp.to_torch(c.dist)[:n_total]
        active = (force[:, 0] > .02) & (dist < .002)
        hand = hand & active
        support = support & active
        pos = wp.to_torch(c.pos)[:n_total]
        bid = self.bodies[pair]
        vel = wp.to_torch(e.wd.cvel)[world[:, None], bid]
        com = wp.to_torch(e.wd.subtree_com)[world[:, None], self.roots[bid]]
        pv = vel[..., 3:] + torch.linalg.cross(vel[..., :3], pos[:, None, :] - com)
        relative = pv[:, 1] - pv[:, 0]
        normal = wp.to_torch(c.frame)[:n_total, 0, :]
        tangent = relative - (relative * normal).sum(-1, keepdim=True) * normal
        speed = torch.linalg.vector_norm(tangent, dim=-1)
        side = self.hands[pair].max(-1).values
        details = torch.cat([pair.float(), pos, force, tangent, dist[:, None], active.float()[:, None]], -1)
        n = e.n
        summary = torch.zeros(n, 10, device=e.device)
        one = torch.ones_like(world, dtype=summary.dtype)
        summary[:, 0].index_add_(0, world, (hand & (side == 1)).to(summary.dtype))
        summary[:, 1].index_add_(0, world, (hand & (side == 2)).to(summary.dtype))
        summary[:, 2].index_add_(0, world, support.to(summary.dtype))
        summary[:, 3].index_add_(0, world, torch.where(hand, force[:, 0], 0.))
        summary[:, 4].index_add_(0, world, torch.where(support, force[:, 0], 0.))
        summary[:, 5].scatter_reduce_(0, world, torch.where(hand, speed, 0.), "amax", include_self=True)
        summary[:, 6].index_add_(0, world, (hand & (speed > .01)).to(summary.dtype))
        summary[:, 7].scatter_reduce_(0, world, (-dist).clamp_min(0), "amax", include_self=True)
        summary[:, 8].index_add_(0, world, one)
        return summary, world, details


class TaskCollector:
    def __init__(self, env, table, task_id, nworld, policy_sha, checkpoint_rel, quality, output, quota, rng_seed, buffer=None):
        self.env = env
        self.buffer = buffer
        self.table = table
        self.contacts = BatchContacts(self.env)
        self.rng = np.random.default_rng(rng_seed)
        self.quality = quality
        self.quota = quota
        source = json.loads((R / "data/a1_processed/tasks" / task_id / "source_selection.json").read_text())
        if source["source"] == "hot3d":
            definitions = json.loads((R / "data/raw/hot3d/clip_definitions.json").read_text())
            family = definitions[str(int(source["clip"].split("-")[1]))]["sequence_id"]
        else:
            family = source["sequence"]
        self.writer = EpisodeWriter(output, self.env.task, quality, dict(path=checkpoint_rel, sha256=policy_sha), family)
        self.total = sum(e["controls"] for e in self.writer.entries if is_complete_episode(e))
        self.open = [None] * nworld
        self.failed_nonfinite = 0
        self.reset(self.env.all_ids)
        self.first_contacts()
        self.env.shared.flush_resets()

    def reset(self, ids):
        e = self.env
        k = len(ids)
        ctx = torch.as_tensor(self.rng.integers(0, len(self.table), size=k), device="cuda")
        if self.buffer is not None:
            # Same reset distribution the policy was trained on: frozen buffer and phase allocation.
            phase, override = self.buffer.sample(ids)
            e.reset_worlds(ids, phase, ctx, override)
        else:
            phase = torch.as_tensor(self.rng.integers(0, e.task.length - 1, size=k), device="cuda")
            e.reset_worlds(ids, phase, ctx)
        self.pending_reset = ids

    @torch.no_grad()
    def first_contacts(self):
        """Forward so that reset worlds have endpoint contacts for their initial record, as A1Env.reset does."""
        e = self.env
        ids = self.pending_reset
        mjw.forward(e.wm, e.wd)
        summary, world, details = self.contacts.step()
        state = pack_state(e.state())
        generalized = torch.cat([e.qpos, e.qvel], -1)
        host = {k: v[ids].cpu().numpy() for k, v in dict(state=state, generalized=generalized, contact=summary, phase=e.phase, context=e.context, history=e.history).items()}
        world_np = world.cpu().numpy()
        details_np = details.cpu().numpy()
        for row, w in enumerate(ids.cpu().tolist()):
            rows = details_np[world_np == w]
            self.open[w] = dict(state=[host["state"][row]], generalized=[host["generalized"][row]], contact=[host["contact"][row]], phase=[int(host["phase"][row])], contact_details=[rows], contact_ranges=[[0, len(rows)]], request=[], action=[], applied=[], reward_terms=[], terminated=[], context=[host["context"][row]], initial_history=[host["history"][row].reshape(156)], start_phase=int(host["phase"][row]), seed=self.table[int(e.context_index[w])])

    @torch.no_grad()
    def after_step(self, stats):
        e = self.env
        summary, world, details = self.contacts.step()
        info = e.info
        finite = info["finite"].cpu().numpy()
        ov = e.overflow()
        assert ov["nefc_max"] < ov["njmax"], f"Constraint capacity reached: {ov}"
        fields = dict(state=pack_state(e.current_state), generalized=torch.cat([e.qpos, e.qvel], -1), request=e.requested, action=e.actions, applied=e.applied, reward_terms=info["terms"], contact=summary)
        host = {k: v.cpu().numpy() for k, v in fields.items()}
        phase = e.phase.cpu().numpy()
        done = e.done.cpu().numpy()
        failure = info["failure"].cpu().numpy()
        reason = info["reason"].cpu().numpy()
        regular = info["regular_success"].cpu().numpy()
        strict = info["strict_success"].cpu().numpy()
        world_np = world.cpu().numpy()
        details_np = details.cpu().numpy()
        order = np.argsort(world_np, kind="stable")
        starts = np.searchsorted(world_np[order], np.arange(e.n + 1))
        ended = []
        for w in range(e.n):
            ep = self.open[w]
            if not finite[w]:
                # A diverged world cannot be stored (the writer requires finite data). Drop only this episode.
                stats["dropped_nonfinite"] = stats.get("dropped_nonfinite", 0) + 1
                ended.append(w)
                continue
            rows = details_np[order[starts[w]:starts[w + 1]]]
            offset = ep["contact_ranges"][-1][0] + ep["contact_ranges"][-1][1]
            ep["contact_ranges"].append([offset, len(rows)])
            ep["contact_details"].append(rows)
            for key in ["state", "generalized", "request", "action", "applied", "reward_terms", "contact"]:
                ep[key].append(host[key][w])
            ep["phase"].append(int(phase[w]))
            ep["terminated"].append(int(done[w]))
            if done[w]:
                ended.append(w)
                if self.total < self.quota:
                    termination = "physics_failure_" + str(int(reason[w])) if failure[w] else "reference_end"
                    arrays = {k: np.asarray(ep[k]) for k in ["state", "generalized", "request", "action", "applied", "reward_terms", "contact", "phase", "terminated", "contact_ranges", "context", "initial_history"]}
                    arrays["contact_details"] = np.concatenate(ep["contact_details"]) if offset + len(rows) else np.zeros((0, 16), dtype=np.float32)
                    entry = self.writer.append(arrays, ep["seed"], ep["start_phase"], termination, metadata=dict(formal=True, reset_mode="value_guided" if self.buffer is not None else "uniform_reference", training_reset_mode="value_guided" if self.buffer is not None else "uniform_reference", collection_reset_memory_mode="stored_state_or_reference_pose" if self.buffer is not None else "reference_pose", method="research_plan_and_algorithm_pdfs", initial_solver_warmstart="zero_at_reset", policy_noise_sigma=.1, full_reference_start=ep["start_phase"] == 0, regular_success=bool(regular[w]), strict_success=bool(strict[w]), bootstrap=False, execution="batched_mjw_world"))
                    self.total += entry["controls"]
                    stats["episodes"] += 1
                    stats["max_contacts"] = max(stats["max_contacts"], int(summary[w, 8]))
        return ended


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--quality", required=True)
    p.add_argument("--rank", type=int, required=True)
    p.add_argument("--world", type=int, default=3)
    p.add_argument("--worlds-per-task", type=int, default=120)
    p.add_argument("--controls", type=int, default=100000)
    p.add_argument("--data-root", default="data/a1_dataset/v1")
    p.add_argument("--max-seconds", type=float, default=14400)
    p.add_argument("--buffers", default="", help="Value-guided reset snapshot from training for this rank.")
    a = p.parse_args()
    torch.set_num_threads(2)
    wp.init()
    wp.set_device("cuda:0")
    torch.cuda.set_stream(torch.cuda.Stream())
    stream = torch.cuda.current_stream()
    wp.set_stream(shared_wp_stream(stream))
    a1_policy.set_time_mode("remaining")
    checkpoint = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    sha = hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()
    policy = DocumentPolicy().cuda()
    policy.load_state_dict(checkpoint["policy"])
    for q in policy.parameters():
        q.requires_grad_(False)
    policy.logstd.fill_(math.log(.1))
    policy.eval()
    manifest = json.loads((R / "configs/a1_probe40_v1.json").read_text())
    ordered = [r["task_id"] for r in manifest["tasks"]]
    sorted_rows = sorted(manifest["tasks"], key=lambda r: (r["stratum"], r["task_id"]))
    tasks = [r["task_id"] for r in sorted_rows][a.rank::a.world]
    # Same DR families across qualities keeps a family in one split.
    tables = [[int(x) for x in np.random.default_rng(1800043000 + ordered.index(task) * 100000).integers(0, 2**31, size=2048)] for task in tasks]
    pool = Pool(tasks, a.worlds_per_task, policy, a.rank, 0, 0, 64, 512, endpoint_forward=True, env_tables=tables, value_guided=bool(a.buffers))
    if a.buffers:
        for b, state in zip(pool.buffers, torch.load(a.buffers, map_location="cpu", weights_only=False)):
            b.load_state_dict(state)
    collectors = []
    for i, task in enumerate(tasks):
        output = R / a.data_root / a.quality / task
        collectors.append(TaskCollector(pool.envs[i], tables[i], task, a.worlds_per_task, sha, str(a.checkpoint.resolve().relative_to(R)), a.quality, output, a.controls, int.from_bytes(hashlib.sha256(f"{a.quality}:{task}".encode()).digest()[:8], "big"), pool.buffers[i] if a.buffers else None))
        torch.cuda.synchronize()
    print(json.dumps(dict(event="built", rank=a.rank, tasks=tasks, mem_mib=torch.cuda.memory_reserved() // 2**20)), flush=True)
    start = time.monotonic()
    tick = 0
    stats = dict(episodes=0, max_contacts=0)
    with torch.no_grad():
        while any(c.total < c.quota for c in collectors) and time.monotonic() - start < a.max_seconds:
            obs, goal, value = pool.inputs()
            action = policy.act(obs, goal, value, pool.mask)[0]
            pool.physics(action)
            torch.cuda.synchronize()
            for c in collectors:
                ended = c.after_step(stats)
                if ended:
                    c.reset(torch.tensor(ended, device="cuda"))
                    c.first_contacts()
            pool.shared.flush_resets()
            tick += 1
            if tick % 50 == 0:
                os.sync()
                print(json.dumps(dict(event="progress", rank=a.rank, tick=tick, seconds=round(time.monotonic() - start), controls=[c.total for c in collectors], stats=stats)), flush=True)
    os.sync()
    summary = dict(status="quota_complete" if all(c.total >= c.quota for c in collectors) else "budget_stop", quality=a.quality, rank=a.rank, seconds=time.monotonic() - start, controls={c.env.task.meta["task_id"]: c.total for c in collectors}, stats=stats, execution="batched_mjw_world", policy_checkpoint_sha256=sha)
    (R / a.data_root / a.quality / f"summary_rank{a.rank}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
