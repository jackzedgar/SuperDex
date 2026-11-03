"""Four-GPU PPO-Sim collector on BatchedTaskEnv. Loss, network, rewards and hyperparameters are unchanged."""
import argparse
import datetime
import json
import math
import os
import signal
import sys
import time
from pathlib import Path

R = Path(os.environ["SUPERDEX_ROOT"])
sys.path[:0] = [str(R / "large_env_scripts_20261101"), str(R / "collection_v4_r2_runtime_20261101")]

import numpy as np
import torch
import torch.distributed as dist
import warp as wp

import a1_policy
from a1_policy import CollectorPolicy, policy_inputs
from a1_state import encode
from a1_batched_env import BatchedTaskEnv, SharedState, TaskBatch, proprio_noisy, shared_wp_stream
from a1_perception import Z_DIM
from a1_reset_buffer import ValueGuidedReset
from a1_policy_legacy import mlp

QUALITY_BANDS = {"20": (.15, .30), "50": (.40, .60), "80": (.70, .90)}
STOP = False
MICRO_CHUNKS = 4
EVAL_SEED_BASE = 280046  # Document protocol: at least 50 rollouts per trajectory with random xi.


class DocumentPolicy(CollectorPolicy):
    """Critic additionally reads the perception state Z; privileged, never given to the actor."""

    def __init__(self, seed=280043):
        super().__init__(seed)
        self.critic = mlp([a1_policy.VALUE_DIM + Z_DIM, 256, 128, 1], 1.)




def halt(*_):
    global STOP
    STOP = True


def per_world_gae(reward, value, done, bootstrap, gamma=.99, lam=.95):
    advantage = torch.empty_like(reward)
    carry = torch.zeros_like(bootstrap)
    next_value = bootstrap
    for t in reversed(range(reward.shape[0])):
        alive = 1 - done[t].to(reward.dtype)
        delta = reward[t] + gamma * next_value * alive - value[t]
        carry = delta + gamma * lam * alive * carry
        advantage[t] = carry
        next_value = value[t]
    return advantage, advantage + value


class Pool:
    def __init__(self, tasks, nworld, policy, rank, n_contexts, seed, nconmax, njmax, endpoint_forward=False, env_tables=None, value_guided=False):  # noqa: E501
        self.policy = policy
        self.stream = torch.cuda.current_stream()
        self.rng = np.random.default_rng(seed + 1000 * rank)
        self.N = nworld * len(tasks)
        self.shared = SharedState(self.N, len(tasks))
        self.perception = self.shared.perception
        eval_rng = np.random.default_rng(EVAL_SEED_BASE + rank)
        self.envs = []
        for lane, task in enumerate(tasks):
            table = env_tables[lane] if env_tables else [int(x) for x in self.rng.integers(2**31, size=n_contexts)]
            eval_seeds = [] if env_tables else [int(x) for x in eval_rng.integers(2**31, size=nworld)]
            self.envs.append(BatchedTaskEnv(R / "data/a1_processed/tasks" / task, nworld, self.stream, table, eval_seeds, self.shared, lane, nconmax=nconmax, njmax=njmax, endpoint_forward=endpoint_forward))
            torch.cuda.synchronize()
            wp.synchronize()
        self.n_per = nworld
        self.mask = torch.cat([e.mask for e in self.envs])
        self.slices = [slice(i * nworld, (i + 1) * nworld) for i in range(len(self.envs))]
        self.batch = TaskBatch([e.task for e in self.envs], self.shared)
        self.episodes = []
        self.buffers = [ValueGuidedReset(e) for e in self.envs] if value_guided else None
        self._capture()
        for i, e in enumerate(self.envs):
            self.reset(i, e.all_ids)
        self.shared.flush_resets()

    def _build_inputs(self):
        sh = self.shared
        o, g = policy_inputs(self.batch, sh.noisy_sh, sh.ah, sh.phase)
        o = torch.cat([o[:, :486], self.perception.relative(sh.noisy_sh[:, -1])], -1).clamp(-20, 20)
        v = torch.cat([encode(sh.sh[:, -1], self.mask), g, sh.context, sh.last_action, self.perception.z], -1)
        return o, g, v

    def _step_perception(self):
        self.perception.step()
        sh = self.shared
        sh.noisy_sh.copy_(torch.cat([sh.noisy_sh[:, 1:], proprio_noisy(self.perception.cur)[:, None]], 1))

    @torch.no_grad()
    def _capture(self):
        self._step_perception()
        self.perception_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.perception_graph, stream=self.stream, capture_error_mode="thread_local"):
            self._step_perception()
        self.obs, self.goal, self.value_input = [x.clone() for x in self._build_inputs()]
        self.input_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.input_graph, stream=self.stream, capture_error_mode="thread_local"):
            o, g, v = self._build_inputs()
            self.obs.copy_(o)
            self.goal.copy_(g)
            self.value_input.copy_(v)

    def reset(self, i, ids):
        e = self.envs[i]
        k = len(ids)
        ctx = torch.as_tensor(self.rng.integers(0, e.n_train_contexts, size=k), device="cuda")
        if self.buffers is not None:
            phase, override = self.buffers[i].sample(ids)
            e.reset_worlds(ids, phase, ctx, override)
            return
        phase = torch.as_tensor(self.rng.integers(0, e.task.length - 1, size=k), device="cuda")
        e.reset_worlds(ids, phase, ctx)

    def inputs(self):
        self.input_graph.replay()
        return self.obs, self.goal, self.value_input

    def physics(self, action):
        for i, e in enumerate(self.envs):
            e.step(action[self.slices[i]])
        self.perception_graph.replay()
        reward = torch.cat([e.reward for e in self.envs])
        done = torch.cat([e.done for e in self.envs])
        return reward, done

    @torch.no_grad()
    def rollout(self, T):
        obs_l, goal_l, val_l, act_l, logp_l, v_l, r_l, d_l = [], [], [], [], [], [], [], []
        for _ in range(T):
            obs, goal, value_input = self.inputs()
            # A diverged world ends this tick; its last inputs must not poison the shared gradient.
            obs, goal, value_input = torch.nan_to_num(obs, 0., 20., -20.), torch.nan_to_num(goal, 0., 20., -20.), torch.nan_to_num(value_input, 0., 20., -20.)
            action, logp, v = self.policy.act(obs, goal, value_input, self.mask)
            if self.buffers is not None:
                for i, b in enumerate(self.buffers):
                    b.record(v[self.slices[i]])
            obs_l.append(obs.clone()); goal_l.append(goal.clone()); val_l.append(value_input.clone()); act_l.append(action); logp_l.append(logp); v_l.append(v)
            reward, done = self.physics(action)
            r_l.append(torch.nan_to_num(reward, 0., 0., 0.)); d_l.append(done)
            for i, e in enumerate(self.envs):
                ended = e.done.nonzero().flatten()
                if len(ended):
                    self.episodes.append([i, int(ended.numel()), int(e.info["regular_success"][ended].sum()), int(e.info["strict_success"][ended].sum()), int((e.episode_start[ended] == 0).sum()), float(e.count[ended].sum()), int(e.info["failure"][ended].sum()), int((~e.info["finite"][ended]).sum())])
                    if self.buffers is not None:
                        self.buffers[i].finalize(ended)
                    self.reset(i, ended)
            self.shared.flush_resets()
        if self.buffers is not None:
            for b in self.buffers:
                b.update_phase()
        obs, goal, value_input = self.inputs()
        bootstrap = self.policy.value(torch.nan_to_num(value_input, 0., 20., -20.))
        reward = torch.stack(r_l); value = torch.stack(v_l); done = torch.stack(d_l)
        adv, ret = per_world_gae(reward, value, done, bootstrap)
        mask = self.mask.expand(T, -1, -1).flatten(0, 1)
        return dict(obs=torch.cat(obs_l), goal=torch.cat(goal_l), value_input=torch.cat(val_l), action=torch.cat(act_l), old_logprob=torch.cat(logp_l), old_value=value.flatten(), advantage=adv.flatten(), **{"return": ret.flatten()}, mask=mask, reward_mean=reward.mean())

    @torch.no_grad()
    def evaluate(self, policy):
        """Document protocol: deterministic policy from the first frame; one rollout per world with its own random xi."""
        policy.eval()
        records = []
        rows = {}
        for i, e in enumerate(self.envs):
            k = e.n
            seeds = torch.arange(k, device="cuda")
            e.reset_worlds(e.all_ids, torch.zeros(k, dtype=torch.long, device="cuda"), e.n_train_contexts + seeds)
            rows[i] = dict(done=torch.zeros(k, dtype=torch.bool, device="cuda"), regular=torch.zeros(k, dtype=torch.bool, device="cuda"), strict=torch.zeros(k, dtype=torch.bool, device="cuda"), controls=torch.zeros(k, device="cuda"), seeds=seeds)
        self.shared.flush_resets()
        max_len = max(e.task.length for e in self.envs)
        for _ in range(max_len):
            obs, goal, _value = self.inputs()
            action = policy.distribution(obs, goal).mean * self.mask.repeat_interleave(26, -1)
            # Trajectories differ by more than ten times in length; finished tasks stop consuming physics.
            running = [i for i in rows if not bool(rows[i]["done"].all())]
            for i in running:
                self.envs[i].step(action[self.slices[i]])
            self.perception_graph.replay()
            for i in running:
                e = self.envs[i]
                r = rows[i]
                newly = e.done & ~r["done"]
                r["regular"] |= newly & e.info["regular_success"]
                r["strict"] |= newly & e.info["strict_success"]
                r["controls"] = torch.where(newly, e.count, r["controls"])
                r["done"] |= e.done
                ended = e.done.nonzero().flatten()
                if len(ended):
                    # Keep stepping stable; these worlds are no longer counted.
                    e.reset_worlds(ended, torch.zeros(len(ended), dtype=torch.long, device="cuda"), e.n_train_contexts + r["seeds"][ended])
            self.shared.flush_resets()
            if all(bool(rows[i]["done"].all()) for i in rows):
                break
        for i, e in enumerate(self.envs):
            r = rows[i]
            records.append(dict(task=e.task.meta["task_id"], length=e.task.length, n=e.n, regular=float(r["regular"].float().mean()), strict=float(r["strict"].float().mean()), controls=float(r["controls"].mean())))
            self.reset(i, e.all_ids)
        self.shared.flush_resets()
        policy.train()
        return records


def ppo_update(policy, opt, data, generator, lr, world):
    for group in opt.param_groups:
        group["lr"] = lr
    adv = data["advantage"]
    adv = (adv - adv.mean()) / adv.std().clamp_min(1e-6)
    n = len(adv)
    rows = []
    params = [p for p in policy.parameters()]
    for epoch in range(5):
        order = torch.randperm(n, generator=generator, device=adv.device)
        for minibatch in order.chunk(4):
            # Same minibatch gradient as one pass, evaluated in pieces so its activations fit in 11 GB.
            opt.zero_grad(set_to_none=True)
            row = np.zeros(6)
            for ids in minibatch.chunk(MICRO_CHUNKS):
                weight = len(ids) / len(minibatch)
                centered = adv[ids]
                d = policy.distribution(data["obs"][ids], data["goal"][ids])
                active = data["mask"][ids].repeat_interleave(26, -1)
                logp = (d.log_prob(data["action"][ids]) * active).sum(-1)
                logratio = logp - data["old_logprob"][ids]
                ratio = logratio.exp()
                loss_actor = -torch.minimum(ratio * centered, ratio.clamp(.8, 1.2) * centered).mean()
                value = policy.value(data["value_input"][ids])
                clipped = data["old_value"][ids] + (value - data["old_value"][ids]).clamp(-.2, .2)
                loss_value = .5 * torch.maximum((value - data["return"][ids]).square(), (clipped - data["return"][ids]).square()).mean()
                entropy = (d.entropy() * active).sum(-1).mean()
                loss = loss_actor + .5 * loss_value - .001 * entropy
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite PPO loss")
                (loss * weight).backward()
                row += weight * np.array([float(loss_actor), float(loss_value), float(entropy), 0., float(((ratio - 1) - logratio).mean()), float((abs(ratio - 1) > .2).float().mean())])
            if world > 1:
                flat = torch.cat([p.grad.flatten() for p in params])
                dist.all_reduce(flat)
                flat /= world
                offset = 0
                for p in params:
                    p.grad.copy_(flat[offset:offset + p.numel()].view_as(p))
                    offset += p.numel()
            norm = torch.nn.utils.clip_grad_norm_(params, 1.)
            assert torch.isfinite(norm)
            torch.nn.utils.clip_grad_value_(params, .1)
            opt.step()
            row[3] = float(norm)
            rows.append(row)
    return dict(zip(["actor_loss", "value_loss", "entropy", "preclip_gradient_norm", "approx_kl", "clip_fraction"], np.array(rows).mean(0).tolist()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--rank", type=int, required=True)
    p.add_argument("--world", type=int, default=4)
    p.add_argument("--port", type=int, default=29517)
    p.add_argument("--worlds-per-task", type=int, default=200)
    p.add_argument("--horizon", type=int, default=32)
    p.add_argument("--contexts", type=int, default=2048)
    p.add_argument("--updates", type=int, default=6000, help="LR schedule budget; cosine to .03 by 80 percent")
    p.add_argument("--max-seconds", type=float, default=172800)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--seed", type=int, default=280043)
    p.add_argument("--nconmax", type=int, default=128)
    p.add_argument("--njmax", type=int, default=512)
    p.add_argument("--max-updates", type=int, default=0)
    p.add_argument("--resume", default="")
    p.add_argument("--reset", choices=["uniform", "value_guided"], default="uniform")
    p.add_argument("--init-policy", default="", help="New lineage: load policy weights and Adam moments, count updates from zero.")
    a = p.parse_args()
    signal.signal(signal.SIGTERM, halt)
    signal.signal(signal.SIGINT, halt)
    torch.set_num_threads(2)
    out = R / "runs/large_env_20261101" / a.run
    out.mkdir(parents=True, exist_ok=True)
    if a.world > 1:
        dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{a.port}", rank=a.rank, world_size=a.world, timeout=datetime.timedelta(hours=2))
    wp.init()
    wp.set_device("cuda:0")
    torch.cuda.set_stream(torch.cuda.Stream())  # CUDA graphs must be captured on a non-default stream.
    wp.set_stream(shared_wp_stream(torch.cuda.current_stream()))
    a1_policy.set_time_mode("remaining")
    manifest = json.loads((R / "configs/a1_probe40_v1.json").read_text())
    rows = sorted(manifest["tasks"], key=lambda r: (r["stratum"], r["task_id"]))
    tasks = [r["task_id"] for r in rows][a.rank::a.world]

    policy = DocumentPolicy(a.seed).cuda()
    opt = torch.optim.Adam(policy.parameters(), lr=2e-4, betas=(.9, .95))
    update, controls, bands = 0, 0, {}
    if a.init_policy and not a.resume:
        ck = torch.load(a.init_policy, map_location="cpu", weights_only=False)
        policy.load_state_dict(ck["policy"])
        opt.load_state_dict(ck["optimizer"])
        controls = ck["controls"]
    if a.resume:
        ck = torch.load(a.resume, map_location="cpu", weights_only=False)
        policy.load_state_dict(ck["policy"])
        opt.load_state_dict(ck["optimizer"])
        update, controls, bands = ck["update"], ck["controls"], ck["bands"]
    if a.world > 1:
        for q in policy.parameters():
            dist.broadcast(q.data, 0)
    t0 = time.monotonic()
    pool = Pool(tasks, a.worlds_per_task, policy, a.rank, a.contexts, a.seed + update, a.nconmax, a.njmax, value_guided=a.reset == "value_guided")
    buffer_file = out / f"buffers_rank{a.rank}.pt"
    if pool.buffers is not None and a.resume and buffer_file.exists():
        for b, state in zip(pool.buffers, torch.load(buffer_file, map_location="cpu", weights_only=False)):
            b.load_state_dict(state)
    gen = torch.Generator(device="cuda").manual_seed(a.seed + 7 + 100 * a.rank + update)
    build = time.monotonic() - t0
    log = (out / f"rank{a.rank}.jsonl").open("a")

    def record(row):
        row = dict(time=time.time(), **row)
        log.write(json.dumps(row) + "\n")
        log.flush()
        if a.rank == 0:
            print(json.dumps(row), flush=True)

    record(dict(event="start", tasks=tasks, build_seconds=build, worlds=pool.N, torch_reserved_mib=torch.cuda.memory_reserved() // 2**20, world=a.world, args=vars(a)))

    def checkpoint(path):
        tmp = path.with_suffix(".tmp")
        torch.save(dict(policy={k: v.detach().cpu() for k, v in policy.state_dict().items()}, optimizer=opt.state_dict(), update=update, controls=controls, bands=bands, configuration=vars(a), formal=False, method="research_plan_and_algorithm_pdfs", interface=a1_policy.INTERFACE_VERSION, tasks=[r["task_id"] for r in rows]), tmp)
        tmp.replace(path)

    start = time.monotonic()
    while True:
        stop_now = torch.tensor([float(STOP or time.monotonic() - start > a.max_seconds or (a.max_updates and update >= a.max_updates))], device="cuda")
        if a.world > 1:
            dist.all_reduce(stop_now)
        if float(stop_now) > 0:
            break
        # Evaluate first at the baseline, then on schedule.
        if update % a.eval_every == 0:
            te = time.monotonic()
            ev = pool.evaluate(policy)
            total = torch.tensor([sum(x["regular"] for x in ev), sum(x["strict"] for x in ev), float(len(ev))], device="cuda")
            if a.world > 1:
                dist.all_reduce(total)
            regular, strict = float(total[0] / total[2]), float(total[1] / total[2])
            (out / f"eval_{update:06d}_rank{a.rank}.json").write_text(json.dumps(ev))
            record(dict(event="evaluation", update=update, controls=controls, regular=regular, strict=strict, seconds=time.monotonic() - te, overflow=[e.overflow() for e in pool.envs][:2]))
            if a.rank == 0:
                checkpoint(out / f"policy_{update:06d}.pt")
            if pool.buffers is not None:
                tmp = buffer_file.with_suffix(".tmp")
                torch.save([b.state_dict() for b in pool.buffers], tmp)
                tmp.replace(buffer_file)
                (out / f"buffers_stats_{update:06d}_rank{a.rank}.json").write_text(json.dumps({e.task.meta["task_id"]: b.stats() for e, b in zip(pool.envs, pool.buffers)}))
                for name, (lo, hi) in QUALITY_BANDS.items():
                    if name not in bands and lo <= regular <= hi:
                        bands[name] = dict(update=update, controls=controls, regular=regular, strict=strict, checkpoint=f"policy_{update:06d}.pt")
                        (out / "bands.json").write_text(json.dumps(bands, indent=1))
        tick = time.monotonic()
        data = pool.rollout(a.horizon)
        torch.cuda.synchronize()
        rollout_s = time.monotonic() - tick
        fraction = min(1, update / (a.updates * .8))
        lr = 2e-4 * (.03 + .97 * .5 * (1 + math.cos(math.pi * fraction)))
        tick = time.monotonic()
        diag = ppo_update(policy, opt, data, gen, lr, a.world)
        ppo_s = time.monotonic() - tick
        update += 1
        controls += a.horizon * pool.N * a.world
        episodes, pool.episodes = pool.episodes, []
        ep = np.array(episodes, dtype=np.float64) if episodes else np.zeros((0, 8))
        record(dict(event="update", update=update, controls=controls, lr=lr, rollout_seconds=rollout_s, ppo_seconds=ppo_s, env_controls_per_second_rank=a.horizon * pool.N / rollout_s, reward=float(data["reward_mean"]), episodes=float(ep[:, 1].sum()), mean_episode_controls=float(ep[:, 5].sum() / max(ep[:, 1].sum(), 1)), full_starts=float(ep[:, 4].sum()), regular=float(ep[:, 2].sum()), strict=float(ep[:, 3].sum()), failures=float(ep[:, 6].sum()), nonfinite=float(ep[:, 7].sum()), peak_mib=torch.cuda.max_memory_allocated() // 2**20, **diag))
        del data
        if a.rank == 0 and update % 25 == 0:
            checkpoint(out / "checkpoint_latest.pt")
    if a.rank == 0:
        checkpoint(out / "checkpoint_final.pt")
    record(dict(event="end", update=update, controls=controls, seconds=time.monotonic() - start))
    if a.world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
