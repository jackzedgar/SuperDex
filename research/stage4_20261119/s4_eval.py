"""Stage 4 common evaluator (plan, 指标 / 评估协议): every method's policy is scored the same way on the same trajectories.
The registered protocol (train_large_ppo.Pool.evaluate: deterministic policy, start at the reference's first frame, each
rollout with its own random xi from the development contexts) with --rollouts per trajectory (plan: 50), plus per-rollout
records: regular / strict success (DexMimic thresholds 30 deg / 3 cm / 8 cm / 6 cm, both hands for bimanual; strict 15 deg /
1.5 cm), the time-averaged errors at the end (E_r, E_t, E_j and E_ft per hand), episode length and failure.
Summary: SR and strict SR (mean over trajectories of per-trajectory SR), CVaR10 (mean SR of the worst 10 % trajectories),
FastFail (rollouts that fail within the first 25 % of the reference), mean errors over successful rollouts.
Tasks are evaluated in fixed chunks of a sorted task list, so the xi draws depend only on the task list (paired across
methods). The plan's nominal-xi rollout: s4_eval_nominal.py. A T-frame observation-history policy (E6) is detected from
its checkpoint and evaluated with T frames (s4_hist.py).

Policies: a PPO-Sim checkpoint (policy_<update>.pt: "policy") or a SuperDex checkpoint (checkpoint_*.pt: "policy" plus the
EMA actor, debiased as in training, which is what SuperDex evaluates).
Usage: s4_eval.py CHECKPOINT TASKS_JSON OUT_JSON [--rollouts 50] [--chunk 40]   (S4_STREAMS=K steps chunks concurrently)
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

R = Path(os.environ["SUPERDEX_ROOT"])
sys.path[:0] = [str(R / "stage012_20261103"), str(R / "large_env_scripts_20261101"), str(R / "collection_v4_r2_runtime_20261101"), str(R / "stage4_20261119")]
sys.path.insert(4, str(R / "scripts"))
import s1_patches  # noqa: E402,F401
if __name__ == "__main__" or "s4_eval_nominal" in sys.modules or sys.argv[0].endswith("s4_eval_nominal.py"):
    import s4_hist  # noqa: E402  (E6: a T-frame policy needs the T-frame observation; T from the checkpoint's decoder width)
    if len(sys.argv) > 1 and sys.argv[1].endswith(".pt"):
        s4_hist.install(s4_hist.checkpoint_frames(sys.argv[1]))
    if len(sys.argv) > 2 and "__e8" in Path(sys.argv[2]).read_text():  # E8: another hand's kinematics for TaskTensors
        import s4_e8  # noqa: E402
        s4_e8.install()

import numpy as np  # noqa: E402
import torch  # noqa: E402
import warp as wp  # noqa: E402

import a1_policy  # noqa: E402
from a1_batched_env import shared_wp_stream  # noqa: E402
from train_large_ppo import Pool, DocumentPolicy  # noqa: E402
import s4_streams  # noqa: E402


def load_policy(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    policy = DocumentPolicy().cuda()
    policy.load_state_dict(ck["policy"])
    kind = "ppo"
    if ck.get("ema_actor") is not None:
        actor = list(policy.encoder.parameters()) + list(policy.decoder.parameters())
        debias = 1 - ck["ema_keep"]
        with torch.no_grad():
            for dst, src in zip(actor, ck["ema_actor"]):
                dst.copy_(src.cuda() / debias)
        kind = "superdex_ema"
    elif "ema_t" in ck:
        kind = "superdex_raw"
    policy.eval()
    return policy, kind, ck.get("iteration", ck.get("update"))


@torch.no_grad()
def evaluate(pool, policy, k_streams):
    rows = {}
    for i, e in enumerate(pool.envs):
        k = e.n
        seeds = torch.arange(k, device="cuda")
        e.reset_worlds(e.all_ids, torch.zeros(k, dtype=torch.long, device="cuda"), e.n_train_contexts + seeds)
        z = lambda dt=torch.bool: torch.zeros(k, dtype=dt, device="cuda")
        rows[i] = dict(done=z(), regular=z(), strict=z(), failed=z(), controls=z(torch.float32), errors=torch.zeros(k, 6, device="cuda"), seeds=seeds)
    pool.shared.flush_resets()
    streams = s4_streams._streams(k_streams) if k_streams > 1 else None
    for _ in range(max(e.task.length for e in pool.envs)):
        obs, goal, _ = pool.inputs()
        action = policy.distribution(obs, goal).mean * pool.mask.repeat_interleave(26, -1)
        running = [i for i in rows if not bool(rows[i]["done"].all())]
        if streams:
            main = torch.cuda.current_stream()
            for s, _ in streams:
                s.wait_stream(main)
            for j, i in enumerate(running):
                e, (s, ws) = pool.envs[i], streams[j % len(streams)]
                with torch.cuda.stream(s):
                    e.actions.copy_(action[pool.slices[i]])
                    e.before_graph.replay()
                    for _ in range(10):
                        wp.capture_launch(e.substep_capture.graph, stream=ws)
                    if e.forward_capture is not None:
                        wp.capture_launch(e.forward_capture.graph, stream=ws)
                    e.after_graph.replay()
            for s, _ in streams:
                main.wait_stream(s)
        else:
            for i in running:
                pool.envs[i].step(action[pool.slices[i]])
        pool.perception_graph.replay()
        for i in running:
            e, r = pool.envs[i], rows[i]
            newly = e.done & ~r["done"]
            r["regular"] |= newly & e.info["regular_success"]
            r["strict"] |= newly & e.info["strict_success"]
            r["failed"] |= newly & e.info["failure"]
            r["controls"] = torch.where(newly, e.count, r["controls"])
            r["errors"] = torch.where(newly[:, None], e.info["mean_errors"], r["errors"])
            r["done"] |= e.done
            ended = e.done.nonzero().flatten()
            if len(ended):
                e.reset_worlds(ended, torch.zeros(len(ended), dtype=torch.long, device="cuda"), e.n_train_contexts + r["seeds"][ended])
        pool.shared.flush_resets()
        if all(bool(rows[i]["done"].all()) for i in rows):
            break
    out = []
    for i, e in enumerate(pool.envs):
        r = {k: v.cpu().numpy() for k, v in rows[i].items()}
        out.append(dict(task=e.task.meta["task_id"], length=int(e.task.length), regular=r["regular"].tolist(), strict=r["strict"].tolist(), failed=r["failed"].tolist(),
                        controls=r["controls"].tolist(), errors=np.round(r["errors"], 5).tolist()))
    return out


def summarize(records):
    sr = np.array([np.mean(t["regular"]) for t in records])
    strict = np.array([np.mean(t["strict"]) for t in records])
    worst = np.sort(sr)[:max(1, int(np.ceil(.1 * len(sr))))]
    fast = np.mean([f and c < .25 * (t["length"] - 1) for t in records for f, c in zip(t["failed"], t["controls"])])
    ok = [np.array(t["errors"])[np.array(t["regular"], bool)] for t in records]
    ok = np.concatenate([x for x in ok if len(x)]) if any(len(x) for x in ok) else np.zeros((0, 6))
    names = ["E_t_m", "E_r_rad", "E_j_right_m", "E_j_left_m", "E_ft_right_m", "E_ft_left_m"]
    # Object tracking SR (E11): the rollout completes the reference with time-averaged object errors <= 3 cm and 30 deg.
    obj = np.array([np.mean([(not f) and e[0] <= .03 and e[1] <= np.pi / 6 for f, e in zip(t["failed"], t["errors"])]) for t in records])
    return dict(trajectories=len(records), rollouts=int(sum(len(t["regular"]) for t in records)), sr=round(100 * sr.mean(), 2), strict_sr=round(100 * strict.mean(), 2),
                object_sr=round(100 * obj.mean(), 2),
                cvar10=round(100 * worst.mean(), 2), fastfail=round(100 * float(fast), 2), errors_successful=dict(zip(names, np.round(ok.mean(0), 5).tolist())) if len(ok) else None)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("tasks")
    p.add_argument("out")
    p.add_argument("--rollouts", type=int, default=50)
    p.add_argument("--chunk", type=int, default=40)
    p.add_argument("--goal-object", action="store_true", help="E11 policies: object-only goal (s4_e11.install_goal_object).")
    p.add_argument("--object-only-task", action="store_true", help="E11: termination on object error only (s4_e11.install_object_task).")
    a = p.parse_args()
    import s4_e11
    if a.goal_object:
        s4_e11.install_goal_object()
    if a.object_only_task:
        s4_e11.install_object_task()
    tasks = json.loads(Path(a.tasks).read_text())
    tasks = sorted(tasks if isinstance(tasks, list) else [r["task_id"] for r in tasks["tasks"]])
    wp.init()
    wp.set_device("cuda:0")
    torch.cuda.set_stream(torch.cuda.Stream())
    wp.set_stream(shared_wp_stream(torch.cuda.current_stream()))
    a1_policy.set_time_mode("remaining")
    policy, kind, step = load_policy(a.checkpoint)
    k = int(os.environ.get("S4_STREAMS", "0"))
    start, records = time.monotonic(), []
    for c in range(0, len(tasks), a.chunk):
        pool = Pool(tasks[c:c + a.chunk], a.rollouts, policy, 0, 256, 1, 128, 512)
        records += evaluate(pool, policy, k)
        del pool
        torch.cuda.empty_cache()
        print(json.dumps(dict(event="chunk", done=len(records), of=len(tasks), seconds=round(time.monotonic() - start))), flush=True)
    summary = dict(checkpoint=str(a.checkpoint), policy=kind, step=step, tasks_file=str(a.tasks), rollouts_per_trajectory=a.rollouts, seconds=round(time.monotonic() - start), **summarize(records))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(dict(summary=summary, records=records)))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
