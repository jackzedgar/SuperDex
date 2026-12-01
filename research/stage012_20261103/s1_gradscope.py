"""Stage 1 DexGradScope: world-model action gradients vs. simulator zero-order reference, no policy, no critic.

Plan (execution order, stage 1): actions are the reference base actions (zero residual); returns are H-step
returns without bootstrap; H in {8, 16, 32}; the stage-1 criterion is read at H = 16.
Algorithm page settings: perturb the first 8 actions, antithetic pairs, sigma 0.05, N = 512 pairs, common random
numbers; split halves give r and cos* = cos / sqrt(2r / (1 + r)); r < 0.1 is excluded and counted; 32 unperturbed
repeats measure the simulator floor. Start states: development split, phase from logged contacts over 8 controls.
One 32-step simulation gives all three horizons (partial sums of the same rollout).

Usage: s1_gradscope.py MANIFEST OUT_JSON MODEL_CHECKPOINT [MODEL_CHECKPOINT ...]   (env GS_STATES, default 128)
       env GS_SHARD=k/n runs only shard k of n (tasks balanced by state count) and writes raw rows to OUT_JSON;
       s1_gradscope.py --merge OUT_JSON PART_JSON [PART_JSON ...] combines the shards into the full summary.
"""
import json
import math
import os
import sys
from pathlib import Path

import s1_patches  # noqa: F401

R = Path(os.environ["SUPERDEX_ROOT"])

import mujoco
import numpy as np
import torch
import warp as wp

from a1_state import euler_quaternion, local_vec
from world_model_mini import qmatrix, qmul, qconj
from a1_batched_env import BatchedTaskEnv, SharedState, shared_wp_stream, near_euler, DR_FIELDS, DERIVED_FIELDS
from a1_task_runtime import reward_metrics
from a1_window_pool import WindowPool, load_model_state
from a1_world_model import A1WorldModel
from a1_contact_phase_reporting import phases

HS, HMAX, PERTURBED, SIGMA, PAIRS, REPEATS, GAMMA = (8, 16, 32), 32, 8, .05, 512, 32, .99
STATES_PER_PHASE = int(os.environ.get("GS_STATES", "128"))
PHASES = ["free", "onset", "sustained", "break_contact", "slip"]
E_BAR = torch.tensor([.06, .8, .1])
dev = "cuda:0"


def set_context(env, context):
    """Rebuild the physical fields for one logged episode context, as draw_context sets them (dexgradscope.py)."""
    m = env.m
    nominal = {k: np.array(getattr(m, k)) for k in DR_FIELDS}
    ob = env.object_body
    m.geom_friction[env.hand_geom, 0] = context[137]
    m.geom_friction[env.floor_geom, 0] = context[138]
    m.body_mass[ob] = context[136]
    m.body_ipos[ob] = context[139:142]
    m.body_inertia[ob] = context[142:145]
    for k, side in enumerate(env.task.sides):
        h = ["right", "left"].index(side)
        sl = slice(k * 26 + 6, k * 26 + 26)
        scale = context[h * 68 + 20:h * 68 + 40] / nominal["actuator_gainprm"][sl, 0]
        m.actuator_gainprm[sl, 0] = context[h * 68 + 20:h * 68 + 40]
        m.actuator_biasprm[sl, 1] = nominal["actuator_biasprm"][sl, 1] * scale
        m.actuator_biasprm[sl, 2] = -context[h * 68 + 40:h * 68 + 60]
    mujoco.mj_setConst(m, mujoco.MjData(m))
    for name in DR_FIELDS + DERIVED_FIELDS:
        env.fields[name][:] = torch.as_tensor(np.array(getattr(m, name), dtype=np.float32), device=dev)
    env.context[:] = torch.as_tensor(context, device=dev)
    for k, v in nominal.items():
        getattr(m, k)[:] = v
    mujoco.mj_setConst(m, mujoco.MjData(m))


def local_with_reference(env, u, reference_qpos):
    out = []
    t = env.task
    for k, side in enumerate(t.sides):
        h = ["right", "left"].index(side)
        a = u[:, h]
        pos = local_vec(a[:, :3] - t.base_p[k], qmatrix(t.base_q[k]))
        rot = qmatrix(qmul(qconj(t.base_q[k]).expand(len(a), 4), euler_quaternion(a[:, 3:6])))
        euler = near_euler(rot, reference_qpos[:, k * 26 + 3:k * 26 + 6])
        out.append(torch.cat([pos, euler, a[:, 6:]], -1))
    return torch.cat(out, -1)


def commands_from_actions(env, a, phase, reference_qpos):
    t = env.task
    n = a.shape[0]
    raw = env.base_command[phase].reshape(n, 2, 26) + a.clamp(-1, 1).reshape(n, 2, 26) * t.mask.repeat_interleave(26, -1).reshape(1, 2, 26) * t.scale
    return env._world(local_with_reference(env, raw, reference_qpos).clamp(env.lo, env.hi)).flatten(1)


def wm_returns(model, env, start, actions, phase0, object_id, reference_qpos):
    """Partial discounted returns J_8, J_16, J_32 through the frozen model, analytic soft survival, no bootstrap."""
    t = env.task
    s, J, c = start, torch.zeros(1, device=dev), torch.ones(1, device=dev)
    last = torch.zeros(1, 52, device=dev)
    out = {}
    for h in range(HMAX):
        ph = min(phase0 + h, t.length - 1)
        a = actions[:, h]
        if ph < t.length - 1:
            u = commands_from_actions(env, a, torch.tensor([ph], device=dev), reference_qpos)
            s = model(s, u, t.mask, env.context[:1], object_id)
            nxt = ph + 1
            act = a.clamp(-1, 1) * t.mask.repeat_interleave(26, -1)
            r, info = reward_metrics(s, t.ref[[nxt]], act, last, t.mask, t.geom, t.ids, t.ref_keypoints[[nxt]], t.ref_sdf[[nxt]], t.hand_length, t.lower, t.upper)
            J = J + GAMMA**h * c * r
            e = torch.stack([info["pos_error"], info["rot_error"], info["wrist_error"]], -1)
            c = c * torch.prod(1 - torch.sigmoid((e - E_BAR.to(dev)) / (.04 * E_BAR.to(dev))), -1)
            last = act
        if h + 1 in HS:
            out[h + 1] = J
    return out


@torch.no_grad()
def sim_returns(env, row, actions, start):
    """Partial returns for every world with its own open-loop actions [n, HMAX, 52]; hard survival."""
    n = env.n
    g = torch.as_tensor(row["generalized"], device=dev)
    env.reset_worlds(env.all_ids, torch.full((n,), row["phase"], device=dev), torch.zeros(n, dtype=torch.long, device=dev))
    env.shared.pending = []
    set_context(env, row["context"])
    env.qpos[:] = g[:env.qpos.shape[1]]
    env.qvel[:] = g[env.qpos.shape[1]:]
    prev = torch.as_tensor(row["applied_prev"], device=dev)[None].expand(n, -1)
    env.ctrl[:] = local_with_reference(env, prev.reshape(n, 2, 26), env.qpos).clamp(env.lo, env.hi)
    hs = start[0, :274].reshape(2, 137)
    env.history[:] = hs[:, 53:131].reshape(2, 3, 26)
    env.servo[:] = hs[:, 131:137]
    s0 = env.state()
    J = torch.zeros(n, device=dev)
    alive = torch.ones(n, dtype=torch.bool, device=dev)
    out = {}
    for h in range(HMAX):
        _, r, done, _ = env.step(actions[:, h])
        J += torch.where(alive, GAMMA**h * r, torch.zeros_like(r))
        alive &= ~done
        if h + 1 in HS:
            out[h + 1] = J.clone()
    return out, s0


def main():
    manifest, out_path, model_paths = sys.argv[1], Path(sys.argv[2]), sys.argv[3:]
    wp.init()
    wp.set_device("cuda:0")
    torch.cuda.set_stream(torch.cuda.Stream())
    stream = torch.cuda.current_stream()
    wp.set_stream(shared_wp_stream(stream))
    torch.set_num_threads(4)
    pool = WindowPool(manifest, "development", PERTURBED)
    geometry = None
    models = []
    for path in model_paths:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        kind = ck["model_configuration"]["kind"]
        if kind == "W1" and geometry is None:
            geometry = pool.geometry()
        model = A1WorldModel(kind, geometry if kind == "W1" else None, ck["seed"]).to(dev)
        load_model_state(model, ck["model"])
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        models.append((Path(path).parent.name, model))

    rng = np.random.default_rng(301047)
    candidates = pool.sample_ids(60000, rng)
    candidates = candidates[candidates[:, 2] >= 1]  # the previous applied control must exist
    labels = phases(pool.contacts(candidates, PERTURBED))
    chosen = []
    for name in PHASES:
        idx = np.flatnonzero(labels[name])
        rng.shuffle(idx)
        chosen += [(name, candidates[i]) for i in idx[:STATES_PER_PHASE]]
    print("states", {n: sum(1 for c in chosen if c[0] == n) for n in PHASES}, flush=True)

    def logged(identity):
        sid, eid, t = map(int, identity)
        shard = pool.shards[sid]
        o = shard.episodes[eid]["offsets"]
        row = lambda col, k: np.asarray(shard.arrays[col][o[col] + k], dtype=np.float32)
        return dict(generalized=row("generalized", t), applied_prev=row("applied", t - 1), phase=int(np.asarray(shard.arrays["phase"][o["phase"] + t]).reshape(-1)[0]), context=row("context", 0).reshape(-1), request=row("request", t))

    results = {name: [] for name, _ in models}
    excluded = {name: 0 for name, _ in models}
    floor = []
    by_task = {}
    for name, identity in chosen:
        by_task.setdefault(pool.shards[int(identity[0])].meta["task_id"], []).append((name, identity))
    shard = os.environ.get("GS_SHARD")
    if shard:
        k, nshard = map(int, shard.split("/"))
        load, owner = [0] * nshard, {}
        for task, items in sorted(by_task.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            j = min(range(nshard), key=lambda i: (load[i], i))
            owner[task] = j
            load[j] += len(items)
        by_task = {t: v for t, v in by_task.items() if owner[t] == k}
        print("shard", shard, {t: len(v) for t, v in sorted(by_task.items())}, flush=True)
    base = torch.zeros(HMAX, 52, device=dev)  # reference base action: zero residual
    for task, items in sorted(by_task.items()):
        n = 2 * PAIRS + REPEATS
        shared = SharedState(n, 1)
        env = BatchedTaskEnv(R / "data/a1_processed/tasks" / task, n, stream, [1], [], shared, 0, nconmax=96, njmax=512)
        active = env.task.mask.repeat_interleave(26, -1)[0] > 0
        for phase_name, identity in items:
            row = logged(identity)
            gen = torch.Generator(device=dev).manual_seed(int(identity[1]) * 1000 + int(identity[2]))
            delta = torch.zeros(PAIRS, HMAX, 52, device=dev)
            delta[:, :PERTURBED] = SIGMA * torch.randn(PAIRS, PERTURBED, 52, device=dev, generator=gen)
            delta *= active
            acts = torch.cat([base + delta, base - delta, base.expand(REPEATS, -1, -1)])
            b = pool.batch(np.array([list(map(int, identity))]))
            start = b["start"].to(dev)
            object_id = b["object_id"].to(dev)
            ref_q = torch.as_tensor(row["generalized"], device=dev)[None]
            Js, s0 = sim_returns(env, row, acts, start)
            start_error = float((s0[0, 274:281] - start[0, 274:281]).abs().max())
            rec = {}
            for H in HS:
                J = Js[H]
                diff = (J[:PAIRS] - J[PAIRS:2 * PAIRS])[:, None, None] * delta
                ref = (diff.sum(0) / (2 * PAIRS * SIGMA**2))[:PERTURBED][:, active].flatten()
                half = PAIRS // 2
                g1 = (diff[:half].sum(0) / (2 * half * SIGMA**2))[:PERTURBED][:, active].flatten()
                g2 = (diff[half:].sum(0) / (2 * half * SIGMA**2))[:PERTURBED][:, active].flatten()
                rec[H] = dict(ref=ref, r=float(torch.nn.functional.cosine_similarity(g1, g2, 0)), floor=float(J[2 * PAIRS:].std()), sim_J=float(J[2 * PAIRS:].mean()))
            floor.append(rec[16]["floor"])
            for mname, model in models:
                a = base[None].clone().requires_grad_(True)
                Jm = wm_returns(model, env, start, a, row["phase"], object_id, ref_q)
                for H in HS:
                    grad, = torch.autograd.grad(Jm[H].sum(), a, retain_graph=H != HS[-1])
                    gv = grad[0, :PERTURBED][:, active].flatten()
                    x = rec[H]
                    if x["r"] < .1:
                        excluded[mname] += 1
                        continue
                    cos = float(torch.nn.functional.cosine_similarity(gv, x["ref"], 0))
                    results[mname].append(dict(H=H, phase=phase_name, task=task, cos=cos, r=x["r"], cos_star=cos / math.sqrt(2 * x["r"] / (1 + x["r"])), sim_J=x["sim_J"], wm_J=float(Jm[H]), grad_norm=float(gv.norm()), ref_norm=float(x["ref"].norm()), start_object_error=start_error))
        print("task done", task, len(items), flush=True)
        del env, shared
        torch.cuda.empty_cache()

    if shard:
        out_path.write_text(json.dumps(dict(shard=shard, rows=results, excluded=excluded, floor=floor)))
        return
    write_summary(out_path, results, excluded, floor)


def write_summary(out_path, results, excluded, floor):
    summary = {}
    for mname, rows in results.items():
        s = {}
        for H in HS:
            for ph in PHASES + ["switch", "all"]:
                keep = [x for x in rows if x["H"] == H and (ph == "all" or x["phase"] == ph or (ph == "switch" and x["phase"] in ("onset", "break_contact")))]
                v = np.array([x["cos_star"] for x in keep])
                raw = np.array([x["cos"] for x in keep])
                s[f"H{H}/{ph}"] = dict(n=int(len(v)), cos_star_median=float(np.median(v)) if len(v) else None, q25=float(np.quantile(v, .25)) if len(v) else None, q75=float(np.quantile(v, .75)) if len(v) else None, raw_cos_median=float(np.median(raw)) if len(raw) else None)
        summary[mname] = dict(phases=s, excluded_r_below_0_1=excluded[mname])
    out = dict(summary=summary, sim_noise_floor_std_median=float(np.median(floor)), settings=dict(H=list(HS), perturbed=PERTURBED, sigma=SIGMA, pairs=PAIRS, repeats=REPEATS, states_per_phase=STATES_PER_PHASE, actions="reference base (zero residual)", bootstrap="none", split="development", criterion="H16: corrected-cosine median >= 0.5 overall and >= 0.3 at switch (onset or break)"), rows=results)
    out_path.write_text(json.dumps(out, indent=1))
    print(json.dumps(dict(summary=summary, floor=out["sim_noise_floor_std_median"]), indent=1), flush=True)


def merge(out_path, parts):
    results, excluded, floor = {}, {}, []
    for part in parts:
        d = json.loads(Path(part).read_text())
        for m, rows in d["rows"].items():
            results.setdefault(m, []).extend(rows)
            excluded[m] = excluded.get(m, 0) + d["excluded"][m]
        floor += d["floor"]
    write_summary(Path(out_path), results, excluded, floor)


if __name__ == "__main__":
    if sys.argv[1] == "--merge":
        merge(sys.argv[2], sys.argv[3:])
    else:
        main()
