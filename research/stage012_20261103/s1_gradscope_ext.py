"""Stage-1 follow-up to the D1 gradient scope: is the low cosine model error that more training could remove?

Same states, perturbations and simulator reference as s1_gradscope.py (a GS_STATES=k run takes the first k states of
each phase of the D1 run, so its rows match D1 rows), plus three measurements per state:
  * world-model smoothed gradient: the D1 zeroth-order estimator applied to the world model with the same deltas
    (sigma 0.05), against the simulator reference; separates model error from the analytic-vs-smoothed mismatch;
  * world-model analytic vs its own smoothed gradient (how rough the model's landscape is);
  * simulator ceiling: the simulator's own estimate at sigma 0.01 (same directions, scaled) against sigma 0.05, i.e.
    how well a near-pointwise gradient of a perfect model could match the D1 target.
Corrected cosines divide by sqrt(rho_a rho_b), rho = 2r/(1+r) from split halves of each noisy estimate (an exact
gradient has rho = 1). A model path "untrained:W0" is the zero-delta network (persistence plus analytic control).

Usage: s1_gradscope_ext.py MANIFEST OUT_JSON MODEL [MODEL ...]   (env GS_STATES, default 32; GS_SHARD=k/n; --merge)
"""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

import s1_gradscope as g
from s1_gradscope import HS, HMAX, PERTURBED, SIGMA, PAIRS, REPEATS, GAMMA, PHASES, E_BAR, dev
from a1_batched_env import BatchedTaskEnv, SharedState, shared_wp_stream
from a1_task_runtime import reward_metrics
from a1_window_pool import WindowPool, load_model_state
from a1_world_model import A1WorldModel
from a1_contact_phase_reporting import phases
import warp as wp

SIGMA_SMALL = .01
STATES_PER_PHASE = int(os.environ.get("GS_STATES", "32"))


@torch.no_grad()
def wm_returns_batch(model, env, start, actions, phase0, object_id, reference_qpos):
    """g.wm_returns for n open-loop action sequences at once (same start)."""
    t = env.task
    n = actions.shape[0]
    s = start.expand(n, -1)
    mask, context, oid, ref_q = t.mask.expand(n, -1), env.context[:1].expand(n, -1), object_id.expand(n), reference_qpos.expand(n, -1)
    J, c = torch.zeros(n, device=dev), torch.ones(n, device=dev)
    last = torch.zeros(n, 52, device=dev)
    out = {}
    for h in range(HMAX):
        ph = min(phase0 + h, t.length - 1)
        a = actions[:, h]
        if ph < t.length - 1:
            u = g.commands_from_actions(env, a, torch.full((n,), ph, device=dev), ref_q)
            s = model(s, u, mask, context, oid)
            nxt = ph + 1
            act = a.clamp(-1, 1) * t.mask.repeat_interleave(26, -1)
            r, info = reward_metrics(s, t.ref[[nxt]], act, last, t.mask, t.geom, t.ids, t.ref_keypoints[[nxt]], t.ref_sdf[[nxt]], t.hand_length, t.lower, t.upper)
            J = J + GAMMA**h * c * r
            e = torch.stack([info["pos_error"], info["rot_error"], info["wrist_error"]], -1)
            c = c * torch.prod(1 - torch.sigmoid((e - E_BAR.to(dev)) / (.04 * E_BAR.to(dev))), -1)
            last = act
        if h + 1 in HS:
            out[h + 1] = J.clone()
    return out


def zog(J, delta, sigma, active):
    """Antithetic estimate and its split-half reliability r from returns J[2 PAIRS] and deltas [PAIRS, HMAX, 52]."""
    diff = (J[:PAIRS] - J[PAIRS:2 * PAIRS])[:, None, None] * delta
    est = lambda d, m: (d.sum(0) / (2 * m * sigma**2))[:PERTURBED][:, active].flatten()
    half = PAIRS // 2
    g1, g2 = est(diff[:half], half), est(diff[half:], half)
    return est(diff, PAIRS), float(torch.nn.functional.cosine_similarity(g1, g2, 0))


def rho(r):
    return 2 * r / (1 + r) if r > 0 else float("nan")


def cosine(a, b):
    return float(torch.nn.functional.cosine_similarity(a, b, 0))


def load_models(paths, pool):
    geometry, models = None, []
    for path in paths:
        if path.startswith("untrained:"):
            model = A1WorldModel(path.split(":")[1], None, 23).to(dev)
            name = path.replace(":", "_")
        else:
            ck = torch.load(path, map_location="cpu", weights_only=False)
            kind = ck["model_configuration"]["kind"]
            if kind == "W1" and geometry is None:
                geometry = pool.geometry()
            model = A1WorldModel(kind, geometry if kind == "W1" else None, ck["seed"], width=ck["model_configuration"].get("hidden", [2048])[0]).to(dev)
            load_model_state(model, ck["model"])
            name = Path(path).parent.name + ("" if Path(path).name == "checkpoint_final.pt" else "@" + Path(path).stem.split("_")[-1])
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        models.append((name, model))
    return models


def main():
    manifest, out_path, model_paths = sys.argv[1], Path(sys.argv[2]), sys.argv[3:]
    wp.init()
    wp.set_device("cuda:0")
    torch.cuda.set_stream(torch.cuda.Stream())
    stream = torch.cuda.current_stream()
    wp.set_stream(shared_wp_stream(stream))
    torch.set_num_threads(4)
    pool = WindowPool(manifest, "development", PERTURBED)
    models = load_models(model_paths, pool)

    rng = np.random.default_rng(301047)  # identical state draw to s1_gradscope.py
    candidates = pool.sample_ids(60000, rng)
    candidates = candidates[candidates[:, 2] >= 1]
    labels = phases(pool.contacts(candidates, PERTURBED))
    chosen = []
    for name in PHASES:
        idx = np.flatnonzero(labels[name])
        rng.shuffle(idx)
        chosen += [(name, candidates[i]) for i in idx[:STATES_PER_PHASE]]

    def logged(identity):
        sid, eid, t = map(int, identity)
        shard = pool.shards[sid]
        o = shard.episodes[eid]["offsets"]
        row = lambda col, k: np.asarray(shard.arrays[col][o[col] + k], dtype=np.float32)
        return dict(generalized=row("generalized", t), applied_prev=row("applied", t - 1), phase=int(np.asarray(shard.arrays["phase"][o["phase"] + t]).reshape(-1)[0]), context=row("context", 0).reshape(-1), request=row("request", t))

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
    print("states", {t: len(v) for t, v in sorted(by_task.items())}, flush=True)

    rows = {name: [] for name, _ in models}
    ceiling = []
    base = torch.zeros(HMAX, 52, device=dev)
    for task, items in sorted(by_task.items()):
        n = 2 * PAIRS + REPEATS
        shared = SharedState(n, 1)
        env = BatchedTaskEnv(g.R / "data/a1_processed/tasks" / task, n, stream, [1], [], shared, 0, nconmax=96, njmax=512)
        active = env.task.mask.repeat_interleave(26, -1)[0] > 0
        for phase_name, identity in items:
            row = logged(identity)
            gen = torch.Generator(device=dev).manual_seed(int(identity[1]) * 1000 + int(identity[2]))
            delta = torch.zeros(PAIRS, HMAX, 52, device=dev)
            delta[:, :PERTURBED] = SIGMA * torch.randn(PAIRS, PERTURBED, 52, device=dev, generator=gen)
            delta *= active
            acts = torch.cat([base + delta, base - delta, base.expand(REPEATS, -1, -1)])
            small = delta * (SIGMA_SMALL / SIGMA)
            acts_small = torch.cat([base + small, base - small, base.expand(REPEATS, -1, -1)])
            b = pool.batch(np.array([list(map(int, identity))]))
            start, object_id = b["start"].to(dev), b["object_id"].to(dev)
            ref_q = torch.as_tensor(row["generalized"], device=dev)[None]
            Js, _ = g.sim_returns(env, row, acts, start)
            Js_small, _ = g.sim_returns(env, row, acts_small, start)
            sim = {H: zog(Js[H], delta, SIGMA, active) for H in HS}
            sim_small = {H: zog(Js_small[H], small, SIGMA_SMALL, active) for H in HS}
            for H in HS:
                (ref, r), (ref_s, r_s) = sim[H], sim_small[H]
                c = cosine(ref_s, ref)
                ceiling.append(dict(H=H, phase=phase_name, task=task, r_sim=r, r_small=r_s, cos=c, cos_star=c / math.sqrt(rho(r) * rho(r_s)) if r > 0 and r_s > 0 else None))
            for mname, model in models:
                a = base[None].clone().requires_grad_(True)
                with torch.enable_grad():
                    Jm = g.wm_returns(model, env, start, a, row["phase"], object_id, ref_q)
                    grads = {}
                    for H in HS:
                        grads[H], = torch.autograd.grad(Jm[H].sum(), a, retain_graph=H != HS[-1])
                Jz = wm_returns_batch(model, env, start, acts[:2 * PAIRS], row["phase"], object_id, ref_q)
                Jb = wm_returns_batch(model, env, start, base.expand(2, -1, -1), row["phase"], object_id, ref_q)
                batch_check = max(abs(float(Jb[H][0]) - float(Jm[H])) for H in HS)  # batched vs single rollout
                for H in HS:
                    gv = grads[H][0, :PERTURBED][:, active].flatten()
                    (ref, r), (zw, r_w) = sim[H], zog(Jz[H], delta, SIGMA, active)
                    ca, cz, caw = cosine(gv, ref), cosine(zw, ref), cosine(gv, zw)
                    rows[mname].append(dict(
                        H=H, phase=phase_name, task=task, r_sim=r, r_wm=r_w,
                        cos=ca, cos_star=ca / math.sqrt(rho(r)) if r > 0 else None,
                        cos_zog=cz, cos_zog_star=cz / math.sqrt(rho(r) * rho(r_w)) if r > 0 and r_w > 0 else None,
                        cos_analytic_vs_wm_zog=caw, cos_analytic_vs_wm_zog_star=caw / math.sqrt(rho(r_w)) if r_w > 0 else None,
                        sim_J=float(Js[H][2 * PAIRS:].mean()), wm_J=float(Jm[H]), grad_norm=float(gv.norm()), ref_norm=float(ref.norm()), wm_zog_norm=float(zw.norm()), batch_check=batch_check))
        print("task done", task, len(items), flush=True)
        del env, shared
        torch.cuda.empty_cache()
    out = dict(shard=shard, rows=rows, ceiling=ceiling, states_per_phase=STATES_PER_PHASE, sigma=SIGMA, sigma_small=SIGMA_SMALL)
    out_path.write_text(json.dumps(out))
    if not shard:
        summarize(out_path, [out])


def med(xs):
    xs = [x for x in xs if x is not None and math.isfinite(x)]
    return (float(np.median(xs)), len(xs)) if xs else (None, 0)


def summarize(out_path, parts):
    rows, ceiling = {}, []
    for d in parts:
        for m, r in d["rows"].items():
            rows.setdefault(m, []).extend(r)
        ceiling += d["ceiling"]
    groups = lambda xs, H: {ph: [x for x in xs if x["H"] == H and (ph == "all" or x["phase"] == ph or (ph == "switch" and x["phase"] in ("onset", "break_contact")))] for ph in ["all", "switch", "free", "sustained", "slip"]}
    keys = ["cos", "cos_star", "cos_zog", "cos_zog_star", "cos_analytic_vs_wm_zog", "cos_analytic_vs_wm_zog_star"]
    summary = {}
    for m, xs in rows.items():
        summary[m] = {f"H{H}/{ph}": {k: med([x[k] for x in sel if x["r_sim"] >= .1])[0] for k in keys} | dict(n=sum(x["r_sim"] >= .1 for x in sel), grad_over_ref=med([x["grad_norm"] / x["ref_norm"] for x in sel if x["ref_norm"] > 0])[0], abs_return_error=med([abs(x["wm_J"] - x["sim_J"]) for x in sel])[0])
                      for H in HS for ph, sel in groups(xs, H).items()}
    summary["simulator_ceiling_sigma0.01_vs_0.05"] = {f"H{H}/{ph}": dict(cos=med([x["cos"] for x in sel if x["r_sim"] >= .1])[0], cos_star=med([x["cos_star"] for x in sel if x["r_sim"] >= .1])[0], r_small=med([x["r_small"] for x in sel])[0], n=len(sel))
                                                      for H in HS for ph, sel in groups(ceiling, H).items()}
    Path(out_path).write_text(json.dumps(dict(summary=summary, rows=rows, ceiling=ceiling), indent=1))
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--merge":
        summarize(sys.argv[2], [json.loads(Path(p).read_text()) for p in sys.argv[3:]])
    else:
        main()
