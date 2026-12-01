"""Stage-1 follow-up: do independently trained world models agree on the action gradient?

Same 160 states as s1_gradscope_ext.py (GS_STATES per phase, rng 301047), world models only (no simulator). For every
pair of models, the cosine between their analytic gradients of the H-step return (first 8 actions, active joints),
next to each model's cosine with the simulator reference from an s1_gradscope_ext.py output (same states and order).
High seed-to-seed agreement with low simulator agreement means a shared, systematic model error (data or design);
low seed-to-seed agreement means seed-specific error that more fitting or averaging could remove.

Usage: s1_seed_agreement.py MANIFEST SCOPE_EXT_JSON OUT_JSON MODEL [MODEL ...]
"""
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

import s1_gradscope as g
from s1_gradscope import HS, PERTURBED, PHASES, dev
from s1_gradscope_ext import load_models, cosine, med, STATES_PER_PHASE
from a1_batched_env import BatchedTaskEnv, SharedState, shared_wp_stream
from a1_window_pool import WindowPool
from a1_contact_phase_reporting import phases
import warp as wp


def main():
    manifest, scope_path, out_path, model_paths = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4:]
    wp.init()
    wp.set_device("cuda:0")
    torch.cuda.set_stream(torch.cuda.Stream())
    stream = torch.cuda.current_stream()
    wp.set_stream(shared_wp_stream(stream))
    pool = WindowPool(manifest, "development", PERTURBED)
    models = load_models(model_paths, pool)

    rng = np.random.default_rng(301047)  # identical state draw to s1_gradscope.py / s1_gradscope_ext.py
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
        return dict(generalized=row("generalized", t), phase=int(np.asarray(shard.arrays["phase"][o["phase"] + t]).reshape(-1)[0]))

    by_task = {}
    for name, identity in chosen:
        by_task.setdefault(pool.shards[int(identity[0])].meta["task_id"], []).append((name, identity))

    # simulator cosines and reliability from the scope output, keyed like its rows (task order, then state order, then H)
    scope = json.loads(scope_path.read_text())["rows"]
    sim_rows = {m: {} for m in scope}
    for m, xs in scope.items():
        for x in xs:
            sim_rows[m].setdefault((x["task"], x["phase"], x["H"]), []).append(x)

    base = torch.zeros(g.HMAX, 52, device=dev)
    rows = []
    for task, items in sorted(by_task.items()):
        shared = SharedState(1, 1)
        env = BatchedTaskEnv(g.R / "data/a1_processed/tasks" / task, 1, stream, [1], [], shared, 0, nconmax=96, njmax=512)
        active = env.task.mask.repeat_interleave(26, -1)[0] > 0
        seen = {}
        for phase_name, identity in items:
            row = logged(identity)
            b = pool.batch(np.array([list(map(int, identity))]))
            start, object_id = b["start"].to(dev), b["object_id"].to(dev)
            ref_q = torch.as_tensor(row["generalized"], device=dev)[None]
            grads = {}
            for mname, model in models:
                a = base[None].clone().requires_grad_(True)
                with torch.enable_grad():
                    Jm = g.wm_returns(model, env, start, a, row["phase"], object_id, ref_q)
                    for H in HS:
                        gH, = torch.autograd.grad(Jm[H].sum(), a, retain_graph=H != HS[-1])
                        grads[mname, H] = gH[0, :PERTURBED][:, active].flatten()
            j = seen[phase_name] = seen.get(phase_name, -1) + 1
            for H in HS:
                sim = {m: (lambda xs: xs[j] if j < len(xs) else None)(sim_rows[m].get((task, phase_name, H), [])) for m in sim_rows}
                ok = [m for m, s in sim.items() if s is not None and s["r_sim"] >= .1]
                rows.append(dict(H=H, phase=phase_name, task=task, sim_ok=bool(ok),
                                 pair={f"{a}|{b}": cosine(grads[a, H], grads[b, H]) for (a, _), (b, _) in itertools.combinations(models, 2)},
                                 sim={m: sim[m]["cos_star"] for m in ok if sim[m]["cos_star"] is not None},
                                 norm={m: float(grads[m, H].norm()) for m, _ in models}))
        print("task done", task, len(items), flush=True)
        del env, shared
        torch.cuda.empty_cache()

    summary = {}
    for H in HS:
        sel = [r for r in rows if r["H"] == H and r["sim_ok"]]
        for ph in ["all", "switch", "free", "sustained", "slip"]:
            s = [r for r in sel if ph == "all" or r["phase"] == ph or (ph == "switch" and r["phase"] in ("onset", "break_contact"))]
            summary[f"H{H}/{ph}"] = dict(n=len(s), pair={k: med([r["pair"][k] for r in s])[0] for k in s[0]["pair"]} if s else {},
                                         sim_cos_star={m: med([r["sim"].get(m) for r in s])[0] for m in sim_rows})
    out_path.write_text(json.dumps(dict(summary=summary, rows=rows), indent=1))
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
