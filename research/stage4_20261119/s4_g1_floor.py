"""G1 diagnosis, plan symptom table "large model error at contact switches": measure the simulator's own dispersion when the
same state is unrolled again, and report the model errors relative to it.

For development windows of the G1 PPO-checkpoint data (the same number per task), 32 worlds of the registered simulator are
reset to the logged start: generalized coordinates, the episode's physics context, and the previous applied control.
The logged applied controls are then replayed for 32 steps.
  identical  worlds 0-15 get bit-identical inputs; their spread is the simulator's own non-determinism (contact
             accumulation order).
  perturbed  worlds 16-31 have the object start position moved 0.1 mm in a random direction; their spread is the
             sensitivity to a sub-millimetre state error.
After 8 and 32 controls the object position and orientation are compared three ways:
  - sim vs sim: world 0 against world 1, and the median over worlds 1-15;
  - sim vs log;
  - optionally, each world model's open-loop prediction from the logged start and requests, against the log, on the same
    windows.
Phases come from the logged contacts, as in the evaluator (switch = onset or break within the window).

Usage: s4_g1_floor.py MANIFEST OUT_JSON [MODEL_CHECKPOINT ...]   env FLOOR_PER_TASK (default 16)
"""
import json
import os
import sys
from pathlib import Path

R = Path(os.environ["SUPERDEX_ROOT"])
sys.path.insert(0, str(R / "stage012_20261103"))
import s1_gradscope as gs  # noqa: E402  (imports s1_patches: registered paths)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import warp as wp  # noqa: E402

from a1_batched_env import BatchedTaskEnv, SharedState, shared_wp_stream  # noqa: E402
from a1_window_pool import WindowPool, load_model_state  # noqa: E402
from a1_world_model import A1WorldModel  # noqa: E402
from a1_contact_phase_reporting import phases  # noqa: E402

dev = "cuda:0"
HMAX, KS, NID, NPERT, EPS = 32, (8, 32), 16, 16, 1e-4
PER_TASK = int(os.environ.get("FLOOR_PER_TASK", "16"))


def qangle(a, b):
    return torch.rad2deg(2 * torch.acos((a * b).sum(-1).abs().clamp(max=1)))


def summarize(rows, models):
    out = {}
    groups = {"all": lambda r, k: True, "switch": lambda r, k: r[f"switch{k}"], "no_switch": lambda r, k: not r[f"switch{k}"]}
    for k in KS:
        for gname, keep in groups.items():
            sel = [r for r in rows if keep(r, k)]
            if not sel:
                continue
            d = dict(n=len(sel))
            names = ["sim_sim_pair", "sim_sim_med", "sim_pert_med", "sim_log"] + [f"model:{m}" for m in models]
            for name in names:
                p = np.array([r[f"{name}/pos{k}"] for r in sel]) * 1000
                o = np.array([r[f"{name}/rot{k}"] for r in sel])
                d[name] = dict(pos_median_mm=float(np.median(p)), pos_p90_mm=float(np.quantile(p, .9)), rot_median_deg=float(np.median(o)),
                               rot_p90_deg=float(np.quantile(o, .9)), pos_le15mm=float((p <= 15).mean()))
            out[f"H{k}/{gname}"] = d
    return out


@torch.no_grad()
def main():
    manifest, out_path, model_paths = sys.argv[1], Path(sys.argv[2]), sys.argv[3:]
    wp.init()
    wp.set_device("cuda:0")
    torch.cuda.set_stream(torch.cuda.Stream())
    stream = torch.cuda.current_stream()
    wp.set_stream(shared_wp_stream(stream))
    torch.set_num_threads(4)
    pool = WindowPool(manifest, "development", HMAX)
    geometry, models = None, []
    for path in model_paths:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        cfg = ck["model_configuration"]
        if cfg["kind"] == "W1" and geometry is None:
            geometry = pool.geometry()
        model = A1WorldModel(cfg["kind"], geometry if cfg["kind"] == "W1" else None, ck.get("seed", 23), width=cfg["hidden"][0], depth=len(cfg["hidden"])).to(dev)
        load_model_state(model, ck["model"])
        model.eval()
        models.append(("/".join(Path(path).parts[-3:-1]), model))

    rng = np.random.default_rng(280051)
    chosen = {}
    for task, rows in sorted(pool.task_groups.items()):
        cdf = np.cumsum([r[2] for r in rows])
        picked = []
        for i in rng.permutation(int(cdf[-1])):
            j = int(np.searchsorted(cdf, i, side="right"))
            sid, eid, _ = rows[j]
            t = int(i) - (int(cdf[j - 1]) if j else 0)
            if t >= 1:
                picked.append((sid, eid, t))
            if len(picked) == PER_TASK:
                break
        chosen[task] = np.asarray(picked, dtype=np.int64)
    print("windows", sum(len(v) for v in chosen.values()), "tasks", len(chosen), flush=True)

    out_rows = []
    n = NID + NPERT
    for task, ids in chosen.items():
        shared = SharedState(n, 1)
        env = BatchedTaskEnv(R / "data/a1_processed/tasks" / task, n, stream, [1], [], shared, 0, nconmax=96, njmax=512)
        nu = env.task.nu
        assert env.qpos.shape[1] == nu + 7, (env.qpos.shape, nu)
        lab8 = phases(pool.contacts(ids, 8))
        lab32 = phases(pool.contacts(ids, HMAX))
        batch = pool.batch(ids)
        for w, (sid, eid, t) in enumerate(ids):
            shard = pool.shards[int(sid)]
            o = shard.episodes[int(eid)]["offsets"]
            col = lambda c, k: np.asarray(shard.arrays[c][o[c] + k], dtype=np.float32)
            g = torch.as_tensor(col("generalized", t), device=dev)
            applied = torch.as_tensor(np.stack([col("applied", t - 1 + h) for h in range(HMAX + 1)]), device=dev)
            phase = int(np.asarray(shard.arrays["phase"][o["phase"] + t]).reshape(-1)[0])
            env.reset_worlds(env.all_ids, torch.full((n,), phase, device=dev), torch.zeros(n, dtype=torch.long, device=dev))
            env.shared.pending = []
            gs.set_context(env, col("context", 0).reshape(-1))
            env.qpos[:] = g[:env.qpos.shape[1]]
            env.qvel[:] = g[env.qpos.shape[1]:]
            gen = torch.Generator(device=dev).manual_seed(int(eid) * 1000 + int(t))
            d = torch.randn(NPERT, 3, device=dev, generator=gen)
            env.qpos[NID:, nu:nu + 3] += EPS * d / d.norm(dim=-1, keepdim=True)
            start = batch["start"][w:w + 1].to(dev)
            hs = start[0, :274].reshape(2, 137)
            env.history[:] = hs[:, 53:131].reshape(2, 3, 26)
            env.servo[:] = hs[:, 131:137]
            target = batch["target"][w].to(dev)
            row = dict(task=task, identity=[int(sid), int(eid), int(t)], switch8=bool(lab8["switch"][w]), switch32=bool(lab32["switch"][w]),
                       start_object_error=float((env.state()[0, 274:281] - start[0, 274:281]).abs().max()))
            for h in range(HMAX):
                env.ctrl[:] = gs.local_with_reference(env, applied[h + 1].reshape(1, 2, 26).expand(n, -1, -1), env.qpos).clamp(env.lo, env.hi)
                for _ in range(10):
                    wp.capture_launch(env.substep_capture.graph, stream=env.wp_stream)
                if env.forward_capture is not None:
                    wp.capture_launch(env.forward_capture.graph, stream=env.wp_stream)
                if h + 1 in KS:
                    k = h + 1
                    s = env.state()
                    p, q = s[:, 274:277], s[:, 277:281]
                    lp, lq = target[h, 274:277], target[h, 277:281]
                    row[f"sim_log/pos{k}"] = float((p[0] - lp).norm())
                    row[f"sim_log/rot{k}"] = float(qangle(q[0], lq))
                    row[f"sim_sim_pair/pos{k}"] = float((p[1] - p[0]).norm())
                    row[f"sim_sim_pair/rot{k}"] = float(qangle(q[1], q[0]))
                    row[f"sim_sim_med/pos{k}"] = float((p[1:NID] - p[0]).norm(dim=-1).median())
                    row[f"sim_sim_med/rot{k}"] = float(qangle(q[1:NID], q[0:1]).median())
                    row[f"sim_pert_med/pos{k}"] = float((p[NID:] - p[0]).norm(dim=-1).median())
                    row[f"sim_pert_med/rot{k}"] = float(qangle(q[NID:], q[0:1]).median())
            u = batch["commands"][w:w + 1].to(dev)
            ctx, mask, oid = batch["context"][w:w + 1].to(dev), batch["mask"][w:w + 1].to(dev), batch["object_id"][w:w + 1].to(dev)
            for mname, model in models:
                s = start
                for h in range(HMAX):
                    s = model(s, u[:, h], mask, ctx, oid)
                    if h + 1 in KS:
                        row[f"model:{mname}/pos{h + 1}"] = float((s[0, 274:277] - target[h, 274:277]).norm())
                        row[f"model:{mname}/rot{h + 1}"] = float(qangle(s[0, 277:281], target[h, 277:281]))
            out_rows.append(row)
        print("task done", task, len(ids), "sim_log8 median mm", round(1000 * float(np.median([r["sim_log/pos8"] for r in out_rows[-len(ids):]])), 2),
              "sim_sim8 median mm", round(1000 * float(np.median([r["sim_sim_med/pos8"] for r in out_rows[-len(ids):]])), 3), flush=True)
        del env, shared
        torch.cuda.empty_cache()
    summary = summarize(out_rows, [m for m, _ in models])
    out_path.write_text(json.dumps(dict(settings=dict(manifest=manifest, split="development", per_task=PER_TASK, identical=NID, perturbed=NPERT,
                                                      perturbation_m=EPS, horizons=list(KS), models=model_paths), summary=summary, rows=out_rows), indent=1))
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
