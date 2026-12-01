"""G1 diagnosis round 3: is the object error kinematic inconsistency (pose deltas disagreeing with the model's own
velocities), and what is the structural floor of a velocity-integrating (W2-style) object update?

On the registered fixed development windows (natural sampling, H8 and H32) this compares
  model      the checkpoint's own rollout (= run_evaluation);
  kin_*      the same rollout, but every step the object pose is recomputed from the model's own velocities:
             COM c' = c + dt (0.45 v_c + 0.55 v_c'), q' = exp(dt (0.45 w + 0.55 w')) q, origin p' = c' - R' ipos
             (the constant-acceleration weights of 10 semi-implicit physics substeps per 20 ms control step),
             or the body origin moved with the blended free-joint velocity (see INTEGRATORS);
  floor_*    the same integrators driven by the TRUE velocities at every step from the true start (what a perfect
             wrench head + Newton-Euler integration would still miss).
CPU only; never touches the test split.

Usage: s4_g1_kin.py MANIFEST FIXED_DIR OUT.json CHECKPOINT [CHECKPOINT ...]
"""
import json
import os
import sys
from pathlib import Path

R = Path(os.environ["SUPERDEX_ROOT"])
sys.path.insert(0, str(R / "stage012_20261103"))
import s1_patches  # noqa: E402,F401

import numpy as np  # noqa: E402
import torch  # noqa: E402

from a1_window_pool import WindowPool, load_model_state  # noqa: E402
from a1_world_model import A1WorldModel  # noqa: E402
from a1_prediction_eval import errors, describe  # noqa: E402
from a1_contact_phase_reporting import phases  # noqa: E402
from world_model_mini import qmatrix, qmul, qexp, qnormalize  # noqa: E402

DT = .02
torch.set_num_threads(int(os.environ.get("KIN_THREADS", "16")))
torch.set_grad_enabled(False)


def com_terms(s, ctx):
    p, q, v, w = s[:, 274:277], s[:, 277:281], s[:, 281:284], s[:, 284:287]
    arm = (qmatrix(q) @ ctx[:, 139:142, None]).squeeze(-1)  # body-frame COM offset, in world
    return p + arm, q, v + torch.linalg.cross(w, arm), w


INTEGRATORS = {"com45": ("com", .45), "origin45": ("origin", .45), "origin50": ("origin", .5), "origin0": ("origin", 0.)}


def integrate(prev, nxt, ctx, name="com45"):
    """Object pose of nxt replaced by integrating (prev velocities, nxt velocities) from prev's pose.
    com: the COM moves with the blended COM velocity; origin: the body origin moves with the blended qvel (MuJoCo's
    free-joint position update); theta weighs the start velocity (.45 = constant acceleration over 10 substeps)."""
    mode, theta = INTEGRATORS[name]
    q = prev[:, 277:281]
    q2 = qnormalize(qmul(qexp(DT * (theta * prev[:, 284:287] + (1 - theta) * nxt[:, 284:287])), q))
    out = nxt.clone()
    if mode == "com":
        c, _, vc, _ = com_terms(prev, ctx)
        arm2 = (qmatrix(q2) @ ctx[:, 139:142, None]).squeeze(-1)
        vc2 = nxt[:, 281:284] + torch.linalg.cross(nxt[:, 284:287], arm2)
        out[:, 274:277] = c + DT * (theta * vc + (1 - theta) * vc2) - arm2
    else:
        out[:, 274:277] = prev[:, 274:277] + DT * (theta * prev[:, 281:284] + (1 - theta) * nxt[:, 281:284])
    out[:, 277:281] = q2
    return out


KINEMATIC = ("com45", "origin45")
VARIANTS = ("model", *[f"kin_{n}" for n in KINEMATIC], *[f"floor_{n}" for n in INTEGRATORS])


def rollouts(model, b):
    cur = {k: b["start"] for k in VARIANTS}
    outs = {k: [] for k in VARIANTS}
    for h in range(b["commands"].shape[1]):
        args = (b["commands"][:, h], b["mask"], b["context"], b["object_id"])
        cur["model"] = model(cur["model"], *args)
        for n in KINEMATIC:
            cur[f"kin_{n}"] = integrate(cur[f"kin_{n}"], model(cur[f"kin_{n}"], *args), b["context"], n)
        for n in INTEGRATORS:
            cur[f"floor_{n}"] = integrate(cur[f"floor_{n}"], b["target"][:, h], b["context"], n)
        for k in VARIANTS:
            outs[k].append(cur[k])
    return {k: torch.stack(v, 1) for k, v in outs.items()}


def main():
    manifest, fixed, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    result = {}
    pools = {hz: WindowPool(manifest, "development", hz) for hz in (8, 32)}
    for path in sys.argv[4:]:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        cfg = ck["model_configuration"]
        geometry = pools[8].geometry() if cfg["kind"] == "W1" else None
        model = A1WorldModel(cfg["kind"], geometry, ck["seed"], width=cfg["hidden"][0], depth=len(cfg["hidden"]))
        load_model_state(model, ck["model"])
        model.eval()
        row = {}
        for hz, pool in pools.items():
            ids = pool.fixed_windows(fixed / f"development_H{hz}.npz", 280050 + hz, 64, 4096)["natural"]
            pos = {k: [] for k in VARIANTS}
            rot = {k: [] for k in pos}
            for start in range(0, len(ids), 512):
                b = pool.batch(ids[start:start + 512])
                for k, pred in rollouts(model, b).items():
                    p, r = errors(pred, b["target"])
                    pos[k].extend(p[:, -1].tolist())
                    rot[k].extend(r[:, -1].tolist())
            switch = phases(pool.contacts(ids, hz))["switch"].astype(bool)
            for k in pos:
                pp, rr = np.asarray(pos[k]), np.asarray(rot[k])
                row[f"H{hz}_{k}"] = dict(overall=describe(pp, rr), switch=describe(pp[switch], rr[switch]))
                o, sw = row[f"H{hz}_{k}"]["overall"], row[f"H{hz}_{k}"]["switch"]
                print(f"{Path(path).parent.name} H{hz} {k:15s} pos med {o['position_median_mm']:.2f} ori med {o['orientation_median_deg']:.2f}"
                      f" | switch P90 {sw['position_p90_mm']:.1f} mm {sw['orientation_p90_deg']:.1f} deg | le15 {o['position_le15mm_fraction']:.3f}", flush=True)
        result[str(path)] = row
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
