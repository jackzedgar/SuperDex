"""Stage 4: freeze the full trajectory set, its splits and every named subset from feasibility and source data alone
(no model or policy outcome is read). Written once, before any Stage 4 training on these tasks.

Physical filter (plan: SuperMimic appendix E style, counts reported per stage): a candidate is removed when the registered
builder fails on it (retarget_error: unreachable / incomplete source), when any registered kinematic gate fails
(kinematic_gate: tip error, penetration, joint velocity), when its object has no registered SDF grid (no_geometry), or
when stage-0 settling finds no anchored bin (no_anchor: floating or unsupported start).
Set: the plan's 1,944 trajectories (1,302 single-hand, 642 bimanual). Bimanual: every qualified bimanual task up to 642;
single-hand: fills the set to 1,944. Inside a stratum the tasks are taken round-robin over objects (objects in
sha256("s4-obj:" + key) order, each object's tasks in pool order), so the set covers as many objects as possible.
Splits: L3 = 20 held-out objects (all their trajectories), stratified by source and mass tercile (Stage 3's rule,
tag s4-heldout); L2 = per remaining object round(n / 10) of its trajectories by sha256("s4-l2:" + task); train = the rest.
Subsets (all inside train): E2 trajectory axis 20 ⊂ 50 ⊂ 200 ⊂ 500 ⊂ train in sha256("s4-scale:" + task) order; E7 object
axis 10 ⊂ 35 ⊂ 70 ⊂ 120 objects in sha256("s4-objects:" + key) order with a fixed number k of trajectories per object (the
largest k with >= 120 eligible objects, at least 2; fewer objects if the data has fewer); Hard-50 = the 50 train bimanual
tasks with the largest source-only difficulty (object rotation extent / 90 deg + translation extent / 0.3 m over the
reference), split over the sources in proportion to their qualified bimanual tasks (DexMimic publishes no list); E4 = 20
L2 trajectories in sha256("s4-e4:" + task) order (unseen trajectories of seen objects).

Usage: s4_select.py CANDIDATES_JSON ANCHOR_DIR OUT_JSON
"""
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

R = Path(os.environ["SUPERDEX_ROOT"])
sys.path.insert(0, str(R / "stage3_20261107"))
from s3_select import stratified  # noqa: E402

TOTAL, BIMANUAL, HELDOUT = 1944, 642, 20
SCALE, OBJECTS = (20, 50, 200, 500), (10, 35, 70, 120)


def h(text):
    return hashlib.sha256(text.encode()).hexdigest()


def difficulty(task):
    z = np.load(R / "data/a1_processed/tasks" / task / "reference.npz")
    T = z["object_pose"]
    rel = np.einsum("ji,tjk->tik", T[0, :3, :3], T[:, :3, :3])
    angle = np.degrees(np.arccos(np.clip((np.trace(rel, axis1=1, axis2=2) - 1) / 2, -1, 1))).max()
    shift = np.linalg.norm(T[:, :3, 3] - T[0, :3, 3], axis=1).max()
    return float(angle / 90 + shift / .3), float(angle), float(shift)


def round_robin(tasks_by_object, count, tag):
    order = sorted(tasks_by_object, key=lambda k: h(f"{tag}:{k}"))
    queues = {k: list(tasks_by_object[k]) for k in order}
    out = []
    while len(out) < count and any(queues.values()):
        for k in order:
            if queues[k] and len(out) < count:
                out.append(queues[k].pop(0))
    return out


def main():
    cand, anchor_dir, out = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]), Path(sys.argv[3])
    assert not out.exists(), "The selection is frozen once written"
    rows = {r["task_id"]: r for r in cand["candidates"]}
    reasons, ok = {}, {"s4_single_hand": {}, "s4_bimanual": {}}
    for r in sorted(rows.values(), key=lambda r: (r["object_key"], r["stratum"], r["pool_rank"])):
        t = r["task_id"]
        q = R / "data/a1_processed/tasks" / t / "qualification.json"
        if not q.exists():
            reasons[t] = "retarget_error"
        elif not json.loads(q.read_text())["kinematic_candidate"]:
            reasons[t] = "kinematic_gate"
        elif not (R / f"data/a1_geometry/objects/{r['object_key']}/grid.json").exists():
            reasons[t] = "no_geometry"
        elif not (anchor_dir / f"{t}.npz").exists():
            reasons[t] = "anchors_missing"
        elif int(np.load(anchor_dir / f"{t}.npz")["anchored"].sum()) < 1:
            reasons[t] = "no_anchor"
        else:
            reasons[t] = "qualified"
            ok[r["stratum"]].setdefault(r["object_key"], []).append(t)
    n_bi = sum(len(v) for v in ok["s4_bimanual"].values())
    bi = round_robin(ok["s4_bimanual"], min(BIMANUAL, n_bi), "s4-obj")
    single = round_robin(ok["s4_single_hand"], TOTAL - len(bi), "s4-obj")
    chosen = sorted(bi + single)
    objects = sorted({rows[t]["object_key"] for t in chosen})
    source = {k: k.split("_")[0] for k in objects}
    mass = {k: json.loads((R / "data/a1_processed/assets/objects" / k / "asset.json").read_text())["mass_kg"] for k in objects}
    heldout = stratified(objects, HELDOUT, source, mass, "s4-heldout")
    l3 = sorted(t for t in chosen if rows[t]["object_key"] in heldout)
    by_obj = {}
    for t in chosen:
        if rows[t]["object_key"] not in heldout:
            by_obj.setdefault(rows[t]["object_key"], []).append(t)
    l2 = sorted(t for k, v in by_obj.items() for t in sorted(v, key=lambda t: h(f"s4-l2:{t}"))[:round(len(v) / 10)])
    train = sorted(t for v in by_obj.values() for t in v if t not in set(l2))
    scale_order = sorted(train, key=lambda t: h(f"s4-scale:{t}"))
    scale = {str(n): sorted(scale_order[:n]) for n in SCALE if n <= len(train)}
    scale["all"] = train
    train_by_obj = {}
    for t in train:
        train_by_obj.setdefault(rows[t]["object_key"], []).append(t)
    k = max([kk for kk in range(2, 50) if sum(len(v) >= kk for v in train_by_obj.values()) >= OBJECTS[-1]] or [2])
    eligible = sorted((o for o, v in train_by_obj.items() if len(v) >= k), key=lambda o: h(f"s4-objects:{o}"))
    obj_axis = {str(n): sorted(eligible[:n]) for n in OBJECTS if n <= len(eligible)}
    if len(eligible) < OBJECTS[-1]:
        obj_axis[str(len(eligible))] = sorted(eligible)
    obj_tasks = {o: sorted(train_by_obj[o], key=lambda t: h(f"s4-objtask:{t}"))[:k] for o in eligible}
    diff = {t: difficulty(t) for t in train if rows[t]["stratum"] == "s4_bimanual"}
    by_src = {s: sorted((t for t in diff if rows[t]["source"] == s), key=lambda t: -diff[t][0]) for s in ("oakink2", "hot3d")}
    quota = {s: round(50 * len(v) / max(len(diff), 1)) for s, v in by_src.items()}
    quota[max(by_src, key=lambda s: len(by_src[s]))] += min(50, len(diff)) - sum(quota.values())
    hard50 = sorted(t for s, v in by_src.items() for t in v[:quota[s]])
    e4 = sorted(sorted(l2, key=lambda t: h(f"s4-e4:{t}"))[:20])
    stages = {}
    for name in ("retarget_error", "kinematic_gate", "no_geometry", "anchors_missing", "no_anchor", "qualified"):
        stages[name] = {s: sum(1 for t, v in reasons.items() if v == name and rows[t]["stratum"] == s) for s in ok}
    summary = dict(candidates=len(rows), filter=stages, qualified=dict(single_hand=sum(len(v) for v in ok["s4_single_hand"].values()), bimanual=n_bi),
                   set=dict(total=len(chosen), single_hand=len(single), bimanual=len(bi), objects=len(objects), by_source={s: sum(1 for t in chosen if rows[t]["source"] == s) for s in ("oakink2", "hot3d")}),
                   splits=dict(train=len(train), l2=len(l2), l3=len(l3), heldout_objects=len(heldout)), scale={n: len(v) for n, v in scale.items()},
                   object_axis=dict(k_per_object=k, eligible_objects=len(eligible), sizes={n: len(v) for n, v in obj_axis.items()}),
                   hard50=dict(n=len(hard50), by_source={s: sum(1 for t in hard50 if rows[t]["source"] == s) for s in by_src}, difficulty_min=min((diff[t][0] for t in hard50), default=None)), e4=len(e4))
    out.write_text(json.dumps(dict(rule=__doc__, candidates_sha256=hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest(), summary=summary,
                                   set=chosen, train=train, l2=l2, l3=l3, heldout_objects=heldout, scale=scale, object_axis=obj_axis, object_axis_tasks=obj_tasks,
                                   hard50=hard50, hard50_difficulty={t: diff[t] for t in hard50}, e4=e4, mass_kg=mass,
                                   stratum={t: rows[t]["stratum"] for t in chosen}, object_of={t: rows[t]["object_key"] for t in chosen}, task_status=reasons), indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
