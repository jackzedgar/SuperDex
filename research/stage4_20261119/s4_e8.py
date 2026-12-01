"""Stage 4 E8 (cross-hand): task building and the runtime switch for another hand (assets: s4_e8_hands.py).

Tasks: every E8 task is a Wuji task of the E2 20-trajectory set rebuilt for another hand by the registered builder
(scripts/a1_prepare_task.build: same source clip and resampling, same object assets and SDF, same registration and
velocity-constrained retargeting), with these changes only: the hand assets
(data/a1_processed/assets/hands_e8/{hand}/{side}/hand.xml), the registration and the fitted sites use the hand's real
fingers (Allegro: fingers 1-4; its placeholder finger 5 has zero weight), the E8 retargeting rule below (MID_WEIGHT,
PEN_WEIGHT, TIP_GATE), and the task id gains the suffix __e8{hand};
qualification.json records hand_model. The E8 task set = the E2-20 tasks that pass every E8 hand's physical gates
(gates_ok; a task failing any hand's physical gates would be dropped for all hands).

Runtime: install() (before the registered imports, from s2_superdex.py / s4_eval.py when a task id carries __e8)
rewrites a1_task_runtime so TaskTensors loads the hand's kinematics.npz named by qualification.json's hand_model, and
returns the hand for the trainer's shared geometry (all tasks of one run share one hand).

Usage (pro5000-2, CPU): python s4_e8.py build HAND [WORKERS]   -> data/a1_processed/tasks/<task>__e8<hand>/
                        python s4_e8.py sets                    -> runs/stage4_20261119/sets/e8_<hand>.json, e8_wuji.json
"""
import importlib.util
import json
import os
import sys
import types
from pathlib import Path

R = Path(os.environ.get("SUPERDEX_ROOT", Path.home() / "superdex"))
HANDS = ("allegro", "shadow", "inspire")
REAL_FINGERS = {"allegro": [1, 2, 3, 4], "shadow": [1, 2, 3, 4, 5], "inspire": [1, 2, 3, 4, 5]}
# E8 retargeting rule (all E8 hands alike, fixed before any E8 training): the registered fit with the middle-joint
# sites' weight 0.4 -> 0.1 (link proportions differ from the human hand), the penetration weight 5 -> 20, and the
# fidelity gate tip p95 <= 40 mm over the real fingers (20 mm is Wuji's, a near-human-proportioned hand); the physical
# gates (penetration 3 / 5 mm, joint speed, duration) are unchanged.
MID_WEIGHT, PEN_WEIGHT, TIP_GATE = .1, 20, .04


def task_hand(task_id):
    return task_id.split("__e8")[1] if "__e8" in task_id else None


def _rewrite(name, old, new, before):
    spec = importlib.util.find_spec(name)
    src = open(spec.origin).read()
    assert src.count(old) == 1, f"{name} changed"
    for other in before:
        assert other not in sys.modules, f"{other} imported before s4_e8.install"
    mod = sys.modules.get(name) or types.ModuleType(name)
    mod.__file__, mod.__spec__ = spec.origin, spec
    sys.modules[name] = mod
    exec(compile(src.replace(old, new), spec.origin, "exec"), mod.__dict__)
    mod._e8 = True


def install(hand=None):
    """Rewrite a1_task_runtime's hand-kinematics path (exact source edit, must match once); with `hand`, also the frozen-
    manifest verifier's (a1_frozen_integrity: an E8 offline manifest binds that hand's kinematics, s4_e8_freeze.py)."""
    if hand and not getattr(sys.modules.get("a1_frozen_integrity"), "_e8", False):
        _rewrite("a1_frozen_integrity", "verify_file(root/f'data/a1_processed/assets/hands/{side}/kinematics.npz',r['sha256'],r['bytes'])",
                 f"verify_file(root/f'data/a1_processed/assets/hands_e8/{hand}/{{side}}/kinematics.npz',r['sha256'],r['bytes'])",
                 ("a1_window_pool", "s2_offline"))
    name = "a1_task_runtime"
    if getattr(sys.modules.get(name), "_e8", False):
        return
    spec = importlib.util.find_spec(name)
    src = open(spec.origin).read()
    old = "kin=[dict(np.load(ROOT/f'data/a1_processed/assets/hands/{side}/kinematics.npz')) for side in ['right','left']]"
    new = ("kin=[dict(np.load(ROOT/(f'data/a1_processed/assets/hands_e8/{self.meta[\"hand_model\"]}/{side}' if self.meta.get('hand_model') "
           "else f'data/a1_processed/assets/hands/{side}')/'kinematics.npz')) for side in ['right','left']]")
    assert src.count(old) == 1, "a1_task_runtime changed"
    for other in ("a1_batched_env", "train_large_ppo", "s2_imagine"):
        assert other not in sys.modules, f"{other} imported before s4_e8.install"
    mod = sys.modules.get(name) or types.ModuleType(name)
    mod.__file__, mod.__spec__ = spec.origin, spec
    sys.modules[name] = mod
    exec(compile(src.replace(old, new), spec.origin, "exec"), mod.__dict__)
    mod._e8 = True


def kinematics_dir(hand, side):
    return R / (f"data/a1_processed/assets/hands_e8/{hand}/{side}" if hand else f"data/a1_processed/assets/hands/{side}")


def build_one(args):
    task, hand = args
    import numpy as np
    sys.path[:0] = [str(R / "scripts")]
    import a1_prepare_task as prep
    import xml.etree.ElementTree as E
    import copy
    row = json.loads((R / "data/a1_processed/tasks" / task / "source_selection.json").read_text())
    row = dict(row, task_id=f"{task}__e8{hand}")
    out = R / "data/a1_processed/tasks" / row["task_id"]
    if (out / "qualification.json").exists():
        return json.loads((out / "qualification.json").read_text())

    def combined(sides):  # a1_hand_assets.combined with the E8 hand's assets (the E2-20 tasks are single-hand)
        assert len(sides) == 1, "E8 hand assets are single-hand (left / right asset names are not prefixed)"
        root = copy.deepcopy(E.parse(kinematics_dir(hand, sides[0]) / "hand.xml").getroot())
        world = root.find("worldbody")
        E.SubElement(world, "geom", name="floor", type="plane", size="2 2 .05", contype="4", conaffinity="2", friction=".6 .005 .0001", rgba=".8 .8 .8 1")
        E.SubElement(world, "light", pos="0 -1 2", dir="0 0 -1")
        return root

    fingers = REAL_FINGERS[hand]
    src = Path(prep.__file__).read_text()
    edits = [
        ("ids=[m.site(f'{side}_mcp_{i}').id for i in range(2,6)]", f"ids=[m.site(f'{{side}}_mcp_{{i}}').id for i in {[f for f in fingers if f > 1]}]"),
        ("target=np.vstack([raw['keypoints_50'][0,slot,11:15],raw['wrist_50'][0,slot,:3,3]])",
         f"target=np.vstack([raw['keypoints_50'][0,slot,{[9 + f for f in fingers if f > 1]}],raw['wrist_50'][0,slot,:3,3]])"),
        ("weights=np.tile(np.repeat([1.]*5+[.4]*5,3),len(sides))",
         f"weights=np.tile(np.repeat([1. if i in {fingers} else 0. for i in range(1,6)]+[{MID_WEIGHT} if i in {fingers} else 0. for i in range(1,6)],3),len(sides))"),
        ("r=[residual,.002*(q-previous),5*pens];js=[jac,.002*np.eye(nu),5*pj]",
         f"r=[residual,.002*(q-previous),{PEN_WEIGHT}*pens];js=[jac,.002*np.eye(nu),{PEN_WEIGHT}*pj]"),
        ("e=np.array(errors).reshape(len(time_s),len(sides),10)[:,:,:5]", f"e=np.array(errors).reshape(len(time_s),len(sides),10)[:,:,{[f - 1 for f in fingers]}]"),
        ("tip_p95_le20mm=bool(np.quantile(e,.95)<=.02)", f"tip_p95_le{int(TIP_GATE * 1000)}mm=bool(np.quantile(e,.95)<={TIP_GATE})"),
    ]
    for old, new in edits:
        assert src.count(old) == 1, old
        src = src.replace(old, new)
    ns = dict(prep.__dict__)
    exec(compile(src, prep.__file__, "exec"), ns)
    ns["combined"] = combined
    try:
        report = ns["build"](row)
    except Exception as err:
        out.mkdir(parents=True, exist_ok=True)
        (out / "error.json").write_text(json.dumps(dict(task=row, error=repr(err))))
        return dict(task_id=row["task_id"], error=repr(err))
    report = dict(report, hand_model=hand)
    (out / "qualification.json").write_text(json.dumps(report))
    return report


def gates_ok(q):
    """E8 keeps a task when the physical gates pass (finite, penetration 3 / 5 mm, joint speed, duration); the human-
    fidelity gate (tip p95) is reported, not applied, so every hand gets the same 20 tasks (the plan: 同一组 20 个任务,
    Wuji shared with E2's 20-trajectory runs). Fixed after the builds and before any E8 training (2026-11-20 10:40:
    all 40 Allegro / Shadow builds pass every physical gate; tip p95 22-103 mm)."""
    g = q.get("gates") or {}
    return bool(g) and all(v for k, v in g.items() if not k.startswith("tip_p95"))


def main():
    cmd = sys.argv[1]
    if cmd == "build":
        hand, workers = sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 20
        tasks = json.loads((R / "runs/stage4_20261119/sets/e2_20.json").read_text())
        from multiprocessing import Pool
        with Pool(workers) as pool:
            for rep in pool.imap_unordered(build_one, [(t, hand) for t in tasks]):
                print(json.dumps({k: rep.get(k) for k in ("task_id", "tip_p95_mm", "max_penetration_mm", "gates", "error")}), flush=True)
    elif cmd == "sets":
        tasks = json.loads((R / "runs/stage4_20261119/sets/e2_20.json").read_text())
        ok = []
        for t in tasks:
            qs = [json.loads((R / "data/a1_processed/tasks" / f"{t}__e8{h}" / "qualification.json").read_text())
                  if (R / "data/a1_processed/tasks" / f"{t}__e8{h}" / "qualification.json").exists() else {} for h in HANDS]
            if all(gates_ok(q) for q in qs):
                ok.append(t)
        S = R / "runs/stage4_20261119/sets"
        (S / "e8_wuji.json").write_text(json.dumps(ok))
        for h in HANDS:
            (S / f"e8_{h}.json").write_text(json.dumps([f"{t}__e8{h}" for t in ok]))
        print(len(ok), "of", len(tasks), "E2-20 tasks qualify for every E8 hand")


if __name__ == "__main__":
    main()
