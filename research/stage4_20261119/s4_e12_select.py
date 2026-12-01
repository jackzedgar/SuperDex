"""Stage 4 E12 (policies the real-robot study needs): the 8 DexMimic real-robot skills (T1 lift, move; T2 pour, tilt, shake,
scoop; T3 brush, use mouse), one reference trajectory each, right hand (xArm7 + Wuji right hand), from the frozen set's
training split (whose reference replay is collected: the offline world-model data of the E12 runs).
Skill -> OakInk-V2 primitive (fixed before looking at any outcome): lift = hold, move = rearrange, pour = pour, tilt =
pour_in_lab, shake = shake_lab_container, scoop = scoop, brush = brush_whiteboard, use mouse = use_mouse. Rule: among the
skill's right-hand single-hand trajectories in the set whose object no earlier skill uses (all of them if none), the one
with the lower-median duration (ties: task id); skills are taken in order of fewest candidates, so the 8 objects are as
distinct as the set allows (DexMimic: 8 skills, 8 objects).
Writes runs/stage4_20261119/sets/e12.json (task list) and e12_rule.json. Usage (pro5000-2): python3 s4_e12_select.py
"""
import json
from pathlib import Path

S = Path("runs/stage4_20261119")
SKILLS = dict(lift="hold", move="rearrange", pour="pour", tilt="pour_in_lab", shake="shake_lab_container", scoop="scoop",
              brush="brush_whiteboard", use_mouse="use_mouse")
sel = json.loads((S / "selection.json").read_text())
split = {t: k for k in ("train", "l2", "l3") for t in sel[k]}
rows = {}
for t in sel["set"]:
    if "oakink2" not in t or split.get(t) != "train":
        continue
    d = Path("data/a1_processed/tasks") / t
    src = json.loads((d / "source_selection.json").read_text())
    q = json.loads((d / "qualification.json").read_text())
    rows[t] = dict(primitive=src["program"]["primitive"], hands=src["hands"], duration=float(q["duration_s"]), object=src["object_key"])
out, rule, used = [], {}, set()
pool = {k: [t for t, r in rows.items() if r["primitive"] == p and r["hands"] == ["right"]] for k, p in SKILLS.items()}
for skill in sorted(SKILLS, key=lambda k: (len(pool[k]), k)):
    prim = SKILLS[skill]
    fresh = [t for t in pool[skill] if rows[t]["object"] not in used]
    cand = sorted((rows[t]["duration"], t) for t in (fresh or pool[skill]))
    assert cand, f"no right-hand {prim}"
    dur, t = cand[(len(cand) - 1) // 2]
    out.append(t)
    used.add(rows[t]["object"])
    rule[skill] = dict(primitive=prim, task=t, duration_s=dur, object=rows[t]["object"], split=split.get(t), candidates=len(cand))
    print(skill, rule[skill])
(S / "sets/e12.json").write_text(json.dumps(out))
(S / "sets/e12_rule.json").write_text(json.dumps(dict(rule=__doc__, skills=rule), indent=1))
# offline world-model data: the training split's reference replay, frozen like E1 / E2's sets (s4_e_start.sh freezes every
# sets/freeze_*.json once the collection ends)
obj = sel["object_of"]
g = {}
for t in sorted(out):
    g.setdefault(obj[t], []).append(t)
(S / "sets/freeze_e12.json").write_text(json.dumps(dict(dataset_tasks=g, sets={"e12": sorted(g)}, heldout=[])))
