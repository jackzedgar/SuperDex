"""Stage 3: freeze the dataset tasks and the object splits from feasibility alone (no model or policy outcome is read).

Rule:
- A task qualifies when its retarget passed every kinematic gate (qualification.json: kinematic_candidate) and stage-0
  settling found at least one anchored bin. An object qualifies with >= K = 2 qualified tasks; its first two in pool
  order (sha256 rank, s3_candidates.py) are its dataset tasks, so every object has the same number of trajectories.
- Held-out objects (L3): 20, never trained on. Probe objects: 10, in every training set. Both are drawn the same way:
  the count is split over the two sources in proportion to their qualified objects, within a source over its three
  mass terciles as evenly as possible, and within a cell by sha256("s3-heldout:" / "s3-probe:" + key).
- Nested training sets: S10 = the probe objects; S35, S70 add objects in sha256("s3-nest:" + key) order; Smax = every
  qualified object that is not held out (capped at 120, the plan's largest size).

Usage: s3_select.py CANDIDATES_JSON ANCHOR_SUMMARY_JSON OUT_JSON
"""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

R = Path(os.environ["SUPERDEX_ROOT"])
K, HELDOUT, PROBE, SIZES, CAP = 2, 20, 10, (10, 35, 70), 120


def h(text):
    return hashlib.sha256(text.encode()).hexdigest()


def stratified(keys, count, source, mass, tag):
    """count objects from keys: proportional over sources, even over mass terciles within a source, hash order in a cell."""
    by_source = {s: [k for k in keys if source[k] == s] for s in sorted({source[k] for k in keys})}
    quota = {s: round(count * len(v) / len(keys)) for s, v in by_source.items()}
    quota[max(by_source, key=lambda s: len(by_source[s]))] += count - sum(quota.values())
    chosen = []
    for s, members in by_source.items():
        ranked = sorted(members, key=lambda k: (mass[k], k))
        cells = [ranked[i * len(ranked) // 3:(i + 1) * len(ranked) // 3] for i in range(3)]
        cells = [sorted(c, key=lambda k: h(f"{tag}:{k}")) for c in cells]
        take, i = [], 0
        while len(take) < quota[s]:
            cell = cells[i % 3]
            if cell:
                take.append(cell.pop(0))
            i += 1
        chosen += take
    return sorted(chosen)


def main():
    candidates, out = json.loads(Path(sys.argv[1]).read_text())["candidates"], Path(sys.argv[3])
    assert not out.exists(), "The selection is frozen once written"
    # Anchored bins are read from each task's anchor file (the summary JSON next to them can miss an interrupted task).
    anchors = {f.stem: dict(anchored_bins=int(np.load(f)["anchored"].sum())) for f in Path(sys.argv[2]).parent.glob("*.npz")}
    tasks, reasons = {}, {}
    for r in sorted(candidates, key=lambda r: (r["object_key"], r["pool_rank"])):
        q = R / "data/a1_processed/tasks" / r["task_id"] / "qualification.json"
        if not q.exists():
            reasons[r["task_id"]] = "retarget_error"
            continue
        if not json.loads(q.read_text())["kinematic_candidate"]:
            reasons[r["task_id"]] = "kinematic_gate"
            continue
        a = anchors.get(r["task_id"])
        if a is None or a["anchored_bins"] < 1:
            reasons[r["task_id"]] = "no_anchor" if a else "anchors_missing"
            continue
        tasks.setdefault(r["object_key"], []).append(r["task_id"])
        reasons[r["task_id"]] = "qualified"
    objects = sorted(k for k, v in tasks.items() if len(v) >= K)
    dataset = {k: tasks[k][:K] for k in objects}
    source = {k: k.split("_")[0] for k in objects}
    mass = {k: json.loads((R / "data/a1_processed/assets/objects" / k / "asset.json").read_text())["mass_kg"] for k in objects}
    heldout = stratified(objects, HELDOUT, source, mass, "s3-heldout")
    train_pool = [k for k in objects if k not in heldout]
    probe = stratified(train_pool, PROBE, source, mass, "s3-probe")
    rest = sorted((k for k in train_pool if k not in probe), key=lambda k: h(f"s3-nest:{k}"))
    smax = min(len(train_pool), CAP)
    sets = {f"S{n}": sorted(probe + rest[:n - PROBE]) for n in SIZES if n <= smax}
    sets[f"S{smax}"] = sorted(probe + rest[:smax - PROBE])
    summary = dict(candidates=len(candidates), qualified_tasks=sum(v == "qualified" for v in reasons.values()), reasons={k: sum(v == k for v in reasons.values()) for k in sorted(set(reasons.values()))},
                   objects_with_a_qualified_task=len(tasks), qualified_objects=len(objects), by_source={s: sum(source[k] == s for k in objects) for s in ("oakink2", "hot3d")},
                   heldout=len(heldout), probe=len(probe), sets={k: len(v) for k, v in sets.items()})
    out.write_text(json.dumps(dict(rule=__doc__, k=K, summary=summary, dataset_tasks=dataset, heldout=heldout, probe=probe, sets=sets, mass_kg=mass, task_status=reasons), indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
