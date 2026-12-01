"""Stage 3 extension (2026-11-18 03:25 Beijing, after v3; the held-out and probe objects and S10 / S35 / S60 are unchanged):
the frozen selection keeps 60 training objects (it asks for >= 1 settled anchor per task and 2 tasks per object), and the
held-out error falls with every added object set (W1gz 11.3 / 8.0 / 5.35 mm at 10 / 35 / 60). The extension adds every
other object with at least one kinematically qualified task and an SDF grid, anchored or not (the reference-replay
collector starts unanchored bins from the raw reference frame, as in stage 1): its first two such tasks in pool order.
Data per object stays 200k controls: 100k per task, 200k when an object has one task. The largest set is S<60 + extra>.

Usage: s3_extend.py SELECTION_JSON CANDIDATES_JSON ANCHOR_DIR OUT_JSON
"""
import json
import os
import sys
from pathlib import Path

R = Path(os.environ["SUPERDEX_ROOT"])


def main():
    sel, cand, anchors, out = json.loads(Path(sys.argv[1]).read_text()), json.loads(Path(sys.argv[2]).read_text())["candidates"], Path(sys.argv[3]), Path(sys.argv[4])
    assert not out.exists()
    have = {f.stem for f in anchors.glob("*.npz")}
    ok = {}
    for r in sorted(cand, key=lambda r: (r["object_key"], r["pool_rank"])):
        q = R / "data/a1_processed/tasks" / r["task_id"] / "qualification.json"
        if q.exists() and json.loads(q.read_text())["kinematic_candidate"] and r["task_id"] in have:
            ok.setdefault(r["object_key"], []).append(r["task_id"])
    taken = set(sel["dataset_tasks"]) | set(sel["heldout"])
    extra = {k: v[:2] for k, v in ok.items() if k not in taken}
    sets = dict(sel["sets"])
    largest = max(sets.values(), key=len)
    name = f"S{len(largest) + len(extra)}"
    sets[name] = sorted(largest + list(extra))
    quota = {t: 100000 if len(v) == 2 else 200000 for v in extra.values() for t in v}
    result = dict(sel, rule_extension=__doc__, extension_objects=sorted(extra), extension_quota=quota,
                  dataset_tasks={**sel["dataset_tasks"], **extra}, sets=sets,
                  summary=dict(sel["summary"], extension_objects=len(extra), extension_single_task_objects=sum(len(v) == 1 for v in extra.values()), largest_set=name))
    out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result["summary"]))


if __name__ == "__main__":
    main()
