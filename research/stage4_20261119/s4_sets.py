"""From the frozen selection (s4_select.py) write every named task list and the inputs of the reference-replay
collector / freezer (Stage 3's s3_collect.py and s3_freeze.py read a selection with dataset_tasks keyed by object and
sets of objects):
  runs/stage4_20261119/sets/<name>.json           task-id lists: hard50, e2_20 / 50 / 200 / 500 / all (= train), l2, l3,
                                                   e4, e7_<n> (object axis, k trajectories per object), set (all 1,944)
  runs/stage4_20261119/sets/collect.json           dataset_tasks over every task that needs reference-replay data (train)
  runs/stage4_20261119/sets/freeze_<name>.json     one selection per training list, sets = {<name>: its objects}
Usage: s4_sets.py   (run on the host after s4_select.py)
"""
import json
import os
from pathlib import Path

R = Path(os.environ.get("SUPERDEX_ROOT", Path.home() / "superdex"))
S = R / "runs/stage4_20261119"


def main():
    sel = json.loads((S / "selection.json").read_text())
    obj = sel["object_of"]
    out = S / "sets"
    out.mkdir(exist_ok=True)
    lists = {"set": sel["set"], "hard50": sel["hard50"], "l2": sel["l2"], "l3": sel["l3"], "e4": sel["e4"]}
    lists.update({f"e2_{n}": v for n, v in sel["scale"].items()})
    lists.update({f"e7_{n}": sorted(t for o in objs for t in sel["object_axis_tasks"][o]) for n, objs in sel["object_axis"].items()})
    for name, tasks in lists.items():
        (out / f"{name}.json").write_text(json.dumps(sorted(tasks)))

    def grouped(tasks):
        g = {}
        for t in sorted(tasks):
            g.setdefault(obj[t], []).append(t)
        return g

    (out / "collect.json").write_text(json.dumps(dict(dataset_tasks=grouped(sel["train"]), sets={})))
    for name in [k for k in lists if k.startswith(("e2_", "e7_")) or k == "hard50"]:
        g = grouped(lists[name])
        (out / f"freeze_{name}.json").write_text(json.dumps(dict(dataset_tasks=g, sets={name: sorted(g)}, heldout=[])))
    print({k: len(v) for k, v in lists.items()})


if __name__ == "__main__":
    main()
