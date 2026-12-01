import json
rows = json.load(open("configs/a1_probe40_v1.json"))["tasks"]
ds = {}
for r in rows:
    t = r["task_id"]
    k = json.load(open(f"data/a1_processed/tasks/{t}/qualification.json"))["object"]["object_key"]
    ds.setdefault(k, []).append(t)
sel = dict(dataset_tasks=ds, sets={"P40": sorted(ds)}, heldout=[], probe=[], rule="Probe-40 (configs/a1_probe40_v1.json), grouped by object for the frozen-manifest builder")
json.dump(sel, open("runs/stage4_20261119/p40_selection.json", "w"), indent=1)
print(len(ds), "objects", sum(len(v) for v in ds.values()), "tasks")
