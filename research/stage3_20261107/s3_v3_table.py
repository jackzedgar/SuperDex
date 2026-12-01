"""Per-variant summary of Stage 3 fits: held-out development (selection) and test splits, mean of per-object medians."""
import glob, json, collections, sys
import numpy as np
S = "runs/stage3_20261107"
fam = sys.argv[1] if len(sys.argv) > 1 else "eval_s3_v3"
def mean_obj(path):
    po = json.load(open(path))["metrics"]["H8_balanced"]["per_object"]
    return float(np.mean([v["position_median_mm"] for v in po.values()]))
rows = collections.defaultdict(list)
for d in sorted(glob.glob(f"{S}/{fam}/*")):
    name = d.split("/")[-1]; own, fit = name.split("_", 1); variant = fit.rsplit("_s", 1)[0]
    r = {}
    for g, sub in (("hdev", "heldout_dev"), ("probe", "probe"), ("heldout", "heldout"), ("seen", "seen")):
        p = f"{d}/{sub}/s3_summary.json"
        if glob.glob(p): r[g] = mean_obj(p)
    rows[(variant, own)].append(r)
print(f"{'variant':8s} {'set':4s} n  heldout-dev  | test: probe  heldout  seen  heldout/seen")
for (v, own), rs in sorted(rows.items(), key=lambda kv: (kv[0][0], int(kv[0][1][1:]))):
    m = {k: np.mean([r[k] for r in rs if k in r]) for k in ("hdev", "probe", "heldout", "seen")}
    print(f"{v:8s} {own:4s} {len(rs)}  {m['hdev']:6.2f}       |       {m['probe']:5.2f}  {m['heldout']:6.2f}  {m['seen']:5.2f}  {m['heldout']/m['seen']:5.2f}")
