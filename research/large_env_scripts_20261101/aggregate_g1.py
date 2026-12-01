"""G1 verdict from the six locked test evaluations. Thresholds are the research plan's, unchanged.

Usage: aggregate_g1.py RUN_PARENT OUTPUT_JSON
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

R = Path(os.environ["SUPERDEX_ROOT"]) / "runs/a1_full_20261028"
parent, output = sys.argv[1], sys.argv[2]
SEEDS = (23, 47, 89)
THRESHOLDS = dict(position8_median_mm=3, orientation8_median_deg=3, switch_position8_p90_mm=8, switch_orientation8_p90_deg=8, position32_le15mm_fraction=.8)
REPORT = dict(thresholds=THRESHOLDS, split="test", runs={}, paired={})


def verdict(run, sampling):
    a = json.loads((run / f"H8_{sampling}.json").read_text())
    b = json.loads((run / f"H32_{sampling}.json").read_text())
    o, s = a["overall"], a["phases"]["switch"]
    values = dict(position8_median_mm=o["position_median_mm"], orientation8_median_deg=o["orientation_median_deg"], switch_position8_p90_mm=s["position_p90_mm"], switch_orientation8_p90_deg=s["orientation_p90_deg"], position32_le15mm_fraction=b["overall"]["position_le15mm_fraction"])
    passed = {k: (v >= THRESHOLDS[k] if k == "position32_le15mm_fraction" else v <= THRESHOLDS[k]) for k, v in values.items()}
    return dict(values=values, passed=passed, all_pass=all(passed.values()), switch_n=s["n"], n8=o["n"], n32=b["overall"]["n"], per_stratum8={k: v["position_median_mm"] for k, v in a["per_stratum"].items()}, per_stratum32_le15={k: v["position_le15mm_fraction"] for k, v in b["per_stratum"].items()}, phases8={k: dict(n=v["n"], position_median_mm=v["position_median_mm"], orientation_median_deg=v["orientation_median_deg"]) for k, v in a["phases"].items()}, baselines8={k: v["overall"] for k, v in a["baselines"].items()}, baselines32={k: v["overall"] for k, v in b["baselines"].items()})


for kind in ["W0", "W1"]:
    for seed in SEEDS:
        run = R / parent / f"{kind}_s{seed}"
        REPORT["runs"][f"{kind}_s{seed}"] = {s: verdict(run, s) for s in ["natural", "balanced"]}

rng = np.random.default_rng(301046)
for horizon in [8, 32]:
    for sampling in ["natural", "balanced"]:
        for seed in SEEDS:
            a = np.load(R / parent / f"W0_s{seed}" / f"H{horizon}_{sampling}.npz")
            b = np.load(R / parent / f"W1_s{seed}" / f"H{horizon}_{sampling}.npz")
            assert np.array_equal(a["ids"], b["ids"])
            # Cluster on the task, the coarsest grouping stored with each window.
            tasks = a["tasks"]
            unique = np.unique(tasks)
            delta = b["position_mm"] - a["position_mm"]
            means = np.array([delta[tasks == t].mean() for t in unique])
            sizes = np.array([(tasks == t).sum() for t in unique], dtype=float)
            boot = []
            for _ in range(5000):
                pick = rng.integers(0, len(unique), len(unique))
                boot.append((means[pick] * sizes[pick]).sum() / sizes[pick].sum())
            REPORT["paired"][f"H{horizon}_{sampling}_s{seed}"] = dict(w1_minus_w0_mean_mm=float(delta.mean()), ci95=[float(np.quantile(boot, .025)), float(np.quantile(boot, .975))], w0_median_mm=float(np.median(a["position_mm"])), w1_median_mm=float(np.median(b["position_mm"])), clusters=len(unique))

REPORT["G1_all_three_seeds_pass"] = {kind: {s: all(REPORT["runs"][f"{kind}_s{x}"][s]["all_pass"] for x in SEEDS) for s in ["natural", "balanced"]} for kind in ["W0", "W1"]}
Path(output).write_text(json.dumps(REPORT, indent=1))
print(json.dumps(dict(G1=REPORT["G1_all_three_seeds_pass"]), indent=0))
for name, row in REPORT["runs"].items():
    v = row["natural"]["values"]
    print(name, {k: round(x, 3) for k, x in v.items()}, "pass" if row["natural"]["all_pass"] else "fail")
for name, row in REPORT["paired"].items():
    print(name, round(row["w1_minus_w0_mean_mm"], 2), [round(x, 2) for x in row["ci95"]])
