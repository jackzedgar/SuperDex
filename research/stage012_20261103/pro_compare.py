"""Combine pro_curves.py from both pro5000 hosts (run on the Mac): seed means per configuration against PPO-Sim at equal solo
RTX PRO 5000 GPU-h. PPO-Sim is linearly interpolated per seed and averaged over the seeds that reach each point; a
configuration's mean uses the seeds that reach the point. Writes pro_compare.json next to this file.

Usage: pro_compare.py [GRID_STEP_H]
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

step = float(sys.argv[1]) if len(sys.argv) > 1 else .1
runs = {}
for host in ("pro5000-1", "pro5000-2"):
    out = subprocess.run(["ssh", "-o", "BatchMode=yes", host, "cd ~/superdex && .venv-mjw/bin/python stage012_20261103/pro_curves.py"],
                         capture_output=True, text=True, timeout=300).stdout
    for k, v in json.loads(out or "{}").items():
        runs[f"{k}@{host}"] = v
groups = {}
for k, v in runs.items():
    groups.setdefault(re.sub(r"_s\d+@.*$", "", k), []).append(v)
# From 2026-11-08 ~18:30 another user's jobs share the pro5000-1 GPUs, so a run's own log no longer gives its solo cost. Every seed
# of a configuration does the same work per iteration: charge all of them the configuration's solo rate, the median over seeds
# within 3 % of its fastest seed (unshared GPUs), and re-place each evaluation at that cost.
solo = {}
for g, vs in groups.items():
    sd = [v for v in vs if v["kind"] == "superdex"]
    if not sd:
        continue
    rate = {}
    for key in ("s_per_it", "s_per_it_pretrain"):
        r = [v["cost"][key] for v in sd]
        rate[key] = float(np.median([x for x in r if x <= 1.03 * min(r)]))
    solo[g] = rate
    for v in sd:
        c = v["cost"]
        c["shared"] = c["s_per_it"] > 1.03 * rate["s_per_it"]
        P = round(c["pretrain_iterations"])
        v["points"] = [[c["offline_h"] + (min(i, P) * rate["s_per_it_pretrain"] + max(0, i - P) * rate["s_per_it"]) / 3600, sr, i]
                       for _, sr, i in v["points"]]


def interp(points, h):
    p = sorted(points)
    if not p or h < p[0][0] or h > p[-1][0]:
        return None
    return float(np.interp(h, [x[0] for x in p], [x[1] for x in p]))


# PPO-Sim seeds count once they have finished their 470 updates (a running seed's last evaluation is not its end of budget).
ppo = [v for v in groups.pop("ppo_pro", []) if v["cost"]["updates"] >= 470]
top = max([max(x[0] for x in v["points"]) for vs in groups.values() for v in vs if v["points"]] + [0])
grid = np.round(np.arange(step, top + 1e-9, step), 3)
table = {}
for g, vs in sorted(groups.items()):
    rows = []
    for h in grid:
        s = [y for y in (interp(v["points"], h) for v in vs) if y is not None]
        q = [y for y in (interp(v["points"], h) for v in ppo) if y is not None]
        if len(s) >= 2 and q:
            rows.append(dict(h=float(h), sr=round(float(np.mean(s)), 1), lo=round(min(s), 1), hi=round(max(s), 1), n=len(s),
                             ppo=round(float(np.mean(q)), 1), ppo_n=len(q), gap=round(float(np.mean(s) - np.mean(q)), 1)))
    table[g] = rows
ppo_best = max([max(x[1] for x in v["points"]) for v in ppo if v["points"]] + [0])
# PPO-Sim's end of budget: its last evaluation, seed mean; for each configuration the first GPU-h (0.01 h grid, >= 2 seeds)
# where its seed mean reaches that SR, and its seed mean at the PPO-Sim end point.
ppo_end_h = float(np.mean([max(x[0] for x in v["points"]) for v in ppo])) if ppo else 0.
ppo_end = float(np.mean([max(v["points"])[1] for v in ppo])) if ppo else 0.
fine = np.round(np.arange(.01, top + 1e-9, .01), 3)
reach = {}
for g, vs in sorted(groups.items()):
    hit = next((float(h) for h in fine if len(s := [y for y in (interp(v["points"], h) for v in vs) if y is not None]) >= 2 and np.mean(s) >= ppo_end), None)
    at_end = [y for y in (interp(v["points"], ppo_end_h) for v in vs) if y is not None]
    reach[g] = dict(h_to_ppo_end=hit, speedup=round(ppo_end_h / hit, 2) if hit else None,
                    sr_at_ppo_end=round(float(np.mean(at_end)), 1) if len(at_end) >= 2 else None, n_at_ppo_end=len(at_end))
summary = dict(seeds={g: len(v) for g, v in groups.items()}, ppo_seeds=len(ppo), ppo_points={k: v["points"] for k, v in runs.items() if v["kind"] == "ppo"},
               points={k: v["points"] for k, v in runs.items() if v["kind"] == "superdex"}, solo=solo,
               costs={k: v["cost"] for k, v in runs.items()}, table=table, ppo_end=dict(h=round(ppo_end_h, 3), sr=round(ppo_end, 1)), reach=reach)
Path(__file__).with_name("pro_compare.json").write_text(json.dumps(summary, indent=1))
for g, rows in table.items():
    print(f"== {g} ({len(groups[g])} seeds)  vs PPO-Sim ({len(ppo)} seeds)")
    for r in rows:
        print(f"  {r['h']:5.2f} h  {r['sr']:5.1f} % [{r['lo']:.1f}-{r['hi']:.1f}, n={r['n']}]  PPO {r['ppo']:5.1f} % (n={r['ppo_n']})  gap {r['gap']:+5.1f}")
print(f"== PPO-Sim end (last evaluation, {len(ppo)} seeds): {ppo_end:.1f} % at {ppo_end_h:.2f} h")
for g, r in reach.items():
    print(f"  {g}: reaches it at {r['h_to_ppo_end']} h ({r['speedup']}x less), {r['sr_at_ppo_end']} % at {ppo_end_h:.2f} h (n={r['n_at_ppo_end']})")
