"""Stage-2 curves on one pro5000 host (session 751a803c), solo GPU-h on the RTX PRO 5000, same accounting as s2_report.py:
every run is alone on its GPU, so its own log gives its solo cost (from 2026-11-08 ~18:30 another user shares the pro5000-1
GPUs; pro_compare.py then charges every seed its configuration's solo rate).
  - SuperDex: offline-data charge (3.0 M collected controls / the stage-0 pooled throughput of this GPU) + WM-only rate x
    min(it, P) + full rate x (it - P); rates from the run's own iteration log, iterations >= 20 (compile excluded).
  - PPO-Sim: update x median solo seconds per update (rollout + PPO update) from its log.
Evaluation time is excluded. Prints one JSON object {run: {kind, cost, points: [[gpu_h, SR, iteration], ...]}}.

Usage: pro_curves.py [RUN_PREFIX ...]   (default: fastwide_ and ppo_pro_)
"""
import json
import os
import statistics
import sys
from pathlib import Path

R = Path(os.environ.get("SUPERDEX_ROOT", Path.home() / "superdex"))
S2 = R / "runs/stage012_20261103/s2"
bench = [json.loads(l) for l in open(R / "runs/stage012_20261103/pro_bench.jsonl")] if (R / "runs/stage012_20261103/pro_bench.jsonl").exists() else []
OFFLINE_H = 3.0e6 / (bench[0]["env_controls_per_second"] if bench else 10947) / 3600
prefixes = sys.argv[1:] or ["fastwide_", "ppo_pro_"]
out = {}
for run in sorted(p.name for p in S2.iterdir() if any(p.name.startswith(x) for x in prefixes) and "pro" in p.name):
    d = S2 / run
    if (d / "rank0.jsonl").exists():
        rows = [json.loads(l) for l in open(d / "rank0.jsonl")]
        ups = [r for r in rows if r["event"] == "update"]
        if not ups:
            continue
        sec = statistics.median(r["rollout_seconds"] + r["ppo_seconds"] for r in ups)
        pts = [[r["update"] * sec / 3600, 100 * r["regular"], r["update"]] for r in rows if r["event"] == "evaluation"]
        out[run] = dict(kind="ppo", cost=dict(s_per_update=sec, updates=ups[-1]["update"]), points=pts)
        continue
    if not (d / "log.jsonl").exists():
        continue
    rows = [json.loads(l) for l in open(d / "log.jsonl")]
    start = next(r for r in rows if r["event"] == "start")["args"]
    P = start.get("wm_pretrain", 0)
    it = [r for r in rows if r["event"] == "iteration" and r["iteration"] >= 20]

    def rate(lo, hi=None):
        x = [r for r in it if r["iteration"] >= lo and (hi is None or r["iteration"] <= hi)]
        if len(x) < 2:
            return None
        # Per logged interval, dropping those over 3x the median: they span a pause (runs frozen with SIGSTOP on 2026-11-09).
        d = [(b["gpu_hours"] - a["gpu_hours"], b["iteration"] - a["iteration"]) for a, b in zip(x, x[1:]) if b["iteration"] > a["iteration"]]
        m = statistics.median(h / i for h, i in d)
        d = [(h, i) for h, i in d if h / i <= 3 * m]
        return 3600 * sum(h for h, _ in d) / sum(i for _, i in d)

    pre, full = rate(20, P), rate(P + 20)
    if full is None:
        continue
    pre = pre or full
    offline = OFFLINE_H if start.get("wm_offline") else 0.

    def hours(i):
        return offline + (min(i, P) * pre + max(0, i - P) * full) / 3600

    pts = [[hours(r["iteration"]), 100 * r["regular"], r["iteration"]] for r in rows if r["event"] == "evaluation" and r["iteration"] % 300 == 0]
    out[run] = dict(kind="superdex", cost=dict(s_per_it_pretrain=pre, s_per_it=full, offline_h=offline, pretrain_iterations=P, iteration=it[-1]["iteration"] if it else 0), points=pts)
print(json.dumps(out))
