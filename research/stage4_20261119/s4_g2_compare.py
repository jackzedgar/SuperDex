"""G2 (Probe-40) SR against training GPU-h (evaluation excluded) for SuperDex runs (queue logs on pro5000-2) and PPO-Sim
runs (pro5000-1: per-update rollout + PPO seconds x world size; SR = mean over the 40 tasks of the rank evaluations).
Run on the Mac (reads both hosts over ssh). Usage: s4_g2_compare.py [SUPERDEX_PREFIX ...]   (default 20_g2_v27_p40)
"""
import json
import subprocess
import sys

import numpy as np

prefixes = sys.argv[1:] or ["20_g2_v27_p40"]


def sh(host, cmd):
    return subprocess.run(["ssh", "-o", "BatchMode=yes", host, cmd], capture_output=True, text=True, timeout=300).stdout


PPO_CODE = r'''
import glob, json, os
out = {}
for d in sorted(glob.glob(os.path.expanduser("~/superdex/runs/stage4_20261119/ppo/s4_b1_ppo_*"))):
    rows = [json.loads(l) for l in open(d + "/rank0.jsonl") if l.startswith("{")]
    world = [r for r in rows if r.get("event") == "start"][0]["world"]
    cum, gh = 0., {0: 0.}
    for r in rows:
        if r.get("event") == "update":
            cum += r["rollout_seconds"] + r["ppo_seconds"]
            gh[r["update"]] = world * cum / 3600
    pts = []
    for u in sorted({int(f.split("_")[-2]) for f in glob.glob(d + "/eval_*_rank*.json")}):
        ev = [x for f in glob.glob(d + f"/eval_{u:06d}_rank*.json") for x in json.load(open(f))]
        if len(ev) == 40 and u in gh:
            pts.append((round(gh[u], 3), round(100 * sum(x["regular"] for x in ev) / 40, 2), u))
    out[os.path.basename(d)] = pts
print(json.dumps(out))
'''
ppo = json.loads(sh("pro5000-1", f"python3 - <<'PY'\n{PPO_CODE}\nPY") or "{}")
SD_CODE = r'''
import glob, json, os, sys
out = {}
for p in sys.argv[1:]:
    for f in sorted(glob.glob(os.path.expanduser(f"~/superdex/stage4_20261119/queue/logs/{p}_s*.sh.log"))):
        ev = [json.loads(l) for l in open(f) if '"event": "evaluation"' in l]
        out[os.path.basename(f).split(".")[0]] = [(round(e["gpu_hours"], 3), round(100 * e["regular"], 2), e["iteration"]) for e in ev]
print(json.dumps(out))
'''
sd = json.loads(sh("pro5000-2", f"python3 - {' '.join(prefixes)} <<'PY'\n{SD_CODE}\nPY") or "{}")


def interp(pts, h):
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return float(np.interp(h, xs, ys)) if pts and xs[-1] >= h else None


for name, pts in ppo.items():
    print(f"PPO-Sim {name}: last {pts[-1] if pts else None}  ({len(pts)} evaluations)")
grid = [0.25, 0.5, 1, 2, 4, 6, 8, 12, 16, 20, 30, 50, 75, 100]
for p in prefixes:
    runs = {k: v for k, v in sd.items() if k.startswith(p)}
    print(f"\n== {p}: {len(runs)} seeds; last per seed:", {k[-2:]: v[-1] for k, v in runs.items() if v})
    for h in grid:
        vals = [x for x in (interp(v, h) for v in runs.values()) if x is not None]
        pv = {k: interp(v, h) for k, v in ppo.items()}
        if not vals and not any(x is not None for x in pv.values()):
            continue
        sdm = f"{np.mean(vals):5.1f} % [{min(vals):.1f}-{max(vals):.1f}, n={len(vals)}]" if vals else "      -"
        print(f"  {h:6.2f} GPU-h  SuperDex {sdm}   PPO-Sim " + "  ".join(f"{k[-6:]} {v:5.1f}" for k, v in pv.items() if v is not None))
    # GPU-h at which the SuperDex seed mean first reaches each PPO-Sim run's latest SR
    for k, v in ppo.items():
        if not v or not runs:
            continue
        target, ph = v[-1][1], v[-1][0]
        hs = sorted({x[0] for r in runs.values() for x in r})
        reach = next((h for h in hs if (lambda m: m and np.mean(m) >= target)([x for x in (interp(r, h) for r in runs.values()) if x is not None])), None)
        print(f"  PPO-Sim {k} at {ph:.1f} GPU-h: {target:.1f} %; SuperDex mean reaches it at {reach} GPU-h" + (f" ({ph / reach:.1f}x less)" if reach else ""))
