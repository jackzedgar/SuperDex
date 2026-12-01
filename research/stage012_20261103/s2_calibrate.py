"""Solo A100 seconds per training iteration from the calib_* runs: train-time delta (evaluation excluded) between the
logged iteration 20 and the last logged iteration, so periodic work (alpha re-estimation) is included.

Compiled configurations (calib_fast*, session 751a803c) are calibrated with a world-model-only phase first
(--wm-pretrain P): "<key>_pretrain" is the rate over iterations 20..P, "<key>" the rate from P + 20 on. Keys already in
OUT_JSON that this script does not compute (e.g. wm_init_hours) are kept.

Usage: s2_calibrate.py OUT_JSON   (PPO: 23.1 s per update, measured solo before the runs)
"""
import json
import os
import sys
from pathlib import Path

S2 = Path(os.environ.get("SUPERDEX_ROOT", ".")) / "runs/stage012_20261103/s2"
out_path = Path(sys.argv[1])
out = json.loads(out_path.read_text()) if out_path.exists() else {}


def rate(rows, lo, hi=None):
    it = [r for r in rows if r["event"] == "iteration" and r["iteration"] >= lo and (hi is None or r["iteration"] <= hi)]
    if len(it) < 2:
        return None
    return 3600 * (it[-1]["gpu_hours"] - it[0]["gpu_hours"]) / (it[-1]["iteration"] - it[0]["iteration"])


for key, run in [("superdex", "calib_superdex"), ("chi_inf", "calib_chiinf"), ("no_shaping", "calib_noshape"), ("alpha_mix", "calib_alpha"), ("superdex_wm10", "calib_wm10")]:
    path = S2 / run / "log.jsonl"
    if path.exists():
        value = rate([json.loads(l) for l in open(path)], 20)
        if value is not None:
            out[key] = value
for path in sorted(S2.glob("calib_fast*/log.jsonl")):
    key = path.parent.name[len("calib_"):]
    rows = [json.loads(l) for l in open(path)]
    pre = next(r for r in rows if r["event"] == "start")["args"].get("wm_pretrain", 0)
    if pre >= 40:
        value = rate(rows, 20, pre)
        if value is not None:
            out[key + "_pretrain"] = value
    value = rate(rows, pre + 20)
    if value is not None:
        out[key] = value
out["ppo"] = 23.1  # rollout 20.9 s + update 2.2 s
out_path.write_text(json.dumps(out, indent=1))
print(json.dumps(out))
