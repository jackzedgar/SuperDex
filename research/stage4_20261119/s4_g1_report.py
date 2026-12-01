"""G1 (full) verdict from the locked-test evaluations of the frozen fits (one group per variant x 3 seeds, final
checkpoints, no selection): the plan's thresholds, as stage012_20261103/s1_report.py applies them (8-step object position median <= 3 mm,
orientation median <= 3 deg; contact-switch P90 <= 8 mm / 8 deg; >= 80 % of 32-step windows within 15 mm).

Usage: s4_g1_report.py TEST_PARENT OUT_JSON   (TEST_PARENT: runs/a1_full_20261028/s4_g1_test)
"""
import json
import os
import sys
from pathlib import Path

R = Path(os.environ["SUPERDEX_ROOT"])
parent, out = R / sys.argv[1], Path(sys.argv[2])
rows = {}
for d in sorted(p for p in parent.iterdir() if (p / "H8_natural.json").exists()):
    h8, h32 = json.loads((d / "H8_natural.json").read_text()), json.loads((d / "H32_natural.json").read_text())
    base = h8["baselines"]["persistence"]
    r = dict(pos8_median_mm=h8["overall"]["position_median_mm"], ori8_median_deg=h8["overall"]["orientation_median_deg"],
             switch_pos8_p90_mm=h8["phases"]["switch"]["position_p90_mm"], switch_ori8_p90_deg=h8["phases"]["switch"]["orientation_p90_deg"],
             pos32_le15_fraction=h32["overall"]["position_le15mm_fraction"],
             persistence_pos8_median_mm=base["overall"]["position_median_mm"], persistence_switch_pos8_p90_mm=base["phases"]["switch"]["position_p90_mm"])
    r["G1_pass"] = dict(pos8=r["pos8_median_mm"] <= 3, ori8=r["ori8_median_deg"] <= 3, switch_pos=r["switch_pos8_p90_mm"] <= 8,
                        switch_ori=r["switch_ori8_p90_deg"] <= 8, pos32=r["pos32_le15_fraction"] >= .8)
    rows[d.name] = r
summary = {k: all(v["G1_pass"].values()) for k, v in rows.items()}
# One group per fitted variant: the run name without its seed suffix (W0_s1 -> W0, w2inc_cap8k_s3 -> w2inc_cap8k).
groups = {}
for k, v in summary.items():
    groups.setdefault(k.rsplit("_s", 1)[0], []).append(v)
out.write_text(json.dumps(dict(rows=rows, pass_per_fit=summary, g1_all_pass={g: all(v) for g, v in groups.items()},
                               seeds_per_group={g: len(v) for g, v in groups.items()}), indent=1))
print(json.dumps(dict(pass_per_fit=summary)), flush=True)
for k, v in rows.items():
    print(k, {x: (round(y, 3) if isinstance(y, float) else y) for x, y in v.items() if x != "G1_pass"}, flush=True)
