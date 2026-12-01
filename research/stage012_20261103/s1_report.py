"""Stage 1 verdict (D1): world-model predictability and model-gradient alignment on Probe-12 reference replay.

Criteria from the plan's stage-1 row: G1 error thresholds (8-step object position median <= 3 mm and orientation
<= 3 deg; switch P90 <= 8 mm / 8 deg; >= 80 % of 32-step windows within 15 mm) and the G2 gradient thresholds read at
H = 16 (corrected-cosine median >= 0.5 overall, >= 0.3 at contact switches). Natural windows, locked test split for
errors; development split for gradients (as DexGradScope specifies).

Usage: s1_report.py TEST_RUN_PARENT GRADSCOPE_JSON OUT_JSON
"""
import json
import os
import sys
from pathlib import Path

R = Path(os.environ["SUPERDEX_ROOT"])
test_parent, gs_path, out_path = R / sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
rows = {}
for d in sorted(p for p in test_parent.iterdir() if p.is_dir() and (p / "H8_natural.json").exists()):
    h8 = json.loads((d / "H8_natural.json").read_text())
    h32 = json.loads((d / "H32_natural.json").read_text())
    base8 = h8["baselines"]["persistence"]["overall"]
    rows[d.name] = dict(
        pos8_median_mm=h8["overall"]["position_median_mm"], ori8_median_deg=h8["overall"]["orientation_median_deg"],
        switch_pos8_p90_mm=h8["phases"]["switch"]["position_p90_mm"], switch_ori8_p90_deg=h8["phases"]["switch"]["orientation_p90_deg"],
        pos32_le15_fraction=h32["overall"]["position_le15mm_fraction"],
        persistence_pos8_median_mm=base8["position_median_mm"], persistence_switch_pos8_p90_mm=h8["baselines"]["persistence"]["phases"]["switch"]["position_p90_mm"],
        persistence_pos32_le15_fraction=h32["baselines"]["persistence"]["overall"]["position_le15mm_fraction"],
        by_phase8={k: v["position_median_mm"] for k, v in h8["exclusive_phases"].items()},
        by_stratum8={k: v["position_median_mm"] for k, v in h8["per_stratum"].items()})
    r = rows[d.name]
    r["G1_pass"] = dict(pos8=r["pos8_median_mm"] <= 3, ori8=r["ori8_median_deg"] <= 3, switch_pos=r["switch_pos8_p90_mm"] <= 8, switch_ori=r["switch_ori8_p90_deg"] <= 8, pos32=r["pos32_le15_fraction"] >= .8)

gs = json.loads(gs_path.read_text())
grad = {}
for name, s in gs["summary"].items():
    p = s["phases"]
    grad[name] = {f"H{h}": dict(all=p[f"H{h}/all"]["cos_star_median"], switch=p[f"H{h}/switch"]["cos_star_median"], **{ph: p[f"H{h}/{ph}"]["cos_star_median"] for ph in ["free", "onset", "sustained", "break_contact", "slip"]}) for h in (8, 16, 32)}
    grad[name]["excluded_r_below_0_1"] = s["excluded_r_below_0_1"]
    grad[name]["pass_H16"] = (p["H16/all"]["cos_star_median"] or -1) >= .5 and (p["H16/switch"]["cos_star_median"] or -1) >= .3

a1 = {k: all(v["G1_pass"].values()) for k, v in rows.items()}
a2 = {k: v["pass_H16"] for k, v in grad.items()}
verdict = dict(
    A1_predictable_any_model=any(a1.values()), A1_by_model=a1,
    gradient_aligned_any_model=any(a2.values()), gradient_by_model=a2,
    D1="pass" if any(a1[k] and a2.get(k, False) for k in a1) else "fail",
    plan_on_fail="Partial: at most two revision rounds. Fail: simulator-forward + model-backward, or predict the hand only; "
                 "gradients misaligned: try W2, otherwise write the analysis paper from stage 1 and do not enter stage 2.")
out = dict(errors_test_natural=rows, gradients_development=grad, gradscope_settings=gs["settings"], sim_noise_floor=gs["sim_noise_floor_std_median"], verdict=verdict)
out_path.write_text(json.dumps(out, indent=1))
print(json.dumps(verdict, indent=1))
for k, v in rows.items():
    print(k, {x: round(y, 3) if isinstance(y, float) else y for x, y in v.items() if not isinstance(y, dict)})
for k, v in grad.items():
    print(k, json.dumps(v))
