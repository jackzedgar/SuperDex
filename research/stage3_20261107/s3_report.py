"""Stage 3 (G3) report from s3_eval_all.py's evaluations.

Per fit: probe / held-out / seen error = mean over that object group of the per-object median 8-step object-position
error (balanced test windows; also orientation and the 32-step position error). Per configuration (set, variant): seed
means with a hierarchical bootstrap (seeds, then objects; 2000 draws). G3: growth = probe error(Smax) / probe error(S10)
- 1 for W1 (pass <= 25 %), held-out ratio = held-out / seen error of the W1 Smax fits (pass <= 1.5).

Usage: s3_report.py [OUT_JSON] [PREFIX]   (PREFIX: fit family, default s3_wm)
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

R = Path(os.environ["SUPERDEX_ROOT"])
S = R / "runs/stage3_20261107"
METRICS = (("H8_balanced", "position_median_mm", "pos8_mm"), ("H8_balanced", "orientation_median_deg", "ori8_deg"), ("H32_balanced", "position_median_mm", "pos32_mm"))


def per_object(path):
    d = json.loads(path.read_text())["metrics"]
    out = {name: {o: m[key] for o, m in d[h]["per_object"].items()} for h, key, name in METRICS}
    # Secondary (added before any Stage 3 result was read): most replay windows hold a resting object, so the all-window
    # median sits near persistence. Restrict to windows with hand-object contact, and express skill against persistence
    # on the same windows (per-window errors from the registered evaluator's npz).
    for horizon in (8, 32):
        z = np.load(path.parent / f"H{horizon}_balanced.npz")
        hand, objects = z["phase_hand_involved"], z["objects"]
        model, base = z["position_mm"], z["baseline_persistence_position_mm"]
        rows = {o: (np.median(model[(objects == o) & hand]), np.median(base[(objects == o) & hand])) for o in np.unique(objects) if ((objects == o) & hand).sum() >= 20}
        out[f"hand_pos{horizon}_mm"] = {o: float(m) for o, (m, b) in rows.items()}
        out[f"hand_persist{horizon}_mm"] = {o: float(b) for o, (m, b) in rows.items()}
    return out


def boot(seed_rows, rng, draws=2000):
    """seed_rows: list over seeds of {object: value}; hierarchical bootstrap of the seed-mean of object means."""
    objects = sorted(seed_rows[0])
    x = np.array([[r[o] for o in objects] for r in seed_rows])
    means = []
    for _ in range(draws):
        s = rng.integers(len(x), size=len(x))
        o = rng.integers(len(objects), size=len(objects))
        means.append(x[s][:, o].mean())
    return float(x.mean()), [float(np.quantile(means, .025)), float(np.quantile(means, .975))]


def main():
    sel = json.loads((S / "selection.json").read_text())
    rng = np.random.default_rng(3)
    groups = {}
    prefix = sys.argv[2] if len(sys.argv) > 2 else "s3_wm"
    for d in sorted((S / ("eval" if prefix == "s3_wm" else f"eval_{prefix}")).iterdir()):
        if not all((d / g / "s3_summary.json").exists() for g in ("probe", "heldout", "seen")):
            continue
        own, fit = d.name.split("_", 1)
        variant, seed = fit.rsplit("_s", 1)
        groups.setdefault((own, variant), []).append({g: per_object(d / g / "s3_summary.json") for g in ("probe", "heldout", "seen")} | dict(seed=int(seed), selected=json.loads((d / "selected.json").read_text())))
    table = {}
    for (own, variant), fits in sorted(groups.items(), key=lambda kv: (kv[0][1], int(kv[0][0][1:]))):
        row = dict(set=own, objects=len(sel["sets"][own]), variant=variant, seeds=sorted(f["seed"] for f in fits), selected_updates=[f["selected"]["update"] for f in fits])
        for g in ("probe", "heldout", "seen"):
            for name in [m[2] for m in METRICS] + ["hand_pos8_mm", "hand_persist8_mm", "hand_pos32_mm", "hand_persist32_mm"]:
                common = set.intersection(*(set(f[g][name]) for f in fits))  # objects with enough hand windows in every fit
                row[f"{g}_{name}"], row[f"{g}_{name}_ci95"] = boot([{o: f[g][name][o] for o in common} for f in fits], rng)
            for h in (8, 32):  # skill against persistence on the same hand-contact windows, as a ratio of object means
                row[f"{g}_hand_skill{h}"] = 1 - row[f"{g}_hand_pos{h}_mm"] / row[f"{g}_hand_persist{h}_mm"]
        table[f"{variant}_{own}"] = row
    sets = sorted(sel["sets"], key=lambda k: int(k[1:]))
    smax = sets[-1]
    verdict = {}
    base = min({v for _, v in groups}, key=len)  # the plain variant of the family (W1, or W1 with the family's fixes)
    a, b = table.get(f"{base}_{sets[0]}"), table.get(f"{base}_{smax}")
    if a and b:
        growth = b["probe_pos8_mm"] / a["probe_pos8_mm"] - 1
        ratio = b["heldout_pos8_mm"] / b["seen_pos8_mm"]
        verdict = dict(probe_growth=growth, probe_growth_pass=growth <= .25, heldout_ratio=ratio, heldout_ratio_pass=ratio <= 1.5,
                       g3=("pass" if growth <= .25 and ratio <= 1.5 else "partial" if growth <= .6 and ratio <= 2.5 else "fail"),
                       secondary_hand_probe_growth=b["probe_hand_pos8_mm"] / a["probe_hand_pos8_mm"] - 1,
                       secondary_hand_heldout_ratio=b["heldout_hand_pos8_mm"] / b["seen_hand_pos8_mm"])
        for g in ("probe", "heldout"):  # paired per object, seed means
            fa = [f for f in groups[(sets[0], base)]]
            fb = [f for f in groups[(smax, base)]]
            objs = sorted(fa[0][g]["pos8_mm"])
            da = np.array([np.mean([f[g]["pos8_mm"][o] for f in fa]) for o in objs])
            db = np.array([np.mean([f[g]["pos8_mm"][o] for f in fb]) for o in objs])
            verdict[f"{g}_objects_better_at_{smax}"] = f"{int((db < da).sum())} / {len(objs)}"
    out = dict(selection_summary=sel["summary"], table=table, verdict=verdict)
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else S / "s3_report.json"
    path.write_text(json.dumps(out, indent=1))
    for k, r in table.items():
        print(f"{k:14s} n_obj {r['objects']:3d} seeds {r['seeds']}  probe {r['probe_pos8_mm']:.2f} {np.round(r['probe_pos8_mm_ci95'], 2)}  heldout {r['heldout_pos8_mm']:.2f} {np.round(r['heldout_pos8_mm_ci95'], 2)}  seen {r['seen_pos8_mm']:.2f}  | ori8 probe {r['probe_ori8_deg']:.2f} heldout {r['heldout_ori8_deg']:.2f} | pos32 probe {r['probe_pos32_mm']:.1f} heldout {r['heldout_pos32_mm']:.1f}")
        print(f"{'':14s} hand-contact windows: pos8 probe {r['probe_hand_pos8_mm']:.2f} heldout {r['heldout_hand_pos8_mm']:.2f} seen {r['seen_hand_pos8_mm']:.2f} | skill vs persistence probe {r['probe_hand_skill8']:.3f} heldout {r['heldout_hand_skill8']:.3f} | pos32 probe {r['probe_hand_pos32_mm']:.1f} heldout {r['heldout_hand_pos32_mm']:.1f}")
    print(json.dumps(verdict))


if __name__ == "__main__":
    main()
