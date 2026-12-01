"""Stage 2 summary: SR vs solo-calibrated A100 GPU-hours for SuperDex, its two ablations and PPO-Sim.

GPU-hours: runs shared the A100 (MPS), so wall-clock is not a per-run cost. Each run's cost is its iteration (or
update) count times the solo seconds per iteration measured in a dedicated calibration run (CALIBRATION_JSON:
{"superdex": s_per_iteration, "ppo": s_per_update, ...}); evaluation time is excluded, as in the plan.
Plan criterion (stage 2, light global stop): at equal GPU-hours SuperDex SR is not below PPO-Sim given twice the
budget, and the final SR gap is <= 3 pp. The same test is reported for the alpha-mixing retry (the plan's fallback).

Usage: s2_report.py CALIBRATION_JSON OUT_PREFIX
"""
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

R = Path(os.environ["SUPERDEX_ROOT"])
S2 = R / "runs/stage012_20261103/s2"
cal = json.loads(Path(sys.argv[1]).read_text())
prefix = Path(sys.argv[2])
SKIP = ("time", "timing", "smoke", "calib", "superseded", "test", "diag")  # timing, smoke and calibration runs are not seeds
# --wm-steps changes only the number of world-model optimizer steps (calib_wm10: +0.003 s per iteration over SuperDex),
# so an uncalibrated "<kind>_wm10" costs its K = 1 kind plus that difference.
for k in [k for k in ("chi_inf", "no_shaping", "alpha_mix") if k in cal and "superdex_wm10" in cal]:
    cal.setdefault(k + "_wm10", cal[k] + cal["superdex_wm10"] - cal["superdex"])
curves = {}
for run in sorted(p.name for p in S2.iterdir() if p.is_dir()):
    if run.startswith("ppo_") and not run[4:].startswith(SKIP) and (S2 / run / "rank0.jsonl").exists():
        rows = [json.loads(l) for l in open(S2 / run / "rank0.jsonl")]
        ev = [(r["update"] * cal["ppo"] / 3600, r["regular"], r["strict"]) for r in rows if r["event"] == "evaluation"]
        curves[run] = dict(kind="ppo", points=ev, controls=max([r.get("controls", 0) for r in rows] + [0]),
                           by_controls=[(r["controls"], r["regular"]) for r in rows if r["event"] == "evaluation"])
    elif (S2 / run / "log.jsonl").exists() and not run.startswith(SKIP):
        rows = [json.loads(l) for l in open(S2 / run / "log.jsonl")]
        start = next(r for r in rows if r["event"] == "start")["args"]
        if start.get("compile"):
            # Compiled runs (session 751a803c): own solo calibration per configuration name cal["fast<suffix>"], WM-only
            # iterations at cal["fast<suffix>_pretrain"] when measured (else the full cost), and a world-model initialized
            # from a stage-1 checkpoint carries that checkpoint's training cost cal["wm_init_hours"][file name] up front.
            suffix = ("" if start["wm"] == "W0" else "_" + start["wm"]) + ("" if start.get("wm_width", 2048) == 2048 else f"_w{start['wm_width']}") \
                + ("" if not start.get("wm_offline_steps") else f"_off{start['wm_offline_steps']}") + ("" if start.get("wm_steps", 10) == 10 else f"_wm{start['wm_steps']}") \
                + ("" if start.get("buffer", 300) == 300 else f"_b{start['buffer']}") + ("" if start.get("imagine", 2048) == 2048 else f"_im{start['imagine']}") \
                + ("" if start.get("policy_update", "bptt") == "bptt" else "_" + start["policy_update"]) + ("" if start.get("policy_steps", 1) == 1 else f"_ps{start['policy_steps']}") + ("" if start.get("sim_steps", 2.5) == 2.5 else f"_utd{1 / start['sim_steps']:.2g}") \
                + ("" if start.get("wm_k", 8) == 8 else f"_k{start['wm_k']}") + ("" if start.get("wm_batch", 2048) == 2048 else f"_wb{start['wm_batch']}") \
                + ("" if start.get("horizon", 32) == 32 else f"_h{start['horizon']}") + ("" if start.get("pretrain_sim_steps") is None else f"_pss{start['pretrain_sim_steps']:g}") + ("_bf16" if start.get("wm_bf16") else "") + ("" if start.get("actor_lambda", 1.) == 1. else f"_al{start['actor_lambda']:g}") + ("" if not start.get("compile_mode") else "_at")
            kind = "fast" + suffix + ("_init" if start.get("wm_init") else "") + ("" if start.get("object_weight", 1.) == 1. else f"_obj{start['object_weight']:g}") \
                + ("" if not start.get("raw_start_frac") else f"_rs{start['raw_start_frac']:g}") + ("" if not start.get("start0_frac") else f"_s0{start['start0_frac']:g}") + ("" if start.get("collect_noise", .1) == .1 else f"_cn{start['collect_noise']:g}") + ("_ew" if start.get("policy_ema_warmup") else "") + ("_qall" if start.get("q_all_bins") else "") + ("" if start.get("policy_lr", 2e-4) == 2e-4 else f"_plr{start['policy_lr']:g}") + ("" if start.get("iterations", 6000) in (6000, 9000) else f"_sched{start['iterations']}")
            per = cal.get("fast" + suffix)
            if per is None:
                print("uncalibrated", run, "fast" + suffix)
                continue
            pre = cal.get("fast" + suffix + "_pretrain", per)
            # Stage-1 pretraining (its cost includes the reference-replay data), or, for in-loop offline steps alone, the
            # 0.13 h of simulation that collected the reference-replay data.
            offset = cal.get("wm_init_hours", {}).get(Path(start["wm_init"]).name, float("nan")) if start.get("wm_init") else (cal.get("offline_data_hours", .13) if start.get("wm_offline_steps") else 0.)
            npre = start.get("wm_pretrain", 0)
            cost = lambda it: offset + (min(it, npre) * pre + max(0, it - npre) * per) / 3600
            ev = [(cost(r["iteration"]), r["regular"], r["strict"]) for r in rows if r["event"] == "evaluation"]
            # In-loop offline steps replay the stage-1 train split: its simulated controls count too (1,455,850 8-step
            # windows over 63,523 episodes = 1,455,850 + 7 * 63,523 controls; s2_offline.OfflinePool).
            extra = 1455850 + 7 * 63523 if start.get("wm_offline_steps") else 0
            by_controls = [(r["controls"] + extra, r["regular"]) for r in rows if r["event"] == "evaluation"]
        else:
            kind = "alpha_mix" if start.get("alpha_mix") else "chi_inf" if start["chi"] == float("inf") else "no_shaping" if start["no_shaping"] else "superdex"
            if start.get("wm_steps", 1) > 1:
                kind += f"_wm{start['wm_steps']}"
            if start.get("wm", "W1") == "W0":
                kind += "_W0"
            ev = [(r["iteration"] * cal.get(kind, cal.get(kind.replace("_W0", ""))) / 3600, r["regular"], r["strict"]) for r in rows if r["event"] == "evaluation"]
            if start["iterations"] > 1500:  # a longer learning-rate schedule than the stage-2 budget is its own group
                kind += "_long"
        last = [r for r in rows if r["event"] == "iteration"][-1:] or [{}]
        curves[run] = dict(kind=kind, points=ev, wm=start["wm"], final_iteration=last[0].get("iteration"), J=last[0].get("J"), takeover=last[0].get("takeover"))
        if start.get("compile"):
            curves[run]["by_controls"] = by_controls
groups = defaultdict(list)
for run, c in curves.items():
    groups[c["kind"]].append(run)


def at(points, x):
    """SR of the latest evaluation not later than x GPU-hours."""
    v = [sr for h, sr, _ in points if h <= x + 1e-9]
    return v[-1] if v else 0.


summary = {}
for kind, runs in groups.items():
    finals = [curves[r]["points"][-1][1] for r in runs if curves[r]["points"]]
    budget = [curves[r]["points"][-1][0] for r in runs if curves[r]["points"]]
    summary[kind] = dict(runs=runs, final_SR_mean=float(np.mean(finals)) if finals else None, final_SR_each=finals, gpu_hours_each=budget)


def criterion(kind):
    if kind not in summary or "ppo" not in summary or summary[kind]["final_SR_mean"] is None:
        return None  # no evaluation yet
    sdx = [curves[r]["points"] for r in groups[kind]]
    ppo = [curves[r]["points"] for r in groups["ppo"]]
    grid = sorted({h for pts in sdx for h, _, _ in pts})
    worse = [h for h in grid if np.mean([at(p, h) for p in sdx]) < np.mean([at(p, h) for p in ppo]) - 1e-9]
    gap = summary["ppo"]["final_SR_mean"] - summary[kind]["final_SR_mean"]
    return dict(not_below_ppo_at_equal_gpu_hours=not worse, hours_where_below=worse, final_gap_pp=100 * gap, final_gap_within_3pp=gap <= .03,
                stage2_pass=not worse and gap <= .03)


verdict = criterion("superdex")
others = {f"verdict_{k}": criterion(k) for k in sorted(groups) if k not in ("superdex", "ppo")}


def ppo_interp(x):
    """PPO-Sim seed-mean SR at x GPU-hours, linear between its evaluations (each 0.385 h apart; the step rule `at`
    understates PPO between them). None beyond PPO's last evaluation."""
    sr = []
    for run in groups.get("ppo", []):
        h, v = zip(*[(a, b) for a, b, _ in curves[run]["points"]])
        if x > h[-1] + 1e-9:
            return None
        sr.append(float(np.interp(x, h, v)))
    return float(np.mean(sr)) if sr else None


# Every compiled run's evaluations against interpolated PPO-Sim at the same solo GPU-hours: [hours, SR, PPO, SR - PPO].
vs_ppo = {run: [[round(h, 3), round(100 * v, 1), round(100 * q, 1), round(100 * (v - q), 1)] for h, v, _ in c["points"] if h > 0 and (q := ppo_interp(h)) is not None]
          for run, c in curves.items() if c["kind"].startswith("fast")}


def ppo_at_controls(n):
    """PPO-Sim seed-mean SR after n simulated controls (linear between evaluations); None beyond its last one."""
    sr = []
    for run in groups.get("ppo", []):
        c, v = zip(*curves[run]["by_controls"])
        if n > c[-1]:
            return None
        sr.append(float(np.interp(n, c, v)))
    return float(np.mean(sr)) if sr else None


# The same at equal simulated controls (sample efficiency; secondary to the plan's equal-GPU-hours criterion): [M controls, SR, PPO, SR - PPO].
vs_ppo_controls = {run: [[round(n / 1e6, 2), round(100 * v, 1), round(100 * q, 1), round(100 * (v - q), 1)] for n, v in c["by_controls"] if n > 0 and (q := ppo_at_controls(n)) is not None]
                   for run, c in curves.items() if c["kind"].startswith("fast") and "by_controls" in c}
# Seed means of compiled kinds with >= 2 runs, at each evaluation cost reached by >= 2 of its runs (equal cost per kind; n
# says how many seeds have reached it): [hours, mean SR, min, max, PPO, mean - PPO, n].
seed_mean = {}
for kind, runs in groups.items():
    if not kind.startswith("fast") or len(runs) < 2:
        continue
    pts = [{round(h, 4): v for h, v, _ in curves[r]["points"]} for r in runs]
    common = sorted(h for h in set().union(*[set(p) for p in pts]) if sum(h in p for p in pts) >= 2)
    rows = []
    for h in common:
        vals = [p[h] for p in pts if h in p]
        q = ppo_interp(h)
        if h > 0 and q is not None:
            rows.append([h, round(100 * float(np.mean(vals)), 1), round(100 * min(vals), 1), round(100 * max(vals), 1), round(100 * q, 1), round(100 * (float(np.mean(vals)) - q), 1), len(vals)])
    seed_mean[kind] = rows
out = dict(calibration=cal, curves=curves, summary=summary, verdict=verdict, **others, vs_ppo_interp=vs_ppo, vs_ppo_controls=vs_ppo_controls, seed_mean_vs_ppo=seed_mean)
prefix.with_suffix(".json").write_text(json.dumps(out, indent=1))
print(json.dumps(dict(summary=summary, verdict=verdict, **others), indent=1))
for run, rows in sorted(vs_ppo.items()):
    print(run, " ".join(f"{h}h:{v}/{q}({d:+})" for h, v, q, d in rows))
for kind, rows in sorted(seed_mean.items()):
    print("[seed mean]", kind, " ".join(f"{h}h:{m}[{lo}-{hi}]/{q}({d:+},n={n})" for h, m, lo, hi, q, d, n in rows))
for run, rows in sorted(vs_ppo_controls.items()):
    print(run, "[controls]", " ".join(f"{n}M:{v}/{q}({d:+})" for n, v, q, d in rows))
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = dict(superdex="#2563eb", superdex_wm10="#0891b2", chi_inf="#d97706", chi_inf_wm10="#f59e0b", no_shaping="#059669",
                  no_shaping_wm10="#34d399", alpha_mix="#7c3aed", alpha_mix_wm10="#a78bfa", ppo="#6b7280", chi_inf_wm10_long="#b45309")
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for run, c in curves.items():
        if c["points"]:
            h, sr, _ = zip(*c["points"])
            ax.plot(h, 100 * np.array(sr), color=colors.get(c["kind"], "#111827"), alpha=.8, marker="o", ms=3, label=c["kind"] if run == groups[c["kind"]][0] else None)
    ax.set_xlabel("Solo A100 GPU-hours (evaluation excluded)")
    ax.set_ylabel("Probe-12 success rate (%)")
    ax.legend(frameon=False)
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(prefix.with_suffix(".png"), dpi=150)
except Exception as exc:  # the table is the deliverable; the figure is optional
    print("plot skipped:", exc)
