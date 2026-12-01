"""Stage 4 E-series report (plan: 指标, 实验矩阵, 决策点 D3 / D4), from the common evaluator's files and the training logs.
Fixed before any E-series result is read:
  - every (set, method) cell: per seed the s4_eval.py summary on each scored split (train / L2 / L3 ...), mean and sample sd
    over seeds of SR, strict SR, CVaR10, FastFail; training GPU-h (evaluation excluded);
  - GPU-h counts collection: SuperDex runs that read reference-replay data are charged the collection jobs' GPU-h
    (13_collect_full_*, queue log start / end x 1 GPU) pro rata to their number of training trajectories; PPO-Sim (B1-B3)
    GPU-h = (rollout + PPO seconds) x world size from rank0.jsonl; SuperDex / B5 / PPO-WM from log.jsonl gpu_hours;
  - E2 (scale) and D3: at 500 trajectories, SR gap to B3 <= 2 pp (final train-split SR, 50 rollouts) and SuperDex GPU-h
    <= B3 GPU-h / 5; also the matched-SR GPU-h ratio on the in-training evaluation curves (first crossing of B3's final
    curve SR, linear interpolation), as G2 criterion 1;
  - E3 and D4: L2 / L3 SR per E2 cell; novelty curve = per-trajectory SR (pooled over seeds) in 5 novelty quintile bins of
    L2 + L3 (novelty.json, s4_novelty.py) and the least-squares slope of SR on novelty; D4: L3 SR of SuperDex at all
    trajectories trails B3 at all trajectories by <= 5 pp;
  - E4: GPU-h to 80 % in-training SR (first crossing; None if never) per seed; added 2026-11-28 (no WM + policy seed
    reaches 80 %; set before the policy-only / scratch / B3 arms ran): GPU-h to 50 % and final SR, per (set, method);
  - E5: FastFail, CVaR10 and the forgetting index (mean over training tasks of max-so-far minus final in-training
    per-task SR) per scheme x scale;
  - E8: per hand (Wuji = E2 e2_20 runs) SR on the 19 common tasks (sets/e8_wuji.json), SuperDex and B3;
  - E9: SuperDex at all trajectories, all 1,944 = train + L2 + L3, per-trajectory SR pooled over seeds: deciles, share of
    trajectories at 0 / 100 %, SR by stratum and by source dataset, and the failure breakdown of unsuccessful rollouts
    (early termination by phase of the reference: first 25 % / middle / last 25 %; or completed over a threshold: object
    position 3 cm, object rotation 30 deg, joints 8 cm, fingertips 6 cm on the time-averaged end errors).
Usage (pro5000-2, CPU): python3 s4_e_report.py [--out runs/stage4_20261119/e_report.json]   (prints the tables)
"""
import argparse
import glob
import json
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

S = Path("runs/stage4_20261119")
S2 = Path("runs/stage012_20261103/s2")
NAME = re.compile(r"^s4_(?P<set>.+?)_(?P<method>superdex|ppowm|b5|b1|b2|b3)(?:_w1)?_s(?P<seed>\d+)_(?P<split>[A-Za-z0-9]+)\.json$")
METRICS = ("sr", "strict_sr", "cvar10", "fastfail")


def ms(x):
    x = [v for v in x if v is not None]
    if not x:
        return None
    return dict(mean=round(float(np.mean(x)), 2), sd=round(float(np.std(x, ddof=1)), 2) if len(x) > 1 else None, n=len(x))


def collection_cost():
    """GPU-h of the reference-replay collection jobs per collected trajectory."""
    log = Path("stage4_20261119/queue/worker.log").read_text().splitlines()
    t0, total = {}, 0.
    for line in log:
        m = re.match(r"^(\S+) gpu (\d+) (start|end) (13_collect_full_\d+)\.sh", line)
        if m:
            t = datetime.fromisoformat(m[1])
            if m[3] == "start":
                t0[m[4]] = t
            elif m[4] in t0:
                total += (t - t0.pop(m[4])).total_seconds() / 3600
    sel = json.loads((S / "sets/collect.json").read_text())
    n = sum(len(v) for v in sel["dataset_tasks"].values())
    return total / max(n, 1), total, n


def superdex_curve(run):
    p = S2 / run / "log.jsonl"
    if not p.exists():
        return None
    rows = [json.loads(x) for x in p.open() if x.startswith("{")]
    ev = [r for r in rows if r.get("event") == "evaluation"]
    gh = max([r.get("gpu_hours", 0) for r in rows if "gpu_hours" in r] or [0])
    start = next((r for r in rows if r.get("event") == "start"), {})
    offline = bool(start.get("args", {}).get("wm_offline"))
    return dict(gpu_hours=gh, offline=offline, curve=[(r["gpu_hours"], 100 * r["regular"]) for r in ev],
                per_task=[r.get("per_task") or {} for r in ev], ntasks=len(start.get("tasks", [])))


def ppo_curve(run):
    d = S / "ppo" / run
    p = d / "rank0.jsonl"
    if not p.exists():
        return None
    rows = [json.loads(x) for x in p.open() if x.startswith("{")]
    world = next(r for r in rows if r.get("event") == "start")["world"]
    cum, gh = 0., {0: 0.}
    for r in rows:
        if r.get("event") == "update":
            cum += r["rollout_seconds"] + r["ppo_seconds"]
            gh[r["update"]] = world * cum / 3600
    curve, per_task = [], []
    for u in sorted({int(Path(f).stem.split("_")[1]) for f in glob.glob(str(d / "eval_*_rank*.json"))}):
        ev = [x for f in glob.glob(str(d / f"eval_{u:06d}_rank*.json")) for x in json.load(open(f))]
        if ev and u in gh:
            curve.append((gh[u], 100 * float(np.mean([x["regular"] for x in ev]))))
            per_task.append({x.get("task", str(i)): float(x["regular"]) for i, x in enumerate(ev)})
    return dict(gpu_hours=max(gh.values()), offline=False, curve=curve, per_task=per_task, ntasks=None)


def first_crossing(curve, target):
    prev = (0., 0.)
    for g, s in curve:
        if s >= target:
            g0, s0 = prev
            return g0 + (g - g0) * (target - s0) / (s - s0) if s > s0 else g
        prev = (g, s)
    return None


def forgetting(per_task):
    if len(per_task) < 2:
        return None
    tasks = set(per_task[-1])
    best = {t: max(p.get(t, 0.) for p in per_task) for t in tasks}
    return round(100 * float(np.mean([best[t] - per_task[-1][t] for t in tasks])), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(S / "e_report.json"))
    a = ap.parse_args()
    per_traj_collect, collect_total, ncollect = collection_cost()
    cells = defaultdict(lambda: defaultdict(dict))  # (set, method) -> seed -> split -> eval file content
    for f in sorted(glob.glob(str(S / "eval/s4_*.json"))):
        m = NAME.match(Path(f).name)
        if m:
            cells[(m["set"], m["method"])][int(m["seed"])][m["split"]] = json.load(open(f))
    runs = {}
    for (st, meth), seeds in cells.items():
        for s in seeds:
            run = f"s4_{st}_{meth}_w1_s{s}" if meth in ("b1", "b2", "b3") else f"s4_{st}_{meth}_s{s}"
            c = ppo_curve(run) if meth in ("b1", "b2", "b3") else superdex_curve(run)
            if c and c["offline"]:
                c["gpu_hours_total"] = c["gpu_hours"] + per_traj_collect * (c["ntasks"] or 0)
            elif c:
                c["gpu_hours_total"] = c["gpu_hours"]
            runs[(st, meth, s)] = c
    report = dict(rule=__doc__, collection=dict(gpu_hours=round(collect_total, 2), trajectories=ncollect,
                                                gpu_hours_per_trajectory=round(per_traj_collect, 5)), cells={})
    print(f"collection: {collect_total:.1f} GPU-h for {ncollect} trajectories ({per_traj_collect * 1000:.2f} GPU-h per 1000)")
    print(f"{'set':<22}{'method':<9}{'split':<7}{'n':>3} {'SR':>13} {'strict':>13} {'CVaR10':>13} {'FastFail':>13} {'GPU-h':>13}")
    for (st, meth), seeds in sorted(cells.items()):
        splits = sorted({sp for d in seeds.values() for sp in d}, key=lambda x: (x != "train", x))
        cell = {}
        gh = ms([runs[(st, meth, s)]["gpu_hours_total"] for s in seeds if runs.get((st, meth, s))])
        for sp in splits:
            vals = {k: ms([seeds[s][sp]["summary"][k] for s in seeds if sp in seeds[s]]) for k in METRICS}
            cell[sp] = vals
            fmt = lambda v: f"{v['mean']:6.2f}+-{v['sd'] if v['sd'] is not None else 0:5.2f}" if v else " " * 13
            print(f"{st:<22}{meth:<9}{sp:<7}{vals['sr']['n']:>3} {fmt(vals['sr'])} {fmt(vals['strict_sr'])} {fmt(vals['cvar10'])} "
                  f"{fmt(vals['fastfail'])} {fmt(gh)}")
        cell["gpu_hours"] = gh
        cell["forgetting"] = ms([forgetting(runs[(st, meth, s)]["per_task"]) for s in seeds if runs.get((st, meth, s))])
        report["cells"][f"{st}|{meth}"] = cell

    def final(st, meth, sp="train"):
        c = report["cells"].get(f"{st}|{meth}", {}).get(sp)
        return c["sr"]["mean"] if c and c["sr"] else None

    # E2 scale curve and D3
    e2 = {}
    for n in ("20", "50", "200", "500", "all"):
        st = f"e2_{n}"
        sd_, b3 = final(st, "superdex"), final(st, "b3")
        row = dict(superdex=sd_, b3=b3, b5=final(st, "b5"))
        gs, gb = report["cells"].get(f"{st}|superdex", {}).get("gpu_hours"), report["cells"].get(f"{st}|b3", {}).get("gpu_hours")
        if gs and gb:
            row["gpu_hours_ratio_b3_over_superdex"] = round(gb["mean"] / gs["mean"], 2)
        b3_curves = [runs[k]["curve"] for k in runs if k[0] == st and k[1] == "b3" and runs[k] and runs[k]["curve"]]
        sd_curves = [runs[k]["curve"] for k in runs if k[0] == st and k[1] == "superdex" and runs[k] and runs[k]["curve"]]
        if b3_curves and sd_curves:
            target = float(np.mean([c[-1][1] for c in b3_curves]))
            g_b3 = float(np.mean([c[-1][0] for c in b3_curves]))
            g_sd = [first_crossing(c, target) for c in sd_curves]
            row["matched_sr"] = dict(target=round(target, 2), b3_gpu_hours=round(g_b3, 2),
                                     superdex_gpu_hours=[None if g is None else round(g, 2) for g in g_sd])
        e2[n] = row
    report["e2"] = e2
    d3 = e2.get("500", {})
    if d3.get("superdex") is not None and d3.get("b3") is not None and d3.get("gpu_hours_ratio_b3_over_superdex"):
        report["D3"] = dict(sr_gap_pp=round(d3["b3"] - d3["superdex"], 2), gpu_ratio=d3["gpu_hours_ratio_b3_over_superdex"],
                            passed=bool(d3["b3"] - d3["superdex"] <= 2 and d3["gpu_hours_ratio_b3_over_superdex"] >= 5))
    # 2026-11-28: D3 retest at B3-500's measured cost (~87 GPU-h at update 6,000 vs the ~124 projected on 11-25 when the
    # E2-500 budget was set): set e2_500d3 = the E2-500 SuperDex configuration with --iterations 11000 --max-gpu-hours 12.5,
    # 5 seeds, same rule against the same B3-500 cell. The D3 line above (14,000-iteration runs) is kept as it is.
    sd_b, gs_b = final("e2_500d3", "superdex"), report["cells"].get("e2_500d3|superdex", {}).get("gpu_hours")
    gb = report["cells"].get("e2_500|b3", {}).get("gpu_hours")
    if sd_b is not None and d3.get("b3") is not None and gs_b and gb:
        ratio = round(gb["mean"] / gs_b["mean"], 2)
        report["D3_budget"] = dict(superdex=sd_b, b3=d3["b3"], sr_gap_pp=round(d3["b3"] - sd_b, 2), gpu_hours=gs_b["mean"],
                                   b3_gpu_hours=gb["mean"], gpu_ratio=ratio, passed=bool(d3["b3"] - sd_b <= 2 and ratio >= 5))
    print("E2:", json.dumps(e2))
    print("D3:", report.get("D3"))
    print("D3 (e2_500d3, budget at measured B3 cost):", report.get("D3_budget"))
    # 2026-11-30: SuperDex with failure-rate starts (E5's best scheme at >= 50 trajectories; mk_fr.sh, one change
    # --start-scheme failure_rate): e2_500fr = the e2_500d3 job, e2_allfr = the E2-all job; each against the same B3 cell
    # with the D3 / D4 rules. The method's rows above (capped-mixture starts) are unchanged.
    fr = {}
    for st, ref in (("e2_500fr", "e2_500"), ("e2_allfr", "e2_all")):
        sd_f = final(st, "superdex")
        if sd_f is None:
            continue
        g, gb = report["cells"].get(f"{st}|superdex", {}).get("gpu_hours"), report["cells"].get(f"{ref}|b3", {}).get("gpu_hours")
        row = dict(superdex=sd_f, b3=final(ref, "b3"), gpu_hours=g["mean"] if g else None, b3_gpu_hours=gb["mean"] if gb else None,
                   L2=final(st, "superdex", "L2"), L3=final(st, "superdex", "L3"), b3_L3=final(ref, "b3", "L3"))
        if row["b3"] is not None and g and gb:
            row.update(sr_gap_pp=round(row["b3"] - sd_f, 2), gpu_ratio=round(gb["mean"] / g["mean"], 2))
        if row["L3"] is not None and row["b3_L3"] is not None:
            row["l3_gap_pp"] = round(row["b3_L3"] - row["L3"], 2)
        fr[st] = row
    report["fr"] = fr
    print("FR (failure-rate starts):", json.dumps(fr))

    # E3 novelty curves and D4
    nov = json.loads((S / "novelty.json").read_text())["novelty"] if (S / "novelty.json").exists() else {}
    held = [t for t in nov if nov[t]["split"] in ("l2", "l3")]
    if held:
        edges = np.quantile([nov[t]["novelty"] for t in held], np.linspace(0, 1, 6))
        e3 = {}
        for (st, meth), seeds in cells.items():
            if not st.startswith("e2_"):
                continue
            sr = defaultdict(list)
            for s in seeds:
                for sp in ("L2", "L3"):
                    for r in seeds[s].get(sp, {}).get("records", []):
                        sr[r["task"]].append(float(np.mean(r["regular"])))
            if not sr:
                continue
            xs = np.array([nov[t]["novelty"] for t in sr if t in nov])
            ys = np.array([100 * np.mean(sr[t]) for t in sr if t in nov])
            b = np.clip(np.searchsorted(edges, xs, side="right") - 1, 0, 4)
            e3[f"{st}|{meth}"] = dict(bins=[dict(lo=round(float(edges[k]), 3), hi=round(float(edges[k + 1]), 3), n=int((b == k).sum()),
                                                 sr=round(float(ys[b == k].mean()), 2) if (b == k).any() else None) for k in range(5)],
                                      slope_pp_per_unit=round(float(np.polyfit(xs, ys, 1)[0]), 2) if len(xs) > 2 else None,
                                      L2=final(st, meth, "L2"), L3=final(st, meth, "L3"))
        report["e3"] = e3
        print("E3:", json.dumps(e3))
    l3s, l3b = final("e2_all", "superdex", "L3"), final("e2_all", "b3", "L3")
    if l3s is not None and l3b is not None:
        report["D4"] = dict(l3_superdex=l3s, l3_b3=l3b, gap_pp=round(l3b - l3s, 2), passed=bool(l3b - l3s <= 5))
    print("D4:", report.get("D4"))

    # E4: GPU-h to 80 % in-training SR (plan). 2026-11-28, set when only WM + policy fine-tuning seeds 1-3 had finished
    # (their in-training SR plateaus at 55-58 % on the 20 E4 trajectories, so no seed reaches 80 %) and before any
    # policy-only, scratch or B3 run had started: GPU-h to 50 % is reported next to it, with each arm's final SR.
    # Arms are grouped by (set, method) so B3's fine-tune / scratch runs (39_e4_*_b3_*) are separate rows.
    e4 = {}
    for k, c in runs.items():
        if k[0].startswith("e4_") and c:
            e4.setdefault(f"{k[0]}|{k[1]}", []).append((first_crossing(c["curve"], 80.), first_crossing(c["curve"], 50.)))
    rnd = lambda g: None if g is None else round(g, 3)
    report["e4"] = {k: dict(gpu_hours_to_80=[rnd(g) for g, _ in v], reached_80=sum(g is not None for g, _ in v),
                            gpu_hours_to_50=[rnd(g) for _, g in v], reached_50=sum(g is not None for _, g in v), n=len(v),
                            final=final(*k.split("|"))) for k, v in sorted(e4.items())}
    print("E4:", json.dumps(report["e4"]))

    # E8: per hand on the common 19 tasks (Wuji = E2's e2_20 runs restricted to them), SuperDex and B3
    if (S / "sets/e8_wuji.json").exists():
        common = set(json.loads((S / "sets/e8_wuji.json").read_text()))
        e8 = {}
        for hand in ("wuji", "allegro", "shadow", "inspire"):
            st = "e2_20" if hand == "wuji" else f"e8_{hand}"
            for meth in ("superdex", "b3"):
                vals = []
                for s, d in cells.get((st, meth), {}).items():
                    recs = [r for r in d.get("train", {}).get("records", []) if r["task"].split("__e8")[0] in common]
                    if recs:
                        vals.append(100 * float(np.mean([np.mean(r["regular"]) for r in recs])))
                gh = report["cells"].get(f"{st}|{meth}", {}).get("gpu_hours")
                e8[f"{hand}|{meth}"] = dict(sr=ms(vals), gpu_hours=gh)
        report["e8"] = e8
        print("E8:", json.dumps(e8))

    # E9: per-trajectory and failure analysis at all trajectories
    sel = json.loads((S / "selection.json").read_text())
    seeds = cells.get(("e2_all", "superdex"), {})
    if seeds:
        sr, fail = defaultdict(list), defaultdict(int)
        for s in seeds:
            for sp, d in seeds[s].items():
                for r in d.get("records", []):
                    sr[r["task"]] += [float(x) for x in r["regular"]]
                    for ok, f, c, e in zip(r["regular"], r["failed"], r["controls"], r["errors"]):
                        if ok:
                            continue
                        if f:
                            ph = c / max(r["length"] - 1, 1)
                            fail["early_first25" if ph < .25 else ("early_last25" if ph >= .75 else "early_middle")] += 1
                        else:
                            over = [n for n, v, th in (("obj_pos", e[0], .03), ("obj_rot", e[1], np.pi / 6),
                                                       ("joints", max(e[2], e[3]), .08), ("tips", max(e[4], e[5]), .06)) if v > th]
                            fail["completed_over_" + ("+".join(over) or "other")] += 1
        per = {t: 100 * float(np.mean(v)) for t, v in sr.items()}
        vals = np.array(list(per.values()))
        by = lambda key: {g: dict(n=len(v), sr=round(float(np.mean(v)), 2)) for g, v in sorted(_group(per, key).items())}
        tot = sum(fail.values())
        report["e9"] = dict(trajectories=len(per), deciles=np.round(np.percentile(vals, np.arange(0, 101, 10)), 2).tolist(),
                            share_zero=round(100 * float((vals == 0).mean()), 2), share_full=round(100 * float((vals == 100).mean()), 2),
                            by_stratum=by(lambda t: sel["stratum"].get(t, "?")),
                            by_source=by(lambda t: sel["object_of"].get(t, "?").split("_")[0]),
                            failures={k: dict(n=v, share=round(100 * v / tot, 2)) for k, v in sorted(fail.items(), key=lambda x: -x[1])},
                            worst=sorted(per, key=per.get)[:20])
        print("E9:", json.dumps({k: v for k, v in report["e9"].items() if k != "worst"}))
    Path(a.out).write_text(json.dumps(report, indent=1))


def _group(per, key):
    g = defaultdict(list)
    for t, v in per.items():
        g[key(t)].append(v)
    return g


if __name__ == "__main__":
    main()
