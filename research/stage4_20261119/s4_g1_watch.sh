#!/usr/bin/env bash
# G1 (full) checkpoint choice, fixed before looking: the first evaluation of B1 8-GPU seed 1 whose mean regular SR over the
# 40 Probe-40 tasks reaches 20 / 50 / 80 % gives the sr20 / sr50 / sr80 policy (the plan: PPO-Sim checkpoints at SR ~20,
# 50 and 80 %). Copies policy_<update>.pt to runs/stage4_20261119/g1_policies/<quality>.pt and records the choice.
# If a threshold is never reached, the run's best evaluation stands in for it (recorded as such) once the run ends.
# Usage (on pro5000-1, in tmux): s4_g1_watch.sh
cd ~/superdex
D=runs/stage4_20261119/ppo/s4_b1_ppo_w8_s1
O=runs/stage4_20261119/g1_policies
mkdir -p $O
while true; do
  python3 - <<'PY'
import glob, json, os, shutil
D, O = "runs/stage4_20261119/ppo/s4_b1_ppo_w8_s1", "runs/stage4_20261119/g1_policies"
sel = json.load(open(f"{O}/selection.json")) if os.path.exists(f"{O}/selection.json") else {}
evals = []
for u in sorted({int(f.split("_")[-2]) for f in glob.glob(f"{D}/eval_*_rank*.json")}):
    ev = [x for f in glob.glob(f"{D}/eval_{u:06d}_rank*.json") for x in json.load(open(f))]
    if len(ev) == 40 and os.path.exists(f"{D}/policy_{u:06d}.pt"):
        evals.append((u, 100 * sum(x["regular"] for x in ev) / 40))
for q, thr in (("sr20", 20), ("sr50", 50), ("sr80", 80)):
    if q in sel:
        continue
    hit = next(((u, sr) for u, sr in evals if sr >= thr), None)
    if hit:
        shutil.copy(f"{D}/policy_{hit[0]:06d}.pt", f"{O}/{q}.pt")
        sel[q] = dict(update=hit[0], sr=round(hit[1], 2), rule=f"first evaluation with mean SR >= {thr} %")
        print("selected", q, sel[q], flush=True)
json.dump(sel, open(f"{O}/selection.json", "w"), indent=1)
PY
  [ $(python3 -c "import json; print(len(json.load(open('$O/selection.json'))))") -ge 3 ] && break
  if ! tmux ls 2>/dev/null | grep -q "^s4b1w8s1_"; then
    # The run ended: a threshold it never reached is filled by its best evaluation (recorded as a stand-in).
    python3 - <<'PY'
import glob, json, os, shutil
D, O = "runs/stage4_20261119/ppo/s4_b1_ppo_w8_s1", "runs/stage4_20261119/g1_policies"
sel = json.load(open(f"{O}/selection.json"))
evals = []
for u in sorted({int(f.split("_")[-2]) for f in glob.glob(f"{D}/eval_*_rank*.json")}):
    ev = [x for f in glob.glob(f"{D}/eval_{u:06d}_rank*.json") for x in json.load(open(f))]
    if len(ev) == 40 and os.path.exists(f"{D}/policy_{u:06d}.pt"):
        evals.append((100 * sum(x["regular"] for x in ev) / 40, u))
sr, u = max(evals)
for q in ("sr20", "sr50", "sr80"):
    if q not in sel:
        shutil.copy(f"{D}/policy_{u:06d}.pt", f"{O}/{q}.pt")
        sel[q] = dict(update=u, sr=round(sr, 2), rule="stand-in: threshold never reached; best evaluation of the run")
        print("stand-in", q, sel[q], flush=True)
json.dump(sel, open(f"{O}/selection.json", "w"), indent=1)
PY
    break
  fi
  sleep 600
done
