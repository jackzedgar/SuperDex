#!/usr/bin/env bash
# G1 fix (2026-11-20 14:40, plan: a failed gate is diagnosed, fixed and retested). Diagnosis: the six 2,000-update fits
# underfit -- development 8-step position median still falling when the cosine schedule ended (W0 s1: 19.5 / 18.3 / 16.4 /
# 14.3 / 13.4 / 13.1 mm at 0 / 250 / 500 / 1000 / 1500 / 2000), as in Stage 1, where 2,000 updates also failed every criterion
# and long training (14,000) brought W0 to four of five. Fix: every fit continued from its 2,000-update checkpoint (warm
# restart, peak 1e-4, Stage 1's lambda_wm_long rule) by 18,000 updates (20,000 total), development evaluation every 3,000;
# then the same locked-test protocol on all six final checkpoints (no selection) -> runs/stage4_20261119/g1_long_report.json.
# Usage (pro5000-2): s4_g1_long.sh PRIO
cd ~/superdex
prio=${1:-16}
Q=stage4_20261119/queue; H=$Q/hold_g1; P=$Q/pending; mkdir -p $H
F=runs/a1_full_20261028/s4_g1_long; mkdir -p $F runs/a1_full_20261028/s4_g1_long_test
M=runs/stage4_20261119/manifests/g1_ppo.json
for kind in W0 W1; do for s in 1 2 3; do
  cat > $Q/${prio}_g1_long_${kind}_s$s.sh.tmp <<JOB
cd ~/superdex
source stage012_20261103/activate_pro.sh
export A1_PORTABLE_MODEL_MANIFEST=runs/a1_full_20261028/portable_models_s4/manifest.json
[ -f $F/${kind}_s$s/summary.json ] || python -u stage012_20261103/s1_train_graph.py --manifest $M --normalization runs/stage4_20261119/manifests/g1_ppo_norm.pt --kind $kind --seed $s --run s4_g1_long/${kind}_s$s --init runs/a1_full_20261028/s4_g1/${kind}_s$s/checkpoint_final.pt --lr-peak 1e-4 --updates 18000 --eval-at 3000,6000,9000,12000,15000,18000 --compile --prefetch || exit 1
[ \$(ls $F/*/summary.json 2>/dev/null | wc -l) -ge 6 ] && mv $H/${prio}_g1_long_report.sh $P/ 2>/dev/null
exit 0
JOB
  mv $Q/${prio}_g1_long_${kind}_s$s.sh.tmp $P/${prio}_g1_long_${kind}_s$s.sh
done; done
cat > $H/${prio}_g1_long_report.sh <<JOB
cd ~/superdex
source stage012_20261103/activate_pro.sh
export A1_PORTABLE_MODEL_MANIFEST=runs/a1_full_20261028/portable_models_s4/manifest.json
python3 - <<PY
import hashlib, json, glob
cks = sorted(glob.glob("$F/*/checkpoint_final.pt"))
assert len(cks) == 6, cks
json.dump(dict(status="FROZEN_BEFORE_LOCKED_TEST", rule="all six final checkpoints of the 20,000-update fits, no selection", checkpoints=cks,
               checkpoint_sha256s=[hashlib.sha256(open(c, "rb").read()).hexdigest() for c in cks]), open("$F/decision.json", "w"), indent=1)
PY
for c in $F/*/checkpoint_final.pt; do n=\$(basename \$(dirname \$c))
  [ -d runs/a1_full_20261028/s4_g1_long_test/\$n ] || python -u stage012_20261103/s1_exec.py evaluate_a1_final.py --checkpoint \$c --manifest $M --decision $F/decision.json --run s4_g1_long_test/\$n || exit 1
done
python stage4_20261119/s4_g1_report.py runs/a1_full_20261028/s4_g1_long_test runs/stage4_20261119/g1_long_report.json
JOB
ls $P | grep g1_long; ls $H
