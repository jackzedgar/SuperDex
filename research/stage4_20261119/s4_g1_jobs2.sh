#!/usr/bin/env bash
# G1 (full) pipeline as held queue jobs on pro5000-1 (released after the B1 chain): collection for every chosen quality,
# freeze + normalization, W0 / W1 x 3 fits (Stage 1's configuration: 2000 updates, 40 x 512 windows, k = 8), the frozen
# decision (all six final checkpoints, no selection), locked-test evaluation and the G1 report.
# (2026-11-20 08:20: moved to pro5000-2's queue, where GPUs free up a day earlier than pro5000-1's B1 chain. Dependencies
# release jobs instead of jobs waiting on a GPU: the collection job releases the six fits once the normalization exists,
# and the fit that completes the sixth summary releases the report.)
# Usage (on pro5000-2): s4_g1_jobs.sh
cd ~/superdex
H=stage4_20261119/queue/hold_g1
P=stage4_20261119/queue/pending
mkdir -p $H
S=runs/stage4_20261119
M=$S/manifests/g1_ppo.json
cat > $H/12_g1_collect.sh <<JOB
cd ~/superdex
source stage012_20261103/activate_pro.sh
export A1_PORTABLE_MODEL_MANIFEST=runs/a1_full_20261028/portable_models_s4/manifest.json
for q in sr20 sr50 sr80; do
  [ -f $S/g1_policies/\$q.pt ] || { echo "no \$q policy"; continue; }
  for r in 0 1 2; do
    python -u stage4_20261119/s4_collect_g1.py --checkpoint $S/g1_policies/\$q.pt --quality \$q --rank \$r --world 3 --worlds-per-task 120 --controls 100000 --data-root data/stage4/g1_ppo > $S/g1_collect_\${q}_r\$r.log 2>&1 &
  done
  wait
done
Q=\$(ls -d data/stage4/g1_ppo/sr* | xargs -n1 basename | paste -sd,)
[ -f $M ] || python stage4_20261119/s4_freeze_g1.py $M --data-root data/stage4/g1_ppo --qualities \$Q
[ -f $S/manifests/g1_ppo_norm.pt ] || python stage012_20261103/s1_exec.py fit_a1_normalization.py --manifest $M --output $S/manifests/g1_ppo_norm.pt
[ -f $S/manifests/g1_ppo_norm.pt ] || exit 1
mv $H/15_g1_fit_* $P/
JOB
for kind in W0 W1; do for s in 1 2 3; do
cat > $H/15_g1_fit_${kind}_s$s.sh <<JOB
cd ~/superdex
source stage012_20261103/activate_pro.sh
export A1_PORTABLE_MODEL_MANIFEST=runs/a1_full_20261028/portable_models_s4/manifest.json
F=runs/a1_full_20261028/s4_g1/${kind}_s$s
[ -f \$F/summary.json ] || python -u stage012_20261103/s1_train_graph.py --manifest $M --normalization $S/manifests/g1_ppo_norm.pt --kind $kind --seed $s --run s4_g1/${kind}_s$s --updates 2000 --compile --prefetch || exit 1
[ \$(ls runs/a1_full_20261028/s4_g1/*/summary.json 2>/dev/null | wc -l) -ge 6 ] && mv $H/16_g1_report.sh $P/ 2>/dev/null
exit 0
JOB
done; done
cat > $H/16_g1_report.sh <<JOB
cd ~/superdex
source stage012_20261103/activate_pro.sh
export A1_PORTABLE_MODEL_MANIFEST=runs/a1_full_20261028/portable_models_s4/manifest.json
F=runs/a1_full_20261028/s4_g1
python3 - <<PY
import hashlib, json, glob
cks = sorted(glob.glob("\$F/*/checkpoint_final.pt"))
json.dump(dict(status="FROZEN_BEFORE_LOCKED_TEST", rule="all six final checkpoints, no selection (as stage 1)", checkpoints=cks,
               checkpoint_sha256s=[hashlib.sha256(open(c, "rb").read()).hexdigest() for c in cks]), open("\$F/decision.json", "w"), indent=1)
PY
for c in \$F/*/checkpoint_final.pt; do n=\$(basename \$(dirname \$c))
  [ -d runs/a1_full_20261028/s4_g1_test/\$n ] || python -u stage012_20261103/s1_exec.py evaluate_a1_final.py --checkpoint \$c --manifest $M --decision \$F/decision.json --run s4_g1_test/\$n
done
python stage4_20261119/s4_g1_report.py runs/a1_full_20261028/s4_g1_test $S/g1_report.json
JOB
mv $H/12_g1_collect.sh $P/
ls $H $P
