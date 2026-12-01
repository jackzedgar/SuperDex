#!/usr/bin/env bash
# Queue the G1 (full) collection for one PPO-Sim checkpoint quality on pro5000-2 (the policy file must already be in
# runs/stage4_20261119/g1_policies/QUALITY.pt): 3 collector ranks on one GPU, 100k controls per task (Probe-40) -> 4 M.
# Usage (on pro5000-2): s4_queue_g1.sh QUALITY   (sr20 | sr50 | sr80)
cd ~/superdex
q=$1
cat > stage4_20261119/queue/pending/12_g1_collect_$q.sh <<JOB
cd ~/superdex
source stage012_20261103/activate_pro.sh
export A1_PORTABLE_MODEL_MANIFEST=runs/a1_full_20261028/portable_models_s4/manifest.json
for r in 0 1 2; do
  python -u stage4_20261119/s4_collect_g1.py --checkpoint runs/stage4_20261119/g1_policies/$q.pt --quality $q --rank \$r --world 3 \
    --worlds-per-task 120 --controls 100000 --data-root data/stage4/g1_ppo > runs/stage4_20261119/g1_collect_${q}_r\$r.log 2>&1 &
done
wait
grep -h quota_complete runs/stage4_20261119/g1_collect_${q}_r*.log | wc -l
JOB
ls stage4_20261119/queue/pending | head -3
