#!/usr/bin/env bash
# E8 pipeline (2026-11-20, pro5000-2, tmux s4e8): settling anchors (s0_anchors) and reference-replay collection (s3_collect,
# 30k controls per task, 4 ranks in one GPU job) for the Allegro / Shadow / Inspire tasks of the E8 set (19 x 3), both through s4_e8_run.py (the E8 hand
# switch); frozen manifests per hand (s4_e8_freeze.py); then SuperDex x 3 seeds per hand (prio 45; Wuji = E2's e2_20 runs)
# and B3 PPO x 1 seed per hand (prio 46), each evaluated by s4_eval.py on its 20 tasks x 50 rollouts = 1,000 rollouts.
set -x
cd ~/superdex
S=runs/stage4_20261119; Q=stage4_20261119/queue
source stage012_20261103/activate_pro.sh; export CUDA_VISIBLE_DEVICES=  # CPU-only steps here (freeze); jobs set their GPU
python3 - <<'PY'
import json
S = "runs/stage4_20261119"
sel = json.load(open(f"{S}/selection.json"))
dt, sets = {}, {}
for h in ("allegro", "shadow", "inspire"):
    for t in json.load(open(f"{S}/sets/e8_{h}.json")):
        key = sel["object_of"][t.split("__e8")[0]] + "__e8" + h + "__" + t.split("__e8")[0][-10:]
        dt[key] = [t]
        sets.setdefault(f"e8_{h}", []).append(key)
json.dump(dict(dataset_tasks=dt, sets={}, heldout=[]), open(f"{S}/sets/collect_e8.json", "w"))
json.dump(dict(dataset_tasks=dt, sets=sets, heldout=[]), open(f"{S}/sets/freeze_e8.json", "w"))
print(len(dt), "E8 tasks")
PY
TASKS=$(python3 -c "import json; print(' '.join(sum((json.load(open(f'$S/sets/e8_{h}.json')) for h in ('allegro', 'shadow', 'inspire')), [])))")
mkdir -p $S/anchors_e8
cat > $Q/14_e8_anchors.sh.tmp <<JOB
cd ~/superdex
source stage012_20261103/activate_pro.sh
unset A1_PORTABLE_MODEL_MANIFEST
python -u stage4_20261119/s4_e8_run.py stage012_20261103/s0_anchors.py $S/anchors_e8 $TASKS
[ \$(ls $S/anchors_e8/*.npz | wc -l) -ge $(echo $TASKS | wc -w) ]
JOB
mv $Q/14_e8_anchors.sh.tmp $Q/pending/14_e8_anchors.sh
until [ -f $Q/done/14_e8_anchors.sh ]; do [ -f $Q/failed/14_e8_anchors.sh ] && { echo "anchors failed"; exit 1; }; sleep 120; done
{ echo "cd ~/superdex"; echo "source stage012_20261103/activate_pro.sh"; echo "unset A1_PORTABLE_MODEL_MANIFEST"
  for r in 0 1 2 3; do echo "python -u stage4_20261119/s4_e8_run.py stage3_20261107/s3_collect.py --selection $S/sets/collect_e8.json --rank $r --world 4 --quota 30000 --worlds-per-task 32 --data-root data/stage4/refreplay_e8 --anchors $S/anchors_e8 > $S/collect_e8_rank$r.log 2>&1 &"; done
  echo "wait"; } > $Q/14_e8_collect.sh.tmp
mv $Q/14_e8_collect.sh.tmp $Q/pending/14_e8_collect.sh
until [ -f $Q/done/14_e8_collect.sh ]; do [ -f $Q/failed/14_e8_collect.sh ] && { echo "collect failed"; exit 1; }; sleep 120; done
for h in allegro shadow inspire; do
  python stage4_20261119/s4_e8_freeze.py $h $S/sets/freeze_e8.json e8_$h $S/manifests/e8_${h}_refreplay.json --data-root data/stage4/refreplay_e8 || exit 1
done
J="python3 stage4_20261119/s4_jobs.py"
for h in allegro shadow inspire; do
  $J superdex --set e8_$h --tasks $S/sets/e8_$h.json --seeds 1,2,3 --prio 45 --offline $S/manifests/e8_${h}_refreplay.json --anchors $S/anchors_e8
  bash stage4_20261119/s4_ppo_jobs.sh e8_$h $S/sets/e8_$h.json 46 "b3" "1"
done
echo "E8 queued $(date)"
