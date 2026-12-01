#!/usr/bin/env bash
# After the frozen selection: named sets -> reference-replay data for every training task (Stage 3's collector, 30k
# controls per task, 32 ranks as 8 queue jobs) -> one frozen offline manifest per training set -> E1 and E2 queue jobs.
# E1 (Hard-50): SuperDex x5, B5 x3, PPO-WM (B4) x3. E2 (trajectory axis): SuperDex 20 / 50 / 200 x3, 500 / all x5, B5 x3 at
# 500; every E2 run is also scored on L2 and L3 (E3). PPO-Sim baselines (B1 / B2 / B3) run as 8-GPU jobs on pro5000-1.
# Usage (on pro5000-2, in tmux): s4_e_start.sh
set -x
cd ~/superdex
S=runs/stage4_20261119
Q=stage4_20261119/queue/pending
while [ ! -f $S/selection.json ]; do sleep 120; done
source stage012_20261103/activate_pro.sh
export CUDA_VISIBLE_DEVICES=
python stage4_20261119/s4_sets.py
for k in 0 1 2 3 4 5 6 7; do
  { echo "cd ~/superdex"; echo "source stage012_20261103/activate_pro.sh"; echo "unset A1_PORTABLE_MODEL_MANIFEST"
    for j in 0 1 2 3; do r=$((4 * k + j)); echo "python -u stage3_20261107/s3_collect.py --selection $S/sets/collect.json --rank $r --world 32 --quota 30000 --worlds-per-task 32 --data-root data/stage4/refreplay_full --anchors $S/anchors_full/all > $S/collect_full_rank$r.log 2>&1 &"; done
    echo "wait"; } > $Q/13_collect_full_$k.sh
done
sleep 120
while ls $Q stage4_20261119/queue/running | grep -q "13_collect_full"; do sleep 60; done
mkdir -p $S/manifests
for f in $S/sets/freeze_*.json; do
  name=$(basename $f .json); name=${name#freeze_}
  [ -f $S/manifests/${name}_refreplay.json ] || python stage3_20261107/s3_freeze.py $f $name $S/manifests/${name}_refreplay.json --data-root data/stage4/refreplay_full
done
J="python stage4_20261119/s4_jobs.py"
$J superdex --set e1 --tasks $S/sets/hard50.json --seeds 1,2,3,4,5 --prio 30 --offline $S/manifests/hard50_refreplay.json
$J b5 --set e1 --tasks $S/sets/hard50.json --seeds 1,2,3 --prio 31
$J ppowm --set e1 --tasks $S/sets/hard50.json --seeds 1,2,3 --prio 32 --offline $S/manifests/hard50_refreplay.json
E3="L2=$S/sets/l2.json,L3=$S/sets/l3.json"
for n in 20 50 200; do $J superdex --set e2_$n --tasks $S/sets/e2_$n.json --seeds 1,2,3 --prio 33 --offline $S/manifests/e2_${n}_refreplay.json --eval-sets $E3; done
for n in 500 all; do $J superdex --set e2_$n --tasks $S/sets/e2_$n.json --seeds 1,2,3,4,5 --prio 34 --offline $S/manifests/e2_${n}_refreplay.json --eval-sets $E3; done
$J b5 --set e2_500 --tasks $S/sets/e2_500.json --seeds 1,2,3 --prio 35 --eval-sets $E3
echo "E1 / E2 queued $(date)"
