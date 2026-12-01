#!/usr/bin/env bash
# Re-run of the dataset chain's last steps after the anchor-sharding fix: anchors for every qualified task still without
# one (8 hash-partitioned shards, prio 11), merged links, frozen selection; then the E1 / E2 chain (s4_e_start.sh) and the
# E1 PPO chain (s4_e1ppo.sh) restart (both wait for the selection / sets).  Usage (pro5000-2, tmux): s4_dataset2.sh
set -x
cd ~/superdex
S=runs/stage4_20261119
for k in 0 1 2 3 4 5 6 7; do printf 'cd ~/superdex\nbash stage4_20261119/s4_anchors.sh %s 8\n' $k > stage4_20261119/queue/pending/11_anchors2_shard$k.sh; done
sleep 120
while ls stage4_20261119/queue/pending stage4_20261119/queue/running | grep -q "11_anchors2"; do sleep 60; done
source stage012_20261103/activate_pro.sh
export CUDA_VISIBLE_DEVICES=
mkdir -p $S/anchors_full/all
for f in $S/anchors_full/shard*/*.npz; do ln -sf ../$(basename $(dirname $f))/$(basename $f) $S/anchors_full/all/$(basename $f); done
echo "anchors: $(ls $S/anchors_full/all | wc -l)"
[ -f $S/selection.json ] || python -u stage4_20261119/s4_select.py $S/candidates.json $S/anchors_full/all $S/selection.json
tmux new -d -s s4estart "bash stage4_20261119/s4_e_start.sh 2>&1 | tee -a $S/e_start.log"
tmux new -d -s s4e1ppo "bash stage4_20261119/s4_e1ppo.sh 2>&1 | tee -a $S/e1ppo.log"
echo "dataset2 done $(date)"
