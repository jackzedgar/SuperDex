#!/usr/bin/env bash
# E2 PPO baseline: B3 (DexMimic value-guided) 1-GPU at 20 / 50 / 200 / 500 trajectories x 3 seeds and all x 1, scored on
# train, L2 and L3 (E3).  Usage (on pro5000-2, in tmux): s4_e2ppo.sh
cd ~/superdex
S=runs/stage4_20261119
until grep -q "E1 / E2 queued" $S/e_start.log 2>/dev/null; do sleep 300; done
for n in 20 50 200 500; do bash stage4_20261119/s4_ppo_jobs.sh e2_$n $S/sets/e2_$n.json 37 "b3" "1 2 3" L2=$S/sets/l2.json L3=$S/sets/l3.json; done
bash stage4_20261119/s4_ppo_jobs.sh e2_all $S/sets/e2_all.json 37 "b3" "1" L2=$S/sets/l2.json L3=$S/sets/l3.json
echo "E2 PPO queued $(date)"
