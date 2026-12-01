#!/usr/bin/env bash
# E6 addition (2026-11-20 08:30): the reward ablation, DexMimic's 19-term reward (--reward dexmimic --object-weight 1,
# stage4_20261119/s4_reward_dm.py) at 200 trajectories x 3 seeds, prio 41; queued once E1 / E2 are queued and the smoke
# test 10_smoke_e6c passed.  Usage (on pro5000-2, in tmux): s4_e6c.sh
cd ~/superdex
S=runs/stage4_20261119
Q=stage4_20261119/queue
until grep -q "E1 / E2 queued" $S/e_start.log 2>/dev/null; do sleep 300; done
until [ -f $Q/done/10_smoke_e6c.sh ] || [ -f $Q/failed/10_smoke_e6c.sh ]; do sleep 120; done
[ -f $Q/done/10_smoke_e6c.sh ] || { echo "smoke failed"; exit 1; }
python3 stage4_20261119/s4_jobs.py superdex --set e6_dmreward --tasks $S/sets/e2_200.json --seeds 1,2,3 --prio 41 --offline $S/manifests/e2_200_refreplay.json --extra "--reward dexmimic --object-weight 1"
echo "E6 dmreward queued $(date)"
