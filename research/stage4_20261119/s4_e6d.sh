#!/usr/bin/env bash
# E6 addition (2026-11-20 09:00): observation history 10 frames (--obs-history 10, stage4_20261119/s4_hist.py) at 200
# trajectories x 3 seeds, prio 41; queued once E1 / E2 are queued and the smoke test 10_smoke_hist10 passed.
# With e6_hist1 (s4_e6b.sh) and e6_dmreward (s4_e6c.sh) this completes the plan's 20 E6 configurations.
# Usage (on pro5000-2, in tmux): s4_e6d.sh
cd ~/superdex
S=runs/stage4_20261119
Q=stage4_20261119/queue
until grep -q "E1 / E2 queued" $S/e_start.log 2>/dev/null; do sleep 300; done
until [ -f $Q/done/10_smoke_hist10.sh ] || [ -f $Q/failed/10_smoke_hist10.sh ]; do sleep 120; done
[ -f $Q/done/10_smoke_hist10.sh ] || { echo "smoke failed"; exit 1; }
python3 stage4_20261119/s4_jobs.py superdex --set e6_hist10 --tasks $S/sets/e2_200.json --seeds 1,2,3 --prio 41 --offline $S/manifests/e2_200_refreplay.json --extra "--obs-history 10"
echo "E6 hist10 queued $(date)"
