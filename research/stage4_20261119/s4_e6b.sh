#!/usr/bin/env bash
# E6 addition (2026-11-19 23:30): observation history 1 frame (--obs-history 1) at 200 trajectories x 3 seeds, prio 41.
cd ~/superdex
S=runs/stage4_20261119
until grep -q "E1 / E2 queued" $S/e_start.log 2>/dev/null; do sleep 300; done
python3 stage4_20261119/s4_jobs.py superdex --set e6_hist1 --tasks $S/sets/e2_200.json --seeds 1,2,3 --prio 41 --offline $S/manifests/e2_200_refreplay.json --extra "--obs-history 1"
