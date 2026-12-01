#!/usr/bin/env bash
# On lambda: PPO-Sim seed 2 on GPU2 once the W1 s89 fit has finished there. Same configuration as ppo_s1 on the A100;
# GPU-hours are accounted from the A100 solo seconds per update, so the host does not enter the comparison.
cd ~/projects/dexmimic/superdex
L=runs/stage012_20261103/s1_wm_logs
until grep -q "^W1 89 exit" $L/status.log; do sleep 30; done
mkdir -p runs/stage012_20261103/s2_logs
SUPERDEX_GPU_INDEX=2 bash -c "source activate_mjw.sh; export SUPERDEX_ROOT=\$PWD OMP_NUM_THREADS=2; python -u stage012_20261103/s2_ppo.py --run ppo_s2 --seed 2 --worlds-per-task 341 --updates 470 --max-updates 470 --eval-every 60 > runs/stage012_20261103/s2_logs/ppo_s2.log 2>&1; echo exit \$? \$(date -Is) >> runs/stage012_20261103/s2_logs/ppo_s2.log"
