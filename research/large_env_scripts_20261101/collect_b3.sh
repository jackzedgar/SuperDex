#!/usr/bin/env bash
# Usage: collect_b3.sh UPDATE. One task slice per GPU, in parallel.
cd "$HOME/projects/dexmimic/superdex"
U=$1
LOG=runs/large_env_20261101/collect_qb3
mkdir -p "$LOG"
for r in 0 1 2; do
  tmux new-session -d -s sdx_col$r "export SUPERDEX_GPU_INDEX=$r; source activate_mjw.sh; export SUPERDEX_ROOT=\$PWD OMP_NUM_THREADS=2; python -u large_env_scripts_20261101/collect_large.py --checkpoint runs/large_env_20261101/ppo_b3/policy_$U.pt --quality b3 --rank $r --world 3 --worlds-per-task 300 --controls 200000 --data-root data/a1_dataset/pdf_v1 --buffers runs/large_env_20261101/ppo_b3/buffers_${U}_rank$r.pt --max-seconds 14400 > $LOG/rank$r.log 2>&1; echo rank $r exit \$? \$(date -Is) >> $LOG/status.log"
done
