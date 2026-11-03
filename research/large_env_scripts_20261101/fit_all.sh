#!/usr/bin/env bash
# Usage: fit_all.sh MANIFEST NORM RUN_PARENT UPDATES. W0 and W1 of one seed share a GPU.
cd "$HOME/projects/dexmimic/superdex"
MANIFEST=$1; NORM=$2; PARENT=$3; UPDATES=$4
mkdir -p "runs/a1_full_20261028/$PARENT"
LOG=runs/large_env_20261101/$PARENT
mkdir -p "$LOG"
gpu=0
for seed in 23 47 89; do
  for kind in W0 W1; do
    tmux new-session -d -s "sdx_${kind}_$seed" "export SUPERDEX_GPU_INDEX=$gpu; source activate_mjw.sh; export SUPERDEX_ROOT=\$PWD PYTHONPATH=\$PWD/scripts WM_FORMAL_UPDATES=$UPDATES; python -u large_env_scripts_20261101/train_wm_pdf.py train_a1_world_model.py --manifest $MANIFEST --normalization $NORM --kind $kind --seed $seed --updates $UPDATES --run $PARENT/${kind}_s$seed > $LOG/${kind}_s$seed.log 2>&1; echo $kind $seed exit \$? \$(date -Is) >> $LOG/status.log"
  done
  gpu=$((gpu+1))
done
