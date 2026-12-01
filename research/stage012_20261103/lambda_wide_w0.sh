#!/usr/bin/env bash
# On lambda GPU0: W0 with a 4096-wide MLP (capacity test for the o016 / o022 errors), compiled trainer, 10 x 2048 windows per update.
cd ~/projects/dexmimic/superdex
R=runs/stage012_20261103; D=$R/s1_data; L=$R/s1_followup_logs
export SUPERDEX_GPU_INDEX=0; source activate_mjw.sh >/dev/null; export SUPERDEX_ROOT=$PWD PYTHONPATH=$PWD/scripts OMP_NUM_THREADS=4
rm -rf $R/s1_wm/W0w4096_s23
python -u stage012_20261103/s1_train_graph.py --manifest $D/frozen.json --normalization $D/norm.pt --kind W0 --seed 23 \
  --run ../stage012_20261103/s1_wm/W0w4096_s23 --updates 6000 --eval-at 1000,2000,4000,6000 --keep --compile --micro 10 --micro-size 2048 --prefetch --width 4096 > $L/wide_W0w4096_s23.log 2>&1
echo "wide W0w4096 s23 exit $? $(date -Is)" >> $L/status.log
