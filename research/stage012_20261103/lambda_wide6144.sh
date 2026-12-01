#!/usr/bin/env bash
# On lambda GPU2: W0 3 x 6144 (capacity curve 2048 / 4096 / 6144), compiled trainer, 20 x 1024 windows per update.
cd ~/projects/dexmimic/superdex
R=runs/stage012_20261103; D=$R/s1_data; L=$R/s1_followup_logs
export SUPERDEX_GPU_INDEX=2; source activate_mjw.sh >/dev/null; export SUPERDEX_ROOT=$PWD PYTHONPATH=$PWD/scripts OMP_NUM_THREADS=4
rm -rf $R/s1_wm/W0w6144_s23
python -u stage012_20261103/s1_train_graph.py --manifest $D/frozen.json --normalization $D/norm.pt --kind W0 --seed 23 \
  --run ../stage012_20261103/s1_wm/W0w6144_s23 --updates 2000 --eval-at 1000,2000 --keep --compile --micro 20 --micro-size 1024 --prefetch --width 6144 > $L/wide_W0w6144_s23.log 2>&1
echo "wide W0w6144 s23 exit $? $(date -Is)" >> $L/status.log
