#!/usr/bin/env bash
# On lambda GPU1, after the narrow W0 s47 long run and its scope: wide W0 (3 x 4096) with 16-step training windows
# (10 x 1024 windows per update: the same window-steps as 10 x 2048 x 8), 2000 updates; compare with the k = 8 wide run.
cd ~/projects/dexmimic/superdex
R=runs/stage012_20261103; D=$R/s1_data; L=$R/s1_followup_logs
until grep -q "^long scope W0 s47 exit" $L/status.log; do sleep 120; done
export SUPERDEX_GPU_INDEX=1; source activate_mjw.sh >/dev/null; export SUPERDEX_ROOT=$PWD PYTHONPATH=$PWD/scripts OMP_NUM_THREADS=4
rm -rf $R/s1_wm/W0w4096k16_s23
python -u stage012_20261103/s1_train_graph.py --manifest $D/frozen.json --normalization $D/norm.pt --kind W0 --seed 23 \
  --run ../stage012_20261103/s1_wm/W0w4096k16_s23 --updates 2000 --eval-at 1000,2000 --keep --compile --micro 10 --micro-size 1024 --prefetch --width 4096 --k 16 > $L/wide_W0w4096k16_s23.log 2>&1
echo "wide W0w4096k16 s23 exit $? $(date -Is)" >> $L/status.log
