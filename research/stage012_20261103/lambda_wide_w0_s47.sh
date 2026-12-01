#!/usr/bin/env bash
# On lambda GPU3: stop the narrow W0 s89 long run (10.6k updates; narrow long runs are no longer the bottleneck) and its trailing
# scope, then train a second wide (3 x 4096) W0, seed 47, with the compiled trainer.
cd ~/projects/dexmimic/superdex
R=runs/stage012_20261103; D=$R/s1_data; L=$R/s1_followup_logs
pkill -INT -f "s1_train_graph.py .*--kind W0 --seed 89 .*W0_s89_long"
echo "wide: W0_s89_long stopped by SIGINT $(date -Is) (session 751a803c)" >> $L/status.log
for i in $(seq 1 120); do pkill -f "s1_gradscope_ext.py .*s1_gradscope_long_W0_s89.json" && { echo "wide: W0 s89 long scope killed $(date -Is)" >> $L/status.log; break; }; sleep 5; done
export SUPERDEX_GPU_INDEX=3; source activate_mjw.sh >/dev/null; export SUPERDEX_ROOT=$PWD PYTHONPATH=$PWD/scripts OMP_NUM_THREADS=4
rm -rf $R/s1_wm/W0w4096_s47
python -u stage012_20261103/s1_train_graph.py --manifest $D/frozen.json --normalization $D/norm.pt --kind W0 --seed 47 \
  --run ../stage012_20261103/s1_wm/W0w4096_s47 --updates 6000 --eval-at 1000,2000,4000,6000 --keep --compile --micro 10 --micro-size 2048 --prefetch --width 4096 > $L/wide_W0w4096_s47.log 2>&1
echo "wide W0w4096 s47 exit $? $(date -Is)" >> $L/status.log
