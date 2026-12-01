#!/usr/bin/env bash
# On lambda: scale world-model training to 20000 updates (10x the D1 budget), every GPU training, no side diagnostics.
#   GPU1, GPU3: W0 s47, s89 continued from their 2000-update finals (18000 more updates)
#   GPU2: W0 s23 continued from W0_s23_cont (6000) once that run exits (14000 more)
#   GPU0: W1 s23 continued from W1_s23_cont (6000) once that run exits (14000 more)
# Same recipe as the continuations (warm restart, peak 1e-4, development evaluation every 2000 updates, checkpoints kept);
# each run's final checkpoint gets one gradient scope (s1_gradscope_ext.py, the D1 follow-up states) on its own GPU.
cd ~/projects/dexmimic/superdex
R=runs/stage012_20261103; D=$R/s1_data; W=$R/s1_wm; L=$R/s1_followup_logs
mkdir -p $L
env_on() { export SUPERDEX_GPU_INDEX=$1; source activate_mjw.sh >/dev/null; export SUPERDEX_ROOT=$PWD PYTHONPATH=$PWD/scripts OMP_NUM_THREADS=4; }
marks() { seq -s, 2000 2000 $1; }
long() { # gpu kind seed init updates
  (env_on $1
   python -u stage012_20261103/s1_train_graph.py --manifest $D/frozen.json --normalization $D/norm.pt --kind $2 --seed $3 \
     --init $4 --lr-peak 1e-4 --updates $5 --eval-at $(marks $5) --keep --run ../stage012_20261103/s1_wm/$2_s$3_long > $L/long_$2_s$3.log 2>&1
   echo "long $2 s$3 exit $? $(date -Is)" >> $L/status.log
   GS_STATES=32 python -u stage012_20261103/s1_gradscope_ext.py $D/frozen.json $R/s1_gradscope_long_$2_s$3.json $W/$2_s$3_long/checkpoint_final.pt > $L/long_scope_$2_s$3.log 2>&1
   echo "long scope $2 s$3 exit $? $(date -Is)" >> $L/status.log)
}
after() { until grep -q "^cont $1 s23 exit" $L/status.log; do sleep 120; done; }
long 1 W0 47 $W/W0_s47/checkpoint_final.pt 18000 &
long 3 W0 89 $W/W0_s89/checkpoint_final.pt 18000 &
(after W0; long 2 W0 23 $W/W0_s23_cont/checkpoint_final.pt 14000) &
(after W1; long 0 W1 23 $W/W1_s23_cont/checkpoint_final.pt 14000) &
wait
echo "long all done $(date -Is)" >> $L/status.log
