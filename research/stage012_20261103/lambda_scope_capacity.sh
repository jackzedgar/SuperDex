#!/usr/bin/env bash
# Gradient scope (D1 follow-up states) of the capacity runs: GPU0 wide 4096 at 6000 and 6144 at 2000; GPU1 k = 16 at 2000.
cd ~/projects/dexmimic/superdex
R=runs/stage012_20261103; D=$R/s1_data; W=$R/s1_wm; L=$R/s1_followup_logs
run() { (export SUPERDEX_GPU_INDEX=$1; source activate_mjw.sh >/dev/null; export SUPERDEX_ROOT=$PWD PYTHONPATH=$PWD/scripts OMP_NUM_THREADS=4
  GS_STATES=32 python -u stage012_20261103/s1_gradscope_ext.py $D/frozen.json $R/$2 ${@:3} > $L/${2%.json}.log 2>&1; echo "$2 exit $? $(date -Is)" >> $L/status.log) }
run 0 s1_gradscope_capacity_a.json $W/W0w4096_s23/checkpoint_06000.pt $W/W0w6144_s23/checkpoint_02000.pt &
run 1 s1_gradscope_capacity_b.json $W/W0w4096k16_s23/checkpoint_02000.pt $W/W0w4096_s47/checkpoint_06000.pt &
wait
