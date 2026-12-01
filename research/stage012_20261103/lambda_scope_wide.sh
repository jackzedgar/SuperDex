#!/usr/bin/env bash
# On lambda GPU2: gradient scope (same 160 states as D1 follow-up) of the wide W0 at 1000 and 2000 updates.
cd ~/projects/dexmimic/superdex
R=runs/stage012_20261103; D=$R/s1_data; W=$R/s1_wm; L=$R/s1_followup_logs
export SUPERDEX_GPU_INDEX=2; source activate_mjw.sh >/dev/null; export SUPERDEX_ROOT=$PWD PYTHONPATH=$PWD/scripts OMP_NUM_THREADS=4
GS_STATES=32 python -u stage012_20261103/s1_gradscope_ext.py $D/frozen.json $R/s1_gradscope_wide_W0w4096_s23.json $W/W0w4096_s23/checkpoint_01000.pt $W/W0w4096_s23/checkpoint_02000.pt > $L/scope_wide.log 2>&1
echo "scope wide exit $? $(date -Is)" >> $L/status.log
