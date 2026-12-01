#!/usr/bin/env bash
# On lambda GPU1: seed-to-seed gradient agreement of the six D1 fits and W0 s23 at 3000 updates (s1_seed_agreement.py)
cd ~/projects/dexmimic/superdex
R=runs/stage012_20261103; W=$R/s1_wm; L=$R/s1_followup_logs
export SUPERDEX_GPU_INDEX=1; source activate_mjw.sh >/dev/null; export SUPERDEX_ROOT=$PWD PYTHONPATH=$PWD/scripts OMP_NUM_THREADS=4
GS_STATES=32 python -u stage012_20261103/s1_seed_agreement.py $R/s1_data/frozen.json $R/s1_gradscope_ext.json $R/s1_seed_agreement.json \
  $(for m in W0_s23 W0_s47 W0_s89 W1_s23 W1_s47 W1_s89; do echo -n "$W/$m/checkpoint_final.pt "; done) $W/W0_s23_cont/checkpoint_03000.pt > $L/seed_agreement.log 2>&1
echo "seed agreement exit $? $(date -Is)" >> $L/status.log
