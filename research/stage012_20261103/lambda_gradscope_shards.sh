#!/usr/bin/env bash
# On lambda: the stage-1 gradient scope split by task over the four GPUs (same states and seeds as the single run),
# then merged, then the D1 report. Replaces the last two steps of lambda_stage1_final.sh.
cd ~/projects/dexmimic/superdex
R=runs/stage012_20261103; D=$R/s1_data; W=$R/s1_wm; L=$R/s1_final_logs
models="W0_s23 W0_s47 W0_s89 W1_s23 W1_s47 W1_s89"
ckpts=$(for m in $models; do echo $W/$m/checkpoint_final.pt; done)
mkdir -p $R/s1_gradscope_parts
for k in 0 1 2 3; do
  (export SUPERDEX_GPU_INDEX=$k; source activate_mjw.sh >/dev/null; export SUPERDEX_ROOT=$PWD PYTHONPATH=$PWD/scripts
   GS_SHARD=$k/4 python -u stage012_20261103/s1_gradscope.py $D/frozen.json $R/s1_gradscope_parts/part$k.json $ckpts > $L/gradscope_part$k.log 2>&1
   echo "gradscope part $k exit $? $(date -Is)" >> $L/status.log) &
done
wait
source activate_mjw.sh >/dev/null; export SUPERDEX_ROOT=$PWD PYTHONPATH=$PWD/scripts
python stage012_20261103/s1_gradscope.py --merge $R/s1_gradscope.json $R/s1_gradscope_parts/part{0,1,2,3}.json > $L/gradscope_merge.log 2>&1
echo "gradscope merge exit $? $(date -Is)" >> $L/status.log
python stage012_20261103/s1_report.py $R/s1_test $R/s1_gradscope.json $R/s1_report.json > $L/report.txt 2>&1
echo "report exit $? $(date -Is)" >> $L/status.log
