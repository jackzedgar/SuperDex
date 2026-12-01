#!/usr/bin/env bash
# On lambda: once all six stage-1 fits have final checkpoints, freeze the decision (all six, no selection), evaluate each
# on the locked test split once, run the stage-1 gradient scope on the development split, and write the D1 report.
cd ~/projects/dexmimic/superdex
source activate_mjw.sh >/dev/null; export SUPERDEX_ROOT=$PWD PYTHONPATH=$PWD/scripts
R=runs/stage012_20261103; D=$R/s1_data; W=$R/s1_wm; L=$R/s1_final_logs; mkdir -p $L
models="W0_s23 W0_s47 W0_s89 W1_s23 W1_s47 W1_s89"
for m in $models; do until [ -f $W/$m/summary.json ]; do sleep 60; done; done
python - <<EOF
import hashlib, json
paths = [f"$W/{m}/checkpoint_final.pt" for m in "$models".split()]
json.dump(dict(status="FROZEN_BEFORE_LOCKED_TEST", configuration="stage 1 (execution order): Probe-12 reference replay, 2000 updates, 10 x 2048 windows",
               selection_rule="All six final checkpoints evaluated once on the test split; no model selected on development results.",
               checkpoints=paths, checkpoint_sha256s=[hashlib.sha256(open(p, "rb").read()).hexdigest() for p in paths]), open("$W/decision.json", "w"), indent=1)
EOF
mkdir -p $R/s1_test
gpus=(0 1 3)  # GPU2 runs PPO seed 2
i=0
for m in $models; do
  gpu=${gpus[$((i % 3))]}; i=$((i + 1))
  (export SUPERDEX_GPU_INDEX=$gpu; source activate_mjw.sh >/dev/null; export SUPERDEX_ROOT=$PWD PYTHONPATH=$PWD/scripts
   python -u stage012_20261103/s1_exec.py evaluate_a1_final.py --checkpoint $W/$m/checkpoint_final.pt --manifest $D/frozen.json --decision $W/decision.json --run ../stage012_20261103/s1_test/$m > $L/test_$m.log 2>&1
   echo "$m test exit $?" >> $L/status.log) &
  [ $((i % 3)) -eq 0 ] && wait
done
wait
export SUPERDEX_GPU_INDEX=0; source activate_mjw.sh >/dev/null; export SUPERDEX_ROOT=$PWD PYTHONPATH=$PWD/scripts
python -u stage012_20261103/s1_gradscope.py $D/frozen.json $R/s1_gradscope.json $(for m in $models; do echo $W/$m/checkpoint_final.pt; done) > $L/gradscope.log 2>&1
echo "gradscope exit $?" >> $L/status.log
python stage012_20261103/s1_report.py $R/s1_test $R/s1_gradscope.json $R/s1_report.json > $L/report.txt 2>&1
echo "report exit $? $(date -Is)" >> $L/status.log
