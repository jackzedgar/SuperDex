#!/usr/bin/env bash
# On lambda: gradient cosine vs training amount (follow-up after D1, 2026-11-04).
# Runs s1_gradscope_ext.py (same 160 states and perturbations as s1_gradscope_ext.json) on GPUs 1 and 3, two shards,
# for every continuation checkpoint (W0/W1 s23 at 3000-6000 updates) as soon as it exists; checkpoints that appear
# together share one simulator pass. W0_s23 final (2000 updates) rides along in the first pass as a repeat check.
cd ~/projects/dexmimic/superdex
R=runs/stage012_20261103; D=$R/s1_data; W=$R/s1_wm; L=$R/s1_followup_logs; P=$R/s1_gradscope_curve_parts
mkdir -p $L $P
env_on() { export SUPERDEX_GPU_INDEX=$1; source activate_mjw.sh >/dev/null; export SUPERDEX_ROOT=$PWD PYTHONPATH=$PWD/scripts OMP_NUM_THREADS=4; }
want="W0_s23_cont/checkpoint_03000 W0_s23_cont/checkpoint_04000 W0_s23_cont/checkpoint_05000 W0_s23_cont/checkpoint_06000
      W1_s23_cont/checkpoint_03000 W1_s23_cont/checkpoint_04000 W1_s23_cont/checkpoint_05000 W1_s23_cont/checkpoint_06000"
done_list=$L/curve_done.txt; touch $done_list
pass=0
while :; do
  todo=""; left=0
  for c in $want; do
    grep -qx "$c" $done_list && continue
    left=$((left + 1)); [ -f $W/$c.pt ] && todo="$todo $c"
  done
  [ $left -eq 0 ] && break
  if [ -z "$todo" ]; then sleep 120; continue; fi
  pass=$((pass + 1)); models=""
  [ $pass -eq 1 ] && models="$W/W0_s23/checkpoint_final.pt"
  for c in $todo; do models="$models $W/$c.pt"; done
  echo "curve pass $pass start:$todo $(date -Is)" >> $L/status.log
  for k in 0 1; do
    gpu=$([ $k -eq 0 ] && echo 1 || echo 3)
    (env_on $gpu; GS_STATES=32 GS_SHARD=$k/2 python -u stage012_20261103/s1_gradscope_ext.py $D/frozen.json $P/pass${pass}_part$k.json $models > $L/curve_pass${pass}_part$k.log 2>&1
     echo "curve pass $pass part $k exit $? $(date -Is)" >> $L/status.log) &
  done
  wait
  (env_on 1; python stage012_20261103/s1_gradscope_ext.py --merge $R/s1_gradscope_curve_pass$pass.json $P/pass${pass}_part{0,1}.json > $L/curve_merge$pass.log 2>&1
   echo "curve pass $pass merge exit $? $(date -Is)" >> $L/status.log)
  for c in $todo; do echo "$c" >> $done_list; done
done
echo "curve all done $(date -Is)" >> $L/status.log
