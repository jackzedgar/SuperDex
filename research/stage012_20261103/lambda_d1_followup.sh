#!/usr/bin/env bash
# On lambda: is the D1 failure a training-amount problem? (follow-up after D1, 2026-11-04)
#   GPU0: train-vs-development gap of the six final fits (s1_fitgap.py), then gradient-scope extension shard 0/3
#   GPU1, GPU3: gradient-scope extension shards 1/3, 2/3 on 32 states per phase (subset of the D1 states), with the
#         untrained network and all six fits
#   GPU2: W0 s23 continued for 4000 more updates (warm restart, peak 1e-4), checkpoints kept at +1000/+2000/+3000/+4000
#   then GPU0/1: W1 s23 continued the same way once the gradient scope is done
cd ~/projects/dexmimic/superdex
R=runs/stage012_20261103; D=$R/s1_data; W=$R/s1_wm; L=$R/s1_followup_logs; P=$R/s1_gradscope_ext_parts
mkdir -p $L $P
models="untrained:W0 $(for m in W0_s23 W0_s47 W0_s89 W1_s23 W1_s47 W1_s89; do echo -n "$W/$m/checkpoint_final.pt "; done)"
env_on() { export SUPERDEX_GPU_INDEX=$1; source activate_mjw.sh >/dev/null; export SUPERDEX_ROOT=$PWD PYTHONPATH=$PWD/scripts OMP_NUM_THREADS=4; }
cont() { # gpu kind seed
  (env_on $1; python -u stage012_20261103/s1_train_graph.py --manifest $D/frozen.json --normalization $D/norm.pt --kind $2 --seed $3 \
     --init $W/$2_s$3/checkpoint_final.pt --lr-peak 1e-4 --updates 4000 --eval-at 1000,2000,3000,4000 --keep --run ../stage012_20261103/s1_wm/$2_s$3_cont > $L/cont_$2_s$3.log 2>&1
   echo "cont $2 s$3 exit $? $(date -Is)" >> $L/status.log)
}
scope() { # gpu shard
  (env_on $1; GS_STATES=32 GS_SHARD=$2/3 python -u stage012_20261103/s1_gradscope_ext.py $D/frozen.json $P/part$2.json $models > $L/scope_part$2.log 2>&1
   echo "scope part $2 exit $? $(date -Is)" >> $L/status.log)
}
cont 2 W0 23 &
( env_on 0; python -u stage012_20261103/s1_fitgap.py $D/frozen.json $R/s1_fitgap.json $(for m in W0_s23 W0_s47 W0_s89 W1_s23 W1_s47 W1_s89; do echo -n "$W/$m/checkpoint_final.pt "; done) > $L/fitgap.log 2>&1
  echo "fitgap exit $? $(date -Is)" >> $L/status.log; scope 0 0 ) &
scope 1 1 &
scope 3 2 &
until [ "$(grep -c '^scope part' $L/status.log)" -ge 3 ]; do sleep 60; done
(env_on 0; python stage012_20261103/s1_gradscope_ext.py --merge $R/s1_gradscope_ext.json $P/part{0,1,2}.json > $L/scope_merge.log 2>&1; echo "scope merge exit $? $(date -Is)" >> $L/status.log)
cont 0 W1 23 &
wait
