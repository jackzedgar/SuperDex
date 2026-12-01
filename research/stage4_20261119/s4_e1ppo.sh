#!/usr/bin/env bash
# E1 PPO-Sim baselines on Hard-50 as 1-GPU queue jobs on pro5000-2 (the registered trainer, world 1, ~4,100 environments =
# Stage 2's per-GPU PPO-Sim size; concurrent task physics as for every E1 method): B1 uniform, B2 failure-rate (BeyondMimic),
# B3 value-guided (DexMimic), seeds 1-3, 6000 updates; each job ends with s4_eval.py on its last saved policy.
# (8-GPU replicates on pro5000-1 need the Hard-50 tasks synced there.)  Usage (on pro5000-2, in tmux): s4_e1ppo.sh
cd ~/superdex
S=runs/stage4_20261119
while [ ! -f $S/sets/hard50.json ]; do sleep 120; done
n=$(python3 -c "import json; print(len(json.load(open('$S/sets/hard50.json'))))")
w=$(( (4096 + n / 2) / n ))
i=0
for m in "b1 uniform" "b2 failure_rate" "b3 value_guided"; do set -- $m; i=$((i + 1))
  for s in 1 2 3; do run=s4_e1_${1}_w1_s$s
    cat > stage4_20261119/queue/pending/32_e1_${1}_s$s.sh <<JOB
cd ~/superdex
source stage012_20261103/activate_pro.sh
unset A1_PORTABLE_MODEL_MANIFEST
export S4_STREAMS=32 CUDA_DEVICE_MAX_CONNECTIONS=32
D=$S/ppo/$run
[ -f \$D/policy_006000.pt ] || python -u stage4_20261119/s4_ppo.py --tasks $S/sets/hard50.json --run $run --rank 0 --world 1 --port $((29720 + 10 * i + s)) --seed $s --worlds-per-task $w --updates 6000 --max-updates 6000 --eval-every 300 --reset $2
P=\$(ls \$D/policy_*.pt | sort | tail -1)
python -u stage4_20261119/s4_eval.py \$P $S/sets/hard50.json $S/eval/${run}_train.json --rollouts 50
JOB
  done
done
ls stage4_20261119/queue/pending | grep 32_e1
