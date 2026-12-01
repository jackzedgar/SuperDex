#!/usr/bin/env bash
# PPO-Sim baseline queue jobs on one task set (1-GPU, the registered trainer, ~4,096 environments, 6000 updates, concurrent task
# physics as for every Stage 4 method), each followed by s4_eval.py on its last saved policy (train set + extra sets).
# Usage (on pro5000-2): s4_ppo_jobs.sh SETNAME TASKS_JSON PRIO "b1 b2 b3" "1 2 3" [EVALNAME=FILE ...]
cd ~/superdex
S=runs/stage4_20261119
set_name=$1; tasks=$2; prio=$3; methods=$4; seeds=$5; shift 5
n=$(python3 -c "import json; print(len(json.load(open('$tasks'))))")
w=$(( (4096 + n / 2) / n )); [ $w -lt 2 ] && w=2
declare -A RESET=([b1]=uniform [b2]=failure_rate [b3]=value_guided)
for m in $methods; do for s in $seeds; do
  run=s4_${set_name}_${m}_w1_s$s
  port=$((30000 + $(echo -n $run | cksum | cut -d" " -f1) % 20000))
  {
    echo "cd ~/superdex"; echo "source stage012_20261103/activate_pro.sh"; echo "unset A1_PORTABLE_MODEL_MANIFEST"
    echo "export S4_STREAMS=32 CUDA_DEVICE_MAX_CONNECTIONS=32"
    echo "D=$S/ppo/$run"
    echo "[ -f \$D/policy_006000.pt ] || python -u stage4_20261119/s4_ppo.py --tasks $tasks --run $run --rank 0 --world 1 --port $port --seed $s --worlds-per-task $w --updates 6000 --max-updates 6000 --eval-every 300 --reset ${RESET[$m]}"
    echo "P=\$(ls \$D/policy_*.pt | sort | tail -1)"
    echo "python -u stage4_20261119/s4_eval.py \$P $tasks $S/eval/${run}_train.json --rollouts 50"
    for e in "$@"; do echo "python -u stage4_20261119/s4_eval.py \$P ${e#*=} $S/eval/${run}_${e%%=*}.json --rollouts 50"; done
  } > stage4_20261119/queue/pending/${prio}_${set_name}_${m}_s$s.sh
  echo "${prio}_${set_name}_${m}_s$s ($n tasks x $w worlds)"
done; done
