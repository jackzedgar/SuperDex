#!/usr/bin/env bash
# E4's B3 arms (plan: "B3 fine-tune / scratch 3"), added 2026-11-28: B3 (PPO + value-guided resets, the registered trainer)
# on the 20 E4 trajectories, 6000 updates, 1 GPU, ~4,096 environments, eval on the E4 set (50 rollouts per trajectory).
#   ft      --init-policy = B3-all seed 1's newest checkpoint (frozen copy checkpoint_e4init.pt; B3-all is still training)
#   scratch from a fresh policy
# Same job shape as the E2 B3 jobs (32x_37_*: s4_wait_mem, checkpoint_final.pt). Queue file 39_e4_<arm>_b3_s<k>.sh.
# Usage (on the host, ~/superdex): mk_e4_b3.sh ARM "SEEDS"      ARM = ft | scratch
cd ~/superdex
S=runs/stage4_20261119
arm=$1; seeds=$2
tasks=$S/sets/e4.json
n=$(python3 -c "import json; print(len(json.load(open('$tasks'))))")
w=$(( (4096 + n / 2) / n ))
init=""
if [ "$arm" = ft ]; then
  ck=$S/ppo/s4_e2_all_b3_w1_s1/checkpoint_e4init.pt
  [ -f $ck ] || { echo "missing $ck"; exit 1; }
  init="--init-policy $ck"
fi
for s in $seeds; do
  run=s4_e4_${arm}_b3_w1_s$s
  port=$((30000 + $(echo -n $run | cksum | cut -d" " -f1) % 20000))
  f=stage4_20261119/queue/.staged/39_e4_${arm}_b3_s$s.sh
  {
    echo "cd ~/superdex"; echo "source stage012_20261103/activate_pro.sh"; echo "bash stage4_20261119/s4_wait_mem.sh"
    echo "unset A1_PORTABLE_MODEL_MANIFEST"; echo "export S4_STREAMS=32 CUDA_DEVICE_MAX_CONNECTIONS=32"
    echo "D=$S/ppo/$run"
    echo "[ -f \$D/checkpoint_final.pt ] || python -u stage4_20261119/s4_ppo.py --tasks $tasks --run $run --rank 0 --world 1 --port $port --seed $s --worlds-per-task $w --updates 6000 --max-updates 6000 --eval-every 300 --reset value_guided $init"
    echo "P=\$D/checkpoint_final.pt"
    echo "python -u stage4_20261119/s4_eval.py \$P $tasks $S/eval/${run}_train.json --rollouts 50"
  } > $f
  ( flock 9; mv $f stage4_20261119/queue/pending/ ) 9>stage4_20261119/queue/.lock
  echo "queued 39_e4_${arm}_b3_s$s ($n tasks x $w worlds)"
done
