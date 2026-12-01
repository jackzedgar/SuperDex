#!/usr/bin/env bash
# Stage 4 (2026-11-25): PPO-Sim (B3) runs at 200 / 500 / all trajectories stop at train_large_ppo.py's default
# --max-seconds 172800 (48 h wall clock) long before --updates 6000 (B3-200 ~73 h, B3-500 ~120 h, B3-all ~200 h).
# For each original queue job named on the command line this writes queue/.staged/06_ppocont_<job>: once the watcher
# (s4_ppo_continue_watch.sh) sees the run's checkpoint_final.pt, the job resumes training from it with the same
# arguments plus --max-seconds 2000000 --resume, and re-evaluates the final policy (update 6000) on the train set, L2
# and L3 (the 48 h evaluations are moved to eval/truncated_48h/). If the run already reached update 6000 it does nothing.
# Usage (on the host that ran the job, from ~/superdex): bash stage4_20261119/s4_ppo_continue.sh 32x_37_e2_200_b3_s1 ...
set -e
cd ~/superdex/stage4_20261119/queue
for job in "$@"; do
  src=$(ls running/$job.sh.gpu* done/$job.sh 2>/dev/null | head -1)
  [ -n "$src" ] || { echo "no job file for $job"; exit 1; }
  D=$(sed -n 's/^D=//p' "$src")
  run=$(basename "$D")
  cmd=$(grep -o 'python -u stage4_20261119/s4_ppo.py .*' "$src")
  tasks=$(echo "$cmd" | sed -n 's/.*--tasks \([^ ]*\).*/\1/p')
  [ -n "$D" ] && [ -n "$cmd" ] && [ -n "$tasks" ] || { echo "cannot parse $src"; exit 1; }
  E=runs/stage4_20261119/eval
  out=.staged/06_ppocont_$job.sh
  cat > $out.tmp <<EOF
cd ~/superdex
source stage012_20261103/activate_pro.sh
bash stage4_20261119/s4_wait_mem.sh
unset A1_PORTABLE_MODEL_MANIFEST
export S4_STREAMS=32 CUDA_DEVICE_MAX_CONNECTIONS=32
D=$D
upd() { python -c "import torch,sys; print(torch.load(sys.argv[1], map_location='cpu', weights_only=False)['update'])" "\$1"; }
U=\$(upd \$D/checkpoint_final.pt)
echo "checkpoint_final update \$U"
[ "\$U" -ge 6000 ] && exit 0
cp \$D/checkpoint_final.pt \$D/checkpoint_resume_\$U.pt
$cmd --max-seconds 2000000 --resume \$D/checkpoint_resume_\$U.pt
U2=\$(upd \$D/checkpoint_final.pt)
echo "checkpoint_final update after resume \$U2"
[ "\$U2" -ge 6000 ] || exit 1
mkdir -p $E/truncated_48h
for s in train L2 L3; do [ -f $E/${run}_\$s.json ] && mv $E/${run}_\$s.json $E/truncated_48h/; done
P=\$D/checkpoint_final.pt
python -u stage4_20261119/s4_eval.py \$P $tasks $E/${run}_train.json --rollouts 50
python -u stage4_20261119/s4_eval.py \$P runs/stage4_20261119/sets/l2.json $E/${run}_L2.json --rollouts 50
python -u stage4_20261119/s4_eval.py \$P runs/stage4_20261119/sets/l3.json $E/${run}_L3.json --rollouts 50
EOF
  mv $out.tmp $out
  echo "staged $out ($D)"
done
