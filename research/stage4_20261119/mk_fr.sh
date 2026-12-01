#!/usr/bin/env bash
# 2026-11-30: SuperDex with failure-rate starts at E2's headline scales. E5 (12k iterations, 3 seeds per cell, all four scales
# complete for failure_rate and the method arm) shows --start-scheme failure_rate (BeyondMimic hazard EMA, 5-bin look-ahead,
# uniform floor 0.1, settling anchors) above the method's capped mixture at 50 / 200 / 500 trajectories (47.40 / 36.76 / 31.08
# vs 43.09 / 35.06 / 29.44; tie at 20: 63.20 vs 63.27). One change to the method's jobs, --start-scheme failure_rate:
#   e2_500fr = the D3-retest job (e2_500d3: 11,000 iterations, cap 12.5 GPU-h), train split   -> queue 39_e2_500fr_superdex_s<k>
#   e2_allfr = the E2-all job (12,000 iterations, cap 30, --host-tables), train / L2 / L3       -> queue 39_e2_allfr_superdex_s<k>
# The E2-all job starts with a 20-task, 3-iteration smoke run with the same flags (as the 07_e2_all jobs).
# Usage (on the host, ~/superdex): mk_fr.sh 500 "1 3 5"  |  mk_fr.sh all "2 4"   (DRY=1: write to queue/.staged only)
cd ~/superdex
S=runs/stage4_20261119
n=$1; seeds=$2
V="--compile --compile-imagine --wm-graph-step --compile-mode max-autotune-no-cudagraphs --imagine 2048 --buffer 300 --njmax 256 --warmup 40 --wm W2 --chi inf --wm-batch 2048 --wm-width 4096 --wm-offline-steps 5 --object-weight 3 --sim-steps 1.5 --pretrain-sim-steps 1.0 --policy-ema-warmup --horizon 16 --wm-bf16 --wm-pretrain 150 --start0-frac 0.1 --policy-lr 4e-4 --wm-micro 20 --wm-steps 20 --policy-steps 3 --policy-ema 0.998 --wm-loss huber"
for s in $seeds; do
  run=s4_e2_${n}fr_superdex_s$s
  f=stage4_20261119/queue/.staged/39_e2_${n}fr_superdex_s$s.sh
  {
    sed -n '2,7p' stage4_20261119/mk_fr.sh
    echo "cd ~/superdex"; echo "source stage012_20261103/activate_pro.sh"; echo "bash stage4_20261119/s4_wait_mem.sh"
    echo "unset A1_PORTABLE_MODEL_MANIFEST"; echo "export S4_STREAMS=32 CUDA_DEVICE_MAX_CONNECTIONS=32"
    if [ "$n" = 500 ]; then
      echo "[ -f runs/stage012_20261103/s2/$run/checkpoint_final.pt ] || python -u stage012_20261103/s2_superdex.py --run $run --seed $s $V --wm-offline $S/manifests/e2_500_refreplay.json --tasks $S/sets/e2_500.json --anchors $S/anchors_full/all --worlds-per-task 8 --iterations 11000 --eval-every 600 --max-gpu-hours 12.5 --max-seconds 259200 --start-scheme failure_rate"
      echo "[ -f $S/eval/${run}_train.json ] || python -u stage4_20261119/s4_eval.py runs/stage012_20261103/s2/$run/checkpoint_final.pt $S/sets/e2_500.json $S/eval/${run}_train.json --rollouts 50"
    else
      echo "rm -rf runs/stage012_20261103/s2/s4_smoke_frht_s$s"
      echo "python -u stage012_20261103/s2_superdex.py --run s4_smoke_frht_s$s --seed $s $V --wm-offline $S/manifests/e2_20_refreplay.json --tasks $S/sets/e2_20.json --anchors $S/anchors_full/all --worlds-per-task 3 --iterations 3 --eval-every 1000000 --max-gpu-hours 30.0 --max-seconds 864000 --host-tables --start-scheme failure_rate || exit 1"
      echo "[ -f runs/stage012_20261103/s2/$run/checkpoint_final.pt ] || python -u stage012_20261103/s2_superdex.py --run $run --seed $s $V --wm-offline $S/manifests/e2_all_refreplay.json --tasks $S/sets/e2_all.json --anchors $S/anchors_full/all --worlds-per-task 3 --iterations 12000 --eval-every 1200 --max-gpu-hours 30.0 --max-seconds 864000 --host-tables --start-scheme failure_rate"
      for sp in train:e2_all L2:l2 L3:l3; do
        echo "[ -f $S/eval/${run}_${sp%%:*}.json ] || python -u stage4_20261119/s4_eval.py runs/stage012_20261103/s2/$run/checkpoint_final.pt $S/sets/${sp#*:}.json $S/eval/${run}_${sp%%:*}.json --rollouts 50"
      done
    fi
  } > $f
  [ -n "$DRY" ] && { echo "staged $f"; continue; }
  ( flock 9; mv $f stage4_20261119/queue/pending/ ) 9>stage4_20261119/queue/.lock
  echo "queued 39_e2_${n}fr_superdex_s$s"
done
