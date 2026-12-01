#!/usr/bin/env bash
# Session 751a803c: keep every SuperDex GPU on a pro5000 host busy. Each line of a queue file is "GPU|WAIT_PATTERN|RUN|EXTRA-ARGS":
# when no process matches WAIT_PATTERN (the job now on GPU), RUN starts on GPU with the v9 base arguments plus EXTRA-ARGS.
# Usage (on the host, in tmux): queue_pro.sh QUEUE_FILE
# WAIT_PATTERNs in one file must differ: the waiting pgrep processes carry their patterns, so equal patterns match each other.
cd ~/superdex
R=runs/stage012_20261103; X=stage012_20261103
COMMON="--wm W0 --chi inf --compile --compile-imagine --wm-graph-step --wm-batch 2048 --policy-ema 0.995 --iterations 6000 --eval-every 300"
V9="--wm-width 4096 --wm-offline $R/s1_data/frozen.json --wm-offline-steps 5 --object-weight 3 --sim-steps 1.5 --pretrain-sim-steps 1.0 --policy-ema-warmup --horizon 16 --wm-bf16 --wm-pretrain 150 --start0-frac 0.1 --policy-lr 4e-4 --wm-micro 20 --wm-steps 20 --compile-mode max-autotune-no-cudagraphs"
log() { echo "$(date -Is) $*" >> $R/pro_queue.log; }
while IFS='|' read -r gpu pattern run extra; do
  [ -z "$gpu" ] && continue
  (
    while pgrep -f -- "$pattern" > /dev/null; do sleep 60; done
    bash $X/s2_launch_pro.sh $gpu $run $COMMON $V9 $extra
    log "queue: start $run on GPU $gpu (v9 base $extra) after '$pattern' ended"
  ) &
done < "$1"
wait
