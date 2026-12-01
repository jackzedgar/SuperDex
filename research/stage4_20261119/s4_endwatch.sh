#!/usr/bin/env bash
# pro5000-1: after a PPO-Sim run logs its "end" event, rank 0 can hang on exit (seed 2 hung 5.5 h after "end" on
# 2026-11-20 20:25, blocking s4_chain1b.sh and leaving 8 GPUs idle). 15 min after "end", SIGKILL that run's leftover
# python processes (matched by their exact --run NAME argument) so the chain proceeds. The checkpoint_final.pt is
# written before "end".
cd ~/superdex
while true; do
  for n in s4_b1_ppo_w8_s3 s4_b1_ppo_w4_s1 s4_b1_ppo_w1_s1; do
    f=runs/stage4_20261119/ppo/$n/rank0.jsonl
    if grep -q '"event": "end"' $f 2>/dev/null && [ $(( $(date +%s) - $(stat -c %Y $f) )) -gt 900 ]; then
      for p in $(pgrep -u "$(whoami)" -f -- "python -u stage4_20261119/s4_ppo.py .*--run $n "); do
        echo "$(date -Is) $n ended, killing leftover pid $p"; kill -9 "$p"
      done
    fi
  done
  sleep 120
done
