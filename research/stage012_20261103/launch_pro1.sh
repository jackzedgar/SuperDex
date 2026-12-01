#!/usr/bin/env bash
# Session 751a803c: stages 0-2 on pro5000-1 (8x RTX PRO 5000 72GB; GPU 0 is another user's, SuperDex uses 1-7, one run per GPU).
# Code, Probe-12 task data, compiled models and stage-0 anchors are copied from 1202a; the stage-1 reference-replay data is
# collected again here with the same script, partition and per-task seeds (the Mac -> pro5000-1 link is ~0.7 MB/s).
#   - stage 0: pooled-simulation throughput on Probe-12 (s0_bench.py sim, 341 worlds per task)
#   - stage 1: s1_collect.py, 4 ranks on GPUs 1-4 (the lambda partition), then s1_freeze.py -> s1_data/frozen.json
#   - stage 2: PPO-Sim s1-s3 on GPUs 5-7 at once (470 updates, the registered budget); v7 s1-s4 on GPUs 1-4 after the freeze
exec > ~/superdex/runs/stage012_20261103/launch_pro1.out 2>&1
cd ~/superdex
R=runs/stage012_20261103; X=stage012_20261103
mkdir -p $R/logs_pro $R/s2
log() { echo "$(date -Is) $*" >> $R/pro_queue.log; }
for s in 1 2 3; do
  g=$((4 + s))
  tmux new-session -d -s ppo_s$s "bash $X/run_pro.sh $g ppo_pro_s$s $X/s2_ppo.py --run ppo_pro_s$s --seed $s --worlds-per-task 341 --updates 470 --max-updates 470 --eval-every 60"
  log "start ppo_pro_s$s on GPU $g (PPO-Sim, 470 updates)"
done
BENCH_OUT=$R/pro_bench.jsonl bash $X/run_pro.sh 1 s0_bench_sim $X/s0_bench.py sim $X/probe12_tasks.json 341
log "stage 0 bench: $(tail -n 2 $R/logs_pro/s0_bench_sim.log | head -n 1)"
for r in 0 1 2 3; do
  tmux new-session -d -s s1c_$r "bash $X/run_pro.sh $((r + 1)) s1_collect_r$r $X/s1_collect.py --rank $r --world 4 --data-root data/stage012/s1_refreplay"
done
log "stage 1 collection started (4 ranks, GPUs 1-4)"
sleep 120
while pgrep -f "s1_collect.py --rank" > /dev/null; do sleep 60; done
log "stage 1 collection done: $(cat data/stage012/s1_refreplay/summary_rank*.json | python -c 'import json,sys; print(sys.stdin.read()[:400])' 2>&1 | tr -d '\n' | cut -c1-400)"
bash $X/run_pro.sh 1 s1_freeze $X/s1_freeze.py data/stage012/s1_refreplay $R/s1_data/frozen.json
log "stage 1 freeze: $(tail -n 2 $R/logs_pro/s1_freeze.log | tr -d '\n' | cut -c1-300)"
COMMON="--wm W0 --chi inf --compile --compile-imagine --wm-graph-step --wm-batch 2048 --policy-ema 0.995 --iterations 6000 --eval-every 300"
V7="--wm-width 4096 --wm-offline $R/s1_data/frozen.json --wm-offline-steps 5 --object-weight 3 --sim-steps 1.5 --pretrain-sim-steps 1.0 --policy-ema-warmup --horizon 16 --wm-bf16 --wm-pretrain 150 --start0-frac 0.1 --policy-lr 4e-4 --wm-micro 20 --wm-steps 20"
for s in 1 2 3 4; do
  bash $X/s2_launch_pro.sh $s fastwide_obj3_v5wm20_pro_s$s --seed $s $COMMON $V7
  log "start fastwide_obj3_v5wm20_pro_s$s on GPU $s (v7)"
done
