#!/usr/bin/env bash
# pro5000-1 G2 PPO-Sim chain (plan G2: PPO-Sim 8 GPU x 3 seeds, 1 GPU and 4 GPU x 1 seed, to convergence; B1 = uniform
# reference starts, the registered trainer on Probe-40, 6000 updates, evaluation every 100 updates).
# 8-GPU seed 1 is running; then seeds 2 and 3 (8 GPUs each, 341 worlds per task = 1705 per GPU); then the 4-GPU run on
# GPUs 0-3 (341 per task: the 8-GPU runs' total batch, so 4 vs 8 GPUs isolates the GPU count) and the 1-GPU run on GPU 4
# (102 per task = 4080 environments, Stage 2's per-GPU PPO-Sim size); GPUs 5-7 and later all free GPUs go to the per-GPU
# queue (jobs held in queue/hold until then, so the workers cannot take a GPU the chain needs).
# (2026-11-20 05:15: --max-updates 6000; the registered trainer otherwise trains to its 48 h limit, --updates is only the
# learning-rate schedule. Seed 1 was stopped at update 6,100 with SIGINT, its clean stop.)
# Usage (on pro5000-1, in tmux): s4_chain1.sh
cd ~/superdex
P="stage4_20261119/s4_ppo.py --updates 6000 --max-updates 6000 --eval-every 100"
waitfor() { while tmux ls 2>/dev/null | grep -q "^$1"; do sleep 60; done; }
run8() {
  for r in 0 1 2 3 4 5 6 7; do
    tmux new -d -s s4b1w8s$1_r$r "bash stage4_20261119/s4_run.sh $r s4_b1_ppo_w8_s$1_r$r $P --run s4_b1_ppo_w8_s$1 --rank $r --world 8 --port $2 --seed $1 --worlds-per-task 341"
  done
  echo "$(date -Is) started B1 8-GPU seed $1"
}
while tmux ls 2>/dev/null | grep -q "^s4b1w8s1_"; do sleep 30; done; run8 2 29612; sleep 300
waitfor s4b1w8s2_; sleep 30; run8 3 29613; sleep 300
waitfor s4b1w8s3_; sleep 30
for r in 0 1 2 3; do
  tmux new -d -s s4b1w4s1_r$r "bash stage4_20261119/s4_run.sh $r s4_b1_ppo_w4_s1_r$r $P --run s4_b1_ppo_w4_s1 --rank $r --world 4 --port 29614 --seed 1 --worlds-per-task 341"
done
tmux new -d -s s4b1w1s1 "bash stage4_20261119/s4_run.sh 4 s4_b1_ppo_w1_s1 $P --run s4_b1_ppo_w1_s1 --rank 0 --world 1 --port 29615 --seed 1 --worlds-per-task 102"
echo "$(date -Is) started B1 4-GPU and 1-GPU"
sleep 300
mkdir -p stage4_20261119/queue/hold
mv stage4_20261119/queue/hold/* stage4_20261119/queue/pending/ 2>/dev/null
echo "$(date -Is) released held jobs"
