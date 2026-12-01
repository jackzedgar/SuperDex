#!/usr/bin/env bash
# Session 751a803c: start one PPO-Sim seed (same arguments as launch_pro2.sh) on GPU once no process matches WAIT_PATTERN.
# Usage (on pro5000-2, in tmux): ppo_after.sh GPU SEED WAIT_PATTERN
# WAIT_PATTERN is on this script's own command line, so write it so that it cannot match itself, e.g. "--run NAME_s[3] ".
cd ~/superdex
X=stage012_20261103; g=$1; s=$2; pattern=$3
while pgrep -f -- "$pattern" > /dev/null; do sleep 60; done
tmux new-session -d -s ppo_s$s "bash $X/run_pro.sh $g ppo_pro_s$s $X/s2_ppo.py --run ppo_pro_s$s --seed $s --worlds-per-task 341 --updates 470 --max-updates 470 --eval-every 60"
echo "$(date -Is) start ppo_pro_s$s on pro5000-2 GPU $g (PPO-Sim, 470 updates) after '$pattern' ended" >> runs/stage012_20261103/pro_queue.log
