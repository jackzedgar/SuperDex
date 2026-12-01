#!/usr/bin/env bash
# Stage 2 run set on 1202a (A100, MPS). Usage: s2_launch.sh RUN_NAME [extra s2_superdex.py args]
# Common configuration: plan defaults scaled per the plan's stage 1-3 note (imagined trajectories and world-model batch
# reduced; stage 4 re-checks at full size): 4092 envs, 300-control buffer per env, 2048 imagined x H=32, WM 10 x 1024 windows, 1500 iterations.
cd /export/sun1245/superdex
name=$1; shift
tmux new-session -d -s "s2_$name" "bash stage012_20261103/run_1202a.sh $name stage012_20261103/s2_superdex.py --run $name --worlds-per-task 341 --imagine 2048 --buffer 300 --njmax 256 --warmup 40 --wm-micro 10 --wm-batch 1024 --iterations 1500 --eval-every 150 $*"
echo "started s2_$name"
