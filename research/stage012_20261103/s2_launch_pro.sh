#!/usr/bin/env bash
# Stage 2 run on pro5000-1, alone on one GPU. Usage: s2_launch_pro.sh GPU RUN_NAME [extra s2_superdex.py args]
# Same base arguments as s2_launch.sh on 1202a; later arguments override them.
cd ~/superdex
gpu=$1; name=$2; shift 2
tmux new-session -d -s "s2_$name" "bash stage012_20261103/run_pro.sh $gpu $name stage012_20261103/s2_superdex.py --run $name --worlds-per-task 341 --imagine 2048 --buffer 300 --njmax 256 --warmup 40 --wm-micro 10 --wm-batch 1024 --iterations 1500 --eval-every 150 $*"
echo "started s2_$name on GPU $gpu"
