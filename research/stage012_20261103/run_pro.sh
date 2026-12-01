#!/usr/bin/env bash
# Usage (on pro5000-1): run_pro.sh GPU LOGNAME python-args...   Runs one job alone on GPU (1-7), logging to logs_pro/.
cd ~/superdex
export SUPERDEX_GPU_INDEX=$1; shift
source stage012_20261103/activate_pro.sh
export SUPERDEX_NO_COMPILE=1
name=$1; shift
mkdir -p runs/stage012_20261103/logs_pro
python -u "$@" > runs/stage012_20261103/logs_pro/$name.log 2>&1
echo "exit $? $(date -Is)" >> runs/stage012_20261103/logs_pro/$name.log
