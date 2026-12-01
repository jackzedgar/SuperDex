#!/usr/bin/env bash
# Usage (on 1202a): run_1202a.sh LOGNAME python-args...   Runs one job under the 1202a environment, logging to s2_logs/.
cd /export/sun1245/superdex
source stage012_20261103/activate_1202a.sh
export SUPERDEX_NO_COMPILE=1
export CPATH=/export/sun1245/superdex/py312/include/python3.12  # Python headers for Triton (s2_superdex.py --compile)
name=$1; shift
mkdir -p runs/stage012_20261103/logs_1202a
python -u "$@" > runs/stage012_20261103/logs_1202a/$name.log 2>&1
echo "exit $? $(date -Is)" >> runs/stage012_20261103/logs_1202a/$name.log
