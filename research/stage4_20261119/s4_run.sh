#!/usr/bin/env bash
# Stage 4 job runner: one process on GPU $1, environment as activate_pro.sh but with the Stage 4 compiled-model manifest
# (all 40 Probe-40 tasks); log to runs/stage4_20261119/logs/NAME.log.
# Usage: s4_run.sh GPU NAME python-args...
cd ~/superdex
export SUPERDEX_GPU_INDEX=$1; shift
source stage012_20261103/activate_pro.sh
export A1_PORTABLE_MODEL_MANIFEST=runs/a1_full_20261028/portable_models_s4/manifest.json
name=$1; shift
mkdir -p runs/stage4_20261119/logs
python -u "$@" > runs/stage4_20261119/logs/$name.log 2>&1
echo "exit $? $(date -Is)" >> runs/stage4_20261119/logs/$name.log
