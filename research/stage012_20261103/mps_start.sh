#!/usr/bin/env bash
# Start a user-level MPS control daemon for the SuperDex jobs on 1202a.
source /export/sun1245/superdex/stage012_20261103/activate_1202a.sh
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
nvidia-cuda-mps-control -d && echo "MPS daemon started"
