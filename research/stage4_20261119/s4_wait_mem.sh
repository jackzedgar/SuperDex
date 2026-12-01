#!/usr/bin/env bash
# Stage 4 (2026-11-23): called at the top of every queue job. Another user's process can take most of a card's memory at our
# job switch (11-22 17:13 and 11-23 07:33: 63.6 GB -> our next job OOM in Warp graph creation, and the worker then burns
# through the queue). Hold until the card has MIN_FREE_MIB free (default 40 GB; our largest job needs ~26 GB), max 12 h.
# Usage: bash stage4_20261119/s4_wait_mem.sh [MIN_FREE_MIB]
min=${1:-40960}
for i in $(seq 1 720); do
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$SUPERDEX_GPU_INDEX" 2>/dev/null)
  [ -n "$free" ] && [ "$free" -ge "$min" ] && { [ $i -gt 1 ] && echo "$(date -Is) s4_wait_mem: gpu $SUPERDEX_GPU_INDEX free $free MiB, go"; exit 0; }
  [ $i = 1 ] && echo "$(date -Is) s4_wait_mem: gpu $SUPERDEX_GPU_INDEX free ${free:-?} MiB < $min, waiting"
  sleep 60
done
exit 0
