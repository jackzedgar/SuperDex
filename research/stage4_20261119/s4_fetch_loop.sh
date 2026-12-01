#!/usr/bin/env bash
# Retry the full-source fetch (2 workers, back-off on HTTP 429) until a pass ends with no failure (at most 30 passes).
cd ~/superdex
source stage012_20261103/activate_pro.sh
export CUDA_VISIBLE_DEVICES=
for pass in $(seq 30); do
  python -u stage4_20261119/s4_fetch_all.py --workers 2 2>&1 | grep "event" >> runs/stage4_20261119/fetch_all.log
  tail -1 runs/stage4_20261119/fetch_all.log | grep -q "\"failed\": \[\]" && break
  sleep 300
done
echo "fetch loop ended $(date)" >> runs/stage4_20261119/fetch_all.log
