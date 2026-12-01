#!/usr/bin/env bash
# Usage: run_collect.sh QUALITY CHECKPOINT GPU [worlds per task]. Runs the three task slices one after another on one GPU.
set -u
cd "$HOME/projects/dexmimic/superdex"
Q=$1; CK=$2; export SUPERDEX_GPU_INDEX=$3; W=${4:-300}; BUF=${5:-}
source activate_mjw.sh
export SUPERDEX_ROOT=$PWD OMP_NUM_THREADS=2
LOG=runs/large_env_20261101/collect_q$Q
mkdir -p "$LOG"
for r in 0 1 2; do
  python -u large_env_scripts_20261101/collect_large.py --checkpoint "$CK" --quality "$Q" --rank $r --world 3 --worlds-per-task "$W" --controls 100000 --data-root data/a1_dataset/pdf_v1 --max-seconds 14400 ${BUF:+--buffers ${BUF}_rank$r.pt} > "$LOG/rank$r.log" 2>&1
  echo "rank $r exit $? $(date -Is)" >> "$LOG/status.log"
done
echo "all done $(date -Is)" >> "$LOG/status.log"
