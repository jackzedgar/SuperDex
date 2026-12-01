#!/usr/bin/env bash
# Stage 3 after the fits: score every finished fit (s3_eval_all.py, 8 GPU shards), then write the G3 report.
# Usage (on pro5000-2, in tmux): s3_after.sh
cd ~/superdex
S=runs/stage3_20261107
until grep -q "fits done" $S/fits.log; do sleep 60; done
for g in 0 1 2 3 4 5 6 7; do
  bash -c "export SUPERDEX_GPU_INDEX=$g; source stage012_20261103/activate_pro.sh; unset A1_PORTABLE_MODEL_MANIFEST; python -u stage3_20261107/s3_eval_all.py $g 8" > $S/eval_shard$g.log 2>&1 &
done
wait
bash -c "source stage012_20261103/activate_pro.sh; python stage3_20261107/s3_report.py" > $S/report.log 2>&1
echo "report done"
