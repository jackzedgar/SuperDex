#!/usr/bin/env bash
# Stage 3 budget check: every set so far trains 3000 updates with object-balanced sampling, so a larger set sees each of
# its objects less often. W1gzL = W1gz with 6000 updates, seeds 1-2 on S60 and S84, on GPUs 4-7 once the extension fits
# there end. Then the new fits are scored like the others and the v3 table rewritten.
# Usage (on pro5000-2, in tmux): s3_long.sh
cd ~/superdex
S=runs/stage3_20261107
M=$S/manifests
until grep -q "extension fits done" $S/ext.log; do sleep 60; done
g=4
for job in "S60 1" "S60 2" "S84 1" "S84 2"; do
  set -- $job
  bash -c "export SUPERDEX_GPU_INDEX=$g; source stage012_20261103/activate_pro.sh; unset A1_PORTABLE_MODEL_MANIFEST; export S3_LOSS=huber S3_GATE=1 S3_CODE=zero
    python -u stage3_20261107/s3_train.py --manifest $M/$1.json --normalization $M/$1_norm.pt --kind W1 --seed $2 --run s3_v3_$1/W1gzL_s$2 \
      --updates 6000 --eval-at 1000,2000,3000,4000,5000,6000 --keep --compile --prefetch" > $S/fit3_$1_W1gzL_s$2.log 2>&1 &
  g=$((g + 1))
done
wait
until grep -q "v3 table done" $S/fallbacks.log; do sleep 60; done
for g in 0 1 2 3 4 5 6 7; do
  bash -c "export SUPERDEX_GPU_INDEX=$g; source stage012_20261103/activate_pro.sh; unset A1_PORTABLE_MODEL_MANIFEST; python -u stage3_20261107/s3_eval_all.py $g 8 s3_v3" > $S/eval3d_shard$g.log 2>&1 &
done
wait
i=0
for d in $S/eval_s3_v3/*; do
  [ -f $d/heldout_dev/s3_summary.json ] && continue
  ck=$(python3 -c "import json; print(json.load(open('$d/selected.json'))['checkpoint'])")
  bash -c "export SUPERDEX_GPU_INDEX=$((i % 8)); source stage012_20261103/activate_pro.sh; unset A1_PORTABLE_MODEL_MANIFEST; python -u stage3_20261107/s3_eval.py $ck $M/heldout.json $d/heldout_dev --split development" > /dev/null 2>&1 &
  i=$((i + 1))
done
wait
.venv-mjw/bin/python $S/s3_v3_table.py > $S/s3_v3_table.txt
echo "v3 table with long fits done $(date)"
