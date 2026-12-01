#!/usr/bin/env bash
# Stage 3, the plan's G3 fallbacks on the extended set (capacity, then FiLM), with the v3 fixes (gate + Huber + no object
# code): FILMgz and W4096gz seeds 1-2 on GPUs 0-3 once the W1gz S10 / S35 seeds there end and the extended set is ready.
# Then every s3_v3 fit is scored (test splits; held-out development split for selection) and tabulated.
# Usage (on pro5000-2, in tmux): s3_fallbacks.sh
cd ~/superdex
S=runs/stage3_20261107
M=$S/manifests
until grep -q "set ready" $S/ext.log; do sleep 30; done
SET=$(grep "set ready" $S/ext.log | awk '{print $NF}')
mkdir -p runs/a1_full_20261028/s3_v3_$SET
i=0
for job in "1 FILMgz" "2 FILMgz" "1 W4096gz" "2 W4096gz"; do
  set -- $job
  (
    while tmux has-session -t s3gz_$i 2>/dev/null; do sleep 60; done
    film=0; extra=""
    [ $2 = FILMgz ] && film=1
    [ $2 = W4096gz ] && extra="--width 4096"
    bash -c "export SUPERDEX_GPU_INDEX=$i; source stage012_20261103/activate_pro.sh; unset A1_PORTABLE_MODEL_MANIFEST; export S3_FILM=$film S3_LOSS=huber S3_GATE=1 S3_CODE=zero
      python -u stage3_20261107/s3_train.py --manifest $M/$SET.json --normalization $M/${SET}_norm.pt --kind W1 --seed $1 --run s3_v3_$SET/$2_s$1 \
        --updates 3000 --eval-at 500,1000,1500,2000,2500,3000 --keep --compile --prefetch $extra" > $S/fit3_${SET}_$2_s$1.log 2>&1
  ) &
  i=$((i + 1))
done
wait
until grep -q "extension fits done" $S/ext.log; do sleep 60; done
echo "all v3 fits done $(date)"
for g in 0 1 2 3 4 5 6 7; do
  bash -c "export SUPERDEX_GPU_INDEX=$g; source stage012_20261103/activate_pro.sh; unset A1_PORTABLE_MODEL_MANIFEST; python -u stage3_20261107/s3_eval_all.py $g 8 s3_v3" > $S/eval3c_shard$g.log 2>&1 &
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
echo "v3 table done $(date)"
