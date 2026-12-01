#!/usr/bin/env bash
# Fill GPUs 2-7 while s3_reg.sh's second round (W1gzT750 S60 seeds 3-4) runs on GPUs 0-1: W1gzT750 on the extended set
# (S84 seeds 1-4, GPUs 2-5) and W1gzT500 (500 updates) on S60 seeds 1-2 (GPUs 6-7), then score them.
# Usage (on pro5000-2, in tmux): s3_t750more.sh
cd ~/superdex
S=runs/stage3_20261107
M=$S/manifests
until [ $(ls runs/a1_full_20261028/s3_v3_S10/W1gzT750_s*/summary.json runs/a1_full_20261028/s3_v3_S35/W1gzT750_s*/summary.json 2>/dev/null | wc -l) -ge 8 ]; do sleep 30; done
g=2
for job in "S84 1 W1gzT750 750 150,300,450,600,750" "S84 2 W1gzT750 750 150,300,450,600,750" "S84 3 W1gzT750 750 150,300,450,600,750" \
           "S84 4 W1gzT750 750 150,300,450,600,750" "S60 1 W1gzT500 500 100,200,300,400,500" "S60 2 W1gzT500 500 100,200,300,400,500"; do
  set -- $job
  bash -c "export SUPERDEX_GPU_INDEX=$g; source stage012_20261103/activate_pro.sh; unset A1_PORTABLE_MODEL_MANIFEST; export S3_LOSS=huber S3_GATE=1 S3_CODE=zero
    python -u stage3_20261107/s3_train.py --manifest $M/$1.json --normalization $M/$1_norm.pt --kind W1 --seed $2 --run s3_v3_$1/$3_s$2 \
      --updates $4 --eval-at $5 --keep --compile --prefetch" > $S/fit3_$1_$3_s$2.log 2>&1 &
  g=$((g + 1))
done
wait
until grep -q "nested design of" $S/reg.log; do sleep 30; done
for g in 0 1 2 3 4 5 6 7; do
  bash -c "export SUPERDEX_GPU_INDEX=$g; source stage012_20261103/activate_pro.sh; unset A1_PORTABLE_MODEL_MANIFEST; python -u stage3_20261107/s3_eval_all.py $g 8 s3_v3" > $S/eval3m_shard$g.log 2>&1 &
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
echo "t750more scored $(date)"
