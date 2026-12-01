#!/usr/bin/env bash
# Stage 4 G3 capacity control (plan: 3x2048 vs 4x4096): Stage 3's final world model W1gzT750 (W1 + object gate +
# increment-scaled Huber loss + BPS code zeroed, 750 updates) refit at 4 hidden layers of width 4096 on the nested sets
# (S10 and S60 first: G3's verdict pair; then S35 and S84), seeds 1-3, each scored like Stage 3 (s4_g3_eval.py).
# Usage (on pro5000-2): s4_queue_g3.sh
cd ~/superdex
Q=stage4_20261119/queue/pending
M=runs/stage3_20261107/manifests
i=0
for set in S10 S60 S35 S84; do for s in 1 2 3; do
  i=$((i + 1))
  cat > $Q/21_g3x4_$(printf %02d $i)_${set}_s$s.sh <<JOB
cd ~/superdex
source stage012_20261103/activate_pro.sh
unset A1_PORTABLE_MODEL_MANIFEST
export S3_LOSS=huber S3_GATE=1 S3_CODE=zero S3_DEPTH=4
F=runs/a1_full_20261028/s3_v3_$set/W1gzT750x4_s$s
[ -f \$F/summary.json ] || python -u stage3_20261107/s3_train.py --manifest $M/$set.json --normalization $M/${set}_norm.pt --kind W1 --seed $s \
  --run s3_v3_$set/W1gzT750x4_s$s --updates 750 --eval-at 150,300,450,600,750 --keep --compile --prefetch --width 4096
python -u stage4_20261119/s4_g3_eval.py \$F
JOB
done; done
ls $Q
