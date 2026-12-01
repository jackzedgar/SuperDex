#!/usr/bin/env bash
# Stage 3 regularization screen, then its follow-up (rule fixed 2026-11-18 07:10 Beijing, before any screen result):
# score the 8 screen fits on S60 (W1024gz 3x1024, W1gzS 1500 updates, W1gzW AdamW weight decay 0.5, W1024gzS both; seeds
# 1-2; W1gzT750 / W1gzT1000 = 750 / 1000 updates, added 07:45 before their results), then pick the variant with the
# lowest held-out development mean; if it beats W1gz at S60 (5.33 mm), run its
# nested design (S10 and S35 seeds 1-4, S60 seeds 3-4) on the 8 GPUs; score everything and rewrite the v3 table.
# Usage (on pro5000-2, in tmux): s3_reg.sh
cd ~/superdex
S=runs/stage3_20261107
M=$S/manifests
while tmux ls 2>/dev/null | grep -q "^s3[rt]_"; do sleep 60; done
score() {
  for g in 0 1 2 3 4 5 6 7; do
    bash -c "export SUPERDEX_GPU_INDEX=$g; source stage012_20261103/activate_pro.sh; unset A1_PORTABLE_MODEL_MANIFEST; python -u stage3_20261107/s3_eval_all.py $g 8 s3_v3" > $S/eval3r_shard$g.log 2>&1 &
  done
  wait
  local i=0
  for d in $S/eval_s3_v3/*; do
    [ -f $d/heldout_dev/s3_summary.json ] && continue
    ck=$(python3 -c "import json; print(json.load(open('$d/selected.json'))['checkpoint'])")
    bash -c "export SUPERDEX_GPU_INDEX=$((i % 8)); source stage012_20261103/activate_pro.sh; unset A1_PORTABLE_MODEL_MANIFEST; python -u stage3_20261107/s3_eval.py $ck $M/heldout.json $d/heldout_dev --split development" > /dev/null 2>&1 &
    i=$((i + 1))
  done
  wait
  .venv-mjw/bin/python $S/s3_v3_table.py > $S/s3_v3_table.txt
}
score
echo "screen scored $(date)"
PICK=$(.venv-mjw/bin/python - <<'EOF'
import json, glob, numpy as np
S = "runs/stage3_20261107/eval_s3_v3"
def hdev(v):
    vals = [np.mean([o["position_median_mm"] for o in json.load(open(p))["metrics"]["H8_balanced"]["per_object"].values()]) for p in glob.glob(f"{S}/S60_{v}_s*/heldout_dev/s3_summary.json")]
    return np.mean(vals) if vals else 99
base = hdev("W1gz")
best = min(("W1024gz", "W1gzS", "W1gzW", "W1024gzS", "W1gzT750", "W1gzT1000"), key=hdev)
print(best if hdev(best) < base else "none")
EOF
)
echo "pick: $PICK"
[ "$PICK" = none ] && exit 0
updates=3000; marks=500,1000,1500,2000,2500,3000; ex=""; wd=""
case $PICK in *S) updates=1500; marks=250,500,750,1000,1250,1500 ;; *T750) updates=750; marks=150,300,450,600,750 ;; *T1000) updates=1000; marks=200,400,600,800,1000 ;; esac
case $PICK in W1024*) ex="--width 1024" ;; esac
[ $PICK = W1gzW ] && wd="S3_WD=0.5"
g=0
for job in "S10 1" "S10 2" "S10 3" "S10 4" "S35 1" "S35 2" "S35 3" "S35 4" "S60 3" "S60 4"; do
  set -- $job
  (
    bash -c "export SUPERDEX_GPU_INDEX=$g; source stage012_20261103/activate_pro.sh; unset A1_PORTABLE_MODEL_MANIFEST; export S3_LOSS=huber S3_GATE=1 S3_CODE=zero $wd
      python -u stage3_20261107/s3_train.py --manifest $M/$1.json --normalization $M/$1_norm.pt --kind W1 --seed $2 --run s3_v3_$1/${PICK}_s$2 \
        --updates $updates --eval-at $marks --keep --compile --prefetch $ex" > $S/fit3_$1_${PICK}_s$2.log 2>&1
  ) &
  g=$(( (g + 1) % 8 ))
  [ $g -eq 0 ] && wait  # 8 at a time
done
wait
score
echo "nested design of $PICK scored $(date)"
