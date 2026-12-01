#!/usr/bin/env bash
# Stage 3 v2 fits (pre-registered 2026-11-17 09:20 Beijing, before any v2 fit): W1 with the object gate and the
# increment-scaled Huber object loss (s3_models.ObjectGate + IncrementLoss "huber"), 3000 updates, development marks every
# 500. 16 jobs in one queue: W1g seeds 1-4 on S10 / S35 / S60, FILMg seeds 1-3 and W4096g seed 1 on S60. A GPU takes the
# next job when free (GPUs 0 / 2 / 3 / 4 after their registered-loss fit ends). Then every v2 fit is scored and reported.
# Usage (on pro5000-2, in tmux): s3_fits2.sh
cd ~/superdex
S=runs/stage3_20261107
M=$S/manifests
Q=$S/queue_v2.txt
[ -f $Q ] || printf '%s\n' "S10 1 W1g" "S35 1 W1g" "S60 1 W1g" "S10 2 W1g" "S35 2 W1g" "S60 2 W1g" "S60 1 FILMg" "S10 3 W1g" \
  "S35 3 W1g" "S60 3 W1g" "S60 2 FILMg" "S10 4 W1g" "S35 4 W1g" "S60 4 W1g" "S60 3 FILMg" "S60 1 W4096g" > $Q
pop() {  # print and remove the first queued job, under a lock
  flock $Q.lock bash -c "head -1 $Q; sed -i 1d $Q"
}
fit() {  # GPU SET SEED VARIANT
  local gpu=$1 set=$2 seed=$3 variant=$4 film=0 extra=""
  [ $variant = FILMg ] && film=1
  [ $variant = W4096g ] && extra="--width 4096"
  mkdir -p runs/a1_full_20261028/s3_v2_$set
  bash -c "export SUPERDEX_GPU_INDEX=$gpu; source stage012_20261103/activate_pro.sh; unset A1_PORTABLE_MODEL_MANIFEST; export S3_FILM=$film S3_LOSS=huber S3_GATE=1
    python -u stage3_20261107/s3_train.py --manifest $M/$set.json --normalization $M/${set}_norm.pt --kind W1 --seed $seed --run s3_v2_$set/${variant}_s$seed \
      --updates 3000 --eval-at 500,1000,1500,2000,2500,3000 --keep --compile --prefetch $extra" > $S/fit2_${set}_${variant}_s$seed.log 2>&1
}
WAIT=([0]=s3_wm_S10/W1_s3 [2]=s3_wm_S60/W1_s3 [3]=s3_wm_S60/FILM_s1 [4]=s3_wm_S60/FILM_s2)
for g in 0 1 2 3 4 5 6 7; do
  (
    [ -n "${WAIT[$g]}" ] && while pgrep -f -- "--run ${WAIT[$g]} " > /dev/null; do sleep 60; done
    while job=$(pop) && [ -n "$job" ]; do fit $g $job; done
    echo "gpu $g done"
  ) &
done
wait
echo "v2 fits done"
for g in 0 1 2 3 4 5 6 7; do
  bash -c "export SUPERDEX_GPU_INDEX=$g; source stage012_20261103/activate_pro.sh; unset A1_PORTABLE_MODEL_MANIFEST; python -u stage3_20261107/s3_eval_all.py $g 8 s3_v2" > $S/eval2_shard$g.log 2>&1 &
done
wait
bash -c "source stage012_20261103/activate_pro.sh; python stage3_20261107/s3_report.py $S/s3_report_v2.json s3_v2" > $S/report_v2.log 2>&1
echo "v2 report done"
