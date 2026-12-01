#!/usr/bin/env bash
# Stage 3 fits. After collection: freeze a manifest per object set (training sets and the held-out set) and fit each
# training set's normalization; then each GPU runs its fit list once its stage-2 run (queue_pro2w) has ended.
# Round 1: W1 seeds 1-2 of every set; round 2: W1 seed 3 of every set, W1 + FiLM seeds 1-3 at Smax, W1 3x4096 seed 1 at Smax;
# W1 seed 4 of every set fills the remaining GPU slots.
# Usage (on pro5000-2, in tmux): s3_fits.sh
set -e
cd ~/superdex
S=runs/stage3_20261107
M=$S/manifests
until grep -q "collection done" $S/pipeline.log; do sleep 30; done
source stage012_20261103/activate_pro.sh >/dev/null 2>&1
unset A1_PORTABLE_MODEL_MANIFEST
export CUDA_VISIBLE_DEVICES=
mkdir -p $M
SETS=$(python -c "import json; print(' '.join(sorted(json.load(open('$S/selection.json'))['sets'], key=lambda k: int(k[1:]))))")
for set in $SETS heldout; do
  [ -f $M/$set.json ] || python stage3_20261107/s3_freeze.py $S/selection.json $set $M/$set.json
done
for set in $SETS; do
  [ -f $M/${set}_norm.pt ] || python stage012_20261103/s1_exec.py fit_a1_normalization.py --manifest $M/$set.json --output $M/${set}_norm.pt &
done
wait
for set in $SETS; do [ -f $M/${set}_norm.pt ] || { echo "normalization missing: $set"; exit 1; }; done
SMAX=$(echo $SETS | awk '{print $NF}')
echo "sets ready: $SETS (Smax $SMAX)"
fit() {  # GPU SET SEED VARIANT(W1|FILM|W4096)
  local gpu=$1 set=$2 seed=$3 variant=$4 extra="" film=0
  [ $variant = FILM ] && film=1
  [ $variant = W4096 ] && extra="--width 4096"
  mkdir -p runs/a1_full_20261028/s3_wm_$set
  [ -d runs/a1_full_20261028/s3_wm_$set/${variant}_s$seed ] && return 0
  bash -c "export SUPERDEX_GPU_INDEX=$gpu; source stage012_20261103/activate_pro.sh; unset A1_PORTABLE_MODEL_MANIFEST; export S3_FILM=$film
    python -u stage3_20261107/s3_train.py --manifest $M/$set.json --normalization $M/${set}_norm.pt --kind W1 --seed $seed --run s3_wm_$set/${variant}_s$seed \
      --updates 6000 --eval-at 500,1000,2000,3000,4000,5000,6000 --keep --compile --prefetch $extra" > $S/fit_${set}_${variant}_s$seed.log 2>&1
}
read -r -a SET_ARR <<< "$SETS"
R1=(); R2=()
for seed in 1 2; do for set in "${SET_ARR[@]}"; do R1+=("$set $seed W1"); done; done
for set in "${SET_ARR[@]}"; do R2+=("$set 3 W1"); done
for seed in 1 2 3; do R2+=("$SMAX $seed FILM"); done
R2+=("$SMAX 1 W4096")
for set in "${SET_ARR[@]}"; do [ ${#R1[@]} -lt 8 ] && R1+=("$set 4 W1") || R2+=("$set 4 W1"); done  # fill all 8 GPUs
STAGE2=(ow5_pro_s21 in06_pro_s21 ow5_pro_s22 in06_pro_s22 ow5_pro_s23 in06_pro_s23 ow5_pro_s24 in06_pro_s24)
for g in 0 1 2 3 4 5 6 7; do
  (
    while pgrep -f -- "s2_superdex.py --run fastwide_obj3_v5wm20_at_ps3_ema998_${STAGE2[$g]} " > /dev/null; do sleep 60; done
    for job in "${R1[$g]}" "${R2[$g]}"; do
      [ -n "$job" ] && fit $g $job
    done
    echo "gpu $g done"
  ) &
done
wait
echo "fits done"
