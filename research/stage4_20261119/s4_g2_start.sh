#!/usr/bin/env bash
# Stage 4 G2 start on pro5000-2: freeze the Probe-40 reference-replay data once its 32 collectors end, then queue the
# SuperDex G2 runs (v27 on Probe-40, seeds 1-5) for the GPU workers. v27 = v9 base + 3 policy updates + EMA 0.998 +
# Stage 3's increment-scaled Huber world-model loss; offline WM data = the Probe-40 reference replay. 12,000-iteration
# schedule, capped at 20 GPU-h (one fifth of the 8-GPU PPO-Sim run's ~100 GPU-h, G2's budget criterion).
# Usage (on pro5000-2, in tmux): s4_g2_start.sh
cd ~/superdex
S=runs/stage4_20261119
while tmux ls 2>/dev/null | grep -q "^s4col"; do sleep 30; done
source stage012_20261103/activate_pro.sh >/dev/null 2>&1
export CUDA_VISIBLE_DEVICES=
mkdir -p $S/manifests
[ -f $S/manifests/p40_refreplay.json ] || python stage3_20261107/s3_freeze.py $S/p40_selection.json P40 $S/manifests/p40_refreplay.json --data-root data/stage4/refreplay_p40 > $S/freeze_p40.log 2>&1
[ -f $S/manifests/p40_refreplay.json ] || { echo "freeze failed"; exit 1; }
R=runs/stage012_20261103
COMMON="--wm W0 --chi inf --compile --compile-imagine --wm-graph-step --wm-batch 2048 --policy-ema 0.995 --iterations 6000 --eval-every 300"
V9="--wm-width 4096 --wm-offline $R/s1_data/frozen.json --wm-offline-steps 5 --object-weight 3 --sim-steps 1.5 --pretrain-sim-steps 1.0 --policy-ema-warmup --horizon 16 --wm-bf16 --wm-pretrain 150 --start0-frac 0.1 --policy-lr 4e-4 --wm-micro 20 --wm-steps 20 --compile-mode max-autotune-no-cudagraphs"
G2="--tasks configs/a1_probe40_v1.json --anchors $S/anchors --wm-offline $S/manifests/p40_refreplay.json --policy-steps 3 --policy-ema 0.998 --wm-loss huber --iterations 12000 --max-gpu-hours 20 --max-seconds 172800"
for s in 1 2 3 4 5; do
  cat > stage4_20261119/queue/pending/20_g2_v27_p40_s$s.sh <<EOF
cd ~/superdex
source stage012_20261103/activate_pro.sh
export A1_PORTABLE_MODEL_MANIFEST=runs/a1_full_20261028/portable_models_s4/manifest.json
python -u stage012_20261103/s2_superdex.py --run s4_g2_v27_p40_s$s --seed $s $COMMON $V9 $G2
EOF
done
echo "queued G2 SuperDex $(date)"
