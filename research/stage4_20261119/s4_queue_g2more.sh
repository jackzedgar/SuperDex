#!/usr/bin/env bash
# Stage 4 G2 baselines on Probe-40 and the plan's original-configuration re-check of Stage 2, as queue jobs (pro5000-2).
#  22_g2_ppowm_p40_s1-5  B4 PPO-WM: v27's world model, data, resets and schedule; the policy update is PPO-Sim's clipped
#                        update on imagined rollouts (4096 starts x H 32 = PPO-Sim's per-update sample count), the
#                        stochastic actor collects (--collect-noise -1), one update per iteration.
#  23_g2_b5_p40_s1-3     B5 SuperMimic direct transfer: W0, no critic takeover (chi inf), no distance shaping, raw
#                        reference starts, the registered SuperMimic-sized defaults (WM 3x2048, batch 512 x 10, one WM
#                        step, H 32, 1024 imagined starts, 2.5 controls per env per iteration), no offline data.
#  24_s2orig_v27_s1-5    plan "适配 11 GB 显存": Stage 1-3 ran with ~1024 environments and imagined trajectories, so Stage 4
#                        re-checks Stage 2 at the original configuration: v27 on Probe-12 with 4096 environments (341 per
#                        task) and 4096 imagined trajectories per update, against PPO-Sim (4092 environments) at equal GPU-h.
# Usage (on pro5000-2): s4_queue_g2more.sh
cd ~/superdex
Q=stage4_20261119/queue/pending
S=runs/stage4_20261119
R=runs/stage012_20261103
COMPILE="--compile --compile-imagine --wm-graph-step --compile-mode max-autotune-no-cudagraphs"
V27="--wm W0 --chi inf --wm-batch 2048 --eval-every 300 --wm-width 4096 --wm-offline-steps 5 --object-weight 3 --sim-steps 1.5 --pretrain-sim-steps 1.0 --policy-ema-warmup --horizon 16 --wm-bf16 --wm-pretrain 150 --start0-frac 0.1 --policy-lr 4e-4 --wm-micro 20 --wm-steps 20 --policy-steps 3 --policy-ema 0.998 --wm-loss huber"
P40="--tasks configs/a1_probe40_v1.json --anchors $S/anchors --wm-offline $S/manifests/p40_refreplay.json --iterations 12000 --max-gpu-hours 20 --max-seconds 172800"
head='cd ~/superdex
source stage012_20261103/activate_pro.sh
export A1_PORTABLE_MODEL_MANIFEST=runs/a1_full_20261028/portable_models_s4/manifest.json'
for s in 1 2 3 4 5; do
  printf '%s\npython -u stage012_20261103/s2_superdex.py --run s4_g2_ppowm_p40_s%s --seed %s %s %s %s --policy-update ppo --ppo-imagine 4096 --horizon 32 --policy-steps 1 --collect-noise -1\n' \
    "$head" $s $s "$COMPILE" "$V27" "$P40" > $Q/22_g2_ppowm_p40_s$s.sh
done
for s in 1 2 3; do
  printf '%s\npython -u stage012_20261103/s2_superdex.py --run s4_g2_b5_p40_s%s --seed %s --wm W0 --chi inf --no-shaping --raw-start-frac 1 %s --eval-every 300 --tasks configs/a1_probe40_v1.json --anchors %s/anchors --iterations 12000 --max-gpu-hours 20 --max-seconds 172800\n' \
    "$head" $s $s "$COMPILE" $S > $Q/23_g2_b5_p40_s$s.sh
done
for s in 1 2 3 4 5; do  # Probe-12 (default task list, Stage 2 anchors and offline data), 6000-iteration schedule as in Stage 2
  printf 'cd ~/superdex\nsource stage012_20261103/activate_pro.sh\npython -u stage012_20261103/s2_superdex.py --run s4_s2orig_v27_s%s --seed %s %s %s --wm-offline %s/s1_data/frozen.json --iterations 6000 --worlds-per-task 341 --imagine 4096 --max-gpu-hours 6\n' \
    $s $s "$COMPILE" "$V27" $R > $Q/24_s2orig_v27_s$s.sh
done
ls $Q
