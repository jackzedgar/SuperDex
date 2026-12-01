#!/usr/bin/env bash
# Session 751a803c: pro5000-2 (8x RTX PRO 5000 72GB, all free), one run per GPU. Task data, compiled models and the stage-1
# reference-replay data are pro5000-1's (verified there, copied over the private network).
#   - stage 2: v7 s5-s8 on GPUs 0-3, PPO-Sim s4-s5 on GPUs 4-5 (more seeds on both sides of the comparison)
#   - stage 1: W0 refits (seeds 23 / 47 / 89, 2000 updates, the stage-1 recipe) on GPUs 6-7, compared with lambda's
exec > ~/superdex/runs/stage012_20261103/launch_pro2.out 2>&1
cd ~/superdex
R=runs/stage012_20261103; X=stage012_20261103
mkdir -p $R/logs_pro $R/s2 $R/s1_wm
log() { echo "$(date -Is) $*" >> $R/pro_queue.log; }
COMMON="--wm W0 --chi inf --compile --compile-imagine --wm-graph-step --wm-batch 2048 --policy-ema 0.995 --iterations 6000 --eval-every 300"
V7="--wm-width 4096 --wm-offline $R/s1_data/frozen.json --wm-offline-steps 5 --object-weight 3 --sim-steps 1.5 --pretrain-sim-steps 1.0 --policy-ema-warmup --horizon 16 --wm-bf16 --wm-pretrain 150 --start0-frac 0.1 --policy-lr 4e-4 --wm-micro 20 --wm-steps 20"
for s in 5 6 7 8; do
  bash $X/s2_launch_pro.sh $((s - 5)) fastwide_obj3_v5wm20_pro_s$s --seed $s $COMMON $V7
  log "start fastwide_obj3_v5wm20_pro_s$s on pro5000-2 GPU $((s - 5)) (v7)"
done
for s in 4 5; do
  g=$((s))
  tmux new-session -d -s ppo_s$s "bash $X/run_pro.sh $g ppo_pro_s$s $X/s2_ppo.py --run ppo_pro_s$s --seed $s --worlds-per-task 341 --updates 470 --max-updates 470 --eval-every 60"
  log "start ppo_pro_s$s on pro5000-2 GPU $g (PPO-Sim, 470 updates)"
done
D=$R/s1_data
tmux new-session -d -s w0a "bash $X/run_pro.sh 6 s1_W0_s23 $X/s1_train_graph.py --manifest $D/frozen.json --normalization $D/norm.pt --kind W0 --seed 23 --updates 2000 --run ../stage012_20261103/s1_wm/W0_s23 && bash $X/run_pro.sh 6 s1_W0_s47 $X/s1_train_graph.py --manifest $D/frozen.json --normalization $D/norm.pt --kind W0 --seed 47 --updates 2000 --run ../stage012_20261103/s1_wm/W0_s47"
tmux new-session -d -s w0b "bash $X/run_pro.sh 7 s1_W0_s89 $X/s1_train_graph.py --manifest $D/frozen.json --normalization $D/norm.pt --kind W0 --seed 89 --updates 2000 --run ../stage012_20261103/s1_wm/W0_s89"
log "start stage-1 W0 refits s23, s47 (GPU 6) and s89 (GPU 7) on pro5000-2"
