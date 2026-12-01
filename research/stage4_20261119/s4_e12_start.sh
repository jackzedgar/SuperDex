#!/usr/bin/env bash
# E12 (policies the real-robot study needs; plan: C_zeta main policy x3, real-robot ablation policies x6): v27 on the 8
# DexMimic real-robot skills (sets/e12.json, s4_e12_select.py), one policy over the 8 trajectories, 3 seeds per variant:
#   e12_main     the registered perception channel C_zeta (noise, bias, dropout, 50-90 ms latency) and command delays
#   e12_noczeta  trained without C_zeta (--perception clean: the true object pose every control)
#   e12_nodelay  trained without delay modelling (--perception nolatency: no perception latency, no command delay)
# All are scored by s4_eval.py under the registered channel and delays (the deployment condition), 50 rollouts per
# trajectory. C_zeta's parameters are the registered placeholders (no real calibration set here); stated with the result.
# (The plan's third ablation, OptiTrack perception, is a deployment-time variant of the main policy, not a training.)
# Usage (on pro5000-2, in tmux): s4_e12_start.sh
cd ~/superdex
S=runs/stage4_20261119
until grep -q "E1 / E2 queued" $S/e_start.log 2>/dev/null; do sleep 300; done
if [ ! -f $S/manifests/e12_refreplay.json ]; then
  source stage012_20261103/activate_pro.sh; export CUDA_VISIBLE_DEVICES=
  python stage3_20261107/s3_freeze.py $S/sets/freeze_e12.json e12 $S/manifests/e12_refreplay.json --data-root data/stage4/refreplay_full
fi
[ -f $S/manifests/e12_refreplay.json ] || { echo "e12 freeze failed"; exit 1; }
J="python3 stage4_20261119/s4_jobs.py"
O="--tasks $S/sets/e12.json --seeds 1,2,3 --prio 44 --offline $S/manifests/e12_refreplay.json"
$J superdex --set e12_main $O
$J superdex --set e12_noczeta $O --extra "--perception clean"
$J superdex --set e12_nodelay $O --extra "--perception nolatency"
echo "E12 queued $(date)"
