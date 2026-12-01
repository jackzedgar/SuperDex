#!/usr/bin/env bash
# B6 queue jobs (plan: SHAC through MJX, Probe-40, 3 seeds, the G2 reference): s2_superdex.py --dynamics mjx with exactly
# G2 SuperDex.s v27 learner settings (s4_g2_v27_p40 runs: imagine 1024 -> 25 per task = 1000, buffer 500, the same
# anchors and Probe-40 portable scenes), up to 20 GPU-h per seed (the E-series cap; SR is read at SuperDex's G2 budget of
# 8.4 GPU-h and at 20 GPU-h from the in-training evaluations every 25 iterations: B6 runs ~450 s per iteration on
# Probe-40, measured by 10_b6_smoke), the clock starting after MJX compilation (~70 s per task) like SuperDex's after graph
# capture; then the common evaluator (50 rollouts per trajectory).
# Usage (pro5000-2): s4_b6_jobs.sh PRIO "1 2 3"
cd ~/superdex
prio=${1:-38}; seeds=${2:-"1 2 3"}
for s in $seeds; do
  run=s4_b6_mjx_p40_s$s
  cat > stage4_20261119/queue/${prio}_b6_mjx_p40_s$s.sh.tmp <<JOB
cd ~/superdex
source stage012_20261103/activate_pro.sh
export A1_PORTABLE_MODEL_MANIFEST=runs/a1_full_20261028/portable_models_s4/manifest.json
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_COMPILATION_CACHE_DIR=\$SUPERDEX_ROOT/cache/jax_gpu\$SUPERDEX_GPU_INDEX
export PYTHONPATH=\$SUPERDEX_ROOT/.venv-mjx/lib/python3.12/site-packages:\$PYTHONPATH
CK=runs/stage012_20261103/s2/$run/checkpoint_final.pt
[ -f \$CK ] || python -u stage012_20261103/s2_superdex.py --run $run --seed $s --dynamics mjx --wm W0 --chi inf --compile --compile-imagine --compile-mode max-autotune-no-cudagraphs --object-weight 3 --sim-steps 1.5 --pretrain-sim-steps 1.0 --policy-ema-warmup --horizon 16 --start0-frac 0.1 --policy-lr 4e-4 --policy-steps 3 --policy-ema 0.998 --tasks configs/a1_probe40_v1.json --anchors runs/stage4_20261119/anchors --iterations 12000 --eval-every 25 --max-gpu-hours 20 --max-seconds 259200
[ -f runs/stage4_20261119/eval/${run}_final.json ] || python -u stage4_20261119/s4_eval.py \$CK configs/a1_probe40_v1.json runs/stage4_20261119/eval/${run}_final.json --rollouts 50
JOB
  mv stage4_20261119/queue/${prio}_b6_mjx_p40_s$s.sh.tmp stage4_20261119/queue/pending/${prio}_b6_mjx_p40_s$s.sh
  echo "${prio}_b6_mjx_p40_s$s"
done
