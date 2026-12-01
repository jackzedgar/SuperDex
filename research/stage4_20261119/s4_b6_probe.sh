# B6 feasibility smoke (2026-11-20 10:20): torch + Warp + JAX/MJX in one process; MJX forward / VJP of one control
# (10 substeps) on 4 Probe-40 compiled models at batch 32. -> runs/stage4_20261119/b6/probe.json
cd ~/superdex
source stage012_20261103/activate_pro.sh
export A1_PORTABLE_MODEL_MANIFEST=runs/a1_full_20261028/portable_models_s4/manifest.json
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_COMPILATION_CACHE_DIR=$SUPERDEX_ROOT/cache/jax_gpu$SUPERDEX_GPU_INDEX
export PYTHONPATH=$SUPERDEX_ROOT/.venv-mjx/lib/python3.12/site-packages:$PYTHONPATH
mkdir -p runs/stage4_20261119/b6
timeout 3000 python -u stage4_20261119/b6_gpu_probe.py 4 32 2>&1 | grep -v "UserWarning\|warnings.warn" > runs/stage4_20261119/b6/probe.log
tail -3 runs/stage4_20261119/b6/probe.log
[ -f runs/stage4_20261119/b6/probe.json ]
