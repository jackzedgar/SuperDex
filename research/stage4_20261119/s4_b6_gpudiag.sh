# B6 GPU diagnosis (2026-11-20 12:10): cuSolver handle failure in the trainer's first backward. -> runs/stage4_20261119/b6/gpudiag.txt
cd ~/superdex
source stage012_20261103/activate_pro.sh
export A1_PORTABLE_MODEL_MANIFEST=runs/a1_full_20261028/portable_models_s4/manifest.json XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONPATH=$SUPERDEX_ROOT/.venv-mjx/lib/python3.12/site-packages:$PYTHONPATH
O=runs/stage4_20261119/b6/gpudiag.txt; : > $O
timeout 900 python -u stage4_20261119/b6_gpudiag.py 2>&1 | grep "DIAG\|reserved" >> $O
XLA_PYTHON_CLIENT_ALLOCATOR=platform timeout 900 python -u stage4_20261119/b6_gpudiag.py 2>&1 | grep "DIAG\|reserved" >> $O
cat $O
