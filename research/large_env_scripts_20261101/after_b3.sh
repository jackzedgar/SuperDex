#!/usr/bin/env bash
# Finishes rank 1, then freezes both datasets, fits normalization and launches the six fits.
cd "$HOME/projects/dexmimic/superdex"
LOG=runs/large_env_20261101/collect_qb3
export SUPERDEX_GPU_INDEX=1
source activate_mjw.sh
export SUPERDEX_ROOT=$PWD OMP_NUM_THREADS=2
mv "$LOG/rank1.log" "$LOG/rank1.njmax.log"
python -u large_env_scripts_20261101/collect_large.py --checkpoint runs/large_env_20261101/ppo_b3/policy_000500.pt --quality b3 --rank 1 --world 3 --worlds-per-task 300 --controls 200000 --data-root data/a1_dataset/pdf_v1 --buffers runs/large_env_20261101/ppo_b3/buffers_000500_rank1.pt --max-seconds 14400 > "$LOG/rank1.log" 2>&1
code=$?
echo "rank 1 exit $code $(date -Is)" >> "$LOG/status.log"
[ "$code" = 0 ] || exit 1
D=runs/large_env_20261101/pdf_formal
mkdir -p "$D"
export PYTHONPATH=$PWD/scripts
python large_env_scripts_20261101/freeze_pdf.py data/a1_dataset/pdf_v1 "$D/frozen.json" 20 b3 > "$D/freeze.log" 2>&1 || exit 2
python scripts/fit_a1_normalization.py --manifest "$D/frozen.json" --output "$D/norm.pt" >> "$D/freeze.log" 2>&1 || exit 3
bash large_env_scripts_20261101/fit_all.sh "$D/frozen.json" "$D/norm.pt" pdf_formal_wm 4000
echo "fits launched $(date -Is)" >> "$D/freeze.log"
