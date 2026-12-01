# B6 smoke (2026-11-20 10:45): s2_superdex.py --dynamics mjx (SHAC through MJX) on 2 Probe-40 tasks, 6 iterations, v27's
# learner settings; then s4_eval.py on the result (registered simulator). Pass = rc 0, final iteration 6, finite J.
cd ~/superdex
source stage012_20261103/activate_pro.sh
export A1_PORTABLE_MODEL_MANIFEST=runs/a1_full_20261028/portable_models_s4/manifest.json
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_COMPILATION_CACHE_DIR=$SUPERDEX_ROOT/cache/jax_gpu$SUPERDEX_GPU_INDEX
export PYTHONPATH=$SUPERDEX_ROOT/.venv-mjx/lib/python3.12/site-packages:$PYTHONPATH
O=runs/stage4_20261119/b6; mkdir -p $O
python3 -c "import json; t=json.load(open('configs/a1_probe40_v1.json'))['tasks']; json.dump([r['task_id'] for r in t[:2]], open('$O/p2.json','w'))"
rm -rf runs/stage012_20261103/s2/s4_b6_smoke
timeout 2400 python -u stage012_20261103/s2_superdex.py --run s4_b6_smoke --seed 1 --dynamics mjx --wm W0 --chi inf --object-weight 3 --sim-steps 1.5 --pretrain-sim-steps 1.0 --policy-ema-warmup --horizon 16 --start0-frac 0.1 --policy-lr 4e-4 --policy-steps 3 --policy-ema 0.998 --tasks $O/p2.json --anchors runs/stage4_20261119/anchors --imagine 64 --iterations 6 --eval-every 0 --max-seconds 2000 2>&1 | grep -v "UserWarning\|warnings.warn" > $O/smoke.log; rc=${PIPESTATUS[0]}
last=$(grep "\"event\": \"iteration\"" $O/smoke.log | tail -1; grep "\"event\": \"end\"" $O/smoke.log | tail -1)
echo "b6 smoke rc=$rc $(echo $last | cut -c1-600)" > $O/smoke_summary.txt
grep -m3 -o "Error.*" $O/smoke.log >> $O/smoke_summary.txt
cat $O/smoke_summary.txt
echo "$last" | grep "\"event\": \"end\"" | grep -q "\"iteration\": 6," && [ $rc -eq 0 ]
