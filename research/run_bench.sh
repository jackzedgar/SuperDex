exec > ~/superdex/runs/stage012_20261103/logs_pro/bench_autotune.log 2>&1
cd ~/superdex
export SUPERDEX_GPU_INDEX=7; source stage012_20261103/activate_pro.sh; cd ~/superdex
python -u stage012_20261103/bench_wm.py runs/stage012_20261103/s1_data/frozen.json runs/stage012_20261103/s1_data/norm_pro.pt --width 4096 --batch 2048 --modes compile_graph_bf16,compile_graph_bf16_autotune --reps 30
kill -CONT 3985851
echo "bench done, W0 s89 resumed $(date -Is)"
