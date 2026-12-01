exec > ~/superdex/runs/stage012_20261103/logs_pro/s1_norm_w0.out 2>&1
cd ~/superdex
R=runs/stage012_20261103; X=stage012_20261103; D=$R/s1_data
export SUPERDEX_GPU_INDEX=6; source $X/activate_pro.sh
test -f $D/norm_pro.pt || python -u -c "import sys, runpy; sys.path.insert(0, 'stage012_20261103'); import s1_patches; sys.argv = ['fit_a1_normalization.py', '--manifest', '$D/frozen.json', '--output', '$D/norm_pro.pt']; runpy.run_path('scripts/fit_a1_normalization.py', run_name='__main__')" || exit 1
echo "$(date -Is) norm_pro.pt fitted on the pro5000 stage-1 data" >> $R/pro_queue.log
tmux new-session -d -s w0a "bash $X/run_pro.sh 6 s1_W0_s23 $X/s1_train_graph.py --manifest $D/frozen.json --normalization $D/norm_pro.pt --kind W0 --seed 23 --updates 2000 --run ../stage012_20261103/s1_wm/W0_s23 ; bash $X/run_pro.sh 6 s1_W0_s47 $X/s1_train_graph.py --manifest $D/frozen.json --normalization $D/norm_pro.pt --kind W0 --seed 47 --updates 2000 --run ../stage012_20261103/s1_wm/W0_s47"
tmux new-session -d -s w0b "bash $X/run_pro.sh 7 s1_W0_s89 $X/s1_train_graph.py --manifest $D/frozen.json --normalization $D/norm_pro.pt --kind W0 --seed 89 --updates 2000 --run ../stage012_20261103/s1_wm/W0_s89"
echo "$(date -Is) restart stage-1 W0 refits with norm_pro.pt" >> $R/pro_queue.log
