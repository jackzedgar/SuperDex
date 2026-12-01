#!/usr/bin/env bash
# On lambda: start graph-captured W0 fits on the GPUs freed by the W1 fits (seed 47 after W1 s47 on GPU1;
# seed 89 on GPU0 after the old eager chain's W0 s89 attempt has failed on its placeholder directory).
cd ~/projects/dexmimic/superdex
L=runs/stage012_20261103/s1_wm_logs; D=runs/stage012_20261103/s1_data
launch() { # gpu seed
  SUPERDEX_GPU_INDEX=$1 bash -c "source activate_mjw.sh; export SUPERDEX_ROOT=\$PWD OMP_NUM_THREADS=4; python -u stage012_20261103/s1_train_graph.py --manifest $D/frozen.json --normalization $D/norm.pt --kind W0 --seed $2 --updates 2000 --run ../stage012_20261103/s1_wm/W0_s$2 > $L/W0_s$2_graph.log 2>&1; echo W0 $2 graph exit \$? \$(date -Is) >> $L/status.log"
}
( until grep -q "^W1 47 exit" $L/status.log; do sleep 30; done; launch 1 47 ) &
( until grep -q "^W0 89 exit" $L/status.log; do sleep 30; done; rm -rf runs/stage012_20261103/s1_wm/W0_s89; launch 0 89 ) &
wait
