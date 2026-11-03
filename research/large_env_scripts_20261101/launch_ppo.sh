#!/usr/bin/env bash
# Usage: launch_ppo.sh RUN [extra train_large_ppo.py args]. Runs one rank per GPU in tmux session sdx_<RUN>.
set -u
cd "$HOME/projects/dexmimic/superdex"
RUN=$1; shift
DIR=runs/large_env_20261101/$RUN
mkdir -p "$DIR"
tmux new-session -d -s "sdx_$RUN" -n supervisor "sleep 2"
for r in 0 1 2 3; do
  tmux new-window -d -t "sdx_$RUN" -n "rank$r" "export SUPERDEX_GPU_INDEX=$r; source activate_mjw.sh; export SUPERDEX_ROOT=\$PWD OMP_NUM_THREADS=2; python -u large_env_scripts_20261101/train_large_ppo.py --run $RUN --rank $r --world 4 $* > $DIR/rank$r.stdout.log 2>&1; echo exit \$? >> $DIR/rank$r.stdout.log"
done
echo started sdx_$RUN
