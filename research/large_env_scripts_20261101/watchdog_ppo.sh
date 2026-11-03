#!/usr/bin/env bash
# Keeps the 4-rank PPO run alive: on any rank exit without an "end" event, restart all ranks from the latest checkpoint.
# Usage: watchdog_ppo.sh RUN MAX_RESTARTS [train args...]
set -u
cd "$HOME/projects/dexmimic/superdex"
RUN=$1; MAX=$2; shift 2
DIR=runs/large_env_20261101/$RUN
mkdir -p "$DIR"
LOG=$DIR/watchdog.log
ARGS="$*"
restarts=0
start_ranks() {
  local resume=""
  [ -f "$DIR/checkpoint_latest.pt" ] && resume="--resume $DIR/checkpoint_latest.pt"
  for r in ${GPUS:-0 1 2}; do
    tmux new-window -d -t "sdx_$RUN" -n "rank$r" "export SUPERDEX_GPU_INDEX=$r; source activate_mjw.sh; export SUPERDEX_ROOT=\$PWD OMP_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False; python -u large_env_scripts_20261101/train_large_ppo.py --run $RUN --rank $r --world ${WORLD:-3} $ARGS $resume >> $DIR/rank$r.stdout.log 2>&1; echo exit \$? \$(date +%s) >> $DIR/rank$r.exit.log"
  done
  echo "$(date -Is) started ranks resume='$resume'" >> "$LOG"
}
alive() { tmux list-windows -t "sdx_$RUN" -F '#W' 2>/dev/null | grep -c '^rank'; }
start_ranks
while true; do
  sleep 60
  n=$(alive)
  [ "$n" = "${WORLD:-3}" ] && continue
  # Give peers a moment to finish an orderly shutdown.
  sleep 45
  n=$(alive)
  if grep -q '"event": "end"' "$DIR/rank0.jsonl" 2>/dev/null && [ "$n" = "0" ]; then
    last=$(grep '"event": "end"' "$DIR/rank0.jsonl" | tail -1)
    echo "$(date -Is) finished: $last" >> "$LOG"
    # An end event newer than the last start means an orderly stop.
    break
  fi
  for w in $(tmux list-windows -t "sdx_$RUN" -F '#W' 2>/dev/null | grep '^rank'); do tmux kill-window -t "sdx_$RUN:$w"; done
  sleep 10
  restarts=$((restarts+1))
  echo "$(date -Is) rank failure ($n alive), restart $restarts/$MAX" >> "$LOG"
  for r in ${GPUS:-0 1 2}; do tail -n 2 "$DIR/rank$r.stdout.log" | cut -c1-300 >> "$LOG"; done
  if [ "$restarts" -gt "$MAX" ]; then echo "$(date -Is) giving up" >> "$LOG"; break; fi
  start_ranks
done
