#!/usr/bin/env bash
# Stage 4 GPU worker: one per GPU, in tmux on pro5000-2. Takes the oldest job in queue/pending (a bash script; the name
# orders it, e.g. 10_g2_v27_s1.sh), runs it with SUPERDEX_GPU_INDEX set, and files it under running/ → done/ or failed/.
# A worker waits while another process of ours already uses its GPU, so it never doubles up on a card.
# Usage: s4_worker.sh GPU
g=$1
Q=~/superdex/stage4_20261119/queue
mkdir -p $Q/pending $Q/running $Q/done $Q/failed $Q/logs
busy() {  # any of our compute processes on this GPU?
  local bus
  bus=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader -i $g 2>/dev/null) || return 1
  nvidia-smi --query-compute-apps=gpu_bus_id,pid --format=csv,noheader 2>/dev/null | while IFS=", " read b p; do
    [ "$b" = "$bus" ] && [ "$(ps -o user= -p $p 2>/dev/null)" = "$USER" ] && echo yes && break
  done | grep -q yes
}
while true; do
  if busy; then sleep 60; continue; fi
  job=$(flock $Q/.lock bash -c "f=\$(ls $Q/pending 2>/dev/null | sort | head -1); [ -n \"\$f\" ] && mv $Q/pending/\$f $Q/running/\$f.gpu$g && echo \$f")
  if [ -z "$job" ]; then sleep 60; continue; fi
  echo "$(date -Is) gpu $g start $job" >> $Q/worker.log
  SUPERDEX_GPU_INDEX=$g bash $Q/running/$job.gpu$g > $Q/logs/$job.log 2>&1
  rc=$?
  if [ $rc -eq 0 ]; then mv $Q/running/$job.gpu$g $Q/done/$job; else mv $Q/running/$job.gpu$g $Q/failed/$job; fi
  echo "$(date -Is) gpu $g end $job rc=$rc" >> $Q/worker.log
done
