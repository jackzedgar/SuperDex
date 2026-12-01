#!/usr/bin/env bash
# Resume the pro5000 jobs frozen with SIGSTOP on 2026-11-09 (session 751a803c). Run on each host: bash stage012_20261103/pro_resume.sh
# The pause stopped every process of each group in paused_pgids.txt except the group leader (the tmux pane process, run_pro.sh or
# queue_pro.sh), because tmux sends SIGCONT to a stopped pane process at once.
cd ~/superdex
f=runs/stage012_20261103/paused_pgids.txt
while read p name; do
    q=$(pgrep -g $p) && kill -CONT $q && echo "resumed $name" || echo "gone: $name"
done < $f
echo "$(date -Is) resumed (SIGCONT) the groups in $f" >> runs/stage012_20261103/pro_queue.log
mv $f $f.done
