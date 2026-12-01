#!/usr/bin/env bash
# Stage 4 full trajectory set, chained on pro5000-2 (CPU work in this session; anchors as GPU queue jobs, prio 12):
# wait for the source fetch -> full HOT3D screen -> frozen candidate pool -> retarget all (skips finished tasks) ->
# anchor jobs (8 shards) -> wait -> merged anchor dir -> frozen selection (s4_select.py).
# Usage (on pro5000-2, in tmux): s4_dataset.sh
set -x
cd ~/superdex
S=runs/stage4_20261119
source stage012_20261103/activate_pro.sh
export CUDA_VISIBLE_DEVICES=
# Wait for the complete fetch (s4_fetch_loop.sh retries until no failure), then screen, freeze the pool, retarget.
while tmux ls 2>/dev/null | grep -q "^s4fetch"; do sleep 60; done
echo "fetch ended: hot3d $(ls data/a1_sources/hot3d | wc -l) oakink $(ls data/raw/oakink2/anno_preview/*.pkl | wc -l)"
[ $(ls data/a1_sources/hot3d/*/annotations.json.gz | wc -l) -ge 1288 ] || { echo "HOT3D incomplete: stop"; exit 1; }
[ $(ls data/raw/oakink2/anno_preview/*.pkl | wc -l) -ge 627 ] || { echo "OakInk-V2 previews incomplete: stop"; exit 1; }
[ -f $S/hot3d_screen_full.json ] || nice -n 10 python -u stage4_20261119/s4_screen.py $S/hot3d_screen_full.json --workers 64
[ -f $S/candidates.json ] || python -u stage4_20261119/s4_candidates.py $S/hot3d_screen_full.json $S/candidates.json
nice -n 10 python -u stage4_20261119/s4_retarget.py $S/candidates.json --workers 120
for k in 0 1 2 3 4 5 6 7; do
  printf 'cd ~/superdex\nbash stage4_20261119/s4_anchors.sh %s 8\n' $k > stage4_20261119/queue/pending/12_anchors_shard$k.sh
done
sleep 120
while ls stage4_20261119/queue/pending stage4_20261119/queue/running | grep -q "12_anchors"; do sleep 60; done
mkdir -p $S/anchors_full/all
for f in $S/anchors_full/shard*/*.npz; do ln -sf ../$(basename $(dirname $f))/$(basename $f) $S/anchors_full/all/$(basename $f); done
echo "anchors: $(ls $S/anchors_full/all | wc -l)"
[ -f $S/selection.json ] || python -u stage4_20261119/s4_select.py $S/candidates.json $S/anchors_full/all $S/selection.json
echo "dataset chain done $(date)"
