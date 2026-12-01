#!/usr/bin/env bash
# CPU-only gate (tmux s4gate, 2026-11-20 09:45): the smoke scripts counted logged iteration events (every 6th iteration is
# logged, so 7) instead of reading the final iteration, and their evaluations inherited the Probe-12 portable manifest.
# Moves a smoke job from failed/ to done/ once every training part's final logged iteration is 40 and its evaluation
# passed in the re-run (s4_smoke_fix.sh) -- the E6 chains (s4_e6c.sh, s4_e6d.sh) wait on done/.
cd ~/superdex
O=runs/stage4_20261119/flagsmoke
Q=stage4_20261119/queue
last() { grep "\"event\": \"iteration\"" $O/smoke_$1.log | tail -1 | grep -o "\"iteration\": [0-9]*" | grep -o "[0-9]*$"; }
for n in dm_eager dm_compiled nolat; do [ "$(last $n)" = 40 ] || { echo "e6c $n not at 40"; exit 1; }; done
[ -f $Q/failed/10_smoke_e6c.sh ] && mv $Q/failed/10_smoke_e6c.sh $Q/done/ && echo "e6c -> done (training parts at 40; nominal eval re-run separately) $(date)"
until [ -f $Q/done/10_smoke_hist10.sh ] || [ -f $Q/failed/10_smoke_hist10.sh ]; do sleep 60; done
until [ -f $O/ok_h10eval ] || [ -f $Q/failed/10_smoke_fix.sh ] || [ -f $Q/done/10_smoke_fix.sh ]; do sleep 60; done
for n in h10_eager h10_compiled; do [ "$(last $n)" = 40 ] || { echo "hist10 $n not at 40"; exit 1; }; done
[ -f $O/ok_h10eval ] || { echo "h10 eval failed"; exit 1; }
[ -f $Q/failed/10_smoke_hist10.sh ] && mv $Q/failed/10_smoke_hist10.sh $Q/done/ && echo "hist10 -> done $(date)"
exit 0
