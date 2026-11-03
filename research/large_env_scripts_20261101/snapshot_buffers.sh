#!/usr/bin/env bash
# Keeps a copy of each rank's reset buffer for every evaluation, matching policy_<update>.pt.
cd "$HOME/projects/dexmimic/superdex/runs/large_env_20261101/ppo_b3" || exit 1
while true; do
  for f in buffers_stats_*_rank*.json; do
    [ -e "$f" ] || continue
    u=${f#buffers_stats_}; u=${u%%_rank*}; r=${f##*_rank}; r=${r%.json}
    t=buffers_${u}_rank$r.pt
    [ -e "$t" ] || cp "buffers_rank$r.pt" "$t"
  done
  sleep 20
done
