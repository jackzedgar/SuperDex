#!/usr/bin/env bash
# Stage 4 (2026-11-25): moves each queue/.staged/06_ppocont_*.sh (s4_ppo_continue.sh) to pending as soon as its run's
# checkpoint_final.pt exists (written when the 48 h wall-clock stop ends training); exits when none is left (max ~10 days).
# CPU only. Run from ~/superdex under nohup.
cd ~/superdex/stage4_20261119/queue || exit 1
for i in $(seq 1 14400); do
  left=0
  for f in .staged/06_ppocont_*.sh; do
    [ -f "$f" ] || continue
    left=1
    d=$(sed -n 's/^D=//p' "$f")
    if [ -f ~/superdex/"$d"/checkpoint_final.pt ]; then
      ( flock 9; mv "$f" pending/ ) 9>.lock && echo "$(date -Is) queued $(basename "$f")"
    fi
  done
  [ $left = 0 ] && { echo "$(date -Is) none left"; exit 0; }
  sleep 60
done
