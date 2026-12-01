#!/usr/bin/env bash
# Usage (on the host, from anywhere): mk_d3_budget.sh SEED... ; writes queue/pending/38_e2_500d3_superdex_s<seed>.sh from
# queue/done/34_e2_500_superdex_s<seed>.sh: same command, run s4_e2_500d3_superdex_s<seed>, --iterations 11000,
# --max-gpu-hours 12.5, train-split evaluation only (D3 is scored on it).
set -e
cd ~/superdex/stage4_20261119/queue
for s in "$@"; do
  src=done/34_e2_500_superdex_s$s.sh
  out=pending/38_e2_500d3_superdex_s$s.sh
  grep -q -- "--iterations 14000" $src && grep -q -- "--max-gpu-hours 18.0" $src
  { echo "# 2026-11-28: D3 retest at B3-500's measured cost. B3-500 at update 6,000 costs ~87 GPU-h (s1 88.5; s2 / s3 projected"
    echo "# 88.2 / 84.9), not the ~124 projected on 11-25 when E2-500 was set to 14,000 iterations / 18 GPU-h, so those runs"
    echo "# (18.78 GPU-h with collection) give a ratio ~4.6 < 5. One change: 11,000 iterations, cap 12.5 GPU-h (+3.96 collection"
    echo "# -> ~15.6 expected, <= 16.46). In-training SR of the 14k runs is ~29-30 % from iteration ~9,600 on. Train split only."
    grep -v "^#" $src | grep -v "_L2.json\|_L3.json" \
      | sed -e "s/s4_e2_500_superdex_s$s/s4_e2_500d3_superdex_s$s/g" -e "s/--iterations 14000/--iterations 11000/" -e "s/--max-gpu-hours 18.0/--max-gpu-hours 12.5/"
  } > .staged/d3tmp_$s
  ( flock 9; mv .staged/d3tmp_$s $out ) 9>.lock
  echo "queued $out"
done
