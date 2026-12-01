#!/usr/bin/env bash
# Score W1gzT750 seeds 5-8 (S10, S60) once they end, rewrite the v3 table and the G3 verdicts (s3_g3.py).
# Usage (on pro5000-2, in tmux): s3_score8.sh
cd ~/superdex
S=runs/stage3_20261107
M=$S/manifests
until [ $(ls runs/a1_full_20261028/s3_v3_S10/W1gzT750_s[5-8]/summary.json runs/a1_full_20261028/s3_v3_S60/W1gzT750_s[5-8]/summary.json 2>/dev/null | wc -l) -ge 8 ]; do sleep 30; done
for g in 0 1 2 3 4 5 6 7; do
  bash -c "export SUPERDEX_GPU_INDEX=$g; source stage012_20261103/activate_pro.sh; unset A1_PORTABLE_MODEL_MANIFEST; python -u stage3_20261107/s3_eval_all.py $g 8 s3_v3" > $S/eval3s8_shard$g.log 2>&1 &
done
wait
i=0
for d in $S/eval_s3_v3/*; do
  [ -f $d/heldout_dev/s3_summary.json ] && continue
  ck=$(python3 -c "import json; print(json.load(open('$d/selected.json'))['checkpoint'])")
  bash -c "export SUPERDEX_GPU_INDEX=$((i % 8)); source stage012_20261103/activate_pro.sh; unset A1_PORTABLE_MODEL_MANIFEST; python -u stage3_20261107/s3_eval.py $ck $M/heldout.json $d/heldout_dev --split development" > /dev/null 2>&1 &
  i=$((i + 1))
done
wait
.venv-mjw/bin/python $S/s3_v3_table.py > $S/s3_v3_table.txt
cd $S
for v in W1gzT750 W1gz; do ~/superdex/.venv-mjw/bin/python ~/superdex/stage3_20261107/s3_g3.py $v; done > s3_g3.jsonl
echo "seeds 5-8 scored $(date)"
