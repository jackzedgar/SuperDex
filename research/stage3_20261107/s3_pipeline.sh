#!/usr/bin/env bash
# Stage 3 data pipeline after the source fetch: retarget the rest of the pool, settle anchors on 4 GPUs, merge them,
# freeze the selection, then collect reference-replay data with 32 processes on the 8 GPUs (4 per GPU, CPU-bound).
# Usage (on pro5000-2, in tmux): s3_pipeline.sh
set -e
cd ~/superdex
S=runs/stage3_20261107
until grep -q '"event": "end"' $S/fetch.log; do sleep 20; done
bash -c "source stage012_20261103/activate_pro.sh; export CUDA_VISIBLE_DEVICES=; python -u stage3_20261107/s3_retarget.py $S/candidates.json --workers 160" > $S/retarget2.log 2>&1
for s in 0 1 2 3; do
  bash stage3_20261107/s3_anchors.sh $((s + 2)) $s 4 > $S/anc2_shard$s.log 2>&1 &
done
wait
source stage012_20261103/activate_pro.sh >/dev/null 2>&1
python - <<'EOF'
import json, os, shutil
S = "runs/stage3_20261107"
os.makedirs(S + "/anchors", exist_ok=True)
summary = {}
for d in sorted(x for x in os.listdir(S) if x.startswith("anchors_shard") and os.path.isdir(f"{S}/{x}")):
    for f in os.listdir(f"{S}/{d}"):
        if f.endswith(".npz"):
            shutil.copy2(f"{S}/{d}/{f}", f"{S}/anchors/{f}")
    p = f"{S}/{d}/anchors_summary.json"
    if os.path.exists(p):
        summary.update(json.load(open(p)))
json.dump(summary, open(f"{S}/anchors/anchors_summary.json", "w"), indent=1)
print("anchors merged", len(summary))
EOF
python stage3_20261107/s3_select.py $S/candidates.json $S/anchors/anchors_summary.json $S/selection.json
sha256sum $S/selection.json
unset A1_PORTABLE_MODEL_MANIFEST
for r in $(seq 0 31); do
  bash -c "export SUPERDEX_GPU_INDEX=$((r % 8)); source stage012_20261103/activate_pro.sh; unset A1_PORTABLE_MODEL_MANIFEST; python -u stage3_20261107/s3_collect.py --selection $S/selection.json --rank $r --world 32 --quota 100000" > $S/collect_rank$r.log 2>&1 &
done
wait
echo "collection done"
