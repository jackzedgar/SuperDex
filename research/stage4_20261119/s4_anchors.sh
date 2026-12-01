#!/usr/bin/env bash
# Stage 4 settling anchors (stage 0's s0_anchors.py, unchanged) for every kinematically qualified Stage 4 candidate with an
# SDF grid and no anchors yet; shard SHARD of NSHARDS writes runs/stage4_20261119/anchors_full/shardSHARD.
# Usage (queue job; SUPERDEX_GPU_INDEX set by the worker): s4_anchors.sh SHARD NSHARDS
# (2026-11-20: shards were index-based over the not-yet-anchored list, so shards started later skipped tasks; now hash-based.)
set -e
cd ~/superdex
source stage012_20261103/activate_pro.sh
unset A1_PORTABLE_MODEL_MANIFEST  # Stage 4 dataset scenes are built on this host: scene.xml paths are local
OUT=runs/stage4_20261119/anchors_full/shard$1
mkdir -p $OUT
TASKS=$(python - "$1" "$2" <<'PY'
import glob, json, os, sys
shard, n = int(sys.argv[1]), int(sys.argv[2])
done = {os.path.basename(f)[:-4] for f in glob.glob("runs/stage4_20261119/anchors_full/shard*/*.npz")}
ok = []
for r in json.load(open("runs/stage4_20261119/candidates.json"))["candidates"]:
    q = f"data/a1_processed/tasks/{r['task_id']}/qualification.json"
    if os.path.exists(q) and json.load(open(q))["kinematic_candidate"] and os.path.exists(f"data/a1_geometry/objects/{r['object_key']}/grid.json") and r["task_id"] not in done:
        ok.append(r["task_id"])
import hashlib  # shard by a stable hash of the task id: shards started at different times still cover every task once
print(" ".join(t for t in sorted(ok) if int(hashlib.sha256(t.encode()).hexdigest(), 16) % n == shard))
PY
)
[ -n "$TASKS" ] && python -u stage012_20261103/s0_anchors.py $OUT $TASKS
echo "anchors shard $1 done"
