#!/usr/bin/env bash
# Stage 3 settling anchors (stage 0's s0_anchors.py, unchanged) for every kinematically qualified candidate task that
# has none yet, split over shards; each shard writes its own directory (the summary file is rewritten per task).
# Usage (on pro5000-2, in tmux): s3_anchors.sh GPU SHARD NSHARDS
set -e
cd ~/superdex
export SUPERDEX_GPU_INDEX=$1
source stage012_20261103/activate_pro.sh
unset A1_PORTABLE_MODEL_MANIFEST  # Stage 3 scenes are built on this host: scene.xml paths are local
OUT=runs/stage3_20261107/anchors_shard$2
TASKS=$(python - "$2" "$3" <<'EOF'
import json, os, sys
shard, n = int(sys.argv[1]), int(sys.argv[2])
done = set()
for d in os.listdir("runs/stage3_20261107"):
    if d.startswith("anchors_shard") and os.path.isdir("runs/stage3_20261107/" + d):
        done |= {f[:-4] for f in os.listdir("runs/stage3_20261107/" + d) if f.endswith(".npz")}
ok = []
for r in json.load(open("runs/stage3_20261107/candidates.json"))["candidates"]:
    q = f"data/a1_processed/tasks/{r['task_id']}/qualification.json"
    if os.path.exists(q) and json.load(open(q))["kinematic_candidate"] and os.path.exists(f"data/a1_geometry/objects/{r['object_key']}/grid.json") and r["task_id"] not in done:
        ok.append(r["task_id"])
print(" ".join(sorted(ok)[shard::n]))
EOF
)
[ -n "$TASKS" ] && python -u stage012_20261103/s0_anchors.py $OUT $TASKS
