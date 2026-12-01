#!/usr/bin/env bash
# Stage 3 extension pipeline: extended selection (s3_extend.py), reference-replay data for the extra objects' tasks on
# GPUs 4-7, the extended set's manifest and normalization, then W1gz (gate + Huber + no object code) seeds 1-4 on it.
# Usage (on pro5000-2, in tmux): s3_ext.sh
set -e
cd ~/superdex
S=runs/stage3_20261107
M=$S/manifests
source stage012_20261103/activate_pro.sh >/dev/null 2>&1
unset A1_PORTABLE_MODEL_MANIFEST
[ -f $S/selection_ext.json ] || python stage3_20261107/s3_extend.py $S/selection.json $S/candidates.json $S/anchors $S/selection_ext.json
python - <<'EOF'
import json
S = "runs/stage3_20261107"
e = json.load(open(f"{S}/selection_ext.json"))
for q in (100000, 200000):
    tasks = {k: [t for t in e["dataset_tasks"][k] if e["extension_quota"][t] == q] for k in e["extension_objects"]}
    json.dump(dict(dataset_tasks={k: v for k, v in tasks.items() if v}), open(f"{S}/ext_q{q // 1000}.json", "w"))
EOF
for r in $(seq 0 11); do
  bash -c "export SUPERDEX_GPU_INDEX=$((4 + r % 4)); source stage012_20261103/activate_pro.sh; unset A1_PORTABLE_MODEL_MANIFEST; python -u stage3_20261107/s3_collect.py --selection $S/ext_q100.json --rank $r --world 12 --quota 100000" > $S/collect_ext100_rank$r.log 2>&1 &
done
for r in 0 1 2 3; do
  bash -c "export SUPERDEX_GPU_INDEX=$((4 + r)); source stage012_20261103/activate_pro.sh; unset A1_PORTABLE_MODEL_MANIFEST; python -u stage3_20261107/s3_collect.py --selection $S/ext_q200.json --rank $r --world 4 --quota 200000" > $S/collect_ext200_rank$r.log 2>&1 &
done
wait
echo "extension collection done"
SET=$(python -c "import json; print(json.load(open('$S/selection_ext.json'))['summary']['largest_set'])")
export CUDA_VISIBLE_DEVICES=
[ -f $M/$SET.json ] || python stage3_20261107/s3_freeze.py $S/selection_ext.json $SET $M/$SET.json
[ -f $M/${SET}_norm.pt ] || python stage012_20261103/s1_exec.py fit_a1_normalization.py --manifest $M/$SET.json --output $M/${SET}_norm.pt
echo "set ready: $SET"
for s in 1 2 3 4; do
  bash -c "export SUPERDEX_GPU_INDEX=$((3 + s)); source stage012_20261103/activate_pro.sh; unset A1_PORTABLE_MODEL_MANIFEST; export S3_LOSS=huber S3_GATE=1 S3_CODE=zero
    mkdir -p runs/a1_full_20261028/s3_v3_$SET
    python -u stage3_20261107/s3_train.py --manifest $M/$SET.json --normalization $M/${SET}_norm.pt --kind W1 --seed $s --run s3_v3_$SET/W1gz_s$s \
      --updates 3000 --eval-at 500,1000,1500,2000,2500,3000 --keep --compile --prefetch" > $S/fit3_${SET}_W1gz_s$s.log 2>&1 &
done
wait
echo "extension fits done"
