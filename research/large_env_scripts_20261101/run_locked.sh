#!/usr/bin/env bash
# Freezes the configuration, opens the locked test split for the six final checkpoints, then aggregates.
cd "$HOME/projects/dexmimic/superdex"
export SUPERDEX_ROOT=$PWD PYTHONPATH=$PWD/scripts
source activate_mjw.sh
export SUPERDEX_ROOT=$PWD PYTHONPATH=$PWD/scripts
D=runs/large_env_20261101/pdf_formal
RUN=runs/a1_full_20261028
PARENT=pdf_formal_wm
TEST=pdf_formal_test
mkdir -p "$RUN/$TEST"
python - <<EOF
import hashlib, json
paths = [f"$RUN/$PARENT/{k}_s{s}/checkpoint_final.pt" for s in (23, 47, 89) for k in ("W0", "W1")]
digest = [hashlib.sha256(open(p, "rb").read()).hexdigest() for p in paths]
json.dump(dict(status="FROZEN_BEFORE_LOCKED_TEST", configuration="research_plan_and_algorithm_pdfs; initial formal configuration, no development-selected revision; 4000 updates", selection_rule="All six final checkpoints evaluated; no model selected using development results.", checkpoints=paths, checkpoint_sha256s=digest), open("$D/decision.json", "w"), indent=1)
EOF
gpu=0
for s in 23 47 89; do
  for k in W0 W1; do
    (export SUPERDEX_GPU_INDEX=$gpu; source activate_mjw.sh; export SUPERDEX_ROOT=$PWD PYTHONPATH=$PWD/scripts; python -u large_env_scripts_20261101/train_wm_pdf.py evaluate_a1_final.py --checkpoint "$RUN/$PARENT/${k}_s$s/checkpoint_final.pt" --manifest "$D/frozen.json" --decision "$D/decision.json" --run "$TEST/${k}_s$s" > "$D/test_${k}_s$s.log" 2>&1; echo "$k $s exit $?" >> "$D/test_status.log") &
  done
  wait
  gpu=$((gpu+1))
done
python large_env_scripts_20261101/aggregate_g1.py "$TEST" "$D/g1_verdict.json" > "$D/g1_verdict.txt" 2>&1
echo "aggregate exit $? $(date -Is)" >> "$D/test_status.log"
