"""Stage 4 G1 (2026-11-23): freeze the G1 decision before any locked-test access. The fitted variant is G1 fix round 5
(W2 object head + increment-scaled huber object loss, 4 x 8192 SiLU, bf16, phase A 2,000 updates at 2e-4 + phase B 38,000
updates warm-restart cosine from 1e-4; 40,000 updates of 20,480 windows), every seed, final checkpoints, no selection.
Refuses to overwrite; requires every run to have completed its registered updates with the test unopened.
Usage: s4_g1_decision.py OUT_JSON RUN_DIR [RUN_DIR ...]   (paths relative to SUPERDEX_ROOT)"""
import datetime
import hashlib
import json
import os
import sys
from pathlib import Path

R = Path(os.environ["SUPERDEX_ROOT"])
out, runs = R / sys.argv[1], [R / x for x in sys.argv[2:]]
assert not out.exists(), f"{out} exists: a frozen decision is never rewritten"
manifest = R / "runs/stage4_20261119/manifests/g1_ppo.json"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


checkpoints, sums, dev = [], [], {}
for d in runs:
    s = json.loads((d / "summary.json").read_text())
    total = s["updates"] + s.get("update_offset", 0)
    assert s["status"] == "updates_complete" and 40000 in (total, s["updates"]) and s["formal"] and not s["test_opened"], (d.name, s)
    c = d / "checkpoint_final.pt"
    checkpoints.append(str(c.relative_to(R)))
    sums.append(sha(c))
    v = d / "validation_summary_40000.json"
    dev[d.name] = dict(path=str(v.relative_to(R)), sha256=sha(v))
decision = dict(
    status="FROZEN_BEFORE_LOCKED_TEST",
    frozen_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec="seconds"),
    gate="G1 (plan): locked test, natural sampling; 8-step object position median <= 3 mm and orientation median <= 3 deg; "
         "contact-switch 8-step P90 <= 8 mm and <= 8 deg; >= 80 % of 32-step windows within 15 mm",
    rule="G1 passes iff every seed passes every criterion; all seeds and only their final checkpoints are tested; no "
         "checkpoint, seed or variant selection after this file",
    variant="G1 fix round 5: W2 (contact acceleration F/m and I^-1 tau, Newton-Euler about the COM with context mass / "
            "inertia and gravity, learned pose residual) + IncrementLoss huber, 4 x 8192, 40,000 updates",
    fix_history=["round 1: capacity 4 x 4096 / switch weighting x2", "round 2: capacity 4 x 8192", "round 3: W2 object head",
                 "round 4: + increment-scaled huber object loss", "round 5: + 2x training (phase B 38,000 updates)"],
    development_basis="dev natural at 20,000 updates (all three seeds): median 1.48-1.52 mm, 1.57-1.64 deg, switch P90 "
                      "6.7-7.0 mm / 7.7-7.9 deg, H32 <= 15 mm 94.7-94.8 %",
    manifest=str(manifest.relative_to(R)), manifest_sha256=sha(manifest),
    checkpoints=checkpoints, checkpoint_sha256s=sums, development_summaries=dev)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(decision, indent=1))
print(json.dumps(dict(decision=str(out), checkpoints=checkpoints, sha256=[x[:12] for x in sums])), flush=True)
