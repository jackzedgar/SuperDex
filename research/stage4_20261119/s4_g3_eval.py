"""Stage 4 G3: score one Stage-3-style fit exactly as stage3_20261107/s3_eval_all.py does (test split of the probe objects,
the held-out objects and its own training objects, from the checkpoint with the lowest development 8-step object-position
median), so s3_g3.py reads it from runs/stage3_20261107/eval_<prefix>/<set>_<fit>/.

Usage: s4_g3_eval.py FIT_DIR   (e.g. runs/a1_full_20261028/s3_v3_S10/W1gzT750x4_s1; SUPERDEX_GPU_INDEX picks the GPU)
"""
import json
import os
import subprocess
import sys
from pathlib import Path

R = Path(os.environ["SUPERDEX_ROOT"])
sys.path.insert(0, str(R / "stage3_20261107"))
from s3_eval_all import best_checkpoint, S  # noqa: E402

fit = Path(sys.argv[1]).resolve()
prefix, own = fit.parent.name.rsplit("_", 1)
dev, update, ck = best_checkpoint(fit)
for label, manifest in (("probe", "S10"), ("heldout", "heldout"), ("seen", own)):
    out = S / ("eval" if prefix == "s3_wm" else f"eval_{prefix}") / f"{own}_{fit.name}" / label
    if (out / "s3_summary.json").exists():
        continue
    out.parent.mkdir(parents=True, exist_ok=True)
    (out.parent / "selected.json").write_text(json.dumps(dict(checkpoint=str(ck), update=update, development_pos8_median_mm=dev)))
    subprocess.run([sys.executable, "-u", str(R / "stage3_20261107/s3_eval.py"), str(ck), str(R / "runs/stage3_20261107/manifests" / f"{manifest}.json"), str(out)], check=True)
keep = {ck.resolve(), (fit / "checkpoint_final.pt").resolve()}  # disk: only the selected mark and the final model stay
for f in fit.glob("checkpoint_*.pt"):
    if f.resolve() not in keep:
        f.unlink()
print("scored", fit, update, dev)
