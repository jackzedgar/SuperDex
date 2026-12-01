"""Stage 3: score every finished fit on the test split of (a) the probe objects (S10's manifest), (b) the held-out objects
and (c) its own training objects, each from the checkpoint with the lowest development 8-step object-position median
(balanced windows) among its kept marks. Shard over GPUs; reruns skip finished evaluations.

Usage: s3_eval_all.py SHARD NSHARDS [PREFIX]   (SUPERDEX_GPU_INDEX picks the GPU; PREFIX: fit family, default s3_wm)
"""
import json
import os
import subprocess
import sys
from pathlib import Path

R = Path(os.environ["SUPERDEX_ROOT"])
S = R / "runs/stage3_20261107"
FITS = R / "runs/a1_full_20261028"


def best_checkpoint(fit):
    rows = []
    for f in fit.glob("validation_summary_*.json"):
        update = int(f.stem.split("_")[-1])
        ck = fit / f"checkpoint_{update:05d}.pt"
        if update > 0 and ck.exists():
            rows.append((json.loads(f.read_text())["metrics"]["H8_balanced"]["overall"]["position_median_mm"], update, ck))
    return min(rows) if rows else None


def main():
    shard, n = int(sys.argv[1]), int(sys.argv[2])
    prefix = sys.argv[3] if len(sys.argv) > 3 else "s3_wm"
    jobs = []
    for fit in sorted(FITS.glob(f"{prefix}_S*/*_s*")):
        if not (fit / "summary.json").exists():
            continue
        best = best_checkpoint(fit)
        if best is None:
            continue
        own = fit.parent.name.removeprefix(f"{prefix}_")
        for label, manifest in (("probe", "S10"), ("heldout", "heldout"), ("seen", own)):
            out = S / ("eval" if prefix == "s3_wm" else f"eval_{prefix}") / f"{own}_{fit.name}" / label
            if not (out / "s3_summary.json").exists():
                jobs.append((best, out, S / "manifests" / f"{manifest}.json"))
    for (dev, update, ck), out, manifest in jobs[shard::n]:
        out.parent.mkdir(parents=True, exist_ok=True)
        (out.parent / "selected.json").write_text(json.dumps(dict(checkpoint=str(ck), update=update, development_pos8_median_mm=dev)))
        subprocess.run([sys.executable, "-u", str(R / "stage3_20261107/s3_eval.py"), str(ck), str(manifest), str(out)], check=True)


if __name__ == "__main__":
    main()
