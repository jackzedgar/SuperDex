"""Stage 4: the registered HOT3D source screen (scripts/a1_screen_hot3d.py, function `one` per clip, unchanged) over every
downloaded train_quest3 clip, in parallel processes; the summary has the registered format.

Usage: s4_screen.py OUT_JSON [--workers 64]
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

R = Path(os.environ["SUPERDEX_ROOT"])
sys.path.insert(0, str(R / "scripts"))


def run(p):
    import a1_screen_hot3d
    try:
        return a1_screen_hot3d.one(Path(p)), None
    except Exception as e:  # recorded like the registered screen
        return [], {"clip": Path(p).parent.name, "error": repr(e)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=64)
    a = ap.parse_args()
    clips = sorted(str(p) for p in (R / "data/a1_sources/hot3d").glob("*/annotations.json.gz"))
    start, rows, errors = time.monotonic(), [], []
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for r, err in pool.imap(run, clips, chunksize=4):
            rows.extend(r)
            if err:
                errors.append(err)
    keys = ["stable_grasp_transport_candidate", "in_hand_reorientation_candidate", "bimanual_handover_candidate"]
    summary = dict(cpu_wall_seconds=time.monotonic() - start, clips=len({r["clip"] for r in rows}), clips_screened=len(clips), objects=len({r["object_id"] for r in rows}),
                   candidate_windows=sum(bool(r["candidate_strata"]) for r in rows), candidate_counts={k: sum(k in r["candidate_strata"] for r in rows) for k in keys},
                   scope="Stage 4 full train_quest3 screen with the registered a1_screen_hot3d.one; source-only, no physics or policy claim.", errors=errors, rows=rows)
    Path(a.out).write_text(json.dumps(summary))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("rows", "errors")}), len(errors), "errors", flush=True)


if __name__ == "__main__":
    main()
