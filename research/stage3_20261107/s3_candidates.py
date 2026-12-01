"""Stage 3 (object amortization, offline): source-only candidate pool, fixed before any retargeting or model fit.

Rule (registered here, STATUS_STAGE3.md repeats it):
- OakInk-V2 (pinned revision): every program segment in which one hand has an interval and exactly one object in its
  object list, that object has a repaired mesh (object_repair/align_ds), the other hand does not hold the same object,
  and the interval lasts >= 0.8 s. The first 10 s of the interval are used (120 Hz source frames). Either hand.
- HOT3D (screen v4 rows, 153 clips): windows marked in-hand or stable-grasp whose other-hand two-tip proximity is <= 5 %,
  hand = the side with the larger proximity; coffee_pot and whiteboard_eraser excluded (articulated lid / vertical
  board, as in the A1 source-context rule).
- Per object the candidates are ordered by sha256("s3:" + object_key + ":" + source id) and the first 6 form the
  retarget pool. Which K = 2 enter the dataset is decided after retargeting by feasibility only (kinematic gates,
  then at least one settled anchor), never by a model or policy outcome.

Usage: s3_candidates.py OUT_JSON
"""
import ast
import hashlib
import json
import os
import sys
from pathlib import Path

R = Path(os.environ["SUPERDEX_ROOT"])
POOL = 6
MAX_SECONDS = 10.
EXCLUDED_HOT3D = {"coffee_pot", "whiteboard_eraser"}


def h(text):
    return hashlib.sha256(text.encode()).hexdigest()


def oakink():
    repair = set(os.listdir(R / "data/a1_sources/oakink2/object_repair/align_ds"))
    rows = []
    for f in sorted((R / "data/a1_sources/oakink2/program/program_info").glob("*.json")):
        for key, v in json.loads(f.read_text()).items():
            lh, rh = ast.literal_eval(key)
            for side, iv, objs, oobjs in (("left", lh, v.get("obj_list_lh"), v.get("obj_list_rh")), ("right", rh, v.get("obj_list_rh"), v.get("obj_list_lh"))):
                if iv is None or not objs or len(objs) != 1 or objs[0] not in repair or objs[0] in (oobjs or []):
                    continue
                if (iv[1] - iv[0]) / 120 < .8:
                    continue
                oid = objs[0]
                end = min(iv[1], iv[0] + int(MAX_SECONDS * 120))
                source_id = f"{f.stem}:{side}:{iv[0]}-{iv[1]}"
                rows.append(dict(source="oakink2", sequence=f.stem, interval=str((None, (iv[0], end))), source_interval=list(iv), program=dict(obj_list_rh=[oid], primitive=v["primitive"], interaction_mode=v["interaction_mode"]),
                                 hands=[side], object_key="oakink2_" + oid.replace("@", "_"), source_id=source_id))
    return rows


def hot3d():
    screen = json.loads((R / "runs/a1_full_20261028/public_catalog/hot3d_reference_screen_v4_partial.json").read_text())["rows"]
    rows = []
    for r in screen:
        if not set(r["candidate_strata"]) & {"in_hand_reorientation_candidate", "stable_grasp_transport_candidate"} or r["object_name"] in EXCLUDED_HOT3D:
            continue
        if min(r["right_two_tip_proximity_fraction"], r["left_two_tip_proximity_fraction"]) > .05:
            continue
        side = "right" if r["right_two_tip_proximity_fraction"] >= r["left_two_tip_proximity_fraction"] else "left"
        rows.append(dict(**r, source="hot3d", hands=[side], object_key=f"hot3d_{r['object_id']:06d}", source_id=f"{r['clip']}:{r['object_id']}:{r['start_frame']}-{r['end_frame']}"))
    return rows


def main():
    out = Path(sys.argv[1])
    assert not out.exists(), "The candidate pool is frozen once written"
    pools = {}
    for r in oakink() + hot3d():
        pools.setdefault(r["object_key"], []).append(r)
    candidates = []
    for key in sorted(pools):
        ranked = sorted(pools[key], key=lambda r: h(f"s3:{key}:{r['source_id']}"))
        for rank, r in enumerate(ranked[:POOL]):
            r.update(stratum="s3_single_hand", retarget_version=2, pool_rank=rank, pool_size=len(ranked), task_id=f"s3_{key}_{h(r['source_id'])[:10]}")
            candidates.append(r)
    sources = dict(oakink2_sequences=sorted({r["sequence"] for r in candidates if r["source"] == "oakink2"}), hot3d_clips=sorted({r["clip"] for r in candidates if r["source"] == "hot3d"}))
    summary = dict(objects=len(pools), objects_by_source={s: len({r["object_key"] for r in candidates if r["source"] == s}) for s in ("oakink2", "hot3d")},
                   candidates=len(candidates), **{k: len(v) for k, v in sources.items()})
    out.write_text(json.dumps(dict(rule=__doc__, pool_per_object=POOL, max_seconds=MAX_SECONDS, summary=summary, sources=sources, candidates=candidates), indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
