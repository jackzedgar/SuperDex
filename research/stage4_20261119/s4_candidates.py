"""Stage 4 full trajectory set: source-only candidate pool, fixed before any retargeting, anchor or model outcome.

Rule (STATUS_STAGE4.md repeats it). Stage 3's single-hand rule without its per-object cap, plus the bimanual strata:
- OakInk-V2 single hand: every program segment in which one hand has an interval and exactly one object, that object has
  a repaired mesh, the other hand does not hold the same object, and the interval lasts >= 0.8 s; first 10 s used.
- OakInk-V2 bimanual: both hands have intervals whose object lists are the same single object with a repaired mesh, and
  the two intervals overlap for >= 0.8 s; the first 10 s of the overlap, both hands.
- HOT3D (full train_quest3 screen with the registered a1_screen_hot3d.py): single hand = in-hand or stable-grasp windows
  with other-hand two-tip proximity <= 5 % (side with the larger proximity, as Stage 3); bimanual = bimanual-handover
  windows (both hands, as Probe-40's bimanual stratum); coffee_pot and whiteboard_eraser excluded (as A1 and Stage 3).
- Ordering inside each (object, stratum) by sha256("s4:" + object_key + ":" + source_id); no cap here. Which tasks form the
  1,944-trajectory set is decided after retargeting and the physical filter by s4_select.py, never by a model or policy.

Usage: s4_candidates.py HOT3D_SCREEN_JSON OUT_JSON
"""
import ast
import hashlib
import json
import os
import sys
from pathlib import Path

R = Path(os.environ["SUPERDEX_ROOT"])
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
            L, Rr = v.get("obj_list_lh") or [], v.get("obj_list_rh") or []
            for side, iv, objs, oobjs in (("left", lh, L, Rr), ("right", rh, Rr, L)):
                if iv is None or len(objs) != 1 or objs[0] not in repair or objs[0] in oobjs:
                    continue
                if (iv[1] - iv[0]) / 120 < .8:
                    continue
                oid = objs[0]
                end = min(iv[1], iv[0] + int(MAX_SECONDS * 120))
                rows.append(dict(source="oakink2", sequence=f.stem, interval=str((None, (iv[0], end))), source_interval=list(iv),
                                 program=dict(obj_list_rh=[oid], primitive=v["primitive"], interaction_mode=v["interaction_mode"]),
                                 hands=[side], stratum="s4_single_hand", object_key="oakink2_" + oid.replace("@", "_"), source_id=f"{f.stem}:{side}:{iv[0]}-{iv[1]}"))
            if lh is not None and rh is not None and len(L) == 1 and L == Rr and L[0] in repair:
                lo, hi = max(lh[0], rh[0]), min(lh[1], rh[1])
                if (hi - lo) / 120 < .8:
                    continue
                oid = L[0]
                end = min(hi, lo + int(MAX_SECONDS * 120))
                rows.append(dict(source="oakink2", sequence=f.stem, interval=str((None, (lo, end))), source_interval=[lo, hi],
                                 program=dict(obj_list_rh=[oid], primitive=v["primitive"], interaction_mode=v["interaction_mode"]),
                                 hands=["right", "left"], stratum="s4_bimanual", object_key="oakink2_" + oid.replace("@", "_"), source_id=f"{f.stem}:both:{lo}-{hi}"))
    return rows


def hot3d(screen):
    rows = []
    for r in json.loads(Path(screen).read_text())["rows"]:
        strata = set(r["candidate_strata"])
        if r["object_name"] in EXCLUDED_HOT3D or not strata:
            continue
        key, sid = f"hot3d_{r['object_id']:06d}", f"{r['clip']}:{r['object_id']}:{r['start_frame']}-{r['end_frame']}"
        if "bimanual_handover_candidate" in strata:
            rows.append(dict(**r, source="hot3d", hands=["right", "left"], stratum="s4_bimanual", object_key=key, source_id=sid))
        elif strata & {"in_hand_reorientation_candidate", "stable_grasp_transport_candidate"} and min(r["right_two_tip_proximity_fraction"], r["left_two_tip_proximity_fraction"]) <= .05:
            side = "right" if r["right_two_tip_proximity_fraction"] >= r["left_two_tip_proximity_fraction"] else "left"
            rows.append(dict(**r, source="hot3d", hands=[side], stratum="s4_single_hand", object_key=key, source_id=sid))
    return rows


def main():
    screen, out = sys.argv[1], Path(sys.argv[2])
    assert not out.exists(), "The candidate pool is frozen once written"
    pools = {}
    for r in oakink() + hot3d(screen):
        pools.setdefault((r["object_key"], r["stratum"]), []).append(r)
    candidates = []
    for (key, stratum) in sorted(pools):
        ranked = sorted(pools[(key, stratum)], key=lambda r: h(f"s4:{key}:{r['source_id']}"))
        for rank, r in enumerate(ranked):
            r.update(retarget_version=2, pool_rank=rank, pool_size=len(ranked), task_id=f"s4{'b' if stratum == 's4_bimanual' else ''}_{key}_{h(r['source_id'])[:10]}")
            candidates.append(r)
    assert len({r["task_id"] for r in candidates}) == len(candidates)
    sources = dict(oakink2_sequences=sorted({r["sequence"] for r in candidates if r["source"] == "oakink2"}), hot3d_clips=sorted({r["clip"] for r in candidates if r["source"] == "hot3d"}))
    count = lambda f: sum(1 for r in candidates if f(r))
    summary = dict(candidates=len(candidates), objects=len({r["object_key"] for r in candidates}),
                   by_stratum={s: count(lambda r, s=s: r["stratum"] == s) for s in ("s4_single_hand", "s4_bimanual")},
                   by_source={s: count(lambda r, s=s: r["source"] == s) for s in ("oakink2", "hot3d")},
                   objects_by_source={s: len({r["object_key"] for r in candidates if r["source"] == s}) for s in ("oakink2", "hot3d")},
                   **{k: len(v) for k, v in sources.items()})
    out.write_text(json.dumps(dict(rule=__doc__, max_seconds=MAX_SECONDS, screen=str(screen), summary=summary, sources=sources, candidates=candidates), indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
