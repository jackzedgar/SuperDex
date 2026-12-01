"""Freeze Stage 3 reference-replay shards of an object set into a manifest the registered WindowPool and verifier accept
(same integrity contract as stage012_20261103/s1_freeze.py: every column file hashed, geometry and hand kinematics bound,
family split recorded per episode).

Usage: s3_freeze.py SELECTION_JSON SET OUTPUT_JSON [--data-root data/stage3/refreplay]
SET: a training set name from the selection (S10, S35, ...), "heldout", or "all" (every dataset object).
"""
import argparse
import collections
import hashlib
import json
import os
import sys
from pathlib import Path

R = Path(os.environ["SUPERDEX_ROOT"])
sys.path.insert(0, str(R / "stage012_20261103"))
import s1_patches  # noqa: E402,F401  (paths, segment_end)
from a1_episode_contract import is_complete_episode  # noqa: E402


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("selection", type=Path)
    p.add_argument("set")
    p.add_argument("output", type=Path)
    p.add_argument("--data-root", default="data/stage3/refreplay")
    a = p.parse_args()
    output = R / a.output
    assert not output.exists()
    selection = json.loads(a.selection.read_text())
    objects = sorted(selection["dataset_tasks"]) if a.set == "all" else selection["heldout"] if a.set == "heldout" else selection["sets"][a.set]
    tasks = sorted(t for k in objects for t in selection["dataset_tasks"][k])
    rows, seen, families, splits = [], set(), {}, collections.Counter()
    terminations, kinds = collections.Counter(), collections.Counter()
    for task in tasks:
        path = R / a.data_root / task
        meta = json.loads((path / "schema.json").read_text())
        recorded = [json.loads(x) for x in (path / "episodes.jsonl").read_text().splitlines() if x]
        for e in recorded:
            assert e["episode_sha256"] not in seen, "Duplicate complete episode"
            seen.add(e["episode_sha256"])
            if e["family"] in families:
                assert families[e["family"]] == e["split"], "Family leakage"
            families[e["family"]] = e["split"]
            assert e["metadata"]["method"] == "stage1_reference_replay"
        entries = [e for e in recorded if is_complete_episode(e)]
        for e in entries:
            splits[e["split"]] += e["controls"]
            terminations[e["termination"]] += 1
            kinds[e["metadata"]["start_kind"]] += e["controls"]
        files = {}
        for name in ["schema.json", "episodes.jsonl"] + [k + ".bin" for k in meta["columns"]]:
            f = path / name
            files[name] = dict(bytes=f.stat().st_size, sha256=sha(f))
        rows.append(dict(path=str(path.relative_to(R)), task_id=meta["task_id"], object_key=meta["object_key"], quality=meta["quality"], controls=sum(e["controls"] for e in entries), episodes=len(entries),
                         recorded_episodes=len(recorded), excluded_incomplete_episode_ids=[e["id"] for e in recorded if not is_complete_episode(e)],
                         excluded_incomplete_controls=sum(e["controls"] for e in recorded if not is_complete_episode(e)), files=files))
    assert sorted(r["task_id"] for r in rows) == tasks and sorted({r["object_key"] for r in rows}) == objects
    hands = {side: dict(bytes=(R / f"data/a1_processed/assets/hands/{side}/kinematics.npz").stat().st_size, sha256=sha(R / f"data/a1_processed/assets/hands/{side}/kinematics.npz")) for side in ["right", "left"]}
    out = dict(status="FROZEN_FULL_A1_DATA_V1", formal=True, frozen_integrity_version=1, stage=f"stage 3 (object amortization), reference replay, object set {a.set}",
               selection_sha256=sha(a.selection), object_set=a.set, hand_kinematics=hands, shards=rows, object_keys=objects,
               geometry={k: sha(R / f"data/a1_geometry/objects/{k}/sdf.npz") for k in objects},
               probe40_sha256=sha(R / "configs/a1_probe40_v1.json"),
               controls=sum(r["controls"] for r in rows), episodes=sum(r["episodes"] for r in rows), recorded_episodes=len(seen),
               excluded_incomplete_controls=sum(r["excluded_incomplete_controls"] for r in rows), split_controls=dict(splits),
               families=len(families), terminations=dict(terminations), controls_by_start_kind=dict(kinds),
               episode_eligibility="physical_failure, reference_end or segment_end (2 s replay budget)",
               split_protocol="Family = source sequence + context seed; 70/15/15 by hash; whole episodes only.",
               training_sampling="Uniform objects, then uniform eligible windows within object.",
               thresholds=json.loads((R / "configs/a1_full_execution_20261028.json").read_text())["plan"]["original_G1_thresholds"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(out, indent=2))
    print(output, len(objects), "objects", len(tasks), "tasks", dict(splits), flush=True)


if __name__ == "__main__":
    main()
