"""Stage 4 G1 (full): freeze the PPO-Sim checkpoint data (registered collect_large.py, Probe-40, qualities sr20 / sr50 /
sr80, policy noise 0.1, 100k controls per task and quality, ~12 M) into a manifest the registered WindowPool and verifier
accept, with the same integrity contract as stage3_20261107/s3_freeze.py (every column file hashed, geometry and hand
kinematics bound, family split per episode; a family = source sequence + context seed keeps one split across qualities).

Usage: s4_freeze_g1.py OUTPUT_JSON --data-root data/stage4/g1_ppo --qualities sr20,sr50,sr80
"""
import argparse
import collections
import json
import os
import sys
from pathlib import Path

R = Path(os.environ["SUPERDEX_ROOT"])
sys.path.insert(0, str(R / "stage012_20261103"))
sys.path.insert(0, str(R / "stage3_20261107"))
import s1_patches  # noqa: E402,F401  (paths, segment_end)
from a1_episode_contract import is_complete_episode  # noqa: E402
from s3_freeze import sha  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--data-root", default="data/stage4/g1_ppo")
    p.add_argument("--qualities", default="sr20,sr50,sr80")
    a = p.parse_args()
    output = R / a.output
    assert not output.exists()
    tasks = sorted(r["task_id"] for r in json.loads((R / "configs/a1_probe40_v1.json").read_text())["tasks"])
    rows, seen, families, splits = [], set(), {}, collections.Counter()
    terminations, by_quality, objects = collections.Counter(), collections.Counter(), set()
    for quality in a.qualities.split(","):
        for task in tasks:
            path = R / a.data_root / quality / task
            meta = json.loads((path / "schema.json").read_text())
            recorded = [json.loads(x) for x in (path / "episodes.jsonl").read_text().splitlines() if x]
            for e in recorded:
                assert e["episode_sha256"] not in seen, "Duplicate complete episode"
                seen.add(e["episode_sha256"])
                if e["family"] in families:
                    assert families[e["family"]] == e["split"], "Family leakage"
                families[e["family"]] = e["split"]
                assert e["metadata"]["method"] == "research_plan_and_algorithm_pdfs" and e["metadata"]["policy_noise_sigma"] == .1
            entries = [e for e in recorded if is_complete_episode(e)]
            for e in entries:
                splits[e["split"]] += e["controls"]
                terminations[e["termination"]] += 1
                by_quality[quality] += e["controls"]
            files = {}
            for name in ["schema.json", "episodes.jsonl"] + [k + ".bin" for k in meta["columns"]]:
                f = path / name
                files[name] = dict(bytes=f.stat().st_size, sha256=sha(f))
            objects.add(meta["object_key"])
            rows.append(dict(path=str(path.relative_to(R)), task_id=meta["task_id"], object_key=meta["object_key"], quality=meta["quality"], controls=sum(e["controls"] for e in entries), episodes=len(entries),
                             recorded_episodes=len(recorded), excluded_incomplete_episode_ids=[e["id"] for e in recorded if not is_complete_episode(e)],
                             excluded_incomplete_controls=sum(e["controls"] for e in recorded if not is_complete_episode(e)), files=files))
    objects = sorted(objects)
    hands = {side: dict(bytes=(R / f"data/a1_processed/assets/hands/{side}/kinematics.npz").stat().st_size, sha256=sha(R / f"data/a1_processed/assets/hands/{side}/kinematics.npz")) for side in ["right", "left"]}
    out = dict(status="FROZEN_FULL_A1_DATA_V1", formal=True, frozen_integrity_version=1, stage="stage 4 G1 (full): PPO-Sim checkpoint data on Probe-40",
               qualities=a.qualities.split(","), hand_kinematics=hands, shards=rows, object_keys=objects,
               geometry={k: sha(R / f"data/a1_geometry/objects/{k}/sdf.npz") for k in objects},
               probe40_sha256=sha(R / "configs/a1_probe40_v1.json"),
               controls=sum(r["controls"] for r in rows), episodes=sum(r["episodes"] for r in rows), recorded_episodes=len(seen),
               excluded_incomplete_controls=sum(r["excluded_incomplete_controls"] for r in rows), split_controls=dict(splits), controls_by_quality=dict(by_quality),
               families=len(families), terminations=dict(terminations),
               split_protocol="Family = source sequence + context seed; 70/15/15 by hash; whole episodes only.",
               training_sampling="Uniform objects, then uniform eligible windows within object.",
               thresholds=json.loads((R / "configs/a1_full_execution_20261028.json").read_text())["plan"]["original_G1_thresholds"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(out, indent=2))
    print(output, len(objects), "objects", len(rows), "shards", dict(splits), dict(by_quality), flush=True)


if __name__ == "__main__":
    main()
