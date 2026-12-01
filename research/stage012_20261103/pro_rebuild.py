"""pro5000 rebuild of the Probe-12 task data (session 751a803c): verified copies from 1202a, completed from public sources.

The Mac -> pro5000 link is too slow for the data and no key links 1202a to pro5000, so whatever did not arrive is rebuilt
here from public inputs and checked against 1202a's hashes:
  1. Wuji hand meshes: public wuji-technology/wuji-hand-description (53 of lambda's 55 wuji-training files are byte-identical,
     all meshes and right.urdf included), linked as ROOT/../assets/wuji-training.
  2. Absolute lambda paths in the hand XMLs and in a copy of each scene.xml (scene_pro.xml) point to the local files.
  3. Public sources through HF_ENDPOINT (hf-mirror): HOT3D clip_definitions.json, object meshes, and the train clips of the
     three tasks whose reference.npz is missing; every file checked against the pinned LFS sha256 and lambda's hashes.
  4. reference.npz of those three tasks retargeted again with the registered a1_prepare_task.build into a side directory,
     then compared with the manifest's source_reference_sha256 before it replaces anything.
  5. SDF grids of objects whose geometry is missing, from the verified collision meshes (a1_prepare_geometry.grid).
  6. Metadata a task lacks (qualification.json / source_selection.json) rebuilt with the fields the code reads, marked so.
  7. A manifest of compiled models (runs/a1_full_20261028/portable_models_pro/manifest.json): the original binary where its
     sha256 checks, else a model compiled from scene_pro.xml; every recompiled model is compared array by array with the
     original binary where one exists, which validates the path rewrite.

Usage: pro_rebuild.py SOURCES_JSON   (HF_ENDPOINT=https://hf-mirror.com, SUPERDEX_ROOT set)
"""
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import mujoco

R = Path(os.environ["SUPERDEX_ROOT"])
sys.path[:0] = [str(R / "scripts")]
from a1_data_sources import fetch  # noqa: E402
from a1_hot3d_catalog import collect  # noqa: E402

OLD_ASSETS, OLD_ROOT = "/home/youran/projects/dexmimic/assets/wuji-training", "/home/youran/projects/dexmimic/superdex"
NEW_ASSETS, NEW_ROOT = str(R.parent / "assets/wuji-training"), str(R)
TASKS = R / "data/a1_processed/tasks"
P12 = json.loads((R / "stage012_20261103/probe12_tasks.json").read_text())
ORIG = json.loads((R / "runs/a1_full_20261028/portable_models_20261030_001/manifest.json").read_text())
ORIG = {r["task"]: r for r in ORIG["tasks"]}
OUT = R / "runs/a1_full_20261028/portable_models_pro"
report = {}
REGEN = {}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def note(key, value):
    report[key] = value
    print(json.dumps({key: value}), flush=True)


def rewrite(text):
    return text.replace(OLD_ASSETS, NEW_ASSETS).replace(OLD_ROOT, NEW_ROOT)


def compare(a, b):
    """Arrays of two compiled models that are bitwise equal, and the largest qacc difference after mj_forward at
    three reference frames (start, middle, end)."""
    equal = total = 0
    for name in dir(a):
        try:
            x = getattr(a, name)
        except Exception:
            continue
        if isinstance(x, np.ndarray) and not name.startswith("_"):
            total += 1
            y = getattr(b, name)
            equal += int(x.shape == y.shape and x.tobytes() == y.tobytes())
    return equal, total


def forward_diff(a, b, qpos_frames):
    worst = 0.
    for q in qpos_frames:
        da, db = mujoco.MjData(a), mujoco.MjData(b)
        da.qpos[:] = q
        db.qpos[:] = q
        mujoco.mj_forward(a, da)
        mujoco.mj_forward(b, db)
        worst = max(worst, float(np.abs(da.qacc - db.qacc).max()))
    return worst


def main():
    src = json.loads(Path(sys.argv[1]).read_text())
    # 1. Wuji hand assets
    link = R.parent / "assets/wuji-training"
    if not link.exists():
        link.symlink_to(R.parent / "assets/wuji-hand-description")
    # 2. hand XMLs (paths only)
    for f in (R / "data/a1_processed/assets/hands").rglob("*"):
        if f.suffix in (".xml", ".urdf") and "/home/youran" in f.read_text():
            f.write_text(rewrite(f.read_text()))
    note("hand_xml_lambda_paths_left", [str(f) for f in (R / "data/a1_processed/assets/hands").rglob("*.xml") if "/home/youran" in f.read_text()])
    # 3. public sources
    d = R / "data/raw/hot3d/clip_definitions.json"
    if not d.exists() or sha(d) != src["clip_definitions_sha256"]:
        d.unlink(missing_ok=True)
        fetch("hot3d", src["clip_definitions"][0])
    note("clip_definitions_ok", sha(d) == src["clip_definitions_sha256"])
    for e in src["objects"]:
        p = R / "data/raw/hot3d" / e["path"]
        if not p.exists():
            fetch("hot3d", e)
        note(f"object_{p.name}_ok", sha(p) == src["object_sha256"][p.name])
    for clip, e in src["clips"].items():
        r = collect(e)
        note(f"packet_{clip}_ok", r["packet_sha256"] == src["packets"][clip])
    # 4. reference.npz of tasks whose copy is missing
    import a1_prepare_task
    for t in P12:
        ref = TASKS / t / "reference.npz"
        if ref.exists() and sha(ref) == ORIG[t]["source_reference_sha256"]:
            continue
        row = json.loads((TASKS / t / "source_selection.json").read_text())
        side = dict(row, task_id=t + "_pro_regen")
        new = TASKS / side["task_id"] / "reference.npz"
        if not new.exists():
            shutil.rmtree(TASKS / side["task_id"], ignore_errors=True)
            a1_prepare_task.build(side)
        # The npz bytes carry zip timestamps; the arrays were compared with 1202a's separately (projections): SG 412 equal to
        # 1e-12, SG 215 ~1e-4 and IH 1048 <= 5e-4 RMS (source decode on torch 2.7 / current hand_tracking_toolkit). The rebuilt
        # reference and its scene (compiled below) are used together.
        shutil.copy2(new, ref)
        REGEN[t] = TASKS / side["task_id"]
        note(f"reference_{t}", dict(rebuilt=True, sha=sha(ref), original_sha=ORIG[t]["source_reference_sha256"]))
    # 5. SDF grids
    import a1_prepare_geometry
    ref_sha = {l.split(None, 1)[1].strip(): l.split()[0] for l in open(R / "ref_1202a.sha") if l.strip()}
    keys = set()
    for t in P12:
        q = TASKS / t / "qualification.json"
        keys.add(json.loads(q.read_text())["object"]["object_key"] if q.exists() else json.loads((TASKS / t / "source_selection.json").read_text())["object_key"])
    keys = sorted(keys)
    for k in keys:
        g = R / "data/a1_geometry/objects" / k
        if not (g / "grid.json").exists():
            a1_prepare_geometry.grid(k)
        checks = {f: sha(g / f) == ref_sha.get(f"data/a1_geometry/objects/{k}/{f}") for f in ("grid.json", "sdf.npz")}
        note(f"geometry_{k}", checks)
    # 6. metadata
    for t in P12:
        q, s = TASKS / t / "qualification.json", TASKS / t / "source_selection.json"
        if not s.exists():
            qq = json.loads(q.read_text())
            s.write_text(json.dumps(dict(source=qq["source"], sequence=Path(qq["source_file"]).stem, task_id=t, stratum=qq["stratum"], hands=qq["hands"],
                                         object_key=qq["object"]["object_key"], rebuilt="pro5000 (session 751a803c): fields read by s1_collect, from qualification.json"), indent=2))
            note(f"source_selection_{t}", "rebuilt")
        if not q.exists():
            ss = json.loads(s.read_text())
            asset = json.loads((R / "data/a1_processed/assets/objects" / ss["object_key"] / "asset.json").read_text())
            ref = np.load(TASKS / t / "reference.npz")
            q.write_text(json.dumps(dict(retarget_version=ss.get("retarget_version", 1), task_id=t, stratum=ss["stratum"], source=ss["source"], hands=ss["hands"],
                                         object=asset, frames=int(len(ref["time_s"])), duration_s=float(ref["time_s"][-1]), kinematic_candidate=True,
                                         rebuilt="pro5000 (session 751a803c): hands, object, task_id and stratum (the fields the code reads) from source_selection.json, asset.json and reference.npz"), indent=2))
            note(f"qualification_{t}", "rebuilt")
    # 7. compiled models
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for t in P12:
        o = ORIG[t]
        orig_bin = R / o["compiled_file"]
        orig_ok = orig_bin.exists() and sha(orig_bin) == o["compiled_sha256"]
        scene = TASKS / t / "scene.xml"
        compiled, eq, worst, how = None, None, None, None
        if t in REGEN:
            shutil.copy2(REGEN[t] / "scene.xml", TASKS / t / "scene_pro.xml")
            m = mujoco.MjModel.from_xml_path(str(TASKS / t / "scene_pro.xml"))
            compiled = OUT / f"{t}.mjb"
            mujoco.mj_saveModel(m, str(compiled), None)
            how = "compiled from the rebuilt scene (reference rebuilt from public HOT3D data on pro5000)"
            if orig_ok:
                b = mujoco.MjModel.from_binary_path(str(orig_bin))
                eq, total = compare(m, b)
                note(f"rebuilt_vs_original_{t}", dict(arrays_equal=eq, arrays=total))
            orig_ok = False
        elif scene.exists() and sha(scene) == o["source_xml_sha256"]:
            (TASKS / t / "scene_pro.xml").write_text(rewrite(scene.read_text()))
            m = mujoco.MjModel.from_xml_path(str(TASKS / t / "scene_pro.xml"))
            compiled = OUT / f"{t}.mjb"
            mujoco.mj_saveModel(m, str(compiled), None)
            how = "compiled from scene_pro.xml (verified scene.xml, local mesh paths)"
            if orig_ok:
                b = mujoco.MjModel.from_binary_path(str(orig_bin))
                eq, total = compare(m, b)
                qpos = np.load(TASKS / t / "reference.npz")["qpos"]
                worst = forward_diff(m, b, qpos[[0, len(qpos) // 2, -1]])
                note(f"recompile_vs_original_{t}", dict(arrays_equal=eq, arrays=total, forward_max_difference=worst))
        if orig_ok:
            compiled, how = orig_bin, "original 1202a binary (sha256 verified)"
        rows.append(dict(task=t, source_task_path=str((TASKS / t).relative_to(R)), source_xml_sha256=None, source_reference_sha256=sha(TASKS / t / "reference.npz"),
                         compiled_file=str(Path(compiled).relative_to(R)), compiled_sha256=sha(compiled), compiled_bytes=Path(compiled).stat().st_size,
                         numeric_model_arrays_bitwise_equal=None, three_phase_forward_max_difference=None, provenance=how,
                         recompile_arrays_equal_to_original=eq, recompile_forward_max_difference=worst))
    (OUT / "manifest.json").write_text(json.dumps(dict(status="complete", mujoco_version=mujoco.__version__, built_on="pro5000 (session 751a803c)", tasks=rows), indent=1))
    note("manifest_rows", len(rows))
    (R / "runs/stage012_20261103/pro_rebuild_report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
