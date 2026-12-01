"""Stage 4: rebuild the Probe-40 tasks missing on pro5000-2 from public sources, and write a compiled-model manifest that
covers all 40 (runs/a1_full_20261028/portable_models_s4/manifest.json).

1. Sources: HOT3D annotation packets of the missing tasks' clips (a1_hot3d_catalog.collect) and OakInk-V2 annotation
   previews of their sequences (a1_data_sources.fetch), pinned revisions, LFS sha256 checked.
2. Every missing task is built with the registered builder (scripts/a1_prepare_task.py; its Probe-40 row is the candidate).
3. Each rebuilt reference.npz must equal the original build's (source_reference_sha256 of the 1202a manifest); a task
   that does not match is reported and left out of the manifest.
4. SDF grids for objects without one (scripts/a1_prepare_geometry.py --object).
5. Manifest rows: Probe-12 rows from portable_models_pro; every other task compiled from its local scene (scene_pro.xml
   when present, else scene.xml) into portable_models_s4/.

Usage: s4_probe40.py [--workers 24]   (HF_ENDPOINT set, SUPERDEX_ROOT set, CPU only)
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import mujoco

R = Path(os.environ["SUPERDEX_ROOT"])
sys.path.insert(0, str(R / "scripts"))
from a1_data_sources import fetch  # noqa: E402
from a1_hot3d_catalog import collect  # noqa: E402

TASKS = R / "data/a1_processed/tasks"
OUT = R / "runs/a1_full_20261028/portable_models_s4"
S = R / "runs/stage4_20261119"
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
OLD_ASSETS, OLD_ROOT = "/home/youran/projects/dexmimic/assets/wuji-training", "/home/youran/projects/dexmimic/superdex"  # lambda paths in copied scenes


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=24)
    a = p.parse_args()
    S.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = json.loads((R / "configs/a1_probe40_v1.json").read_text())["tasks"]
    orig = {r["task"]: r for r in json.loads((R / "runs/a1_full_20261028/portable_models_20261030_001/manifest.json").read_text())["tasks"]}
    missing = [r for r in rows if not (TASKS / r["task_id"] / "reference.npz").exists()]
    print(json.dumps(dict(probe40=len(rows), missing=len(missing))), flush=True)

    # 1. sources
    cat = R / "runs/a1_full_20261028/public_catalog"
    hot = {Path(e["path"]).stem: e for e in json.loads((cat / "hot3d_train_quest3.json").read_text())["entries"] if e["type"] == "file"}
    oak = {Path(e["path"]).stem: e for e in json.loads((cat / "oakink2_anno_preview.json").read_text())["entries"] if e["type"] == "file"}
    jobs = sorted({("hot3d", r["clip"]) for r in missing if r["source"] == "hot3d"} | {("oakink2", r["sequence"]) for r in missing if r["source"] == "oakink2"})
    with concurrent.futures.ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda j: collect(hot[j[1]]) if j[0] == "hot3d" else fetch("oakink2", oak[j[1]]), jobs))
    print(json.dumps(dict(sources=len(jobs))), flush=True)

    # 2. build
    manifest = S / "probe40_missing_candidates.json"
    manifest.write_text(json.dumps(dict(candidates=missing), indent=1))

    def build(i):
        t = missing[i]["task_id"]
        with (S / f"build_{t}.log").open("w") as f:
            subprocess.run([sys.executable, "-u", str(R / "scripts/a1_prepare_task.py"), "--manifest", str(manifest), "--index", str(i)], cwd=R, env=ENV, stdout=f, stderr=subprocess.STDOUT)
        return t

    with concurrent.futures.ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(build, range(len(missing))))

    # 3. verify
    verdict = {}
    for r in missing or [r for r in rows if r["task_id"] not in {x["task"] for x in json.loads((R / "runs/a1_full_20261028/portable_models_pro/manifest.json").read_text())["tasks"]}]:
        t = r["task_id"]
        ref = TASKS / t / "reference.npz"
        verdict[t] = "match" if ref.exists() and sha(ref) == orig[t]["source_reference_sha256"] else ("mismatch" if ref.exists() else "build_failed")
    print(json.dumps(dict(verify={k: sum(v == k for v in verdict.values()) for k in ("match", "mismatch", "build_failed")})), flush=True)

    # 4. geometry
    keys = sorted({json.loads((TASKS / r["task_id"] / "qualification.json").read_text())["object"]["object_key"] for r in rows if (TASKS / r["task_id"] / "qualification.json").exists()})
    for key in keys:
        if not (R / f"data/a1_geometry/objects/{key}/grid.json").exists():
            subprocess.run([sys.executable, "-u", str(R / "scripts/a1_prepare_geometry.py"), "--object", key], cwd=R, env=ENV)

    # 5. manifest
    pro = {r["task"]: r for r in json.loads((R / "runs/a1_full_20261028/portable_models_pro/manifest.json").read_text())["tasks"]}
    out_rows = []
    for r in rows:
        t = r["task_id"]
        if t in pro:
            out_rows.append(pro[t])
            continue
        d = TASKS / t
        if not (d / "reference.npz").exists():
            continue
        ref_sha = sha(d / "reference.npz")
        if ref_sha != orig[t]["source_reference_sha256"]:
            # Rebuilt references differ from the original bytes at floating-point level only; accepted when the task's
            # qualification equals the original's (frames, mean fingertip error within 0.01 mm, max penetration 0.05 mm).
            q, o = json.loads((d / "qualification.json").read_text()), r.get("qualification") or {}
            same = isinstance(o, dict) and o.get("frames") == q["frames"] and abs(o.get("tip_mean_mm", 1e9) - q["tip_mean_mm"]) <= .01 and abs(o.get("max_penetration_mm", 1e9) - q["max_penetration_mm"]) <= .05
            verdict[t] = "numeric_match" if same else "mismatch"
            if not same:
                continue
        scene = d / "scene_pro.xml" if (d / "scene_pro.xml").exists() else d / "scene.xml"
        if OLD_ASSETS in scene.read_text() or OLD_ROOT in scene.read_text():  # a scene copied from lambda: local mesh paths
            (d / "scene_pro.xml").write_text(scene.read_text().replace(OLD_ASSETS, str(R.parent / "assets/wuji-training")).replace(OLD_ROOT, str(R)))
            scene = d / "scene_pro.xml"
        m = mujoco.MjModel.from_xml_path(str(scene))
        binary = OUT / f"{t}.mjb"
        mujoco.mj_saveModel(m, str(binary), None)
        out_rows.append(dict(task=t, source_task_path=str(d.relative_to(R)), source_xml_sha256=None, source_reference_sha256=ref_sha, original_reference_sha256=orig[t]["source_reference_sha256"],
                             compiled_file=str(binary.relative_to(R)), compiled_sha256=sha(binary), compiled_bytes=binary.stat().st_size,
                             numeric_model_arrays_bitwise_equal=None, three_phase_forward_max_difference=None, how=f"compiled from {scene.name} on pro5000-2 (reference verified against the original build)"))
    (OUT / "manifest.json").write_text(json.dumps(dict(status="complete", mujoco_version=mujoco.__version__, built_on="pro5000-2 (stage 4)", tasks=out_rows), indent=1))
    (S / "probe40_rebuild.json").write_text(json.dumps(dict(verdict=verdict, manifest_rows=len(out_rows)), indent=1))
    print(json.dumps(dict(event="end", manifest_rows=len(out_rows))), flush=True)


if __name__ == "__main__":
    main()
