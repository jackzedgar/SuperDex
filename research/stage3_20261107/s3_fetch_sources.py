"""Stage 3 sources for the frozen candidate pool: the OakInk-V2 annotation previews of its sequences and the HOT3D
annotation packets of its clips, from the pinned revisions through HF_ENDPOINT, each file checked against its LFS sha256
(a1_data_sources.fetch, a1_hot3d_catalog.collect). Reruns skip what is already verified.

Usage: s3_fetch_sources.py CANDIDATES_JSON [--workers 8]
"""
import argparse
import concurrent.futures
import json
import os
import sys
import time
from pathlib import Path

R = Path(os.environ["SUPERDEX_ROOT"])
sys.path.insert(0, str(R / "scripts"))
from a1_data_sources import fetch  # noqa: E402
from a1_hot3d_catalog import collect  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("candidates")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    sources = json.loads(Path(a.candidates).read_text())["sources"]
    catalog = R / "runs/a1_full_20261028/public_catalog"
    oak = {Path(e["path"]).stem: e for e in json.loads((catalog / "oakink2_anno_preview.json").read_text())["entries"] if e["type"] == "file"}
    hot = {Path(e["path"]).stem: e for e in json.loads((catalog / "hot3d_train_quest3.json").read_text())["entries"] if e["type"] == "file"}
    jobs = [("oakink2", oak[s]) for s in sources["oakink2_sequences"]] + [("hot3d", hot[c]) for c in sources["hot3d_clips"]]
    start, done, failed = time.monotonic(), 0, []
    with concurrent.futures.ThreadPoolExecutor(a.workers) as ex:
        futures = {ex.submit(fetch, "oakink2", e) if s == "oakink2" else ex.submit(collect, e): e["path"] for s, e in jobs}
        for f in concurrent.futures.as_completed(futures):
            try:
                f.result()
                done += 1
            except Exception as err:  # keep going; a rerun refetches the failures
                failed.append((futures[f], repr(err)))
            print(json.dumps(dict(done=done, failed=len(failed), total=len(jobs), seconds=round(time.monotonic() - start))), flush=True)
    print(json.dumps(dict(event="end", done=done, failed=failed, seconds=round(time.monotonic() - start))), flush=True)


if __name__ == "__main__":
    main()
