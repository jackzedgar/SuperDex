"""Stage 4 data sources for the full trajectory set: every HOT3D train_quest3 clip packet (annotations only, streamed from
the pinned revision, LFS sha256 checked: a1_hot3d_catalog.collect) and every OakInk-V2 annotation preview of the pinned
program set (a1_data_sources.fetch). Reruns skip what is already verified; failures are listed and retried on rerun.

Usage: s4_fetch_all.py [--workers 12]
(2026-11-19 18:00: collect() returns an error record on HTTP failure; it is now counted as a failure and retried.)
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
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    catalog = R / "runs/a1_full_20261028/public_catalog"
    programs = {f.stem for f in (R / "data/a1_sources/oakink2/program/program_info").glob("*.json")}
    oak = [e for e in json.loads((catalog / "oakink2_anno_preview.json").read_text())["entries"] if e["type"] == "file" and Path(e["path"]).stem in programs]
    hot = [e for e in json.loads((catalog / "hot3d_train_quest3.json").read_text())["entries"] if e["type"] == "file" and e["path"].endswith(".tar")]
    jobs = [("oakink2", e) for e in oak] + [("hot3d", e) for e in hot]
    print(json.dumps(dict(event="plan", oakink2=len(oak), hot3d=len(hot), programs=len(programs))), flush=True)
    start, done, failed = time.monotonic(), 0, []
    with concurrent.futures.ThreadPoolExecutor(a.workers) as ex:
        futures = {ex.submit(fetch, "oakink2", e) if s == "oakink2" else ex.submit(collect, e): e["path"] for s, e in jobs}
        for f in concurrent.futures.as_completed(futures):
            try:
                r = f.result()
                if isinstance(r, dict) and r.get("error"):  # a1_hot3d_catalog.collect returns its last error instead of raising
                    raise RuntimeError(r["error"])
                done += 1
            except Exception as err:  # keep going; a rerun refetches the failures
                failed.append((futures[f], repr(err)[:300]))
                if "429" in repr(err):
                    time.sleep(30)  # hf-mirror rate limit: back off before the next request of this worker
            if (done + len(failed)) % 25 == 0:
                print(json.dumps(dict(done=done, failed=len(failed), total=len(jobs), seconds=round(time.monotonic() - start))), flush=True)
    print(json.dumps(dict(event="end", done=done, failed=failed, seconds=round(time.monotonic() - start))), flush=True)


if __name__ == "__main__":
    main()
