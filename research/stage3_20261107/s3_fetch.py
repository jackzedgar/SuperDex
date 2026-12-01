"""Stage 3 sources: the OakInk-V2 annotation previews not yet on any host (606 of 627 sequences, ~34 GB), from the pinned
revision, each file checked against its LFS sha256 by a1_data_sources.fetch. The 21 sequences and 4 archives lambda already
holds are copied from there, not downloaded again.

Usage: s3_fetch.py ENTRIES_JSON [--workers 8]
"""
import argparse
import concurrent.futures
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from a1_data_sources import fetch  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("entries")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    entries = json.loads(Path(a.entries).read_text())
    start, done, failed = time.monotonic(), 0, []
    with concurrent.futures.ThreadPoolExecutor(a.workers) as ex:
        futures = {ex.submit(fetch, "oakink2", e): e["path"] for e in entries}
        for f in concurrent.futures.as_completed(futures):
            try:
                f.result()
                done += 1
            except Exception as err:  # keep going; failures are listed at the end and refetched by a rerun
                failed.append((futures[f], repr(err)))
            print(json.dumps(dict(done=done, failed=len(failed), total=len(entries), seconds=round(time.monotonic() - start))), flush=True)
    print(json.dumps(dict(event="end", done=done, failed=failed, seconds=round(time.monotonic() - start))), flush=True)


if __name__ == "__main__":
    main()
