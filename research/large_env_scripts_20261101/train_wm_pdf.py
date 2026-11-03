"""Entry point: registered W0/W1 trainer with the document SDF rule installed. Same arguments.

Optional: WM_FORMAL_UPDATES overrides the registered 2000-update requirement, which is not a PDF number.
Batch (40 x 512 = 10 x 2048), horizon, learning rate and its 80 percent cosine schedule are unchanged.
"""
import os
import sys
from pathlib import Path

R = Path(os.environ["SUPERDEX_ROOT"])
sys.path[:0] = [str(R / "scripts"), str(R / "large_env_scripts_20261101")]

from a1_pdf_sdf import install

install()
if os.environ.get("WM_SWITCH_WEIGHT") == "2":
    # Document fallback: windows containing a contact switch are sampled with weight x2.
    import numpy as np
    import a1_window_pool

    def _is_switch(pool, identity):
        sid, eid, t = identity
        shard = pool.shards[sid]
        offset = shard.episodes[eid]["offsets"]["contact"] + t
        hand = np.asarray(shard.arrays["contact"][offset:offset + pool.horizon + 1, :2]).sum(-1) > 0
        return bool((hand[1:] != hand[:-1]).any())

    def sample_ids(self, n, rng, seen=None):
        result = []
        while len(result) < n:
            key = self.keys[int(rng.integers(len(self.keys)))]
            cdf = self.cdf[key]
            i = int(rng.integers(cdf[-1]))
            j = int(np.searchsorted(cdf, i, side="right"))
            sid, eid, _ = self.groups[key][j]
            identity = (sid, eid, i - (int(cdf[j - 1]) if j else 0))
            if not _is_switch(self, identity) and rng.random() >= .5:
                continue
            if seen is not None:
                if identity in seen:
                    continue
                seen.add(identity)
            result.append(identity)
        return np.asarray(result, dtype=np.int64)

    a1_window_pool.WindowPool.sample_ids = sample_ids
target = sys.argv[1]
sys.argv = sys.argv[1:]
path = R / "scripts" / target
source = path.read_text()
updates = os.environ.get("WM_FORMAL_UPDATES")
if updates:
    old = "(a.updates,a.microbatches,a.batch_size)==(2000,40,512)"
    assert old in source
    micro = int(os.environ.get("WM_MICROBATCHES", "40"))
    source = source.replace(old, f"(a.updates,a.microbatches,a.batch_size)==({int(updates)},{micro},512)")
    old = "if update in [250,500,1000,1500,2000] or update==a.updates:"
    assert old in source
    source = source.replace(old, "if update in [250,500,1000,1500,2000,3000,4000,6000,8000,10000,15000,20000,25000,30000,35000,40000] or update==a.updates:")
exec(compile(source, str(path), "exec"), {"__name__": "__main__", "__file__": str(path)})
