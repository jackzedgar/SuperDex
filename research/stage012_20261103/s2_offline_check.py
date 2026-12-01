"""Check s2_offline.OfflinePool windows against WindowPool.batch (EpisodeShard.window) on random windows (CPU)."""
import json
import os
import sys
from pathlib import Path

import s1_patches  # noqa: F401
import numpy as np
import torch

from s2_offline import OfflinePool

manifest = sys.argv[1]
tasks = json.loads((Path(os.environ["SUPERDEX_ROOT"]) / "stage012_20261103/probe12.json").read_text())["tasks"]
off = OfflinePool(manifest, set(tasks), {t: i for i, t in enumerate(tasks)}, device="cpu")
print("windows", off.n_windows, "episodes", off.n_episodes, "objects", off.n_objects, flush=True)
idx = off.sample(512, torch.Generator().manual_seed(0))
mine = off.batch(idx)
ref = off.pool.batch(off.identity[idx.numpy()])
for k in ("start", "commands", "target", "mask", "context"):
    print(k, tuple(mine[k].shape), "max abs diff", float((mine[k] - ref[k].to(mine[k].dtype)).abs().max()))
