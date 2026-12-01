"""Shared stage-1/2 patches; import before any registered A1 module reads episode terminations or the SDF.

- `segment_end`: a reference-replay segment that reached its 2 s budget is a complete physical episode (the
  registered contract only knew policy episodes, which end by failure or at the reference end).
- Document SDF rule for W1 (large_env_scripts_20261101/a1_pdf_sdf.py), as in every PDF-aligned entry point.
Path order matches dexgradscope.py: batched env, then its runtime (a1_policy with time modes), then scripts/.
"""
import os
import sys
from pathlib import Path

R = Path(os.environ["SUPERDEX_ROOT"])
for p in [R / "scripts", R / "collection_v4_r2_runtime_20261101", R / "large_env_scripts_20261101", R / "stage012_20261103"]:
    if str(p) in sys.path:
        sys.path.remove(str(p))
    sys.path.insert(0, str(p))

import a1_episode_contract

a1_episode_contract.COMPLETE_TERMINATIONS.add("segment_end")

from a1_pdf_sdf import install

install()
