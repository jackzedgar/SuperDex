"""G2 gradient criterion on Probe-40 (plan: corrected cosine median >= 0.5 overall, >= 0.3 at contact switches, read at
H = 16): stage 1's DexGradScope (stage012_20261103/s1_gradscope.py, unchanged math: reference base actions, antithetic
zeroth-order simulator reference, split-half correction) on the world models of the G2 SuperDex runs.

Usage: s4_gradscope.py convert SUPERDEX_CHECKPOINT OUT_PT        (world model of a SuperDex run in the stage-1 format)
       GS_WIDTH=4096 [GS_SHARD=k/n] s4_gradscope.py run MANIFEST OUT_JSON MODEL_PT [MODEL_PT ...]
       s4_gradscope.py merge OUT_JSON PART_JSON [...]
"""
import os
import sys
from pathlib import Path

R = Path(os.environ["SUPERDEX_ROOT"])
sys.path.insert(0, str(R / "stage012_20261103"))
mode = sys.argv[1]
if mode == "convert":
    import torch
    ck = torch.load(sys.argv[2], map_location="cpu", weights_only=False)
    args = ck["args"]
    torch.save(dict(model_configuration=dict(kind=args["wm"], hidden=[args["wm_width"]] * 3), seed=23 + args["seed"], model=ck["model"],
                    source=sys.argv[2], iteration=ck["iteration"]), sys.argv[3])
    print("converted", sys.argv[2], "->", sys.argv[3])
    sys.exit(0)
import s1_gradscope  # noqa: E402  (imports s1_patches)
from a1_world_model import A1WorldModel  # noqa: E402

width = int(os.environ.get("GS_WIDTH", "2048"))
s1_gradscope.A1WorldModel = lambda kind, geometry=None, seed=23: A1WorldModel(kind, geometry, seed, width=width)
if mode == "merge":
    s1_gradscope.merge(sys.argv[2], sys.argv[3:])
else:
    sys.argv = [sys.argv[0]] + sys.argv[2:]
    s1_gradscope.main()
