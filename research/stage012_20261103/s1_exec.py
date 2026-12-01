"""Run a registered scripts/ entry point under the stage-1 patches.

Usage: s1_exec.py SCRIPT [args...]
For train_a1_world_model.py, env WM_UPDATES replaces the registered 2000-update requirement (batch 40 x 512 =
10 x 2048 windows, k = 8, learning rate and its 80 percent cosine schedule unchanged), evaluates on the
development split at WM_EVAL_AT updates, and keeps only checkpoint_latest/final on disk.
"""
import os
import sys
from pathlib import Path

import s1_patches  # noqa: F401

R = Path(os.environ["SUPERDEX_ROOT"])
target = sys.argv[1]
sys.argv = sys.argv[1:]
path = R / "scripts" / target
source = path.read_text()
if target == "train_a1_world_model.py":
    updates = int(os.environ["WM_UPDATES"])
    marks = [int(x) for x in os.environ.get("WM_EVAL_AT", "500,1000,2000,4000,6000,8000").split(",")]
    for old, new in [
        ("(a.updates,a.microbatches,a.batch_size)==(2000,40,512)", f"(a.updates,a.microbatches,a.batch_size)==({updates},40,512)"),
        ("if update in [250,500,1000,1500,2000] or update==a.updates:\n   save(update);evaluate(update)", f"if update in {marks} or update==a.updates:\n   save(update,'checkpoint_latest.pt');evaluate(update)"),
        (" save(start_update);evaluate(start_update)", " evaluate(start_update)"),
    ]:
        assert old in source, old
        source = source.replace(old, new)
if target == "evaluate_a1_final.py":  # stage-1 fixed windows live beside the stage-1 models, not in the A1 run root
    old = "RUN/'fixed_windows_v1'"
    assert source.count(old) == 1
    source = source.replace(old, "RUN/'../stage012_20261103/s1_wm/fixed_windows_v1'")
if os.environ.get("SUPERDEX_NO_COMPILE") == "1":  # hosts without Python headers cannot build Triton kernels
    old = "model.forward=torch.compile(original,fullgraph=True,dynamic=False)"
    assert source.count(old) == 2
    source = source.replace(old, "model.forward=original")
exec(compile(source, str(path), "exec"), {"__name__": "__main__", "__file__": str(path)})
