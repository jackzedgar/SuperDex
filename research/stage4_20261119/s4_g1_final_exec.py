"""Stage 4 G1 (2026-11-23): run the registered scripts/evaluate_a1_final.py under the stage-1 patches, as
stage012_20261103/s1_exec.py does, but with the fixed windows beside the G1 fits (runs/a1_full_20261028/s4_g1fix/
fixed_windows_v1, where the development windows of the same manifest g1_ppo.json live; s1_exec points at the stage-1 manifest's
directory, whose cached windows belong to a different manifest). Window choice is unchanged: it depends only on manifest,
split, horizon and the registered seed. Usage: s4_g1_final_exec.py --checkpoint C --manifest M --decision D --run NAME"""
import os
import sys
from pathlib import Path

R = Path(os.environ["SUPERDEX_ROOT"])
sys.path.insert(0, str(R / "stage012_20261103"))
import s1_patches  # noqa: E402,F401

path = R / "scripts" / "evaluate_a1_final.py"
source = path.read_text()
old = "RUN/'fixed_windows_v1'"
assert source.count(old) == 1
source = source.replace(old, "RUN/'s4_g1fix/fixed_windows_v1'")
sys.argv = [str(path)] + sys.argv[1:]
exec(compile(source, str(path), "exec"), {"__name__": "__main__", "__file__": str(path)})
