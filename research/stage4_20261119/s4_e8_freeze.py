"""Stage 3's s3_freeze.py for E8 manifests: the frozen manifest binds the E8 hand's kinematics (hands_e8/HAND) instead of
Wuji's; everything else unchanged. Usage: s4_e8_freeze.py HAND SELECTION_JSON SET OUTPUT_JSON [--data-root DIR]"""
import os
import sys
from pathlib import Path

R = Path(os.environ["SUPERDEX_ROOT"])
hand = sys.argv.pop(1)
path = R / "stage3_20261107/s3_freeze.py"
src = path.read_text()
old = 'f"data/a1_processed/assets/hands/{side}/kinematics.npz"'
assert src.count(old) == 2, src.count(old)
src = src.replace(old, f'f"data/a1_processed/assets/hands_e8/{hand}/{{side}}/kinematics.npz"')
sys.argv[0] = str(path)
exec(compile(src, str(path), "exec"), {"__name__": "__main__", "__file__": str(path)})
