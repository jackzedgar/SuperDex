"""Run a registered Stage 0-4 script for E8 tasks: installs the E8 hand switch (s4_e8.install: TaskTensors loads the hand
named by the task's qualification.json) after the registered path setup and before the script's own imports, then runs the
script as __main__ with the remaining arguments.
Usage: s4_e8_run.py SCRIPT.py [ARGS...]   e.g. s4_e8_run.py stage012_20261103/s0_anchors.py OUT TASK...
"""
import os
import runpy
import sys
from pathlib import Path

R = Path(os.environ["SUPERDEX_ROOT"])
sys.path[:0] = [str(R / "stage012_20261103"), str(R / "large_env_scripts_20261101"), str(R / "collection_v4_r2_runtime_20261101"),
                str(R / "stage3_20261107"), str(R / "stage4_20261119")]
sys.path.insert(5, str(R / "scripts"))
import s1_patches  # noqa: E402,F401
import s4_e8  # noqa: E402

s4_e8.install()
script = sys.argv[1]
sys.argv = sys.argv[1:]
sys.path.insert(0, str((R / script).parent))
runpy.run_path(str(R / script), run_name="__main__")
