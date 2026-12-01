"""Stage 2 equal-budget control: PPO-Sim (B1, uniform reference-state initialization) on Probe-12, one GPU.

Runs the registered large_env_scripts_20261101/train_large_ppo.py unchanged except: the task list is Probe-12
instead of Probe-40, world size 1, and output under runs/stage012_20261103/s2/. Same environment, perception
channel, observation, reward, network and evaluation protocol as the SuperDex runs.

Usage: s2_ppo.py --run NAME --seed S --worlds-per-task 341 --updates U [--max-updates U] [--eval-every E]
"""
import os
import sys
from pathlib import Path

import s1_patches  # noqa: F401

R = Path(os.environ["SUPERDEX_ROOT"])
path = R / "large_env_scripts_20261101/train_large_ppo.py"
source = path.read_text()
for old, new in [
    ('manifest = json.loads((R / "configs/a1_probe40_v1.json").read_text())\n    rows = sorted(manifest["tasks"], key=lambda r: (r["stratum"], r["task_id"]))',
     'manifest = json.loads((R / "configs/a1_probe40_v1.json").read_text())\n    probe12 = set(json.loads((R / "stage012_20261103/probe12.json").read_text())["tasks"])\n    rows = sorted([r for r in manifest["tasks"] if r["task_id"] in probe12], key=lambda r: (r["stratum"], r["task_id"]))'),
    ('out = R / "runs/large_env_20261101" / a.run', 'out = R / "runs/stage012_20261103/s2" / a.run'),
]:
    assert old in source, old
    source = source.replace(old, new)
sys.argv = [str(path), "--rank", "0", "--world", "1"] + sys.argv[1:]
exec(compile(source, str(path), "exec"), {"__name__": "__main__", "__file__": str(path)})
