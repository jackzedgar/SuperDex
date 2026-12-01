"""Stage 4 G1 (full) data: the registered PPO-Sim checkpoint collector (large_env_scripts_20261101/collect_large.py: Probe-40,
uniform reference resets, policy noise 0.1, registered EpisodeWriter format) run unchanged with stage 1's path patches,
so the Stage 4 compiled-model manifest and SDF patches apply as in s4_ppo.py.

Usage: s4_collect_g1.py --checkpoint POLICY.pt --quality sr20 --rank R --world W [--worlds-per-task 120 --controls 100000
       --data-root data/stage4/g1_ppo]
"""
import os
import sys
from pathlib import Path

R = Path(os.environ["SUPERDEX_ROOT"])
sys.path.insert(0, str(R / "stage012_20261103"))
import s1_patches  # noqa: E402,F401  (registered paths, segment_end, document SDF)

path = R / "large_env_scripts_20261101/collect_large.py"
sys.argv = [str(path)] + sys.argv[1:]
exec(compile(path.read_text(), str(path), "exec"), {"__name__": "__main__", "__file__": str(path)})
