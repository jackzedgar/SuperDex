"""Phase28 deferred GPU entry: establish process guards before CPU qualification.

Only the frozen phase28 runner is allowed. It applies the reviewed CUDA memory
fraction immediately after its CPU loading gate and before any CUDA policy/world.
"""
import ctypes
import os
from pathlib import Path
import runpy
import signal
import sys

ROOT = Path(__file__).resolve().parents[1]
assert len(sys.argv) >= 2 and os.environ.get('A1_REMOTE_GRANT_SHA256')
assert ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) == 0
assert os.getppid() == int(os.environ['A1_REMOTE_PARENT_PID'])
signal.signal(signal.SIGALRM, signal.SIG_DFL)
signal.setitimer(signal.ITIMER_REAL, float(os.environ['A1_REMOTE_CHILD_WALL_SECONDS']))
assert 1024 <= int(os.environ['A1_REMOTE_MAX_GPU_MIB']) <= 8192
path = (ROOT / sys.argv[1]).resolve()
assert path == ROOT / 'phase28_scripts_20261101/run_phase28_collection_pilot.py' and path.is_file()
sys.argv = sys.argv[1:]
runpy.run_path(str(path), run_name='__main__')
