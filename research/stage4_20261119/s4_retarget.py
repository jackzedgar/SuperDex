"""Stage 4: Stage 3's retargeting driver (stage3_20261107/s3_retarget.py: the registered builder scripts/a1_prepare_task.py,
velocity-constrained v2, then the registered SDF builder for every object with a kinematically qualified task) on the Stage 4
candidate pool, with its logs and summary under runs/stage4_20261119/.

Usage: s4_retarget.py CANDIDATES_JSON [--workers 200]
"""
import os
import sys
from pathlib import Path

R = Path(os.environ["SUPERDEX_ROOT"])
path = R / "stage3_20261107/s3_retarget.py"
source = path.read_text()
for old, new in (('LOGS = R / "runs/stage3_20261107/retarget_logs"', 'LOGS = R / "runs/stage4_20261119/retarget_logs"'),
                 ('(R / "runs/stage3_20261107/retarget_summary.json")', '(R / "runs/stage4_20261119/retarget_summary.json")')):
    assert source.count(old) == 1, old
    source = source.replace(old, new)
sys.argv = [str(path)] + sys.argv[1:]
exec(compile(source, str(path), "exec"), {"__name__": "__main__", "__file__": str(path)})
