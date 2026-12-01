"""Compare s4_stream_check dumps: max / median absolute qpos and reward differences of each run against the first.
Usage: s4_stream_diff.py A.npz B.npz [C.npz ...]"""
import sys

import numpy as np

ref = np.load(sys.argv[1])
for f in sys.argv[2:]:
    z = np.load(f)
    dq, dr = np.abs(z["qpos"] - ref["qpos"]), np.abs(z["reward"] - ref["reward"])
    print(f, "qpos max %.3g median %.3g frac>1e-4 %.4f | reward max %.3g frac>1e-4 %.4f" % (np.nanmax(dq), np.nanmedian(dq), np.mean(dq > 1e-4), np.nanmax(dr), np.mean(dr > 1e-4)))
