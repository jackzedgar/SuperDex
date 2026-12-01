"""Physics-only throughput vs nworld for one real Probe-40 task. No training, no policy.

Usage: bench_nworld.py TASK_DIR OUT_JSON [nworld ...]
Each nworld runs in a fresh process (driven by the shell) because Warp memory is not reliably freed.
"""
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.environ["SUPERDEX_ROOT"], "scripts"))

import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp

from a1_portable_model import load_task_model


def gpu_mem_mib():
    idx = os.environ.get("SUPERDEX_GPU_INDEX", "0")
    out = subprocess.check_output(
        ["nvidia-smi", "-i", idx, "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
    )
    return int(out.strip())


def main():
    task_dir, out_path, nworld = sys.argv[1], sys.argv[2], int(sys.argv[3])
    nconmax = int(sys.argv[4]) if len(sys.argv) > 4 else 128
    njmax = int(sys.argv[5]) if len(sys.argv) > 5 else 512
    wp.init()
    wp.set_device("cuda:0")
    m = load_task_model(task_dir)
    raw = dict(np.load(os.path.join(task_dir, "reference.npz")))
    # Start mid-trajectory so hand-object contacts are actually active.
    frame = len(raw["qpos"]) // 2
    d = mujoco.MjData(m)
    d.qpos[:] = raw["qpos"][frame]
    d.qvel[:] = raw["qvel"][frame]
    d.ctrl[:] = raw["qpos"][frame][: m.nu]
    mujoco.mj_forward(m, d)
    base = gpu_mem_mib()
    wm = mjw.put_model(m)
    wm.opt.graph_conditional = False
    wd = mjw.put_data(m, d, nworld=nworld, nconmax=nconmax, njmax=njmax)
    start = time.monotonic()
    mjw.step(wm, wd)
    wp.synchronize()
    compile_s = time.monotonic() - start

    # Capture 10 substeps + endpoint forward, the registered per-control physics.
    with wp.ScopedCapture() as cap:
        for _ in range(10):
            mjw.step(wm, wd)
        mjw.forward(wm, wd)

    controls = 0
    start = time.monotonic()
    while time.monotonic() - start < 30:
        wp.capture_launch(cap.graph)
        controls += 1
        if controls % 5 == 0:
            wp.synchronize()
    wp.synchronize()
    wall = time.monotonic() - start

    nacon = wp.to_torch(wd.nacon).item() if hasattr(wd, "nacon") else None
    nefc = wp.to_torch(wd.nefc) if hasattr(wd, "nefc") else None
    qpos = wp.to_torch(wd.qpos)
    result = dict(
        nworld=nworld,
        nconmax=nconmax,
        njmax=njmax,
        nv=int(m.nv),
        ngeom=int(m.ngeom),
        compile_seconds=round(compile_s, 2),
        batched_controls=controls,
        wall_seconds=round(wall, 2),
        env_controls_per_second=round(controls * nworld / wall, 1),
        gpu_mem_base_mib=base,
        gpu_mem_used_mib=gpu_mem_mib(),
        nacon_total=nacon,
        nacon_per_world=None if nacon is None else round(nacon / nworld, 1),
        nefc_max=None if nefc is None else int(nefc.max().item()),
        finite_fraction=float(qpos.isfinite().all(-1).float().mean().item()),
        overflow_warning_note="check stderr for nconmax/njmax overflow",
    )
    print(json.dumps(result), flush=True)
    with open(out_path, "a") as f:
        f.write(json.dumps(result) + "\n")


main()
