"""B6 (SHAC through MJX) feasibility smoke on one GPU, in the trainer's process layout: torch + Warp from the registered
venv, JAX + MJX from .venv-mjx (its site-packages first on PYTHONPATH, so its CUDA 12.9 libraries are the ones loaded).
Checks: torch (cuDNN conv, matmul) and Warp still work next to JAX; dlpack round trip torch <-> JAX without copies;
per Probe-40 task (the s4 portable .mjb, i.e. the registered simulator's compiled model): MJX forward of 10 physics
substeps (one control) and its VJP w.r.t. qpos / qvel / ctrl at batch B from the reference's first frame, compile and
run time, finiteness, contacts. Writes runs/stage4_20261119/b6/probe.json.
Usage: python b6_gpu_probe.py [NTASKS] [B]
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

R = Path(os.environ["SUPERDEX_ROOT"])
out = dict(torch=torch.__version__)
x = torch.randn(64, 3, 32, 32, device="cuda")
out["torch_conv"] = float(torch.nn.functional.conv2d(x, torch.randn(8, 3, 3, 3, device="cuda")).abs().mean())
out["torch_cudnn"] = torch.backends.cudnn.version()
import warp as wp  # noqa: E402
wp.init()
out["warp"] = wp.__version__
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import mujoco  # noqa: E402
from mujoco import mjx  # noqa: E402

out["jax"] = jax.__version__
out["jax_devices"] = [str(d) for d in jax.devices()]
t = torch.arange(12., device="cuda").reshape(3, 4)
j = jax.dlpack.from_dlpack(t)
back = torch.from_dlpack(j * 2)
out["dlpack_ok"] = bool(torch.equal(back, t * 2)) and back.device == t.device

ntask, B = int(sys.argv[1]) if len(sys.argv) > 1 else 4, int(sys.argv[2]) if len(sys.argv) > 2 else 32
man = json.loads((R / "runs/a1_full_20261028/portable_models_s4/manifest.json").read_text())["tasks"]
tasks = json.loads((R / "configs/a1_probe40_v1.json").read_text())["tasks"]
rows = {r["task"]: r for r in man}
res = []
for task in [x["task_id"] for x in tasks][:ntask]:
    m = mujoco.MjModel.from_binary_path(str(R / rows[task]["compiled_file"]))
    d = mujoco.MjData(m)
    ref = np.load(R / "data/a1_processed/tasks" / task / "reference.npz")
    d.qpos[:], d.qvel[:] = ref["qpos"][0], ref["qvel"][0]
    mujoco.mj_forward(m, d)
    row = dict(task=task, nq=m.nq, nu=m.nu, ngeom=m.ngeom, nmesh=m.nmesh, ncon_ref0=int(d.ncon),
               hull_vert=int(m.mesh_graph[m.mesh_graphadr[m.mesh_graphadr >= 0]].sum()) if m.nmesh else 0)
    t0 = time.time()
    mx = mjx.put_model(m)
    dx = mjx.put_data(m, d)
    row["put_s"] = round(time.time() - t0, 2)

    def step10(mx, dx, qpos, qvel, ctrl):  # model and data as arguments, not closure constants (compile time)
        y = dx.replace(qpos=qpos, qvel=qvel, ctrl=ctrl)
        y = jax.lax.fori_loop(0, 10, lambda i, y: mjx.step(mx, y), y)
        return y.qpos, y.qvel

    qp, qv = jnp.tile(dx.qpos, (B, 1)), jnp.tile(dx.qvel, (B, 1))
    u = jnp.tile(jnp.asarray(np.clip(d.qpos[:m.nu], m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1]), jnp.float32), (B, 1))
    fwd_ = jax.jit(jax.vmap(step10, in_axes=(None, None, 0, 0, 0)))
    fwd = lambda a, b, c: fwd_(mx, dx, a, b, c)
    t0 = time.time()
    o = jax.block_until_ready(fwd(qp, qv, u))
    row["fwd_compile_s"] = round(time.time() - t0, 1)
    t0 = time.time()
    for _ in range(5):
        o = jax.block_until_ready(fwd(qp, qv, u))
    row["fwd_ms"] = round((time.time() - t0) / 5 * 1000, 2)
    row["fwd_finite"] = bool(jnp.isfinite(o[0]).all() & jnp.isfinite(o[1]).all())

    def loss(mx, dx, qp, qv, u):
        a, b = jax.vmap(step10, in_axes=(None, None, 0, 0, 0))(mx, dx, qp, qv, u)
        return a[:, -7:-4].sum() + 1e-2 * b.sum()

    g_ = jax.jit(jax.grad(loss, argnums=(2, 3, 4)))
    g = lambda a, b, c: g_(mx, dx, a, b, c)
    t0 = time.time()
    gg = jax.block_until_ready(g(qp, qv, u))
    row["grad_compile_s"] = round(time.time() - t0, 1)
    t0 = time.time()
    for _ in range(5):
        gg = jax.block_until_ready(g(qp, qv, u))
    row["grad_ms"] = round((time.time() - t0) / 5 * 1000, 2)
    row["grad_finite"] = [bool(jnp.isfinite(z).all()) for z in gg]
    row["ctrl_grad_norm"] = float(jnp.linalg.norm(gg[2]))
    row["controls_per_s_fwd_bwd"] = round(B / ((row["fwd_ms"] + row["grad_ms"]) / 1000), 1)
    res.append(row)
    print(json.dumps(row), flush=True)
out["tasks"] = res
out["peak_torch_mib"] = torch.cuda.max_memory_allocated() // 2**20
o = R / "runs/stage4_20261119/b6"
o.mkdir(parents=True, exist_ok=True)
(o / "probe.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: v for k, v in out.items() if k != "tasks"}), flush=True)
