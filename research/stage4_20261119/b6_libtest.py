"""B6 library-compatibility check (one GPU, seconds): torch (conv / matmul / cholesky), Warp, and JAX (cholesky -> cuSolver,
matmul -> cuBLAS, one MJX step of a small model) in one process; prints which libraries were loaded from where."""
import os
import sys
order = sys.argv[1]
out = {}
def use_torch():
    import torch
    x = torch.randn(64, 3, 32, 32, device="cuda")
    out["torch_conv"] = float(torch.nn.functional.conv2d(x, torch.randn(8, 3, 3, 3, device="cuda")).abs().mean())
    a = torch.randn(64, 64, device="cuda"); a = a @ a.T + 64 * torch.eye(64, device="cuda")
    out["torch_chol"] = float(torch.linalg.cholesky(a).diag().mean())
    import warp as wp
    wp.init()
def use_jax():
    import jax, jax.numpy as jnp
    a = jax.random.normal(jax.random.PRNGKey(0), (64, 64)); a = a @ a.T + 64 * jnp.eye(64)
    out["jax_chol"] = float(jnp.linalg.cholesky(a).diagonal().mean())
    out["jax_devices"] = str(jax.devices())
    import mujoco
    from mujoco import mjx
    m = mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom type="plane" size="1 1 .1"/><body pos="0 0 .2"><freejoint/><geom type="box" size=".05 .05 .05"/></body></worldbody></mujoco>')
    mx, dx = mjx.put_model(m), mjx.put_data(m, mujoco.MjData(m))
    for _ in range(5):
        dx = jax.jit(mjx.step)(mx, dx)
    out["mjx_z"] = float(dx.qpos[2])
try:
    (use_torch() or use_jax()) if order == "torch_first" else (use_jax() or use_torch())
    out["ok"] = True
except Exception as e:
    out["ok"] = False
    out["error"] = repr(e)[:300]
maps = open("/proc/self/maps").read()
out["libs"] = sorted({l.split()[-1].split("site-packages/")[-1] for l in maps.splitlines() if any(k in l for k in ("libcusolver.so", "libcublas.so", "libcublasLt.so", "libcusparse.so", "libcudnn.so.9"))})
print(order, os.environ.get("B6_CFG"), out, flush=True)
