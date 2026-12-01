"""B6 GPU diagnosis: torch + Warp loaded first (as in the trainer), then (1) JAX grad through a batched Cholesky solve,
(2) one Probe-40 task's LaneSim forward + VJP at 25 rows (the B6 per-task batch), with timings and memory."""
import json, os, sys, time
import numpy as np
import torch
R = os.environ["SUPERDEX_ROOT"]
sys.path[:0] = [f"{R}/stage012_20261103", f"{R}/large_env_scripts_20261101", f"{R}/collection_v4_r2_runtime_20261101", f"{R}/stage4_20261119", f"{R}/scripts"]
import s1_patches  # noqa
import warp as wp
wp.init()
x = torch.randn(4096, 4096, device="cuda"); torch.cuda.synchronize()
print("torch reserved MB", torch.cuda.memory_reserved() // 2**20, "free MB", torch.cuda.mem_get_info()[0] // 2**20, flush=True)
import jax, jax.numpy as jnp
out = {"alloc": os.environ.get("XLA_PYTHON_CLIENT_ALLOCATOR", "default")}
try:
    def f(a):
        A = a @ jnp.swapaxes(a, -1, -2) + 8 * jnp.eye(8)
        c = jax.scipy.linalg.cho_factor(A)
        return jax.scipy.linalg.cho_solve(c, jnp.ones((a.shape[0], 8))).sum()
    g = jax.jit(jax.grad(f))(jax.random.normal(jax.random.PRNGKey(0), (32, 8, 8)))
    out["chol_grad"] = bool(jnp.isfinite(g).all())
except Exception as e:
    out["chol_grad"] = repr(e)[:250]
try:
    import mujoco
    import s4_b6_mjx as b6
    rows = {r["task"]: r for r in json.load(open(f"{R}/runs/a1_full_20261028/portable_models_s4/manifest.json"))["tasks"]}
    task = json.load(open(f"{R}/configs/a1_probe40_v1.json"))["tasks"][0]["task_id"]
    m0 = mujoco.MjModel.from_binary_path(f"{R}/" + rows[task]["compiled_file"])
    names = ["body_mass", "body_inertia", "body_ipos", "body_iquat", "geom_friction", "actuator_gainprm", "actuator_biasprm", "body_subtreemass", "body_invweight0", "dof_invweight0"]
    table = {k: torch.tensor(np.stack([getattr(m0, k)] * 4), dtype=torch.float32, device="cuda") for k in names}
    sim = b6.LaneSim(m0, table)
    r = np.load(f"{R}/data/a1_processed/tasks/{task}/reference.npz")
    B = 25
    qp = jnp.tile(jnp.asarray(r["qpos"][0], jnp.float32), (B, 1)); qv = jnp.tile(jnp.asarray(r["qvel"][0], jnp.float32), (B, 1))
    u = jnp.tile(jnp.asarray(np.clip(r["qpos"][0][:m0.nu], m0.actuator_ctrlrange[:, 0], m0.actuator_ctrlrange[:, 1]), jnp.float32), (B, 1))
    ci = jnp.zeros(B, jnp.int32)
    t = time.time(); (q1, v1), vjp = sim.fwd(ci, qp, qv, u); jax.block_until_ready(q1); out["fwd_compile_s"] = round(time.time() - t, 1)
    t = time.time(); gg = sim.bwd(vjp, jnp.ones_like(q1), jnp.ones_like(v1)); jax.block_until_ready(gg); out["bwd_compile_s"] = round(time.time() - t, 1)
    t = time.time()
    for _ in range(10):
        (q1, v1), vjp = sim.fwd(ci, qp, qv, u); gg = sim.bwd(vjp, jnp.ones_like(q1), jnp.ones_like(v1))
    jax.block_until_ready(gg); out["fwd_bwd_ms"] = round((time.time() - t) * 100, 1)
    out["finite"] = [bool(jnp.isfinite(z).all()) for z in gg]
    out["ctrl_grad_norm"] = float(jnp.linalg.norm(gg[2]))
    out["object_dz_mm"] = float((q1[:, -5] - qp[:, -5]).mean() * 1000)
except Exception as e:
    out["lanesim"] = repr(e)[:400]
out["free_MB_end"] = torch.cuda.mem_get_info()[0] // 2**20
print("DIAG", json.dumps(out), flush=True)
