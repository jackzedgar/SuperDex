"""B6 feasibility probe: MJX forward + VJP of 10 physics substeps on one task scene (CPU or GPU)."""
import sys, time, numpy as np, mujoco, jax, jax.numpy as jnp
from mujoco import mjx
T, B, hull = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
spec = mujoco.MjSpec.from_file(f"data/a1_processed/tasks/{T}/scene.xml")
if hull > 0:
    for me in spec.meshes:
        me.maxhullvert = hull
m = spec.compile()
d = mujoco.MjData(m); r = np.load(f"data/a1_processed/tasks/{T}/reference.npz")
d.qpos[:] = r["qpos"][0]; d.qvel[:] = r["qvel"][0]; mujoco.mj_forward(m, d)
print("ncon", d.ncon, "nmesh", m.nmesh, "hull", hull, "backend", jax.default_backend(), flush=True)
t = time.time(); mx = mjx.put_model(m); dx = mjx.put_data(m, d); print("put s", round(time.time() - t, 1), flush=True)

def step10(qpos, qvel, ctrl):
    x = dx.replace(qpos=qpos, qvel=qvel, ctrl=ctrl)
    x = jax.lax.fori_loop(0, 10, lambda i, x: mjx.step(mx, x), x)
    return x.qpos, x.qvel

qp = jnp.tile(dx.qpos, (B, 1)); qv = jnp.tile(dx.qvel, (B, 1)); u = jnp.tile(jnp.asarray(d.qpos[:m.nu]), (B, 1))
fwd = jax.jit(jax.vmap(step10))
t = time.time(); o = fwd(qp, qv, u); jax.block_until_ready(o); print("fwd compile+run s", round(time.time() - t, 1), flush=True)
t = time.time(); o = fwd(qp, qv, u); jax.block_until_ready(o); dt = time.time() - t
print("fwd run s", round(dt, 4), "physics steps/s", round(10 * B / dt), "max dq", float(jnp.abs(o[0] - qp).max()), flush=True)

def loss(qp, qv, u):
    a, b = jax.vmap(step10)(qp, qv, u)
    return a[:, -7:-4].sum() + 0.01 * b.sum()
g = jax.jit(jax.grad(loss, argnums=(0, 1, 2)))
t = time.time(); gg = g(qp, qv, u); jax.block_until_ready(gg); print("grad compile+run s", round(time.time() - t, 1), flush=True)
t = time.time(); gg = g(qp, qv, u); jax.block_until_ready(gg); dt = time.time() - t
print("grad run s", round(dt, 4), "finite", [bool(jnp.isfinite(x).all()) for x in gg], "ctrl grad norm", float(jnp.linalg.norm(gg[2])), flush=True)
