"""B6 cuSolver bisection: which step of the trainer's import sequence breaks JAX's cuSolver handle creation.
STEPS (comma list) in order: torch, bigmm, torchchol, warp, paths, patches, jax  -> prints the JAX Cholesky-grad outcome."""
import os, sys
R = os.environ["SUPERDEX_ROOT"]
steps = sys.argv[1].split(",")
for s in steps:
    if s == "torch":
        import torch
        torch.zeros(1, device="cuda")
    elif s == "bigmm":
        x = torch.randn(4096, 4096, device="cuda"); (x @ x).sum().item()
    elif s == "torchchol":
        a = torch.randn(64, 64, device="cuda"); torch.linalg.cholesky(a @ a.T + 64 * torch.eye(64, device="cuda"))
    elif s == "warp":
        import warp as wp
        wp.init()
    elif s == "paths":
        sys.path[:0] = [f"{R}/stage012_20261103", f"{R}/large_env_scripts_20261101", f"{R}/collection_v4_r2_runtime_20261101", f"{R}/stage4_20261119", f"{R}/scripts"]
    elif s == "patches":
        import s1_patches  # noqa
import jax, jax.numpy as jnp
def f(a):
    A = a @ jnp.swapaxes(a, -1, -2) + 8 * jnp.eye(8)
    return jax.scipy.linalg.cho_solve(jax.scipy.linalg.cho_factor(A), jnp.ones((a.shape[0], 8))).sum()
try:
    g = jax.jit(jax.grad(f))(jax.random.normal(jax.random.PRNGKey(0), (32, 8, 8)))
    res = "OK" if bool(jnp.isfinite(g).all()) else "nonfinite"
except Exception as e:
    res = "FAIL " + repr(e)[:120]
maps = open("/proc/self/maps").read()
libs = sorted({l.split()[-1].replace(os.environ["SUPERDEX_ROOT"], "") for l in maps.splitlines() if "libcusolver.so" in l or "libcublasLt.so" in l})
print("BISECT", ",".join(steps), res, libs, flush=True)
