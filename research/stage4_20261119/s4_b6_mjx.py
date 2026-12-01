"""Stage 4 B6: SHAC through a differentiable simulator (MJX), as the plan's reference for "why not differentiate the
simulator directly" (Probe-40, 3 seeds).

B6 is SuperDex's own learner with one thing changed: the imagined step s_{t+1} = f(s_t, u_t) is the simulator, not the
world model. The actor, critic, reward, soft survival, perception channel, horizon, policy EMA and every other setting are
v27's (s2_superdex.py --dynamics mjx), so the comparison isolates the source of the first-order gradient. Short-horizon
BPTT through the true dynamics with a learned terminal critic is SHAC (Xu et al., 2022); the starts are states logged by
the simulator, as SuperDex's.

The step, per imagined row (rows are grouped by task, a fixed count per task; one MJX model per task):
  1. the registered control law, in torch: delays / wrist servo lag / joint offsets (a1_state.analytic_control on the
     row's context), the commanded pose to joint coordinates (BatchedTaskEnv._local, the wrist Euler branch nearest the
     current wrist), clamped to the control range;
  2. the state's coordinates (the inverse of a1_task_runtime.states_from_coordinates: wrist joints from the world pose,
     wrist Euler rates from the world angular velocity, the object's body-frame angular velocity);
  3. ten MJX physics substeps (one control, 0.02 s) of the task's compiled model (the registered simulator's own .mjb)
     with the row's physical context: every randomized model field (mass, inertia, COM, friction, actuator gains and
     biases) and its mj_setConst-derived fields, read from the environment's per-context field table, so the dynamics
     differ from the registered simulator only by MJX's solver / collision implementation;
  4. the next state by states_from_coordinates with the shifted command history and the new servo pose.
Gradients flow through all four; 3 runs in JAX (jax.vjp, residuals kept until the torch backward), bridged by dlpack.
Each MJX call starts from zero warm-start acceleration (the registered simulator carries it across controls).

Imports: JAX and MJX come from .venv-mjx (its site-packages first on PYTHONPATH; see s4_b6_probe.sh).
"""
import numpy as np
import torch

# Library order (measured, runs/stage4_20261119/b6/bisect.txt): torch loads the registered venv's cuBLAS 12.8; JAX's own
# cuSOLVER (CUDA 12.9) then cannot load against it and every JAX executable fails creating its solver handle. Loading
# torch's cuSOLVER first (one tiny Cholesky, matching torch's cuBLAS) makes JAX use it; JAX Cholesky gradients then pass.
if torch.cuda.is_available():
    torch.linalg.cholesky(torch.eye(4, device="cuda"))

from a1_state import H, P, R, V, W, Q, DQ, HISTORY, analytic_control, euler_quaternion, matrix_euler, local_vec, world_vec
from a1_world_model import control_context
from world_model_mini import qmatrix, qmul, qconj, qexp
from a1_task_runtime import states_from_coordinates
from a1_batched_env import near_euler, DR_FIELDS, DERIVED_FIELDS

SUBSTEPS = 10
# MJX's constraint solver runs a tolerance-terminated lax.while_loop, which reverse mode cannot differentiate; B6 runs it
# as MJX's own scan form (solver._while_loop_scan, already used for its line search): the same Newton iterations, with
# the iterations after convergence masked. A scan always pays its full length, so the B6 model uses Newton 6 / line
# search 10 (the registered simulator: 30 / 50 with early exit; Newton typically converges in a few iterations).
SOLVER_ITERATIONS, LS_ITERATIONS = 6, 10
# Contact budget per collision group (MJX's own max_geom_pairs / max_contact_points mechanism: the closest pairs and
# deepest contacts are kept), and one rematerialized substep at a time in the backward pass (jax.checkpoint): without
# them one control's VJP program needed 53 GiB at 32 rows (measured), more than the GPU leaves next to the simulator.
MAX_GEOM_PAIRS, MAX_CONTACT_POINTS = 12, 32  # pairs per collision group; contacts in total (MJX keeps the deepest)


def install_differentiable_solver():
    import inspect
    from mujoco.mjx._src import solver
    if getattr(solver, "_b6", False):
        return
    src = inspect.getsource(solver.solve)
    old = "ctx = jax.lax.while_loop(cond, body, ctx)"
    assert src.count(old) == 1, "mjx solver changed"
    exec(compile(src.replace(old, "ctx = _while_loop_scan(cond, body, ctx, m.opt.iterations)"), solver.__file__, "exec"), solver.__dict__)
    solver._b6 = True
    from mujoco.mjx._src import collision_driver as cd
    numeric = cd._numeric
    limits = {"max_geom_pairs": MAX_GEOM_PAIRS, "max_contact_points": MAX_CONTACT_POINTS}
    cd._numeric = lambda m, name: limits[name] if name in limits else numeric(m, name)


def coordinates(s, sides, base_p, base_q):
    """qpos, qvel of a task's model from registered states s [n, 287] (inverse of states_from_coordinates)."""
    n = len(s)
    axes = torch.eye(3, device=s.device, dtype=s.dtype)
    qp, qv = [], []
    for k, side in enumerate(sides):
        h = ["right", "left"].index(side)
        a = s[:, h * H:(h + 1) * H]
        rb = qmatrix(base_q[k])
        pos = local_vec(a[:, P] - base_p[k], rb)
        euler = matrix_euler(qmatrix(qmul(qconj(base_q[k]).expand(n, 4), a[:, R])))
        lin = local_vec(a[:, V], rb)
        omega = local_vec(a[:, W], rb)  # base-frame angular velocity = e0 r0 + Rx e1 r1 + Rx Ry e2 r2
        rx = qmatrix(qexp(euler[:, 0, None] * axes[0]))
        ry = qmatrix(qexp(euler[:, 1, None] * axes[1]))
        M = torch.stack([axes[0].expand(n, 3), world_vec(axes[1].expand(n, 3), rx), world_vec(axes[2].expand(n, 3), rx @ ry)], -1)
        rates = torch.linalg.solve(M, omega)
        qp.append(torch.cat([pos, euler, a[:, Q]], -1))
        qv.append(torch.cat([lin, rates, a[:, DQ]], -1))
    o = s[:, 274:]
    qp.append(o[:, :7])
    qv.append(torch.cat([o[:, 7:10], local_vec(o[:, 10:13], qmatrix(o[:, 3:7]))], -1))
    return torch.cat(qp, -1), torch.cat(qv, -1)


class _Bridge(torch.autograd.Function):
    """(qpos, qvel, ctrl) -> (qpos', qvel') through the lane's MJX step; backward by the saved JAX VJP."""

    @staticmethod
    def forward(ctx, qpos, qvel, ctrl, sim, params):
        import jax
        torch.cuda.current_stream(qpos.device).synchronize() if qpos.is_cuda else None
        j = [jax.dlpack.from_dlpack(x.detach().contiguous()) for x in (qpos, qvel, ctrl)]
        (qp1, qv1), vjp = sim.fwd(params, *j)
        jax.block_until_ready(qp1)
        ctx.vjp, ctx.sim = vjp, sim
        return torch.from_dlpack(qp1).clone(), torch.from_dlpack(qv1).clone()

    @staticmethod
    def backward(ctx, gq, gv):
        import jax
        if gq.is_cuda:
            torch.cuda.current_stream(gq.device).synchronize()
        gq = torch.zeros_like(gq) if gq is None else gq
        gv = torch.zeros_like(gv) if gv is None else gv
        out = ctx.sim.bwd(ctx.vjp, jax.dlpack.from_dlpack(gq.contiguous()), jax.dlpack.from_dlpack(gv.contiguous()))
        jax.block_until_ready(out)
        ctx.vjp = None
        return tuple(torch.from_dlpack(x).clone() for x in out) + (None, None)


def simplify_for_mjx(m0):
    """MJX compiles one convex-collision function per distinct (mesh, mesh) pair (collision_driver._geom_groups keys on
    geom_dataid), so the registered scene's 26 hand-link meshes per hand x up to 16 object hulls compile hundreds of
    functions (measured: > 15 min for one task's forward). The B6 scene therefore replaces every hand collision mesh by a
    capsule fitted to it (principal axis of the mesh vertices; length = their extent along it; radius = the 95th percentile
    of their distance to it); the object's convex parts, the floor and every inertial / actuator / joint quantity are
    unchanged. Returns a modified copy and the fit's mean radius."""
    import copy
    import mujoco
    m = copy.deepcopy(m0)  # never touch the registered environment's model
    assert m is not m0 and m.geom_type.ctypes.data != m0.geom_type.ctypes.data
    m.opt.iterations, m.opt.ls_iterations = SOLVER_ITERATIONS, LS_ITERATIONS
    radii = []
    for g in np.flatnonzero((m.geom_contype == 1) & (m.geom_type == mujoco.mjtGeom.mjGEOM_MESH)):
        mid = m.geom_dataid[g]
        v = np.asarray(m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]], dtype=np.float64)
        c = v.mean(0)
        _, _, vt = np.linalg.svd(v - c, full_matrices=False)
        axis = vt[0]
        t = (v - c) @ axis
        d = np.linalg.norm((v - c) - np.outer(t, axis), axis=1)
        r = float(np.quantile(d, .95))
        lo, hi = float(t.min()), float(t.max())
        center = c + axis * (lo + hi) / 2
        half = max((hi - lo) / 2 - r, 1e-4)
        rg = np.zeros(9)
        mujoco.mju_quat2Mat(rg, m.geom_quat[g])
        rg = rg.reshape(3, 3)
        q_axis = np.zeros(4)  # rotation taking z to the axis (in the geom frame)
        z = np.array([0., 0., 1.])
        cr = np.cross(z, axis)
        s = np.linalg.norm(cr)
        if s < 1e-9:
            q_axis[:] = [1, 0, 0, 0] if axis[2] > 0 else [0, 1, 0, 0]
        else:
            ang = np.arctan2(s, axis @ z)
            q_axis[0] = np.cos(ang / 2)
            q_axis[1:] = np.sin(ang / 2) * cr / s
        q = np.zeros(4)
        mujoco.mju_mulQuat(q, m.geom_quat[g], q_axis)
        m.geom_pos[g] = m.geom_pos[g] + rg @ center
        m.geom_quat[g] = q
        m.geom_type[g] = mujoco.mjtGeom.mjGEOM_CAPSULE
        m.geom_size[g] = [r, half, 0]
        m.geom_dataid[g] = -1
        m.geom_rbound[g] = half + r
        m.geom_aabb[g] = [0, 0, 0, r, r, half + r]
        radii.append(r)
    return m, float(np.mean(radii)) if radii else 0.


class LaneSim:
    """One task's MJX model: a jitted forward that returns its VJP, and the jitted VJP application."""

    def __init__(self, m, field_table):
        import jax
        import mujoco
        from mujoco import mjx
        install_differentiable_solver()
        m, self.capsule_radius = simplify_for_mjx(m)
        self.mx = mjx.put_model(m)
        self.dx0 = mjx.make_data(m)  # a contact-free template (qpos / qvel / ctrl are set per call; contacts recomputed)
        self.names = [k for k in DR_FIELDS + DERIVED_FIELDS if k in field_table]
        self.table = {k: jax.dlpack.from_dlpack(field_table[k].contiguous()) for k in self.names}  # [n_ctx, ...] per field
        names = self.names

        # The model, the data template and the context tables are jit arguments, not closure constants: as constants the
        # meshes are folded into the program and one compile takes > 10 min.
        def one(mx0, dx0, fields, qpos, qvel, ctrl):
            mx = mx0.replace(**{k: fields[k].astype(getattr(mx0, k).dtype) for k in names})
            x = dx0.replace(qpos=qpos, qvel=qvel, ctrl=ctrl)
            step = jax.checkpoint(lambda y: mjx.step(mx, y))
            x = jax.lax.fori_loop(0, SUBSTEPS, lambda i, y: step(y), x)
            return x.qpos, x.qvel

        batched = jax.vmap(one, in_axes=(None, None, 0, 0, 0, 0))

        def fwd(mx0, dx0, table, ctx_index, qpos, qvel, ctrl):
            fields = {k: table[k][ctx_index] for k in names}
            return jax.vjp(lambda a, b, c: batched(mx0, dx0, fields, a, b, c), qpos, qvel, ctrl)

        jfwd = jax.jit(fwd)
        self.fwd = lambda ci, qp, qv, u: jfwd(self.mx, self.dx0, self.table, ci, qp, qv, u)
        self.bwd = jax.jit(lambda vjp, gq, gv: vjp((gq, gv)))


class MJXDynamics:
    """wm_step replacement: (s, u, mask, ctx, oid) -> s_next for imagined rows grouped by lane, `per_lane` rows each."""

    def __init__(self, envs, per_lane):
        import jax
        self.envs, self.per_lane = envs, per_lane
        self.sims = [LaneSim(e.m, e.field_table) for e in envs]
        self.ctx_index = None  # [N] context-table row of each imagined row, set by the trainer before each imagination
        self.jax = jax

    def warmup(self):
        """Compile every task's forward / VJP once (before the training clock starts, like the trainer's graph capture);
        returns seconds per task."""
        import time
        jax, k, out = self.jax, self.per_lane, []
        for e, sim in zip(self.envs, self.sims):
            t0 = time.monotonic()
            raw = e.task.raw
            qp = jax.numpy.tile(jax.numpy.asarray(raw["qpos"][0], jax.numpy.float32), (k, 1))
            qv = jax.numpy.tile(jax.numpy.asarray(raw["qvel"][0], jax.numpy.float32), (k, 1))
            u = jax.numpy.tile(jax.numpy.asarray(np.clip(raw["qpos"][0][:e.m.nu], e.m.actuator_ctrlrange[:, 0], e.m.actuator_ctrlrange[:, 1]), jax.numpy.float32), (k, 1))
            (q1, v1), vjp = sim.fwd(jax.numpy.zeros(k, jax.numpy.int32), qp, qv, u)
            jax.block_until_ready(sim.bwd(vjp, jax.numpy.ones_like(q1), jax.numpy.ones_like(v1)))
            out.append(round(time.monotonic() - t0, 1))
        return out

    def __call__(self, s, u, mask, ctx, oid):
        delay, tau, offset = control_context(ctx)
        applied, servo = analytic_control(s, u, mask, delay, tau, offset)
        hist = s[:, :274].reshape(-1, 2, H)[..., HISTORY].reshape(-1, 2, 3, 26)
        history_next = torch.cat([hist[:, :, 1:], u.reshape(-1, 2, 1, 26)], 2)
        out = []
        k = self.per_lane
        ci = self.jax.dlpack.from_dlpack(self.ctx_index.contiguous())
        for lane, (e, sim) in enumerate(zip(self.envs, self.sims)):
            rows = slice(lane * k, (lane + 1) * k)
            t = e.task
            sl = s[rows]
            qpos, qvel = coordinates(sl, t.sides, t.base_p, t.base_q)
            ctrl = []
            for kk, side in enumerate(t.sides):
                h = ["right", "left"].index(side)
                a = applied[rows, h]
                pos = local_vec(a[:, :3] - t.base_p[kk], qmatrix(t.base_q[kk]))
                rot = qmatrix(qmul(qconj(t.base_q[kk]).expand(len(a), 4), euler_quaternion(a[:, 3:6])))
                ctrl.append(torch.cat([pos, near_euler(rot, qpos[:, kk * 26 + 3:kk * 26 + 6].detach()), a[:, 6:]], -1))
            ctrl = torch.maximum(e.lo, torch.minimum(e.hi, torch.cat(ctrl, -1)))
            qp1, qv1 = _Bridge.apply(qpos, qvel, ctrl, sim, ci[lane * k:(lane + 1) * k])
            out.append(states_from_coordinates(qp1, qv1, t.sides, t.base_p, t.base_q, history_next[rows], servo[rows]))
        return torch.cat(out, 0)
