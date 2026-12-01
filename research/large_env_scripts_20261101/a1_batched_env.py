"""N-world port of A1Env for one task: same physics, reward, controls and DR distribution.

Differences from the single-world A1Env, all execution-only:
- Each world holds its own DR context in batched mjw model fields.
- DR contexts are drawn in advance into a per-task table using A1Env.randomize's exact logic.
- The endpoint mjw.forward is only captured when contact diagnostics are requested.
"""
import numpy as np
import torch
import mujoco
import mujoco_warp as mjw
import warp as wp

from a1_task_runtime import TaskTensors, states_from_coordinates, reward_metrics
from a1_state import H, analytic_control, matrix_euler, euler_quaternion, world_vec, local_vec
from world_model_mini import qmatrix, qmul, qconj, qlog
from a1_world_model import CONTEXT, control_context

DR_FIELDS = ["body_mass", "body_inertia", "body_ipos", "body_iquat", "geom_friction", "actuator_gainprm", "actuator_biasprm"]
DERIVED_FIELDS = ["body_subtreemass", "body_invweight0", "dof_invweight0"]

# Stage 4 (2026-11-26, s2_superdex --host-tables, E2-all at 1,425 tasks): build each task's DR field table and context table
# (2,051 rows each, read only by reset_worlds: ~15 GB of device memory at 1,425 tasks) in pinned host memory instead.
HOST_TABLES = False
_HOST_KEEP = []


def host_mapped(x):
    """A CUDA tensor over pinned host memory holding a copy of x (zero-copy through unified addressing): kernels and captured
    graphs read it over PCIe, no device memory is used, the values are bit-identical. The buffer lives as long as the process."""
    x = torch.as_tensor(x).contiguous()
    dt = {torch.float32: wp.float32, torch.float64: wp.float64, torch.int64: wp.int64, torch.int32: wp.int32}[x.dtype]
    h = wp.empty(tuple(x.shape), dtype=dt, device="cpu", pinned=True)
    wp.to_torch(h).copy_(x)
    d = wp.array(ptr=h.ptr, dtype=dt, shape=tuple(x.shape), device="cuda:0")
    _HOST_KEEP.append((h, d))
    t = wp.to_torch(d)
    assert t.is_cuda and t.data_ptr() == h.ptr
    return t


def _table(x, device):
    return host_mapped(x) if HOST_TABLES else torch.tensor(x, device=device)


_WP_STREAMS = {}


def shared_wp_stream(stream):
    """One Warp wrapper per CUDA stream: dropping a second wrapper unregisters the native stream."""
    key = stream.cuda_stream
    if key not in _WP_STREAMS:
        _WP_STREAMS[key] = wp.stream_from_torch(stream)
    return _WP_STREAMS[key]


def proprio_noisy(state):
    """Document: uniform joint angle +-0.01 rad, joint velocity +-0.5 rad/s, on the policy's copy only."""
    noisy = state.clone()
    for h in range(2):
        o = h * H
        noisy[:, o:o + 20] += .01 * (2 * torch.rand_like(noisy[:, o:o + 20]) - 1)
        noisy[:, o + 20:o + 40] += .5 * (2 * torch.rand_like(noisy[:, o + 20:o + 40]) - 1)
    return noisy


class SharedState:
    """Pool-wide tensors; each task's env holds views, and one input/perception graph serves all of them."""

    def __init__(self, n, lanes, dev="cuda:0"):
        from a1_perception import Perception
        self.n, self.lanes = n, lanes
        self.perception = Perception(n, lanes, dev)
        self.mask_table = self.perception.mask
        self.context = torch.zeros(n, CONTEXT, device=dev)
        self.phase = torch.zeros(n, dtype=torch.long, device=dev)
        self.last_action = torch.zeros(n, 52, device=dev)
        self.noisy_sh = torch.zeros(n, 3, 287, device=dev)
        self.sh = torch.zeros(n, 3, 287, device=dev)
        self.ah = torch.zeros(n, 3, 52, device=dev)
        self.pending = []

    @torch.no_grad()
    def flush_resets(self):
        """Perception and proprioception setup for every world reset this tick, as one batch."""
        if not self.pending:
            return
        ids = torch.cat(self.pending)
        self.pending = []
        fresh = self.perception.cur[ids]
        self.perception.reset(ids, fresh)
        self.noisy_sh[ids] = proprio_noisy(fresh)[:, None].expand(-1, 3, -1)


class LaneReference:
    def __init__(self, values, world_lanes):
        length = max(len(v) for v in values)
        self.values = torch.stack([torch.cat([v, v[-1:].expand(length - len(v), *v.shape[1:])]) for v in values])
        self.lanes = world_lanes[:, None]

    def __getitem__(self, index):
        return self.values[self.lanes, index]


class TaskBatch:
    """What policy_inputs needs from a task, indexed per world so one graph covers every task."""

    def __init__(self, tasks, shared):
        lanes = shared.perception.lanes
        self.mask = shared.mask_table
        self.bps = torch.stack([t.bps for t in tasks])[lanes]
        self.length = torch.tensor([t.length for t in tasks], device=lanes.device)[lanes][:, None]
        self.ref = LaneReference([t.ref for t in tasks], lanes)
        self.ref_sdf = LaneReference([t.ref_sdf for t in tasks], lanes)


def near_euler(r, reference):
    a = matrix_euler(r)
    b = torch.stack([a[..., 0] + torch.pi, torch.pi - a[..., 1], a[..., 2] + torch.pi], -1)
    a = a + 2 * torch.pi * torch.round((reference - a) / (2 * torch.pi))
    b = b + 2 * torch.pi * torch.round((reference - b) / (2 * torch.pi))
    return torch.where(((a - reference).square().sum(-1) < (b - reference).square().sum(-1))[..., None], a, b)


def draw_context(m, task, nominal, seed, hand_geom, floor_geom, object_body, enabled=True):
    """Same draw order and bounds as A1Env.randomize. Leaves m mutated; caller restores."""
    rng = np.random.default_rng(seed)
    for name, value in nominal.items():
        getattr(m, name)[:] = value
    handfric = float(rng.uniform(.4, 1.2)) if enabled else .8
    tablefric = float(rng.uniform(.3, .9)) if enabled else .6
    m.geom_friction[hand_geom, 0] = handfric
    m.geom_friction[floor_geom, 0] = tablefric
    ob = object_body
    massmult = float(rng.uniform(.7, 1.4)) if enabled else 1.
    m.body_mass[ob] *= massmult
    if enabled:
        m.body_ipos[ob] += rng.uniform(-.01, .01, 3)
        m.body_inertia[ob] *= rng.uniform(.7, 1.3, 3)
    rejects = 0
    while m.body_inertia[ob].max() >= m.body_inertia[ob].sum() / 2:
        rejects += 1
        assert rejects < 100000
        m.body_inertia[ob] = nominal["body_inertia"][ob] * rng.uniform(.7, 1.3, 3)
    context = np.zeros(CONTEXT, dtype=np.float32)
    for k, side in enumerate(task.sides):
        h = ["right", "left"].index(side)
        sl = slice(k * 26 + 6, k * 26 + 26)
        scale = float(rng.uniform(.9, 1.1)) if enabled else 1.
        m.actuator_gainprm[sl, 0] *= scale
        m.actuator_biasprm[sl, 1:3] *= scale
        context[h * 68:h * 68 + 20] = rng.uniform(-.01, .01, 20) if enabled else 0
        context[h * 68 + 20:h * 68 + 40] = m.actuator_gainprm[sl, 0]
        context[h * 68 + 40:h * 68 + 60] = -m.actuator_biasprm[sl, 2]
        extra = int(rng.integers(2)) if enabled else 0
        context[h * 68 + 60:h * 68 + 62] = [1 + extra, extra]
        context[h * 68 + 62:h * 68 + 68] = .02
    context[136:139] = [m.body_mass[ob], handfric, tablefric]
    context[139:142] = m.body_ipos[ob]
    context[142:145] = m.body_inertia[ob]
    context[145:148] = qlog(torch.tensor(m.body_iquat[ob])).numpy()
    context[148:] = task.bps.cpu().numpy()
    d = mujoco.MjData(m)
    mujoco.mj_setConst(m, d)
    return context


class BatchedTaskEnv:
    def __init__(self, task_path, nworld, stream, table_seeds, dev_seeds, shared, lane, nconmax=64, njmax=256,
                 endpoint_forward=False, determinism="constraint"):
        self.device = "cuda:0"
        self.n = nworld
        self.stream = stream
        self.wp_stream = shared_wp_stream(stream)
        wp.set_stream(self.wp_stream)
        self.task = TaskTensors(task_path, self.device)
        t = self.task
        self.m = t.m
        m = self.m
        self.nconmax, self.njmax = nconmax, njmax
        self.endpoint_forward = endpoint_forward
        nominal = {name: getattr(m, name).copy() for name in DR_FIELDS}
        self.object_body = m.body("object").id
        self.hand_geom = np.flatnonzero(m.geom_contype == 1)
        self.floor_geom = m.geom("floor").id

        # Context table: training rows first, then the fixed development seeds.
        self.table_seeds = [int(s) for s in table_seeds]
        self.dev_seeds = [int(s) for s in dev_seeds]
        self.n_train_contexts = len(self.table_seeds)
        rows, contexts = {k: [] for k in DR_FIELDS + DERIVED_FIELDS}, []
        for seed in self.table_seeds + self.dev_seeds:
            contexts.append(draw_context(m, t, nominal, seed, self.hand_geom, self.floor_geom, self.object_body))
            for name in rows:
                rows[name].append(np.array(getattr(m, name), dtype=np.float32))
        for name, value in nominal.items():
            getattr(m, name)[:] = value
        d = mujoco.MjData(m)
        mujoco.mj_setConst(m, d)
        self.context_table = _table(np.stack(contexts), self.device)
        self.field_table = {k: _table(np.stack(v), self.device) for k, v in rows.items()}

        d.qpos[:] = t.raw["qpos"][0]
        d.qvel[:] = t.raw["qvel"][0]
        mujoco.mj_forward(m, d)
        self.wm = mjw.put_model(m)
        self.wm.opt.graph_conditional = False
        self.wm.opt.deterministic = mjw.DeterminismType[determinism.upper()]
        self.fields = {}
        for name in DR_FIELDS + DERIVED_FIELDS:
            old = getattr(self.wm, name)
            new = wp.zeros((nworld,) + tuple(old.shape[1:]), dtype=old.dtype, device=self.device)
            setattr(self.wm, name, new)
            self.fields[name] = wp.to_torch(new)
        self.wd = mjw.put_data(m, d, nworld=nworld, nconmax=nconmax, njmax=njmax)
        self.qpos = wp.to_torch(self.wd.qpos)
        self.qvel = wp.to_torch(self.wd.qvel)
        self.ctrl = wp.to_torch(self.wd.ctrl)
        self.zero_on_reset = [wp.to_torch(getattr(self.wd, k)) for k in ["qacc_warmstart", "qacc", "qfrc_applied", "xfrc_applied"] if hasattr(self.wd, k)]
        dev = self.device
        n = nworld
        self.ids = t.ids.expand(n)
        self.mask = t.mask.expand(n, -1)
        self.lane = lane
        self.shared = shared
        self.offset = lane * n
        view = slice(self.offset, self.offset + n)
        shared.mask_table[view] = t.mask
        self.context = shared.context[view]
        self.context_index = torch.zeros(n, dtype=torch.long, device=dev)
        self.gain = torch.zeros(n, m.nu, device=dev)
        self.bias = torch.zeros(n, m.nu, device=dev)
        self.history = torch.zeros(n, 2, 3, 26, device=dev)
        self.servo = torch.zeros(n, 2, 6, device=dev)
        self.servo_next = torch.zeros(n, 2, 6, device=dev)
        self.history_next = torch.zeros(n, 2, 3, 26, device=dev)
        self.action_memory = torch.zeros(n, 52, device=dev)
        self.phase = shared.phase[view]
        self.episode_start = torch.zeros(n, dtype=torch.long, device=dev)
        self.actions = torch.zeros(n, 52, device=dev)
        self.last_action = shared.last_action[view]
        self.requested = torch.zeros_like(self.actions)
        self.applied = torch.zeros_like(self.actions)
        self.sums = torch.zeros(n, 6, device=dev)
        self.count = torch.zeros(n, device=dev)
        self.all_strict = torch.ones(n, dtype=torch.bool, device=dev)
        self.lo = torch.tensor(m.actuator_ctrlrange[:, 0], device=dev, dtype=torch.float32)
        self.hi = torch.tensor(m.actuator_ctrlrange[:, 1], device=dev, dtype=torch.float32)
        self.all_ids = torch.arange(n, device=dev)
        self.base_command = self._document_base_command()
        self.perception = shared.perception
        self.perception.register(lane, view, m, t)
        self.noisy_sh = shared.noisy_sh[view]
        self.sh = shared.sh[view]
        self.ah = shared.ah[view]
        self.cur = self.perception.cur[view]
        self.reset_worlds(self.all_ids, torch.zeros(n, dtype=torch.long, device=dev), torch.zeros(n, dtype=torch.long, device=dev))
        self.current_state = self.state()
        self._before_physics()
        mjw.step(self.wm, self.wd)
        if endpoint_forward:
            mjw.forward(self.wm, self.wd)
        self._after_physics()
        wp.synchronize()
        # One captured substep replayed ten times: graph nodes cost device memory, and ten copies cost ten times more.
        with wp.ScopedCapture(stream=self.wp_stream) as cap:
            mjw.step(self.wm, self.wd)
        self.substep_capture = cap
        self.forward_capture = None
        if endpoint_forward:
            with wp.ScopedCapture(stream=self.wp_stream) as cap:
                mjw.forward(self.wm, self.wd)
            self.forward_capture = cap
        self.before_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.before_graph, stream=stream, capture_error_mode="thread_local"):
            self._before_physics()
        self.after_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.after_graph, stream=stream, capture_error_mode="thread_local"):
            self._after_physics()
        self.reset_worlds(self.all_ids, torch.zeros(n, dtype=torch.long, device=dev), torch.zeros(n, dtype=torch.long, device=dev))

    def state(self):
        t = self.task
        return states_from_coordinates(self.qpos, self.qvel, t.sides, t.base_p, t.base_q, self.history, self.servo)

    def _document_base_command(self):
        """u^base_t is given by the retargeted reference: the reference pose and joints of the next frame."""
        t = self.task
        n = t.length
        q = t.qpos[(torch.arange(n, device=self.device) + 1).clamp(max=n - 1), :t.nu].clamp(self.lo, self.hi)
        out = torch.zeros(n, 2, 26, device=self.device)
        for k, side in enumerate(t.sides):
            h = ["right", "left"].index(side)
            a = q[:, k * 26:k * 26 + 26]
            out[:, h, :3] = t.base_p[k] + world_vec(a[:, :3], qmatrix(t.base_q[k]))
            out[:, h, 3:6] = matrix_euler(qmatrix(qmul(t.base_q[k].expand(n, 4), euler_quaternion(a[:, 3:6]))))
            out[:, h, 6:] = a[:, 6:]
        return out.flatten(1)

    def _local(self, u):
        out = []
        t = self.task
        for k, side in enumerate(t.sides):
            h = ["right", "left"].index(side)
            a = u[:, h]
            pos = local_vec(a[:, :3] - t.base_p[k], qmatrix(t.base_q[k]))
            rot = qmatrix(qmul(qconj(t.base_q[k]).expand(len(a), 4), euler_quaternion(a[:, 3:6])))
            euler = near_euler(rot, self.qpos[:, k * 26 + 3:k * 26 + 6])
            out.append(torch.cat([pos, euler, a[:, 6:]], -1))
        return torch.cat(out, -1)

    def _world(self, u, qpos=None):
        n = len(u)
        out = torch.zeros(n, 2, 26, device=self.device)
        t = self.task
        for k, side in enumerate(t.sides):
            h = ["right", "left"].index(side)
            a = u[:, k * 26:k * 26 + 26]
            out[:, h, :3] = t.base_p[k] + world_vec(a[:, :3], qmatrix(t.base_q[k]))
            out[:, h, 3:6] = matrix_euler(qmatrix(qmul(t.base_q[k].expand(n, 4), euler_quaternion(a[:, 3:6]))))
            out[:, h, 6:] = a[:, 6:]
        return out

    def _before_physics(self):
        t = self.task
        n = self.n
        previous = self.state()
        action = self.actions.clamp(-1, 1) * t.mask.repeat_interleave(26, -1)
        raw = self.base_command[self.phase].reshape(n, 2, 26) + action.reshape(n, 2, 26) * t.scale
        limited = self._local(raw).clamp(self.lo, self.hi)
        u = self._world(limited).flatten(1)
        self.requested.copy_(u)
        delay, tau, offset = control_context(self.context)
        applied, servo = analytic_control(previous, u, self.mask, delay, tau, offset)
        self.ctrl.copy_(self._local(applied).clamp(self.lo, self.hi))
        self.applied.copy_(self._world(self.ctrl).flatten(1))
        self.servo_next.copy_(servo)
        self.history_next.copy_(torch.cat([self.history[:, :, 1:], u.reshape(n, 2, 1, 26)], 2))
        self.action_memory.copy_(action)

    def _after_physics(self):
        t = self.task
        n = self.n
        action = self.action_memory
        self.servo.copy_(self.servo_next)
        self.history.copy_(self.history_next)
        self.phase.copy_((self.phase + 1).clamp(max=t.length - 1))
        self.current_state = self.state()
        self.reward, self.info = reward_metrics(self.current_state, t.ref[self.phase], action, self.last_action, t.mask, t.geom, self.ids, t.ref_keypoints[self.phase], t.ref_sdf[self.phase], t.hand_length, t.lower, t.upper)
        self.count += 1
        self.sums += torch.cat([self.info["pos_error"][:, None], self.info["rot_error"][:, None], self.info["keypoint_error"], self.info["tip_error"]], -1)
        self.all_strict &= (self.info["pos_error"] <= .015) & (self.info["rot_error"] <= torch.pi / 12) & self.info["finite"]
        self.timeout = self.phase == t.length - 1
        self.done = self.info["failure"] | self.timeout
        mean = self.sums / self.count[:, None]
        hand_good = (((mean[:, 2:4] <= .08) & (mean[:, 4:6] <= .06)) | (t.mask == 0)).all(-1)
        complete = self.timeout & ~self.info["failure"] & (self.episode_start == 0)
        self.info["regular_success"] = complete & (mean[:, 0] <= .03) & (mean[:, 1] <= torch.pi / 6) & hand_good
        self.info["strict_success"] = complete & (mean[:, 0] <= .015) & (mean[:, 1] <= torch.pi / 12) & hand_good
        self.info["mean_errors"] = mean
        self.last_action.copy_(action)
        self.sh.copy_(torch.cat([self.sh[:, 1:], self.current_state[:, None]], 1))
        self.ah.copy_(torch.cat([self.ah[:, 1:], action[:, None]], 1))
        self.cur.copy_(self.current_state)

    @torch.no_grad()
    def step(self, action):
        self.actions.copy_(action)
        self.before_graph.replay()
        for _ in range(10):
            wp.capture_launch(self.substep_capture.graph, stream=self.wp_stream)
        if self.forward_capture is not None:
            wp.capture_launch(self.forward_capture.graph, stream=self.wp_stream)
        self.after_graph.replay()
        return self.current_state, self.reward, self.done, self.info

    @torch.no_grad()
    def reset_worlds(self, ids, phase, context_index, override=None):
        """Reference state initialization with command memory at the reference pose."""
        t = self.task
        self.phase[ids] = phase
        self.episode_start[ids] = phase
        self.context_index[ids] = context_index
        for name, table in self.field_table.items():
            self.fields[name][ids] = table[context_index]
        self.context[ids] = self.context_table[context_index]
        self.gain[ids] = self.field_table["actuator_gainprm"][context_index, :, 0]
        self.bias[ids] = self.field_table["actuator_biasprm"][context_index, :, 2]
        qp, qv = t.qpos[phase], t.qvel[phase]
        self.qpos[ids] = qp
        self.qvel[ids] = qv
        nu = t.nu
        target = qp[:, :nu]
        command = self._world(target)
        self.ctrl[ids] = target
        self.history[ids] = command[:, :, None].expand(-1, -1, 3, -1)
        self.servo[ids] = command[:, :, :6]
        if override is not None:
            # Value-guided reset: a stored rollout state replaces the reference; targets stay those of the reference.
            w = ids[override["mask"]]
            self.qpos[w] = override["qpos"]
            self.qvel[w] = override["qvel"]
            self.ctrl[w] = override["ctrl"]
            self.history[w] = override["history"]
            self.servo[w] = override["servo"]
        for z in self.zero_on_reset:
            z[ids] = 0
        wp.to_torch(self.wd.time)[ids] = 0
        self.last_action[ids] = 0
        self.actions[ids] = 0
        self.sums[ids] = 0
        self.count[ids] = 0
        self.all_strict[ids] = True
        fresh = states_from_coordinates(self.qpos[ids], self.qvel[ids], t.sides, t.base_p, t.base_q, self.history[ids], self.servo[ids])
        self.sh[ids] = fresh[:, None].expand(-1, 3, -1)
        self.ah[ids] = 0
        self.cur[ids] = fresh
        self.shared.pending.append(ids + self.offset)

    @torch.no_grad()
    def overflow(self):
        """Contact or constraint capacity pressure; dropped constraints would corrupt physics silently."""
        nacon = int(wp.to_torch(self.wd.nacon).max().item())
        naconmax = int(self.wd.naconmax)
        nefc = int(wp.to_torch(self.wd.nefc).max().item())
        return dict(nacon=nacon, naconmax=naconmax, nefc_max=nefc, njmax=self.njmax)
