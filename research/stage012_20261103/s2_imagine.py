"""Stage 2 imagination pieces, batched over samples from different Probe-12 tasks (lanes).

LaneTables  per-lane reference, command, limit and geometry tensors, so one imagined batch mixes tasks.
commands    differentiable u(a): base command + scaled residual, wrist to the base frame, limits, back to world.
PerceptionZ functional C_zeta (a1_perception.Perception.step) on imagined object poses, occlusion read from the log.
Takeover    forward identity on s_h; backward swaps exploded per-sample state gradients for the critic version.
"""
import math

import torch

import a1_policy
from a1_policy import policy_inputs
from a1_state import H as HAND, P, R, local_vec, world_vec, euler_quaternion, matrix_euler, encode, mat6
from world_model_mini import qmatrix, qmul, qconj, qexp
from a1_batched_env import near_euler
from a1_task_runtime import reward_metrics
from a1_perception import RING, CAMERA_HZ, DT, RHO, SIGMA0, LOSS_BASE, LOSS_OCC, RECOVER
T_HIST = RING - 4  # observation frames (registered 3; stage4_20261119/s4_hist.py sets RING = T + 4 for the E6 ablation)

E_BAR = (.06, .8, .1)
GAMMA, LAMBDA = .99, .95


class LaneReference:
    def __init__(self, values, lanes):
        self.values, self.lanes = values, lanes[:, None]

    def __getitem__(self, index):
        return self.values[self.lanes, index]


class LaneTables:
    """Stacked per-task tensors. Hand k of a task (its k-th side; Probe-12 is single-hand, Probe-40 also bimanual) sits in
    slot h = 0 (right) or 1 (left); K = the largest number of hands in the batch. Single-hand lanes in a K = 2 batch
    carry a padded second hand (the absent slot, identity base, wide limits) that is masked to zero in the commands."""

    def __init__(self, envs, object_ids):
        dev = envs[0].device
        tasks = [e.task for e in envs]
        L = max(t.length for t in tasks)
        pad = lambda x: torch.cat([x, x[-1:].expand(L - len(x), *x.shape[1:])])
        self.length = torch.tensor([t.length for t in tasks], device=dev)
        self.ref = torch.stack([pad(t.ref) for t in tasks])
        self.ref_keypoints = torch.stack([pad(t.ref_keypoints) for t in tasks])
        self.ref_sdf = torch.stack([pad(t.ref_sdf) for t in tasks])
        self.base_command = torch.stack([pad(e.base_command) for e in envs])
        self.mask = torch.cat([t.mask for t in tasks])
        self.scale = torch.cat([t.scale for t in tasks])
        self.lower = torch.cat([t.lower for t in tasks])
        self.upper = torch.cat([t.upper for t in tasks])
        self.hand_length = torch.cat([t.hand_length for t in tasks])
        self.bps = torch.stack([t.bps for t in tasks])
        # Stage 4 (2026-11-19): bimanual tasks (Probe-40). K = 1 keeps the single-hand computation unchanged.
        self.K = max(len(t.sides) for t in tasks)
        assert self.K in (1, 2) and all(len(t.sides) in (1, 2) for t in tasks)
        slots = [[["right", "left"].index(x) for x in t.sides] for t in tasks]
        self.kslot = torch.tensor([sl + [1 - sl[0]] * (self.K - len(sl)) for sl in slots], device=dev)
        self.kvalid = torch.tensor([[k < len(sl) for k in range(self.K)] for sl in slots], device=dev)
        unit = torch.tensor([1., 0., 0., 0.], device=dev)
        self.base_p = torch.stack([torch.stack([t.base_p[k] if k < len(t.sides) else torch.zeros_like(t.base_p[0]) for k in range(self.K)]) for t in tasks])
        self.base_q = torch.stack([torch.stack([t.base_q[k] if k < len(t.sides) else unit.to(t.base_q[0]) for k in range(self.K)]) for t in tasks])
        self.slot = self.kslot[:, 0]
        padl = lambda x, v: torch.cat([x, x.new_full((self.K * 26 - len(x),), v)])
        self.lo = torch.stack([padl(e.lo, -1e6) for e in envs])
        self.hi = torch.stack([padl(e.hi, 1e6) for e in envs])
        self.object_id = torch.as_tensor(object_ids, device=dev)

    def batch(self, lanes):
        return LaneBatch(self, lanes)


class LaneBatch:
    """What policy_inputs and the reward need, for one imagined batch."""

    def __init__(self, tables, lanes):
        self.t, self.lanes = tables, lanes
        self.mask = tables.mask[lanes]
        self.length = tables.length[lanes][:, None]
        self.ref = LaneReference(tables.ref, lanes)
        self.ref_sdf = LaneReference(tables.ref_sdf, lanes)
        self.bps = tables.bps[lanes]
        self.object_id = tables.object_id[lanes]
        self.slot = tables.slot[lanes]
        self.K, self.kslot, self.kvalid = tables.K, tables.kslot[lanes], tables.kvalid[lanes]
        self.scale = tables.scale[lanes]
        self.base_p, self.base_q = tables.base_p[lanes], tables.base_q[lanes]
        self.lo, self.hi = tables.lo[lanes], tables.hi[lanes]
        self.hand_length, self.lower, self.upper = tables.hand_length[lanes], tables.lower[lanes], tables.upper[lanes]

    def at(self, name, phase):
        return getattr(self.t, name)[self.lanes, phase.clamp(max=self.t.ref.shape[1] - 1)]

    def commands(self, a, phase, s):
        """u(a) as BatchedTaskEnv._before_physics computes it; the wrist Euler branch follows the current wrist."""
        n = len(a)
        idx = torch.arange(n, device=a.device)
        raw = self.at("base_command", phase).reshape(n, 2, 26) + a.clamp(-1, 1).reshape(n, 2, 26) * self.scale
        out = torch.zeros(n, 2, 26, device=a.device, dtype=a.dtype)
        for k in range(self.K):  # hand k of each lane, in the order of its sides (the actuator order of lo / hi)
            slot = self.kslot[:, k]
            base_p, base_q = self.base_p[:, k], self.base_q[:, k]
            hand = raw[idx, slot]
            wrist_q = s[:, :274].reshape(n, 2, HAND)[idx, slot][:, R]
            if self.K > 1:  # padded hands of single-hand lanes: finite stand-ins, no path to the action
                valid = self.kvalid[:, k, None]
                hand = torch.where(valid, hand, torch.zeros_like(hand))
                wrist_q = torch.where(valid, wrist_q, const("unit_q", (1., 0., 0., 0.), a.device).expand_as(wrist_q))
            rb = qmatrix(base_q)
            pos = local_vec(hand[:, :3] - base_p, rb)
            rot = qmatrix(qmul(qconj(base_q), euler_quaternion(hand[:, 3:6])))
            current = matrix_euler(qmatrix(qmul(qconj(base_q), wrist_q))).detach()
            local = torch.cat([pos, near_euler(rot, current), hand[:, 6:]], -1)
            local = torch.maximum(self.lo[:, 26 * k:26 * k + 26], torch.minimum(self.hi[:, 26 * k:26 * k + 26], local))
            world = torch.cat([base_p + world_vec(local[:, :3], rb), matrix_euler(qmatrix(qmul(base_q, euler_quaternion(local[:, 3:6])))), local[:, 6:]], -1)
            if self.K > 1:
                world = torch.where(self.kvalid[:, k, None], world, torch.zeros_like(world))
            out = out.index_put((idx, slot), world)
        return out.flatten(1)

    def reward(self, s, a, last, phase, geom, narrow=False, no_contact=False):
        """Exact document reward at reference frame `phase`; the no-shaping ablation drops the SDF contact term."""
        r, info = reward_metrics(s, self.at("ref", phase), a, last, self.mask, geom, self.object_id, self.at("ref_keypoints", phase), self.at("ref_sdf", phase), self.hand_length, self.lower, self.upper, narrow=narrow)
        if no_contact:
            r = r - info["terms"][:, 7] + .02
        return r, info


_CONST = {}


def const(name, values, device):
    """Device constants created once, outside any CUDA-graph capture (no host-to-device copy while capturing)."""
    key = (name, str(device))
    if key not in _CONST:
        _CONST[key] = torch.tensor(values, device=device, dtype=torch.float32)
    return _CONST[key]


def soft_survival(info):
    e = torch.stack([info["pos_error"], info["rot_error"], info["wrist_error"]], -1)
    bar = const("e_bar", E_BAR, e.device)
    keep = 1 - torch.sigmoid((e - bar) / (.04 * bar))
    return keep[..., 0] * keep[..., 1] * keep[..., 2]  # torch.prod backward syncs on zeros, which breaks graph capture


class PerceptionZ:
    """Functional copy of a1_perception.Perception for imagined trajectories (no in-place state)."""

    FIELDS = (("bias", 6), ("eps", 6), ("lost", 1), ("latency", 1), ("cam_phase", 1), ("time", 1), ("ring_pose", RING * 7), ("ring_valid", RING), ("ring_time", RING), ("held", 7))
    WIDTH = sum(w for _, w in FIELDS)

    @staticmethod
    def pack(p):
        return torch.cat([p.bias, p.eps, p.lost.float()[:, None], p.latency[:, None], p.cam_phase[:, None], p.time[:, None], p.ring_pose.flatten(1), p.ring_valid, p.ring_time, p.held], -1)

    def __init__(self, packed):
        out, i = {}, 0
        for name, w in self.FIELDS:
            out[name] = packed[:, i:i + w]
            i += w
        n = len(packed)
        self.bias, self.eps = out["bias"], out["eps"]
        self.lost = out["lost"][:, 0] > .5
        self.latency, self.cam_phase, self.time = out["latency"][:, 0], out["cam_phase"][:, 0], out["time"][:, 0]
        self.ring_pose = out["ring_pose"].reshape(n, RING, 7)
        self.ring_valid, self.ring_time, self.held = out["ring_valid"], out["ring_time"], out["held"]
        self.sigma0 = const("sigma0", [SIGMA0[0]] * 3 + [SIGMA0[1]] * 3, packed.device)
        self.select()

    @staticmethod
    def noisy_pose(o, eps, bias):
        return torch.cat([o[:, :3] + bias[:, :3] + eps[:, :3], qmul(qmul(qexp(eps[:, 3:]), qexp(bias[:, 3:])), o[:, 3:7])], -1)

    def select(self):
        available = self.ring_time <= (self.time - self.latency)[:, None]
        first = available.float().argmax(1)
        index = torch.stack([first + k for k in range(T_HIST)], 1).clamp(max=RING - 1)
        self.est = self.ring_pose.gather(1, index[..., None].expand(-1, -1, 7))
        self.age = (self.time[:, None] - self.ring_time.gather(1, index)) / DT
        self.valid = self.ring_valid.gather(1, index)

    def z(self):
        return torch.cat([self.bias, self.eps, self.lost.float()[:, None], self.latency[:, None], self.cam_phase[:, None], self.ring_pose.flatten(1), self.ring_valid], -1)

    def step(self, obj, occ):
        before = torch.floor((self.time + self.cam_phase) * CAMERA_HZ)
        self.time = self.time + DT
        frame = torch.floor((self.time + self.cam_phase) * CAMERA_HZ) > before
        sigma = self.sigma0[None] * (1 + 4 * occ[:, None])
        eps = RHO * self.eps + (1 - RHO**2) ** .5 * sigma * torch.randn_like(self.eps)
        self.eps = torch.where(frame[:, None], eps, self.eps)
        u = torch.rand_like(occ)
        self.lost = torch.where(frame, torch.where(self.lost, u >= RECOVER, u < LOSS_BASE + LOSS_OCC * occ), self.lost)
        pose = self.noisy_pose(obj, self.eps, self.bias)
        ok = frame & ~self.lost
        self.held = torch.where(ok[:, None], pose, self.held)
        self.ring_pose = torch.where(frame[:, None, None], torch.cat([self.held[:, None], self.ring_pose[:, :-1]], 1), self.ring_pose)
        self.ring_valid = torch.where(frame[:, None], torch.cat([(~self.lost).float()[:, None], self.ring_valid[:, :-1]], 1), self.ring_valid)
        self.ring_time = torch.where(frame[:, None], torch.cat([self.time[:, None], self.ring_time[:, :-1]], 1), self.ring_time)
        self.select()

    def relative(self, wrist_state, mask):
        hands = wrist_state[:, :274].reshape(len(wrist_state), 2, HAND)
        parts = []
        for j in range(T_HIST):
            for h in range(2):
                a = hands[:, h]
                rw = qmatrix(a[:, R])
                e = self.est[:, j]
                parts.append(torch.cat([local_vec(e[:, :3] - a[:, P], rw) * 10, mat6(rw.transpose(-1, -2) @ qmatrix(e[:, 3:7]))], -1) * mask[:, h, None])
        parts.append(self.age / 10)
        parts.append(self.valid)
        return torch.cat(parts, -1)


def proprio_noise(s):
    noise = torch.zeros_like(s)
    for h in range(2):
        o = h * HAND
        noise[:, o:o + 20] = .01 * (2 * torch.rand_like(s[:, o:o + 20]) - 1)
        noise[:, o + 20:o + 40] = .5 * (2 * torch.rand_like(s[:, o + 20:o + 40]) - 1)
    return s + noise


def actor_inputs(batch, sh, ah, phase, perception):
    """Actor observation exactly as Pool._build_inputs builds it from the noisy proprioceptive history."""
    o, g = policy_inputs(batch, sh, ah, phase)
    return torch.cat([o[:, :162 * T_HIST], perception.relative(sh[:, -1], batch.mask)], -1).clamp(-20, 20), g


def critic_input(s, g, context, last, z, mask):
    return torch.cat([encode(s, mask), g, context, last, z], -1)


def masked_median(x, mask):
    """Lower median of x over mask, entirely on the device (nanmedian is not reliable under CUDA-graph replay)."""
    ordered = torch.sort(torch.where(mask, x, torch.full_like(x, float("inf")))).values
    k = ((mask.sum() - 1).clamp_min(0) // 2).view(1)
    return ordered.gather(0, k).squeeze(0)


class _Takeover(torch.autograd.Function):
    """Forward identity on s_h. Backward: rows whose normalized state gradient exceeds chi times the median over
    active rows take the critic-bootstrapped loss gradient, precomputed in the forward pass into `gtr` (already
    carrying the row weight). The check uses the gradient divided by the row weight `w`, so weighting rows does not
    change which rows are taken. Branch-free, so the whole imagination can be captured in one CUDA graph; the taken
    fraction is written into `stat`."""

    @staticmethod
    def forward(ctx, s, gtr, active, sigma, chi, stat, w):
        ctx.gtr, ctx.active, ctx.sigma, ctx.chi, ctx.stat, ctx.w = gtr, active, sigma, chi, stat, w
        return s.view_as(s)

    @staticmethod
    def backward(ctx, grad):
        active = ctx.active
        # The unused hand slot of single-hand tasks carries NaN gradients (zero-distance norms); it never reaches the
        # actor, but it must not poison the row norm.
        norm = torch.linalg.vector_norm(torch.nan_to_num(grad * ctx.sigma, nan=0., posinf=0., neginf=0.), dim=-1)
        if ctx.w is not None:
            norm = norm / ctx.w.clamp_min(1e-12)
        count = active.sum()
        med = masked_median(norm, active)
        explode = active & (norm > ctx.chi * med) & (count >= 64)
        ctx.stat[0].copy_(explode.sum() / count.clamp_min(1))
        ctx.stat[1].copy_(torch.where(active, norm, torch.zeros_like(norm)).max() / med.clamp_min(1e-30))
        gtr = torch.nan_to_num(ctx.gtr, nan=0., posinf=0., neginf=0.)  # a degenerate critic/reward gradient must not reach the actor
        return torch.where(explode[:, None], gtr, grad), None, None, None, None, None, None


def takeover(s, gtr, active, sigma, chi, stat, w=None):
    return _Takeover.apply(s, gtr, active, sigma, chi, stat, w) if math.isfinite(chi) else s


class _ClipRows(torch.autograd.Function):
    """Action-node check: per-sample dJ/da above chi times the active median is clipped to that bound. Norms are
    divided by the row weight `w`, so weighting rows does not change the clip factors."""

    @staticmethod
    def forward(ctx, a, chi, active, w):
        ctx.chi, ctx.active, ctx.w = chi, active, w
        return a.view_as(a)

    @staticmethod
    def backward(ctx, grad):
        active = ctx.active
        norm = torch.linalg.vector_norm(torch.nan_to_num(grad, nan=0., posinf=0., neginf=0.), dim=-1)
        if ctx.w is not None:
            norm = norm / ctx.w.clamp_min(1e-12)
        limit = ctx.chi * masked_median(norm, active)
        clip = active & (norm > limit) & (active.sum() >= 64)
        factor = torch.where(clip, limit / norm.clamp_min(1e-12), torch.ones_like(norm))
        return grad * factor[:, None], None, None, None


def clip_action_rows(a, chi, active, w=None):
    return _ClipRows.apply(a, chi, active, w) if math.isfinite(chi) else a
