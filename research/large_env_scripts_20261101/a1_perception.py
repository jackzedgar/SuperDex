"""Perception channel C_zeta from the algorithm document, batched over worlds.

Document values: bias 3 mm / 2 deg per episode; AR(1) rho 0.7, sigma0 1.5 mm / 1 deg, amplified by (1 + 4 occ),
all per-axis standard deviations, evolved per 30 Hz camera frame; two-state tracking chain; latency drawn per
episode (document expects 50-90 ms); output the latest 3 available estimates with ages and valid flags.

Values the document leaves to real calibration, so these are placeholders until a calibration set exists:
  LOSS_BASE, LOSS_OCC, RECOVER (tracking chain), latency drawn U[50, 90] ms, CAMERA_OFFSETS, CAPSULE_RADIUS.
"""
import numpy as np
import torch

from a1_state import H, P, R, local_vec, mat6
from world_model_mini import qmatrix, qmul, qexp

CAMERA_HZ = 30.
DT = .02
RHO = .7
SIGMA0 = (.0015, np.deg2rad(1.))
BIAS = (.003, np.deg2rad(2.))
LOSS_BASE, LOSS_OCC, RECOVER = .002, .1, .2  # Placeholder: maximum-likelihood fit needs the real calibration set.
LATENCY_RANGE = (.05, .09)  # Placeholder: real histogram not measured yet.
CAMERA_OFFSETS = ((.8, 0., .4), (0., .8, .4))  # Placeholder: front and side, relative to the mean reference object position.
CAPSULE_RADIUS = .01  # Placeholder: hand capsules are not specified numerically.
RING = 7  # 3 estimates + 90 ms latency at 30 Hz.
Z_DIM = 6 + 6 + 1 + 1 + 1 + RING * 7 + RING
SURFACE_POINTS = 256


def segment_distance_squared(p1, q1, p2, q2):
    """Closest distance between segments, broadcast over leading dims (Ericson, Real-Time Collision Detection)."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a = (d1 * d1).sum(-1).clamp_min(1e-12)
    e = (d2 * d2).sum(-1).clamp_min(1e-12)
    f = (d2 * r).sum(-1)
    c = (d1 * r).sum(-1)
    b = (d1 * d2).sum(-1)
    denom = (a * e - b * b).clamp_min(1e-12)
    s = ((b * f - c * e) / denom).clamp(0, 1)
    t = (b * s + f) / e
    s = torch.where(t < 0, (-c / a).clamp(0, 1), torch.where(t > 1, ((b - c) / a).clamp(0, 1), s))
    t = t.clamp(0, 1)
    delta = r + d1 * s[..., None] - d2 * t[..., None]
    return (delta * delta).sum(-1)


def object_surface_points(m, seed=280047):
    """Object collision-mesh vertices in the object body frame, subsampled to SURFACE_POINTS."""
    body = m.body("object").id
    verts = []
    for g in np.flatnonzero(m.geom_bodyid == body):
        mesh = m.geom_dataid[g]
        if mesh < 0:
            continue
        adr, num = m.mesh_vertadr[mesh], m.mesh_vertnum[mesh]
        v = torch.as_tensor(np.array(m.mesh_vert[adr:adr + num]), dtype=torch.float32)
        rot = qmatrix(torch.as_tensor(np.array(m.geom_quat[g]), dtype=torch.float32))
        verts.append(v @ rot.T + torch.as_tensor(np.array(m.geom_pos[g]), dtype=torch.float32))
    points = torch.cat(verts).numpy()
    assert len(points) > 0
    rng = np.random.default_rng(seed)
    return points[rng.choice(len(points), SURFACE_POINTS, replace=len(points) < SURFACE_POINTS)]


class Perception:
    """State for every world on this GPU; tasks register their geometry per lane."""

    def __init__(self, n, lanes_total, dev):
        self.n, self.dev = n, dev
        self.surface = torch.zeros(lanes_total, SURFACE_POINTS, 3, device=dev)
        self.cameras = torch.zeros(lanes_total, 2, 3, device=dev)
        self.lanes = torch.zeros(n, dtype=torch.long, device=dev)
        self.geom = None
        self.cur = torch.zeros(n, 287, device=dev)
        self.mask = torch.zeros(n, 2, device=dev)
        # Chains: palm -> link0 -> link1 -> link2 -> tip for each finger. Point order from A1Geometry.points.
        starts, ends = [], []
        for f in range(5):
            chain = [20, 5 + f, 10 + f, 15 + f, f]
            starts += chain[:-1]
            ends += chain[1:]
        self.seg_a = torch.tensor(starts, device=dev)
        self.seg_b = torch.tensor(ends, device=dev)
        self.bias = torch.zeros(n, 6, device=dev)
        self.eps = torch.zeros(n, 6, device=dev)
        self.lost = torch.zeros(n, dtype=torch.bool, device=dev)
        self.latency = torch.zeros(n, device=dev)
        self.cam_phase = torch.zeros(n, device=dev)
        self.time = torch.zeros(n, device=dev)
        self.ring_pose = torch.zeros(n, RING, 7, device=dev)
        self.ring_valid = torch.zeros(n, RING, device=dev)
        self.ring_time = torch.zeros(n, RING, device=dev)
        self.held = torch.zeros(n, 7, device=dev)
        self.est = torch.zeros(n, 3, 7, device=dev)
        self.age = torch.zeros(n, 3, device=dev)
        self.valid = torch.zeros(n, 3, device=dev)
        self.z = torch.zeros(n, Z_DIM, device=dev)
        self.sigma0 = torch.tensor([SIGMA0[0]] * 3 + [SIGMA0[1]] * 3, device=dev, dtype=torch.float32)
        self.bias_std = torch.tensor([BIAS[0]] * 3 + [BIAS[1]] * 3, device=dev, dtype=torch.float32)

    def register(self, lane, world_slice, m, task):
        self.surface[lane] = torch.as_tensor(object_surface_points(m), device=self.dev, dtype=torch.float32)
        center = task.ref[:, 274:277].mean(0)
        self.cameras[lane] = center + torch.tensor(CAMERA_OFFSETS, device=self.dev, dtype=torch.float32)
        self.lanes[world_slice] = lane
        self.mask[world_slice] = task.mask
        self.geom = task.geom  # Only the shared hand kinematics are used here.

    def occlusion(self, s, mask, lanes):
        """Fraction of object surface points whose line of sight hits a hand capsule; smaller of the two cameras."""
        o = s[:, 274:]
        r = qmatrix(o[:, 3:7])
        points = self.geom.points(s)  # [n,2,21,3], object frame.
        a = points[:, :, self.seg_a].flatten(1, 2)[:, None, None]  # [n,1,1,40,3]
        b = points[:, :, self.seg_b].flatten(1, 2)[:, None, None]
        active = mask[:, :, None].expand(-1, -1, 20).flatten(1, 2)[:, None, None]  # [n,1,1,40]
        cam = (r.transpose(-1, -2)[:, None] @ (self.cameras[lanes] - o[:, None, :3])[..., None]).squeeze(-1)  # [n,2,3]
        p1 = cam[:, :, None, None]  # [n,2,1,1,3]
        q1 = self.surface[lanes][:, None, :, None]  # [n,1,256,1,3]
        # One capsule at a time: the all-at-once product is too large for the graph's memory pool.
        blocked = torch.zeros(len(s), 2, SURFACE_POINTS, dtype=torch.bool, device=s.device)
        for j in range(a.shape[3]):
            hit = segment_distance_squared(p1, q1, a[:, :, :, j:j + 1], b[:, :, :, j:j + 1]) < CAPSULE_RADIUS**2
            blocked = blocked | (hit & (active[:, :, :, j:j + 1] > 0)).squeeze(-1)
        return blocked.float().mean(-1).min(-1).values

    def noisy_pose(self, o, eps, bias):
        p = o[:, :3] + bias[:, :3] + eps[:, :3]
        q = qmul(qmul(qexp(eps[:, 3:]), qexp(bias[:, 3:])), o[:, 3:7])
        return torch.cat([p, q], -1)

    def select(self):
        """Latest frames captured no later than t - latency."""
        available = self.ring_time <= (self.time - self.latency)[:, None]
        first = available.float().argmax(1)  # Ring index 0 is the newest frame.
        index = torch.stack([first, first + 1, first + 2], 1).clamp(max=RING - 1)
        self.est.copy_(self.ring_pose.gather(1, index[..., None].expand(-1, -1, 7)))
        self.age.copy_((self.time[:, None] - self.ring_time.gather(1, index)) / DT)
        self.valid.copy_(self.ring_valid.gather(1, index))
        self.z.copy_(torch.cat([self.bias, self.eps, self.lost.float()[:, None], self.latency[:, None], self.cam_phase[:, None], self.ring_pose.flatten(1), self.ring_valid], -1))

    def step(self):
        """One control step; a new camera frame appears when the 30 Hz clock crosses an integer."""
        s = self.cur
        before = torch.floor((self.time + self.cam_phase) * CAMERA_HZ)
        self.time += DT
        frame = torch.floor((self.time + self.cam_phase) * CAMERA_HZ) > before
        occ = self.occlusion(s, self.mask, self.lanes)
        sigma = self.sigma0[None] * (1 + 4 * occ[:, None])
        eps = RHO * self.eps + (1 - RHO**2) ** .5 * sigma * torch.randn_like(self.eps)
        self.eps.copy_(torch.where(frame[:, None], eps, self.eps))
        u = torch.rand_like(occ)
        next_lost = torch.where(self.lost, u >= RECOVER, u < LOSS_BASE + LOSS_OCC * occ)
        self.lost.copy_(torch.where(frame, next_lost, self.lost))
        pose = self.noisy_pose(s[:, 274:], self.eps, self.bias)
        ok = frame & ~self.lost
        self.held.copy_(torch.where(ok[:, None], pose, self.held))
        self.ring_pose.copy_(torch.where(frame[:, None, None], torch.cat([self.held[:, None], self.ring_pose[:, :-1]], 1), self.ring_pose))
        self.ring_valid.copy_(torch.where(frame[:, None], torch.cat([(~self.lost).float()[:, None], self.ring_valid[:, :-1]], 1), self.ring_valid))
        self.ring_time.copy_(torch.where(frame[:, None], torch.cat([self.time[:, None], self.ring_time[:, :-1]], 1), self.ring_time))
        self.select()

    def reset(self, ids, state):
        k = len(ids)
        dev = self.dev
        occ = self.occlusion(state, self.mask[ids], self.lanes[ids])
        self.bias[ids] = self.bias_std[None] * torch.randn(k, 6, device=dev)
        self.eps[ids] = self.sigma0[None] * (1 + 4 * occ[:, None]) * torch.randn(k, 6, device=dev)
        self.lost[ids] = False
        self.latency[ids] = LATENCY_RANGE[0] + (LATENCY_RANGE[1] - LATENCY_RANGE[0]) * torch.rand(k, device=dev)
        self.cam_phase[ids] = torch.rand(k, device=dev) / CAMERA_HZ
        self.time[ids] = 0
        pose = self.noisy_pose(state[:, 274:], self.eps[ids], self.bias[ids])
        self.held[ids] = pose
        self.ring_pose[ids] = pose[:, None].expand(-1, RING, -1)
        self.ring_valid[ids] = 1
        self.ring_time[ids] = -self.latency[ids][:, None]  # The first frame is exactly old enough to be available.
        self.select()  # Refreshes every world; idempotent for those without a new frame.

    def relative(self, wrist_state):
        mask = self.mask
        """Estimates in each active wrist frame, with the legacy scaling, then ages and valid flags."""
        hands = wrist_state[:, :274].reshape(len(wrist_state), 2, H)
        parts = []
        for j in range(3):
            for h in range(2):
                a = hands[:, h]
                rw = qmatrix(a[:, R])
                e = self.est[:, j]
                parts.append(torch.cat([local_vec(e[:, :3] - a[:, P], rw) * 10, mat6(rw.transpose(-1, -2) @ qmatrix(e[:, 3:7]))], -1) * mask[:, h, None])
        parts.append(self.age / 10)
        parts.append(self.valid)
        return torch.cat(parts, -1)
