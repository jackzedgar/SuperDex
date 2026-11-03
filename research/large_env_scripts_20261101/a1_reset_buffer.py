"""DexMimic value-guided reset allocation (arXiv 2610.19089, Sec. III-C, Supp. B.2-B.3, Table S2), one object per task.

From the paper: K=3 slots per phase, reference probability 0.1, survival threshold 0.1, score decay 1e-5,
15-frame bins, 5-bin lookback with lambda 0.8, sampling weight max(v, 0), phase probability f_bar_b / (n_b * sum f_bar).

Choices the paper leaves open or this setup forces:
- beta = 0.1 (paper does not state it); nu_max = G_max * dt = 0.116, the most one step can earn under the plan's reward.
- Slots start with score 0 and hold the reference, so weight 0 falls back to the reference until a real state enters.
- Candidates are kept by per-episode reservoir sampling (8 per world), since survival is only known at episode end.
- Each task owns a fixed number of worlds because every object is a separate physics model, so phase allocation
  operates within a task instead of across all tasks.
"""
import torch

K = 3
ALPHA = .1
C_MIN = .1
DELTA = 1e-5
BIN = 15
LOOKBACK = 5
LAMBDA = .8
BETA = .1
NU_MAX = 5.8 * .02
GAMMA = .99
RESERVOIR = 8


class ValueGuidedReset:
    def __init__(self, env):
        self.e = env
        t = env.task
        self.L = t.length
        dev = env.device
        n, nq, nv, nu = env.n, env.qpos.shape[1], env.qvel.shape[1], env.ctrl.shape[1]
        L = self.L
        # Filled with the phase-aligned reference; unfilled slots keep score 0.
        self.slot_q = t.qpos[:, None, :].expand(L, K, nq).clone()
        self.slot_v = torch.zeros(L, K, device=dev)
        self.slot_dq = t.qvel[:, None, :].expand(L, K, nv).clone()
        self.slot_u = t.qpos[:, None, :nu].expand(L, K, nu).clone()
        self.slot_hist = torch.zeros(L, K, 2, 3, 26, device=dev)
        self.slot_servo = torch.zeros(L, K, 2, 6, device=dev)
        self.slot_real = torch.zeros(L, K, dtype=torch.bool, device=dev)
        self.res_q = torch.zeros(n, RESERVOIR, nq, device=dev)
        self.res_dq = torch.zeros(n, RESERVOIR, nv, device=dev)
        self.res_u = torch.zeros(n, RESERVOIR, nu, device=dev)
        self.res_hist = torch.zeros(n, RESERVOIR, 2, 3, 26, device=dev)
        self.res_servo = torch.zeros(n, RESERVOIR, 2, 6, device=dev)
        self.res_t = torch.zeros(n, RESERVOIR, dtype=torch.long, device=dev)
        self.res_v = torch.zeros(n, RESERVOIR, device=dev)
        self.count = torch.zeros(n, dtype=torch.long, device=dev)
        # Discounted horizon for every number of remaining steps.
        remaining = (L - 1 - torch.arange(L, device=dev)).clamp_min(1).float()
        self.norm = (1 - GAMMA ** remaining) / (1 - GAMMA)
        self.bins = (L - 1 + BIN - 1) // BIN
        self.bin_of = (torch.arange(L, device=dev) // BIN).clamp(max=self.bins - 1)
        self.bin_size = torch.bincount(self.bin_of[:L - 1], minlength=self.bins).clamp_min(1)
        self.f_raw = torch.full((self.bins,), NU_MAX, device=dev)
        self.f_bar = self._lookback(self.f_raw)
        self.bin_sum = torch.zeros(self.bins, device=dev)
        self.bin_cnt = torch.zeros(self.bins, device=dev)
        self.accepted = 0

    def _lookback(self, f):
        out = torch.zeros_like(f)
        for d in range(LOOKBACK):
            if d < len(f):
                out[:len(f) - d] += LAMBDA**d * f[d:]
        return out

    @torch.no_grad()
    def record(self, value):
        """Called before the action is applied; value is the critic score of the current observation."""
        e = self.e
        phase = e.phase
        self.bin_sum.index_add_(0, self.bin_of[phase], value / self.norm[phase])
        self.bin_cnt.index_add_(0, self.bin_of[phase], torch.ones_like(value))
        self.count += 1
        fresh = self.count <= RESERVOIR
        keep = fresh | (torch.rand_like(value) < RESERVOIR / self.count.float())
        slot = torch.where(fresh, self.count - 1, torch.randint(0, RESERVOIR, (e.n,), device=e.device))
        w = keep.nonzero().flatten()
        j = slot[w]
        self.res_q[w, j] = e.qpos[w]
        self.res_dq[w, j] = e.qvel[w]
        self.res_u[w, j] = e.ctrl[w]
        self.res_hist[w, j] = e.history[w]
        self.res_servo[w, j] = e.servo[w]
        self.res_t[w, j] = phase[w]
        self.res_v[w, j] = value[w]

    @torch.no_grad()
    def finalize(self, ended):
        """Candidates enter when they survived more than c_min of the remaining reference and beat the lowest slot."""
        e = self.e
        end_t = e.phase[ended]
        filled = self.count[ended].clamp(max=RESERVOIR)
        valid = torch.arange(RESERVOIR, device=e.device)[None] < filled[:, None]
        t = self.res_t[ended]
        survival = (end_t[:, None] - t).float() / (self.L - 1 - t).clamp_min(1).float()
        accept = valid & (survival > C_MIN) & (t < self.L - 1)
        self.slot_v *= 1 - DELTA
        row, col = accept.nonzero(as_tuple=True)
        if not len(row):
            return
        tt, vv = t[row, col], self.res_v[ended[row], col]
        # One entry per phase per batch: the best candidate competes for the lowest slot.
        best = torch.full((self.L,), -1e9, device=e.device).scatter_reduce(0, tt, vv, "amax", include_self=True)
        low_slot = self.slot_v[tt].argmin(1)
        low_value = self.slot_v[tt, low_slot]
        win = (vv >= best[tt]) & (vv > low_value)
        if not bool(win.any()):
            return
        i, j, tw, sl = ended[row[win]], col[win], tt[win], low_slot[win]
        self.slot_q[tw, sl] = self.res_q[i, j]
        self.slot_dq[tw, sl] = self.res_dq[i, j]
        self.slot_u[tw, sl] = self.res_u[i, j]
        self.slot_hist[tw, sl] = self.res_hist[i, j]
        self.slot_servo[tw, sl] = self.res_servo[i, j]
        self.slot_v[tw, sl] = vv[win]
        self.slot_real[tw, sl] = True
        self.accepted += int(win.sum())

    @torch.no_grad()
    def update_phase(self):
        """After a rollout: f_b = nu_max - mean normalized value; lookback; EMA."""
        seen = self.bin_cnt > 0
        mean = self.bin_sum[seen] / self.bin_cnt[seen]
        self.f_raw[seen] = NU_MAX - mean
        self.f_bar = (1 - BETA) * self.f_bar + BETA * self._lookback(self.f_raw)
        self.bin_sum.zero_()
        self.bin_cnt.zero_()

    @torch.no_grad()
    def sample(self, ids):
        """Returns phases and the state override for the worlds that start from a stored state."""
        e = self.e
        k = len(ids)
        dev = e.device
        self.count[ids] = 0
        b = torch.multinomial(self.f_bar.clamp_min(1e-6), k, replacement=True)
        t = ((b * BIN + (torch.rand(k, device=dev) * self.bin_size[b]).long())).clamp(max=self.L - 2)
        weights = self.slot_v[t].clamp_min(0)
        total = weights.sum(1)
        use = (torch.rand(k, device=dev) >= ALPHA) & (total > 0)
        if not bool(use.any()):
            return t, None
        chosen = torch.multinomial(weights[use], 1).squeeze(1)
        tu = t[use]
        return t, dict(mask=use, qpos=self.slot_q[tu, chosen], qvel=self.slot_dq[tu, chosen], ctrl=self.slot_u[tu, chosen], history=self.slot_hist[tu, chosen], servo=self.slot_servo[tu, chosen])

    def stats(self):
        return dict(real_slots=float(self.slot_real.float().mean()), accepted=self.accepted, mean_score=float(self.slot_v.mean()), f_bar_spread=float(self.f_bar.max() / self.f_bar.clamp_min(1e-6).min()))

    def state_dict(self):
        return {k: getattr(self, k).cpu() for k in ["slot_q", "slot_dq", "slot_u", "slot_hist", "slot_servo", "slot_v", "slot_real", "f_raw", "f_bar"]}

    def load_state_dict(self, state):
        for k, v in state.items():
            getattr(self, k).copy_(v.to(self.e.device))
