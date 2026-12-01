"""B2: PPO-Sim + failure-rate start sampling (BeyondMimic's adaptive sampling), with the same interface and the same
phase bins as the registered DexMimic value-guided allocation (a1_reset_buffer.ValueGuidedReset, B3), so B2 vs B3 differs
only in the signal (failure rate vs value) and in B3's stored-state slots; B2 always starts from the reference state.

Per task: 15-frame bins; the hazard of each bin = failures in the bin / controls spent in it over one rollout; an EMA
(beta 0.1, as B3) of the hazard; BeyondMimic's look-ahead kernel (a bin is sampled more when the failures come within the
next bins: 5-bin lookback, lambda 0.8, as B3); sampling probability mixed with a uniform floor (BeyondMimic: 0.1).
Start phase uniform within the drawn bin.
"""
import torch

from a1_reset_buffer import BIN, LOOKBACK, LAMBDA, BETA

UNIFORM = .1


class FailureRateReset:
    def __init__(self, env):
        self.e = env
        L = self.L = env.task.length
        dev = env.device
        self.bins = (L - 1 + BIN - 1) // BIN
        self.bin_of = (torch.arange(L, device=dev) // BIN).clamp(max=self.bins - 1)
        self.bin_size = torch.bincount(self.bin_of[:L - 1], minlength=self.bins).clamp_min(1)
        self.h = torch.zeros(self.bins, device=dev)  # EMA hazard
        self.p = torch.full((self.bins,), 1. / self.bins, device=dev)
        self.visits = torch.zeros(self.bins, device=dev)
        self.fails = torch.zeros(self.bins, device=dev)
        self.updates = 0

    def _lookback(self, f):
        out = torch.zeros_like(f)
        for d in range(LOOKBACK):
            if d < len(f):
                out[:len(f) - d] += LAMBDA**d * f[d:]
        return out

    @torch.no_grad()
    def record(self, value):
        self.visits.index_add_(0, self.bin_of[self.e.phase], torch.ones_like(value))

    @torch.no_grad()
    def finalize(self, ended):
        failed = self.e.info["failure"][ended]
        if bool(failed.any()):
            self.fails.index_add_(0, self.bin_of[self.e.phase[ended][failed]], torch.ones(int(failed.sum()), device=self.e.device))

    @torch.no_grad()
    def update_phase(self):
        seen = self.visits > 0
        rate = torch.zeros_like(self.h)
        rate[seen] = self.fails[seen] / self.visits[seen]
        self.h[seen] = (1 - BETA) * self.h[seen] + BETA * rate[seen]
        k = self._lookback(self.h)
        self.p = (1 - UNIFORM) * k / k.sum() + UNIFORM / self.bins if float(k.sum()) > 0 else torch.full_like(self.h, 1. / self.bins)
        self.visits.zero_()
        self.fails.zero_()
        self.updates += 1

    @torch.no_grad()
    def sample(self, ids):
        k = len(ids)
        b = torch.multinomial(self.p, k, replacement=True)
        t = (b * BIN + (torch.rand(k, device=self.e.device) * self.bin_size[b]).long()).clamp(max=self.L - 2)
        return t, None

    def stats(self):
        return dict(updates=self.updates, p_spread=float(self.p.max() / self.p.min()), hazard_max=float(self.h.max()), hazard_mean=float(self.h.mean()))

    def state_dict(self):
        return dict(h=self.h.cpu(), p=self.p.cpu())

    def load_state_dict(self, state):
        for k, v in state.items():
            getattr(self, k).copy_(v.to(self.e.device))
