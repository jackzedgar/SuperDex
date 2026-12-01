"""Stage 2: SuperDex closed loop on Probe-12, one RTX 2080 Ti per run (execution order, stage 2).

Three-stage loop of the algorithm page (Algorithm 1), scaled to 11 GB as the plan's stage-2 note allows:
  1. simulation: deterministic actor plus collection noise N(0, 0.1^2) in the PDF-aligned batched environment
     (perception channel C_zeta, document reward); resets from the stage-0 settling anchors with the plan's
     start distribution (50 % uniform, 40 % softmax(-25 G/Gmax), 10 % memory, cap 5x uniform share);
  2. world model: k = 8 autoregressive windows, object-stratified, gradient accumulation, Adam 2e-4;
  3. policy: frozen world model, H = 32 imagination through C_zeta, analytic reward and soft survival,
     critic bootstrap, critic takeover (chi = 3; inf = SuperMimic), action-row clipping, then critic GAE fit.
Recorded deviations: per-task world allocation (each object is a separate physics model) so the bin
distribution is renormalized within a task; bins without an anchor start from the raw reference frame;
replay of the policy's own fresh proprioceptive noise instead of bit-exact reconstruction;
world-model normalization fitted once after warm-up; buffer 500 controls per environment.
--alpha-mix (stage-2 fallback, algorithm page): imagination injects the collection noise; the zeroth-order gradient is
the clipped-ratio likelihood-ratio estimate on logged H-control simulator windows (same reward, soft survival and
critic bootstrap); per contact stratum (from the reference fingertip SDF: free, contact, switch within 8 controls)
alpha_k = V_Z / (V_Z + V_F + b_k^2) in [0.1, 1], with variances from split halves and the bias from paired windows,
re-estimated every --alpha-every iterations.

Usage: s2_superdex.py --run NAME --seed S [--chi 3|inf] [--no-shaping] [--alpha-mix] [--wm W0|W1] [--iterations N]
"""
import argparse
import copy
import threading
import json
import math
import os
import signal
import sys
import time
from pathlib import Path

import s1_patches  # noqa: F401

_HIST = next((int(sys.argv[i + 1]) for i, x in enumerate(sys.argv[:-1]) if x == "--obs-history"), 3)
if _HIST not in (1, 3):  # Stage 4 E6: T-frame observation history (rewrites the registered 3-frame modules before their import)
    sys.path.insert(0, str(Path(os.environ["SUPERDEX_ROOT"]) / "stage4_20261119"))
    import s4_hist
    s4_hist.install(_HIST)


def _task_ids(path):
    try:
        t = json.loads(Path(path if os.path.isabs(path) else Path(os.environ["SUPERDEX_ROOT"]) / path).read_text())
    except Exception:
        return []
    return [r["task_id"] for r in t["tasks"]] if isinstance(t, dict) and "tasks" in t else (t if isinstance(t, list) else [])


_TASKS_ARG = next((sys.argv[i + 1] for i, x in enumerate(sys.argv[:-1]) if x == "--tasks"), "")
_E8_HANDS = {t.split("__e8")[1] for t in _task_ids(_TASKS_ARG) if "__e8" in t} if _TASKS_ARG else set()
assert len(_E8_HANDS) <= 1, "one hand per run"
E8_HAND = next(iter(_E8_HANDS), None)
if E8_HAND:  # Stage 4 E8: another hand (its kinematics for TaskTensors; installed before the registered imports)
    sys.path.insert(0, str(Path(os.environ["SUPERDEX_ROOT"]) / "stage4_20261119"))
    import s4_e8
    s4_e8.install(E8_HAND)

R = Path(os.environ["SUPERDEX_ROOT"])

import numpy as np
import torch
import warp as wp

import a1_policy
import a1_perception
from a1_state import encode, delta_between, encode_dynamics, DELTA, DYNAMICS, w2_delta_between
import a1_state
from a1_batched_env import shared_wp_stream
from a1_world_model import A1WorldModel, StreamingMoments, common_features, control_context, COMMON_INPUT
from a1_window_pool import load_model_state
from a1_geometry import A1Geometry
from train_large_ppo import Pool, DocumentPolicy
if os.environ.get("S4_STREAMS"):  # Stage 4 (2026-11-19): opt-in concurrent task physics (stage4_20261119/s4_streams.py)
    sys.path.insert(0, str(R / "stage4_20261119"))
    import s4_streams
    s4_streams.install(Pool)
from a1_policy import policy_inputs, OBS_DIM, GOAL_DIM
from a1_policy_legacy import OFFSETS
from s2_imagine import T_HIST, LaneTables, PerceptionZ, actor_inputs, clip_action_rows, critic_input, proprio_noise, soft_survival, takeover, GAMMA, LAMBDA

STOP = False
BIN, LOOK = 25, 100
RING_T = 48  # controls of actor inputs kept for the zeroth-order gradient (alpha mixing)
G_MAX = 5.8 * .02


def halt(*_):
    global STOP
    STOP = True


# Perception occlusion of the last full-batch step, readable after the captured perception graph replays.
_orig_init, _orig_occ = a1_perception.Perception.__init__, a1_perception.Perception.occlusion


def _init(self, n, lanes_total, dev):
    _orig_init(self, n, lanes_total, dev)
    self.occ_buf = torch.zeros(n, device=dev)


def _occlusion(self, s, mask, lanes):
    occ = _orig_occ(self, s, mask, lanes)
    if occ.shape[0] == self.n:
        self.occ_buf.copy_(occ)
    return occ


a1_perception.Perception.__init__, a1_perception.Perception.occlusion = _init, _occlusion


class StartDistribution:
    """Per-task bins, settling anchors, return EMA, memory and the capped mixture (plan, start distribution)."""

    def __init__(self, envs, anchor_dir, raw_frac=0., start0_frac=0., all_bins=False, scheme="ours"):
        self.scheme = scheme  # Stage 4 E5: "ours" (capped mixture), "uniform" (uniform over bins, anchors), "nocap" (no probability cap)
        self.raw_frac, self.start0_frac = raw_frac, start0_frac  # eval-like starts: raw reference frames, and frame 0
        self.all_bins = all_bins  # low-return focus and memory over every bin (unanchored bins reset from the raw reference)
        self.lanes = []
        for e in envs:
            a = dict(np.load(anchor_dir / f"{e.task.meta['task_id']}.npz"))
            d = dict(bins=torch.as_tensor(a["bins"], device="cuda"), anchored=torch.as_tensor(a["anchored"], device="cuda"), frame=torch.as_tensor(a["frame"], device="cuda").long(),
                     **{k: torch.as_tensor(a[k], device="cuda") for k in ("qpos", "qvel", "ctrl", "history", "servo")})
            nb = len(a["bins"])
            d["G"] = torch.zeros(nb, device="cuda")
            d["visited"] = torch.zeros(nb, dtype=torch.bool, device="cuda")
            d["focus"] = torch.ones_like(d["anchored"]) if all_bins else d["anchored"]
            d["mu"] = torch.where(d["focus"], 1., 0.) / max(int(d["focus"].sum()), 1)
            d["visits"] = torch.zeros(nb, device="cuda")
            d["fr_vis"], d["fr_fail"], d["fr_h"] = torch.zeros(nb, device="cuda"), torch.zeros(nb, device="cuda"), torch.zeros(nb, device="cuda")
            self.lanes.append(d)

    def q(self, d):
        logits = torch.where(d["focus"], -25 * d["G"] / G_MAX, torch.full_like(d["G"], -1e9))
        return torch.softmax(logits, 0) if bool(d["focus"].any()) else torch.zeros_like(d["G"])

    def p(self, d):
        nb = len(d["G"])
        if self.scheme == "uniform":
            return torch.full_like(d["G"], 1. / nb)
        if self.scheme == "failure_rate":  # BeyondMimic: hazard EMA per bin, 5-bin look-ahead kernel (lambda 0.8), uniform floor 0.1
            k = torch.zeros_like(d["fr_h"])
            for j in range(min(5, nb)):  # 2026-11-26: a task with < 5 bins made nb - j negative (k[:-1] vs an empty slice)
                k[:nb - j] += .8 ** j * d["fr_h"][j:]
            return .9 * k / k.sum() + .1 / nb if float(k.sum()) > 0 else torch.full_like(k, 1. / nb)
        tilde = .5 / nb + torch.where(d["focus"], .4 * self.q(d) + .1 * d["mu"], torch.zeros_like(d["G"]))
        tilde = tilde / tilde.sum()
        if self.scheme == "nocap":
            return tilde
        cap = 5. / nb
        lo, hi = 1., 1. / max(float(tilde.min()), 1e-9)
        for _ in range(50):  # lambda >= 1 with sum(min(cap, lambda p)) = 1
            mid = (lo + hi) / 2
            if float(torch.minimum(torch.full_like(tilde, cap), mid * tilde).sum()) < 1:
                lo = mid
            else:
                hi = mid
        p = torch.minimum(torch.full_like(tilde, cap), hi * tilde)
        return p / p.sum()

    def sample(self, lane, k):
        d = self.lanes[lane]
        if "p" not in d:
            d["p"] = self.p(d)
        b = torch.multinomial(d["p"], k, replacement=True)
        anchored = d["anchored"][b]
        if self.raw_frac > 0 or self.start0_frac > 0:
            forced = torch.rand(k, device="cuda") < self.start0_frac  # the evaluation protocol's start: raw first reference frame
            b = torch.where(forced, torch.zeros_like(b), b)
            raw = forced | (torch.rand(k, device="cuda") < self.raw_frac)
            anchored = d["anchored"][b] & ~raw
        phase = torch.where(anchored, d["frame"][b], d["bins"][b])
        override = dict(mask=anchored, **{key: d[key][b[anchored]] for key in ("qpos", "qvel", "ctrl", "history", "servo")})
        d["visits"].index_add_(0, b, torch.ones(k, device="cuda"))
        return b, phase, override

    def record(self, lane, bins, nu):
        d = self.lanes[lane]
        first = ~d["visited"][bins]
        d["G"][bins] = torch.where(first, nu, .9 * d["G"][bins] + .1 * nu)
        d["visited"][bins] = True

    def failure_counts(self, lane, phase, failed):
        """E5 failure-rate scheme: controls spent and failures per bin (phase -> bin by the bin start frames)."""
        d = self.lanes[lane]
        b = (torch.searchsorted(d["bins"].long().contiguous(), phase.long().contiguous(), right=True) - 1).clamp(0, len(d["bins"]) - 1)
        d["fr_vis"].index_add_(0, b, torch.ones_like(phase, dtype=torch.float32))
        d["fr_fail"].index_add_(0, b, failed.float())

    def tick(self):
        """Once per iteration: memory update and the cached capped mixture used for resets and imagination."""
        if self.scheme == "failure_rate":
            for d in self.lanes:
                seen = d["fr_vis"] > 0
                d["fr_h"] = torch.where(seen, .9 * d["fr_h"] + .1 * d["fr_fail"] / d["fr_vis"].clamp_min(1), d["fr_h"])
                d["fr_vis"].zero_()
                d["fr_fail"].zero_()
        for d in self.lanes:
            d["mu"] = (1 - 1e-3) * d["mu"] + 1e-3 * self.q(d)
            d["p"] = self.p(d)

    def state(self):
        return [{k: v.cpu() for k, v in d.items() if k in ("G", "visited", "mu", "visits")} for d in self.lanes]


class SuperDexPool(Pool):
    starts = None

    def reset(self, i, ids):
        if self.starts is None:
            return super().reset(i, ids)
        e = self.envs[i]
        k = len(ids)
        ctx = torch.as_tensor(self.rng.integers(0, e.n_train_contexts, size=k), device="cuda")
        if getattr(self, "vg", None) is not None:  # E5: DexMimic value-guided reset allocation (registered ValueGuidedReset)
            phase, override = self.vg[i].sample(ids)
            e.reset_worlds(ids, phase, ctx, override)
            b = torch.zeros(k, dtype=torch.long, device="cuda")
        else:
            b, phase, override = self.starts.sample(i, k)
            e.reset_worlds(ids, phase, ctx, override)
        g = ids + e.offset
        self.track_bin[g] = b
        self.track_t0[g] = phase
        self.track_h[g] = 0
        self.track_acc[g] = 0
        self.track_open[g] = True
        self.k[g] = 0
        self.ep[g] = self.next_ep + torch.arange(k, device="cuda")
        self.next_ep += k


class Buffer:
    """Per-environment rings of 500 controls; one slot is (s_t, a_t, u_t, s_t+1) plus what imagination restarts need."""

    def __init__(self, n, T, ring_worlds=None):
        dev = "cuda"
        self.n, self.T, self.ptr, self.filled, self.count = n, T, 0, 0, 0
        self.ptr_t = torch.zeros((), dtype=torch.long, device=dev)  # read by captured graphs
        self.s = torch.zeros(n, T, 287, device=dev)
        self.s_next = torch.zeros(n, T, 287, device=dev)
        self.a = torch.zeros(n, T, 52, device=dev)
        self.u = torch.zeros(n, T, 52, device=dev)
        self.phase = torch.zeros(n, T, dtype=torch.long, device=dev)
        self.k = torch.zeros(n, T, dtype=torch.long, device=dev)
        self.ep = torch.full((n, T), -1, dtype=torch.long, device=dev)
        self.ctx = torch.zeros(n, T, dtype=torch.long, device=dev)
        self.pz = torch.zeros(n, T, PerceptionZ.WIDTH, device=dev)
        self.occ_next = torch.zeros(n, T, device=dev)
        if ring_worlds is not None:  # actor inputs and pre-clamp actions of the last RING_T controls, for a subset of worlds
            nz = len(ring_worlds)
            self.zw = ring_worlds
            self.z_obs = torch.zeros(nz, RING_T, OBS_DIM, device=dev)
            self.z_goal = torch.zeros(nz, RING_T, GOAL_DIM, device=dev)
            self.z_araw = torch.zeros(nz, RING_T, 52, device=dev)
            self.z_logp = torch.zeros(nz, RING_T, device=dev)

    def add(self, ring=None, **x):
        j = self.ptr
        for k, v in x.items():
            getattr(self, k)[:, j] = v
        if ring is not None:
            r = self.count % RING_T
            for k, v in ring.items():
                getattr(self, "z_" + k)[:, r] = v[self.zw]
        self.count += 1
        self.ptr = (j + 1) % self.T
        self.ptr_t.fill_(self.ptr)
        self.filled = min(self.filled + 1, self.T)

    def age(self, j):
        return (self.ptr - 1 - j) % self.T

    def rel(self, w, j, d):
        return w, (j + d) % self.T

    def windows(self, n, k, lanes_of_world, per_task, rng):
        """Object-stratified k-step windows inside one episode: lane uniform, then world and slot uniform."""
        lanes = int(lanes_of_world.max()) + 1
        out_w, out_j = [], []
        need = n
        while need > 0:
            m = need * 3
            lane = torch.randint(0, lanes, (m,), device="cuda")
            w = lane * per_task + torch.randint(0, per_task, (m,), device="cuda")
            j = (self.ptr - 1 - k - torch.randint(0, max(self.filled - k - 8, 1), (m,), device="cuda")) % self.T  # 8-slot margin: the simulation thread overwrites the oldest slots
            last = (j + k - 1) % self.T
            ok = (self.ep[w, j] >= 0) & (self.ep[w, last] == self.ep[w, j]) & (self.k[w, last] == self.k[w, j] + k - 1)
            out_w.append(w[ok][:need])
            out_j.append(j[ok][:need])
            need -= int(ok.sum().clamp(max=need))
        return torch.cat(out_w)[:n], torch.cat(out_j)[:n]


def w2_superdex(cls):
    """Stage 4 (2026-11-21, G1 fix round 3 -> SuperDex): the W2 world model (A1WorldModel kind W2: contact acceleration F/m and
    I^-1 tau, Newton-Euler about the COM with the context mass / COM / inertia and gravity, velocity-integrated pose plus a
    learned residual) inside SuperDex. Same function as A1WorldModel.forward for W2; the only differences are numerical and
    bookkeeping: the object integration always runs in fp32 (under --wm-bf16 only the MLP and the base composition see
    autocast), and the buffer increment_std keeps the W0 per-control increment spread, which IncrementLoss (--wm-loss huber /
    mse) uses as its object scale (delta_std now holds the W2 output spread).
    2026-11-23 (E6 with W2 as the method's world model): --wm-code zero / --wm-phys zero set the normalized geometry code
    (BPS, last 128 inputs) / object physics context (the 12 inputs before it) of the network input to the training mean, as
    stage3_20261107/s3_models.s3_forward does. Network input only: the Newton-Euler integration keeps the context mass, COM
    and inertia, which W2 needs by construction."""
    code, phys = getattr(cls, "code_mode", None), getattr(cls, "phys_mode", None)
    assert code in (None, "zero") and phys in (None, "zero"), "W2: only the zero object-code / physics ablations"
    lo = COMMON_INPUT - (140 if phys == "zero" else 128)
    hi = COMMON_INPUT if code == "zero" else COMMON_INPUT - 128

    class W2SuperDex(cls):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            assert self.kind == "W2"
            self.register_buffer("increment_std", torch.ones(DELTA))

        def forward(self, s, u, mask, context, object_id):
            x = (common_features(s, u, mask, context) - self.input_mean) / self.input_std
            if code or phys:
                x = torch.cat([x[..., :lo], torch.zeros_like(x[..., lo:hi]), x[..., hi:]], -1)
            delta = self.net(x) * self.delta_std + self.delta_mean
            delay, tau, offset = control_context(context)
            out = a1_state.compose(s, delta, u, mask, delay, tau, offset)
            with torch.autocast("cuda", enabled=False):
                frame, _ = a1_state.yaw_frame(s.float(), mask.float())
                obj = a1_state.w2_object(s[..., 274:].float(), delta[..., 104:].float(), frame, context.float())
            return torch.cat([out[..., :274], obj.to(out.dtype)], -1)

    W2SuperDex.__name__ = f"{cls.__name__}_W2SuperDex"
    return W2SuperDex


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--wm", choices=["W0", "W1", "W2"], default="W1", help="W2 (Stage 4 G1 round 3): contact-wrench object head + Newton-Euler "
                   "integration (a1_state.w2_object); see w2_superdex.")
    p.add_argument("--chi", type=float, default=3.)
    p.add_argument("--no-shaping", action="store_true", help="Ablation: single-scale kernels and no SDF contact term in the imagined objective.")
    p.add_argument("--alpha-mix", action="store_true", help="Fallback: simulation-anchored alpha mixing of first- and zeroth-order gradients.")
    p.add_argument("--alpha-every", type=int, default=50, help="Iterations between paired bias and variance estimates for alpha.")
    p.add_argument("--zog-starts", type=int, default=1024, help="Logged H-control simulator windows per iteration for the zeroth-order gradient.")
    p.add_argument("--worlds-per-task", type=int, default=96)
    p.add_argument("--buffer", type=int, default=500)
    p.add_argument("--njmax", type=int, default=512, help="Constraint capacity per world (observed maximum ~150).")
    p.add_argument("--imagine", type=int, default=1024)
    p.add_argument("--horizon", type=int, default=32)
    p.add_argument("--wm-micro", type=int, default=10)
    p.add_argument("--wm-batch", type=int, default=512)
    p.add_argument("--wm-steps", type=int, default=1, help="Separate Adam steps per iteration over the --wm-micro batches, split evenly "
                   "(1: one step on their accumulated gradient, the plan's reading of SuperMimic's \"10 batches of 2048 windows\"; "
                   "10: one step per batch, as the public SuperMimic ports do).")
    p.add_argument("--sim-steps", type=float, default=2.5, help="Controls per environment per iteration (update-to-data 0.4).")
    p.add_argument("--warmup", type=int, default=40, help="Controls per environment before learning starts.")
    p.add_argument("--iterations", type=int, default=20000, help="Learning-rate schedule budget.")
    p.add_argument("--max-seconds", type=float, default=86400)
    p.add_argument("--max-gpu-hours", type=float, default=0, help="Stop when training time (evaluation excluded) reaches this.")
    p.add_argument("--eval-every", type=int, default=500, help="0 disables evaluation (timing runs).")
    p.add_argument("--anchors", default="runs/stage012_20261103/s0_anchors")
    p.add_argument("--resume", default="")
    p.add_argument("--no-tf32", action="store_true", help="Keep FP32 matmuls in the captured learning graphs (simulation is always FP32).")
    p.add_argument("--serial", action="store_true", help="Run simulation and learning in turn instead of concurrently.")
    p.add_argument("--wm-offline", default="", help="Stage-1 frozen manifest: its train-split reference-replay windows are loaded on the "
                   "GPU for extra world-model steps (s2_offline.py); development and test windows are never read.")
    p.add_argument("--wm-offline-steps", type=int, default=0, help="Offline world-model Adam steps per iteration (batch --wm-batch), after "
                   "the online ones; needs --wm-graph-step.")
    p.add_argument("--raw-start-frac", type=float, default=0., help="Fraction of simulation resets from the raw reference frame of the "
                   "sampled bin instead of its settling anchor (PPO-Sim resets from raw reference states).")
    p.add_argument("--start0-frac", type=float, default=0., help="Fraction of simulation resets forced to the raw first reference frame, "
                   "the evaluation protocol's start.")
    p.add_argument("--policy-steps", type=int, default=1, help="Policy (and critic) updates per iteration, each on fresh imagination "
                   "starts (SuperMimic: 1). The simulation runs concurrently, so extra updates are cheap while it is the bottleneck.")
    p.add_argument("--policy-update", choices=["bptt", "ppo"], default="bptt", help="bptt: SuperDex (gradient through the world model); "
                   "ppo: the plan's PPO-WM quadrant (B4), PPO-Sim's clipped update on imagined rollouts of the stochastic actor, no "
                   "gradient through the world model.")
    p.add_argument("--ppo-imagine", type=int, default=4096, help="Imagined rollouts per PPO-WM update (H steps each).")
    p.add_argument("--collect-noise", type=float, default=.1, help="Std of the Gaussian action noise added to the actor in simulation "
                   "collection (SuperMimic and the plan: 0.1).")
    p.add_argument("--object-weight", type=float, default=1., help="Multiply the four object-tracking reward terms (position, orientation, "
                   "linear and angular velocity) by this factor in the imagined objective and its critic targets; the simulator "
                   "reward, evaluation and success criteria are unchanged. Counters BPTT's bias toward the directly actuated hand terms.")
    p.add_argument("--imagine-noise", type=float, default=0., help="Gaussian action noise (reparameterized) added to the actor's mean "
                   "action in imagination, so BPTT follows the gradient of a smoothed objective (0: deterministic, SuperMimic).")
    p.add_argument("--wm-k", type=int, default=8, help="Autoregressive window length of the world-model loss (SuperMimic: 8); online "
                   "and offline windows alike.")
    p.add_argument("--wm-width", type=int, default=2048, help="Hidden width of the world-model MLP (SuperMimic: 2048).")
    p.add_argument("--tasks", default="", help="Task list (JSON list of task ids, or a manifest with tasks / dataset_tasks); default Probe-12 (stage012_20261103/probe12.json).")
    p.add_argument("--wm-gate", action="store_true", help="Stage 3 object gate: an extra world-model output gates the object increment by a sigmoid, so a "
                   "resting object can stay exactly still (stage3_20261107/s3_models.ObjectGate).")
    p.add_argument("--wm-loss", choices=["registered", "huber", "mse"], default="registered", help="huber / mse: Stage 3's increment-scaled object loss "
                   "(object pose errors per control-increment scale instead of the data-set spread; s3_models.IncrementLoss).")
    p.add_argument("--init-from", default="", help="Stage 4 (E4 fine-tuning): start the policy (actor and critic) and the world model "
                   "(weights and normalization, no refit) from a SuperDex checkpoint of another run, e.g. on other tasks; optimizers, EMA and "
                   "start distribution start fresh.")
    p.add_argument("--freeze-wm", action="store_true", help="Stage 4 (E4 policy-only fine-tuning): no world-model updates (online or "
                   "offline); use with --init-from.")
    p.add_argument("--no-critic", action="store_true", help="Stage 4 E6: the actor objective is the H-step imagined return without the "
                   "critic bootstrap at H (the critic is still fitted, only for logging).")
    p.add_argument("--switch-truncate", action="store_true", help="Stage 4 E6 (the plan's original design): stop the gradient through the "
                   "imagined state wherever a fingertip's contact status (analytic object SDF < 5 mm) changes between consecutive steps.")
    p.add_argument("--perception", choices=["registered", "clean", "iid", "nolatency"], default="registered", help="Stage 4 E6 perception channel "
                   "(simulation and imagination alike): clean = the true object pose every control (no noise, bias, dropout or latency); "
                   "iid = i.i.d. Gaussian noise of the registered per-frame size every control (no correlation, bias, dropout or latency); "
                   "nolatency (E12 'no delay modelling') = the registered channel without perception latency, and no actuator command "
                   "delay (wrist and finger delay 0 in every drawn physical context).")
    p.add_argument("--start-scheme", choices=["ours", "uniform", "nocap", "failure_rate", "value_guided"], default="ours", help="Stage 4 E5 start distribution: ours = "
                   "capped mixture (uniform 0.5 + low-return focus 0.4 + memory 0.1, cap 5x the uniform share); uniform = uniform bins "
                   "with settling anchors; nocap = the same mixture without the cap (SuperMimic's original return reset); failure_rate = BeyondMimic failure-rate "
                   "sampling (as B2) with settling anchors.")
    p.add_argument("--goal-object", action="store_true", help="Stage 4 E11: object-trajectory-only interface. The goal keeps its layout, but "
                   "each future frame carries only the reference object pose relative to the robot's current wrist; wrist pose, finger joints "
                   "and fingertip SDF of the hand reference are zero (valid flags, hand mask, BPS code and time are kept).")
    p.add_argument("--object-only-task", action="store_true", help="Stage 4 E11: imagined reward = object terms + smoothness and joint-limit "
                   "terms; termination and soft survival ignore the wrist error (simulation and imagination alike).")
    p.add_argument("--distill-from", default="", help="Stage 4 E11 distillation: instead of BPTT, the (object-goal) actor matches the mean "
                   "action of this SuperDex checkpoint's actor (full reference goal, debiased EMA) on buffer states (MSE over active hands).")
    p.add_argument("--reinit-encoder", action="store_true", help="Stage 4 E11: after --init-from, start the goal encoder from fresh weights.")
    p.add_argument("--decoder-rule", choices=["train", "freeze", "anchor"], default="train", help="Stage 4 E11 decoder update: freeze (stop "
                   "gradient), or anchor (decoder gradient x 0.1 plus a pull 1e-2 (theta - theta_ema) toward its EMA, decay 0.999).")
    p.add_argument("--reward", choices=["registered", "dexmimic"], default="registered", help="Stage 4 E6 reward ablation: "
                   "dexmimic = DexMimic's 19-term reward (paper Table S1, stage4_20261119/s4_reward_dm.py) in the simulator and in "
                   "imagination; termination and metrics unchanged. Use with --object-weight 1.")
    p.add_argument("--obs-history", type=int, choices=[1, 3, 10], default=3, help="Stage 4 E6: observation history in frames; 1 zeroes the two "
                   "older hand and object frames of the registered 3-frame observation (simulation and imagination alike); 10 "
                   "rebuilds the observation, shared histories and perception ring for 10 frames (stage4_20261119/s4_hist.py, "
                   "installed before the registered imports).")
    p.add_argument("--dynamics", choices=["wm", "mjx"], default="wm", help="Stage 4 B6: mjx = SHAC through the differentiable simulator: the "
                   "imagined step is ten MJX substeps of the task's registered compiled model with the row's physical context "
                   "(stage4_20261119/s4_b6_mjx.py) instead of the world model; everything else is unchanged. Implies --freeze-wm, "
                   "no world-model pretraining, eager imagination, and an equal number of imagined starts per task.")
    p.add_argument("--wm-depth", type=int, default=3, help="Hidden layers of the world-model MLP (Stage 4: 4 = G3's 4x4096 capacity, stage3_20261107/s3_models.with_depth).")
    p.add_argument("--wm-film", action="store_true", help="Stage 4 E6: W1 + FiLM world model (stage3_20261107/s3_models.FiLMWorldModel).")
    p.add_argument("--wm-code", choices=["zero", "drop"], default=None, help="Stage 4 E6: remove (zero) or drop out the object geometry code (BPS) in the world-model input.")
    p.add_argument("--wm-phys", choices=["zero", "noise"], default=None, help="Stage 4 E6: remove the object physics context from the world-model input (physics not in xi).")
    p.add_argument("--wm-contact-gate", action="store_true", help="Stage 4 E6 (W2 principle): object gate x contact gate (no hand near a still object -> zero increment); needs --wm W1.")
    p.add_argument("--wm-init", default="", help="Start the world model (weights, normalization, Adam state) from a stage-1 checkpoint of the "
                   "same kind instead of from scratch; its normalization is kept (no refit after warm-up).")
    p.add_argument("--wm-pretrain", type=int, default=0, help="World-model-only iterations before the policy learns (simulation keeps "
                   "collecting with the initial policy); they count as iterations and GPU time, and the policy schedule starts after them.")
    p.add_argument("--pretrain-sim-steps", type=float, default=None, help="Controls per environment per iteration during the "
                   "--wm-pretrain iterations (default --sim-steps).")
    p.add_argument("--actor-lambda", type=float, default=1., help="Actor objective: lambda-return over the H imagined steps with critic "
                   "bootstraps at every step (Dreamer-style); 1 = the H-step return with the bootstrap at H only.")
    p.add_argument("--policy-lr", type=float, default=2e-4, help="Peak learning rate of the actor and critic (cosine schedule after the WM-only iterations).")
    p.add_argument("--eval-only", action="store_true", help="With --resume: evaluate at the resumed iteration, write the record, exit.")
    p.add_argument("--eval-start", choices=["raw", "anchor"], default="raw", help="Evaluation reset: the protocol's raw first frame, or "
                   "(diagnostic) bin 0's settled anchor wherever bin 0 has one.")
    p.add_argument("--wm-bf16", action="store_true", help="bf16 autocast in the world model's training steps (online and offline); "
                   "bench_wm.py: wide step kernel time -32 %%, gradient rel. difference 1 %%.")
    p.add_argument("--q-all-bins", action="store_true", help="Start distribution: the low-return focus q and the memory mu cover every "
                   "bin, not only anchored ones (an unanchored bin resets from its raw reference frame, as PPO-Sim does).")
    p.add_argument("--policy-ema-warmup", action="store_true", help="EMA decay min(--policy-ema, (1 + t) / (10 + t)) after t updates.")
    p.add_argument("--policy-ema", type=float, default=0., help="Evaluate an exponential moving average of the actor weights with this "
                   "decay (0: the raw actor); collection always uses the raw actor.")
    p.add_argument("--compile", action="store_true", help="torch.compile (inductor) the world-model rollout loss and the imagined "
                   "world-model step before graph capture (same math; ~3.7x faster world-model updates on the A100). Needs Python headers "
                   "for Triton (CPATH on 1202a).")
    p.add_argument("--compile-imagine", action="store_true", help="Also torch.compile the deterministic per-step pieces of imagination "
                   "(actor observation and mean action, commands, reward); perception noise stays eager.")
    p.add_argument("--compile-mode", default=None, help="torch.compile mode for every compiled piece, e.g. max-autotune-no-cudagraphs "
                   "(inductor GEMM autotuning; the CUDA graphs are captured here). Default: inductor's default mode.")
    p.add_argument("--check-compile", action="store_true", help="After warm-up: compare the imagined objective and actor gradient of the "
                   "eager and the compiled imagination on the same starts and noise, write check_compile.json, and exit.")
    p.add_argument("--wm-graph-step", action="store_true", help="Capture gradient clipping and the (capturable) Adam step in the world-"
                   "model graph, so each world-model step is one replay with no host synchronization; a nonfinite gradient becomes a zero "
                   "gradient instead of a skipped step.")
    p.add_argument("--profile-warmup", action="store_true", help="Profile the first eager warm-up call of each learning phase (CUDA kernel "
                   "time by op) into profile_<phase>.txt in the run directory; training then continues unchanged.")
    p.add_argument("--host-tables", action="store_true", help="Stage 4 E2-all (1,425 tasks): each task's DR field / context tables "
                   "and the offline pool's state / request arrays in pinned host memory, read by the GPU over PCIe (zero-copy, same "
                   "values; ~32 GB less device memory at 1,425 tasks, where the run otherwise exceeds the 72 GB card).")
    a = p.parse_args()
    if a.host_tables:
        import a1_batched_env
        a1_batched_env.HOST_TABLES = True
    if a.goal_object or a.object_only_task:  # Stage 4 E11 (stage4_20261119/s4_e11.py; the evaluator installs the same patches)
        sys.path.insert(0, str(R / "stage4_20261119"))
        import s4_e11
        if a.goal_object:
            s4_e11.install_goal_object()
        if a.object_only_task:
            s4_e11.install_object_task()
    if a.reward == "dexmimic":
        sys.path.insert(0, str(R / "stage4_20261119"))
        import s4_reward_dm
        s4_reward_dm.install()
    if a.obs_history == 1:  # registered obs: 3 hand frames x 2 hands x 81, then 3 object frames x 2 hands x 9, then 6 constants
        import a1_policy_legacy
        _inputs = a1_policy_legacy.policy_inputs

        def one_frame_inputs(*args, **kw):
            obs, goal = _inputs(*args, **kw)
            keep = torch.ones(obs.shape[-1], device=obs.device, dtype=obs.dtype)
            keep[:2 * 162] = 0
            keep[486:486 + 36] = 0
            return obs * keep, goal
        a1_policy_legacy.policy_inputs = one_frame_inputs
        # The actor's object part is the perception estimate block (3 estimates x 2 hands x 9, then 3 ages, 3 valid flags):
        # keep only the newest estimate, in the simulator's Perception and in imagination's PerceptionZ.
        import s2_imagine

        def newest_only(rel):
            def wrapped(self, *args, **kw):
                out = rel(self, *args, **kw)
                keep = torch.ones(out.shape[-1], device=out.device, dtype=out.dtype)
                keep[18:54] = 0
                keep[55:57] = 0
                keep[58:60] = 0
                return out * keep
            return wrapped
        a1_perception.Perception.relative = newest_only(a1_perception.Perception.relative)
        s2_imagine.PerceptionZ.relative = newest_only(s2_imagine.PerceptionZ.relative)
    if a.perception == "nolatency":  # E12: registered noise, bias and dropout; no perception latency, no command delay
        import a1_batched_env
        a1_perception.LATENCY_RANGE = (0., 0.)
        _draw = a1_batched_env.draw_context

        def draw_no_delay(*args, **kw):
            context = _draw(*args, **kw)
            for h in range(2):  # per hand (68): ..., 60:62 = (wrist delay, finger delay) in controls, 62:68 = lag tau
                context[h * 68 + 60:h * 68 + 62] = 0
            return context
        a1_batched_env.draw_context = draw_no_delay
    if a.perception in ("clean", "iid"):  # module constants read at construction and at every step, by the simulator and imagination
        import s2_imagine
        for mod in (a1_perception, s2_imagine):
            mod.RHO, mod.LOSS_BASE, mod.LOSS_OCC, mod.RECOVER, mod.CAMERA_HZ = 0., 0., 0., 1., 1. / mod.DT
            if a.perception == "clean":
                mod.SIGMA0 = (0., 0.)
        a1_perception.BIAS, a1_perception.LATENCY_RANGE = (0., 0.), (0., 0.)
    if a.dynamics == "mjx":  # B6: the simulator is the imagination's dynamics; the world model is neither trained nor used
        assert a.policy_update == "bptt" and not a.alpha_mix and not a.distill_from, "--dynamics mjx is the BPTT learner"
        a.freeze_wm, a.wm_pretrain, a.wm_offline_steps = True, 0, 0
    assert a.wm_micro % a.wm_steps == 0, "--wm-steps must divide --wm-micro"
    assert not a.wm_offline_steps or (a.wm_offline and a.wm_graph_step), "--wm-offline-steps needs --wm-offline and --wm-graph-step"
    signal.signal(signal.SIGTERM, halt)
    signal.signal(signal.SIGINT, halt)
    torch.set_num_threads(4)
    torch.manual_seed(a.seed)
    out = R / "runs/stage012_20261103/s2" / a.run
    out.mkdir(parents=True, exist_ok=True)
    wp.init()
    wp.set_device("cuda:0")
    torch.cuda.set_stream(torch.cuda.Stream())
    wp.set_stream(shared_wp_stream(torch.cuda.current_stream()))
    a1_policy.set_time_mode("remaining")
    tasks = json.loads((R / a.tasks).read_text()) if a.tasks else json.loads((R / "stage012_20261103/probe12.json").read_text())["tasks"]
    if isinstance(tasks, dict):
        tasks = [r["task_id"] for r in tasks["tasks"]] if "tasks" in tasks else sorted(t for v in tasks["dataset_tasks"].values() for t in v)

    policy = DocumentPolicy(280043 + a.seed).cuda()
    actor_params = list(policy.encoder.parameters()) + list(policy.decoder.parameters())
    critic_params = list(policy.critic.parameters())
    opt_actor = torch.optim.Adam(actor_params, lr=2e-4, betas=(.9, .95))
    opt_critic = torch.optim.Adam(critic_params, lr=2e-4, betas=(.9, .95))

    t_build = time.monotonic()
    pool = SuperDexPool.__new__(SuperDexPool)
    n_all = a.worlds_per_task * len(tasks)
    pool.track_bin = torch.zeros(n_all, dtype=torch.long, device="cuda")
    pool.track_t0 = torch.zeros(n_all, dtype=torch.long, device="cuda")
    pool.track_h = torch.zeros(n_all, dtype=torch.long, device="cuda")
    pool.track_acc = torch.zeros(n_all, device="cuda")
    pool.track_open = torch.zeros(n_all, dtype=torch.bool, device="cuda")
    pool.k = torch.zeros(n_all, dtype=torch.long, device="cuda")
    pool.ep = torch.zeros(n_all, dtype=torch.long, device="cuda")
    pool.next_ep = 0
    Pool.__init__(pool, tasks, a.worlds_per_task, policy, 0, 2048, a.seed, 128, a.njmax)
    pool.starts = StartDistribution(pool.envs, R / a.anchors, a.raw_start_frac, a.start0_frac, a.q_all_bins, a.start_scheme)
    pool.vg = None
    if a.start_scheme == "value_guided":
        from a1_reset_buffer import ValueGuidedReset
        pool.vg = [ValueGuidedReset(e) for e in pool.envs]
    pool.starts.tick()
    for i, e in enumerate(pool.envs):
        pool.reset(i, e.all_ids)
    pool.shared.flush_resets()
    lane_of_world = torch.cat([torch.full((e.n,), i, device="cuda") for i, e in enumerate(pool.envs)])
    object_keys = sorted({e.task.meta["object"]["object_key"] for e in pool.envs})
    hand_dir = (lambda side: R / f"data/a1_processed/assets/hands_e8/{E8_HAND}/{side}") if E8_HAND else (lambda side: R / f"data/a1_processed/assets/hands/{side}")
    kin = [dict(np.load(hand_dir(side) / "kinematics.npz")) for side in ["right", "left"]]
    geom = A1Geometry(kin, [dict(np.load(R / f"data/a1_geometry/objects/{k}/sdf.npz")) for k in object_keys]).cuda()
    tables = LaneTables(pool.envs, [object_keys.index(e.task.meta["object"]["object_key"]) for e in pool.envs])
    context_table = torch.stack([e.context_table for e in pool.envs])  # [lanes, contexts, 276]
    offline = None
    if a.wm_offline_steps:
        from s2_offline import OfflinePool
        oid_of_task = {e.task.meta["task_id"]: object_keys.index(e.task.meta["object"]["object_key"]) for e in pool.envs}
        offline = OfflinePool(R / a.wm_offline if not os.path.isabs(a.wm_offline) else a.wm_offline, set(oid_of_task), oid_of_task, horizon=a.wm_k,
                              host=a.host_tables)
    wm_cls = A1WorldModel
    if a.wm_gate or a.wm_loss != "registered" or a.wm_film or a.wm_code or a.wm_phys or a.wm_contact_gate or a.wm_depth != 3:  # Stage 3's world-model variants
        sys.path.insert(0, str(R / "stage3_20261107"))
        from s3_models import variant, FiLMWorldModel, with_depth
        assert not a.wm_contact_gate or a.wm == "W1", "the contact gate reads the W1 SDF features"
        wm_cls = variant(FiLMWorldModel if a.wm_film else with_depth(A1WorldModel, a.wm_depth), None if a.wm_loss == "registered" else a.wm_loss, a.wm_gate or a.wm_contact_gate,
                         a.wm_code, a.wm_contact_gate, a.wm_phys)
    if a.wm == "W2":
        assert not (a.wm_gate or a.wm_film or a.wm_contact_gate or a.wm_init), "W2: plain head only"  # --init-from: a W2 run (E4 / E11; asserted at load)
        assert a.wm_code in (None, "zero") and a.wm_phys in (None, "zero"), "W2: only the zero object-code / physics ablations (E6)"
        wm_cls = w2_superdex(wm_cls)
    model = wm_cls(a.wm, geom if a.wm == "W1" else None, 23 + a.seed, width=a.wm_width).cuda()
    opt_wm = torch.optim.Adam(model.net.parameters(), lr=torch.tensor(2e-4, device="cuda") if a.wm_graph_step else 2e-4, capturable=a.wm_graph_step)

    def wm_lr_tensor():
        """A loaded optimizer state (e.g. a stage-1 checkpoint) brings float learning rates, capturable=False and host step
        counters; the captured step needs a device learning rate, capturable=True and device step counters."""
        if a.wm_graph_step:
            for g in opt_wm.param_groups:
                g["capturable"] = True
                if not torch.is_tensor(g["lr"]):
                    g["lr"] = torch.tensor(float(g["lr"]), device="cuda")
            for st in opt_wm.state.values():
                if "step" in st and torch.is_tensor(st["step"]) and st["step"].device.type != "cuda":
                    st["step"] = st["step"].to(device="cuda", dtype=torch.float32)
    buf = Buffer(n_all, a.buffer, torch.arange(0, n_all, 2, device="cuda") if a.alpha_mix else None)
    action_mask = pool.mask.repeat_interleave(26, -1)
    sim_policy = copy.deepcopy(policy)
    for q in sim_policy.parameters():
        q.requires_grad_(False)
    sim_actor = list(sim_policy.encoder.parameters()) + list(sim_policy.decoder.parameters())
    sim_stream = pool.stream
    learn_stream = torch.cuda.Stream()
    policy_lock = threading.Lock()
    ev_forward, ev_copy = torch.cuda.Event(), torch.cuda.Event()
    build_seconds = time.monotonic() - t_build

    iteration, train_seconds, controls, sigma_state, normalized = 0, 0., 0, None, False
    wm_initialized = False
    if a.wm_init and not a.resume:
        ck = torch.load(a.wm_init, map_location="cpu", weights_only=False)
        assert ck["model_configuration"]["kind"] == a.wm, (ck["model_configuration"]["kind"], a.wm)
        load_model_state(model, ck["model"])
        if "optimizer" in ck:
            opt_wm.load_state_dict(ck["optimizer"])
            wm_lr_tensor()
        wm_initialized = True
    # Debiased EMA of the actor (zero start, divided by 1 - d^t at evaluation), so early evaluations are not dragged
    # toward the initial weights.
    ema_actor = [torch.zeros_like(q) for q in actor_params] if a.policy_ema > 0 else None
    ema_t, ema_keep = 0, 1.  # ema_keep: product of the decays so far (the debias is 1 - ema_keep)
    if a.init_from and not a.resume:
        ck = torch.load(a.init_from, map_location="cpu", weights_only=False)
        assert ck["args"].get("wm", "W0") == a.wm, ("--init-from: world model kind", ck["args"].get("wm"), a.wm)
        policy.load_state_dict(ck["policy"])
        if ck.get("ema_actor") is not None:  # the evaluated actor of the source run (debiased EMA) is the starting actor
            with torch.no_grad():
                for dst, src in zip(actor_params, ck["ema_actor"]):
                    dst.copy_(src.cuda() / (1 - ck["ema_keep"]))
        load_model_state(model, ck["model"])
        if a.reinit_encoder:  # E11: a fresh goal encoder on the loaded decoder
            fresh = DocumentPolicy(280043 + a.seed + 7919).cuda()
            policy.encoder.load_state_dict(fresh.encoder.state_dict())
            del fresh
        sim_policy.load_state_dict(policy.state_dict())  # collection starts with the loaded actor
        normalized = wm_initialized = True
    if a.resume:
        ck = torch.load(a.resume, map_location="cpu", weights_only=False)
        policy.load_state_dict(ck["policy"])
        opt_actor.load_state_dict(ck["opt_actor"])
        opt_critic.load_state_dict(ck["opt_critic"])
        load_model_state(model, ck["model"])
        opt_wm.load_state_dict(ck["opt_wm"])
        wm_lr_tensor()
        iteration, train_seconds, controls = ck["iteration"], ck["train_seconds"], ck["controls"]
        sigma_state, normalized = ck["sigma_state"].cuda(), True
        if ema_actor is not None and ck.get("ema_actor") is not None:
            for dst, src in zip(ema_actor, ck["ema_actor"]):
                dst.copy_(src.cuda())
            ema_t = ck.get("ema_t", 10 ** 6)  # older checkpoints kept a non-debiased EMA started from the initial actor
            ema_keep = ck.get("ema_keep", a.policy_ema ** ema_t)
        for d, s in zip(pool.starts.lanes, ck["starts"]):
            for k, v in s.items():
                d[k] = v.cuda()
    teacher = None
    if a.distill_from:  # E11: the full-goal teacher (debiased EMA actor of the checkpoint)
        tck = torch.load(a.distill_from, map_location="cpu", weights_only=False)
        teacher = DocumentPolicy().cuda()
        teacher.load_state_dict(tck["policy"])
        if tck.get("ema_actor") is not None:
            with torch.no_grad():
                for dst, src in zip(list(teacher.encoder.parameters()) + list(teacher.decoder.parameters()), tck["ema_actor"]):
                    dst.copy_(src.cuda() / (1 - tck["ema_keep"]))
        teacher.eval()
        for q in teacher.parameters():
            q.requires_grad_(False)

    def distill(lr, w, j):
        """E11 distillation step: MSE between the student's and the teacher's mean actions on buffer states."""
        lane = lane_of_world[w]
        batch = tables.batch(lane)
        batch.policy_time_constants, batch.policy_offsets = time_constants, offsets
        k0 = buf.k[w, j]
        frames = [buf.s[w, (j - torch.minimum(k0, torch.full_like(k0, d))) % buf.T] for d in range(T_HIST - 1, 0, -1)] + [buf.s[w, j]]
        sh = torch.stack([proprio_noise(f) for f in frames], 1)
        ah = torch.stack([torch.where((k0 - d >= 0)[:, None], buf.a[w, (j - d) % buf.T], 0.) for d in range(T_HIST, 0, -1)], 1)
        perc = PerceptionZ(buf.pz[w, j])
        ph = buf.phase[w, j]
        obs, g = actor_inputs(batch, sh, ah, ph, perc)
        with torch.no_grad():
            _, g_full = s4_e11.BASE_POLICY_INPUTS(batch, sh, ah, ph)
            target = teacher.distribution(obs, torch.cat([g_full.clamp(-20, 20), g[:, -1:]], -1)).mean
        amask = batch.mask.repeat_interleave(26, -1)
        for q in actor_params:
            if q.grad is not None:
                q.grad.zero_()
        loss = (((policy.distribution(obs, g).mean - target) * amask).square().sum(-1) / amask.sum(-1).clamp_min(1)).mean()
        loss.backward()
        for group in opt_actor.param_groups:
            group["lr"] = lr
        if a.decoder_rule == "freeze":
            for q in decoder_params:
                q.grad.zero_()
        elif a.decoder_rule == "anchor":
            for q, qa in zip(decoder_params, decoder_anchor):
                q.grad.mul_(.1).add_(q.detach() - qa, alpha=1e-2)
        pre = torch.nn.utils.clip_grad_norm_(actor_params, 1.)
        if bool(torch.isfinite(pre)):
            opt_actor.step()
            if ema_actor is not None:
                ema_step()
            if a.decoder_rule == "anchor":
                torch._foreach_mul_(decoder_anchor, .999)
                torch._foreach_add_(decoder_anchor, [q.detach() for q in decoder_params], alpha=.001)
        with policy_lock:
            learn_stream.wait_event(ev_forward)
            for dst, src in zip(sim_actor, actor_params):
                dst.copy_(src)
            ev_copy.record(learn_stream)
        return dict(distill_loss=float(loss), actor_grad=float(pre))

    decoder_params = list(policy.decoder.parameters())
    decoder_anchor = [q.detach().clone() for q in decoder_params] if a.decoder_rule == "anchor" else None
    log = (out / "log.jsonl").open("a")

    def record(row):
        row = dict(time=time.time(), **row)
        log.write(json.dumps(row) + "\n")
        log.flush()
        print(json.dumps(row), flush=True)

    record(dict(event="start", args=vars(a), tasks=tasks, worlds=n_all, build_seconds=build_seconds, mem_mib=torch.cuda.memory_reserved() // 2**20,
                offline_windows=offline.n_windows if offline is not None else 0, offline_episodes=offline.n_episodes if offline is not None else 0))

    def save(path):
        tmp = path.with_suffix(".tmp")
        torch.save(dict(policy=policy.state_dict(), opt_actor=opt_actor.state_dict(), opt_critic=opt_critic.state_dict(), model={k: v for k, v in model.state_dict().items() if not k.startswith("geometry.")}, opt_wm=opt_wm.state_dict(), iteration=iteration, train_seconds=train_seconds, controls=controls, sigma_state=sigma_state, starts=pool.starts.state(), args=vars(a), ema_actor=[q.cpu() for q in ema_actor] if ema_actor is not None else None, ema_t=ema_t, ema_keep=ema_keep), tmp)
        tmp.replace(path)

    # ---------------------------------------------------------------- simulation
    sim_carry = 0.

    @torch.no_grad()
    def simulate(steps):
        nonlocal controls
        stats = dict(episodes=0, failures=0)
        perc = pool.perception
        for _ in range(steps):
            obs, goal, value_in = pool.inputs()
            obs, goal = torch.nan_to_num(obs, 0., 20., -20.), torch.nan_to_num(goal, 0., 20., -20.)
            if pool.vg is not None:  # critic score of the current observation (the synced copy of SuperDex's critic)
                v = sim_policy.value(torch.nan_to_num(value_in, 0., 20., -20.))
                for lane, e in enumerate(pool.envs):
                    pool.vg[lane].record(v[e.offset:e.offset + e.n])
            s_t = pool.shared.sh[:, -1].clone()
            pz = PerceptionZ.pack(perc)
            phase_t = pool.shared.phase.clone()
            ctx_t = torch.cat([e.context_index for e in pool.envs])
            with policy_lock:
                sim_stream.wait_event(ev_copy)
                eps = torch.randn(n_all, 52, device="cuda")
                noise_std = policy.logstd.detach().clamp(-3., .5).exp() if a.collect_noise < 0 else a.collect_noise  # < 0: the actor's own std
                raw = sim_policy.distribution(obs, goal).mean + noise_std * eps
                act = raw.clamp(-1, 1) * action_mask
                ev_forward.record(sim_stream)
            pool.physics(act)
            s_next = torch.cat([e.current_state for e in pool.envs])
            u = torch.cat([e.requested for e in pool.envs])
            done = torch.cat([e.done for e in pool.envs])
            finite = torch.cat([e.info["finite"] for e in pool.envs])
            narrow = torch.cat([e.info["narrow_reward"] for e in pool.envs])
            good = finite & torch.isfinite(s_next).all(-1)
            ring = dict(obs=obs, goal=goal, araw=raw, logp=-.5 * (eps.square() * action_mask).sum(-1)) if a.alpha_mix else None
            buf.add(ring=ring, s=torch.where(good[:, None], s_t, 0.), s_next=torch.where(good[:, None], s_next, 0.), a=act, u=u, phase=phase_t, k=pool.k.clone(), ep=torch.where(good, pool.ep, -1), ctx=ctx_t, pz=pz, occ_next=perc.occ_buf.clone())
            # nu: narrow-kernel discounted return over min(100, remaining) controls from each reset bin.
            o = pool.track_open
            pool.track_acc += torch.where(o, GAMMA ** pool.track_h.float() * torch.nan_to_num(narrow), 0.)
            pool.track_h += o.long()
            horizon = torch.minimum(torch.full_like(pool.track_t0, LOOK), (tables.length[lane_of_world] - 1 - pool.track_t0).clamp_min(1))
            finish = o & (done | (pool.track_h >= horizon))
            if bool(finish.any()):
                ids = finish.nonzero().flatten()
                norm = (1 - GAMMA ** horizon[ids].float()) / (1 - GAMMA)
                nu = pool.track_acc[ids] / norm
                for lane in torch.unique(lane_of_world[ids]).tolist():
                    sel = lane_of_world[ids] == lane
                    pool.starts.record(lane, pool.track_bin[ids[sel]], nu[sel])
                pool.track_open[ids] = False
            if a.start_scheme == "failure_rate":
                failed = torch.cat([e.info["failure"] for e in pool.envs]) | ~good
                for lane, e in enumerate(pool.envs):
                    sl = slice(e.offset, e.offset + e.n)
                    pool.starts.failure_counts(lane, phase_t[sl], failed[sl])
            pool.k += 1
            ended = (done | ~good).nonzero().flatten()
            if len(ended):
                stats["episodes"] += len(ended)
                stats["failures"] += int(torch.cat([e.info["failure"] for e in pool.envs])[ended].sum())
                for lane in torch.unique(lane_of_world[ended]).tolist():
                    e = pool.envs[lane]
                    if pool.vg is not None:
                        pool.vg[lane].finalize(ended[lane_of_world[ended] == lane] - e.offset)
                    pool.reset(lane, ended[lane_of_world[ended] == lane] - e.offset)
                pool.shared.flush_resets()
            controls += n_all
        return stats

    # ---------------------------------------------------------------- world model
    def fit_normalization(model_too=True):
        nonlocal sigma_state
        if not model_too:
            w, j = buf.windows(65536, 1, lane_of_world, a.worlds_per_task, None)
            sigma_state = buf.s[w, j].std(0).clamp_min(1e-3)
            return
        inp, dlt, los = StreamingMoments(COMMON_INPUT), StreamingMoments(DELTA), StreamingMoments(DYNAMICS)
        w2d = StreamingMoments(12) if a.wm == "W2" else None
        w, j = buf.windows(65536, 1, lane_of_world, a.worlds_per_task, None)
        for c in range(0, len(w), 8192):
            ww, jj = w[c:c + 8192], j[c:c + 8192]
            s, u, nxt = buf.s[ww, jj], buf.u[ww, jj], buf.s_next[ww, jj]
            mask = tables.mask[lane_of_world[ww]]
            ctx = context_table[lane_of_world[ww], buf.ctx[ww, jj]]
            inp.add(common_features(s, u, mask, ctx))
            dlt.add(delta_between(s, nxt, mask))
            los.add(encode_dynamics(nxt))
            if w2d is not None:  # W2 object outputs (float64, as stage4_20261119/s4_w2_norm.py)
                assert bool((ctx[:, 142:145] > 1e-10).all() and (ctx[:, 136] > 0).all()), "W2 needs the context mass and inertia"
                w2d.add(w2_delta_between(s.double(), nxt.double(), mask.double(), ctx.double()))
        input_std, raw_std = inp.std(1e-3), inp.std(1e-8)
        sl = slice(COMMON_INPUT - 276 + 142, COMMON_INPUT - 276 + 145)
        input_std[sl] = raw_std[sl]
        model.input_mean.copy_(inp.mean.float().cuda())
        model.input_std.copy_(input_std.cuda())
        model.delta_std.copy_(dlt.std(1e-4).cuda())
        if w2d is not None:  # W2: object outputs re-fitted (std floor 1e-6, mean); W0 increments kept for IncrementLoss
            model.increment_std.copy_(model.delta_std)
            model.delta_std[104:] = w2d.std(1e-6).cuda()
            model.delta_mean.zero_()
            model.delta_mean[104:] = w2d.mean.float().cuda()
        model.loss_std.copy_(los.std(1e-3).cuda())
        sigma_state = buf.s[w, j].std(0).clamp_min(1e-3)

    # Both learning phases run as captured CUDA graphs: the eager versions spend ~10 s per call in Python dispatch.
    # Inputs are static index tensors filled before each replay; parameters update in place between replays.
    H, N = a.horizon, a.imagine
    if a.dynamics == "mjx":  # rows grouped by task, the same count per task (one compiled MJX model per task)
        per_lane = max(1, a.imagine // len(pool.envs))
        N = per_lane * len(pool.envs)
    W_w = torch.zeros(a.wm_micro, a.wm_batch, dtype=torch.long, device="cuda")
    W_j = torch.zeros_like(W_w)
    S_w = torch.zeros(a.wm_micro // a.wm_steps, a.wm_batch, dtype=torch.long, device="cuda")  # batches of one Adam step
    S_j = torch.zeros_like(S_w)
    I_w = torch.zeros(N, dtype=torch.long, device="cuda")
    I_j = torch.zeros_like(I_w)
    take_stats = torch.zeros(H, 2, device="cuda")  # per step: taken fraction, max/median gradient norm
    ar8, arH = torch.arange(a.wm_k, device="cuda"), torch.arange(H, device="cuda")  # ar8: the WM window, --wm-k controls
    time_constants = torch.tensor([.04, .02, 0., 1., 1., 1.], device="cuda")
    offsets = torch.tensor(OFFSETS, device="cuda")
    zero_ah = torch.zeros(N, T_HIST, 52, device="cuda")
    row_w = torch.ones(N, device="cuda")  # per-start weight of the imagined objective (alpha mixing; ones otherwise)
    graphs = {}
    graph_pool = torch.cuda.graph_pool_handle()  # both graphs replay in capture order, so they can share one pool

    def frozen(params, flag):
        for q in params:
            q.requires_grad_(flag)

    def capture(name, body, grads):
        """Warm up on a side stream, then capture body (forward + backward) with the listed grads unset."""
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for rep in range(2):
                for q in grads:
                    q.grad = None
                if a.profile_warmup and rep == 1:
                    from torch.profiler import profile, ProfilerActivity
                    torch.cuda.synchronize()
                    t0 = time.monotonic()
                    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                        body()
                        torch.cuda.synchronize()
                    wall = time.monotonic() - t0
                    try:
                        ka = prof.key_averages()
                        tables_txt = []
                        for key in ("self_cuda_time_total", "cuda_time_total"):
                            try:
                                tables_txt.append(ka.table(sort_by=key, row_limit=60, max_name_column_width=70))
                            except Exception:
                                tables_txt.append(ka.table(sort_by=key.replace("cuda", "device"), row_limit=60, max_name_column_width=70))
                        (R / "runs/stage012_20261103/s2" / a.run / f"profile_{name}.txt").write_text(f"eager wall {wall:.3f} s\n\n" + "\n\n".join(tables_txt))
                    except Exception as err:  # profiling must never stop training
                        (R / "runs/stage012_20261103/s2" / a.run / f"profile_{name}.txt").write_text(f"eager wall {wall:.3f} s\nprofile table failed: {err!r}\n")
                else:
                    body()
        torch.cuda.current_stream().wait_stream(side)
        for q in grads:
            q.grad = None
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=graph_pool, capture_error_mode="thread_local"):  # backward runs on the autograd device thread
            out = body()
        graphs[name] = (g, out)
        torch.cuda.synchronize()

    def wm_loss_fn(s0, u, mask, ctx, oid, target):
        if a.wm_bf16:  # bf16 matmuls in the WM's own training steps only (fp32 weights and Adam; imagination keeps TF32)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return model.dynamics_loss(model.rollout(s0, u, mask, ctx, oid), target, mask).float()
        return model.dynamics_loss(model.rollout(s0, u, mask, ctx, oid), target, mask)

    def wm_step_fn(s, u, mask, ctx, oid):
        return model(s, u, mask, ctx, oid)

    def actor_obs_fn(batch, sh, ah, ph, perc):
        return actor_inputs(batch, sh, ah, ph, perc)

    def actor_mean_fn(obs, g):  # = policy.distribution(obs, g).mean, without building the distribution object
        z = torch.tanh(policy.encoder(g))
        return torch.tanh(policy.decoder(torch.cat([z, obs], -1)))

    def commands_fn(batch, act, ph, s):
        return batch.commands(act, ph, s)

    def reward_fn(batch, s_next, act, last, ph):
        r, info = batch.reward(s_next, act, last, ph, geom, narrow=a.no_shaping, no_contact=a.no_shaping)
        if a.object_weight != 1.:
            r = r + (a.object_weight - 1.) * info["terms"][:, :4].sum(-1)
        return r, info

    def compiled(fn):
        return torch.compile(fn, dynamic=False, mode=a.compile_mode)

    if a.compile:
        wm_loss_fn = compiled(wm_loss_fn)
        wm_step_fn = compiled(wm_step_fn)
    F_eager = dict(actor_obs=actor_obs_fn, actor_mean=actor_mean_fn, commands=commands_fn, reward=reward_fn, wm_step=wm_step_fn)
    F = dict(F_eager)  # the imagination reads its per-step functions from here
    if a.compile_imagine:
        F.update(actor_obs=compiled(actor_obs_fn), actor_mean=compiled(actor_mean_fn), commands=compiled(commands_fn), reward=compiled(reward_fn))
    if a.compile:
        F_eager["wm_step"] = model.forward
    mjx_dyn = None
    if a.dynamics == "mjx":  # B6: the imagined step is the simulator (MJX, differentiable), per task block of rows
        sys.path.insert(0, str(R / "stage4_20261119"))
        import s4_b6_mjx
        mjx_dyn = s4_b6_mjx.MJXDynamics(pool.envs, N // len(pool.envs))
        F["wm_step"] = F_eager["wm_step"] = mjx_dyn

    def wm_body():
        total = torch.zeros((), device="cuda")
        for m in range(len(S_w)):
            w, j = S_w[m], S_j[m]
            idx = (j[:, None] + ar8) % buf.T
            lane = lane_of_world[w]
            loss = wm_loss_fn(buf.s[w, j], buf.u[w[:, None], idx], tables.mask[lane], context_table[lane, buf.ctx[w, j]], tables.object_id[lane], buf.s_next[w[:, None], idx])
            (loss / len(S_w)).backward()
            total = total + loss.detach() / len(S_w)
        return total

    def wm_step_body():
        """One full world-model step (forward, backward, clip, Adam) for capture with --wm-graph-step."""
        total = wm_body()
        params = list(model.net.parameters())
        norm = torch.nn.utils.clip_grad_norm_(params, 1.)
        finite = torch.isfinite(norm)
        for q in params:
            q.grad.copy_(torch.where(finite, q.grad, torch.zeros_like(q.grad)))
        opt_wm.step()
        return total, norm

    O_i = torch.zeros(a.wm_batch, dtype=torch.long, device="cuda")
    wm_offline_loss = [float("nan")]

    def wm_offline_step_body():
        """One offline world-model step on stage-1 reference-replay windows (same loss, clip and Adam)."""
        b = offline.batch(O_i)
        loss = wm_loss_fn(b["start"], b["commands"], b["mask"], b["context"], b["object_id"], b["target"])
        loss.backward()
        params = list(model.net.parameters())
        norm = torch.nn.utils.clip_grad_norm_(params, 1.)
        finite = torch.isfinite(norm)
        for q in params:
            q.grad.copy_(torch.where(finite, q.grad, torch.zeros_like(q.grad)))
        opt_wm.step()
        return loss.detach(), norm

    def fill_wm():
        w, j = buf.windows(a.wm_micro * a.wm_batch, a.wm_k, lane_of_world, a.worlds_per_task, None)
        W_w.copy_(w.view_as(W_w))
        W_j.copy_(j.view_as(W_j))

    def wm_update(lr):
        for g in opt_wm.param_groups:
            if a.wm_graph_step:
                g["lr"].fill_(lr)
            else:
                g["lr"] = lr
        fill_wm()
        graph, total = graphs["wm"]
        losses, norms = [], []
        for k in range(a.wm_steps):
            S_w.copy_(W_w[k * len(S_w):(k + 1) * len(S_w)])
            S_j.copy_(W_j[k * len(S_j):(k + 1) * len(S_j)])
            graph.replay()
            if a.wm_graph_step:
                losses.append(total[0].clone())
                norms.append(total[1].clone())
                continue
            norm = torch.nn.utils.clip_grad_norm_(model.net.parameters(), 1.)
            if torch.isfinite(norm):
                opt_wm.step()
            losses.append(total.clone())
            norms.append(norm)
        off = []
        for k in range(a.wm_offline_steps):
            O_i.copy_(offline.sample(a.wm_batch))
            g_off, res_off = graphs["wm_off"]
            g_off.replay()
            off.append(res_off[0].clone())
        if off:
            wm_offline_loss[0] = float(torch.stack(off).mean())
        return float(torch.stack(losses).mean()), float(torch.stack(norms).mean())

    @torch.no_grad()
    def wm_return_gap(per_lane=256, L=32, newest=40):
        """Per task: open-loop L-control return (analytic reward, discounted, no survival) of the current world model along
        logged action sequences vs the same reward on the logged simulator states, on recent windows: mean simulated
        return, mean (imagined - simulated), and the correlation across windows; evaluation-time only."""
        out_ = {}
        arL = torch.arange(L, device="cuda")
        disc = GAMMA ** arL.float()
        for lane, e in enumerate(pool.envs):
            worlds = torch.nonzero(lane_of_world == lane).flatten()
            w = worlds[torch.randint(0, len(worlds), (per_lane,), device="cuda")]
            j = (buf.ptr - 1 - L - torch.randint(0, newest, (per_lane,), device="cuda")) % buf.T
            last = (j + L - 1) % buf.T
            ok = (buf.ep[w, j] >= 0) & (buf.ep[w, last] == buf.ep[w, j]) & (buf.k[w, last] == buf.k[w, j] + L - 1)
            w, j = w[ok], j[ok]
            if len(w) < 16:
                continue
            idx = (j[:, None] + arL) % buf.T
            ln = lane_of_world[w]
            batch = tables.batch(ln)
            batch.policy_time_constants, batch.policy_offsets = time_constants, offsets
            s = buf.s[w, j]
            Jw = torch.zeros(len(w), device="cuda")
            Js = torch.zeros(len(w), device="cuda")
            for h in range(L):
                a_h = buf.a[w, idx[:, h]]
                a_prev = buf.a[w, (idx[:, h] - 1) % buf.T] if h else buf.a[w, (j - 1) % buf.T]
                ph = buf.phase[w, idx[:, h]]
                s = model(s, buf.u[w, idx[:, h]], batch.mask, context_table[ln, buf.ctx[w, j]], batch.object_id)
                rw, _ = batch.reward(s, a_h, a_prev, ph + 1, geom)
                rs, _ = batch.reward(buf.s_next[w, idx[:, h]], a_h, a_prev, ph + 1, geom)
                Jw += disc[h] * rw
                Js += disc[h] * rs
            corr = torch.corrcoef(torch.stack([Jw, Js]))[0, 1]
            out_[e.task.meta["task_id"][-28:]] = [round(float(Js.mean()), 3), round(float((Jw - Js).mean()), 3), round(float(corr), 3), int(len(w))]
        return out_

    @torch.no_grad()
    def wm_task_errors(per_lane=512, newest=6):
        """Per task: 8-step open-loop object position / orientation error (median, mm / deg) of the current world model on
        the newest buffer windows (logged in the last `newest` controls, so mostly not yet fitted); evaluation-time only."""
        out_ = {}
        for lane, e in enumerate(pool.envs):
            worlds = torch.nonzero(lane_of_world == lane).flatten()
            w = worlds[torch.randint(0, len(worlds), (per_lane,), device="cuda")]
            j = (buf.ptr - 1 - 8 - torch.randint(0, newest, (per_lane,), device="cuda")) % buf.T
            last = (j + 7) % buf.T
            ok = (buf.ep[w, j] >= 0) & (buf.ep[w, last] == buf.ep[w, j]) & (buf.k[w, last] == buf.k[w, j] + 7)
            w, j = w[ok], j[ok]
            if len(w) < 16:
                continue
            idx = (j[:, None] + torch.arange(8, device="cuda")) % buf.T
            ln = lane_of_world[w]
            pred = model.rollout(buf.s[w, j], buf.u[w[:, None], idx], tables.mask[ln], context_table[ln, buf.ctx[w, j]], tables.object_id[ln])[:, -1]
            true = buf.s_next[w, idx[:, -1]]
            pos = 1e3 * (pred[:, 274:277] - true[:, 274:277]).norm(dim=-1)
            dq = (pred[:, 277:281] * true[:, 277:281]).sum(-1).abs().clamp(max=1)
            ori = torch.rad2deg(2 * torch.acos(dq))
            out_[e.task.meta["task_id"][-28:]] = [round(float(pos.median()), 2), round(float(ori.median()), 2), int(len(w))]
        return out_

    def ema_step():
        """One EMA update of the actor; with --policy-ema-warmup the decay is min(D, (1 + t) / (10 + t)), so the early
        average spans ~t / 10 updates instead of all of them."""
        nonlocal ema_t, ema_keep
        d = min(a.policy_ema, (1 + ema_t) / (10 + ema_t)) if a.policy_ema_warmup else a.policy_ema
        torch._foreach_mul_(ema_actor, d)
        torch._foreach_add_(ema_actor, [q.detach() for q in actor_params], alpha=1 - d)
        ema_keep *= d
        ema_t += 1

    def starts(n):
        """rho_img: half uniform over buffer slots, half by the simulation bin distribution (bins with >= 8 states)."""
        valid = (buf.ep >= 0) & (torch.arange(buf.T, device="cuda")[None] != buf.ptr)
        age = buf.age(torch.arange(buf.T, device="cuda"))[None].expand(buf.n, -1)
        valid &= age <= buf.filled - 8 - (T_HIST - 3)  # history (T_HIST - 1 older slots) must not wrap; margin for the concurrently written oldest slots
        lane = lane_of_world[:, None].expand(-1, buf.T)
        bins = buf.phase // BIN
        weight = torch.zeros_like(buf.occ_next)
        for i, d in enumerate(pool.starts.lanes):
            sel = valid & (lane == i)
            nb = len(d["G"])
            counts = torch.bincount(bins[sel].clamp(max=nb - 1), minlength=nb).float()
            pb = d["p"] * (counts >= 8)
            pb = pb / pb.sum().clamp_min(1e-12)
            weight[sel] = (pb / counts.clamp_min(1))[bins[sel].clamp(max=nb - 1)]
        weight = weight / weight.sum().clamp_min(1e-12)
        uniform = valid.float() / valid.float().sum()
        if a.dynamics == "mjx":  # B6: the same mixture within each task, n / tasks rows per task, grouped by task
            nl = len(pool.envs)  # the worlds of task i are the contiguous block i (a.worlds_per_task each)
            mix = (.5 * uniform + .5 * weight).reshape(nl, -1) + 1e-30
            flat = torch.multinomial(mix, n // nl, replacement=True)
            flat = (flat + torch.arange(nl, device="cuda")[:, None] * mix.shape[1]).flatten()
            return flat // buf.T, flat % buf.T
        mix = (.5 * uniform + .5 * weight).flatten()
        # Stage 4 (2026-11-24): B5x s2 / s3 (24k) died here at ~15k iterations on a CUDA assert in multinomial (an entry < 0),
        # although every term is >= 0 by construction. Entries that are not >= 0 (negative or NaN) are dropped without a
        # host sync and counted; the input is unchanged whenever all entries are valid (logged as starts_bad: dropped
        # entries, NaN in weight, min weight, min uniform -- all 0 in a healthy run).
        ok = mix >= 0
        starts_bad[0] += (~ok).sum()
        starts_bad[1] += torch.isnan(weight).sum()
        starts_bad[2] = torch.minimum(starts_bad[2], torch.nan_to_num(weight, nan=0.).min())
        starts_bad[3] = torch.minimum(starts_bad[3], torch.nan_to_num(uniform, nan=0.).min())
        flat = torch.multinomial(torch.where(ok, mix, torch.zeros_like(mix)), n, replacement=True)
        return flat // buf.T, flat % buf.T

    starts_bad = torch.zeros(4, device="cuda")

    def critic_takeover_grad(batch, x0, act, last, c_prev, ups_prev, ups_next, h1, ph, z, ctx, mask):
        """G_tr at s_h1 (algorithm page): d/ds_h [g^(h-1) c_(h-1) u_(h-1) r_h + g^h c_h u_h V_h], on a detached copy,
        as the gradient of the imagination loss -mean(row_w J) it replaces (sign and row weight included)."""
        with torch.enable_grad():
            x = x0.clone().requires_grad_(True)
            r_, info_ = batch.reward(x, act, last, ph + 1, geom, narrow=a.no_shaping, no_contact=a.no_shaping)
            c_ = c_prev * soft_survival(info_)
            _, g_ = policy_inputs(batch, torch.stack([x] * T_HIST, 1), zero_ah, ph + 1)
            v_ = policy.value(critic_input(x, g_, ctx, act, z, mask))
            obj = -(row_w * (GAMMA ** (h1 - 1) * c_prev * ups_prev * r_ + GAMMA ** h1 * c_ * ups_next * v_)).sum() / N
            return torch.autograd.grad(obj, x)[0]

    def imagine_body():
        w, j = I_w, I_j
        lane = lane_of_world[w]
        batch = tables.batch(lane)
        batch.policy_time_constants, batch.policy_offsets = time_constants, offsets
        mask = batch.mask
        amask = mask.repeat_interleave(26, -1)
        k0 = buf.k[w, j]
        frames = [buf.s[w, (j - torch.minimum(k0, torch.full_like(k0, d))) % buf.T] for d in range(T_HIST - 1, 0, -1)] + [buf.s[w, j]]
        sh = [proprio_noise(f) for f in frames]
        ah = [torch.where((k0 - d >= 0)[:, None], buf.a[w, (j - d) % buf.T], 0.) for d in range(T_HIST, 0, -1)]
        ctx = context_table[lane, buf.ctx[w, j]]
        phase0 = buf.phase[w, j]
        last_index = batch.length[:, 0] - 1
        occ_idx = (j[:, None] + arH) % buf.T
        age = (buf.ptr_t - 1 - j) % buf.T
        occ_ok = (buf.ep[w[:, None], occ_idx] == buf.ep[w, j][:, None]) & (arH[None] <= age[:, None])
        occ = buf.occ_next[w[:, None], occ_idx]
        for h in range(1, H):  # hold the last logged value beyond the episode
            occ[:, h] = torch.where(occ_ok[:, h], occ[:, h], occ[:, h - 1])
        perc = PerceptionZ(buf.pz[w, j])
        s = buf.s[w, j]
        c = torch.ones(N, device="cuda")
        J = torch.zeros(N, device="cuda")
        last = ah[-1]
        rec = dict(s=[s], g=[], z=[perc.z()], last=[last], r=[], surv=[], ups=[])
        if a.switch_truncate:
            def tip_contact(x):  # analytic SDF of the 5 fingertips per hand, as the reward computes it
                with torch.no_grad():
                    d, _ = geom.sdf(geom.points(x, keypoints=True)[..., :5, :].flatten(1, 2), batch.object_id)
                    return (d.reshape(-1, 2, 5) < .005) & (mask[..., None] > 0)
            contact = tip_contact(s)
        for h in range(H):
            ph = phase0 + h
            ups = (ph < last_index).float()
            obs, g = F["actor_obs"](batch, torch.stack(sh, 1), torch.stack(ah, 1), ph, perc)
            act = F["actor_mean"](obs, g)
            if a.alpha_mix:  # the collection noise, so both estimators aim at the same smoothed objective
                act = (act + .1 * torch.randn_like(act)).clamp(-1, 1)
            elif a.imagine_noise > 0:
                act = (act + a.imagine_noise * torch.randn_like(act)).clamp(-1, 1)
            act = act * amask
            act = clip_action_rows(act, a.chi, (ups > 0) & (c > 1e-3), row_w)
            u = F["commands"](batch, act, ph, s)
            s_next = F["wm_step"](s, u, mask, ctx, batch.object_id)
            if a.switch_truncate:
                contact_next = tip_contact(s_next)
                switch = (contact_next != contact).flatten(1).any(-1)
                s_next = torch.where(switch[:, None], s_next.detach(), s_next)
                contact = contact_next
            ups_next = (ph + 1 < last_index).float()
            gtr = torch.zeros_like(s_next)
            s_next = takeover(s_next, gtr, (ups_next > 0) & (c > 1e-3), sigma_state, a.chi, take_stats[h], row_w)
            r, info = F["reward"](batch, s_next, act, last, ph + 1)
            surv = soft_survival(info)
            J = J + GAMMA ** h * c * ups * r
            c_prev, c = c, c * surv
            perc.step(s_next[:, 274:281], occ[:, h])
            z = perc.z()
            if math.isfinite(a.chi):
                gtr.copy_(critic_takeover_grad(batch, s_next.detach(), act.detach(), last.detach(), c_prev.detach(), ups, ups_next, h + 1, ph, z.detach(), ctx, mask))
            rec["s"].append(s_next)
            rec["g"].append(g)
            rec["z"].append(z)
            rec["last"].append(act)
            rec["r"].append(r)
            rec["surv"].append(surv)
            rec["ups"].append(ups)
            sh = sh[1:] + [proprio_noise(s_next)]
            ah = ah[1:] + [act]
            s, last = s_next, act
        ups_H = (phase0 + H < last_index).float()
        _, gH = actor_inputs(batch, torch.stack(sh, 1), torch.stack(ah, 1), phase0 + H, perc)
        rec["g"].append(gH)
        vH = policy.value(critic_input(s, gH, ctx, last, rec["z"][H].detach(), mask))
        if not a.no_critic:
            J = J + GAMMA ** H * c * ups_H * vH
        if a.actor_lambda < 1:
            assert not a.no_critic, "--no-critic uses the H-step return"
            # lambda-return actor objective (as the critic targets below): every n-step return with its critic bootstrap,
            # weighted (1 - lambda) lambda^(n-1); lambda = 1 is the H-step objective above. Critic weights stay frozen.
            # One batched critic call over s_1..s_H (the same inputs as the per-step bootstraps; V_all[H - 1] equals vH).
            V_all = policy.value(critic_input(torch.stack(rec["s"][1:]), torch.stack(rec["g"][1:]), ctx.expand(H, *ctx.shape), torch.stack(rec["last"][1:]),
                                              torch.stack(rec["z"][1:]).detach(), mask.expand(H, *mask.shape)).flatten(0, 1)).reshape(H, N)
            ups_all = rec["ups"] + [ups_H]
            G = ups_H * V_all[H - 1]
            for h in reversed(range(H)):
                G = ups_all[h] * (rec["r"][h] + GAMMA * rec["surv"][h] * ups_all[h + 1] * ((1 - a.actor_lambda) * V_all[h] + a.actor_lambda * G))
            J = G
        objective = J.mean()
        (-(J * row_w).mean()).backward()
        with torch.no_grad():
            vin = torch.stack([critic_input(rec["s"][h].detach(), rec["g"][h].detach(), ctx, rec["last"][h].detach(), rec["z"][h].detach(), mask) for h in range(H + 1)])
        return dict(objective=objective.detach(), vin=vin, r=torch.stack(rec["r"]).detach(), surv=torch.stack(rec["surv"]).detach(), ups=torch.stack(rec["ups"] + [ups_H]), survival_H=c.detach().mean())

    # ---------------------------------------------------------------- alpha mixing (fallback)
    alpha = torch.ones(3, device="cuda")  # per stratum: free, contact, switch
    alpha_est = None  # EMA of [V_F, V_Z, b^2] per stratum, scaled to the per-iteration estimators

    def strata(lane, phase):
        """0 free (no reference fingertip within 1 cm of the surface), 1 contact, 2 switch (set changes within 8 controls)."""
        def gate(ph):
            ph = torch.minimum(ph, tables.length[lane] - 1)
            return (tables.ref_sdf[lane, ph] < .01) & (tables.mask[lane][..., None] > 0)
        g0 = gate(phase)
        switch = torch.zeros_like(phase, dtype=torch.bool)
        for d in range(1, 9):
            switch |= (gate(phase + d) != g0).flatten(1).any(-1)
        return torch.where(switch, 2, torch.where(g0.flatten(1).any(-1), 1, 0))

    def zog_starts(m, cnt):
        """Logged windows on the ring worlds, start age H+2..H+7 controls: all H controls and the bootstrap slot are in the
        ring and were written before this iteration (the simulation thread runs at most ~3 controls ahead)."""
        i = torch.randint(0, len(buf.zw), (2 * m,), device="cuda")
        age = H + 2 + torch.randint(0, 6, (2 * m,), device="cuda")
        w = buf.zw[i]
        j = (cnt - 1 - age) % buf.T
        keep = (buf.ep[w, j] >= 0).nonzero().flatten()[:m]
        return w[keep], j[keep], i[keep], ((cnt - 1 - age) % RING_T)[keep]

    def zog_surrogate(w, j, zi, zr):
        """Per-window clipped-ratio surrogate; its gradient is the likelihood-ratio estimate of dJ_H/dtheta on the logged
        simulator rollout, with the imagined objective's reward, soft survival and critic bootstrap at H."""
        m = len(w)
        hs = torch.arange(H + 1, device="cuda")
        jh = (j[:, None] + hs) % buf.T
        alive = torch.cumprod((buf.ep[w[:, None], jh] == buf.ep[w, j][:, None]).float(), -1)  # slot still in the start's episode
        W, JH = w[:, None].expand(-1, H).flatten(), jh[:, :H].flatten()
        with torch.no_grad():
            lane = lane_of_world[W]
            batch = tables.batch(lane)
            batch.policy_time_constants, batch.policy_offsets = time_constants, offsets
            s0, s1, act, ph = buf.s[W, JH], buf.s_next[W, JH], buf.a[W, JH], buf.phase[W, JH]
            last = torch.where((buf.k[W, JH] >= 1)[:, None], buf.a[W, (JH - 1) % buf.T], 0.)
            r, info = batch.reward(s1, act, last, ph + 1, geom)
            surv = soft_survival(info)
            ups = (ph < batch.length[:, 0] - 1).float()
            _, g = policy_inputs(batch, torch.stack([s0] * T_HIST, 1), torch.zeros(len(W), T_HIST, 52, device="cuda"), ph)
            v = policy.value(critic_input(s0, g, context_table[lane, buf.ctx[W, JH]], last, PerceptionZ(buf.pz[W, JH]).z(), batch.mask))
            jl, jH, lb = jh[:, H - 1], jh[:, H], lane_of_world[w]
            bb = tables.batch(lb)
            bb.policy_time_constants, bb.policy_offsets = time_constants, offsets
            sH, phH = buf.s_next[w, jl], buf.phase[w, jl] + 1
            _, gH = policy_inputs(bb, torch.stack([sH] * T_HIST, 1), torch.zeros(m, T_HIST, 52, device="cuda"), phH)
            vH = policy.value(critic_input(sH, gH, context_table[lb, buf.ctx[w, jl]], buf.a[w, jl], PerceptionZ(buf.pz[w, jH]).z(), bb.mask))
            upsH = (phH < bb.length[:, 0] - 1).float()
            r, surv, ups, v = (torch.nan_to_num(x).view(m, H) for x in (r, surv, ups, v))
            c = torch.cat([torch.ones(m, 1, device="cuda"), torch.cumprod(surv, -1)], -1)  # survival before each step
            disc = GAMMA ** hs.float()
            valid = alive[:, :H]
            term = torch.where(valid > 0, disc[:H] * c[:, :H] * ups * r, 0.)
            boot = torch.where(alive[:, H] > 0, disc[H] * c[:, H] * upsH * torch.nan_to_num(vH), 0.)  # no bootstrap after a terminal
            rtg = torch.flip(torch.cumsum(torch.flip(term, [1]), 1), [1]) + boot[:, None]
            adv = torch.where(valid > 0, rtg - disc[:H] * c[:, :H] * v, 0.)
        ZI, ZR = zi[:, None].expand(-1, H).flatten(), ((zr[:, None] + hs[:H]) % RING_T).flatten()
        mean = policy.distribution(buf.z_obs[ZI, ZR], buf.z_goal[ZI, ZR]).mean
        logp = -.5 * (((buf.z_araw[ZI, ZR] - mean) / .1).square() * action_mask[W]).sum(-1)
        ratio = torch.exp((logp - buf.z_logp[ZI, ZR]).clamp(-20., 20.)).view(m, H)
        surr = torch.where(valid > 0, torch.minimum(ratio * adv, ratio.clamp(.8, 1.2) * adv), 0.)
        clip = float(((ratio.detach() - 1).abs() > .2)[valid > 0].float().mean())
        return surr.sum(-1), dict(zog_clip=clip, zog_window=float(valid.sum(-1).mean()))

    def flat(tensors):
        return torch.cat([t.flatten() for t in tensors])

    def alpha_refresh(cnt):
        """Paired estimate on the same logged starts: per stratum, first- and zeroth-order means, split-half variances,
        squared bias = |g_F - g_Z|^2 - V_F - V_Z (floored at 0); variances rescaled to the per-iteration sample sizes.
        The first-order side differences imagine replays with strictly positive row weights (1 + sel/2 against 1) and
        the same random numbers (simulation paused), so the median-relative row checks act as in the training pass."""
        nonlocal alpha_est
        t0 = time.monotonic()
        w, j, zi, zr = zog_starts(N, cnt)
        if len(w) < N:
            return None
        k = strata(lane_of_world[w], buf.phase[w, j])
        sign = torch.ones(N, device="cuda")
        for kk in range(3):
            rows = (k == kk).nonzero().flatten()
            sign[rows[torch.randperm(len(rows), device="cuda")[:len(rows) // 2]]] = -1.
        main_w, main_j = starts(N)
        k_main = strata(lane_of_world[main_w], buf.phase[main_w, main_j])
        nk = torch.bincount(k, minlength=3).float()
        use = [kk for kk in range(3) if nk[kk] >= 32]
        P = sum(q.numel() for q in actor_params)
        gF, dF, gZ, dZ = (torch.zeros(3, P, device="cuda") for _ in range(4))
        graph = graphs["imagine"][0]
        ones = torch.ones(N, device="cuda")
        with paused():  # the simulation thread draws from the same CUDA generator
            I_w.copy_(w)
            I_j.copy_(j)
            rng = torch.cuda.get_rng_state()

            def replay(weight):
                torch.cuda.set_rng_state(rng)
                row_w.copy_(weight)
                graph.replay()
                return flat([q.grad for q in actor_params])

            g0 = replay(ones)
            for kk in use:
                sel = (k == kk).float()
                gF[kk] = (replay(ones + .5 * sel) - g0) * (2 * N / nk[kk])
                dF[kk] = (replay(ones + .5 * sign * sel) - g0) * (2 * N / nk[kk])
            repeat = float((replay(ones) - g0).norm() / g0.norm().clamp_min(1e-30)) if alpha_est is None else None
        for c0 in range(0, N, 512):  # zeroth-order side on the same windows, in chunks to bound activation memory
            sl = slice(c0, c0 + 512)
            surr, _ = zog_surrogate(w[sl], j[sl], zi[sl], zr[sl])
            for kk in use:
                sel = (k[sl] == kk).float()
                gZ[kk] += flat(torch.autograd.grad(-(surr * sel).sum() / nk[kk], actor_params, retain_graph=True))
                dZ[kk] += flat(torch.autograd.grad(-(surr * sign[sl] * sel).sum() / nk[kk], actor_params, retain_graph=True))
            del surr
        est = torch.full((3, 3), float("nan"), device="cuda")
        for kk in use:
            VF, VZ = dF[kk].square().sum(), dZ[kk].square().sum()
            b2 = ((gF[kk] - gZ[kk]).square().sum() - VF - VZ).clamp_min(0.)
            n_main = (k_main == kk).sum() + 1.  # rows of this stratum in a per-iteration imagined batch
            m_main = nk[kk] * a.zog_starts / N + 1.  # windows of this stratum among the per-iteration zeroth-order windows
            est[kk] = torch.stack([VF * nk[kk] / n_main, VZ * nk[kk] / m_main, b2])
        norms = dict(alpha_gF_norm=gF.norm(dim=-1).tolist(), alpha_gZ_norm=gZ.norm(dim=-1).tolist(), alpha_cos=torch.nn.functional.cosine_similarity(gF, gZ, dim=-1).tolist())
        del gF, dF, gZ, dZ
        row_w.fill_(1.)
        fresh = torch.isfinite(est)
        if alpha_est is None:
            alpha_est = est
        else:  # EMA 0.5 over refreshes; a stratum without enough rows keeps its previous estimate
            alpha_est = torch.where(fresh & torch.isfinite(alpha_est), .5 * alpha_est + .5 * est, torch.where(fresh, est, alpha_est))
        VF, VZ, b2 = alpha_est.unbind(-1)
        alpha.copy_(torch.where(torch.isfinite(alpha_est).all(-1), (VZ / (VZ + VF + b2).clamp_min(1e-30)).clamp(.1, 1.), 1.))
        return dict(alpha_V_F=VF.tolist(), alpha_V_Z=VZ.tolist(), alpha_b2=b2.tolist(), alpha_strata=torch.bincount(k, minlength=3).tolist(), alpha_strata_main=torch.bincount(k_main, minlength=3).tolist(), alpha_replay_repeat=repeat, alpha_seconds=time.monotonic() - t0, **norms)

    opt_ppo = torch.optim.Adam(actor_params + critic_params + [policy.logstd], lr=2e-4, betas=(.9, .95)) if a.policy_update == "ppo" else None

    def imagine_ppo(lr, cnt):
        """PPO-WM (plan B4): stochastic actor on forward-only world-model rollouts from rho_img starts; GAE with the critic,
        the soft survival as continuation and the reference end as termination; then PPO-Sim's clipped update (5 epochs x
        4 minibatches, ratio clip 0.2, value clip 0.2, entropy 0.001, grad clip 1 then 0.1). Samples are weighted by the
        probability that the imagined state is reached (survival product) inside the reference."""
        Np = a.ppo_imagine
        w, j = starts(Np)
        tf32 = not a.no_tf32  # TF32 matmuls, as in the captured learning graphs
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.backends.cudnn.allow_tf32 = tf32
        with torch.no_grad():
            lane = lane_of_world[w]
            batch = tables.batch(lane)
            batch.policy_time_constants, batch.policy_offsets = time_constants, offsets
            mask = batch.mask
            amask = mask.repeat_interleave(26, -1)
            k0 = buf.k[w, j]
            frames = [buf.s[w, (j - torch.minimum(k0, torch.full_like(k0, d))) % buf.T] for d in range(T_HIST - 1, 0, -1)] + [buf.s[w, j]]
            sh = [proprio_noise(f) for f in frames]
            ah = [torch.where((k0 - d >= 0)[:, None], buf.a[w, (j - d) % buf.T], 0.) for d in range(T_HIST, 0, -1)]
            ctx = context_table[lane, buf.ctx[w, j]]
            phase0 = buf.phase[w, j]
            last_index = batch.length[:, 0] - 1
            occ_idx = (j[:, None] + arH) % buf.T
            age = (buf.ptr - 1 - j) % buf.T
            occ_ok = (buf.ep[w[:, None], occ_idx] == buf.ep[w, j][:, None]) & (arH[None] <= age[:, None])
            occ = buf.occ_next[w[:, None], occ_idx]
            for h in range(1, H):
                occ[:, h] = torch.where(occ_ok[:, h], occ[:, h], occ[:, h - 1])
            perc = PerceptionZ(buf.pz[w, j])
            s, last = buf.s[w, j], ah[-1]
            std = policy.logstd.clamp(-3., .5).exp()
            OBS, GOAL, ACT, LOGP, VIN, RW, CONT, ALIVE = [], [], [], [], [], [], [], []
            c = torch.ones(Np, device="cuda")
            for h in range(H):
                ph = phase0 + h
                ups = (ph < last_index).float()
                obs, g = F["actor_obs"](batch, torch.stack(sh, 1), torch.stack(ah, 1), ph, perc)
                mean = F["actor_mean"](obs, g)
                raw = mean + std * torch.randn_like(mean)
                LOGP.append((torch.distributions.Normal(mean, std).log_prob(raw) * amask).sum(-1))
                act = raw * amask
                VIN.append(critic_input(s, g, ctx, last, perc.z(), mask))
                OBS.append(obs)
                GOAL.append(g)
                ACT.append(raw)
                u = F["commands"](batch, act, ph, s)
                s_next = F["wm_step"](s, u, mask, ctx, batch.object_id)
                r, info = F["reward"](batch, s_next, act, last, ph + 1)
                surv = soft_survival(info)
                RW.append(ups * r)
                CONT.append(surv * (ph + 1 < last_index).float())
                ALIVE.append(c * ups)
                c = c * surv
                perc.step(s_next[:, 274:281], occ[:, h])
                sh = sh[1:] + [proprio_noise(s_next)]
                ah = ah[1:] + [act]
                s, last = s_next, act
            _, gH = actor_inputs(batch, torch.stack(sh, 1), torch.stack(ah, 1), phase0 + H, perc)
            vH = policy.value(critic_input(s, gH, ctx, last, perc.z(), mask)) * (phase0 + H < last_index).float()
            vin = torch.cat(VIN)
            V = torch.cat([policy.value(vin[i:i + 65536]) for i in range(0, len(vin), 65536)]).view(H, Np)
            RW, CONT, ALIVE = torch.stack(RW), torch.stack(CONT), torch.stack(ALIVE)
            adv = torch.zeros_like(RW)
            carry, nv = torch.zeros(Np, device="cuda"), vH
            for h in reversed(range(H)):
                delta = RW[h] + GAMMA * CONT[h] * nv - V[h]
                carry = delta + GAMMA * LAMBDA * CONT[h] * carry
                adv[h] = carry
                nv = V[h]
            ret = (adv + V).flatten()
            weight = ALIVE.flatten()
            keep = weight > 1e-3
            idx_keep = keep.nonzero().flatten()
            data = dict(obs=torch.cat(OBS)[idx_keep], goal=torch.cat(GOAL)[idx_keep], action=torch.cat(ACT)[idx_keep], old_logprob=torch.cat(LOGP)[idx_keep],
                        value_input=vin[idx_keep], old_value=V.flatten()[idx_keep], ret=ret[idx_keep], weight=weight[idx_keep], amask=amask.repeat(H, 1)[idx_keep])
            A = adv.flatten()[idx_keep]
            wsum = data["weight"].sum()
            mu = (data["weight"] * A).sum() / wsum
            sd = ((data["weight"] * (A - mu).square()).sum() / wsum).sqrt().clamp_min(1e-6)
            data["advantage"] = (A - mu) / sd
            J_img = float((RW * ALIVE).sum(0).mean())
            del OBS, GOAL, ACT, LOGP, VIN
        for group in opt_ppo.param_groups:
            group["lr"] = lr
        params = actor_params + critic_params + [policy.logstd]
        n = len(data["weight"])
        rows = []
        for _ in range(5):
            order = torch.randperm(n, device="cuda")
            for mb in order.chunk(4):
                opt_ppo.zero_grad(set_to_none=True)
                wt = data["weight"][mb]
                wn = wt / wt.sum().clamp_min(1e-12)
                d = policy.distribution(data["obs"][mb], data["goal"][mb])
                logp = (d.log_prob(data["action"][mb]) * data["amask"][mb]).sum(-1)
                logratio = logp - data["old_logprob"][mb]
                ratio = logratio.exp()
                At = data["advantage"][mb]
                loss_actor = -(wn * torch.minimum(ratio * At, ratio.clamp(.8, 1.2) * At)).sum()
                value = policy.value(data["value_input"][mb])
                clipped = data["old_value"][mb] + (value - data["old_value"][mb]).clamp(-.2, .2)
                loss_value = .5 * (wn * torch.maximum((value - data["ret"][mb]).square(), (clipped - data["ret"][mb]).square())).sum()
                entropy = (wn * (d.entropy() * data["amask"][mb]).sum(-1)).sum()
                loss = loss_actor + .5 * loss_value - .001 * entropy
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(params, 1.)
                if torch.isfinite(norm):
                    torch.nn.utils.clip_grad_value_(params, .1)
                    opt_ppo.step()
                rows.append(torch.stack([loss_actor.detach(), loss_value.detach(), entropy.detach(), norm.detach(), ((ratio - 1) - logratio).mean().detach(), ((ratio - 1).abs() > .2).float().mean().detach()]))
        stats = torch.stack(rows).mean(0).tolist()
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if ema_actor is not None:
            ema_step()
        with policy_lock:
            learn_stream.wait_event(ev_forward)
            for dst, src in zip(sim_actor, actor_params):
                dst.copy_(src)
            if pool.vg is not None:
                for dst, src in zip(sim_policy.critic.parameters(), policy.critic.parameters()):
                    dst.copy_(src.detach())
            ev_copy.record(learn_stream)
        return dict(J=J_img, survival_H=float(c.mean()), ppo_actor_loss=stats[0], ppo_value_loss=stats[1], ppo_entropy=stats[2], actor_grad=stats[3],
                    ppo_approx_kl=stats[4], ppo_clip_fraction=stats[5], ppo_samples=n, policy_std=float(policy.logstd.clamp(-3., .5).exp().mean()))

    def imagine(lr, cnt):
        w, j = starts(N)
        I_w.copy_(w)
        I_j.copy_(j)
        if a.distill_from:
            return distill(lr, w, j)
        if mjx_dyn is not None:
            mjx_dyn.ctx_index = buf.ctx[w, j].int()
        graph, out = graphs["imagine"]
        zinfo = {}
        if a.alpha_mix:  # first-order part weighted alpha_k per start; zeroth-order part added per stratum below
            kF = strata(lane_of_world[w], buf.phase[w, j])
            zw, zj, zi, zr = zog_starts(a.zog_starts, cnt)
            kZ = strata(lane_of_world[zw], buf.phase[zw, zj])
            m_k = torch.bincount(kZ, minlength=3).float()
            a_eff = torch.where(m_k > 0, alpha, 1.)
            row_w.copy_(a_eff[kF])
        graph.replay()
        if a.alpha_mix:
            surr, zinfo = zog_surrogate(zw, zj, zi, zr)
            pi = torch.bincount(kF, minlength=3).float() / N
            (-(surr * (pi * (1 - a_eff) / m_k.clamp_min(1))[kZ]).sum()).backward()  # accumulates onto the replayed gradient
            zinfo["alpha"] = alpha.tolist()
        for group in opt_actor.param_groups:
            group["lr"] = lr
        if a.decoder_rule == "freeze":  # E11: stop gradient into the shared decoder
            for q in decoder_params:
                q.grad.zero_()
        elif a.decoder_rule == "anchor":  # E11: lambda_dec = 0.1 and a pull toward the decoder's EMA
            for q, qa in zip(decoder_params, decoder_anchor):
                q.grad.mul_(.1).add_(q.detach() - qa, alpha=1e-2)
        pre = torch.nn.utils.clip_grad_norm_(actor_params, 1.)
        skipped = not bool(torch.isfinite(pre))
        if skipped:  # a nonfinite imagined gradient is dropped instead of corrupting the actor (counted in the log)
            for q in actor_params:
                q.grad.zero_()
        else:
            torch.nn.utils.clip_grad_value_(actor_params, .1)
            opt_actor.step()
            if ema_actor is not None:
                ema_step()
            if a.decoder_rule == "anchor":
                torch._foreach_mul_(decoder_anchor, .999)
                torch._foreach_add_(decoder_anchor, [q.detach() for q in decoder_params], alpha=.001)
        with policy_lock:  # publish to the simulation copy once its last forward has finished
            learn_stream.wait_event(ev_forward)
            for dst, src in zip(sim_actor, actor_params):
                dst.copy_(src)
            if pool.vg is not None:
                for dst, src in zip(sim_policy.critic.parameters(), policy.critic.parameters()):
                    dst.copy_(src.detach())
            ev_copy.record(learn_stream)

        # Critic: GAE targets fixed within this rollout (SuperMimic eq. 3), 5 epochs x 4 minibatches.
        with torch.no_grad():
            vin = out["vin"]
            v = policy.value(vin.flatten(0, 1)).reshape(H + 1, N)
            r, surv, ups = out["r"], out["surv"], out["ups"]
            tgt = torch.zeros(H + 1, N, device="cuda")
            tgt[H] = ups[H] * v[H]
            for h in reversed(range(H)):
                tgt[h] = ups[h] * (r[h] + GAMMA * surv[h] * ups[h + 1] * ((1 - LAMBDA) * v[h + 1] + LAMBDA * tgt[h + 1]))
            keep = ups[:H].flatten() > 0
            x, y = vin[:H].flatten(0, 1)[keep], tgt[:H].flatten()[keep]
        for group in opt_critic.param_groups:
            group["lr"] = lr
        closs = torch.zeros((), device="cuda")
        for _ in range(5):
            order = torch.randperm(len(y), device="cuda")
            for mb in order.chunk(4):
                opt_critic.zero_grad(set_to_none=True)
                loss = (policy.value(x[mb]) - y[mb]).square().mean()
                loss.backward()
                if torch.isfinite(torch.nn.utils.clip_grad_norm_(critic_params, 1.)):
                    opt_critic.step()
                closs += loss.detach() / 20
        return dict(**zinfo, J=float(out["objective"]), actor_grad=float(pre), actor_step_skipped=skipped, critic_loss=float(closs), takeover=float(take_stats[:, 0].mean()), takeover_max=float(take_stats[:, 0].max()), grad_ratio_median=float(take_stats[:, 1].median()), grad_ratio_max=float(take_stats[:, 1].max()), imagined_reward=float(r.mean()), survival_H=float(out["survival_H"]), starts_bad=[float(x) for x in starts_bad])

    # ---------------------------------------------------------------- loop
    # Simulation runs in its own thread on the pool's stream, one iteration ahead, with the previous actor copy
    # (algorithm page: collection and learning in parallel). Learning runs on learn_stream from captured graphs.
    sim = dict(done=0, target=0, pause=False, running=False, stop=False, error=None, stats=dict(episodes=0, failures=0), seen_iteration=-1)
    cond = threading.Condition()

    def sim_loop():
        torch.cuda.set_stream(sim_stream)
        try:
            while True:
                with cond:
                    while not sim["stop"] and (sim["pause"] or sim["done"] >= sim["target"]):
                        cond.wait()
                    if sim["stop"]:
                        return
                    sim["running"] = True
                if sim["seen_iteration"] != iteration:
                    pool.starts.tick()
                    if pool.vg is not None:  # DexMimic's phase-score update after each rollout chunk
                        for b in pool.vg:
                            b.update_phase()
                    sim["seen_iteration"] = iteration
                st = simulate(1)
                with cond:
                    sim["done"] += 1
                    sim["running"] = False
                    for k, v in st.items():
                        sim["stats"][k] += v
                    cond.notify_all()
        except BaseException as exc:  # surfaced in the learner thread
            with cond:
                sim["error"], sim["running"] = exc, False
                cond.notify_all()

    def wait_sim(steps):
        with cond:
            sim["target"] = max(sim["target"], steps)
            cond.notify_all()
            while sim["done"] < steps and sim["error"] is None:
                cond.wait()
            if sim["error"] is not None:
                raise sim["error"]

    def paused():
        class Pause:
            def __enter__(self):
                with cond:
                    sim["pause"] = True
                    while sim["running"]:
                        cond.wait()
                torch.cuda.synchronize()

            def __exit__(self, *exc):
                torch.cuda.synchronize()
                with cond:
                    sim["pause"] = False
                    cond.notify_all()
        return Pause()

    base_iteration = iteration

    def pool_evaluate(actor):
        """pool.evaluate, with --eval-start anchor resetting every task whose bin 0 is anchored from that anchor."""
        if a.eval_start == "raw":
            return pool.evaluate(actor)
        patched = []
        for i, e in enumerate(pool.envs):
            d = pool.starts.lanes[i]
            if not bool(d["anchored"][0]):
                continue

            def anchored_reset(ids, phase, ctx, override=None, d=d, f=e.reset_worlds):
                b = torch.zeros(len(ids), dtype=torch.long, device="cuda")
                anchor = dict(mask=torch.ones(len(ids), dtype=torch.bool, device="cuda"), **{key: d[key][b] for key in ("qpos", "qvel", "ctrl", "history", "servo")})
                return f(ids, d["frame"][b], ctx, anchor)
            e.reset_worlds = anchored_reset
            patched.append(e)
        try:
            return pool.evaluate(actor)
        finally:
            for e in patched:
                del e.reset_worlds

    def evaluate_policy():
        """The raw actor, or its weight average with --policy-ema (copied into the simulation actor, then restored)."""
        if ema_actor is None or ema_t == 0:
            return pool_evaluate(sim_policy)
        debias = 1 - ema_keep
        for dst, src in zip(sim_actor, ema_actor):
            dst.copy_(src / debias)
        try:
            return pool_evaluate(sim_policy)
        finally:
            for dst, src in zip(sim_actor, actor_params):
                dst.copy_(src.detach())

    def target(it):
        pre_rate = a.sim_steps if a.pretrain_sim_steps is None else a.pretrain_sim_steps
        done = lambda x: min(x, a.wm_pretrain) * pre_rate + max(0, x - a.wm_pretrain) * a.sim_steps
        return a.warmup + math.floor(done(it) - done(base_iteration))

    torch.cuda.set_stream(learn_stream)
    thread = threading.Thread(target=sim_loop, daemon=True)
    thread.start()
    t = time.monotonic()
    wait_sim(a.warmup)  # a resumed run refills its (unsaved) buffer the same way
    if not normalized:
        with paused():
            fit_normalization(model_too=not wm_initialized)
        normalized = True
    train_seconds += time.monotonic() - t
    record(dict(event="warmup", controls=controls, seconds=time.monotonic() - t))
    if a.check_compile:  # eager vs compiled imagination on identical starts and noise, then exit
        with paused():
            torch.backends.cuda.matmul.allow_tf32 = not a.no_tf32
            w, j = starts(N)
            I_w.copy_(w)
            I_j.copy_(j)
            frozen(list(model.net.parameters()) + critic_params, False)
            compiled_table, res = dict(F), {}
            for tag, table in (("eager", F_eager), ("compiled", compiled_table)):
                F.update(table)
                for _ in range(2):  # the first compiled call compiles
                    torch.manual_seed(1234)
                    for q in actor_params:
                        q.grad = None
                    out_ = imagine_body()
                torch.cuda.synchronize()
                res[tag] = (float(out_["objective"]), torch.cat([q.grad.flatten() for q in actor_params]).clone(), float(out_["survival_H"]))
            ge, gc = res["eager"][1], res["compiled"][1]
            info = dict(objective=[res["eager"][0], res["compiled"][0]], survival_H=[res["eager"][2], res["compiled"][2]],
                        grad_norm=[float(ge.norm()), float(gc.norm())], grad_rel_error=float((gc - ge).norm() / ge.norm().clamp_min(1e-30)),
                        grad_cos=float(torch.nn.functional.cosine_similarity(ge, gc, 0)))
            (out / "check_compile.json").write_text(json.dumps(info))
            record(dict(event="check_compile", **info))
        with cond:
            sim["stop"] = True
            cond.notify_all()
        thread.join()
        return
    with paused():  # capture both learning graphs once, with TF32 matmuls unless disabled
        tf32 = not a.no_tf32
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.backends.cudnn.allow_tf32 = tf32
        fill_wm()
        capture("wm", wm_step_body if a.wm_graph_step else wm_body, list(model.net.parameters()))
        if a.wm_offline_steps:
            O_i.copy_(offline.sample(a.wm_batch))
            capture("wm_off", wm_offline_step_body, list(model.net.parameters()))
        w, j = starts(N)
        I_w.copy_(w)
        I_j.copy_(j)
        if a.policy_update == "bptt" and mjx_dyn is not None:  # B6: JAX kernels cannot be captured; eager every call
            class EagerReplay:
                def __init__(self, holder):
                    self.holder = holder

                def replay(self):
                    for q in actor_params:
                        q.grad = None
                    frozen(list(model.net.parameters()) + critic_params, False)
                    try:
                        res = imagine_body()
                    finally:
                        frozen(list(model.net.parameters()) + critic_params, True)
                    self.holder.clear()
                    self.holder.update(res)
            holder = {}
            graphs["imagine"] = (EagerReplay(holder), holder)
            record(dict(event="mjx_compile", seconds_per_task=mjx_dyn.warmup()))
        elif a.policy_update == "bptt":
            frozen(list(model.net.parameters()) + critic_params, False)
            capture("imagine", imagine_body, actor_params)
            frozen(list(model.net.parameters()) + critic_params, True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.empty_cache()  # release the eager warm-up blocks; the graph pool keeps what replay needs
    start = time.monotonic()
    while not STOP and iteration < a.iterations and time.monotonic() - start < a.max_seconds and not (a.max_gpu_hours and train_seconds >= a.max_gpu_hours * 3600):
        if a.eval_every and iteration % a.eval_every == 0:
            te = time.monotonic()
            with paused():
                learn_stream.synchronize()
                with torch.cuda.stream(sim_stream):
                    ev = evaluate_policy()
                save(out / "checkpoint_latest.pt")
            regular = float(np.mean([x["regular"] for x in ev]))
            strict = float(np.mean([x["strict"] for x in ev]))
            (out / f"eval_{iteration:06d}.json").write_text(json.dumps(ev))
            with paused():
                wm_err = wm_task_errors() if buf.filled > 20 and mjx_dyn is None else {}
                try:
                    wm_gap = wm_return_gap() if buf.filled > 80 and mjx_dyn is None else {}
                except Exception as err:  # a diagnostic must never stop training
                    wm_gap = dict(error=repr(err)[:200])
            record(dict(event="evaluation", iteration=iteration, controls=controls, gpu_hours=train_seconds / 3600, regular=regular, strict=strict, per_task={x["task"][-28:]: round(x["regular"], 3) for x in ev}, seconds=time.monotonic() - te, wm_error_mm_deg=wm_err, wm_return_gap=wm_gap))
            if a.eval_only:
                break
        t0 = time.monotonic()
        frac = min(1., iteration / (a.iterations * .8))
        lr = 2e-4 * (.03 + .97 * .5 * (1 + math.cos(math.pi * frac)))
        pre_left = max(1, a.iterations - a.wm_pretrain)  # the policy schedule starts after the world-model-only iterations
        frac_pol = min(1., max(0, iteration - a.wm_pretrain) / (pre_left * .8))
        lr_pol = a.policy_lr * (.03 + .97 * .5 * (1 + math.cos(math.pi * frac_pol)))
        if a.serial:
            wait_sim(target(iteration + 1))
        else:
            wait_sim(target(iteration))
            with cond:  # let the simulation run one iteration ahead while this one learns
                sim["target"] = target(iteration + 1)
                cond.notify_all()
        cnt = buf.count  # controls whose writes are ordered before this iteration's learning
        learn_stream.wait_stream(sim_stream)
        t1 = time.monotonic()
        wm_loss, wm_norm = wm_update(lr) if not a.freeze_wm else (float("nan"), float("nan"))
        torch.cuda.current_stream().synchronize()
        t2 = time.monotonic()
        if a.alpha_mix and iteration % a.alpha_every == 0:
            est = alpha_refresh(cnt)
            if est is not None:
                record(dict(event="alpha", iteration=iteration, alpha=alpha.tolist(), **est))
        if iteration < a.wm_pretrain:
            pol = dict(wm_pretrain=True)
        elif a.policy_update == "ppo":
            frozen(list(model.net.parameters()), False)
            pol = imagine_ppo(lr_pol, cnt)
            frozen(list(model.net.parameters()), True)
        else:
            for _ in range(a.policy_steps):
                pol = imagine(lr_pol, cnt)
        torch.cuda.current_stream().synchronize()
        t3 = time.monotonic()
        train_seconds += t3 - t0
        iteration += 1
        if iteration % 10 == 0 or iteration <= 3:
            with cond:
                stats, sim["stats"] = sim["stats"], dict(episodes=0, failures=0)
            record(dict(event="iteration", iteration=iteration, controls=controls, gpu_hours=train_seconds / 3600, lr=lr, wait_s=t1 - t0, wm_s=t2 - t1, policy_s=t3 - t2, wm_loss=wm_loss, wm_grad=wm_norm, wm_offline_loss=wm_offline_loss[0], peak_mib=torch.cuda.max_memory_allocated() // 2**20, **stats, **pol))
    with cond:
        sim["stop"] = True
        cond.notify_all()
    thread.join()
    if sim["error"] is not None:
        raise sim["error"]
    torch.cuda.synchronize()
    if a.eval_only:
        record(dict(event="end", iteration=iteration, eval_only=True, eval_start=a.eval_start))
        return
    if a.eval_every:
        with torch.cuda.stream(sim_stream):
            ev = evaluate_policy()
        record(dict(event="evaluation", iteration=iteration, controls=controls, gpu_hours=train_seconds / 3600, regular=float(np.mean([x["regular"] for x in ev])), strict=float(np.mean([x["strict"] for x in ev])), per_task={x["task"][-28:]: round(x["regular"], 3) for x in ev}, final=True))
        (out / f"eval_{iteration:06d}.json").write_text(json.dumps(ev))
    save(out / "checkpoint_final.pt")
    record(dict(event="end", iteration=iteration, gpu_hours=train_seconds / 3600))


if __name__ == "__main__":
    main()
