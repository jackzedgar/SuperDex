"""Stage 3 world-model variants. W1 + FiLM (the plan's first G3 fallback after capacity): every hidden layer of W1's
3x2048 SiLU MLP is modulated, h <- h * (1 + gamma_l(c)) + beta_l(c), by a linear map of the normalized object context c
(mass, frictions, inertial frame and the 128-d BPS geometry code: context[136:276]). The map starts at zero, so W1 + FiLM
starts as exactly W1's initial function with the same seed.
"""
import math

import torch
from torch import nn

import a1_state as state
from a1_world_model import A1WorldModel, COMMON_INPUT, SDF_INPUT, common_features, control_context

OBJECT_CONTEXT = slice(COMMON_INPUT - 140, COMMON_INPUT)  # normalized context[136:276] inside the network input


class FiLMNet(nn.Module):
    def __init__(self, size, width):
        super().__init__()
        self.trunk = nn.ModuleList([nn.Linear(size, width), nn.Linear(width, width), nn.Linear(width, width)])
        self.out = nn.Linear(width, state.DELTA)
        self.film = nn.Linear(OBJECT_CONTEXT.stop - OBJECT_CONTEXT.start, 6 * width)

    def forward(self, x):
        g = self.film(x[..., OBJECT_CONTEXT]).chunk(6, -1)
        h = x
        for i, layer in enumerate(self.trunk):
            h = nn.functional.silu(layer(h)) * (1 + g[2 * i]) + g[2 * i + 1]
        return self.out(h)


class FiLMWorldModel(A1WorldModel):
    def __init__(self, kind, geometry=None, seed=23, width=2048):
        super().__init__(kind, geometry, seed, width)
        size = COMMON_INPUT + (SDF_INPUT if kind == "W1" else 0)
        self.net = FiLMNet(size, width)
        self.reset_matched(seed)

    def reset_matched(self, seed):
        if not isinstance(self.net, FiLMNet):  # the base constructor's call, before the FiLM net exists
            return super().reset_matched(seed)
        rng = torch.Generator(device="cpu").manual_seed(seed)
        layers = [*self.net.trunk, self.net.out]
        with torch.no_grad():
            for i, layer in enumerate(layers):  # the same draws, in the same order, as A1WorldModel.reset_matched
                fan = COMMON_INPUT if i == 0 else layer.in_features
                common = torch.empty(layer.out_features, fan).uniform_(-1 / math.sqrt(fan), 1 / math.sqrt(fan), generator=rng)
                layer.weight.zero_()
                layer.weight[:, :fan].copy_(common)
                layer.bias.zero_()
            layers[-1].weight.zero_()
            self.net.film.weight.zero_()
            self.net.film.bias.zero_()

    def config(self):
        return dict(**super().config(), film="hidden-layer FiLM from normalized object context[136:276], zero-initialized")


class IncrementLoss:
    """Loss fix found in Stage 3 (diagnosed 2026-11-17 07:50 Beijing): the registered loss divides each object state error by
    that component's spread over the data set (object position ~0.1 m, because most replay episodes end in a fall), so a
    resting object drifting 0.5 mm per control costs almost nothing and every fit sits at a 4-6 mm 8-step floor, worse
    than persistence (1.6 mm). Here the object position and orientation errors are divided by their per-control
    increment scale instead (mean delta_std: ~3.6 mm, ~0.06 rad); every other component keeps the registered scale.
    kind "mse" keeps the squared error; "huber" makes it linear beyond one increment scale, so falling-object windows
    cannot dominate the precise ones."""
    loss_kind = "mse"

    def dynamics_loss(self, pred, target, mask):
        n = state.DYNAMICS
        inc = getattr(self, "increment_std", self.delta_std)  # W2 (stage012 s2_superdex.w2_superdex): the W0 increments, kept separately
        scale = torch.cat([self.loss_std[:n - 15], inc[104:107].mean().expand(3), inc[107:110].mean().expand(6), self.loss_std[n - 6:]])
        error = (state.encode_dynamics(pred) - state.encode_dynamics(target)) / scale
        e = error.abs()
        cost = e.square() if self.loss_kind == "mse" else torch.where(e < 1, e.square(), 2 * e - 1)
        weight = torch.cat([mask[..., 0, None].expand(*mask.shape[:-1], 55), mask[..., 1, None].expand(*mask.shape[:-1], 55), mask.new_full((*mask.shape[:-1], 15), 4)], -1)
        while weight.ndim < cost.ndim:
            weight = weight.unsqueeze(-2)
        return ((cost * weight).sum(-1) / weight.sum(-1)).sum(-1).mean()

    def config(self):
        return dict(**super().config(), loss_fix=f"object pose errors per increment scale ({self.loss_kind})")


class ObjectGate:
    """Object gate (Stage 3, 2026-11-17 08:35 Beijing): one extra network output z multiplies the object's 12-d increment by
    sigmoid(z), so a resting object can be held still exactly (the plan's "a resting object always has a zero predicted
    increment") instead of the MLP having to emit a precise zero. The extra output starts at bias 2 (gate 0.88)."""

    def __init__(self, kind, geometry=None, seed=23, width=2048):
        super().__init__(kind, geometry, seed, width)
        last = nn.Linear(width, state.DELTA + 1)
        with torch.no_grad():
            last.weight.zero_()
            last.bias.zero_()
            last.bias[-1] = 2.
        if isinstance(self.net, FiLMNet):
            self.net.out = last
        else:
            self.net[-1] = last

    def config(self):
        return dict(**super().config(), object_gate="sigmoid gate on the object increment, bias 2" + (" x contact gate" if self.contact_gate else ""))


BPS = slice(COMMON_INPUT - 128, COMMON_INPUT)  # normalized BPS geometry code (context[148:276]) inside the network input
PHYS = slice(COMMON_INPUT - 140, COMMON_INPUT - 128)  # normalized object physics context[136:148] (mass, frictions, COM, inertia, frame)


class CodeMask:
    """Object-code ablations (Stage 3, 2026-11-17 13:08 Beijing): with 60 training objects the 128-d BPS code can act as an object
    identifier, so the network memorizes per-object dynamics that do not transfer to unseen objects. "zero" sets the
    normalized code to the training mean (0) always; "drop" does so for a random half of the training samples (only
    while gradients are on; evaluation always sees the code). The SDF features and physical context stay."""
    code_mode = "zero"
    phys_mode = None  # 2026-11-17 14:30 Beijing: "zero" also removes the 12 physics inputs; "noise" adds N(0, 0.5^2) to them in training

    def config(self):
        return dict(**super().config(), object_code=self.code_mode, **({"object_physics": self.phys_mode} if self.phys_mode else {}))


def s3_forward(self, s, u, mask, context, object_id):
    """Forward of every Stage 3 variant: optional object-code mask, optional learned object gate (an extra output) and
    optional contact gate. Contact gate (2026-11-17 13:15 Beijing, the plan's W2 principle that without contact force, gravity
    aside, an object does not accelerate): a still object (|v| < 1 cm/s, |w| < 0.1 rad/s) with no active-hand query point
    within 2 cm of its surface keeps a zero increment exactly; elsewhere the learned dynamics apply."""
    x = (common_features(s, u, mask, context) - self.input_mean) / self.input_std
    code = getattr(self, "code_mode", None)
    keep = None
    if code == "zero":
        keep = torch.zeros_like(x[..., :1])
    elif code == "drop" and torch.is_grad_enabled():
        keep = (torch.rand_like(x[..., :1]) < .5).to(x.dtype)
    if keep is not None:
        x = torch.cat([x[..., :BPS.start], x[..., BPS] * keep, x[..., BPS.stop:]], -1)
    phys = getattr(self, "phys_mode", None)
    if phys == "zero" or (phys == "noise" and torch.is_grad_enabled()):
        p = torch.zeros_like(x[..., PHYS]) if phys == "zero" else x[..., PHYS] + .5 * torch.randn_like(x[..., PHYS])
        x = torch.cat([x[..., :PHYS.start], p, x[..., PHYS.stop:]], -1)
    feat = self.geometry.features(s, mask, object_id) if self.kind == "W1" else None
    if feat is not None:
        x = torch.cat([x, feat / self.geometry_scale], -1)
    out = self.net(x)
    delta = out[..., :state.DELTA] * self.delta_std
    if out.shape[-1] > state.DELTA:
        gate = torch.sigmoid(out[..., state.DELTA:])
        if getattr(self, "contact_gate", False):
            dist = feat.reshape(*feat.shape[:-1], 2, 21, 4)[..., 0]
            dist = torch.where(mask[..., None] > 0, dist, torch.full_like(dist, 1.))
            moving = (torch.linalg.vector_norm(s[..., 281:284], dim=-1) > .01) | (torch.linalg.vector_norm(s[..., 284:287], dim=-1) > .1)
            gate = gate * ((dist.flatten(-2).amin(-1) < .02) | moving).to(gate.dtype)[..., None]
        delta = torch.cat([delta[..., :104], delta[..., 104:] * gate], -1)
    delay, tau, offset = control_context(context)
    return state.compose(s, delta, u, mask, delay, tau, offset)


ObjectGate.forward = s3_forward
ObjectGate.contact_gate = False
CodeMask.forward = s3_forward


def variant(cls, loss=None, gate=False, code=None, contact=False, phys=None):
    """cls with the object gate (contact: also the contact gate), the increment-scaled object loss and / or object-code and
    physics-context ablations."""
    if gate:
        cls = type(f"{cls.__name__}_gate", (ObjectGate, cls), dict(contact_gate=contact))
    if code or phys:
        cls = type(f"{cls.__name__}_code{code}_phys{phys}", (CodeMask, cls), dict(code_mode=code, phys_mode=phys))
    return with_loss(cls, loss) if loss else cls


def with_loss(cls, kind):
    """cls with the increment-scaled object loss of the given kind (training only; evaluation does not use the loss)."""
    return type(f"{cls.__name__}_{kind}", (IncrementLoss, cls), dict(loss_kind=kind))


def with_depth(cls, depth):
    """cls with `depth` hidden layers of its width instead of the registered 3 (Stage 4, 2026-11-19: G3's 4x4096 capacity
    control). The network is rebuilt with one more width x width SiLU layer and initialized by the same reset_matched draws;
    mixins applied on top (object gate) then replace the output layer as usual."""
    if depth == 3:
        return cls
    assert depth > 3 and cls is not FiLMWorldModel

    class Deep(cls):
        def __init__(self, kind, geometry=None, seed=23, width=2048):
            super().__init__(kind, geometry, seed, width)
            first, last = self.net[0], self.net[-1]
            layers = [nn.Linear(first.in_features, width), nn.SiLU()]
            for _ in range(depth - 1):
                layers += [nn.Linear(width, width), nn.SiLU()]
            self.net = nn.Sequential(*layers, nn.Linear(width, last.out_features)).to(first.weight.device)
            self.reset_matched(seed)

        def config(self):
            c = super().config()
            c["hidden"] = [self.width] * depth
            c["parameters"] = sum(p.numel() for p in self.net.parameters())
            return c

    Deep.__name__ = f"{cls.__name__}_d{depth}"
    return Deep


def build(configuration, geometry, seed):
    """The model class a checkpoint's model_configuration names (W0 / W1, with or without FiLM, any depth)."""
    cls = FiLMWorldModel if configuration.get("film") else with_depth(A1WorldModel, len(configuration["hidden"]))
    code, gate = configuration.get("object_code"), configuration.get("object_gate") or ""
    # The loss does not enter evaluation; "drop" evaluates with the code.
    phys = configuration.get("object_physics")
    cls = variant(cls, gate=bool(gate), code="zero" if code == "zero" else None, contact="contact gate" in gate, phys="zero" if phys == "zero" else None)
    return cls(configuration["kind"], geometry, seed, width=configuration["hidden"][0])
