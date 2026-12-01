"""Stage 4 E6: observation history of T frames (the registered observation has 3; the plan's ablation asks 1 and 10).

The registered contract keeps 3 frames everywhere: the shared simulator histories (proprioception with noise, true states,
actions), the actor observation (3 hand frames x 2 hands x 81 = 486, then the perception block: 3 object estimates x 2 hands
x 9, 3 ages, 3 valid flags = 60; OBS_DIM 546 = 3 x 182) and the perception ring (RING 7 = 3 estimates + 90 ms latency at
30 Hz). install(T) rewrites those registered modules for T frames before anything imports them, by exact source edits
(each must match exactly once, so a changed registered file fails loudly instead of silently):
  a1_perception     RING = T + 4; the latest T available estimates (est / age / valid of length T); relative() over T
  a1_policy_legacy  OBS_DIM = 182 T (the actor's: 162 T hand entries + the perception block 20 T; registered 546 = 182 x 3,
                    which equals the legacy observation's 180 x 3 + 6 only at T = 3); T hand frames and T object frames
  a1_batched_env    T-frame shared histories (noisy proprioception, states, actions) and resets
  train_large_ppo   the actor observation keeps the first 162 T legacy entries (hand frames), then the perception block
Our own modules read the frame count from here: s2_imagine (PerceptionZ, actor_inputs) and s2_superdex (histories rebuilt
from the replay buffer in imagination, zero action histories, goal-only stacks). The actor's input grows accordingly
(decoder 32 + 182 T); the critic input grows with the perception state Z (Z_DIM = 15 + 8 RING).

Use: s2_superdex.py ... --obs-history 10 (installs before the registered imports); s4_eval.py detects T from the
checkpoint's decoder width. T = 3 is the registered contract (nothing is rewritten).
"""
import importlib.util
import sys
import types

T = 3


def _rewrite(name, edits):
    spec = importlib.util.find_spec(name)
    src = open(spec.origin).read()
    for old, new in edits:
        n = src.count(old)
        assert n == 1, f"{name}: expected one '{old}', found {n}"
        src = src.replace(old, new)
    mod = sys.modules.get(name)
    if mod is None:
        mod = types.ModuleType(name)
        mod.__file__, mod.__spec__ = spec.origin, spec
        sys.modules[name] = mod
    exec(compile(src, spec.origin, "exec"), mod.__dict__)
    return mod


def install(frames):
    global T
    T = int(frames)
    if T == 3:
        return
    for name in ("s2_imagine", "train_large_ppo", "a1_policy"):  # they copy RING / OBS_DIM / Z_DIM at import
        assert name not in sys.modules, f"{name} imported before s4_hist.install"
    _rewrite("a1_perception", [
        ("RING = 7  # 3 estimates + 90 ms latency at 30 Hz.", f"RING = {T + 4}  # s4_hist: {T} estimates + 90 ms latency at 30 Hz."),
        ("self.est = torch.zeros(n, 3, 7, device=dev)", f"self.est = torch.zeros(n, {T}, 7, device=dev)"),
        ("self.age = torch.zeros(n, 3, device=dev)", f"self.age = torch.zeros(n, {T}, device=dev)"),
        ("self.valid = torch.zeros(n, 3, device=dev)", f"self.valid = torch.zeros(n, {T}, device=dev)"),
        ("index = torch.stack([first, first + 1, first + 2], 1).clamp(max=RING - 1)",
         f"index = torch.stack([first + k for k in range({T})], 1).clamp(max=RING - 1)"),
        ("        for j in range(3):\n            for h in range(2):", f"        for j in range({T}):\n            for h in range(2):"),
    ])
    _rewrite("a1_policy_legacy", [
        ("OBS_DIM=546", f"OBS_DIM={182 * T}"),  # the actor observation (hand frames 162 T + perception block 20 T)
        ("assert obs.shape[-1]==OBS_DIM", f"assert obs.shape[-1]=={180 * T + 6}"),  # the legacy observation (180 T + 6)
        ("hands=state_history[:,:,:274].reshape(len(s),3,2,H);parts=[]\n for t in range(3):",
         f"hands=state_history[:,:,:274].reshape(len(s),{T},2,H);parts=[]\n for t in range({T}):"),
        (" for t in range(3):\n  o=state_history[:,t,274:]", f" for t in range({T}):\n  o=state_history[:,t,274:]"),
    ])
    _rewrite("a1_policy", [])  # re-reads OBS_DIM from the rewritten legacy module
    _rewrite("a1_batched_env", [
        ("self.noisy_sh = torch.zeros(n, 3, 287, device=dev)", f"self.noisy_sh = torch.zeros(n, {T}, 287, device=dev)"),
        ("self.sh = torch.zeros(n, 3, 287, device=dev)", f"self.sh = torch.zeros(n, {T}, 287, device=dev)"),
        ("self.ah = torch.zeros(n, 3, 52, device=dev)", f"self.ah = torch.zeros(n, {T}, 52, device=dev)"),
        ("self.noisy_sh[ids] = proprio_noisy(fresh)[:, None].expand(-1, 3, -1)", f"self.noisy_sh[ids] = proprio_noisy(fresh)[:, None].expand(-1, {T}, -1)"),
        ("self.sh[ids] = fresh[:, None].expand(-1, 3, -1)", f"self.sh[ids] = fresh[:, None].expand(-1, {T}, -1)"),
    ])
    _rewrite("train_large_ppo", [
        ("o = torch.cat([o[:, :486], self.perception.relative(sh.noisy_sh[:, -1])], -1).clamp(-20, 20)",
         f"o = torch.cat([o[:, :{162 * T}], self.perception.relative(sh.noisy_sh[:, -1])], -1).clamp(-20, 20)"),
    ])


def checkpoint_frames(path):
    """Frame count of a policy checkpoint from its decoder input width (32 + 182 T)."""
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    width = ck["policy"]["decoder.0.weight"].shape[1] - 32
    assert width % 182 == 0, width
    return width // 182
