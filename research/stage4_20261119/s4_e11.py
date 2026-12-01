"""Stage 4 E11 (object-trajectory-only interface): patches shared by the trainer (s2_superdex.py --goal-object /
--object-only-task) and the evaluator (s4_eval.py --goal-object / --object-only-task), installed before any pool or graph.

install_goal_object(): the goal keeps the registered layout (10 future frames x 2 hands x 43, then valid, hand mask, BPS
  code; the time scalar is appended by a1_policy), but each frame carries only the reference object pose relative to the
  robot's current wrist (position x 10 in the wrist frame, rotation as mat6); the hand reference (wrist pose, finger
  joints, fingertip SDF) is zero.
install_object_task(): reward = the object terms (position, orientation, linear and angular velocity) + the smoothness
  and joint-limit regularizers; termination and soft survival ignore the wrist error (object error only).
"""
import torch

BASE_POLICY_INPUTS = None  # the registered (full-reference) legacy policy_inputs, kept for E11 distillation's teacher


def install_goal_object():
    global BASE_POLICY_INPUTS
    import a1_policy_legacy as leg
    base = leg.policy_inputs
    BASE_POLICY_INPUTS = base

    def object_goal_inputs(task, state_history, action_history, phase):
        obs, goal = base(task, state_history, action_history, phase)
        s = state_history[:, -1]
        n = len(s)
        mask = task.mask.expand(n, -1)
        hands = s[:, :274].reshape(n, 2, leg.H)
        index = phase[:, None] + task.policy_offsets
        valid = index < task.length
        obj = task.ref[index.clamp(max=task.length - 1)][:, :, 274:]
        parts = []
        for t in range(10):
            for h in range(2):
                rw = leg.qmatrix(hands[:, h, leg.R])
                rel = torch.cat([leg.local_vec(obj[:, t, :3] - hands[:, h, leg.P], rw) * 10, leg.mat6(rw.transpose(-1, -2) @ leg.qmatrix(obj[:, t, 3:7]))], -1)
                z = torch.zeros(n, 29, device=s.device, dtype=s.dtype)
                parts.append(torch.cat([z, rel, torch.zeros(n, 5, device=s.device, dtype=s.dtype)], -1) * mask[:, h, None] * valid[:, t, None])
        return obs, torch.cat(parts + [goal[:, 860:]], -1).clamp(-20, 20)
    leg.policy_inputs = object_goal_inputs


def install_object_task():
    import a1_task_runtime
    import a1_batched_env
    base = a1_task_runtime.reward_metrics

    def object_reward_metrics(*args, **kw):
        r, info = base(*args, **kw)
        terms = info["terms"]
        info = dict(info, wrist_error=torch.zeros_like(info["wrist_error"]))
        info["failure"] = (info["pos_error"] > .06) | (info["rot_error"] > .8) | ~info["finite"]
        info["reason"] = torch.where(~info["finite"], 4, torch.where(info["pos_error"] > .06, 1, torch.where(info["rot_error"] > .8, 2, 0)))
        return terms[:, :4].sum(-1) + terms[:, 8:].sum(-1), info
    mods = [a1_task_runtime, a1_batched_env]
    try:
        import s2_imagine
        mods.append(s2_imagine)
    except ImportError:
        pass
    for mod in mods:
        mod.reward_metrics = object_reward_metrics
