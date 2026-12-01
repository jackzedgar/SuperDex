"""Stage 4 E6 reward ablation: DexMimic's 19-term reward (paper Table S1) in place of the registered reward, in the simulator
(critic data) and in imagination (the actor's objective) alike; termination, soft survival and every success metric are
unchanged (computed by the registered reward_metrics, whose reward value alone is replaced).

Single-hand terms (weight; component reward; errors in world frame, SI units):
  hand pose      wrist position (0.10; exp(-40 E)), wrist orientation (0.60; exp(-E)), fingertips thumb / index / middle /
                 ring / little (0.90 / 0.80 / 0.75 / 0.60 / 0.60; exp(-100 / -90 / -80 / -60 / -60 E)), link group L1
                 (0.50; exp(-50 E)) and L2 (0.30; exp(-40 E)), E = mean point distance in the group
  object pose    position (5.00; exp(-80 E)), orientation (1.00; exp(-6 E)), E_R = 2 arccos |<q, q_ref>|
  velocity       wrist linear (0.10) and angular (0.05), hand links (0.10), object linear (0.10) and angular (0.10);
                 exp(-E), E = mean absolute component difference
  contact        fingertip force (1.00; exp(-1 / (F_tip / 1 N + 1e-5))), F_tip = sum_j u_j |f_j|, u_j = clip((0.03 - d_ref_j)
                 / 0.01, 0, 1) with d_ref the reference fingertip-object distance
  power          joint power (0.50; exp(-10 P_q)), P_q = sum_j |tau_j qdot_j|; wrist power (0.50; exp(-2 P_w)),
                 P_w = |F . v| + |M . w|
Bimanual rewards sum the per-hand terms, including an object term for each hand (as the paper).

Proxies (the state has no contact forces or actuator efforts; the world model predicts neither):
  link groups    the registered hand keypoints: fingertips = the 5 tip points; L1 = the 5 distal-link points (third link
                 COM per finger); L2 = the 10 proximal / middle-link points (first and second link COMs)
  link velocity  finite difference of the world keypoints along the state's own velocities (wrist v, w and joint qdot,
                 eps = 1 ms), current and reference alike
  fingertip f    soft-contact proxy |f_j| = 1000 N/m x relu(0.002 m - d_j) on the fingertip-object SDF distance d_j
  joint tau      the Wuji PD actuator law on the newest requested target in the state (kp 1.974, kd 0.126, clipped to each
                 joint's force range); wrist F / M the same law on the servo pose (kp 3000 / 100, kd 100 / 5, +-100 N /
                 +-15 N m), with the servo-frame rates taken as the world wrist velocities (base frames are axis-aligned
                 translations of the world)
Scale: the 19 weights sum to 13.6 per hand; the reward is multiplied by 0.02 x 5.8 / 13.6 so that a perfect single-hand step
earns the registered reward's maximum (0.02 x 5.8), keeping the critic's and the learning rates' scale.

Usage: s2_superdex.py ... --reward dexmimic --object-weight 1   (installs before any pool or graph)
"""
import torch

W_HAND = (0.10, 0.60, 0.90, 0.80, 0.75, 0.60, 0.60, 0.50, 0.30)
K_HAND = (40., 1., 100., 90., 80., 60., 60., 50., 40.)
W_OBJ, K_OBJ = (5.00, 1.00), (80., 6.)
W_VEL = (0.10, 0.05, 0.10, 0.10, 0.10)  # wrist v, wrist w, links, object v, object w
W_CONTACT, W_POWER = 1.00, (0.50, 0.50)
SCALE = 0.02 * 5.8 / 13.6
FINGER_KP, FINGER_KD = 1.974, 0.126
FINGER_FMAX = (0.445, 0.426, 0.189, 0.147, 0.619, 0.182, 0.225, 0.217, 0.649, 0.183, 0.208, 0.202, 0.639, 0.183, 0.225, 0.204,
               0.644, 0.18, 0.238, 0.187)
WRIST = dict(kp=(3000., 100.), kd=(100., 5.), fmax=(100., 15.))
EPS = 1e-3

def install(device="cuda"):
    import a1_task_runtime as rt
    from a1_state import H, Q, DQ, P, R, V, W, HISTORY, SERVO
    from world_model_mini import qmatrix, qmul, qexp
    base = rt.reward_metrics
    wk, kk, fmax = (torch.tensor(x, device=device) for x in (W_HAND, K_HAND, FINGER_FMAX))  # created once, outside capture

    def world_points(hs, geom, q_offset=None, dt=0.):
        """World positions of the 21 registered hand points (5 tips, 3 x 5 link COMs, palm) of both hands, optionally
        advanced along the state's own velocities by dt (wrist v / w and joint qdot)."""
        out = []
        for h in range(2):
            a = hs[:, h]
            q = a[:, Q] + dt * a[:, DQ]
            local = geom.hands[h](q, keypoints=False)
            rq = a[:, R]
            if dt:  # world angular velocity: q(t + dt) = exp(dt w) q(t)  (qexp maps a rotation vector to its quaternion)
                rq = qmul(qexp(dt * a[:, W]), rq)
            out.append((qmatrix(rq)[:, None] @ local[..., None]).squeeze(-1) + (a[:, P] + dt * a[:, V])[:, None])
        return torch.stack(out, 1)  # n, 2, 21, 3

    def dexmimic_reward_metrics(s, ref, action, last_action, mask, geom, ids, ref_keypoints, ref_sdf, hand_length, lower,
                                upper, narrow=False):
        _, info = base(s, ref, action, last_action, mask, geom, ids, ref_keypoints, ref_sdf, hand_length, lower, upper,
                       narrow=narrow)
        n = len(s)
        hs, rh = s[:, :274].reshape(n, 2, H), ref[:, :274].reshape(n, 2, H)
        # object pose and velocity (one copy per active hand)
        e_op = torch.linalg.vector_norm(s[:, 274:277] - ref[:, 274:277], dim=-1)
        e_or = rt.angle_error(s[:, 277:281], ref[:, 277:281])  # = 2 arccos |<q, q_ref>|, smooth at 0
        e_ov = (s[:, 281:284] - ref[:, 281:284]).abs().mean(-1)
        e_ow = (s[:, 284:287] - ref[:, 284:287]).abs().mean(-1)
        nh = mask.sum(-1)
        obj = torch.stack([W_OBJ[0] * torch.exp(-K_OBJ[0] * e_op), W_OBJ[1] * torch.exp(-K_OBJ[1] * e_or),
                           W_VEL[3] * torch.exp(-e_ov), W_VEL[4] * torch.exp(-e_ow)], -1) * nh[:, None]
        # hand pose (world frame)
        pts, rpts = world_points(hs, geom), world_points(rh, geom)
        d = torch.linalg.vector_norm(pts - rpts, dim=-1)  # n, 2, 21
        e_wp = torch.linalg.vector_norm(hs[..., P] - rh[..., P], dim=-1)
        e_wr = rt.angle_error(hs[..., R], rh[..., R])
        groups = [e_wp, e_wr] + [d[..., k] for k in range(5)] + [d[..., 15:20].mean(-1), d[..., 5:15].mean(-1)]
        hand = wk * torch.exp(-kk * torch.stack(groups, -1))  # n, 2, 9
        # velocities: wrist, and the 20 link / tip points by a finite difference along the state's velocities
        e_wv = (hs[..., V] - rh[..., V]).abs().mean(-1)
        e_ww = (hs[..., W] - rh[..., W]).abs().mean(-1)
        vel = (world_points(hs, geom, dt=EPS) - pts)[..., :20, :] / EPS
        rvel = (world_points(rh, geom, dt=EPS) - rpts)[..., :20, :] / EPS
        e_lv = (vel - rvel).abs().mean((-1, -2))
        hvel = torch.stack([W_VEL[0] * torch.exp(-e_wv), W_VEL[1] * torch.exp(-e_ww), W_VEL[2] * torch.exp(-e_lv)], -1)
        # reference-gated fingertip force (soft-contact proxy on the fingertip SDF distance)
        dist, _ = geom.sdf(geom.points(s, keypoints=True)[..., :5, :].flatten(1, 2), ids)
        tips = dist.reshape(n, 2, 5)
        u = ((0.03 - ref_sdf) / 0.01).clamp(0, 1)
        f_tip = (u * 1000. * torch.relu(0.002 - tips)).sum(-1)
        contact = W_CONTACT * torch.exp(-1. / (f_tip + 1e-5))
        # mechanical power: PD actuator law on the newest requested target (fingers) and the servo pose (wrist)
        target = hs[..., HISTORY][..., 52:78]  # newest of the three requested absolute controls
        tau = (FINGER_KP * (target[..., 6:] - hs[..., Q]) - FINGER_KD * hs[..., DQ]).clamp(-fmax, fmax)
        p_q = (tau * hs[..., DQ]).abs().sum(-1)
        servo = hs[..., SERVO]
        force = (WRIST["kp"][0] * (target[..., :3] - servo[..., :3]) - WRIST["kd"][0] * hs[..., V]).clamp(-WRIST["fmax"][0], WRIST["fmax"][0])
        moment = (WRIST["kp"][1] * (target[..., 3:6] - servo[..., 3:6]) - WRIST["kd"][1] * hs[..., W]).clamp(-WRIST["fmax"][1], WRIST["fmax"][1])
        p_w = (force * hs[..., V]).sum(-1).abs() + (moment * hs[..., W]).sum(-1).abs()
        power = torch.stack([W_POWER[0] * torch.exp(-10. * p_q), W_POWER[1] * torch.exp(-2. * p_w)], -1)
        per_hand = torch.cat([hand, hvel, contact[..., None], power], -1) * mask[..., None]  # n, 2, 15
        terms = torch.cat([obj, per_hand.sum(1)], -1) * SCALE  # n, 19: object terms first (as the registered layout)
        return terms.sum(-1), dict(info, terms=terms)

    rt.reward_metrics = dexmimic_reward_metrics
    for name in ("a1_batched_env", "s2_imagine"):  # modules that imported the name (present on the trainer's path)
        try:
            __import__(name).reward_metrics = dexmimic_reward_metrics
        except ImportError:
            pass
