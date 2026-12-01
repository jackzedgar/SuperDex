"""Stage 4 E3 novelty (plan: nearest-training-neighbour DTW of the object SE(3) trajectory + DTW of the hand-joint
trajectory), fixed before any E3 result is read:
  - each reference is resampled to 32 frames (linear in time; rotations by nearest frame);
  - object frame cost = |(p_t - p_0) - (p'_t - p'_0)| / 0.10 m + angle(R_0^T R_t, R'_0^T R'_t) / (pi / 2) (motion relative to
    the start pose, so the table placement does not count);
  - hand frame cost = mean |q - q'| over the 40 finger joints (right 20, left 20; an absent hand is zeros) / 0.5 rad;
  - DTW with steps (1,0) (0,1) (1,1), divided by the path length bound 2 x 32;
  - novelty(e) = min over training trajectories of DTW_object + DTW_hand; the nearest neighbour is recorded.
Computed for every L2 and L3 trajectory (and the training ones against the rest of training, as the in-distribution
reference). Usage (pro5000-2, CPU): python3 s4_novelty.py   -> runs/stage4_20261119/novelty.json
"""
import json
from pathlib import Path

import numpy as np

S = Path("runs/stage4_20261119")
L = 32


def load(t):
    d = Path("data/a1_processed/tasks") / t
    hands = json.loads((d / "source_selection.json").read_text())["hands"] if (d / "source_selection.json").exists() else None
    if hands is None:
        hands = eval(json.loads((d / "qualification.json").read_text())["hands"])
    r = np.load(d / "reference.npz")
    q, obj = r["qpos"], r["object_pose"]
    n = len(q)
    idx = np.linspace(0, n - 1, L)
    lo, hi, w = np.floor(idx).astype(int), np.ceil(idx).astype(int), idx - np.floor(idx)
    fingers = np.zeros((n, 40))
    for k, side in enumerate(hands):
        h = ["right", "left"].index(side)
        fingers[:, 20 * h:20 * h + 20] = q[:, 26 * k + 6:26 * k + 26]
    f = fingers[lo] * (1 - w[:, None]) + fingers[hi] * w[:, None]
    p = obj[:, :3, 3]
    p = p[lo] * (1 - w[:, None]) + p[hi] * w[:, None]
    R = obj[np.round(idx).astype(int), :3, :3]
    return dict(f=f, p=p - p[0], R=np.einsum("ji,tjk->tik", R[0], R))


def dtw_many(cost):
    """cost [M, L, L] -> DTW / (2 L) for each of M pairs (vectorized over pairs)."""
    M = cost.shape[0]
    D = np.full((M, L + 1, L + 1), np.inf)
    D[:, 0, 0] = 0
    for i in range(1, L + 1):
        for j in range(1, L + 1):
            D[:, i, j] = cost[:, i - 1, j - 1] + np.minimum(np.minimum(D[:, i - 1, j], D[:, i, j - 1]), D[:, i - 1, j - 1])
    return D[:, L, L] / (2 * L)


def main():
    sel = json.loads((S / "selection.json").read_text())
    train, l2, l3 = sorted(sel["train"]), sorted(sel["l2"]), sorted(sel["l3"])
    data = {t: load(t) for t in train + l2 + l3}
    F = np.stack([data[t]["f"] for t in train])          # [N, L, 40]
    P = np.stack([data[t]["p"] for t in train])          # [N, L, 3]
    Rt = np.stack([data[t]["R"] for t in train])         # [N, L, 3, 3]
    out = {}
    for split, tasks in (("l2", l2), ("l3", l3), ("train", train)):
        for t in tasks:
            e = data[t]
            dp = np.linalg.norm(e["p"][None, :, None] - P[:, None], axis=-1) / .10                      # [N, L, L]
            rel = np.einsum("tji,nsjk->ntsik", e["R"], Rt)                                              # R_e^T R_train
            ang = np.arccos(np.clip((np.trace(rel, axis1=-2, axis2=-1) - 1) / 2, -1, 1)) / (np.pi / 2)
            dq = np.abs(e["f"][None, :, None] - F[:, None]).mean(-1) / .5
            obj, hand = dtw_many(dp + ang), dtw_many(dq)
            total = obj + hand
            if split == "train":
                total[train.index(t)] = np.inf  # leave-one-out for the in-distribution reference
            k = int(np.argmin(total))
            out[t] = dict(split=split, novelty=round(float(total[k]), 5), object=round(float(obj[k]), 5), hand=round(float(hand[k]), 5), nearest=train[k])
        print(split, len(tasks), "median novelty", np.median([out[t]["novelty"] for t in tasks]), flush=True)
    (S / "novelty.json").write_text(json.dumps(dict(rule=__doc__, novelty=out), indent=0))


if __name__ == "__main__":
    main()
