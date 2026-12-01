"""Stage 3 G3 verdict for one fit family on the nested sets, with a hierarchical bootstrap (seeds, then objects).

probe growth = probe error(S60) / probe error(S10) - 1 (pass <= 0.25); held-out ratio = held-out / seen error at S60
(pass <= 1.5); errors are means over objects of per-object 8-step position medians on the test split.

Usage: s3_g3.py VARIANT [SMALL LARGE] [--draws 4000]   (run in runs/stage3_20261107)
"""
import argparse
import glob
import json

import numpy as np


def per_obj(d, g):
    return {o: v["position_median_mm"] for o, v in json.load(open(f"{d}/{g}/s3_summary.json"))["metrics"]["H8_balanced"]["per_object"].items()}


def matrix(fits, g):
    keys = sorted(per_obj(fits[0], g))
    return np.array([[per_obj(d, g)[o] for o in keys] for d in fits]), keys


def main():
    p = argparse.ArgumentParser()
    p.add_argument("variant")
    p.add_argument("small", nargs="?", default="S10")
    p.add_argument("large", nargs="?", default="S60")
    p.add_argument("--draws", type=int, default=4000)
    a = p.parse_args()
    rng = np.random.default_rng(3)
    small = sorted(glob.glob(f"eval_s3_v3/{a.small}_{a.variant}_s*"))
    large = sorted(glob.glob(f"eval_s3_v3/{a.large}_{a.variant}_s*"))
    P0, _ = matrix(small, "probe")
    P1, _ = matrix(large, "probe")
    H0, hk = matrix(small, "heldout")
    H1, _ = matrix(large, "heldout")
    S1, _ = matrix(large, "seen")
    g, r, h = [], [], []
    for _ in range(a.draws):
        i0, i1 = rng.integers(len(P0), size=len(P0)), rng.integers(len(P1), size=len(P1))
        op, oh, os_ = rng.integers(P0.shape[1], size=P0.shape[1]), rng.integers(H1.shape[1], size=H1.shape[1]), rng.integers(S1.shape[1], size=S1.shape[1])
        g.append(P1[i1][:, op].mean() / P0[i0][:, op].mean() - 1)
        r.append(H1[i1][:, oh].mean() / S1[i1][:, os_].mean())
        h.append(H1[i1][:, oh].mean() / H0[i0][:, oh].mean() - 1)
    q = lambda x: [round(float(v), 3) for v in np.quantile(x, [.025, .5, .975])]
    out = dict(variant=a.variant, seeds={a.small: len(small), a.large: len(large)},
               probe=[round(float(P0.mean()), 3), round(float(P1.mean()), 3)], heldout=[round(float(H0.mean()), 3), round(float(H1.mean()), 3)], seen_large=round(float(S1.mean()), 3),
               probe_growth=round(float(P1.mean() / P0.mean() - 1), 3), probe_growth_ci95=q(g), p_growth_pass=round(float(np.mean(np.array(g) <= .25)), 3),
               heldout_ratio=round(float(H1.mean() / S1.mean()), 3), heldout_ratio_ci95=q(r), p_ratio_pass=round(float(np.mean(np.array(r) <= 1.5)), 3),
               heldout_change=round(float(H1.mean() / H0.mean() - 1), 3), heldout_change_ci95=q(h),
               heldout_objects_better=f"{int((H1.mean(0) < H0.mean(0)).sum())} / {H1.shape[1]}", probe_objects_better=f"{int((P1.mean(0) < P0.mean(0)).sum())} / {P1.shape[1]}")
    out["g3"] = "pass" if out["probe_growth"] <= .25 and out["heldout_ratio"] <= 1.5 else "partial" if out["probe_growth"] <= .6 and out["heldout_ratio"] <= 2.5 else "fail"
    print(json.dumps(out))


if __name__ == "__main__":
    main()
