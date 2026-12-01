"""W2 normalization: the registered g1 normalization with the 12 object outputs re-fitted for the W2 head.

Same frozen training transitions as scripts/fit_a1_normalization.py (train split, k = 1, rng 280052, 524,288 samples in
batches of 1,024; the sample digest must equal the base file's). Hands, inputs and loss scales are copied unchanged.
Object outputs: mean and std (floor 1e-6) of a1_state.w2_delta_between; delta_mean is zero for the hand outputs.
Also checks on every sample that w2_object exactly inverts w2_delta_between.

Usage: s4_w2_norm.py MANIFEST BASE_NORM OUTPUT
"""
import hashlib
import os
import sys
from pathlib import Path

R = Path(os.environ["SUPERDEX_ROOT"])
sys.path.insert(0, str(R / "stage012_20261103"))
import s1_patches  # noqa: E402,F401

import numpy as np  # noqa: E402
import torch  # noqa: E402

import a1_state as state  # noqa: E402
from a1_window_pool import WindowPool  # noqa: E402
from a1_world_model import StreamingMoments  # noqa: E402
from world_model_mini import qmul, qconj, qlog  # noqa: E402


def main():
    manifest, base_path, output = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    assert not output.exists()
    torch.set_num_threads(16)
    torch.set_grad_enabled(False)
    base = torch.load(base_path, map_location="cpu", weights_only=False)
    meta = base["metadata"]
    pool = WindowPool(manifest, "train", 1)
    rng = np.random.default_rng(meta["seed"])
    moments = StreamingMoments(12)
    digest = hashlib.sha256()
    worst = dict(position_mm=0., orientation_deg=0., velocity=0., angular_velocity=0.)
    for start in range(0, meta["samples"], 1024):
        ids = pool.sample_ids(min(1024, meta["samples"] - start), rng)
        digest.update(ids.tobytes())
        b = pool.batch(ids)
        s, t, mask, ctx = b["start"].double(), b["target"][:, 0].double(), b["mask"].double(), b["context"].double()
        d = state.w2_delta_between(s, t, mask, ctx)
        assert torch.isfinite(d).all()
        moments.add(d)
        frame, _ = state.yaw_frame(s, mask)
        rec, obj = state.w2_object(s[..., 274:], d, frame, ctx), t[..., 274:]
        worst["position_mm"] = max(worst["position_mm"], float((rec[:, :3] - obj[:, :3]).norm(dim=-1).max()) * 1000)
        worst["orientation_deg"] = max(worst["orientation_deg"], float(qlog(qmul(qconj(obj[:, 3:7]), rec[:, 3:7])).norm(dim=-1).max()) * 57.2958)
        worst["velocity"] = max(worst["velocity"], float((rec[:, 7:10] - obj[:, 7:10]).norm(dim=-1).max()))
        worst["angular_velocity"] = max(worst["angular_velocity"], float((rec[:, 10:] - obj[:, 10:]).norm(dim=-1).max()))
    assert digest.hexdigest() == meta["window_ids_sha256"], "not the registered normalization sample"
    assert worst["position_mm"] < 1e-3 and worst["orientation_deg"] < 1e-3 and worst["velocity"] < 1e-6 and worst["angular_velocity"] < 1e-5, worst
    std, mean = moments.std(1e-6), moments.mean.float()
    delta_std, delta_mean = base["delta_std"].clone(), torch.zeros_like(base["delta_std"])
    delta_std[104:], delta_mean[104:] = std, mean
    names = ["contact_acceleration_xyz", "contact_angular_acceleration_xyz", "position_residual_xyz", "rotation_residual_xyz"]
    out = dict(base, delta_std=delta_std, delta_mean=delta_mean,
               metadata=dict(meta, object_outputs="W2", w2_integrator=dict(mode=state.W2_MODE, theta=state.W2_THETA, dt=state.DT),
                             w2_output_order=names, w2_inverse_worst_error_float64=worst, base_normalization=str(base_path)))
    torch.save(out, output)
    for i, n in enumerate(names):
        print(n, "mean", [round(float(x), 5) for x in mean[3 * i:3 * i + 3]], "std", [round(float(x), 6) for x in std[3 * i:3 * i + 3]])
    print("inverse worst", worst)
    print(output, flush=True)


if __name__ == "__main__":
    main()
