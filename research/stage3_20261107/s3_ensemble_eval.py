"""Score a seed ensemble of Stage 3 world models (2026-11-18 08:30 Beijing): at every step the members' next states are
averaged (quaternions renormalized) and the average is rolled forward, the standard ensemble of model-based RL. Same
evaluator, fixed windows and geometry rebinding as s3_eval.py.

Usage: s3_ensemble_eval.py EVAL_MANIFEST OUT_DIR CHECKPOINT [CHECKPOINT ...] [--split development]
"""
import argparse
import json
import os
import sys
from pathlib import Path

R = Path(os.environ["SUPERDEX_ROOT"])
sys.path.insert(0, str(R / "stage012_20261103"))
import s1_patches  # noqa: E402,F401
sys.path.insert(0, str(R / "stage3_20261107"))
import torch  # noqa: E402
from torch import nn  # noqa: E402
import a1_state as state  # noqa: E402
from a1_window_pool import WindowPool, load_model_state  # noqa: E402
from a1_prediction_eval import run_evaluation  # noqa: E402
from a1_data_sources import write  # noqa: E402
from s3_models import build  # noqa: E402

QUATS = [slice(h * state.H + state.R.start, h * state.H + state.R.stop) for h in range(2)] + [slice(277, 281)]


class Ensemble(nn.Module):
    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)

    def forward(self, s, u, mask, context, object_id):
        out = torch.stack([m(s, u, mask, context, object_id) for m in self.members]).mean(0)
        for q in QUATS:
            out[..., q] = out[..., q] / torch.linalg.vector_norm(out[..., q], dim=-1, keepdim=True).clamp_min(1e-8)
        return out

    def rollout(self, start, commands, mask, context, object_id):
        outputs, s = [], start
        for h in range(commands.shape[1]):
            s = self(s, commands[:, h], mask, context, object_id)
            outputs.append(s)
        return torch.stack(outputs, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("manifest", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("checkpoints", type=Path, nargs="+")
    p.add_argument("--split", default="development")
    p.add_argument("--per-task", type=int, default=256)
    a = p.parse_args()
    torch.set_float32_matmul_precision("highest")
    geometry = WindowPool(a.manifest, a.split, 8).geometry()
    members = []
    for path in a.checkpoints:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        m = build(ck["model_configuration"], geometry, ck["seed"]).cuda()
        load_model_state(m, ck["model"])
        members.append(m.eval())
    model = Ensemble(members).eval()
    fixed = R / "runs/stage3_20261107/eval_windows" / a.manifest.stem
    a.out.mkdir(parents=True, exist_ok=True)
    summaries, _ = run_evaluation(model, a.manifest, fixed, a.out, split=a.split, per_task=a.per_task, natural=4096)
    compact = {k: dict(overall=v["overall"], per_object={o: dict(position_median_mm=m["position_median_mm"], orientation_median_deg=m["orientation_median_deg"], n=m["n"]) for o, m in v["per_object"].items()}) for k, v in summaries.items()}
    write(a.out / "s3_summary.json", dict(checkpoints=[str(c) for c in a.checkpoints], manifest=str(a.manifest), split=a.split, per_task=a.per_task, metrics=compact))
    print(json.dumps({k: v["overall"]["position_median_mm"] for k, v in compact.items()}), flush=True)


if __name__ == "__main__":
    main()
