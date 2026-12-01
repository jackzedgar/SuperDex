"""Evaluate a Stage 3 world-model checkpoint on any frozen Stage 3 manifest, including objects it never trained on.

Checkpoints carry no geometry (a1_window_pool.save_model), and W1 has no per-object parameters: the object enters only
through its SDF features and the context (physics and BPS code). So the model is rebuilt with the evaluation manifest's
geometry and the checkpoint's weights and normalization, then scored with the registered evaluator
(a1_prediction_eval.run_evaluation: fixed windows, free 8- and 32-step autoregression, per-object summaries). Fixed windows
are stored per evaluation manifest, so every checkpoint is scored on identical windows.

Usage: s3_eval.py CHECKPOINT EVAL_MANIFEST OUT_DIR [--split test] [--per-task 256] [--contact-gate]
--contact-gate scores a gated checkpoint with the contact gate added (s3_models.s3_forward) without retraining.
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
from a1_window_pool import WindowPool, load_model_state  # noqa: E402
from a1_prediction_eval import run_evaluation  # noqa: E402
from a1_data_sources import write  # noqa: E402
from s3_models import build  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("manifest", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--split", default="test")
    p.add_argument("--per-task", type=int, default=256)
    p.add_argument("--contact-gate", action="store_true")
    a = p.parse_args()
    torch.set_float32_matmul_precision("highest")
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    cfg = dict(ck["model_configuration"])
    if a.contact_gate:
        assert cfg.get("object_gate"), "the contact gate multiplies the learned object gate"
        cfg["object_gate"] = cfg["object_gate"].split(" x ")[0] + " x contact gate"
    geometry = WindowPool(a.manifest, a.split, 8).geometry() if cfg["kind"] == "W1" else None
    model = build(cfg, geometry, ck["seed"]).cuda()
    load_model_state(model, ck["model"])
    model.eval()
    fixed = R / "runs/stage3_20261107/eval_windows" / a.manifest.stem
    fixed.mkdir(parents=True, exist_ok=True)
    a.out.mkdir(parents=True, exist_ok=True)
    summaries, _ = run_evaluation(model, a.manifest, fixed, a.out, split=a.split, per_task=a.per_task, natural=4096)
    compact = {k: dict(overall=v["overall"], per_object={o: dict(position_median_mm=m["position_median_mm"], orientation_median_deg=m["orientation_median_deg"], n=m["n"]) for o, m in v["per_object"].items()},
                       switch=v["phases"]["switch"]) for k, v in summaries.items()}
    write(a.out / "s3_summary.json", dict(checkpoint=str(a.checkpoint), update=ck["update"], seed=ck["seed"], model=cfg, contact_gate_at_evaluation=a.contact_gate, manifest=str(a.manifest), split=a.split, per_task=a.per_task, metrics=compact))
    print(json.dumps({k: v["overall"] for k, v in compact.items()}), flush=True)


if __name__ == "__main__":
    main()
