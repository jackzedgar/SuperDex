"""Stage-1 follow-up: train-split vs development-split prediction errors of final world-model checkpoints.

A small gap means the 2000-update fits are not memorizing the 2.09M training controls (more updates or capacity could
still help); a large gap means data, not optimization, limits the development error. Same evaluator and window
sampling rule as the development evaluation (a1_prediction_eval.run_evaluation with split="train").

Usage: s1_fitgap.py MANIFEST OUT_JSON CHECKPOINT [CHECKPOINT ...]
"""
import json
import sys
from pathlib import Path

import s1_patches  # noqa: F401

import torch

from a1_window_pool import WindowPool, load_model_state
from a1_world_model import A1WorldModel
from a1_prediction_eval import run_evaluation


def pick(summaries):
    n8, n32 = summaries["H8_natural"], summaries["H32_natural"]
    return dict(pos8_median_mm=n8["overall"]["position_median_mm"], ori8_median_deg=n8["overall"]["orientation_median_deg"],
                switch_pos8_p90_mm=n8["phases"]["switch"]["position_p90_mm"], switch_ori8_p90_deg=n8["phases"]["switch"]["orientation_p90_deg"],
                pos32_le15_fraction=n32["overall"]["position_le15mm_fraction"])


def main():
    manifest, out_path, paths = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
    geometry, result = None, {}
    for path in paths:
        path = Path(path)
        ck = torch.load(path, map_location="cpu", weights_only=False)
        kind = ck["model_configuration"]["kind"]
        if kind == "W1" and geometry is None:
            geometry = WindowPool(manifest, "train", 8).geometry()
        model = A1WorldModel(kind, geometry if kind == "W1" else None, ck["seed"]).cuda()
        load_model_state(model, ck["model"])
        model.eval()
        with torch.no_grad():
            train, _ = run_evaluation(model, manifest, path.parent.parent / "fixed_windows_v1", path.parent / "train_split_eval", split="train")
        dev = json.loads((path.parent / f"validation_summary_{ck['update']:04d}.json").read_text())["metrics"]
        result[path.parent.name] = dict(update=ck["update"], train=pick(train), development=dict(
            pos8_median_mm=dev["H8_natural"]["overall"]["position_median_mm"], ori8_median_deg=dev["H8_natural"]["overall"]["orientation_median_deg"],
            switch_pos8_p90_mm=dev["H8_natural"]["switch"]["position_p90_mm"], switch_ori8_p90_deg=dev["H8_natural"]["switch"]["orientation_p90_deg"],
            pos32_le15_fraction=dev["H32_natural"]["overall"]["position_le15mm_fraction"]))
        print(path.parent.name, json.dumps(result[path.parent.name]), flush=True)
    out_path.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
