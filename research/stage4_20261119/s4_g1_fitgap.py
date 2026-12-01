"""G1 diagnosis, plan symptom table "large model error at contact switches", second check: is the model error
underfitting or too little data? The registered open-loop evaluation (a1_prediction_eval.run_evaluation: fixed
object-balanced and natural windows, 8 and 32 steps, phase labels from logged contacts) is run on the TRAIN split and
compared with the same checkpoint's development summary. Runs on CPU (no GPU lease): the registered function is
re-bound with its device string replaced, nothing else changes.

  train ~ development  -> underfitting: capacity / switch-window weighting / W2
  train << development -> data-limited: targeted data near switches

Usage: s4_g1_fitgap.py MANIFEST CHECKPOINT OUT_DIR [DEV_VALIDATION_SUMMARY_JSON]
"""
import inspect
import json
import os
import sys
from pathlib import Path

R = Path(os.environ["SUPERDEX_ROOT"])
sys.path.insert(0, str(R / "stage012_20261103"))
import s1_patches  # noqa: E402,F401

import torch  # noqa: E402

import a1_prediction_eval as pe  # noqa: E402
from a1_window_pool import WindowPool, load_model_state  # noqa: E402
from a1_world_model import A1WorldModel  # noqa: E402

DEV = "cpu"
torch.set_num_threads(int(os.environ.get("FITGAP_THREADS", "32")))
src = inspect.getsource(pe.run_evaluation).replace("to('cuda')", "to(DEV)")
assert "cuda" not in src
ns = dict(vars(pe), DEV=DEV)
exec(src, ns)
run_evaluation = ns["run_evaluation"]


def compact(summaries):
    keys = ["overall", "switch", "hand_involved", "support_only"]
    out = {}
    for name, s in summaries.items():
        out[name] = {k: (s["overall"] if k == "overall" else s["phases"].get(k)) for k in keys}
    return out


def main():
    manifest, ckpt, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    dev_summary = json.loads(Path(sys.argv[4]).read_text())["metrics"] if len(sys.argv) > 4 else None
    out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = ck["model_configuration"]
    geometry = WindowPool(manifest, "train", 8).geometry(DEV) if cfg["kind"] == "W1" else None
    model = A1WorldModel(cfg["kind"], geometry, ck.get("seed", 23), width=cfg["hidden"][0], depth=len(cfg["hidden"])).to(DEV)
    load_model_state(model, ck["model"])
    model.eval()
    summaries, criteria = run_evaluation(model, manifest, out / "fixed", out / "train_eval", split="train")
    result = dict(checkpoint=str(ckpt), update=ck.get("update"), train=compact(summaries), train_criteria=criteria["criteria"], development=dev_summary)
    (out / "fitgap.json").write_text(json.dumps(result, indent=1))
    for name in ["H8_balanced", "H32_balanced"]:
        for k in ["overall", "switch"]:
            t = result["train"][name][k]
            line = f"{name:13s} {k:8s} train median {t['position_median_mm']:.2f} mm p90 {t['position_p90_mm']:.2f} le15 {t['position_le15mm_fraction']:.3f}"
            if dev_summary:
                d = dev_summary[name][k]
                line += f" | dev median {d['position_median_mm']:.2f} mm p90 {d['position_p90_mm']:.2f} le15 {d['position_le15mm_fraction']:.3f}"
            print(line, flush=True)


if __name__ == "__main__":
    main()
