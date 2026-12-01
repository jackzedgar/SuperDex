"""Gradient scope of stage-2 (in-loop trained) world models: s1_gradscope_ext.py with a loader for slim stage-2
checkpoints ({"model", "args", "iteration"}, extracted from runs/.../s2/<run>/checkpoint_*.pt on CPU). Same 160
development states, perturbations and simulator reference as the stage-1 scopes, so the corrected cosines compare directly
with s1_gradscope_long_W0_s23.json and s1_gradscope_capacity_*.json.

Usage: s2_gradscope.py MANIFEST OUT_JSON SLIM_CKPT [SLIM_CKPT ...]   (env GS_STATES as in s1_gradscope_ext.py)
"""
from pathlib import Path

import torch

import s1_gradscope_ext as ext
from a1_window_pool import load_model_state
from a1_world_model import A1WorldModel

stage1_load = ext.load_models


def load_models(paths, pool):
    stage1 = [p for p in paths if "model_configuration" in torch.load(p, map_location="cpu", weights_only=False)]
    models = stage1_load(stage1, pool) if stage1 else []
    for path in paths:
        if path in stage1:
            continue
        ck = torch.load(path, map_location="cpu", weights_only=False)
        a = ck["args"]
        assert a["wm"] == "W0", "stage-2 W1 would need the pool geometry"
        model = A1WorldModel("W0", None, a["seed"], width=a.get("wm_width", 2048)).to(ext.dev)
        load_model_state(model, ck["model"])
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        models.append((Path(path).stem, model))
    return models


ext.load_models = load_models

if __name__ == "__main__":
    ext.main()
