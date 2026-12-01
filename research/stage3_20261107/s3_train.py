"""Stage 3 world-model fits: stage 1's graph trainer (stage012_20261103/s1_train_graph.py, same arguments and math);
with S3_FILM=1 the model is W1 + FiLM (s3_models.FiLMWorldModel) instead of A1WorldModel.

Usage: [S3_FILM=1] s3_train.py --manifest M --normalization N --kind W1 --seed S --run NAME --updates U [...]
"""
import os
import sys
from pathlib import Path

R = Path(os.environ["SUPERDEX_ROOT"])
sys.path.insert(0, str(R / "stage012_20261103"))
import s1_train_graph  # noqa: E402  (imports s1_patches: registered paths, segment_end, document SDF)

sys.path.insert(0, str(R / "stage3_20261107"))
from s3_models import FiLMWorldModel, variant  # noqa: E402
if os.environ.get("S3_FILM") == "1":
    s1_train_graph.A1WorldModel = FiLMWorldModel
if os.environ.get("S3_DEPTH"):  # Stage 4 (2026-11-19): G3's 4x4096 capacity control = S3_DEPTH=4 with --width 4096
    from s3_models import with_depth  # noqa: E402
    s1_train_graph.A1WorldModel = with_depth(s1_train_graph.A1WorldModel, int(os.environ["S3_DEPTH"]))
# S3_LOSS=mse|huber: increment-scaled object loss (s3_models.IncrementLoss); S3_GATE=1: object gate (s3_models.ObjectGate)
s1_train_graph.A1WorldModel = variant(s1_train_graph.A1WorldModel, os.environ.get("S3_LOSS") or None, os.environ.get("S3_GATE") in ("1", "2"), os.environ.get("S3_CODE") or None, os.environ.get("S3_GATE") == "2",
                                       os.environ.get("S3_PHYS") or None)  # S3_GATE=2: + contact gate; S3_CODE=zero|drop; S3_PHYS=zero|noise

if os.environ.get("S3_WD"):  # 2026-11-18 07:05 Beijing: decoupled weight decay (AdamW) as a generalization regularizer
    import functools
    import torch
    s1_train_graph.torch.optim.Adam = functools.partial(torch.optim.AdamW, weight_decay=float(os.environ["S3_WD"]))

if __name__ == "__main__":
    s1_train_graph.main()
