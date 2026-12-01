"""Stage-1 W0/W1 training, mathematically identical to scripts/train_a1_world_model.py, executed as a CUDA graph.

Same: WindowPool object-balanced distinct-window sampling with np.random.default_rng(1000003*seed+update), 40 x 512
windows (= 10 x 2048) per Adam update by gradient accumulation, k = 8, Adam lr 2e-4 with the 80 % cosine schedule to
0.03x, global clip 1.0, fp32 matmuls ('highest'), development evaluation via a1_prediction_eval.run_evaluation,
checkpoint and summary formats. Different: each 512-window microbatch's forward and backward is one captured graph
replayed 40 times per update (grads accumulate in place), because the eager loop is dominated by kernel-launch
latency on a shared GPU. Only checkpoint_latest/final are kept on disk.

Usage: s1_train_graph.py --manifest M --normalization N --kind W0|W1 --seed S --run NAME --updates 2000
       [--init CHECKPOINT --lr-peak LR --keep]   continuation: model and Adam state from CHECKPOINT, update numbers (and
       batch seeds) continue after its update, a fresh 80 % cosine schedule from LR, a checkpoint kept at every mark.
"""
import argparse
import hashlib
import json
import math
import signal
import sys
import time
from pathlib import Path

import s1_patches  # noqa: F401

import numpy as np
import torch

from a1_data_sources import RUN, write
from a1_window_pool import WindowPool, save_model, load_model_state
from a1_world_model import A1WorldModel
from a1_prediction_eval import run_evaluation
from a1_contact_phase_reporting import phases
import a1_state as state

stop = False
AMP = [False]


class AmpSequential(torch.nn.Sequential):
    """The world-model MLP with its hidden layers under bf16 autocast while AMP[0]; the output layer stays float32."""

    def forward(self, x):
        if not AMP[0]:
            return super().forward(x)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for layer in self[:-1]:
                x = layer(x)
        return self[-1](x.float())


def halt(*_):
    global stop
    stop = True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--normalization", type=Path, required=True)
    p.add_argument("--kind", choices=["W0", "W1", "W2"], required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--updates", type=int, default=2000)
    p.add_argument("--eval-at", default="250,500,1000,1500,2000", help="Marks counted within this run.")
    p.add_argument("--init", type=Path)
    p.add_argument("--lr-peak", type=float, default=2e-4)
    p.add_argument("--keep", action="store_true")
    p.add_argument("--compile", action="store_true", help="torch.compile the rollout loss before graph capture (same math, fused kernels).")
    p.add_argument("--micro", type=int, default=40, help="Microbatches per update (default 40 x 512 = 10 x 2048).")
    p.add_argument("--micro-size", type=int, default=512)
    p.add_argument("--k", type=int, default=8, help="Autoregressive training window length (SuperMimic: 8).")
    p.add_argument("--width", type=int, default=2048, help="Hidden width of the 3-layer world-model MLP (SuperMimic: 2048).")
    p.add_argument("--prefetch", action="store_true", help="Build the next microbatch on a host thread while the current one replays.")
    p.add_argument("--tf32", action="store_true", help="Training matmuls in TF32 (fp32 accumulate); development evaluation stays fp32 'highest'.")
    p.add_argument("--depth", type=int, default=3, help="Hidden layers of the world-model MLP (SuperMimic: 3; plan G3 capacity comparison: 4 x 4096).")
    p.add_argument("--bf16", action="store_true",
                   help="Training forward/backward of the hidden layers under bf16 autocast. Weights, gradients, Adam, the output layer, "
                        "normalization and state composition stay float32; development evaluation stays fp32 'highest' without autocast.")
    p.add_argument("--switch-weight", type=float, default=1.0,
                   help="Plan G1 fix 'switch-window weighting': a window whose logged contacts switch (hand onset or break, the evaluator's "
                        "label) weighs this much in the loss; each microbatch loss is the weighted mean over its windows. 1 = registered loss.")
    p.add_argument("--loss", choices=["registered", "huber", "mse"], default="registered",
                   help="Stage 4 G1 fix round 4 (2026-11-22): huber / mse = SuperDex's world-model loss (Stage 3 IncrementLoss, "
                        "stage3_20261107/s3_models.py: object pose errors per control-increment scale, W0 increments; for W2 taken from "
                        "the W2 normalization's base file). registered = the registered loss.")
    a = p.parse_args()
    assert a.loss == "registered" or a.switch_weight == 1.0, "--loss and --switch-weight are separate fixes"
    signal.signal(signal.SIGTERM, halt)
    signal.signal(signal.SIGINT, halt)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    micro, size = a.micro, a.micro_size
    out = RUN / a.run
    out.mkdir(exist_ok=False)
    pool = WindowPool(a.manifest, "train", a.k)
    assert pool.meta["formal"]
    norm = torch.load(a.normalization, map_location="cpu", weights_only=False)
    manifest_sha = hashlib.sha256(a.manifest.read_bytes()).hexdigest()
    assert norm["metadata"]["manifest_sha256"] == manifest_sha
    cls = A1WorldModel
    if a.loss != "registered":
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "stage3_20261107"))
        from s3_models import with_loss
        cls = with_loss(A1WorldModel, a.loss)
    model = cls(a.kind, pool.geometry() if a.kind == "W1" else None, a.seed, width=a.width, depth=a.depth).cuda()
    for key in ["input_mean", "input_std", "delta_std", "loss_std"] + (["delta_mean"] if a.kind == "W2" else []):
        getattr(model, key).copy_(norm[key].cuda())
    if a.kind == "W2":
        assert norm["metadata"].get("object_outputs") == "W2", "W2 needs the W2 normalization (s4_w2_norm.py)"
        if a.loss != "registered":  # IncrementLoss scales by the W0 per-control increments (plain attribute: not in the state dict)
            base = torch.load(norm["metadata"]["base_normalization"], map_location="cpu", weights_only=False)
            assert base["metadata"]["manifest_sha256"] == manifest_sha
            model.increment_std = base["delta_std"].cuda()
    opt = torch.optim.Adam(model.net.parameters(), lr=a.lr_peak)
    offset = 0
    if a.init:
        ck = torch.load(a.init, map_location="cpu", weights_only=False)
        assert ck["model_configuration"]["kind"] == a.kind and ck["seed"] == a.seed
        load_model_state(model, ck["model"])
        opt.load_state_dict(ck["optimizer"])
        offset = ck["update"]
    amp = AMP  # bf16 autocast of the hidden layers; on only while the training graph is captured
    if a.bf16:
        assert type(model.net) is torch.nn.Sequential
        model.net.__class__ = AmpSequential  # same children: the state dict and checkpoint format are unchanged
    matmul = ("bf16 hidden layers, " if a.bf16 else "") + ("tf32" if a.tf32 else "fp32 highest")
    config = dict(**model.config(), training_loss=a.loss, switch_weight=a.switch_weight, training_matmul=matmul, seed=a.seed, updates=a.updates, microbatches=micro, microbatch_size=size, effective_batch=micro * size, horizon=a.k, learning_rate=a.lr_peak, clip=1, init=str(a.init) if a.init else None, update_offset=offset, normalization=str(a.normalization), manifest=str(a.manifest), manifest_sha256=manifest_sha, formal=True,
                  batch_seed_rule="np.default_rng(1000003*model_seed+update); identical W0/W1 object-balanced distinct-window order", precision="float32, no AMP or TF32" if matmul == "fp32 highest" else f"float32 weights and optimizer; training matmuls {matmul}; evaluation fp32 highest",
                  validation="development only; fixed test unopened", execution="stage012 s1_train_graph.py: one captured 512-window forward/backward replayed 40x per update")
    write(out / "configuration.json", config)
    fixed = out.parent / "fixed_windows_v1"
    fixed.mkdir(exist_ok=True)
    marks = {int(x) for x in a.eval_at.split(",")}

    def save(update, label):
        save_model(model, out / label, optimizer=opt.state_dict(), update=update, seed=a.seed, manifest_sha256=manifest_sha, normalization_metadata=norm["metadata"], training_configuration=config, formal=True)

    def evaluate(update):
        torch.set_float32_matmul_precision("highest")
        summaries, criteria = run_evaluation(model, a.manifest, fixed, out / f"validation_{update:04d}")
        torch.set_float32_matmul_precision("high" if a.tf32 else "highest")
        compact = {k: dict(overall=v["overall"], switch=v["phases"]["switch"], hand_involved=v["phases"]["hand_involved"], support_only=v["phases"]["support_only"]) for k, v in summaries.items()}
        write(out / f"validation_summary_{update:04d}.json", dict(update=update, metrics=compact, criteria=criteria))

    weighted = a.switch_weight != 1.0

    def make_batch(ids):
        b = pool.batch(ids)
        if weighted:
            b["weight"] = torch.as_tensor(1 + (a.switch_weight - 1) * phases(pool.contacts(ids, a.k))["switch"], dtype=torch.float32)
        return b

    def window_losses(pred, target, mask):
        # model.dynamics_loss before its batch mean (same normalization and component weights).
        error = (state.encode_dynamics(pred) - state.encode_dynamics(target)) / model.loss_std
        weight = torch.cat([mask[..., 0, None].expand(*mask.shape[:-1], 55), mask[..., 1, None].expand(*mask.shape[:-1], 55), mask.new_full((*mask.shape[:-1], 15), 4)], -1)
        while weight.ndim < error.ndim:
            weight = weight.unsqueeze(-2)
        return ((error.square() * weight).sum(-1) / weight.sum(-1)).sum(-1)

    torch.set_float32_matmul_precision("high" if a.tf32 else "highest")
    # Static microbatch inputs, filled from pinned host memory before each replay.
    first = make_batch(pool.sample_ids(size, np.random.default_rng(0)))
    if weighted:
        with torch.no_grad():
            b = {k: v.cuda() for k, v in first.items()}
            pred = model.rollout(b["start"], b["commands"], b["mask"], b["context"], b["object_id"])
            reference, mine = model.dynamics_loss(pred, b["target"], b["mask"]), window_losses(pred, b["target"], b["mask"]).mean()
            assert torch.allclose(reference, mine, rtol=1e-5), (reference, mine)
            print("switch-weighted loss: switch fraction of the first microbatch", float((b["weight"] > 1).float().mean()), flush=True)
    static = {k: torch.empty_like(v, device="cuda") for k, v in first.items()}
    loss_acc = torch.zeros((), device="cuda")

    def loss_fn(start, commands, mask, context, object_id, target, weight=None):
        pred = model.rollout(start, commands, mask, context, object_id)
        if weight is None:
            return model.dynamics_loss(pred, target, mask)
        return (window_losses(pred, target, mask) * weight).sum() / weight.sum()

    if a.compile:
        loss_fn = torch.compile(loss_fn, dynamic=False)

    def body():
        loss = loss_fn(static["start"], static["commands"], static["mask"], static["context"], static["object_id"], static["target"], static.get("weight"))
        (loss / micro).backward()
        loss_acc.add_(loss.detach() / micro)

    for k in static:
        static[k].copy_(first[k])
    amp[0] = a.bf16
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(2):
            body()  # also allocates .grad, so the captured backward accumulates in place
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        body()
    torch.cuda.synchronize()
    amp[0] = False  # eager evaluation and checkpoints below run without autocast
    torch.cuda.empty_cache()

    if a.prefetch:
        from concurrent.futures import ThreadPoolExecutor
        executor = ThreadPoolExecutor(1)
    evaluate(offset)
    started = time.monotonic()
    done = offset
    for i in range(1, a.updates + 1):
        if stop:
            break
        update = offset + i
        before = time.monotonic()
        rng = np.random.default_rng(1000003 * a.seed + update)
        ids = pool.sample_ids(size * micro, rng, set())
        digest = hashlib.sha256(ids.tobytes()).hexdigest()
        fraction = min(1, i / (a.updates * .8))
        lr = a.lr_peak * (.03 + .97 * .5 * (1 + math.cos(math.pi * fraction)))
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=False)
        loss_acc.zero_()
        if a.prefetch:
            nxt = executor.submit(make_batch, ids[:size])
        for m in range(micro):
            if a.prefetch:
                b = nxt.result()
                torch.cuda.synchronize()  # the previous replay has finished reading the static inputs
                for k in static:
                    static[k].copy_(b[k])
                if m + 1 < micro:
                    nxt = executor.submit(make_batch, ids[(m + 1) * size:(m + 2) * size])
            else:
                b = make_batch(ids[m * size:(m + 1) * size])
                for k in static:
                    static[k].copy_(b[k])  # synchronous: the previous replay has finished reading the static inputs
            graph.replay()
        normval = torch.nn.utils.clip_grad_norm_(model.net.parameters(), 1.)
        loss_sum = float(loss_acc)
        if not math.isfinite(loss_sum) or not torch.isfinite(normval):
            raise RuntimeError("Nonfinite model loss or gradient")
        opt.step()
        done = update
        row = dict(update=update, loss=loss_sum, preclip_gradient_norm=float(normval), learning_rate=lr, seconds=time.monotonic() - before, cumulative_seconds=time.monotonic() - started, training_windows=update * size * micro, model_training_transitions=update * size * micro * 8, batch_ids_sha256=digest, peak_torch_bytes=torch.cuda.max_memory_allocated())
        with (out / "learning_curve.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        if i <= 5 or update % 50 == 0:
            print(json.dumps(row), flush=True)
        if i in marks or i == a.updates:
            save(update, "checkpoint_latest.pt")
            if a.keep:
                save(update, f"checkpoint_{update:05d}.pt")
            evaluate(update)
        elif update % 50 == 0:
            save(update, "checkpoint_latest.pt")
    save(done, "checkpoint_final.pt")
    write(out / "summary.json", dict(status="budget_stop" if stop else "updates_complete", updates=done, update_offset=offset, training_windows=done * size * micro, model_training_transitions=done * size * micro * 8, seconds=time.monotonic() - started, peak_torch_bytes=torch.cuda.max_memory_allocated(), formal=True, test_opened=False))


if __name__ == "__main__":
    main()
