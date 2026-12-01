"""World-model update cost: eager vs captured CUDA graph vs torch.compile (+ graph), on stage-1 windows.

Times one forward + backward of the k = 8 rollout and dynamics loss on a batch of B windows (the unit of every WM
update in stage 1 and stage 2), reports milliseconds per batch and per 1000 window-steps, the CUDA kernel count of
one eager call, and the top CUDA ops. Gradients of the compiled path are checked against eager.

Usage: bench_wm.py MANIFEST NORM [--kind W0] [--batch 2048] [--tf32] [--modes eager,graph,compile_graph] [--profile]
"""
import argparse
import json
import time

import s1_patches  # noqa: F401

import numpy as np
import torch

from a1_window_pool import WindowPool
from a1_world_model import A1WorldModel


def main():
    p = argparse.ArgumentParser()
    p.add_argument("manifest")
    p.add_argument("norm")
    p.add_argument("--kind", default="W0")
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--tf32", action="store_true")
    p.add_argument("--modes", default="eager,graph,compile_graph")
    p.add_argument("--profile", action="store_true")
    p.add_argument("--reps", type=int, default=20)
    p.add_argument("--width", type=int, default=2048)
    p.add_argument("--profile-compiled", action="store_true", help="Kernel table of one compiled (TF32 / bf16) forward + backward.")
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = a.tf32
    torch.manual_seed(0)
    pool = WindowPool(a.manifest, "train", 8)
    norm = torch.load(a.norm, map_location="cpu", weights_only=False)
    model = A1WorldModel(a.kind, pool.geometry() if a.kind == "W1" else None, 23, width=a.width).cuda()
    for key in ["input_mean", "input_std", "delta_std", "loss_std"]:
        getattr(model, key).copy_(norm[key].cuda())
    with torch.no_grad():  # a non-trivial function: the zero last layer would make every delta exactly zero
        model.net[-1].weight.normal_(0, 1e-3)
    b = pool.batch(pool.sample_ids(a.batch, np.random.default_rng(0)))
    x = {k: v.cuda() for k, v in b.items()}
    params = list(model.net.parameters())

    def loss_fn(start, commands, mask, context, object_id, target):
        pred = model.rollout(start, commands, mask, context, object_id)
        return model.dynamics_loss(pred, target, mask)

    def loss_bf16(*xs):  # bf16 autocast for the MLP matmuls (weights and Adam stay fp32)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return loss_fn(*xs).float()

    args = (x["start"], x["commands"], x["mask"], x["context"], x["object_id"], x["target"])
    results = {}

    def grads_of(fn):
        for q in params:
            q.grad = None
        fn(*args).backward()
        return torch.cat([q.grad.flatten() for q in params]).clone()

    ref = grads_of(loss_fn)

    def timed(step, reps):
        for _ in range(3):
            step()
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(reps):
            step()
        torch.cuda.synchronize()
        return (time.perf_counter() - t) / reps

    def eager_step():
        loss_fn(*args).backward()

    def graph_of(fn):
        def body():
            fn(*args).backward()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                body()
        torch.cuda.current_stream().wait_stream(side)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            body()
        torch.cuda.synchronize()
        return g.replay

    window_steps = a.batch * 8
    for mode in a.modes.split(","):
        try:
            t0 = time.perf_counter()
            if mode == "eager":
                sec = timed(eager_step, a.reps)
                check = 0.
            elif mode == "graph":
                sec = timed(graph_of(loss_fn), a.reps)
                check = 0.
            elif mode in ("compile", "compile_graph", "compile_graph_bf16", "compile_graph_bf16_autotune"):
                # _autotune: inductor GEMM autotuning (max-autotune without its own CUDA graphs; the graph is captured here)
                cfn = torch.compile(loss_bf16 if "bf16" in mode else loss_fn, dynamic=False,
                                    mode="max-autotune-no-cudagraphs" if mode.endswith("_autotune") else None)
                got = grads_of(cfn)
                check = float((got - ref).norm() / ref.norm())
                sec = timed(graph_of(cfn) if mode.startswith("compile_graph") else (lambda: cfn(*args).backward()), a.reps)
                if a.profile_compiled:
                    from torch.profiler import profile, ProfilerActivity
                    with profile(activities=[ProfilerActivity.CUDA]) as prof:
                        cfn(*args).backward()
                        torch.cuda.synchronize()
                    ev = [e for e in prof.events() if e.device_type.name == "CUDA"]
                    tot = sum(e.device_time for e in ev) / 1e3
                    mm = sum(e.device_time for e in ev if any(k in e.name.lower() for k in ("gemm", "sgemm", "cutlass", "ampere", "sm80", "matmul", "xmma"))) / 1e3
                    print(mode, "kernels", len(ev), "kernel ms %.1f" % tot, "matmul ms %.1f" % mm, flush=True)
                    print(prof.key_averages().table(sort_by="self_device_time_total", row_limit=12, max_name_column_width=70), flush=True)
            setup = time.perf_counter() - t0
            results[mode] = dict(ms_per_batch=1e3 * sec, ms_per_1000_window_steps=1e6 * sec / window_steps, grad_rel_error_vs_eager=check, setup_s=setup)
        except Exception as err:
            results[mode] = dict(error=repr(err)[:500])
        print(mode, json.dumps(results[mode]), flush=True)

    if "train_compare" in a.modes.split(","):
        # Same data, same init: (A) captured fwd/bwd + eager clip + eager Adam (float lr), as s2_superdex.py without
        # --wm-graph-step; (B) compiled fwd/bwd + clip + capturable Adam (tensor lr) captured in one graph.
        import copy
        batches = [{k: v.cuda() for k, v in pool.batch(pool.sample_ids(a.batch, np.random.default_rng(100 + i))).items()} for i in range(8)]
        static = {k: v.clone() for k, v in batches[0].items()}
        sargs = lambda: (static["start"], static["commands"], static["mask"], static["context"], static["object_id"], static["target"])
        curves = {}
        base_state = copy.deepcopy(model.state_dict())
        for variant in ("A", "B"):
            model.load_state_dict(base_state)
            ps = list(model.net.parameters())
            fn = loss_fn if variant == "A" else torch.compile(loss_fn, dynamic=False)
            opt = torch.optim.Adam(ps, lr=2e-4) if variant == "A" else torch.optim.Adam(ps, lr=torch.tensor(2e-4, device="cuda"), capturable=True)
            out = {}

            def body():
                loss = fn(*sargs())
                loss.backward()
                if variant == "B":
                    norm = torch.nn.utils.clip_grad_norm_(ps, 1.)
                    fin = torch.isfinite(norm)
                    for q in ps:
                        q.grad.copy_(torch.where(fin, q.grad, torch.zeros_like(q.grad)))
                    opt.step()
                    return loss.detach(), norm
                return loss.detach(), None
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            # warm-up without optimizer effects for A; B's warm-up steps are undone by reloading the weights below
            with torch.cuda.stream(side):
                for _ in range(2):
                    for q in ps:
                        q.grad = None
                    body()
            torch.cuda.current_stream().wait_stream(side)
            for q in ps:
                q.grad = None
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                res = body()
            torch.cuda.synchronize()
            with torch.no_grad():  # identical starting weights and fresh optimizer moments for both variants
                for q, (k, v) in zip(ps, [(k, v) for k, v in base_state.items() if k.startswith("net.")]):
                    q.copy_(v)
                for st in opt.state.values():
                    for kk, vv in st.items():
                        if torch.is_tensor(vv):
                            vv.zero_()
            losses = []
            for step in range(60):
                b = batches[step % len(batches)]
                for k in static:
                    static[k].copy_(b[k])
                g.replay()
                if variant == "A":
                    norm = torch.nn.utils.clip_grad_norm_(ps, 1.)
                    if torch.isfinite(norm):
                        opt.step()
                losses.append(float(res[0]))
            curves[variant] = losses
            print(variant, [round(x, 4) for x in losses[::6]], flush=True)
        results["train_compare"] = dict(A=curves["A"][-10:], B=curves["B"][-10:])

    if a.profile:
        from torch.profiler import profile, ProfilerActivity
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            eager_step()
            torch.cuda.synchronize()
        events = [e for e in prof.events() if e.device_type.name == "CUDA"]
        total = sum(e.device_time for e in events) if events and hasattr(events[0], "device_time") else None
        print("eager CUDA kernels per batch:", len(events), "kernel time ms:", None if total is None else total / 1e3, flush=True)
        try:
            print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=25, max_name_column_width=60))
        except Exception:
            print(prof.key_averages().table(sort_by="self_device_time_total", row_limit=25, max_name_column_width=60))
    print("RESULT", json.dumps(dict(kind=a.kind, batch=a.batch, tf32=a.tf32, results=results)), flush=True)


if __name__ == "__main__":
    main()
