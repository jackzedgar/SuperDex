"""Stage 0 benchmarks on one RTX 2080 Ti (11 GB): what fits and how fast, to fix the stage 1-3 configuration.

Modes (one fresh process each, because Warp memory is not reliably freed):
  sim  TASKS_JSON WORLDS_PER_TASK   PPO-style pooled rollout (physics, perception, inputs, policy act), zero training
  wm   KIND                         one world-model update: 10 x 2048 windows of k=8, gradient accumulation
  bptt KIND N                       H=32 imagination through a frozen world model, actor forward + backward
Appends one JSON line per run to OUT (env BENCH_OUT).
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

R = Path(os.environ["SUPERDEX_ROOT"])
sys.path[:0] = [str(R / "stage012_20261103"), str(R / "large_env_scripts_20261101"), str(R / "collection_v4_r2_runtime_20261101")]
sys.path.insert(3, str(R / "scripts"))

import numpy as np
import torch
import warp as wp

OUT = Path(os.environ.get("BENCH_OUT", R / "runs/stage012_20261103/s0_bench.jsonl"))


def gpu_mem_mib():
    idx = os.environ.get("SUPERDEX_GPU_INDEX", "0")
    return int(subprocess.check_output(["nvidia-smi", "-i", idx, "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True).strip())


def emit(row):
    row = dict(time=time.strftime("%Y-%m-%dT%H:%M:%S"), gpu_power_limit_w=float(subprocess.check_output(["nvidia-smi", "-i", os.environ.get("SUPERDEX_GPU_INDEX", "0"), "--query-gpu=power.limit", "--format=csv,noheader,nounits"], text=True)), **row)
    print(json.dumps(row), flush=True)
    with OUT.open("a") as f:
        f.write(json.dumps(row) + "\n")


def setup_warp():
    from a1_batched_env import shared_wp_stream
    wp.init()
    wp.set_device("cuda:0")
    torch.cuda.set_stream(torch.cuda.Stream())
    wp.set_stream(shared_wp_stream(torch.cuda.current_stream()))


def bench_sim(tasks, per_task):
    import a1_policy
    from train_large_ppo import Pool, DocumentPolicy
    setup_warp()
    a1_policy.set_time_mode("remaining")
    policy = DocumentPolicy(1).cuda()
    t0 = time.monotonic()
    pool = Pool(tasks, per_task, policy, 0, 256, 1, 128, 512)
    build = time.monotonic() - t0
    pool.rollout(8)
    torch.cuda.synchronize()
    controls, start = 0, time.monotonic()
    while time.monotonic() - start < 60:
        pool.rollout(32)
        controls += 32 * pool.N
    torch.cuda.synchronize()
    wall = time.monotonic() - start
    ov = [e.overflow() for e in pool.envs]
    emit(dict(mode="sim", tasks=len(tasks), worlds_per_task=per_task, worlds=pool.N, build_seconds=round(build, 1),
              env_controls_per_second=round(controls / wall), torch_peak_mib=torch.cuda.max_memory_allocated() // 2**20,
              torch_reserved_mib=torch.cuda.memory_reserved() // 2**20, gpu_used_mib=gpu_mem_mib(),
              max_nacon=max(o["nacon"] for o in ov), naconmax=ov[0]["naconmax"], max_nefc=max(o["nefc_max"] for o in ov), njmax=ov[0]["njmax"]))


def _bench_pool():
    """Any frozen manifest with the registered episode format serves for timing; its numbers are not used."""
    from a1_pdf_sdf import install
    from a1_window_pool import WindowPool
    install()
    manifest = R / os.environ.get("BENCH_MANIFEST", "runs/large_env_20261101/pdf_formal/frozen.json")
    return WindowPool(manifest, "train", 8), manifest


def bench_wm(kind):
    from a1_world_model import A1WorldModel
    pool, _ = _bench_pool()
    model = A1WorldModel(kind, pool.geometry() if kind == "W1" else None, 23).cuda()
    opt = torch.optim.Adam(model.net.parameters(), lr=2e-4)
    rng = np.random.default_rng(0)
    original = model.forward
    model.forward = torch.compile(original, fullgraph=True, dynamic=False)
    times = []
    for update in range(12):
        ids = pool.sample_ids(20480, rng)
        t = time.monotonic()
        opt.zero_grad(set_to_none=True)
        for micro in range(40):
            b = {k: v.cuda(non_blocking=True) for k, v in pool.batch(ids[micro * 512:(micro + 1) * 512]).items()}
            pred = model.rollout(b["start"], b["commands"], b["mask"], b["context"], b["object_id"])
            (model.dynamics_loss(pred, b["target"], b["mask"]) / 40).backward()
        torch.nn.utils.clip_grad_norm_(model.net.parameters(), 1.)
        opt.step()
        torch.cuda.synchronize()
        times.append(time.monotonic() - t)
    emit(dict(mode="wm", kind=kind, windows_per_update=20480, k=8, seconds_per_update_median=round(float(np.median(times[2:])), 3),
              torch_peak_mib=torch.cuda.max_memory_allocated() // 2**20, gpu_used_mib=gpu_mem_mib()))


def bench_bptt(kind, n):
    """Imagination cost: H=32, actor + frozen world model + analytic reward and soft termination, then backward."""
    import a1_policy
    from a1_policy import CollectorPolicy, policy_inputs
    from a1_world_model import A1WorldModel
    from a1_task_runtime import reward_metrics
    a1_policy.set_time_mode("remaining")
    pool, _ = _bench_pool()
    model = A1WorldModel(kind, pool.geometry() if kind == "W1" else None, 23).cuda()
    for p in model.parameters():
        p.requires_grad_(False)
    policy = CollectorPolicy(1).cuda()
    from a1_task_runtime import TaskTensors
    task_id = json.loads((R / "configs/a1_probe40_v1.json").read_text())["tasks"][0]["task_id"]
    task = TaskTensors(R / "data/a1_processed/tasks" / task_id, "cuda")
    rng = np.random.default_rng(1)
    b = pool.batch(pool.sample_ids(n, rng))
    start = b["start"].cuda()
    context = b["context"].cuda()
    object_id = torch.zeros(n, dtype=torch.long, device="cuda")
    mask = task.mask.expand(n, -1)
    e_bar = torch.tensor([.06, .8, .1], device="cuda")
    times = []
    for rep in range(6):
        torch.cuda.synchronize()
        t = time.monotonic()
        s = start
        hist = s[:, None].expand(-1, 3, -1)
        ah = torch.zeros(n, 3, 52, device="cuda")
        phase = torch.as_tensor(rng.integers(0, task.length - 40, n), device="cuda")
        J = torch.zeros(n, device="cuda")
        c = torch.ones(n, device="cuda")
        last = torch.zeros(n, 52, device="cuda")
        for h in range(32):
            o, g = policy_inputs(task, hist, ah, phase + h)
            a = policy.distribution(o, g).mean * mask.repeat_interleave(26, -1)
            u = task.base_command[phase + h] + a  # cost proxy for the command transform
            s = model(s, u, mask, context, object_id)
            r, info = reward_metrics(s, task.ref[phase + h + 1], a, last, mask, task.geom, task.ids.expand(n), task.ref_keypoints[phase + h + 1], task.ref_sdf[phase + h + 1], task.hand_length, task.lower, task.upper)
            e = torch.stack([info["pos_error"], info["rot_error"], info["wrist_error"]], -1)
            c = c * (1 - (1 - torch.prod(1 - torch.sigmoid((e - e_bar) / (.04 * e_bar)), -1)))
            J = J + .99 ** h * c * r
            hist = torch.cat([hist[:, 1:], s[:, None]], 1)
            ah = torch.cat([ah[:, 1:], a[:, None]], 1)
            last = a
        J.mean().backward()
        torch.cuda.synchronize()
        times.append(time.monotonic() - t)
        policy.zero_grad(set_to_none=True)
    emit(dict(mode="bptt", kind=kind, imagined=n, H=32, seconds_per_update_median=round(float(np.median(times[1:])), 3),
              torch_peak_mib=torch.cuda.max_memory_allocated() // 2**20, gpu_used_mib=gpu_mem_mib()))


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "sim":
        bench_sim(json.loads(Path(sys.argv[2]).read_text()), int(sys.argv[3]))
    elif mode == "wm":
        bench_wm(sys.argv[2])
    elif mode == "bptt":
        bench_bptt(sys.argv[2], int(sys.argv[3]))
