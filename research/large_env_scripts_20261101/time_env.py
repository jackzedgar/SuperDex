"""Time BatchedTaskEnv ticks, comparing determinism modes and action setups."""
import os
import sys
import time

R = os.environ["SUPERDEX_ROOT"]
sys.path[:0] = [os.path.join(R, "large_env_scripts_20261101"), os.path.join(R, "collection_v4_r2_runtime_20261101")]

import torch
import warp as wp

from a1_batched_env import BatchedTaskEnv, shared_wp_stream

wp.init()
wp.set_device("cuda:0")
torch.cuda.set_stream(torch.cuda.Stream())
stream = torch.cuda.current_stream()
wp.set_stream(shared_wp_stream(stream))
task = os.path.join(R, "data/a1_processed/tasks", sys.argv[1])
nworld = int(sys.argv[2])
det = sys.argv[3]
t0 = time.monotonic()
env = BatchedTaskEnv(task, nworld, stream, list(range(1, 17)), [], determinism=det)
torch.cuda.synchronize()
print("build", round(time.monotonic() - t0, 2), "mem_mib", os.popen(f"nvidia-smi -i {os.environ['SUPERDEX_GPU_INDEX']} --query-gpu=memory.used --format=csv,noheader").read().strip(), flush=True)
ids = env.all_ids
for label, frames in [("first", 5), ("second", 40)]:
    t0 = time.monotonic()
    resets = 0
    for _ in range(frames):
        env.step(torch.zeros(nworld, 52, device="cuda"))
        ended = env.done.nonzero().flatten()
        if len(ended):
            resets += len(ended)
            env.reset_worlds(ended, torch.randint(0, env.task.length - 1, (len(ended),), device="cuda"), torch.randint(0, 16, (len(ended),), device="cuda"))
    torch.cuda.synchronize()
    dt = time.monotonic() - t0
    print(det, nworld, label, "ticks/s", round(frames / dt, 2), "env-controls/s", round(frames * nworld / dt), "resets", resets, env.overflow(), flush=True)
