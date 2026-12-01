"""Compare BatchedTaskEnv against the registered single-world A1Env on identical inputs."""
import json
import os
import sys
import time

R = os.environ["SUPERDEX_ROOT"]
sys.path[:0] = [os.path.join(R, "large_env_scripts_20261101"), os.path.join(R, "collection_v4_r2_runtime_20261101")]

import numpy as np
import torch
import warp as wp

from a1_batched_env import BatchedTaskEnv
from a1_env import A1Env
from a1_reset_memory_shim import apply_velocity_reset_memory

task = sys.argv[1]
out = sys.argv[2]
path = os.path.join(R, "data/a1_processed/tasks", task)
results = []
for velocity_memory in [False, True]:
    for seed, phase in [(11, 0), (22, 30), (33, 60)]:
        single = A1Env(path, capture=True, determinism="constraint")
        wp.set_stream(single.stream)
        with torch.cuda.stream(single.torch_stream):
            single.reset(phase, seed=seed, randomize=True)
            if velocity_memory:
                apply_velocity_reset_memory(single)
        stream = torch.cuda.current_stream()
        batch = BatchedTaskEnv(path, 4, stream, table_seeds=[seed, seed + 1], dev_seeds=[])
        ids = torch.arange(4, device="cuda")
        # Worlds 0 and 2 use the same context as the single env; 1 and 3 use another, as neighbours.
        batch.reset_worlds(ids, torch.full((4,), phase, device="cuda"), torch.tensor([0, 1, 0, 1], device="cuda"), velocity_memory=velocity_memory)
        ctx_err = float((batch.context[0] - single.context[0]).abs().max())
        gen = torch.Generator(device="cuda").manual_seed(seed)
        pos, reward, state_err, done_at = [], [], [], None
        for step in range(40):
            a = (0.15 * torch.randn(52, device="cuda", generator=gen)).clamp(-1, 1)
            a = a * single.task.mask.repeat_interleave(26, -1)[0]
            with torch.cuda.stream(single.torch_stream):
                wp.set_stream(single.stream)
                s1, r1, d1, i1 = single.step(a[None])
            torch.cuda.synchronize()
            wp.set_stream(batch.wp_stream)
            acts = a[None].expand(4, -1).clone()
            acts[1] = 0
            acts[3] = 0
            s2, r2, d2, i2 = batch.step(acts)
            torch.cuda.synchronize()
            state_err.append(float((s2[0] - s1[0]).abs().max()))
            reward.append(float((r2[0] - r1[0]).abs()))
            pos.append(float((s2[0] - s2[2]).abs().max()))
            if bool(d1[0]) or bool(d2[0]):
                done_at = step
                same_done = bool(d1[0]) == bool(d2[0])
                break
        else:
            same_done = True
        row = dict(velocity_memory=velocity_memory, seed=seed, phase=phase, context_max_error=ctx_err, steps=len(state_err),
                   state_max_error_first=state_err[0], state_max_error_end=state_err[-1], state_max_error_any=max(state_err),
                   reward_max_error=max(reward), same_batch_repeat_max_error=max(pos), done_at=done_at, same_done=same_done,
                   batch_overflow=batch.overflow())
        print(json.dumps(row), flush=True)
        results.append(row)
        del batch, single
with open(out, "w") as f:
    json.dump(results, f, indent=1)
