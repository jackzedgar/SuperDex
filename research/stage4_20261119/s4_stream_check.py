"""Check and time s4_streams: build the registered pool on a task list, run a fixed-seed rollout and print the controls per
second and a hash of the final physical state and rewards. Run once with S4_STREAMS=0 and once with S4_STREAMS=K: the
hashes must match.

Usage: S4_STREAMS=K s4_stream_check.py TASKS_JSON WORLDS_PER_TASK [ROLLOUTS]
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

R = Path(os.environ["SUPERDEX_ROOT"])
sys.path[:0] = [str(R / "stage012_20261103"), str(R / "large_env_scripts_20261101"), str(R / "collection_v4_r2_runtime_20261101"), str(R / "stage4_20261119")]
sys.path.insert(4, str(R / "scripts"))
import s1_patches  # noqa: E402,F401

import numpy as np  # noqa: E402
import torch  # noqa: E402
import warp as wp  # noqa: E402

from a1_batched_env import shared_wp_stream  # noqa: E402
import a1_policy  # noqa: E402
from train_large_ppo import Pool, DocumentPolicy  # noqa: E402
import s4_streams  # noqa: E402

s4_streams.install(Pool)
tasks, per_task = json.loads(Path(sys.argv[1]).read_text()), int(sys.argv[2])
rollouts = int(sys.argv[3]) if len(sys.argv) > 3 else 4
T = int(sys.argv[4]) if len(sys.argv) > 4 else 32
dump = os.environ.get("S4_DUMP")
wp.init()
wp.set_device("cuda:0")
torch.cuda.set_stream(torch.cuda.Stream())
wp.set_stream(shared_wp_stream(torch.cuda.current_stream()))
a1_policy.set_time_mode("remaining")
torch.manual_seed(7)
policy = DocumentPolicy(1).cuda()
t0 = time.monotonic()
pool = Pool(tasks, per_task, policy, 0, 256, 1, 128, 512)
build = time.monotonic() - t0
torch.manual_seed(11)
h = hashlib.sha256()
torch.cuda.synchronize()
start = time.monotonic()
for _ in range(rollouts):
    out = pool.rollout(T)
    torch.cuda.synchronize()
wall = time.monotonic() - start
for e in pool.envs:
    h.update(e.qpos.cpu().numpy().tobytes())
    h.update(e.reward.cpu().numpy().tobytes())
if dump:
    np.savez(dump, qpos=torch.cat([e.qpos for e in pool.envs]).cpu().numpy(), reward=torch.cat([e.reward for e in pool.envs]).cpu().numpy())
print(json.dumps(dict(streams=int(os.environ.get("S4_STREAMS", "0")), tasks=len(tasks), worlds_per_task=per_task, worlds=pool.N, build_seconds=round(build, 1),
                      controls_per_second=round(rollouts * T * pool.N / wall), state_hash=h.hexdigest()[:16], peak_mib=torch.cuda.max_memory_allocated() // 2**20)), flush=True)
