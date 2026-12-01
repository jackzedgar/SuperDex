"""Rollout time for a given rank's task slice on the selected GPU, plus per-task physics tick."""
import json, os, sys, time
from pathlib import Path
R = Path(os.environ["SUPERDEX_ROOT"])
sys.path[:0] = [str(R / "large_env_scripts_20261101"), str(R / "collection_v4_r2_runtime_20261101")]
import torch, warp as wp
import a1_policy
from a1_batched_env import shared_wp_stream
from train_large_ppo import Pool, DocumentPolicy
wp.init(); wp.set_device("cuda:0")
torch.cuda.set_stream(torch.cuda.Stream()); wp.set_stream(shared_wp_stream(torch.cuda.current_stream()))
a1_policy.set_time_mode("remaining"); torch.set_num_threads(2)
rank, nworld = int(sys.argv[1]), int(sys.argv[2])
rows = sorted(json.loads((R / "configs/a1_probe40_v1.json").read_text())["tasks"], key=lambda r: (r["stratum"], r["task_id"]))
tasks = [r["task_id"] for r in rows][rank::4]
policy = DocumentPolicy(1).cuda()
pool = Pool(tasks, nworld, policy, rank, 64, 1, 64, 256)
t = time.monotonic(); pool.rollout(16); torch.cuda.synchronize()
print("gpu", os.environ["SUPERDEX_GPU_INDEX"], "rank-tasks", rank, "rollout16", round(time.monotonic() - t, 1), flush=True)
out = {}
with torch.no_grad():
    a = torch.zeros(nworld, 52, device="cuda")
    for e, task in zip(pool.envs, tasks):
        torch.cuda.synchronize(); t = time.monotonic()
        for _ in range(5):
            e.step(a); torch.cuda.synchronize()
        m = e.m
        out[task[:44]] = dict(ms=round((time.monotonic() - t) / 5 * 1000), ngeom=int(m.ngeom), meshes=int((m.geom_type == 7).sum()), nefc=e.overflow()["nefc_max"], nacon_per_world=round(e.overflow()["nacon"] / nworld, 1))
        ended = e.done.nonzero().flatten()
        if len(ended):
            pool.reset(pool.envs.index(e), ended); pool.shared.flush_resets()
print(json.dumps(out, indent=0), flush=True)
