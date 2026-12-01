"""Concurrent task physics (Stage 4, 2026-11-19): every task is its own MuJoCo Warp model, so the pool steps one captured
graph per task after another on a single CUDA stream; with few worlds per task each graph is latency-bound and the GPU
idles (10_bench_scale: 4,000 worlds, 50 / 100 / 200 tasks -> 3,219 / 1,715 / 947 controls/s, ~25 ms per task step).
Here task i steps on stream i mod K (each stream waits for the caller's stream, the caller waits for all of them), so
independent tasks overlap on the GPU. Same graphs, same memory, disjoint per-task state: results are unchanged
(s4_stream_check.py compares the states bit for bit). Opt-in with S4_STREAMS=K for every method of an experiment alike
(set CUDA_DEVICE_MAX_CONNECTIONS=K too, so K streams get K hardware queues).
"""
import os

import torch
import warp as wp

from a1_batched_env import shared_wp_stream

_STREAMS = {}


def _streams(k):
    if k not in _STREAMS:
        ts = [torch.cuda.Stream() for _ in range(k)]
        _STREAMS[k] = [(s, shared_wp_stream(s)) for s in ts]
    return _STREAMS[k]


@torch.no_grad()
def step_all(pool, action, k=None):
    k = k or int(os.environ.get("S4_STREAMS", "0"))
    if k <= 1:
        for i, e in enumerate(pool.envs):
            e.step(action[pool.slices[i]])
        return
    main = torch.cuda.current_stream()
    streams = _streams(min(k, len(pool.envs)))
    for s, _ in streams:
        s.wait_stream(main)
    for i, e in enumerate(pool.envs):
        s, ws = streams[i % len(streams)]
        with torch.cuda.stream(s):
            e.actions.copy_(action[pool.slices[i]])
            e.before_graph.replay()
            for _ in range(10):
                wp.capture_launch(e.substep_capture.graph, stream=ws)
            if e.forward_capture is not None:
                wp.capture_launch(e.forward_capture.graph, stream=ws)
            e.after_graph.replay()
    for s, _ in streams:
        main.wait_stream(s)


def physics(self, action):
    step_all(self, action)
    self.perception_graph.replay()
    reward = torch.cat([e.reward for e in self.envs])
    done = torch.cat([e.done for e in self.envs])
    return reward, done


def install(pool_cls):
    """Replace pool_cls.physics (train_large_ppo.Pool and subclasses) with the concurrent version."""
    pool_cls.physics = physics


OLD_PHYSICS = """    def physics(self, action):
        for i, e in enumerate(self.envs):
            e.step(action[self.slices[i]])
"""
NEW_PHYSICS = """    def physics(self, action):
        _s4_step_all(self, action)
"""
