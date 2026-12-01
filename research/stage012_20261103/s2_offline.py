"""Stage-1 reference-replay windows on the GPU, for extra world-model steps inside the stage-2 loop.

The frozen stage-1 dataset (train split only; development and test stay unopened) is loaded once into device tensors:
per-control physical states (131) and requests (52), per-episode initial command history (156) and context (276), and
the task mask. Windows follow WindowPool exactly: an object uniformly, then a window uniformly within that object; the
3-control command history comes from earlier requests of the same episode or its logged initial history; targets carry
zero history (as in a1_episode_data.EpisodeShard.window). Everything a batch needs is gathered by index on the device,
so an offline world-model step can be captured in a CUDA graph like the online one.
"""
import numpy as np
import torch

from a1_window_pool import WindowPool
from a1_episode_data import unpack_state
from a1_episode_contract import is_complete_episode


class OfflinePool:
    def __init__(self, manifest, tasks, object_id_of_task, horizon=8, device="cuda", host=False):
        """host: the per-control state and request arrays (the bulk: ~17 GB at Stage 4's 1,425 trajectories) live in pinned
        host memory and are read by the GPU over PCIe (a1_batched_env.host_mapped; same values, also inside captured graphs)."""
        pool = WindowPool(manifest, "train", horizon)
        self.k = horizon
        states, requests, init_hist, contexts, masks, oids = [], [], [], [], [], []
        win_s, win_r, win_t, win_e, win_obj, win_id = [], [], [], [], [], []
        s_off = r_off = n_ep = 0
        objects = {}
        for sid, shard in enumerate(pool.shards):
            task = shard.meta["task_id"]
            if task not in tasks:
                continue
            obj = objects.setdefault(shard.meta["object_key"], len(objects))
            arr = shard.arrays
            for eid, e in enumerate(shard.episodes):
                if e["split"] != "train" or not is_complete_episode(e) or e["controls"] < horizon:
                    continue
                o, n = e["offsets"], e["controls"]
                st = np.asarray(arr["state"][o["state"]:o["state"] + n + 1], dtype=np.float32)
                rq = np.asarray(arr["request"][o["request"]:o["request"] + n], dtype=np.float32)
                states.append(st)
                requests.append(rq)
                init_hist.append(np.asarray(arr["initial_history"][o["initial_history"]], dtype=np.float32))
                contexts.append(np.asarray(arr["context"][o["context"]], dtype=np.float32))
                masks.append(np.asarray(shard.meta["mask"], dtype=np.float32))
                oids.append(object_id_of_task[task])
                t = np.arange(n - horizon + 1)
                win_s.append(s_off + t)
                win_r.append(r_off + t)
                win_t.append(t)
                win_e.append(np.full(len(t), n_ep))
                win_obj.append(np.full(len(t), obj))
                win_id.append(np.stack([np.full(len(t), sid), np.full(len(t), eid), t], 1))
                s_off += n + 1
                r_off += n
                n_ep += 1
        cat = lambda xs, dt=None: torch.as_tensor(np.concatenate(xs), device=device, dtype=dt)
        if host:
            from a1_batched_env import host_mapped
            big = lambda xs: host_mapped(np.concatenate(xs))
        else:
            big = cat
        self.state = big(states)
        self.request = big(requests)
        self.init_hist = torch.as_tensor(np.stack(init_hist), device=device)  # [E, 156] = 2 hands x 3 x 26
        self.context = torch.as_tensor(np.stack(contexts), device=device)
        self.mask = torch.as_tensor(np.stack(masks), device=device)
        self.object_id = torch.as_tensor(np.array(oids), device=device, dtype=torch.long)
        ws, wr, wt, we, wo = (np.concatenate(x) for x in (win_s, win_r, win_t, win_e, win_obj))
        order = np.argsort(wo, kind="stable")  # windows grouped by object for object-uniform sampling
        self.identity = np.concatenate(win_id)[order]  # (shard, episode, t) per window, for checks against WindowPool
        self.pool = pool
        self.ws, self.wr, self.wt, self.we = (torch.as_tensor(x[order], device=device, dtype=torch.long) for x in (ws, wr, wt, we))
        counts = np.bincount(wo, minlength=len(objects))
        self.obj_start = torch.as_tensor(np.concatenate([[0], np.cumsum(counts)[:-1]]), device=device, dtype=torch.long)
        self.obj_count = torch.as_tensor(counts, device=device, dtype=torch.long)
        self.n_windows, self.n_episodes, self.n_objects = int(len(ws)), n_ep, len(objects)
        self.ar = torch.arange(horizon + 1, device=device)

    def sample(self, n, generator=None):
        """Window indices (object uniform, then window uniform within the object)."""
        obj = torch.randint(0, self.n_objects, (n,), device=self.ws.device, generator=generator)
        u = torch.rand(n, device=self.ws.device, generator=generator)
        return self.obj_start[obj] + (u * self.obj_count[obj]).long().clamp(max=self.obj_count[obj] - 1)

    def batch(self, idx):
        """start [n, 287], commands [n, k, 52], target [n, k, 287], mask [n, 2], context [n, 276], object_id [n]."""
        k = self.k
        s0, r0, t0, ep = self.ws[idx], self.wr[idx], self.wt[idx], self.we[idx]
        phys = self.state[s0[:, None] + self.ar]  # [n, k + 1, 131]
        commands = self.request[r0[:, None] + self.ar[:k]]
        ht = t0[:, None] + torch.arange(-3, 0, device=idx.device)  # [n, 3] earlier controls of the same episode
        logged = self.request[(r0[:, None] + ht - t0[:, None]).clamp(min=0)]  # [n, 3, 52]
        init = self.init_hist[ep].reshape(-1, 2, 3, 26)  # oldest first, per hand
        init = init.permute(0, 2, 1, 3).reshape(-1, 3, 52)  # [n, 3, 2*26] in request layout
        init_at = init.gather(1, (ht + 3).clamp(0, 2)[..., None].expand(-1, -1, 52))
        hist = torch.where((ht >= 0)[..., None], logged, init_at)  # [n, 3, 52]
        hist = hist.reshape(-1, 3, 2, 26).permute(0, 2, 1, 3)  # [n, 2, 3, 26] as EpisodeShard.window
        start = unpack_state(phys[:, 0], hist)
        target = unpack_state(phys[:, 1:], torch.zeros(len(idx), k, 2, 3, 26, device=idx.device))
        return dict(start=start, commands=commands, target=target, mask=self.mask[ep], context=self.context[ep], object_id=self.object_id[ep])
