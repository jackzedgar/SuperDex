"""Disk keeper for the Stage 4 queue (pro5000-2 has ~180 GB free for ~270 runs of ~1.2 GB checkpoints each). For every
SuperDex-type job in queue/done/ (training and every evaluation finished), in its run directory:
  - checkpoint_latest.pt (resume only) is deleted once checkpoint_final.pt exists;
  - checkpoint_final.pt is slimmed in place to what evaluation (s4_eval / s4_eval_nominal) and --init-from (E4, E11)
    read: policy, ema_actor, ema_keep, ema_t, model, sigma_state, iteration, train_seconds, controls, starts, args; the
    optimizer moments (opt_wm 294 MB, opt_actor 70 MB, opt_critic 4 MB) are dropped (590 -> ~220 MB). Written to a temp file,
    reloaded and checked, then renamed; a .slim marker records it.
Failed or running jobs are never touched. Usage (pro5000-2, CPU, tmux s4clean): python s4_disk_clean.py [--loop 600]
"""
import os
import re
import sys
import time
from pathlib import Path

import torch

R = Path(os.environ["SUPERDEX_ROOT"])
Q = R / "stage4_20261119/queue"
KEEP = ("policy", "ema_actor", "ema_keep", "ema_t", "model", "sigma_state", "iteration", "train_seconds", "controls", "starts", "args")


def runs_of(job):
    return set(re.findall(r"s2_superdex\.py --run (\S+)", job.read_text()))


def clean_once():
    freed = 0
    for job in sorted(Q.glob("done/*.sh")):
        for run in runs_of(job):
            d = R / "runs/stage012_20261103/s2" / run
            final, latest, mark = d / "checkpoint_final.pt", d / "checkpoint_latest.pt", d / ".slim"
            if not final.exists():
                continue
            if latest.exists():
                freed += latest.stat().st_size
                latest.unlink()
            if not mark.exists():
                before = final.stat().st_size
                ck = torch.load(final, map_location="cpu", weights_only=False)
                slim = {k: v for k, v in ck.items() if k in KEEP}
                tmp = d / "checkpoint_final.pt.tmp"
                torch.save(slim, tmp)
                back = torch.load(tmp, map_location="cpu", weights_only=False)
                assert set(back) == set(slim) and all(torch.equal(back["policy"][k], slim["policy"][k]) for k in slim["policy"])
                os.replace(tmp, final)
                mark.write_text(f"slimmed {time.strftime('%F %T')} {before} -> {final.stat().st_size}\n")
                freed += before - final.stat().st_size
    return freed


if __name__ == "__main__":
    loop = int(sys.argv[sys.argv.index("--loop") + 1]) if "--loop" in sys.argv else 0
    while True:
        f = clean_once()
        st = os.statvfs(R)
        print(time.strftime("%F %T"), f"freed {f / 1e9:.1f} GB, free {st.f_bavail * st.f_frsize / 1e9:.0f} GB", flush=True)
        if not loop:
            break
        time.sleep(loop)
