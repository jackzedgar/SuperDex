"""Stage 4 (2026-11-23): PPO-Sim (B1-B3) jobs must evaluate the FINAL policy.

Found 18:25 Beijing: the E1 / E2 PPO-Sim queue jobs evaluated `ls $D/policy_*.pt | sort | tail -1`. train_large_ppo writes
policy_<update>.pt snapshots only at eval-every multiples below --updates (300 ... 5,700 of 6,000) and the final policy as
checkpoint_final.pt (update 6,000), so the common evaluation scored update 5,700, not the final policy (plan: final
checkpoints). The skip-training guard tested policy_006000.pt, which never exists.

This script (run on each host, system python3, from ~/superdex):
  - pending jobs: guard -> checkpoint_final.pt, evaluated policy -> checkpoint_final.pt (rewritten in place, under the
    caller's flock);
  - running and finished jobs: writes a follow-up evaluation job 05_ppofinal_<job>.sh (same s4_eval.py lines, P =
    checkpoint_final.pt; the snapshot evaluation files are moved to eval/snapshot_u5700/ first) into queue/.staged
    (running) or queue/pending (finished; checkpoint_final.pt exists). s4_ppo_final_watch.sh moves a staged one to
    pending when its run's checkpoint_final.pt appears (the job's own snapshot evaluation takes ~2-3 min after that,
    so its GPU picks the follow-up from the queue head).
Usage: python3 stage4_20261119/s4_ppo_final_fix.py [--apply]
"""
import re
import sys
from pathlib import Path

Q = Path("stage4_20261119/queue")
OLD_P = "P=$(ls $D/policy_*.pt | sort | tail -1)"
NEW_P = "P=$D/checkpoint_final.pt"
OLD_G = "[ -f $D/policy_006000.pt ] ||"
NEW_G = "[ -f $D/checkpoint_final.pt ] ||"
apply = "--apply" in sys.argv[1:]


def followup(job_name, text):
    d = re.search(r"^D=(\S+)$", text, re.M).group(1)
    evals = [ln for ln in text.splitlines() if "stage4_20261119/s4_eval.py $P " in ln]
    assert evals, job_name
    outs = [ln.split()[5] for ln in evals]
    lines = [
        "# Stage 4 (2026-11-23): final-policy evaluation for " + job_name + " (s4_ppo_final_fix.py): its own last lines scored",
        "# the newest policy_<update>.pt snapshot (update 5,700), not checkpoint_final.pt (update 6,000).",
        "cd ~/superdex",
        "source stage012_20261103/activate_pro.sh",
        "bash stage4_20261119/s4_wait_mem.sh",
        "unset A1_PORTABLE_MODEL_MANIFEST",
        "export S4_STREAMS=32 CUDA_DEVICE_MAX_CONNECTIONS=32",
        "D=" + d,
        "for i in $(seq 1 240); do ls stage4_20261119/queue/running/" + job_name + ".gpu* >/dev/null 2>&1 || break; sleep 30; done",
        "ls stage4_20261119/queue/running/" + job_name + ".gpu* >/dev/null 2>&1 && exit 1",
        "[ -f $D/checkpoint_final.pt ] || exit 1",
        "mkdir -p runs/stage4_20261119/eval/snapshot_u5700",
    ]
    for o in outs:
        lines.append(f'[ -f {o} ] && grep -q \'"checkpoint": "[^"]*policy_\' {o} && mv {o} runs/stage4_20261119/eval/snapshot_u5700/')
    lines.append(NEW_P)
    lines += evals
    return d, "\n".join(lines) + "\n"


for f in sorted((Q / "pending").glob("*.sh")):
    t = f.read_text()
    if OLD_P not in t:
        continue
    assert t.count(OLD_P) == 1 and t.count(OLD_G) == 1, f
    print("pending fix", f.name)
    if apply:
        f.write_text(t.replace(OLD_P, NEW_P).replace(OLD_G, NEW_G))

for src, dest in (("running", ".staged"), ("done", "pending")):
    for f in sorted((Q / src).glob("*")):
        t = f.read_text()
        if OLD_P not in t:
            continue
        job = re.sub(r"\.gpu\d+$", "", f.name)
        d, body = followup(job, t)
        out = Q / dest / ("05_ppofinal_" + job)
        if src == "done":
            assert Path(d, "checkpoint_final.pt").exists(), d
        print(src, "->", out, d)
        if apply:
            assert not out.exists() and not (Q / "done" / out.name).exists(), out
            out.write_text(body)
