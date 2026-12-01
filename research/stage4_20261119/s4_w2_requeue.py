"""Stage 4 (2026-11-23): move the pending method jobs on this host to the method's world model W2 (G2x-W2: Probe-40, 5 seeds,
30.15 % vs W0 28.91 %, same GPU-h) and the method's schedule for comparisons with baselines (E2, E8 and B5 on E2-500:
24,000 iterations, max 30 GPU-h, as E1x). E6: the 'W2 principle' arm (W1 + gates) becomes the W0 arm (single-variable
ablation of the fix); E7: the W1 arms become W2 arms (the method), W0 arms stay; E5 / E6 get their own 12k method arms
(40_e5_main_N), because the E2 runs they shared now train 24k. Old files go to queue/hold/*.pre_w2_20261123.
Usage: python3 s4_w2_requeue.py [--apply]"""
import fcntl
import re
import sys
from pathlib import Path

Q = Path.home() / "superdex/stage4_20261119/queue"
P, H, S = Q / "pending", Q / "hold", Q / ".staged"
apply = "--apply" in sys.argv
WM = "# 2026-11-23: world model W0 -> W2 (the method's world model; G2x-W2 Probe-40 5 seeds 30.15 % vs W0 28.91 %, same GPU-h)."
SCHED = "# 2026-11-23: schedule 12,000 -> 24,000 iterations, max 30 GPU-h (the method's G2x-validated schedule, as E1x)."


def sub(t, a, b, n=1):
    assert t.count(a) == n, (a, t.count(a))
    return t.replace(a, b)


def sched(t):
    return sub(sub(t, "--iterations 12000 ", "--iterations 24000 "), "--max-gpu-hours 20 ", "--max-gpu-hours 30.0 ")


changes, kept = [], []
for f in sorted(P.iterdir()):
    n, t = f.name, f.read_text()
    if n.startswith("32x_35_e2_500_b5"):  # B5 = SuperMimic direct transfer: W0 by definition; trains as long as the method
        changes.append((n, n, SCHED.replace("(the method's", "(B5 trains as long as the method:") + "\n" + sched(t)))
    elif n.startswith(("32x_", "38_", "13_", "14_")) or n.startswith(("41_e6_w1_", "41_e6_w1film_")) or re.match(r"42_e7_\d+_w0_", n):
        kept.append(n)
    elif n.startswith("41_e6_w2_superdex"):
        t = sub(t, " --wm W1 --wm-contact-gate --wm-gate\n", "\n").replace("s4_e6_w2_superdex", "s4_e6_w0_superdex")
        changes.append((n, n.replace("41_e6_w2_", "41_e6_w0_"), "# 2026-11-23: E6 world-model arm W0 (single-variable ablation of the "
                        "W2 fix) replaces the former 'W2 principle' arm (W1 + object gate + contact gate): the method's world model is W2.\n" + t))
    elif re.match(r"42_e7_\d+_w1_", n):
        t = re.sub(r"s4_e7_(\d+)_w1_", r"s4_e7_\1_w2_", sub(sub(t, " --wm W1\n", "\n"), "--wm W0 ", "--wm W2 "))
        changes.append((n, n.replace("_w1_", "_w2_"), "# 2026-11-23: E7 method arm W1 -> W2 (the method's world model); the W0 arms stay.\n" + t))
    else:
        assert n[:3] in ("33_", "34_", "40_", "41_", "44_", "45_"), n
        t = WM + "\n" + sub(t, "--wm W0 ", "--wm W2 ")
        if n[:3] in ("33_", "34_", "45_"):
            t = SCHED + "\n" + sched(t)
        changes.append((n, n, t))
        m = re.match(r"40_e5_uniform_(\d+)_superdex_s(\d)\.sh", n)
        if m:  # E5 / E6 12k method arm: the method's own reset scheme (no --start-scheme)
            nt = sub(t, " --start-scheme uniform\n", "\n").replace("s4_e5_uniform_", "s4_e5_main_")
            nt = "# 2026-11-23: E5 / E6 12k method arm (the E2 runs it shared now train 24k) = 40_e5_uniform without --start-scheme.\n" + nt
            changes.append((None, n.replace("_uniform_", "_main_"), nt))
print(f"changes {len(changes)} (new {sum(c[0] is None for c in changes)}, renamed {sum(c[0] not in (None, c[1]) for c in changes)}), kept {len(kept)}")
for o, nn, t in changes:
    if o != nn:
        print(o, "->", nn)
if not apply:
    sys.exit()
S.mkdir(exist_ok=True); H.mkdir(exist_ok=True)
for o, nn, t in changes:
    (S / (nn + ".w2")).write_text(t)
with open(Q / ".lock") as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    done = 0
    for o, nn, t in changes:
        if o is not None:
            if not (P / o).exists():
                print("gone (taken by a worker):", o); (S / (nn + ".w2")).unlink(); continue
            (P / o).rename(H / (o + ".pre_w2_20261123"))
        (S / (nn + ".w2")).rename(P / nn); done += 1
print("applied", done)
