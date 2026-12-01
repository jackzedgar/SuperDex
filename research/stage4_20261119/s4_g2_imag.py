"""G2 criterion 2 (imagined steps, SuperDex vs PPO-WM at the same SR), run on pro5000-2 over the queue logs. Imagined steps per
iteration: SuperDex imagine x horizon x policy steps (1024 x 16 x 3), PPO-WM ppo_imagine x horizon (4096 x 32); the first
iteration reaching an SR is interpolated linearly between in-run evaluations. Usage: python3 s4_g2_imag.py"""
import glob, json, os
L = os.path.expanduser("~/superdex/stage4_20261119/queue/logs")
def runs(prefix):
    out = {}
    for f in sorted(glob.glob(f"{L}/{prefix}_s*.sh.log")):
        rows = [json.loads(l) for l in open(f) if l.startswith("{")]
        st = [r for r in rows if r.get("event") == "start"]
        if not st: continue
        a = st[0]["args"]
        per = a["ppo_imagine"] * a["horizon"] if a.get("policy_update") == "ppo" else a["imagine"] * a["horizon"] * a["policy_steps"]
        ev = [(r["iteration"], 100 * r["regular"]) for r in rows if r.get("event") == "evaluation"]
        out[os.path.basename(f).split(".")[0]] = (per, ev)
    return out
sd, pw = runs("20_g2_v27_p40"), runs("22_g2_ppowm_p40")
def first(ev, thr):
    for (i0, s0), (i1, s1) in zip([(0, 0.)] + ev, ev):
        if s1 >= thr:
            return i0 + (i1 - i0) * (thr - s0) / max(s1 - s0, 1e-9) if s0 < thr else i1
    return None
for k, (per, ev) in pw.items():
    best = max(s for _, s in ev); ib = first(ev, best)
    print(f"{k}: {len(ev)} evals, last it {ev[-1][0]} SR {ev[-1][1]:.2f}, best {best:.2f} first at it {ib:.0f} = {ib*per:.3g} imagined (per it {per})")
    for t in (best, 0.9 * best):
        xs = [(first(e, t), p) for p, e in sd.values()]
        xs = [x * p for x, p in xs if x is not None]
        print(f"   SuperDex to {t:.2f} %: {[f'{x:.3g}' for x in xs]}  ratio PPO-WM/SuperDex {ib*per/max(xs):.0f}x (worst seed) .. {ib*per/min(xs):.0f}x")
print("\n== rule as criterion 1: target = PPO-WM final SR (mean of its last 3 evaluations, completed seeds only)")
fin = {k: (per, ev) for k, (per, ev) in pw.items() if ev[-1][0] >= 12000}
tgt = sum(sum(s for _, s in ev[-3:]) / 3 for _, ev in fin.values()) / len(fin)
pwx = [first(ev, tgt) * per for per, ev in fin.values()]
sdx = [first(e, tgt) * p for p, e in sd.values()]
print(f"target {tgt:.2f} %: PPO-WM first reaches it at {[f'{x:.3g}' for x in pwx]} imagined; SuperDex {[f'{x:.3g}' for x in sdx]}")
import statistics as st
print(f"ratio of means {st.mean(pwx)/st.mean(sdx):.1f}x, of medians {st.median(pwx)/st.median(sdx):.1f}x, worst pair {min(pwx)/max(sdx):.1f}x")
