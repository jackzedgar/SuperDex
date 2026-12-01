"""Stage 4 tuning budget (plan, 基线: "每个方法在 Probe-40 上各给 24 组随机搜索的调参预算"): 24 random-search trials per method
on Probe-40 at one equal GPU-h budget per trial, ranked by the final in-training evaluation SR. Trial 0 of each method is its
registered configuration; trials 1-23 are drawn from the fixed search space below with a fixed seed (written before any
trial runs). PPO-Sim's hyperparameters are shared by B1-B3 (they differ only by the reset rule), so the PPO family is
searched once, with B3's value-guided reset (the main baseline); SuperDex is searched around v27.

Budget per trial: 2.0 GPU-h of training (PPO: 1 GPU, wall clock of rollout + update, learning-rate schedule over 500
updates, --max-seconds 7200; SuperDex: --max-gpu-hours 2.0 with its schedule over 3,000 iterations).

Search spaces:
  PPO      lr logU[5e-5, 1e-3]; entropy logU[1e-4, 1e-2]; clip {.1, .2, .3}; epochs {3, 5, 8}; minibatches {2, 4, 8};
           gamma {.98, .99, .995}; lam {.9, .95, .98}; horizon {16, 32, 64}
  SuperDex policy-lr logU[1e-4, 1e-3]; horizon {8, 16, 24, 32}; policy-ema {.99, .995, .998, .999}; policy-steps
           {1, 2, 3, 4}; object-weight {1, 2, 3, 5}; imagine {512, 1024, 2048}; sim-steps {1.0, 1.5, 2.0}
Adoption rule (fixed now): a method's best trial is re-run with seeds 2 and 3, as is its registered configuration; the
E-series runs switch to the best configuration only if its 3-seed mean beats the registered 3-seed mean by >= 1 pp at this
budget (otherwise the registered configuration stays). The report is published either way.
Usage (pro5000-2): s4_tune.py queue PRIO   -> runs/stage4_20261119/tune/trials.json + queue jobs
                   s4_tune.py report       -> runs/stage4_20261119/tune/report.json (best vs registered per method)
"""
import json
import math
import os
import sys
from pathlib import Path

import random

R = Path(os.environ.get("SUPERDEX_ROOT", Path.home() / "superdex"))
T = R / "runs/stage4_20261119/tune"
N = 24
PPO_REG = dict(lr=2e-4, entropy=.001, clip=.2, epochs=5, minibatches=4, gamma=.99, lam=.95, horizon=32)
SD_REG = {"policy-lr": 4e-4, "horizon": 16, "policy-ema": .998, "policy-steps": 3, "object-weight": 3, "imagine": 1024, "sim-steps": 1.5}
SD_FIXED = ("--wm W0 --chi inf --compile --compile-imagine --wm-graph-step --compile-mode max-autotune-no-cudagraphs --wm-batch 2048 "
            "--wm-width 4096 --wm-offline-steps 5 --pretrain-sim-steps 1.0 --policy-ema-warmup --wm-bf16 --wm-pretrain 150 "
            "--start0-frac 0.1 --wm-micro 20 --wm-steps 20 --wm-loss huber --tasks configs/a1_probe40_v1.json "
            "--anchors runs/stage4_20261119/anchors --wm-offline runs/stage4_20261119/manifests/p40_refreplay.json")


def logu(rng, lo, hi):
    return float(math.exp(rng.uniform(math.log(lo), math.log(hi))))


def draw():
    rng = random.Random(20261120)
    ppo, sd = [dict(PPO_REG)], [dict(SD_REG)]
    for _ in range(N - 1):
        ppo.append(dict(lr=logu(rng, 5e-5, 1e-3), entropy=logu(rng, 1e-4, 1e-2), clip=rng.choice([.1, .2, .3]), epochs=rng.choice([3, 5, 8]),
                        minibatches=rng.choice([2, 4, 8]), gamma=rng.choice([.98, .99, .995]), lam=rng.choice([.9, .95, .98]),
                        horizon=rng.choice([16, 32, 64])))
        sd.append({"policy-lr": logu(rng, 1e-4, 1e-3), "horizon": rng.choice([8, 16, 24, 32]), "policy-ema": rng.choice([.99, .995, .998, .999]),
                   "policy-steps": rng.choice([1, 2, 3, 4]), "object-weight": rng.choice([1, 2, 3, 5]), "imagine": rng.choice([512, 1024, 2048]),
                   "sim-steps": rng.choice([1.0, 1.5, 2.0])})
    return dict(ppo=ppo, superdex=sd)


def queue(prio):
    T.mkdir(parents=True, exist_ok=True)
    trials = draw()
    (T / "trials.json").write_text(json.dumps(dict(rule=__doc__, **trials), indent=1))
    Q = R / "stage4_20261119/queue"
    head = ["cd ~/superdex", "source stage012_20261103/activate_pro.sh", "export A1_PORTABLE_MODEL_MANIFEST=runs/a1_full_20261028/portable_models_s4/manifest.json"]
    for k, hp in enumerate(trials["ppo"]):
        run = f"s4_tune_ppo_t{k:02d}"
        env = {x: v for x, v in hp.items() if x != "horizon"}
        lines = head + [f"export S4_PPO_HP='{json.dumps(env)}'",
                        f"[ -f runs/stage4_20261119/ppo/{run}/policy_000500.pt ] && exit 0",
                        f"python -u stage4_20261119/s4_ppo.py --run {run} --rank 0 --world 1 --port {29900 + k} --seed 1 --worlds-per-task 102 "
                        f"--horizon {hp['horizon']} --updates 500 --max-updates 500 --max-seconds 7200 --eval-every 100 --reset value_guided"]
        (Q / f"pending/{prio}_tune_ppo_t{k:02d}.sh").write_text("\n".join(lines) + "\n")
    for k, hp in enumerate(trials["superdex"]):
        run = f"s4_tune_sd_t{k:02d}"
        flags = " ".join(f"--{x} {v}" for x, v in hp.items())
        lines = head + [f"[ -f runs/stage012_20261103/s2/{run}/checkpoint_final.pt ] && exit 0",
                        f"python -u stage012_20261103/s2_superdex.py --run {run} --seed 1 {SD_FIXED} {flags} --iterations 3000 "
                        f"--eval-every 500 --max-gpu-hours 2.0 --max-seconds 36000"]
        (Q / f"pending/{prio}_tune_sd_t{k:02d}.sh").write_text("\n".join(lines) + "\n")
    print(f"queued {2 * N} tuning trials at prio {prio}")


def final_sr_ppo(run):
    d = R / "runs/stage4_20261119/ppo" / run
    ups = sorted({int(p.stem.split("_")[1]) for p in d.glob("eval_*_rank*.json")})
    if not ups:
        return None
    ev = [x for p in d.glob(f"eval_{ups[-1]:06d}_rank*.json") for x in json.loads(p.read_text())]
    return 100 * sum(x["regular"] for x in ev) / len(ev), ups[-1]


def final_sr_sd(run):
    p = R / "runs/stage012_20261103/s2" / run / "log.jsonl"
    if not p.exists():
        return None
    ev = [json.loads(x) for x in p.open() if '"evaluation"' in x]
    return (100 * ev[-1]["regular"], ev[-1]["iteration"]) if ev else None


def report():
    trials = json.loads((T / "trials.json").read_text())
    out = {}
    for method, fn, prefix in (("ppo", final_sr_ppo, "s4_tune_ppo_t"), ("superdex", final_sr_sd, "s4_tune_sd_t")):
        rows = []
        for k, hp in enumerate(trials[method]):
            r = fn(f"{prefix}{k:02d}")
            rows.append(dict(trial=k, hp=hp, sr=None if r is None else round(r[0], 2), at=None if r is None else r[1]))
        done = [x for x in rows if x["sr"] is not None]
        best = max(done, key=lambda x: x["sr"]) if done else None
        out[method] = dict(trials=rows, completed=len(done), registered=rows[0], best=best,
                           best_minus_registered_pp=None if not best or rows[0]["sr"] is None else round(best["sr"] - rows[0]["sr"], 2))
        print(method, "completed", len(done), "registered", rows[0]["sr"], "best", best and (best["trial"], best["sr"]))
    (T / "report.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"queue": lambda: queue(sys.argv[2]), "report": report}[sys.argv[1]]()
