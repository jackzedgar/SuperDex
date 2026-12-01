"""Write Stage 4 queue jobs for one method on one trajectory set (run on the host; jobs go to stage4_20261119/queue/pending).

Methods (s2_superdex.py; everything not named here is the method's Stage 2 / G2 configuration):
  superdex  v27 (the Stage 2 headline) with the W2 world model (adopted 2026-11-23 by G2x-W2, 5 seeds): W2, chi inf, 4096-wide WM, Huber increment loss, offline reference replay x5 steps,
            object weight 3, 3 policy steps, EMA 0.998, H 16
  ppowm     B4: v27's world model, data and resets; PPO-Sim's clipped update on imagined rollouts (4096 x H 32)
  b5        B5: SuperMimic direct transfer (W0, no takeover, no distance shaping, raw starts, registered defaults)
Worlds per task: max(2, round(3840 / tasks)) (Probe-40 uses 96 x 40 = 3,840); concurrent task physics (S4_STREAMS=32)
for every method alike. Each job ends with the common evaluator (s4_eval.py, 50 rollouts per trajectory) on the run's
final checkpoint, on the training trajectories and on any --eval-sets.

Usage: s4_jobs.py METHOD --set NAME --tasks TASKS_JSON --seeds 1,2,3 --prio 30 [--iterations 12000] [--max-gpu-hours 20]
       [--offline MANIFEST] [--anchors DIR] [--eval-sets L2=FILE,L3=FILE] [--extra "..."] [--manifest portable|local]
"""
import argparse
import json
import os
from pathlib import Path

R = Path(os.environ.get("SUPERDEX_ROOT", Path.home() / "superdex"))
COMPILE = "--compile --compile-imagine --wm-graph-step --compile-mode max-autotune-no-cudagraphs"
# Stage 2's launcher (s2_launch_pro.sh) put --imagine 2048 --buffer 300 --njmax 256 --warmup 40 before every v27 run; G2
# (s4_g2_start.sh) ran without them (imagine 1024, buffer 500, njmax 512); from E1 on, v27 is exactly the validated one.
# 2026-11-24: the method's world model is W2 (G2x-W2 30.15 vs W0 28.91 %, 5 seeds; STATUS 2026-11-23 07:40).
V27 = ("--imagine 2048 --buffer 300 --njmax 256 --warmup 40 --wm W2 --chi inf --wm-batch 2048 --wm-width 4096 --wm-offline-steps 5 --object-weight 3 --sim-steps 1.5 "
       "--pretrain-sim-steps 1.0 --policy-ema-warmup --horizon 16 --wm-bf16 --wm-pretrain 150 --start0-frac 0.1 --policy-lr 4e-4 "
       "--wm-micro 20 --wm-steps 20 --policy-steps 3 --policy-ema 0.998 --wm-loss huber")
METHODS = {
    "superdex": V27,
    "ppowm": V27 + " --policy-update ppo --ppo-imagine 4096 --horizon 32 --policy-steps 1 --collect-noise -1",
    "b5": "--wm W0 --chi inf --no-shaping --raw-start-frac 1",
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("method", choices=sorted(METHODS))
    p.add_argument("--set", required=True)
    p.add_argument("--tasks", required=True)
    p.add_argument("--seeds", default="1,2,3")
    p.add_argument("--prio", default="30")
    p.add_argument("--iterations", type=int, default=12000)
    p.add_argument("--max-gpu-hours", type=float, default=20)
    p.add_argument("--offline", default="")
    p.add_argument("--anchors", default="runs/stage4_20261119/anchors_full/all")
    p.add_argument("--eval-sets", default="")
    p.add_argument("--extra", default="")
    p.add_argument("--eval-extra", default="", help="Extra s4_eval.py flags (E11: --goal-object --object-only-task).")
    p.add_argument("--manifest", choices=["portable", "local"], default="local")
    a = p.parse_args()
    tasks = json.loads((R / a.tasks).read_text())
    n = len(tasks if isinstance(tasks, list) else tasks["tasks"])
    wpt = max(2, round(3840 / n))
    env = ("export A1_PORTABLE_MODEL_MANIFEST=runs/a1_full_20261028/portable_models_s4/manifest.json" if a.manifest == "portable"
           else "unset A1_PORTABLE_MODEL_MANIFEST")
    offline = f"--wm-offline {a.offline}" if a.offline and a.method != "b5" else ("--wm-offline-steps 0" if a.method != "b5" else "")
    evals = [("train", a.tasks)] + [tuple(x.split("=", 1)) for x in a.eval_sets.split(",") if x]
    for s in a.seeds.split(","):
        run = f"s4_{a.set}_{a.method}_s{s}"
        ck = f"runs/stage012_20261103/s2/{run}/checkpoint_final.pt"
        lines = ["cd ~/superdex", "source stage012_20261103/activate_pro.sh", "bash stage4_20261119/s4_wait_mem.sh", env, "export S4_STREAMS=32 CUDA_DEVICE_MAX_CONNECTIONS=32",
                 f"[ -f {ck} ] || python -u stage012_20261103/s2_superdex.py --run {run} --seed {s} {COMPILE} {METHODS[a.method]} {offline} "
                 f"--tasks {a.tasks} --anchors {a.anchors} --worlds-per-task {wpt} --iterations {a.iterations} --eval-every 600 "
                 f"--max-gpu-hours {a.max_gpu_hours} --max-seconds 259200 {a.extra}".replace("  ", " ")]
        for name, f in evals:
            lines.append(f"[ -f runs/stage4_20261119/eval/{run}_{name}.json ] || python -u stage4_20261119/s4_eval.py {ck} {f} runs/stage4_20261119/eval/{run}_{name}.json --rollouts 50 {a.eval_extra}".rstrip())
        path = R / f"stage4_20261119/queue/pending/{a.prio}_{a.set}_{a.method}_s{s}.sh"
        tmp = path.with_suffix(".tmp")  # the workers take *.sh only: write, then rename atomically
        tmp.write_text("\n".join(lines) + "\n")
        os.replace(tmp, path)
        print(path.name, f"{n} tasks x {wpt} worlds")


if __name__ == "__main__":
    main()
