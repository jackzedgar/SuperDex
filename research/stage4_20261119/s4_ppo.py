"""Stage 4 PPO baselines on any task list: the registered large_env_scripts_20261101/train_large_ppo.py unchanged except
the task list (default Probe-40, the registered one) and the output directory (runs/stage4_20261119/ppo/RUN).
B1 = --reset uniform (registered default), B3 = --reset value_guided (DexMimic's value-guided reset allocation, already
in the registered trainer), B2 = --reset failure_rate (BeyondMimic failure-rate sampling, s4_reset_b2.py). Multi-GPU runs start one process per rank with the same --port (NCCL).

Usage: s4_ppo.py [--tasks TASKS_JSON] --run NAME --rank R --world W --port P --seed S [registered arguments]
"""
import json
import os
import sys
from pathlib import Path

R = Path(os.environ["SUPERDEX_ROOT"])
sys.path.insert(0, str(R / "stage012_20261103"))
import s1_patches  # noqa: E402,F401  (registered paths, segment_end, document SDF)

args = sys.argv[1:]
tasks = None
if "--tasks" in args:
    i = args.index("--tasks")
    tasks = json.loads(Path(args[i + 1]).read_text())
    del args[i:i + 2]
    if isinstance(tasks, list) and any("__e8" in t for t in tasks):  # E8: another hand's kinematics for TaskTensors
        sys.path.insert(0, str(R / "stage4_20261119"))
        import s4_e8  # noqa: E402
        s4_e8.install()
path = R / "large_env_scripts_20261101/train_large_ppo.py"
source = path.read_text()
old = 'manifest = json.loads((R / "configs/a1_probe40_v1.json").read_text())\n    rows = sorted(manifest["tasks"], key=lambda r: (r["stratum"], r["task_id"]))'
assert old in source
if tasks is not None:
    # Probe-40 subsets keep the registered rows; any other task list (Stage 4 dataset tasks) gets rows in task-id order.
    source = source.replace(old, old + f"\n    _s4 = {sorted(tasks)!r}\n    rows = [r for r in rows if r['task_id'] in _s4] if set(_s4) <= {{r['task_id'] for r in rows}} else [dict(task_id=t, stratum='') for t in _s4]")
old = 'out = R / "runs/large_env_20261101" / a.run'
assert old in source
source = source.replace(old, 'out = R / "runs/stage4_20261119/ppo" / a.run')
# B2 (2026-11-19): --reset failure_rate = BeyondMimic failure-rate start sampling (s4_reset_b2.FailureRateReset).
for old, new in (('choices=["uniform", "value_guided"]', 'choices=["uniform", "value_guided", "failure_rate"]'),
                 ('value_guided=a.reset == "value_guided")', 'value_guided=a.reset if a.reset != "uniform" else False)'),
                 ('self.buffers = [ValueGuidedReset(e) for e in self.envs] if value_guided else None',
                  'self.buffers = [(FailureRateReset if value_guided == "failure_rate" else ValueGuidedReset)(e) for e in self.envs] if value_guided else None')):
    assert source.count(old) == 1, old
    source = source.replace(old, new)
# Tuning (plan: 24 random-search trials per method on Probe-40, s4_tune.py): S4_PPO_HP = JSON overrides of the
# registered PPO constants (lr, entropy, clip, epochs, minibatches, gamma, lam); absent keys keep the registered values.
HP = json.loads(os.environ.get("S4_PPO_HP", "{}"))
for key, old, fmt in (("lr", "lr = 2e-4 * (.03", "lr = {} * (.03"), ("lr", "lr=2e-4, betas", "lr={}, betas"),
                      ("entropy", "- .001 * entropy", "- {} * entropy"), ("clip", "ratio.clamp(.8, 1.2)", "ratio.clamp(1 - {0}, 1 + {0})"),
                      ("epochs", "for epoch in range(5):", "for epoch in range({}):"), ("minibatches", "order.chunk(4)", "order.chunk({})"),
                      ("gamma", "bootstrap, gamma=.99, lam=.95)", "bootstrap, gamma={}, lam=.95)"), ("lam", "lam=.95)", "lam={})")):
    if key in HP:
        assert source.count(old) == 1, old
        source = source.replace(old, fmt.format(HP[key]))
sys.path.insert(0, str(R / "stage4_20261119"))
from s4_reset_b2 import FailureRateReset  # noqa: E402
extra = {}
if os.environ.get("S4_STREAMS"):  # opt-in concurrent task physics, the same module SuperDex uses (s4_streams.py)
    import s4_streams  # noqa: E402
    assert source.count(s4_streams.OLD_PHYSICS) == 1
    source = source.replace(s4_streams.OLD_PHYSICS, s4_streams.NEW_PHYSICS)
    extra["_s4_step_all"] = s4_streams.step_all
sys.argv = [str(path)] + args
exec(compile(source, str(path), "exec"), {"__name__": "__main__", "__file__": str(path), "FailureRateReset": FailureRateReset, **extra})
