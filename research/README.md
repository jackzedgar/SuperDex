# SuperDex research code

This is a code-only snapshot of the Lambda workstation project at source
revision `a55d268db97fac1957bcd309a23218db88dadfcb`, synchronized on
2026-10-31 14:26:51 (Asia/Shanghai). Synchronization reads a fixed committed
snapshot and does not modify the workstation checkout or its experiment jobs.
Experiment status was not assessed during this synchronization.

Additional machine snapshots and pending sources are listed in [machines/README.md](machines/README.md).

The current source includes the A1 predictability experiment pipeline, shared
PPO-Sim collection, W0/W1 world models, evaluation, and bounded reset-memory
diagnostics. Experiment completion or positive research results are not implied
by this source snapshot.

## Layout

- `scripts/a1_full_pipeline.py`: A1 orchestration.
- `scripts/train_a1_shared_collector.py`: shared PPO-Sim collection.
- `scripts/train_a1_world_model.py`: world-model training.
- `scripts/a1_world_model.py`: world-model definitions.
- `scripts/a1_prediction_eval.py`: prediction evaluation.
- `scripts/diagnose_a1_reset_memory.py`: bounded reset-memory diagnostics.
- `scripts/audit_a1_repro_paths.py` and `scripts/audit_a1_determinism.py`: reproducibility diagnostics.
- `scripts/benchmark_a1_cache.py`: cache benchmark helper.
- `scripts/a1_reset_memory.py`: training reset actuator-memory helpers.
- `scripts/diagnose_a1_training_reset_phases.py` and `scripts/queue_a1_training_reset_phase_audit.py`: training reset diagnostics.
- `scripts/a1_episode_contract.py` and `scripts/a1_g1_coverage.py`: episode integrity and G1 coverage checks.
- `scripts/diagnose_a1_reference_control.py`: reference-control diagnostics.
- `configs/`: versioned experiment settings and budgets.
- `requirements-*.lock.txt`: recorded environment dependencies.
- `activate_mjw.sh`: workstation environment selection.

Treat this `research/` directory as the project root when using the scripts.
The workstation's existing environment, parent Wuji assets, prepared datasets,
and runtime files are required; this is not a self-contained training package.
Read the entry point and its configuration before starting a new experiment.
No experiment is launched by downloading this branch.

## Scope and provenance

Source scripts, launchers, dependency locks, and configurations are preserved
from the source revision. `source_manifest.json` records their source SHA-256
hashes. The source `.gitignore` is extended with credential exclusions; this
README replaces the workstation's historical run log.

The non-secret `configs/workstations/lambda.env` contains only environment,
device-selection, and path defaults. It contains no credentials.

Datasets, trajectories, checkpoints, model weights (including MANO), caches,
experiment outputs, private research PDFs, SSH material, and the workstation's
Git history are not included. Credentials must stay outside Git. Authenticate
locally with SSH or the connected GitHub integration.

The existing project website is retained at repository root.

## Additional sources (2026-12-01)

The Stage 0-2, Stage 3 and Stage 4 code lives in `stage012_20261103/`, `stage3_20261107/` and
`stage4_20261119/`. In addition, code that existed only on the machines was added without changing
any file already in this repository (where a machine held an older copy of a file published here,
the published version was kept):

- Lambda working tree after `a55d268` (uncommitted there): the per-phase script directories
  (`*_scripts_20261031/`, `*_scripts_20261101/`), new `configs/`, `tests/` and `stage012_20261103/`
  launchers.
- pro5000 deployment copies: environment setup and launch scripts at the root (`setup_env.sh`,
  `run_rebuild.sh`, `run_bench.sh`, `run_w0.sh`, `pro_reqs.txt`, `nccl_t.py`) and a few job helpers
  in `stage012_20261103/` and `stage4_20261119/`.
- 1202a deployment copy: `stage3_20261107/run_fetch.sh`.

Experiment outputs (`runs/`, `reports/`, `results/`, queues and logs), datasets, assets, environments,
third-party references and working notes are not included.
