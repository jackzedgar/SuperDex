"""Phase 28 remote-only budget entry point sharing the original Lambda ledger.

Older modules and grants remain unchanged. This module never creates a ledger;
the explicit, locked 330 -> 338 hour migration must already have succeeded.
"""
import argparse
from contextlib import contextmanager
import getpass
import json
import math
from pathlib import Path
import socket
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/a1_full_20261028'
CAP = 338 * 3600
ALLOCATION = 'configs/a1_execution_allocation_phase28_20261101.json'
AUTHORIZATION = 'configs/a1_execution_authorization_phase28_20261101.json'
PROTECTED_PHASES = {'collection': 116.75 * 3600, 'models_initial': 30 * 3600, 'evaluation': 8 * 3600, 'revision27_goal_time_matched_comparison': 8 * 3600}
PHASE = 'revision28_collection_time_interface_pilot'


def validate_allocation(allocation):
    hours = allocation['limits_hours']
    assert all(isinstance(v, (int, float)) and not isinstance(v, bool)
               and math.isfinite(v) and v >= 0 for v in hours.values())
    phases = {k: round(v * 3600) for k, v in hours.items()}
    assert all(abs(hours[k] * 3600 - v) < 1e-6 for k, v in phases.items())
    assert sum(phases.values()) == CAP, 'Allocation must total exactly 338 GPU-process hours'
    assert all(phases.get(k) == v for k, v in PROTECTED_PHASES.items()), 'Formal budgets changed'
    revisions = [k for k in phases if k.startswith('revision28_')]
    assert revisions == [PHASE] and phases[PHASE] == 900, 'Exactly the registered900-second phase28 pilot'
    return phases


PHASES = validate_allocation(json.loads((ROOT / ALLOCATION).read_text()))


def atomic(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def elapsed(job, now):
    if job.get('status') == 'finished':
        return job['seconds']
    if job.get('status') == 'remote_reserved':
        return 0
    return max(0, now - job['started'])


@contextmanager
def exclusive_ledger_lock():
    # Deliberately the same file and Linux flock protocol as the original module.
    import fcntl
    with (RUN / 'gpu_ledger.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def validate_ledger(ledger):
    assert ledger['cap_seconds'] == CAP and ledger['phase_caps'] == PHASES, 'Active ledger allocation mismatch'
    assert ledger['active_allocation'] == ALLOCATION, 'Explicit phase 28 migration required'
    assert len({j['name'] for j in ledger['jobs']}) == len(ledger['jobs'])


def mutate(fn):
    assert socket.gethostname().lower() == 'lambda' and getpass.getuser() == 'youran'
    with exclusive_ledger_lock():
        path = RUN / 'gpu_ledger.json'
        ledger = json.loads(path.read_text())  # Never silently replace missing history.
        validate_ledger(ledger)
        result = fn(ledger)
        validate_ledger(ledger)
        now = time.time()
        ledger['last_updated'] = now
        ledger['used_seconds'] = sum(elapsed(j, now) for j in ledger['jobs'])
        atomic(path, ledger)
        return result


def existing():
    return json.loads((RUN / 'gpu_ledger.json').read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--status', action='store_true')
    action.add_argument('--remote-reserve', type=Path)
    action.add_argument('--remote-reconcile', type=Path)
    args = parser.parse_args()
    if args.status:
        result = existing()
    else:
        from a1_remote_budget import reserve, reconcile
        value = json.loads((args.remote_reserve or args.remote_reconcile).read_text())
        result = (reserve if args.remote_reserve else reconcile)(value, sys.modules[__name__])
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
