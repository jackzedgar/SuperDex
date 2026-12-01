"""Prepare the real reader/writer without physical simulation or qualification."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(1, str(ROOT / 'collection_v4_r2_runtime_20261101'))
import numpy as np
import torch
from phase28_protocol import validate
from a1_collection_v4 import load_candidate_policy_cpu
from a1_collection_v4_writer import EpisodeWriter
from a1_episode_data import EpisodeShard
from audit_phase28_collection_pilot import reconstructed_history
import run_phase28_collection_pilot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', required=True, type=Path)
    args = ap.parse_args()
    torch.set_num_threads(1)
    assert not torch.cuda.is_initialized()
    manifest = json.loads((ROOT / 'configs/a1_probe40_v1.json').read_text())
    checks = 0
    for mode in ['remaining', 'masked']:
        c = json.loads((ROOT / ('configs/a1_phase28_collection_' + mode + '_pilot_20261101.json')).read_text())
        validate(c, manifest)
        for path, h in c['source_hashes'].items():
            assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == h
        for key, value in [('formal', True), ('worlds', 1), ('controls_per_task', 512), ('supervisor_limit_seconds', 301), ('internal_limit_seconds', 301), ('mode', 'legacy')]:
            bad = copy.deepcopy(c); bad[key] = value
            try:
                validate(bad, manifest)
            except AssertionError:
                checks += 1
            else:
                raise AssertionError('Invalid pilot configuration accepted: ' + key)
    c = json.loads((ROOT / 'configs/a1_phase28_collection_remaining_pilot_20261101.json').read_text())
    _, record = load_candidate_policy_cpu(ROOT, c['checkpoint'], 'remaining')
    task = SimpleNamespace(m=SimpleNamespace(nq=1, nv=1), meta=dict(task_id='SYNTHETIC_TEST_ONLY', object={'object_key': 'synthetic'}, stratum='synthetic'), sides=['right'], mask=torch.tensor([[1., 0.]]))
    with tempfile.TemporaryDirectory(prefix='phase28_synthetic_', dir=str(args.output.parent)) as temporary:
        writer = EpisodeWriter(temporary, task, 'hardware_smoke_only', record, 'synthetic_test_family')
        n = 48
        arrays = {}
        for key, spec in writer.spec.items():
            count = n + 1 if key in ['state', 'generalized', 'contact', 'phase', 'contact_ranges'] else 1 if key in ['context', 'initial_history'] else 0 if key == 'contact_details' else n
            arrays[key] = np.zeros((count, spec['width']), dtype=spec['dtype'])
        arrays['phase'][:, 0] = np.arange(n + 1)
        arrays['terminated'][-1, 0] = 1
        arrays['request'][:, :26] = np.arange(n, dtype=np.float32)[:, None] * .001
        arrays['initial_history'][0, :78] = np.arange(78, dtype=np.float32) * .0001
        writer.append(arrays, 123, 0, 'reference_end', metadata=dict(formal=False))
        reader = EpisodeShard(temporary)
        for horizon in [8, 32]:
            for t in [0, 1, n - horizon]:
                window = reader.window([0], [t], horizon)
                assert torch.equal(window['commands'][0], torch.from_numpy(arrays['request'][t:t+horizon]))
                actual = window['start'][0, :274].reshape(2, 137)[:, 53:131].reshape(2, 3, 26)
                assert torch.equal(actual, torch.from_numpy(reconstructed_history(arrays['request'], arrays['initial_history'][0], t)))
                checks += 1
            try:
                reader.window([0], [n-horizon+1], horizon)
            except AssertionError:
                checks += 1
            else:
                raise AssertionError('Synthetic window crossed episode boundary')
        try:
            writer.append(arrays, 124, 0, 'reference_end', metadata=dict(formal=True))
        except ValueError:
            checks += 1
        else:
            raise AssertionError('Engineering writer allowed formal data')
    assert not torch.cuda.is_initialized()
    result = dict(status='PHASE28_CPU_ENTRY_WRITER_READER_PREPARATION_PASS', checks=checks,
                  real_initial_policy_loaded=True, synthetic_windows_tested=[8,32],
                  GPU_started=False, physical_controls=0, passports_issued=0, formal_data_written=False,
                  physical_pilot_verified=False, full40_physical_qualification_verified=False)
    with args.output.open('x') as f:
        json.dump(result, f, indent=2); f.write('\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
