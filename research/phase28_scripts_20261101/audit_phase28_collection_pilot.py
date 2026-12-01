"""Independent CPU readback of physical episodes and native policy commands."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(1, str(ROOT / 'collection_v4_r2_runtime_20261101'))
import numpy as np
import torch
from a1_collection_v4 import load_candidate_policy_cpu
from a1_episode_contract import is_complete_episode
from a1_episode_data import EpisodeShard, pack_state, unpack_state, split_family
from a1_collection_pool_records import EpisodePlan, episode_noise
from a1_task_runtime import TaskTensors
from a1_env import A1Env
from a1_world_model import control_context
from a1_state import analytic_control
from a1_policy import policy_inputs
from phase28_protocol import validate


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def reconstructed_history(request, initial, time):
    old = np.concatenate([initial.reshape(2, 3, 26).transpose(1, 0, 2), request[:time].reshape(-1, 2, 26)], axis=0)
    return old[-3:].transpose(1, 0, 2).copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True, type=Path)
    ap.add_argument('--output', required=True, type=Path)
    args = ap.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and not torch.cuda.is_initialized()
    torch.set_num_threads(1)
    c = json.loads(args.config.read_text())
    mf = json.loads((ROOT / c['manifest']).read_text())
    validate(c, mf)
    assert sha(ROOT / c['manifest']) == c['manifest_sha256']
    for path, expected in c['source_hashes'].items():
        assert sha(ROOT / path) == expected, path
    out = ROOT / 'runs/a1_full_20261028' / c['run']
    job = ROOT / 'runs/a1_remote_jobs' / c['run']
    grant = json.loads((job / 'grant.json').read_text())
    receipt = json.loads((job / 'receipt.json').read_text())
    assert receipt['name'] == c['run'] and receipt['grant_sha256'] == canonical(grant)
    assert receipt['status'] == 'finished' and receipt['identity_checked_alive'] is False
    assert receipt['seconds'] <= 300 and receipt['peak_process_gpu_mib'] <= 8192
    assert grant['limit_seconds'] == 300 and grant['phase'] == c['phase']
    for path, expected in grant['source_hashes'].items():
        assert sha(ROOT / path) == expected, path
    assert json.loads((out / 'configuration.json').read_text()) == c
    summary = json.loads((out / 'summary.json').read_text())
    assert summary['formal'] is False and summary['optimizer_updates'] == summary['passports_issued'] == 0
    assert summary['mode'] == c['mode'] and not summary['formal_data_written']
    assert not list(out.rglob('*passport*.json'))
    policy, record = load_candidate_policy_cpu(ROOT, c['checkpoint'], c['mode'])
    assert record['formal_eligible'] is False and record['sha256'] == c['checkpoint_sha256']
    reports = []
    for task_row in c['tasks']:
        path = out / task_row['task_id']
        if not (path / 'summary.json').is_file():
            continue
        row_summary = json.loads((path / 'summary.json').read_text())
        shard = EpisodeShard(path)
        entries = [json.loads(line) for line in (path / 'episodes.jsonl').read_text().splitlines() if line]
        assert shard.meta['policy_checkpoint'] == record
        assert shard.meta['quality'] == 'hardware_smoke_only' and shard.meta['task_id'] == task_row['task_id']
        task = TaskTensors(ROOT / task_row['task_path'], 'cpu')
        plan = EpisodePlan(path / 'pool_reservations.jsonl', task_row['seed'], task.length - 1)
        plan.verify_commits(entries)
        time_rows = [json.loads(line) for line in (path / 'time_inputs.jsonl').read_text().splitlines() if line]
        assert sha(path / 'time_inputs.jsonl') == row_summary['time_inputs_sha256']
        time_lookup = {(r['ordinal'], r['phase']): r for r in time_rows}
        assert len(time_lookup) == len(time_rows) == row_summary['time_samples'] == row_summary['stored_controls']
        dummy = object.__new__(A1Env)
        dummy.task, dummy.device = task, 'cpu'
        dummy.lo = torch.tensor(task.m.actuator_ctrlrange[:, 0], dtype=torch.float32)
        dummy.hi = torch.tensor(task.m.actuator_ctrlrange[:, 1], dtype=torch.float32)
        errors = dict(policy_action=0., requested_command=0., applied_command=0., initial_memory=0., servo=0.)
        episode_arrays = {}
        for index, entry in enumerate(entries):
            meta = entry['metadata']
            assert meta['formal'] is False and meta['policy_interface'] == record['policy_interface'] and meta['time_mode'] == c['mode']
            assert meta['policy_checkpoint_sha256'] == c['checkpoint_sha256'] and meta['collection_policy_sha256'] == record['collection_policy_sha256']
            assert meta['reset_mode'] == 'uniform_reference' and meta['collection_reset_memory_mode'] == 'original' and meta['policy_noise_sigma'] == .1
            assert meta['training_reset_mode'] == 'phase0_reference_mixture' and meta['bootstrap'] is False
            assert meta['context']['seed'] == entry['seed'] and meta['context']['randomized'] is True
            assert entry['family'] == shard.meta['source_family'] + ':' + str(entry['seed'])
            assert entry['split'] == split_family(entry['family'])
            arrays = {key: np.array(shard.arrays[key][entry['offsets'][key]:entry['offsets'][key] + entry['lengths'][key]], copy=True) for key in shard.meta['columns']}
            h = hashlib.sha256()
            for key, arr in arrays.items():
                assert np.isfinite(arr).all()
                h.update(key.encode()); h.update(arr.tobytes())
            assert h.hexdigest() == entry['episode_sha256']
            count, start = entry['controls'], entry['phase_start']
            assert np.array_equal(arrays['phase'].reshape(-1), np.arange(start, start + count + 1))
            assert bool(arrays['terminated'][-1, 0]) == is_complete_episode(entry)
            assert not arrays['terminated'][:-1].any()
            initial = arrays['initial_history'][0]
            request, action, applied = arrays['request'], arrays['action'], arrays['applied']
            assert np.array_equal(arrays['generalized'][0, :task.m.nq], task.qpos[start].numpy())
            assert np.array_equal(arrays['generalized'][0, task.m.nq:], task.qvel[start].numpy())
            dummy.qpos = torch.from_numpy(arrays['generalized'][0, :task.m.nq])[None]
            initial_world = dummy._world(dummy.qpos[:, :task.nu])
            memory_error = float((torch.from_numpy(initial).reshape(1, 2, 3, 26) - initial_world[:, :, None].expand(-1, -1, 3, -1)).abs().max())
            errors['initial_memory'] = max(errors['initial_memory'], memory_error)
            assert memory_error <= 5e-5
            history = np.stack([reconstructed_history(request, initial, t) for t in range(count + 1)])
            states = unpack_state(torch.from_numpy(arrays['state']), torch.from_numpy(history))
            state_history = torch.stack([states[max(0, t-2):t+1] if t >= 2 else states[0:1].expand(3, -1) if t == 0 else torch.stack([states[0], states[0], states[1]]) for t in range(count)])
            clipped = torch.from_numpy(action).clamp(-1, 1) * task.mask.repeat_interleave(26, -1)
            ah = torch.cat([torch.zeros(3, 52), clipped], 0)
            action_history = torch.stack([ah[t:t+3] for t in range(count)])
            rng = episode_noise(plan.rows[meta['collection_pool_ordinal']])
            noise = torch.from_numpy(np.stack([rng.standard_normal(52).astype(np.float32) for _ in range(count)]))
            for begin in range(0, count, 64):
                end = min(count, begin + 64)
                obs, goal = policy_inputs(task, state_history[begin:end], action_history[begin:end], torch.arange(start + begin, start + end))
                with torch.no_grad():
                    dist = policy.distribution(obs, goal)
                    predicted = (dist.mean + dist.stddev * noise[begin:end]) * task.mask.repeat_interleave(26, -1)
                pe = float((predicted - torch.from_numpy(action[begin:end])).abs().max())
                errors['policy_action'] = max(errors['policy_action'], pe)
                assert pe <= 2e-5, ('CPU policy/action reconstruction', pe)
            delay, tau, offset = control_context(torch.from_numpy(arrays['context']))
            for t in range(count):
                tr = time_lookup[(meta['collection_pool_ordinal'], start + t)]
                assert tr['mode'] == c['mode'] and tr['task_length'] == task.length and tr['lane'] == meta['collection_pool_lane']
                expected_time = np.float32(task.length - 1 - start - t) * np.float32(1/1000) if c['mode'] == 'remaining' else np.float32(0)
                assert np.float32(tr['time_scalar']) == expected_time
                dummy.qpos = torch.from_numpy(arrays['generalized'][t, :task.m.nq])[None]
                raw = task.base_command[start+t].reshape(1, 2, 26) + clipped[t].reshape(1, 2, 26) * task.scale
                expected_request = dummy._world(dummy._local(raw).clamp(dummy.lo, dummy.hi)).flatten(1)
                re = float((expected_request - torch.from_numpy(request[t])[None]).abs().max())
                control, servo = analytic_control(states[t:t+1], torch.from_numpy(request[t])[None], task.mask, delay, tau, offset)
                expected_applied = dummy._world(dummy._local(control).clamp(dummy.lo, dummy.hi)).flatten(1)
                ae = float((expected_applied - torch.from_numpy(applied[t])[None]).abs().max())
                se = float((servo.flatten(1) - torch.from_numpy(arrays['state'][t+1, -12:])[None]).abs().max())
                errors['requested_command'] = max(errors['requested_command'], re)
                errors['applied_command'] = max(errors['applied_command'], ae)
                errors['servo'] = max(errors['servo'], se)
                assert max(re, ae, se) <= 5e-5, ('Original command/lag/servo equations', re, ae, se)
            episode_arrays[index] = arrays
        coverage = {}
        for horizon in [8, 32]:
            suitable = [i for i, e in enumerate(entries) if is_complete_episode(e) and e['controls'] >= horizon]
            coverage[str(horizon)] = len(suitable)
            if not suitable:
                continue
            i = suitable[0]
            for t in sorted(set([0, entries[i]['controls'] - horizon])):
                window = shard.window([i], [t], horizon)
                arrays = episode_arrays[i]
                assert torch.equal(window['commands'][0], torch.from_numpy(arrays['request'][t:t+horizon]))
                assert torch.equal(pack_state(window['start'])[0], torch.from_numpy(arrays['state'][t]))
                assert torch.equal(pack_state(window['target'])[0], torch.from_numpy(arrays['state'][t+1:t+horizon+1]))
                expected_history = reconstructed_history(arrays['request'], arrays['initial_history'][0], t)
                actual_history = window['start'][0, :274].reshape(2, 137)[:, 53:131].reshape(2, 3, 26)
                assert torch.equal(actual_history, torch.from_numpy(expected_history))
            try:
                shard.window([i], [entries[i]['controls'] - horizon + 1], horizon)
            except AssertionError:
                pass
            else:
                raise AssertionError('Window crossed an episode boundary')
        stored = sum(e['controls'] for e in entries)
        complete = sum(e['controls'] for e in entries if is_complete_episode(e))
        assert stored == row_summary['stored_controls'] and complete == row_summary['real_dataset_controls']
        assert row_summary['all_physical_controls_this_process'] == stored + row_summary['warmup_controls']
        assert row_summary['warmup_controls'] == 8
        assert row_summary['audit']['reset_checks'] == row_summary['audit']['reset_isolation_checks'] >= 8
        assert row_summary['audit']['input_checks'] == row_summary['audit']['packed_checks'] == stored
        artifacts = {p.name: sha(p) for p in path.iterdir() if p.is_file()}
        reports.append(dict(task=task_row['task_id'], stratum=task_row['stratum'], episodes=len(entries), stored_controls=stored,
                            complete_controls=complete, windows_available=coverage, max_errors=errors,
                            original_reset_and_noise_verified=True, shard_artifact_manifest_sha256=canonical(artifacts)))
    complete = (summary['status'] == 'PHASE28_PILOT_PHYSICAL_COMPLETE' and len(reports) == 4 and
                all(r['windows_available']['8'] > 0 and r['windows_available']['32'] > 0 for r in reports) and
                receipt['reason'] == 'completed' and receipt['returncode'] == 0)
    assert not torch.cuda.is_initialized()
    result = dict(status='PHASE28_COLLECTION_PILOT_INDEPENDENT_CPU_AUDIT_PASS' if complete else 'PHASE28_COLLECTION_PILOT_COVERAGE_INCOMPLETE',
                  run=c['run'], mode=c['mode'], physical_pilot_pass=complete, tasks=reports,
                  checkpoint_sha256=c['checkpoint_sha256'], source_hashes_verified=len(c['source_hashes']),
                  summary_sha256=sha(out / 'summary.json'), receipt_sha256=sha(job / 'receipt.json'),
                  auditor_sha256=sha(Path(__file__)), formal=False, GPU_started_by_auditor=False,
                  passports_issued=0, formal_data_written=False, full40_preflight_complete=False)
    with args.output.open('x') as f:
        json.dump(result, f, indent=2)
        f.write('\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
