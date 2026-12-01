"""Bounded real-writer engineering pilot. Never qualifies or publishes data."""
import argparse
import gc
import getpass
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(1, str(ROOT / 'collection_v4_r2_runtime_20261101'))
import numpy as np
import torch
import warp as wp
import a1_policy as P
from a1_collection_v4 import load_candidate_policy_cpu, state_sha
from a1_collection_original_pool_v4 import CollectionPool
from phase28_protocol import validate

STOP = False


def halt(*_):
    global STOP
    STOP = True


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


class InstrumentedPool(CollectionPool):
    def __init__(self, *args, time_log, mode, **kwargs):
        self.time_log = time_log
        self.time_mode = mode
        self.time_samples = 0
        super().__init__(*args, **kwargs)

    @torch.no_grad()
    def check_inputs(self, active):
        super().check_inputs(active)
        assert self.goal.shape == (8, 1001)
        assert torch.allclose(self.policy.logstd.exp(), torch.full_like(self.policy.logstd, .1), atol=1e-8, rtol=0)
        remaining = (self.task.length - 1 - self.phase).clamp_min(0).to(self.goal.dtype) / 1000.
        expected = remaining if self.time_mode == 'remaining' else torch.zeros_like(remaining)
        assert torch.equal(self.goal[:, -1], expected)
        values = torch.stack([self.phase.float(), self.goal[:, -1]], -1).cpu().numpy()
        for lane in active:
            row = dict(ordinal=self.buffers[lane].reservation['ordinal'], lane=lane,
                       phase=int(values[lane, 0]), time_scalar=float(values[lane, 1]),
                       task_length=self.task.length, mode=self.time_mode)
            self.time_log.write(json.dumps(row, separators=(',', ':')) + '\n')
            self.time_samples += 1


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True, type=Path)
    args = parser.parse_args()
    c = json.loads(args.config.read_text())
    assert (socket.gethostname(), getpass.getuser()) == (c['hostname'], c['account'])
    assert os.environ['A1_REMOTE_JOB_NAME'] == c['run'] and os.environ.get('A1_REMOTE_GRANT_SHA256')
    assert not torch.cuda.is_initialized(), 'Use phase28 deferred GPU entry: CPU gates precede CUDA allocation'
    mf = json.loads((ROOT / c['manifest']).read_text())
    validate(c, mf)
    assert sha(ROOT / c['manifest']) == c['manifest_sha256']
    for path, digest in c['source_hashes'].items():
        assert sha(ROOT / path) == digest, path
    assert sha(ROOT / c['checkpoint']) == c['checkpoint_sha256']
    torch.set_num_threads(1)
    started = time.monotonic()
    deadline = started + c['internal_limit_seconds']
    signal.signal(signal.SIGTERM, halt)
    signal.signal(signal.SIGINT, halt)
    stopped = lambda: STOP or time.monotonic() >= deadline
    out = ROOT / 'runs/a1_full_20261028' / c['run']
    out.mkdir(exist_ok=False)
    write(out / 'configuration.json', c)
    policy, checkpoint_record = load_candidate_policy_cpu(ROOT, c['checkpoint'], c['mode'])
    assert checkpoint_record['formal_eligible'] is False and not torch.cuda.is_initialized()
    initial_collection_sha = state_sha(policy.state_dict())
    write(out / 'CPU_gate.json', dict(status='UNQUALIFIED_CANDIDATE_CPU_GATE_PASS', checkpoint_record=checkpoint_record,
                                    initial_collection_policy_sha256=initial_collection_sha, CUDA_initialized=False,
                                    formal=False, passports_issued=0))
    # Same allocation guard as the reviewed entry, deliberately after CPU gates.
    maximum = int(os.environ['A1_REMOTE_MAX_GPU_MIB'])
    assert 1024 <= maximum <= 8192 and torch.cuda.device_count() == 1
    total = torch.cuda.get_device_properties(0).total_memory / (1024 ** 2)
    torch.cuda.set_per_process_memory_fraction((maximum - 512) / total, 0)
    wp.config.kernel_cache_dir = os.environ['WARP_CACHE_PATH']
    policy.cuda().eval()
    parent = torch.load(ROOT / c['checkpoint'], map_location='cpu', weights_only=False)
    rows, pool = [], None
    try:
        for t in c['tasks']:
            if stopped():
                break
            task_path = ROOT / t['task_path']
            source = json.loads((task_path / 'source_selection.json').read_text())
            if source['source'] == 'hot3d':
                definitions = json.loads((ROOT / 'data/raw/hot3d/clip_definitions.json').read_text())
                family = definitions[str(int(source['clip'].split('-')[1]))]['sequence_id']
            else:
                family = source['sequence']
            task_out = out / t['task_id']
            task_out.mkdir(exist_ok=False)
            write(out / 'progress.json', dict(stage='BUILD', task=t['task_id'], tasks_complete=len(rows), seconds=time.monotonic() - started))
            before = time.monotonic()
            with (task_out / 'time_inputs.jsonl').open('x') as time_log:
                pool = InstrumentedPool(task_path, policy, task_out, t['seed'], checkpoint_record, family,
                    parent['configuration']['reset_mode'], quality='hardware_smoke_only', formal=False,
                    validate=True, should_stop=stopped, time_log=time_log, mode=c['mode'])
                summary = pool.collect(c['controls_per_task'], stopped,
                    lambda row: write(out / 'progress.json', dict(stage='COLLECT', task=t['task_id'], tasks_complete=len(rows), **row)))
                time_log.flush()
                assert pool.time_samples == pool.real_controls
                summary.update(task=t['task_id'], stratum=t['stratum'], seed=t['seed'], time_samples=pool.time_samples,
                               time_mode=c['mode'], task_length=pool.task.length,
                               time_inputs_sha256=sha(task_out / 'time_inputs.jsonl'),
                               wall_seconds_including_build=time.monotonic() - before)
            write(task_out / 'summary.json', summary)
            rows.append(summary)
            write(out / 'partial_summary.json', dict(rows=rows, formal=False))
            torch.cuda.synchronize()
            torch.cuda.set_stream(torch.cuda.default_stream())
            wp.set_stream(wp.stream_from_torch(torch.cuda.default_stream()))
            for e in pool.envs:
                e.contacts.e = None
            pool = None
            gc.collect()
            torch.cuda.empty_cache()
            if summary['status'] != 'quota_complete':
                break
        assert state_sha(policy.state_dict()) == initial_collection_sha
        assert all(torch.equal(value.detach().cpu(), parent['policy'][name]) for name, value in policy.state_dict().items() if name != 'logstd')
        complete = len(rows) == 4 and all(row['status'] == 'quota_complete' for row in rows)
        result = dict(status='PHASE28_PILOT_PHYSICAL_COMPLETE' if complete else 'PHASE28_PILOT_BOUNDED_STOP',
                      run=c['run'], mode=c['mode'], formal=False, quality='hardware_smoke_only', rows=rows,
                      tasks_expected=4, tasks_complete=len(rows), optimizer_updates=0,
                      physical_controls=sum(row['all_physical_controls_this_process'] for row in rows),
                      complete_controls=sum(row['real_dataset_controls'] for row in rows),
                      stored_controls=sum(row['stored_controls'] for row in rows),
                      collection_policy_sha256=initial_collection_sha, policy_weights_unchanged=True,
                      seconds=time.monotonic() - started, independent_CPU_audit_pending=True,
                      window_8_32_coverage_verified=False, passports_issued=0, formal_data_written=False,
                      full40_preflight_complete=False, full_A1_complete=False)
        write(out / 'summary.json', result)
        print(json.dumps({k: v for k, v in result.items() if k != 'rows'}), flush=True)
    except BaseException:
        write(out / 'fatal.json', dict(traceback=traceback.format_exc(), completed_tasks=len(rows),
                                     live_physical_controls=pool.real_controls if pool else None, formal=False))
        raise


if __name__ == '__main__':
    main()
