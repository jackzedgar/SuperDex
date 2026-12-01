"""Real-checkpoint CPU loading and negative publication tests. No issuance."""
import argparse
import importlib
import json
import math
from pathlib import Path
import torch
from a1_collection_v4 import read_checkpoint_cpu, load_candidate_policy_cpu, candidate_report, state_sha
from a1_collection_v4_writer import episode_metadata


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    torch.set_num_threads(1)
    results = {}
    for mode in ['remaining', 'masked']:
        # The runtime permits one mode per process; this CPU test discards all
        # policy objects before explicitly reloading between isolated cases.
        import a1_policy as P
        importlib.reload(P)
        path = 'runs/a1_full_20261028/phase27_goal_time_' + mode + '_20261101_001/checkpoint_initial.pt'
        cp, meta = read_checkpoint_cpu(args.root, path, mode)
        before = state_sha(cp['policy'])
        policy, record = load_candidate_policy_cpu(args.root, path, mode)
        for name, original in cp['policy'].items():
            if name != 'logstd':
                assert torch.equal(policy.state_dict()[name], original), name
        assert torch.allclose(policy.logstd.exp(), torch.full_like(policy.logstd, .1), atol=1e-8, rtol=0)
        assert all(not p.requires_grad for p in policy.parameters()) and not policy.training
        assert state_sha(cp['policy']) == before
        assert record['formal_eligible'] is False
        metadata = episode_metadata(record, dict(formal=False, reset_mode='uniform_reference', policy_noise_sigma=.1))
        assert metadata['time_mode'] == mode
        for malformed in [{}, dict(formal=1), dict(formal='false')]:
            try:
                episode_metadata(record, malformed)
            except ValueError:
                pass
            else:
                raise AssertionError('Non-boolean formal flag was accepted')
        try:
            episode_metadata(record, dict(formal=True))
        except ValueError:
            pass
        else:
            raise AssertionError('Unqualified candidate admitted a formal episode')
        try:
            read_checkpoint_cpu(args.root, path, 'masked' if mode == 'remaining' else 'remaining')
        except ValueError:
            pass
        else:
            raise AssertionError('Mismatched time mode was accepted')
        candidate = candidate_report(args.root, path, mode)
        assert candidate['independently_verified'] is False and candidate['formal_collection_authorized'] is False
        assert not torch.cuda.is_initialized()
        results[mode] = dict(checkpoint_sha256=meta['checkpoint_sha256'], policy_sha256=before,
                             exact_non_noise_parameters=True, frozen_collection_sigma=.1,
                             candidate_status=candidate['status'], observed_eligible_qualities=candidate['qualification']['eligible_qualities'],
                             formal_episode_rejected=True, wrong_mode_rejected=True)
        del policy, cp
    result = dict(status='COLLECTION_V4_REAL_CHECKPOINT_CPU_COMPATIBILITY_PASS', arms=results,
                  physical_integration_verified=False, GPU_started=False, physical_controls=0,
                  passports_issued=0, formal_data_written=False, active_training_modified=False)
    with args.output.open('x') as f:
        json.dump(result, f, indent=2)
        f.write('\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
