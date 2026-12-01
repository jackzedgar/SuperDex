"""Actual-parent CPU audit; never allocates CUDA or runs a physical control."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
import a1_policy as P
from a1_continuation_initialization import validate_parent
from a1_phase27_configuration import validate_configuration, validate_pair

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def without_column(x, index):
    return torch.cat((x[:, :index], x[:, index + 1:]), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True, type=Path)
    ap.add_argument('--other-config', required=True, type=Path)
    ap.add_argument('--output', type=Path)
    args = ap.parse_args()
    assert not torch.cuda.is_initialized()
    torch.set_num_threads(1)
    c = json.loads(args.config.read_text())
    other = json.loads(args.other_config.read_text())
    validate_pair(c, other)
    for relative, digest in c['source_hashes'].items():
        assert sha(ROOT / relative) == digest, relative
    for key in ['parent_checkpoint', 'manifest', 'portable_manifest', 'parent_terminal_audit', 'engineering_audit']:
        hashkey = 'parent_sha256' if key == 'parent_checkpoint' else key + '_sha256'
        assert sha(ROOT / c[key]) == c[hashkey], key
    parent = torch.load(ROOT / c['parent_checkpoint'], map_location='cpu', weights_only=False)
    validate_parent(parent, c)
    assert json.loads((ROOT / c['parent_terminal_audit']).read_text())['status'] == 'REFERENCE_COMPARISON_ARM_TERMINAL_CPU_AUDIT_PASS'
    legacy = P.legacy.CollectorPolicy(280043).eval()
    legacy.load_state_dict(parent['policy'])
    policy = P.CollectorPolicy(280043).eval()
    upgraded = P.upgrade_legacy_state_dict(parent['policy'])
    policy.load_state_dict(upgraded)
    names = [n for n, _ in legacy.named_parameters()]
    assert names == [n for n, _ in policy.named_parameters()]
    columns = {'encoder.0.weight': 1000, 'critic.0.weight': 1337}
    for name, old in parent['policy'].items():
        new = upgraded[name]
        if name in columns:
            assert torch.count_nonzero(new[:, columns[name]]) == 0
            new = without_column(new, columns[name])
        assert torch.equal(old, new), name
    migrated = P.upgrade_legacy_optimizer_state(parent['optimizer'], names)
    assert migrated['param_groups'] == parent['optimizer']['param_groups']
    ids = [i for group in migrated['param_groups'] for i in group['params']]
    moment_tensors = 0
    for pid, name in zip(ids, names):
        for key, old in parent['optimizer']['state'][pid].items():
            new = migrated['state'][pid][key]
            if torch.is_tensor(old):
                if name in columns and key in ['exp_avg', 'exp_avg_sq', 'max_exp_avg_sq']:
                    assert torch.count_nonzero(new[:, columns[name]]) == 0
                    new = without_column(new, columns[name])
                assert torch.equal(new, old), (name, key)
                moment_tensors += 1
            else:
                assert new == old
    assert {int(v['step']) for v in migrated['state'].values()} == {31280}
    opt = torch.optim.Adam(policy.parameters(), lr=c['learning_rate'], betas=(.9, .95))
    opt.load_state_dict(migrated)
    for pg in opt.param_groups:
        pg['lr'] = c['learning_rate']
    assert all(pg['lr'] == 1e-5 for pg in opt.param_groups)
    assert torch.equal(policy.logstd, legacy.logstd)
    torch.manual_seed(283199)
    obs = torch.randn(11, 546)
    goal = torch.randn(11, 1000)
    value = torch.randn(11, 1665)
    times = torch.linspace(0, 1.7, 11)
    new_goal = torch.cat((goal, times[:, None]), 1)
    new_value = torch.cat((value[:, :1337], times[:, None], value[:, 1337:]), 1)
    with torch.no_grad():
        mean_error = float((legacy.distribution(obs, goal).mean - policy.distribution(obs, new_goal).mean).abs().max())
        value_error = float((legacy.value(value) - policy.value(new_value)).abs().max())
    assert mean_error <= 5e-6 and value_error <= 5e-6, (mean_error, value_error)
    gradients = {}
    for mode in ['remaining', 'masked']:
        active_times = times if mode == 'remaining' else torch.zeros_like(times)
        g = torch.cat((goal, active_times[:, None]), 1)
        v = torch.cat((value[:, :1337], active_times[:, None], value[:, 1337:]), 1)
        policy.zero_grad(set_to_none=True)
        (policy.distribution(obs, g).mean.square().mean() + policy.value(v).square().mean()).backward()
        grads = dict(actor=float(policy.encoder[0].weight.grad[:, 1000].abs().max()), critic=float(policy.critic[0].weight.grad[:, 1337].abs().max()))
        assert all(x > 0 for x in grads.values()) if mode == 'remaining' else all(x == 0 for x in grads.values()), grads
        gradients[mode] = grads
    input_checks = []
    for mode in ['remaining', 'masked']:
        importlib.reload(P)
        P.set_time_mode(mode)
        phase = torch.tensor([0, 10, 100, 140])
        for length in [151, torch.tensor([151, 151, 151, 151])]:
            task = SimpleNamespace(length=length)
            original_obs, original_goal = torch.randn(4, 546), torch.randn(4, 1000)
            with patch.object(P.legacy, 'policy_inputs', return_value=(original_obs, original_goal)):
                got_obs, got_goal = P.policy_inputs(task, None, None, phase)
            assert torch.equal(got_obs, original_obs) and torch.equal(got_goal[:, :1000], original_goal)
            expected = (151 - 1 - phase).float() / 1000 if mode == 'remaining' else torch.zeros(4)
            assert torch.equal(got_goal[:, -1], expected)
            input_checks.append(dict(mode=mode, vector_length=torch.is_tensor(length), time_values=got_goal[:, -1].tolist()))
        try:
            P.set_time_mode('masked' if mode == 'remaining' else 'remaining')
        except AssertionError:
            pass
        else:
            raise AssertionError('Changing a configured interface must fail')
    assert not torch.cuda.is_initialized()
    report = dict(status='PHASE27_ACTUAL_PARENT_CPU_AUDIT_PASS', parent_sha256=c['parent_sha256'],
                  paired_configuration_equal_except=['run', 'time_mode'], policy_tensors_verified=len(upgraded),
                  optimizer_tensors_verified=moment_tensors, Adam_steps=31280, inherited_noise_exact=True,
                  learning_rate=1e-5, mean_max_abs_error=mean_error, value_max_abs_error=value_error,
                  time_column_gradients=gradients, input_checks=input_checks,
                  config_sha256={str(args.config): sha(args.config), str(args.other_config): sha(args.other_config)},
                  source_hashes=c['source_hashes'], GPU_started=False, physical_controls=0)
    if args.output:
        with args.output.open('x') as f:
            json.dump(report, f, indent=2)
            f.write('\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
