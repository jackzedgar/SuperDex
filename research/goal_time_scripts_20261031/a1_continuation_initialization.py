"""Explicit continuation initialization; all optimizer moments remain inherited."""
import math
import torch

def validate_parent(parent, config):
    assert parent['formal'] and not parent.get('smoke', False)
    assert parent['controls'] == config['parent_controls'] == 3202219
    assert parent['iteration'] == config['parent_iteration'] == 1564
    assert parent['new_updates'] == 240
    assert parent['configuration']['run'] == 'reference_PPO_phase0_velocity_20261031_001'
    assert {int(s['step']) for s in parent['optimizer']['state'].values()} == {config['parent_adam_steps']} == {31280}
    assert parent['policy_sha256'] == config['parent_policy_sha256']
    candidate = config['continuation_candidate']
    assert candidate in ['original_noise', 'sigma0p2']
    assert config['initial_noise_sigma'] == (None if candidate == 'original_noise' else .2)
    assert config['updates'] == 240 and config['global_batch'] == 2048
    assert config['phase0_probability'] == .5 and config['original_memory_at_phase0'] is False

def initialize_policy(policy, parent, config):
    validate_parent(parent, config)
    policy.load_state_dict(parent['policy'])
    if config['initial_noise_sigma'] is not None:
        with torch.no_grad():
            policy.logstd.fill_(math.log(config['initial_noise_sigma']))

