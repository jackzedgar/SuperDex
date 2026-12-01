"""Fixed endpoint comparison of remaining time versus a zero-masked scalar."""
from a1_reference_training_protocol import reset_protocol


def validate_configuration(c):
    expected = reset_protocol(c['phase0_probability'], c['original_memory_at_phase0'], c['mixture_seed'])
    assert c['training_reset_protocol'] == expected and c['reset_mode'] == expected['reset_mode']
    assert c['time_mode'] in ('remaining', 'masked')
    assert c['global_batch'] == 2048 and c['workers'] == 1
    assert c['updates'] == 240 and c['development_milestones'] == [0, 120, 240]
    assert c['development_replays'] == 2 and c['development_seeds'] == [280046, 280047, 280048, 280049]
    assert c['action_seed'] == 283100 and c['reset_seed'] == 283101 and c['mixture_seed'] == 283102
    assert c['learning_rate'] == 1e-5 and c['initial_noise_sigma'] is None
    assert c['continuation_candidate'] == 'original_noise'
    assert c['phase0_probability'] == .5 and c['original_memory_at_phase0'] is False
    assert c['smoke'] is False and c['early_learning_stop'] is False
    assert c['quality_passports_allowed'] is False
    assert c['policy_interface'] == 'goal_remaining_steps_v2_matched_mask'
    assert c['goal_dim'] == 1001 and c['value_dim'] == 1666
    assert c['internal_limit_seconds'] == 14200
    assert c['parent_sha256'] == 'f7b9745546be0a5cfc642adf9acd04468a56ef973c98e5ad8c538dc3af60f454'
    return expected


def validate_pair(a, b):
    validate_configuration(a)
    validate_configuration(b)
    assert {a['time_mode'], b['time_mode']} == {'remaining', 'masked'}
    ignored = {'run', 'time_mode'}
    assert {k: v for k, v in a.items() if k not in ignored} == {k: v for k, v in b.items() if k not in ignored}
    return True
