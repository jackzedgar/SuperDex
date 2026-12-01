"""The sole new treatment is the PPO learning rate; preserve the paired control."""
from a1_reference_training_protocol import validate_configuration as validate_reference
def validate_configuration(c):
 protocol=validate_reference(c)
 assert c['run']=='reference_learningrate_lr1e5_20261031_001'
 assert c['learning_rate_candidate']=='lr1e5' and c['learning_rate']==1e-5
 assert c['continuation_candidate']=='original_noise' and c['initial_noise_sigma'] is None
 assert (c['action_seed'],c['reset_seed'],c['mixture_seed'])==(282100,282101,282102)
 assert c['phase0_probability']==.5 and c['original_memory_at_phase0'] is False
 assert not c['smoke'] and c['internal_limit_seconds']==14200
 return protocol
