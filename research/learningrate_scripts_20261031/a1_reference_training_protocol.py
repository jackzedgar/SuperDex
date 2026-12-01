"""Fixed matched-arm schedule and truthful training-reset provenance."""
def group_index(iteration):
 if not isinstance(iteration,int) or iteration<0:raise ValueError('Nonnegative integer iteration required')
 return (iteration//6)%5

def reset_protocol(probability,original_memory_at_phase0,mixture_seed):
 if type(original_memory_at_phase0) is not bool or probability not in (0,.5):raise ValueError('Unregistered reset arm')
 if probability==0 and original_memory_at_phase0:raise ValueError('Uniform arm retains velocity-consistent memory')
 if not isinstance(mixture_seed,int) or mixture_seed<0:raise ValueError('Invalid mixture seed')
 return dict(algorithm='full40_reference_mixture_v1',reset_mode='uniform_reference' if probability==0 else 'phase0_reference_mixture',
             phase0_probability=float(probability),original_memory_at_phase0=original_memory_at_phase0,
             nonzero_phase_memory='velocity_consistent',mixture_seed=mixture_seed)

def validate_configuration(c):
 expected=reset_protocol(c['phase0_probability'],c['original_memory_at_phase0'],c['mixture_seed'])
 assert c['training_reset_protocol']==expected and c['reset_mode']==expected['reset_mode']
 assert c['global_batch']==2048 and c['workers']==1 and c['development_seeds']==[280046,280047,280048,280049]
 if c['smoke']:
  assert c['updates']==30 and c['development_milestones']==[30] and c['development_replays']==1 and not c['quality_passports_allowed']
 else:
  assert c['updates']==240 and c['development_milestones']==[0,120,240] and c['development_replays']==2 and c['quality_passports_allowed']
 assert c['early_learning_stop'] is False,'Matched fixed endpoint cannot stop selectively on development outcomes'
 return expected
