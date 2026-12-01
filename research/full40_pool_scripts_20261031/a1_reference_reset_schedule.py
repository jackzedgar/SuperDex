"""Candidate reset schedule. CPU-only; not used by the running v6 experiment."""
def draw_reference_reset(phase_rng,mixture_rng,length,phase0_probability,original_memory_at_phase0,excluded_seeds):
 if length<2 or not 0<=phase0_probability<=1:raise ValueError('Invalid reset schedule')
 # Always retain the original uniform-phase and31-bitseed draw ordering.
 uniform_phase=int(phase_rng.integers(length-1));seed=int(phase_rng.integers(2**31));rejected=0
 while seed in excluded_seeds:
  rejected+=1
  if rejected>100000:raise RuntimeError('No permitted reset seed found')
  seed=int(phase_rng.integers(2**31))
 force_phase0=float(mixture_rng.random())<phase0_probability
 phase=0 if force_phase0 else uniform_phase
 memory='original' if original_memory_at_phase0 and phase==0 else 'velocity_consistent'
 return dict(phase=phase,seed=seed,uniform_phase=uniform_phase,forced_phase0=force_phase0,memory=memory,seed_rejections=rejected)

def tag_episode_from_reset(episode,reset):
 """Replace inherited uniform-reset labels with the reset actually used."""
 for key in ['lane','episode_id','task','seed']:
  if episode[key]!=reset[key]:raise ValueError('Episode/reset mismatch: '+key)
 if episode['start_phase']!=reset['phase']:raise ValueError('Episode/reset phase mismatch')
 return dict(episode,reset_mode=reset['reset_mode'],reset_memory_mode=reset['training_memory'],
             phase0_probability=reset['phase0_probability'],forced_phase0=reset['forced_phase0'],
             uniform_phase=reset['uniform_phase'])
