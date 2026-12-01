"""Require two complete original160-condition replays for each quality passport."""
from a1_pooled_shared_protocol import summarize_development

QUALITY_BANDS={'20':(.15,.30),'50':(.40,.60),'80':(.70,.90)}

def qualify_replicated_development(replays,tasks,seeds):
 assert len(replays)==2
 assert replays[0]['policy_sha256']==replays[1]['policy_sha256']
 assert replays[0]['updates']==replays[1]['updates']
 assert replays[0]['controls']==replays[1]['controls']
 rates=[];strict=[]
 for d in replays:
  check=summarize_development(d['all_conditions'],tasks,seeds)
  assert d['n']==160 and d['regular_success_rate']==check['regular_success_rate'] and d['strict_success_rate']==check['strict_success_rate']
  rates.append(check['regular_success_rate']);strict.append(check['strict_success_rate'])
 eligible=[name for name,(lo,hi) in QUALITY_BANDS.items() if all(lo<=v<=hi for v in rates)]
 return dict(eligible_qualities=eligible,regular_success_rate=sum(rates)/2,strict_success_rate=sum(strict)/2,regular_replay_rates=rates,strict_replay_rates=strict,n_independent_development_conditions=160,physical_replays_each=2,n_physical_episodes=320,policy_sha256=replays[0]['policy_sha256'],updates=replays[0]['updates'],controls=replays[0]['controls'],qualification_rule='Both complete original160-condition physical replays fall in the preregistered original quality band; same policy and update. No heldout access.')

class ExcludingDevelopmentSeedRNG:
 """Preserve original phase draws; reject only forbidden31-bit reset seeds."""
 def __init__(self,rng,excluded):self.rng=rng;self.excluded=frozenset(excluded);self.rejections=0
 def __getattr__(self,key):return getattr(self.rng,key)
 def integers(self,*args,**kwargs):
  value=self.rng.integers(*args,**kwargs)
  if args==(2**31,) and not kwargs:
   while int(value) in self.excluded:
    self.rejections+=1;value=self.rng.integers(*args,**kwargs)
  return value
