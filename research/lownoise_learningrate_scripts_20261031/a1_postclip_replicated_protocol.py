"""Explicit new experiment using a verified identical but unstable initializer."""
def validate_initializer(setup,audit):
 assert setup['gate_passed'] is False and setup['regular']==2 and setup['n']==3
 assert setup['controls']==[98,98,98] and setup['network_updates']==0 and setup['all_weights_unchanged']
 assert audit['status']=='RETENTION_GATE_FAILED_NO_PPO'
 assert audit['CPU_same_function_verified_on_all_recorded_inputs']
 assert len(audit['records'])==9 and all(r['exact_CPU_action_equality'] and r['max_recorded_action_reconstruction_error']<2e-5 for r in audit['records'])
 assert not audit['gate_reinterpreted_as_pass']
 return 'IDENTICAL_INITIALIZER_WITH_OBSERVED_ROLLOUT_VARIABILITY'

def schedule(old,fresh):
 assert len(old)==4 and len(fresh)==16 and len(set(old+fresh))==20
 return [dict(seed=s,repeat=0,set='existing') for s in old]+[dict(seed=s,repeat=r,set='fresh') for r in range(2) for s in fresh]

def paired_gate(after,before,fresh):
 result={}
 for tag,rows in [('after',after),('before',before)]:
  result[tag]=[]
  for rep in range(2):
   group=[x for x in rows if x['evaluation_set']=='fresh' and x['repeat']==rep]
   complete=len(group)==16 and [x['seed'] for x in group]==fresh
   result[tag].append(dict(complete=complete,n=len(group),regular=sum(x['regular_success'] for x in group),strict=sum(x['strict_success'] for x in group)))
 passed=all(result[t][r]['complete'] for t in result for r in range(2)) and all(result['after'][r]['regular']>=8 and result['after'][r]['regular']-result['before'][r]['regular']>=4 for r in range(2))
 return dict(local_gate_passed=passed,per_repeat=result,independent_development_conditions=16,physical_replays_per_condition=2,full_A1_complete=False)
