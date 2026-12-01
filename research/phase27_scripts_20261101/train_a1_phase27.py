"""Matched remaining-time versus masked-time full40 PPO; fixed240 endpoint."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import argparse,gc,getpass,hashlib,json,math,signal,socket,time,traceback,shutil
import numpy as np
import torch
import warp as wp
import a1_policy as P
from a1_policy import CollectorPolicy
from a1_continuation_initialization import validate_parent
from a1_env import A1Env
from a1_policy_task_batch import balanced_task_groups
from a1_reference_mixture_pool import ReferenceMixturePool
from a1_reference_training_protocol import group_index
from a1_phase27_configuration import validate_configuration
from a1_collection_protocol_v3 import FROZEN_COLLECTION_PROTOCOL,formal_collection_reset_mode
from a1_pooled_shared_protocol import summarize_development,checkpoint_commit_matches
from a1_replicated_collector_qualification import qualify_replicated_development
from train_a1_collector import ppo_update,evaluate
R=Path(__file__).resolve().parents[1];STOP=False
def halt(*_):
 global STOP;STOP=True
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):
 q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(d,indent=2)+'\n');q.replace(p)
def save(p,d):
 q=p.with_suffix(p.suffix+'.tmp');torch.save(d,q);q.replace(p)
def digest(state):
 h=hashlib.sha256()
 for k,v in sorted(state.items()):
  a=v.detach().cpu().contiguous().numpy();h.update(k.encode());h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes())
 return h.hexdigest()
def trim():
 torch.cuda.set_stream(torch.cuda.default_stream());wp.set_stream(wp.stream_from_torch(torch.cuda.default_stream()));gc.collect();torch.cuda.empty_cache()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);a=ap.parse_args();c=json.loads(a.config.read_text());protocol=validate_configuration(c);P.set_time_mode(c['time_mode'])
 assert (socket.gethostname(),getpass.getuser())==(c['hostname'],c['account'])
 for path,h in c['source_hashes'].items():assert sha(R/path)==h,path
 for key,hashkey in [('parent_checkpoint','parent_sha256'),('manifest','manifest_sha256'),('engineering_audit','engineering_audit_sha256'),('portable_manifest','portable_manifest_sha256'),('parent_terminal_audit','parent_terminal_audit_sha256')]:assert sha(R/c[key])==c[hashkey]
 assert json.loads((R/c['engineering_audit']).read_text())['status']=='FULL40_RESET_MIXTURE_TERMINAL_CPU_AUDIT_PASS'
 signal.signal(signal.SIGTERM,halt);signal.signal(signal.SIGINT,halt);torch.set_num_threads(1);start=time.monotonic();deadline=start+c['internal_limit_seconds']
 out=R/'runs/a1_full_20261028'/c['run'];out.mkdir(exist_ok=False);commits=out/'commits';commits.mkdir()
 mf=json.loads((R/c['manifest']).read_text());groups=balanced_task_groups(mf);task_ids=[r['task_id'] for r in mf['tasks']]
 parent=torch.load(R/c['parent_checkpoint'],map_location='cpu',weights_only=False)
 validate_parent(parent,c)
 policy=CollectorPolicy(280043).cuda();policy.load_state_dict(P.upgrade_legacy_state_dict(parent['policy']));initial_digest=digest(policy.state_dict());current_digest=initial_digest
 opt=torch.optim.Adam(policy.parameters(),lr=c['learning_rate'],betas=(.9,.95));opt.load_state_dict(P.upgrade_legacy_optimizer_state(parent['optimizer'],[n for n,_ in policy.named_parameters()]))
 for pg in opt.param_groups:pg['lr']=c['learning_rate']
 assert torch.equal(policy.logstd.detach().cpu(),parent['policy']['logstd'])
 gen=torch.Generator(device='cuda');gen.set_state(parent['ppo_generator']);torch.manual_seed(c['action_seed']);torch.cuda.manual_seed(c['action_seed']);root=np.random.default_rng(c['reset_seed'])
 assert {int(v['step']) for v in opt.state.values()}=={c['parent_adam_steps']}
 updates=0;physical_training=0;physical_evaluation=0;eval_reset_checks=0;pool=None;block=0;bands={};task_controls={t:0 for t in task_ids}
 def check():
  if STOP or time.monotonic()>=deadline:raise InterruptedError('Registered whole-process bound; preserve last committed checkpoint')
 def checkpoint(path):
  torch.cuda.synchronize()
  cp=dict(policy={k:v.detach().cpu() for k,v in policy.state_dict().items()},optimizer=opt.state_dict(),ppo_generator=gen.get_state(),
          controls=parent['controls']+2048*updates,iteration=parent['iteration']+updates,new_controls=2048*updates,new_updates=updates,
          configuration=c,manifest_sha256=c['manifest_sha256'],parent_checkpoint_sha256=c['parent_sha256'],policy_sha256=current_digest,
          formal=not c['smoke'],smoke=c['smoke'],quality_passports_allowed=c['quality_passports_allowed'],bands=bands,policy_interface=c['policy_interface'],time_mode=c['time_mode'],training_parent_eligible=True)
  save(path,cp);return cp
 def release_pool(reason):
  nonlocal pool,block
  if pool is None:return
  torch.cuda.synchronize()
  pending=[dict(lane=i,task=e.task.meta['task_id'],episode_id=pool.ep_ids[i],seed=e.context_record['seed'],controls=pool.ep_controls[i],physical_terminal=False,GAE_bootstrap_preserved=True) for i,e in enumerate(pool.envs) if pool.ep_controls[i]>0]
  write(out/f'pool_block{block:04d}.json',dict(block=block,reason=reason,updates=updates,task_ids=pool.task.task_ids,controls=pool.real_controls,
       physical_controls=sum(e.physical_controls for e in pool.envs),runner_audit=pool.audit,lane_rng=pool.rng_state(),unfinished_training_continuations=pending))
  write(out/f'resets_block{block:04d}.json',pool.reset_records)
  for e in pool.envs:e.contacts.e=None
  pool=None;trim();block+=1
 def evaluate_all(label):
  nonlocal physical_evaluation,eval_reset_checks
  release_pool('original_full40_development');rows=[];policy.eval()
  class Guard:
   def __init__(self,e):self.e=e
   def __getattr__(self,k):return getattr(self.e,k)
   def reset(self,*args,**kwargs):
    nonlocal eval_reset_checks
    check();v=self.e.reset(*args,**kwargs);e=self.e;w=e._world(e.qpos[:,:e.task.nu])
    assert int(e.phase)==0 and torch.equal(e.ctrl,e.qpos[:,:e.task.nu]) and torch.equal(e.history,w[:,:,None].expand(-1,-1,3,-1)) and torch.equal(e.servo,w[:,:,:6])
    eval_reset_checks+=1;return v
   def step(self,action):check();return self.e.step(action)
  for row in mf['tasks']:
   check();e=A1Env(R/row['task_path'],capture=True,determinism='constraint')
   result=evaluate(Guard(e),policy,c['development_seeds']);rows.extend([dict(task=row['task_id'],task_length=e.task.length,**x) for x in result])
   physical_evaluation+=e.physical_controls;e.contacts.e=None;del e;trim()
   write(out/f'evaluation_{label}.progress.json',dict(conditions=rows,complete=False,updates=updates))
  d=dict(summarize_development(rows,task_ids,c['development_seeds']),policy_sha256=current_digest,updates=updates,controls=parent['controls']+2048*updates)
  write(out/f'evaluation_{label}.json',d);policy.train();return d
 def development():
  assert updates in c['development_milestones'];replays=[];evidence=[]
  for repeat in range(c['development_replays']):
   label=f'{updates:07d}_repeat{repeat}';replays.append(evaluate_all(label));p=out/f'evaluation_{label}.json';evidence.append(dict(file=str(p.relative_to(R)),sha256=sha(p)))
  if c['quality_passports_allowed']:
   calibration=qualify_replicated_development(replays,task_ids,c['development_seeds'])
   calibration['unique_task_seed_combinations']=calibration.pop('n_independent_development_conditions')
   for quality in calibration['eligible_qualities']:
    if quality in bands:continue
    bands[quality]=dict(updates=updates,controls=parent['controls']+2048*updates,regular_success_rate=calibration['regular_success_rate'],strict_success_rate=calibration['strict_success_rate'],regular_replay_rates=calibration['regular_replay_rates'],strict_replay_rates=calibration['strict_replay_rates'],evaluation_evidence=evidence)
    path=out/f'quality_{quality}.pt';cp=checkpoint(path)
    passport=dict(schema_version=3,status='DEVELOPMENT_BAND_REACHED',quality=quality,checkpoint=str(path.relative_to(R)),checkpoint_sha256=sha(path),
                  probe40_frozen=True,task_ids=task_ids,manifest_sha256=c['manifest_sha256'],formal=True,reset_mode='uniform_reference',
                  collection_protocol=FROZEN_COLLECTION_PROTOCOL,training_reset_mode=c['reset_mode'],training_reset_protocol=protocol,
                  replicated_qualification=True,qualification_rule=calibration['qualification_rule'],unique_task_seed_combinations=160,physical_replays_each=2,**bands[quality])
    assert formal_collection_reset_mode(cp,passport)=='uniform_reference';write(out/f'quality_{quality}_passport.json',passport)
   write(out/f'calibration_{updates:07d}.json',dict(calibration,bands=bands,evaluation_evidence=evidence))
  else:
   calibration=qualify_replicated_development(replays,task_ids,c['development_seeds'])
   calibration['unique_task_seed_combinations']=calibration.pop('n_independent_development_conditions')
   write(out/f'calibration_{updates:07d}.json',dict(calibration,quality_passports_allowed=False,candidate_qualities_only=True,policy_interface=c['policy_interface'],time_mode=c['time_mode'],evaluation_evidence=evidence))
  checkpoint(out/f'checkpoint_development_{updates:07d}.pt')
 try:
  checkpoint(out/'checkpoint_initial.pt');write(out/'configuration.json',c)
  write(out/'initial.json',dict(time_mode=c['time_mode'],learning_rate=c['learning_rate'],goal_dim=P.GOAL_DIM,value_dim=P.VALUE_DIM,ppo_generator='inherited unchanged from phase21B; identical between arms',continuation_candidate=c['continuation_candidate'],initial_noise_sigma=c['initial_noise_sigma'],parent_policy_sha256=c['parent_policy_sha256'],policy_sha256=initial_digest,parent_sha256=c['parent_sha256'],Adam_steps=c['parent_adam_steps'],action_seed=c['action_seed'],reset_seed=c['reset_seed']))
  if 0 in c['development_milestones']:development()
  for iteration in range(c['updates']):
   check();assert updates==iteration
   if iteration%6==0:
    assert pool is None;group=groups[group_index(iteration)]
    pool=ReferenceMixturePool([R/r['task_path'] for r in group],policy,root.bit_generator.state,
         phase0_probability=c['phase0_probability'],original_memory_at_phase0=c['original_memory_at_phase0'],
         mixture_seed=c['mixture_seed'],excluded_seeds=c['development_seeds'],validate=True)
    root.bit_generator.state=pool.root_rng_after_derivation
   first=len(pool.episodes);t=time.monotonic();data=pool.rollout(2048,lambda:STOP or time.monotonic()>=deadline)
   if data is None or len(data['reward'])!=2048:
    if data is not None:save(out/f'uncommitted_batch_{iteration:07d}.pt',{k:v.cpu() for k,v in data.items()});physical_training+=len(data['reward'])
    raise InterruptedError('Partial rollout; no PPO update committed')
   physical_training+=2048;assert all(torch.isfinite(v).all() for v in data.values())
   assert data['goal'].shape==(2048,1001) and data['value_input'].shape==(2048,1666)
   lengths=pool.task.length[:,0][None,:].expand(256,8).flatten()
   expected=P.time_scalar(lengths,data['phase'],data['goal'].dtype)
   assert torch.equal(data['goal'][:,-1],expected) and torch.equal(data['value_input'][:,1337],expected)
   with torch.no_grad():
    dist=policy.distribution(data['obs'],data['goal']);active=data['mask'].repeat_interleave(26,-1)
    logprob=(dist.log_prob(data['action'])*active).sum(-1);lp_error=float((logprob-data['old_logprob']).abs().max());assert lp_error<=5e-4
    diagnostics=dict(active_action_clip_fraction=float(((data['action'].abs()>1)*active).sum()/active.sum()),active_mean_abs_ge099_fraction=float(((dist.mean.abs()>=.99)*active).sum()/active.sum()))
   assert digest(policy.state_dict())==current_digest
   if iteration in [0,c['updates']-1]:
    save(out/f'behavior_batch_{iteration:07d}.pt',dict(policy_before={k:v.detach().cpu() for k,v in policy.state_dict().items()},data={k:v.cpu() for k,v in data.items()},
         time_major={k:v.cpu() for k,v in pool.last_time_major.items()},bootstrap=pool.last_bootstrap.cpu(),task_ids=[r['task_id'] for r in group],iteration=iteration,policy_sha256=current_digest))
   with (out/'training_episodes.jsonl').open('a') as f:
    for ep in pool.episodes[first:]:f.write(json.dumps(dict(iteration=iteration,block=block,**ep))+'\n')
   behavior_digest=current_digest;rollout_seconds=time.monotonic()-t;check();t=time.monotonic()
   metrics=ppo_update(policy,opt,data,gen,c['learning_rate'])
   if c['time_mode']=='masked':
    assert int(torch.count_nonzero(policy.encoder[0].weight[:,1000]))==0 and int(torch.count_nonzero(policy.critic[0].weight[:,1337]))==0
   assert all(math.isfinite(v) for v in metrics.values()) and all(torch.isfinite(v).all() for v in policy.state_dict().values())
   updates=iteration+1;assert {int(v['step']) for v in opt.state.values()}=={c['parent_adam_steps']+20*updates};current_digest=digest(policy.state_dict())
   for row in group:task_controls[row['task_id']]+=256
   checkpoint(out/'checkpoint_next.pt');checkpoint_sha=sha(out/'checkpoint_next.pt')
   if (out/'checkpoint_latest.pt').exists():(out/'checkpoint_latest.pt').replace(out/'checkpoint_previous.pt')
   (out/'checkpoint_next.pt').replace(out/'checkpoint_latest.pt')
   write(commits/f'committed_{updates:07d}.json',dict(new_updates=updates,controls=parent['controls']+2048*updates,checkpoint_sha256=checkpoint_sha,policy_sha256=current_digest))
   record=dict(time_mode=c['time_mode'],learning_rate=c['learning_rate'],time_min=float(expected.min()),time_max=float(expected.max()),actor_time_column_max=float(policy.encoder[0].weight[:,1000].detach().abs().max()),critic_time_column_max=float(policy.critic[0].weight[:,1337].detach().abs().max()),updates=updates,new_controls=updates*2048,physical_training_controls=physical_training,controls=parent['controls']+2048*updates,
               group=group_index(iteration),task_ids=[r['task_id'] for r in group],task_controls=task_controls.copy(),behavior_policy_sha256=behavior_digest,
               policy_sha256=current_digest,behavior_logprob_max_error=lp_error,Adam_steps=c['parent_adam_steps']+20*updates,
               rollout_seconds=rollout_seconds,PPO_and_checkpoint_seconds=time.monotonic()-t,seconds=time.monotonic()-start,mean_reward=float(data['reward'].mean()),**diagnostics,**metrics)
   with (out/'learning_curve.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
   write(out/'progress.json',record)
   save(out/'latest_rng.pt',dict(updates=updates,root_rng=root.bit_generator.state,lane_rng=pool.rng_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()))
   if updates%30==0:
    assert set(task_controls.values())=={updates*2048//40}
    checkpoint(out/f'checkpoint_cycle_{updates:07d}.pt')
   data=None;dist=None;logprob=None;active=None
   if updates%6==0:release_pool('six_update_task_group_switch')
   print('COMMITTED',updates,updates*2048,flush=True)
   if updates in c['development_milestones']:development()
  assert updates==c['updates'] and updates%30==0 and physical_training==updates*2048
  assert set(task_controls.values())=={updates*2048//40};release_pool('complete');checkpoint(out/'checkpoint_final.pt')
  write(out/'summary.json',dict(status='FIXED_UPDATES_COMPLETE',updates=updates,new_controls=updates*2048,task_controls=task_controls,physical_evaluation_controls=physical_evaluation,
       original_evaluation_reset_checks=eval_reset_checks,initial_policy_sha256=initial_digest,final_policy_sha256=current_digest,final_checkpoint_sha256=sha(out/'checkpoint_final.pt'),
       final_Adam_steps=c['parent_adam_steps']+20*updates,bands=bands,formal=not c['smoke'],smoke=c['smoke'],quality_passports_created=bool(bands),full_A1_complete=False))
 except BaseException:
  write(out/'fatal.json',dict(traceback=traceback.format_exc(),updates=updates,physical_training_controls=physical_training))
  if pool is not None:
   write(out/'failure_reset_records.json',pool.reset_records)
   write(out/'failure_pool_episodes.json',pool.episodes)
  for name in ['checkpoint_latest.pt','checkpoint_previous.pt','checkpoint_initial.pt']:
   path=out/name
   if not path.exists():continue
   cp=torch.load(path,map_location='cpu',weights_only=False);marker=commits/f"committed_{cp['new_updates']:07d}.json"
   if cp['new_updates']==0 or (marker.exists() and checkpoint_commit_matches(cp,json.loads(marker.read_text()),sha(path))):
    shutil.copyfile(path,out/'checkpoint_failed_last_committed.pt');write(out/'failure_commit.json',dict(source=name,new_updates=cp['new_updates'],sha256=sha(path)));break
  raise
if __name__=='__main__':main()
