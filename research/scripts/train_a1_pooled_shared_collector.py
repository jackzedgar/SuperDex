"""Bounded full40 shared PPO continuation with replicated original development calibration."""
import argparse,datetime,gc,getpass,hashlib,json,os,shutil,signal,socket,time,traceback
from pathlib import Path
import numpy as np,torch,warp as wp
from a1_policy import CollectorPolicy
from a1_env import A1Env
from a1_policy_task_batch import balanced_task_groups
from a1_multitask_original_pool import MultiTaskOriginalPool
from a1_three_worker_schedule import rollout_controls,group_index,at_block_start
from a1_pooled_shared_protocol import validate_packet_metadata,summarize_development,checkpoint_commit_matches
from train_a1_collector import ppo_update,evaluate
from a1_development_monitor import regression_check
from a1_replicated_collector_qualification import qualify_replicated_development,ExcludingDevelopmentSeedRNG,QUALITY_BANDS
R=Path(__file__).resolve().parents[1];STOP=False
def halt(*_):
 global STOP;STOP=True
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for x in iter(lambda:f.read(8*1024*1024),b''):h.update(x)
 return h.hexdigest()
def write(p,x):
 q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(x,indent=2)+'\n');q.replace(p)
def save(p,x):
 q=p.with_suffix(p.suffix+'.tmp');torch.save(x,q);q.replace(p)
def load(p):return torch.load(p,map_location='cpu',weights_only=False)
def policy_digest(policy):
 h=hashlib.sha256()
 for k,v in sorted(policy.state_dict().items()):
  a=v.detach().cpu().contiguous().numpy();h.update(k.encode());h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes())
 return h.hexdigest()
def memory():
 torch.cuda.synchronize();return dict(current_torch_allocated=torch.cuda.memory_allocated(),current_torch_reserved=torch.cuda.memory_reserved(),peak_torch_allocated=torch.cuda.max_memory_allocated())
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);ap.add_argument('--rank',type=int,required=True);a=ap.parse_args();c=json.loads(a.config.read_text());rank=a.rank
 assert (socket.gethostname(),getpass.getuser())==('Lambda','youran') and rank in range(3)
 assert c['smoke'] is False and c['updates']==600 and c['workers']==3 and c['global_batch']==2048 and c['quality_passports_allowed']
 assert c['development_milestones']==[0,120,240,360,480,600] and c['development_replays']==2
 assert c['quality_bands']=={k:list(v) for k,v in QUALITY_BANDS.items()}
 assert c['reset_mode']=='uniform_reference' and c['training_reset_memory_mode']=='velocity_consistent'
 assert json.loads((R/c['preflight_audit']).read_text())['status']=='FULL40_SHARED_PREFLIGHT_CPU_AUDIT_PASS'
 assert sha(R/c['preflight_audit'])==c['preflight_audit_sha256']
 for p,h in c['source_hashes'].items():assert sha(R/p)==h,p
 assert sha(R/c['parent_checkpoint'])==c['parent_sha256'] and sha(R/c['manifest'])==c['manifest_sha256']
 signal.signal(signal.SIGTERM,halt);signal.signal(signal.SIGINT,halt);torch.set_num_threads(1);start=time.monotonic();deadline=start+c['internal_limit_seconds']
 out=R/'runs/a1_full_20261028'/c['run'];out.mkdir(exist_ok=True);ipc=out/'ipc';ipc.mkdir(exist_ok=True);manifest=json.loads((R/c['manifest']).read_text());groups=balanced_task_groups(manifest)
 parent=load(R/c['parent_checkpoint']);assert parent['controls']==c['parent_controls'] and parent['iteration']==c['parent_iteration'] and parent['configuration']['reset_mode']=='uniform_reference'
 assert not parent.get('smoke',False) and parent['formal']
 policy=CollectorPolicy(280043).cuda();policy.load_state_dict(parent['policy']);initial_digest=policy_digest(policy);current_digest=initial_digest
 torch.manual_seed(c['action_seed']+rank);torch.cuda.manual_seed(c['action_seed']+rank);root=np.random.default_rng(c['reset_seed']+10000*rank)
 opt=torch.optim.Adam(policy.parameters(),lr=3e-5,betas=(.9,.95)) if rank==0 else None;gen=None
 if rank==0:opt.load_state_dict(parent['optimizer']);gen=torch.Generator(device='cuda');gen.set_state(parent['ppo_generator'])
 updates=0;controls=parent['controls'];pool=None;bands={};regressions=[];success_regressions=[];development_stop=False;quality_complete=False;last_development=-1;task_controls={r['task_id']:0 for r in manifest['tasks']};physical_training=0;physical_evaluation=0;block=0;eval_checks=0;group_records=[]
 class TrainingPool(MultiTaskOriginalPool):
  def reset_lane(self,i):
   if not isinstance(self.rngs[i],ExcludingDevelopmentSeedRNG):self.rngs[i]=ExcludingDevelopmentSeedRNG(self.rngs[i],c['development_seeds'])
   super().reset_lane(i)
   assert self.envs[i].context_record['seed'] not in c['development_seeds']
 def check():
  if STOP or time.monotonic()>=deadline:raise InterruptedError('Bounded training stopped; preserve committed and pending evidence')
  failures=list(out.glob('fatal_rank*.json'))
  if failures:raise InterruptedError('Peer failure: '+','.join(p.name for p in failures))
 def wait(p):
  while not p.exists():check();time.sleep(.1)
  check();return p
 def checkpoint(path):
  assert rank==0;torch.cuda.synchronize()
  save(path,dict(policy={k:v.detach().cpu() for k,v in policy.state_dict().items()},optimizer=opt.state_dict(),ppo_generator=gen.get_state(),controls=controls,iteration=parent['iteration']+updates,new_controls=2048*updates,new_updates=updates,configuration=c,manifest_sha256=c['manifest_sha256'],parent_checkpoint_sha256=c['parent_sha256'],policy_sha256=current_digest,formal=True,smoke=False,quality_passports_allowed=True,bands=bands))
 def release_pool(reason):
  nonlocal pool,block
  if pool is None:return
  torch.cuda.synchronize();pending=[dict(lane=i,task=e.task.meta['task_id'],episode_id=pool.ep_ids[i],seed=e.context_record['seed'],controls=pool.ep_controls[i],reason='task_group_switch_or_end',physical_terminal=False,GAE_bootstrap_preserved=True) for i,e in enumerate(pool.envs) if pool.ep_controls[i]>0]
  record=dict(rank=rank,block=block,reason=reason,updates=updates,task_ids=pool.task.task_ids,controls=pool.real_controls,physical_controls=sum(e.physical_controls for e in pool.envs),unfinished_training_continuations=pending,runner_audit=pool.audit,lane_rng=pool.rng_state(),development_seed_rejections=[r.rejections for r in pool.rngs])
  write(out/f'pool_rank{rank}_block{block:04d}.json',record);write(out/f'resets_rank{rank}_block{block:04d}.json',pool.reset_records)
  for e in pool.envs:e.contacts.e=None
  pool=None;torch.cuda.set_stream(torch.cuda.default_stream());wp.set_stream(wp.stream_from_torch(torch.cuda.default_stream()));gc.collect();torch.cuda.empty_cache()
  group_records.append(dict(block=block,reason=reason,**memory()));block+=1
 def evaluate_all(label):
  nonlocal physical_evaluation,eval_checks
  release_pool('full_original_development');rows=[];policy.eval()
  class Guard:
   def __init__(self,e):self.e=e
   def __getattr__(self,k):return getattr(self.e,k)
   def reset(self,*args,**kw):
    nonlocal eval_checks
    check();value=self.e.reset(*args,**kw);e=self.e;w=e._world(e.qpos[:,:e.task.nu]);assert int(e.phase)==0 and torch.equal(e.ctrl,e.qpos[:,:e.task.nu]) and torch.equal(e.history,w[:,:,None].expand(-1,-1,3,-1)) and torch.equal(e.servo,w[:,:,:6]);eval_checks+=1;return value
   def step(self,action):check();return self.e.step(action)
  for i,row in enumerate(manifest['tasks']):
   if i%3!=rank:continue
   check();e=A1Env(R/row['task_path'],capture=True,determinism='constraint');result=evaluate(Guard(e),policy,c['development_seeds']);rows.extend([dict(task=row['task_id'],task_length=e.task.length,**x) for x in result]);physical_evaluation+=e.physical_controls;e.contacts.e=None;del e
   torch.cuda.set_stream(torch.cuda.default_stream());wp.set_stream(wp.stream_from_torch(torch.cuda.default_stream()));gc.collect();torch.cuda.empty_cache()
   write(out/f'evaluation_{label}_rank{rank}.progress.json',dict(conditions=rows,complete=False,updates=updates))
  write(out/f'evaluation_{label}_rank{rank}.json',dict(conditions=rows,policy_sha256=policy_digest(policy),updates=updates,rank=rank))
  marker=ipc/f'evaluation_{label}_complete.json'
  if rank==0:
   allrows=[]
   for k in range(3):
    value=json.loads(wait(out/f'evaluation_{label}_rank{k}.json').read_text());assert value['updates']==updates and value['policy_sha256']==current_digest;allrows.extend(value['conditions'])
   summary=summarize_development(allrows,[r['task_id'] for r in manifest['tasks']],c['development_seeds']);summary.update(updates=updates,controls=controls,policy_sha256=current_digest,quality_passports_created=False)
   write(out/f'evaluation_{label}.json',summary);write(marker,dict(complete=True,n=160,policy_sha256=current_digest))
  else:wait(marker)
  policy.train()
 def development_milestone():
  nonlocal bands,development_stop,quality_complete,last_development
  assert updates in c['development_milestones']
  labels=[f'{updates:07d}_repeat{k}' for k in range(2)]
  for label in labels:evaluate_all(label)
  marker=ipc/f'calibration_{updates:07d}.json'
  if rank==0:
   replays=[json.loads((out/f'evaluation_{label}.json').read_text()) for label in labels]
   calibration=qualify_replicated_development(replays,[r['task_id'] for r in manifest['tasks']],c['development_seeds'])
   if updates>0:
    comparisons=[regression_check(replays[k],json.loads((out/f'evaluation_0000000_repeat{k}.json').read_text())) for k in range(2)]
    regressions.append(all(x['joint_degradation'] for x in comparisons));success_regressions.append(all(x['tests']['regular_loses_at_least4'] for x in comparisons));development_stop=(len(regressions)>=3 and all(regressions[-3:])) or (len(success_regressions)>=2 and all(success_regressions[-2:]));calibration['regression_comparisons']=comparisons;calibration['success_regression_history']=success_regressions
   evidence=[dict(file=str((out/f'evaluation_{label}.json').relative_to(R)),sha256=sha(out/f'evaluation_{label}.json')) for label in labels]
   for name in calibration['eligible_qualities']:
    if name in bands:continue
    bands[name]=dict(controls=controls,updates=updates,regular_success_rate=calibration['regular_success_rate'],strict_success_rate=calibration['strict_success_rate'],regular_replay_rates=calibration['regular_replay_rates'],strict_replay_rates=calibration['strict_replay_rates'],evaluation_evidence=evidence)
    path=out/f'quality_{name}.pt';checkpoint(path)
    write(out/f'quality_{name}_passport.json',dict(status='DEVELOPMENT_BAND_REACHED',quality=name,checkpoint=str(path.relative_to(R)),checkpoint_sha256=sha(path),probe40_frozen=True,task_ids=[r['task_id'] for r in manifest['tasks']],manifest_sha256=c['manifest_sha256'],formal=True,reset_mode='uniform_reference',task_sampling=c['task_sampling'],replicated_qualification=True,qualification_rule=calibration['qualification_rule'],n_independent_development_conditions=160,physical_replays_each=2,**bands[name]))
   checkpoint(out/f'checkpoint_development_{updates:07d}.pt')
   quality_complete=set(bands)=={'20','50','80'}
   write(out/f'calibration_{updates:07d}.json',dict(calibration,bands=bands,development_stop=development_stop,quality_complete=quality_complete,evaluation_evidence=evidence))
   write(marker,dict(bands=bands,development_stop=development_stop,quality_complete=quality_complete,updates=updates))
  else:wait(marker)
  decision=json.loads(marker.read_text());assert decision['updates']==updates;bands=decision['bands'];development_stop=decision['development_stop'];quality_complete=decision['quality_complete'];last_development=updates
 try:
  write(out/f'initial_rank{rank}.json',dict(policy_sha256=current_digest,parent_sha256=c['parent_sha256'],parent_controls=controls,seed=c['action_seed']+rank,rank=rank))
  if rank==0:
   for k in range(3):assert json.loads(wait(out/f'initial_rank{k}.json').read_text())['policy_sha256']==current_digest
   checkpoint(out/'checkpoint_initial.pt');write(out/'run_configuration.json',c)
  development_milestone()
  for iteration in range(c['updates']):
   check();assert updates==iteration
   if at_block_start(iteration):
    assert pool is None
    group=groups[group_index(iteration,rank)];pool=TrainingPool([R/r['task_path'] for r in group],policy,root.bit_generator.state,validate=True);root.bit_generator.state=pool.root_rng_after_derivation
   first=len(pool.episodes);n=rollout_controls(iteration,rank);t=time.monotonic();data=pool.rollout(n,lambda:STOP or time.monotonic()>=deadline)
   if data is None or len(data['reward'])!=n:
    if data is not None:save(out/f'uncommitted_rank{rank}_iteration{iteration}.pt',{k:v.cpu() for k,v in data.items()})
    raise InterruptedError('Incomplete rollout; never send a partial global PPO batch')
   assert all(torch.isfinite(v).all() for v in data.values())
   with torch.no_grad():
    dist=policy.distribution(data['obs'],data['goal']);lp=(dist.log_prob(data['action'])*data['mask'].repeat_interleave(26,-1)).sum(-1);lp_error=float(abs(lp-data['old_logprob']).max());assert lp_error<=5e-4
   assert policy_digest(policy)==current_digest
   for row in group:task_controls[row['task_id']]+=n//8
   physical_training+=n;active=data['mask'].repeat_interleave(26,-1).bool();diagnostics=dict(active_action_clip_fraction=float(((data['action'].abs()>1)&active).sum()/active.sum()),active_mean_outside_fraction=float(((dist.mean.abs()>1)&active).sum()/active.sum()),active_mean_beyond_three_sigma_fraction=float(((dist.mean.abs()>1+3*dist.stddev)&active).sum()/active.sum()));meta=dict(diagnostics,iteration=iteration,rank=rank,controls=n,group=group_index(iteration,rank),task_ids=[x['task_id'] for x in group],policy_sha256=current_digest,behavior_logprob_max_error=lp_error,rollout_seconds=time.monotonic()-t)
   packet=dict(meta,data={k:v.cpu() for k,v in data.items()});save(ipc/f'rollout_{iteration:07d}_rank{rank}.pt',packet)
   save(out/f'latest_rng_rank{rank}.pt',dict(iteration=iteration,root_rng=root.bit_generator.state,lane_rng=pool.rng_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()))
   with (out/f'training_episodes_rank{rank}.jsonl').open('a') as f:
    for ep in pool.episodes[first:]:f.write(json.dumps(dict(iteration=iteration,**ep))+'\n')
   update=iteration+1;marker=ipc/f'committed_{update:07d}.json'
   if rank==0:
    packets=[load(wait(ipc/f'rollout_{iteration:07d}_rank{k}.pt')) for k in range(3)]
    for k,p in enumerate(packets):validate_packet_metadata(p,iteration,k,current_digest,groups);assert len(p['data']['reward'])==p['controls']
    joined={k:torch.cat([p['data'][k] for p in packets]).cuda() for k in data};assert len(joined['reward'])==2048
    metrics=ppo_update(policy,opt,joined,gen,3e-5);assert all(torch.isfinite(v).all() for v in policy.state_dict().values());updates=update;controls=parent['controls']+updates*2048;current_digest=policy_digest(policy)
    save(ipc/f'policy_{update:07d}.pt',dict(policy={k:v.detach().cpu() for k,v in policy.state_dict().items()},policy_sha256=current_digest,updates=updates,controls=controls))
    checkpoint(out/'checkpoint_next.pt');digest=sha(out/'checkpoint_next.pt')
    if (out/'checkpoint_latest.pt').exists():(out/'checkpoint_latest.pt').replace(out/'checkpoint_previous.pt')
    (out/'checkpoint_next.pt').replace(out/'checkpoint_latest.pt');write(marker,dict(new_updates=updates,controls=controls,policy_sha256=current_digest,checkpoint_sha256=digest))
    record=dict(updates=updates,new_controls=2048*updates,controls=controls,seconds=time.monotonic()-start,mean_reward=float(joined['reward'].mean()),worker_metadata=[{k:v for k,v in p.items() if k!='data'} for p in packets],policy_sha256=current_digest,**metrics)
    with (out/'learning_curve.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
    write(out/'progress.json',record);print('COMMITTED',updates,controls,flush=True)
    for k in range(3):(ipc/f'rollout_{iteration:07d}_rank{k}.pt').unlink()
    if update>1:(ipc/f'policy_{update-1:07d}.pt').unlink()
    joined=None;packets=None
   else:
    committed=json.loads(wait(marker).read_text());packet=load(ipc/f'policy_{update:07d}.pt');assert packet['updates']==update and packet['policy_sha256']==committed['policy_sha256'];policy.load_state_dict(packet['policy']);current_digest=policy_digest(policy);assert current_digest==packet['policy_sha256'];updates=update;controls=packet['controls']
   data=None;packet=None
   if updates%6==0:release_pool('six_update_task_group_switch')
   if updates in c['development_milestones']:
    development_milestone()
    if quality_complete or development_stop:break
  assert last_development==updates and updates>0 and updates%30==0
  assert all(value==updates*2048//120 for value in task_controls.values())
  final=dict(rank=rank,updates=updates,new_controls=physical_training,physical_evaluation_controls=physical_evaluation,original_evaluation_reset_checks=eval_checks,task_controls=task_controls,policy_sha256=current_digest,group_memory=group_records,seconds=time.monotonic()-start)
  write(out/f'final_rank{rank}.json',final)
  if rank==0:
   finals=[json.loads(wait(out/f'final_rank{k}.json').read_text()) for k in range(3)];assert all(x['updates']==updates and x['policy_sha256']==current_digest for x in finals)
   assert sum(x['new_controls'] for x in finals)==updates*2048 and all(sum(x['task_controls'][t] for x in finals)==updates*2048//40 for t in task_controls)
   checkpoint(out/'checkpoint_final.pt');write(out/'summary.json',dict(status='quality_complete' if quality_complete else 'development_regression_stop' if development_stop else 'steps_complete',updates=updates,new_controls=updates*2048,controls=controls,final_policy_sha256=current_digest,final_checkpoint_sha256=sha(out/'checkpoint_final.pt'),initial_policy_sha256=initial_digest,worker_final=finals,full_A1_complete=False,formal=True,smoke=False,bands=bands,quality_passports_created=bool(bands),regression_history=regressions,success_regression_history=success_regressions));write(ipc/'all_done.json',dict(status='PASS'))
  else:wait(ipc/'all_done.json')
 except BaseException as error:
  write(out/f'fatal_rank{rank}.json',dict(error=repr(error),traceback=traceback.format_exc(),updates=updates,controls=controls,physical_training_controls=physical_training))
  if rank==0:
   for name in ['checkpoint_latest.pt','checkpoint_previous.pt','checkpoint_initial.pt']:
    path=out/name
    if not path.exists():continue
    cp=load(path);m=ipc/f"committed_{cp['new_updates']:07d}.json"
    if cp['new_updates']==0 or (m.exists() and checkpoint_commit_matches(cp,json.loads(m.read_text()),sha(path))):
     shutil.copyfile(path,out/'checkpoint_failed_last_committed.pt');write(out/'failure_commit.json',dict(source=name,sha256=sha(path),new_updates=cp['new_updates'],controls=cp['controls'],pending_IPC_preserved=True));break
  raise
if __name__=='__main__':main()
