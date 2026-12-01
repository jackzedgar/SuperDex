"""Bounded full40 native goal-time migration and PPO integration; no qualification."""
import argparse,gc,getpass,hashlib,json,math,signal,socket,time,traceback
from pathlib import Path
import numpy as np
import torch
import warp as wp
import a1_policy as P
from a1_policy_task_batch import balanced_task_groups
from a1_reference_mixture_pool import ReferenceMixturePool
from train_a1_collector import ppo_update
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
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);a=ap.parse_args();c=json.loads(a.config.read_text())
 assert (socket.gethostname(),getpass.getuser())==(c['hostname'],c['account'])
 assert c['updates']==5 and c['controls_per_group']==2048 and c['quality_passports_allowed'] is False
 for path,h in c['source_hashes'].items():assert sha(R/path)==h,path
 for key in ['parent_checkpoint','manifest','portable_manifest']:
  hkey={'parent_checkpoint':'parent_sha256','manifest':'manifest_sha256','portable_manifest':'portable_manifest_sha256'}[key];assert sha(R/c[key])==c[hkey]
 torch.set_num_threads(1);signal.signal(signal.SIGTERM,halt);signal.signal(signal.SIGINT,halt)
 start=time.monotonic();deadline=start+c['internal_limit_seconds'];out=R/'runs/a1_full_20261028'/c['run'];out.mkdir(exist_ok=False)
 parent=torch.load(R/c['parent_checkpoint'],map_location='cpu',weights_only=False)
 assert parent['controls']==3202219 and parent['iteration']==1564
 legacy=P.legacy.CollectorPolicy(280043);legacy.load_state_dict(parent['policy']);names=[k for k,_ in legacy.named_parameters()]
 upgraded=P.upgrade_legacy_state_dict(parent['policy']);opt_state=P.upgrade_legacy_optimizer_state(parent['optimizer'],names)
 assert {int(v['step']) for v in opt_state['state'].values()}=={31280}
 frozen=P.CollectorPolicy(280043);frozen.load_state_dict(upgraded);frozen.cuda().eval();legacy.cuda().eval()
 policy=P.CollectorPolicy(280043);policy.load_state_dict(upgraded);policy.cuda().train()
 opt=torch.optim.Adam(policy.parameters(),lr=c['learning_rate'],betas=(.9,.95));opt.load_state_dict(opt_state)
 gen=torch.Generator(device='cuda');gen.set_state(parent['ppo_generator'])
 torch.manual_seed(c['action_seed']);torch.cuda.manual_seed(c['action_seed']);root=np.random.default_rng(c['reset_seed'])
 initial_digest=digest(policy.state_dict());groups=balanced_task_groups(json.loads((R/c['manifest']).read_text()));records=[];pool=None;updates=0
 def check():
  if STOP or time.monotonic()>=deadline:raise InterruptedError('Bounded engineering preflight')
 def checkpoint(path):
  torch.cuda.synchronize();save(path,dict(policy={k:v.detach().cpu() for k,v in policy.state_dict().items()},optimizer=opt.state_dict(),ppo_generator=gen.get_state(),
   new_updates=updates,new_controls=updates*2048,controls=parent['controls']+updates*2048,iteration=parent['iteration']+updates,parent_checkpoint_sha256=c['parent_sha256'],
   configuration=c,policy_sha256=digest(policy.state_dict()),formal=False,smoke=True,engineering_only=True,quality_passports_allowed=False,training_parent_eligible=False))
 try:
  checkpoint(out/'checkpoint_initial.pt');write(out/'configuration.json',c)
  for group_index,group in enumerate(groups):
   check();t=time.monotonic();pool=ReferenceMixturePool([R/r['task_path'] for r in group],policy,root.bit_generator.state,
    phase0_probability=.5,original_memory_at_phase0=False,mixture_seed=c['mixture_seed'],excluded_seeds=c['development_seeds'],validate=True)
   root.bit_generator.state=pool.root_rng_after_derivation
   # Capture outputs are not initialized until the graph has actually replayed.
   pool.graph.replay();torch.cuda.synchronize()
   with torch.no_grad():
    old_obs,old_goal=P.legacy.policy_inputs(pool.task,pool.state_history,pool.action_history,pool.phase)
    write(out/f'input_compatibility_group{group_index}.json',dict(replayed=True,obs_max_abs_error=float((pool.obs-old_obs).abs().max()),goal_prefix_max_abs_error=float((pool.goal[:,:1000]-old_goal).abs().max()),finite=bool(torch.isfinite(pool.obs).all() and torch.isfinite(pool.goal).all())))
    assert torch.equal(pool.obs,old_obs) and torch.equal(pool.goal[:,:1000],old_goal)
    old_value=torch.cat([pool.value_input[:,:1337],pool.value_input[:,1338:]],-1)
    mean_error=float((legacy.distribution(old_obs,old_goal).mean-frozen.distribution(pool.obs,pool.goal).mean).abs().max())
    value_error=float((legacy.value(old_value)-frozen.value(pool.value_input)).abs().max())
    assert mean_error<=5e-6 and value_error<=5e-6,(mean_error,value_error)
   data=pool.rollout(2048,lambda:STOP or time.monotonic()>=deadline);check()
   assert data is not None and len(data['reward'])==2048 and all(torch.isfinite(v).all() for v in data.values())
   assert data['goal'].shape==(2048,1001) and data['value_input'].shape==(2048,1666)
   lengths=pool.task.length[:,0][None,:].expand(256,8).flatten();expected=(lengths-1-data['phase']).float()/1000.
   assert torch.equal(data['goal'][:,-1],expected) and torch.equal(data['value_input'][:,1337],expected)
   before={k:v.detach().cpu().clone() for k,v in policy.state_dict().items()};before_digest=digest(before)
   with torch.no_grad():
    dist=policy.distribution(data['obs'],data['goal']);lp=(dist.log_prob(data['action'])*data['mask'].repeat_interleave(26,-1)).sum(-1)
    lp_error=float((lp-data['old_logprob']).abs().max());assert lp_error<=5e-4
   batchfile=out/f'batch_group{group_index}.pt'
   save(batchfile,dict(policy_before=before,data={k:v.cpu() for k,v in data.items()},time_major={k:v.cpu() for k,v in pool.last_time_major.items()},bootstrap=pool.last_bootstrap.cpu(),task_ids=pool.task.task_ids))
   metrics=ppo_update(policy,opt,data,gen,c['learning_rate']);updates+=1
   assert all(math.isfinite(v) for v in metrics.values()) and all(torch.isfinite(v).all() for v in policy.state_dict().values())
   assert {int(v['step']) for v in opt.state.values()}=={31280+20*updates}
   after={k:v.detach().cpu().clone() for k,v in policy.state_dict().items()};afterfile=out/f'policy_after_group{group_index}.pt';save(afterfile,after)
   changes={k:float((after[k][:,col]-before[k][:,col]).abs().max()) for k,col in [('encoder.0.weight',1000),('critic.0.weight',1337)]}
   assert all(v>0 for v in changes.values()),changes
   resets=out/f'resets_group{group_index}.json';write(resets,pool.reset_records)
   row=dict(group=group_index,task_ids=pool.task.task_ids,controls=pool.real_controls,warmup_controls=pool.warmup_controls,physical_controls=sum(e.physical_controls for e in pool.envs),
    updates=updates,Adam_steps=31280+20*updates,migration_mean_max_error=mean_error,migration_value_max_error=value_error,behavior_logprob_max_error=lp_error,
    new_column_changes=changes,runner_audit=pool.audit,policy_before_sha256=before_digest,policy_after_sha256=digest(after),metrics=metrics,
    artifact_sha256={p.name:sha(p) for p in [batchfile,afterfile,resets]},seconds=time.monotonic()-t)
   assert row['controls']==2048 and row['physical_controls']==2048+row['warmup_controls']
   records.append(row);write(out/'progress.json',dict(updates=updates,new_controls=updates*2048,records=records));print('COMMITTED',updates,updates*2048,flush=True)
   for e in pool.envs:e.contacts.e=None
   pool=None;data=None;dist=None;lp=None
   torch.cuda.set_stream(torch.cuda.default_stream());wp.set_stream(wp.stream_from_torch(torch.cuda.default_stream()));gc.collect();torch.cuda.empty_cache()
  checkpoint(out/'checkpoint_final.pt')
  write(out/'summary.json',dict(status='FULL40_GOAL_TIME_NATIVE_PPO_ENGINEERING_PASS',updates=5,new_controls=10240,tasks=40,records=records,initial_policy_sha256=initial_digest,
   final_policy_sha256=digest(policy.state_dict()),final_Adam_steps=31380,checkpoint_sha256={p.name:sha(p) for p in [out/'checkpoint_initial.pt',out/'checkpoint_final.pt']},
   parent_checkpoint_sha256=c['parent_sha256'],formal=False,engineering_only=True,quality_passports_allowed=False,training_parent_eligible=False,learning_benefit_demonstrated=False,full_A1_complete=False))
 except BaseException:
  write(out/'fatal.json',dict(traceback=traceback.format_exc(),updates=updates));raise
if __name__=='__main__':main()
