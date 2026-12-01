"""Frozen-policy engineering probe across all40tasks; no optimizer or qualification."""
import argparse,json,time,hashlib,sys,gc,signal,traceback
from pathlib import Path
import numpy as np,torch,warp as wp
from a1_policy import CollectorPolicy
from a1_policy_task_batch import balanced_task_groups
from a1_multitask_original_pool import MultiTaskOriginalPool
R=Path(__file__).resolve().parents[1];STOP=False
def halt(*_):
 global STOP;STOP=True
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):
 q=p.with_suffix('.tmp');q.write_text(json.dumps(d,indent=2)+'\n');q.replace(p)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);a=ap.parse_args();c=json.loads(a.config.read_text());start=time.monotonic();deadline=start+c['internal_limit_seconds']
 for p,h in c['source_hashes'].items():assert sha(R/p)==h,p
 assert sha(R/c['parent_checkpoint'])==c['parent_sha256'];torch.set_num_threads(1);torch.manual_seed(c['seed']);signal.signal(signal.SIGTERM,halt);signal.signal(signal.SIGINT,halt)
 out=R/'runs/a1_full_20261028'/c['run'];out.mkdir(exist_ok=False);parent=torch.load(R/c['parent_checkpoint'],map_location='cpu',weights_only=False);policy=CollectorPolicy(280043).cuda();policy.load_state_dict(parent['policy']);policy.eval()
 groups=balanced_task_groups(json.loads((R/c['manifest']).read_text()));records=[]
 def run_group(index,group):
  t=time.monotonic();root=np.random.default_rng(c['seed']+index).bit_generator.state;runner=MultiTaskOriginalPool([R/x['task_path'] for x in group],policy,root,validate=True);setup=time.monotonic()-t
  for e,row in zip(runner.envs,group):assert e.task.meta['task_id']==row['task_id'] and e.n==1 and e.determinism=='constraint'
  # Check actual physical buffers as well as the inherited policy-history isolation.
  physical_isolation=0
  for lane in range(8):
   torch.cuda.synchronize();keys=['qpos','qvel','ctrl','history','servo','context','phase','last_action'];others=[i for i in range(8) if i!=lane]
   prior={(i,k):getattr(runner.envs[i],k).clone() for i in others for k in keys};runner.reset_lane(lane);torch.cuda.synchronize()
   assert all(torch.equal(v,getattr(runner.envs[i],k)) for (i,k),v in prior.items());physical_isolation+=1
  torch.cuda.synchronize();t=time.monotonic();data=runner.rollout(c['controls_per_group'],lambda:STOP or time.monotonic()>=deadline);torch.cuda.synchronize();elapsed=time.monotonic()-t
  assert data is not None and len(data['reward'])==c['controls_per_group'];assert all(torch.isfinite(v).all() for v in data.values())
  assert torch.equal(data['mask'].reshape(-1,8,2),runner.mask[None].expand(c['controls_per_group']//8,-1,-1))
  assert bool((data['action']*(1-data['mask'].repeat_interleave(26,-1))).abs().max()==0)
  with torch.no_grad():
   ids=torch.arange(0,len(data['reward']),7,device='cuda');dist=policy.distribution(data['obs'][ids],data['goal'][ids]);lp=(dist.log_prob(data['action'][ids])*data['mask'][ids].repeat_interleave(26,-1)).sum(-1);lp_error=float(abs(lp-data['old_logprob'][ids]).max());assert lp_error<=5e-4,lp_error
  tm={k:v.cpu().numpy() for k,v in runner.last_time_major.items()};bootstrap=runner.last_bootstrap.cpu().numpy();adv=np.zeros_like(tm['reward']);carry=np.zeros(8,np.float32);nextv=bootstrap
  for tick in reversed(range(len(adv))):
   alive=1-tm['done'][tick].astype(np.float32);delta=tm['reward'][tick]+np.float32(.99)*nextv*alive-tm['old_value'][tick];carry=delta+np.float32(.99*.95)*alive*carry;adv[tick]=carry;nextv=tm['old_value'][tick]
  gae_error=float(abs(adv-tm['advantage']).max());assert gae_error<=2e-5,gae_error
  assert np.array_equal(np.diff(tm['episode_id'],axis=0),tm['done'][:-1].astype(np.int64))
  allresets=runner.reset_records;assert all(x['training_memory']=='velocity_consistent' and x['reset_mode']=='uniform_reference' and 0<=x['phase']<runner.envs[x['lane']].task.length-1 for x in allresets)
  assert all(torch.equal(v.detach().cpu(),parent['policy'][k]) for k,v in policy.state_dict().items())
  record=dict(group=index,task_ids=[x['task_id'] for x in group],controls=runner.real_controls,controls_per_task=runner.real_controls//8,setup_seconds=setup,rollout_and_input_audit_seconds=elapsed,controls_per_second=runner.real_controls/elapsed,behavior_logprob_max_error=lp_error,gae_max_error=gae_error,physical_reset_isolation_checks=physical_isolation,runner_audit=runner.audit,completed_training_reset_episodes=len(runner.episodes),resets=len(allresets),max_gpu_allocated=torch.cuda.max_memory_allocated(),max_gpu_reserved=torch.cuda.max_memory_reserved(),physical_env_controls=sum(e.physical_controls for e in runner.envs),all_policy_weights_unchanged=True)
  write(out/f'group_{index}.json',record);write(out/f'resets_{index}.json',allresets);write(out/f'episodes_{index}.json',runner.episodes)
  np.savez_compressed(out/f'gae_{index}.npz',bootstrap=bootstrap,**tm)
  for e in runner.envs:e.contacts.e=None
  return record
 try:
  for i,g in enumerate(groups):
   if STOP or time.monotonic()>=deadline:break
   records.append(run_group(i,g));torch.cuda.set_stream(torch.cuda.default_stream());wp.set_stream(wp.stream_from_torch(torch.cuda.default_stream()));gc.collect();torch.cuda.empty_cache()
   write(out/'progress.json',dict(groups_complete=len(records),groups_total=5,records=records,seconds=time.monotonic()-start,full_A1_complete=False));print('GROUP_COMPLETE',i,flush=True)
  complete=len(records)==5;controls=sum(x['controls'] for x in records);seconds=time.monotonic()-start
  result=dict(status='FULL40_ENGINEERING_GATE_PASS' if complete else 'INCOMPLETE',groups=records,tasks=len({t for x in records for t in x['task_ids']}),physical_rollout_controls=controls,seconds=seconds,whole_process_controls_per_second=controls/seconds,weights_updated=False,PPO_started=False,quality_passports_created=False,formal_A1_complete=False,interpretation='Engineering validation only. Fixed8task groups alter training task scheduling; no scientific equivalence to serial task resampling or policy learning benefit is claimed. Existing v5 training reset memory, original independent nworld1 physics and original actor inputs are used.')
  write(out/'summary.json',result);print(json.dumps(result),flush=True)
  assert complete
 except BaseException as e:
  write(out/'fatal.json',dict(error=repr(e),traceback=traceback.format_exc(),groups_complete=len(records)));raise
if __name__=='__main__':main()
