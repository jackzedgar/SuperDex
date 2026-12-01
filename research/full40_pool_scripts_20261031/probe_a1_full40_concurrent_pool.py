"""Bounded concurrent40-world reset-mixture integration probe. No optimizer or qualification."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import argparse,gc,hashlib,json,signal,time,traceback
import numpy as np
import torch
import warp as wp
from a1_policy import CollectorPolicy
from a1_policy_task_batch import balanced_task_groups
from a1_multitask_original_pool import MultiTaskOriginalPool
from a1_reference_mixture_pool import ReferenceMixturePool

R=Path(__file__).resolve().parents[1];STOP=False
def halt(*_):
 global STOP;STOP=True
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):
 q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(d,indent=2)+'\n');q.replace(p)
def snapshots(pool):
 torch.cuda.synchronize()
 return dict(inputs={k:getattr(pool,k).detach().cpu().clone() for k in ['obs','goal','value_input']},
             physical=[{k:getattr(e,k).detach().cpu().clone() for k in ['qpos','qvel','ctrl','history','servo','context','phase','last_action']} for e in pool.envs],
             resets=[dict(r) for r in pool.reset_records])
def release(pool):
 torch.cuda.synchronize()
 for e in pool.envs:e.contacts.e=None
def trim():
 torch.cuda.set_stream(torch.cuda.default_stream());wp.set_stream(wp.stream_from_torch(torch.cuda.default_stream()));gc.collect();torch.cuda.empty_cache()
def difference(a,b):
 assert a.shape==b.shape
 return float((a.double()-b.double()).abs().max())
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);a=ap.parse_args();c=json.loads(a.config.read_text())
 assert c['PPO_allowed'] is False and c['quality_passports_allowed'] is False and c['controls_per_arm_group']==2560
 for path,h in c['source_hashes'].items():assert sha(R/path)==h,path
 assert sha(R/c['parent_checkpoint'])==c['parent_sha256'] and sha(R/c['manifest'])==c['manifest_sha256']
 assert sha(R/c['portable_manifest'])==c['portable_manifest_sha256']
 signal.signal(signal.SIGTERM,halt);signal.signal(signal.SIGINT,halt);torch.set_num_threads(1)
 started=time.monotonic();deadline=started+c['internal_limit_seconds'];out=R/c['output'];out.mkdir(parents=True,exist_ok=False)
 parent=torch.load(R/c['parent_checkpoint'],map_location='cpu',weights_only=False)
 policy=CollectorPolicy(280043).cuda();policy.load_state_dict(parent['policy']);policy.eval()
 groups=[[r for group in balanced_task_groups(json.loads((R/c['manifest']).read_text())) for r in group]];records=[];physical_controls=0
 def check():
  if STOP or time.monotonic()>=deadline:raise InterruptedError('Registered whole-process bound')
 try:
  for gi,group in enumerate(groups):
   check();paths=[R/r['task_path'] for r in group];root=np.random.default_rng(c['reset_seed']+gi).bit_generator.state
   torch.manual_seed(c['action_seed']+gi)
   original=MultiTaskOriginalPool(paths,policy,root,validate=True);baseline=snapshots(original)
   physical_controls+=sum(e.physical_controls for e in original.envs);release(original);del original;trim()
   initial={}
   for arm in c['arms']:
    check();torch.manual_seed(c['action_seed']+gi)
    pool=ReferenceMixturePool(paths,policy,root,phase0_probability=arm['phase0_probability'],
                             original_memory_at_phase0=arm['original_memory_at_phase0'],
                             mixture_seed=c['mixture_seed'],excluded_seeds=c['development_seeds'],validate=True)
    snap=snapshots(pool);initial[arm['name']]=snap
    assert len(snap['resets'])==40
    assert [r['seed'] for r in snap['resets']]==[r['seed'] for r in baseline['resets']]
    if arm['name']=='uniform_velocity':
     assert [r['phase'] for r in snap['resets']]==[r['phase'] for r in baseline['resets']]
     errors=[difference(snap['inputs'][k],baseline['inputs'][k]) for k in snap['inputs']]
     errors += [difference(x[k],y[k]) for x,y in zip(snap['physical'],baseline['physical']) for k in x]
     assert max(errors)<=2e-5,('Uniform reset compatibility',max(errors))
    else:errors=[]
    physical_isolation=0
    for lane in range(40):
     check();torch.cuda.synchronize();keys=['qpos','qvel','ctrl','history','servo','context','phase','last_action']
     before={(i,k):getattr(e,k).clone() for i,e in enumerate(pool.envs) if i!=lane for k in keys}
     pool.reset_lane(lane);torch.cuda.synchronize()
     assert all(torch.equal(v,getattr(pool.envs[i],k)) for (i,k),v in before.items())
     physical_isolation+=1
    t=time.monotonic();data=pool.rollout(c['controls_per_arm_group'],lambda:STOP or time.monotonic()>=deadline)
    check();assert data is not None and len(data['reward'])==2560 and all(torch.isfinite(v).all() for v in data.values())
    assert torch.equal(data['mask'].reshape(-1,40,2),pool.mask[None].expand(64,-1,-1))
    assert bool((data['action']*(1-data['mask'].repeat_interleave(26,-1))).abs().max()==0)
    with torch.no_grad():
     dist=policy.distribution(data['obs'],data['goal'])
     logprob=(dist.log_prob(data['action'])*data['mask'].repeat_interleave(26,-1)).sum(-1)
     lp_error=float((logprob-data['old_logprob']).abs().max());assert lp_error<=5e-4
    tm={k:v.cpu().numpy() for k,v in pool.last_time_major.items()};boot=pool.last_bootstrap.cpu().numpy()
    adv=np.zeros_like(tm['reward']);carry=np.zeros(40,np.float32);nxt=boot
    for tick in reversed(range(len(adv))):
     alive=1-tm['done'][tick].astype(np.float32)
     delta=tm['reward'][tick]+np.float32(.99)*nxt*alive-tm['old_value'][tick]
     carry=delta+np.float32(.99*.95)*alive*carry;adv[tick]=carry;nxt=tm['old_value'][tick]
    gae_error=float(abs(adv-tm['advantage']).max());assert gae_error<=2e-5
    assert np.array_equal(np.diff(tm['episode_id'],axis=0),tm['done'][:-1].astype(np.int64))
    for row in pool.reset_records:
     assert row['seed'] not in c['development_seeds']
     assert 0<=row['phase']<pool.envs[row['lane']].task.length-1
     expected='original' if arm['original_memory_at_phase0'] and row['phase']==0 else 'velocity_consistent'
     assert row['training_memory']==expected
    assert all(torch.equal(v.detach().cpu(),parent['policy'][k]) for k,v in policy.state_dict().items())
    tag=f"group{gi}_{arm['name']}"
    torch.save(dict(initial=snap,data={k:v.cpu() for k,v in data.items()},time_major=tm,bootstrap=boot),out/(tag+'.pt'))
    write(out/(tag+'_resets.json'),pool.reset_records);write(out/(tag+'_episodes.json'),pool.episodes)
    record=dict(group=gi,arm=arm['name'],task_ids=[r['task_id'] for r in group],controls=pool.real_controls,
                controls_each_task=64,physical_controls=sum(e.physical_controls for e in pool.envs),
                rollout_seconds=time.monotonic()-t,behavior_logprob_max_error=lp_error,gae_max_error=gae_error,
                uniform_reset_compatibility_max_error=max(errors) if errors else None,
                physical_reset_isolation_checks=physical_isolation,runner_audit=pool.audit,
                resets=len(pool.reset_records),phase0_resets=sum(r['phase']==0 for r in pool.reset_records),
                original_memory_resets=sum(r['training_memory']=='original' for r in pool.reset_records),
                completed_episodes=len(pool.episodes),policy_weights_unchanged=True,
                max_torch_allocated=torch.cuda.max_memory_allocated(),max_torch_reserved=torch.cuda.max_memory_reserved())
    records.append(record);physical_controls+=record['physical_controls']
    release(pool);del pool,data,dist,logprob;trim()
    write(out/'progress.json',dict(records=records,complete=False,seconds=time.monotonic()-started));print('ARM_GROUP_COMPLETE',gi,arm['name'],flush=True)
   b=initial['phase0_velocity'];d=initial['phase0_original']
   assert [(r['phase'],r['seed'],r['forced_phase0']) for r in b['resets']]==[(r['phase'],r['seed'],r['forced_phase0']) for r in d['resets']]
   for k in ['obs','goal']:assert torch.equal(b['inputs'][k],d['inputs'][k]),('Actor input equality',gi,k)
   for x,y in zip(b['physical'],d['physical']):
    for k in ['qpos','qvel','context','phase','last_action']:assert difference(x[k],y[k])<=2e-5,(gi,k)
   torch.save(dict(original=baseline,arms=initial),out/f'group{gi}_initial_comparison.pt')
   del initial,baseline;trim()
  assert len(records)==3 and sum(r['controls'] for r in records)==7680
  result=dict(status='FULL40_CONCURRENT_RESET_POOL_ENGINEERING_PASS',records=records,physical_controls_including_warmup=physical_controls,
              real_rollout_controls=7680,seconds=time.monotonic()-started,weights_updated=False,PPO_started=False,
              quality_passports_created=False,fixed_G1_heldout_opened=False,full_A1_complete=False,
              interpretation='Engineering checks only. Short training rollouts do not establish developer success, quality bands or a causal learning benefit.')
  write(out/'summary.json',result)
 except BaseException:
  write(out/'fatal.json',dict(traceback=traceback.format_exc(),records_complete=len(records),seconds=time.monotonic()-started));raise
if __name__=='__main__':main()
