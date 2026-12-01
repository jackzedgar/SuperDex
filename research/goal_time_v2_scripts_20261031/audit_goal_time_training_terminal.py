"""Independent CPU audit of full40 native time-input migration/PPO engineering."""
import hashlib,json,os
from pathlib import Path
import numpy as np
import torch
import a1_policy as P
from a1_policy_task_batch import balanced_task_groups
from a1_task_runtime import TaskTensors
R=Path.cwd();NAME='goal_time_full40_training_probe_20261031_002'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(state):
 h=hashlib.sha256()
 for k,v in sorted(state.items()):
  a=v.detach().cpu().contiguous().numpy();h.update(k.encode());h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes())
 return h.hexdigest()
def without_column(t,index):return torch.cat([t[:,:index],t[:,index+1:]],1)
torch.set_num_threads(1);assert not torch.cuda.is_initialized()
out=R/'runs/a1_full_20261028'/NAME;remote=R/'runs/a1_remote_jobs'/NAME
receipt=json.loads((remote/'receipt.json').read_text());grant=json.loads((remote/'grant.json').read_text())
assert receipt['status']=='finished' and receipt['returncode']==0 and receipt['reason']=='completed' and not receipt['budget_violation']
assert receipt['gpu_child_observed'] and not receipt['identity_checked_alive'] and receipt['seconds']<=900
for path,h in grant['source_hashes'].items():assert sha(R/path)==h,path
assert sha(R/grant['job_registration_path'])==grant['job_registration_sha256']
c=json.loads((out/'configuration.json').read_text());s=json.loads((out/'summary.json').read_text())
assert s['status']=='FULL40_GOAL_TIME_NATIVE_PPO_ENGINEERING_PASS' and s['updates']==5 and s['new_controls']==10240
assert s['quality_passports_allowed'] is False and s['training_parent_eligible'] is False and not s['formal']
assert not list(out.glob('*passport*')) and not list(out.glob('evaluation_*')) and not (out/'fatal.json').exists()
for filename,h in s['checkpoint_sha256'].items():assert sha(out/filename)==h
parent=torch.load(R/c['parent_checkpoint'],map_location='cpu',weights_only=False)
initial=torch.load(out/'checkpoint_initial.pt',map_location='cpu',weights_only=False);final=torch.load(out/'checkpoint_final.pt',map_location='cpu',weights_only=False)
assert sha(R/c['parent_checkpoint'])==c['parent_sha256']==initial['parent_checkpoint_sha256']==final['parent_checkpoint_sha256']
assert initial['new_updates']==0 and initial['new_controls']==0 and final['new_updates']==5 and final['new_controls']==10240
assert torch.equal(initial['ppo_generator'],parent['ppo_generator'])
columns={'encoder.0.weight':1000,'critic.0.weight':1337}
for k,old in parent['policy'].items():
 new=initial['policy'][k]
 if k in columns:
  i=columns[k];assert torch.equal(without_column(new,i),old) and torch.count_nonzero(new[:,i])==0
 else:assert torch.equal(new,old),k
legacy=P.legacy.CollectorPolicy(280043);names=[k for k,_ in legacy.named_parameters()]
assert initial['optimizer']['param_groups']==parent['optimizer']['param_groups']
ids=[i for group in initial['optimizer']['param_groups'] for i in group['params']]
for pid,name in zip(ids,names):
 for key,old in parent['optimizer']['state'][pid].items():
  new=initial['optimizer']['state'][pid][key]
  if name in columns and isinstance(old,torch.Tensor) and old.ndim==2:
   i=columns[name];assert torch.equal(without_column(new,i),old) and torch.count_nonzero(new[:,i])==0
  elif isinstance(old,torch.Tensor):assert torch.equal(new,old)
  else:assert new==old
assert {int(v['step']) for v in initial['optimizer']['state'].values()}=={31280}
assert {int(v['step']) for v in final['optimizer']['state'].values()}=={31380}
assert {g['lr'] for g in final['optimizer']['param_groups']}=={c['learning_rate']}
groups=balanced_task_groups(json.loads((R/c['manifest']).read_text()));seen=[];previous=initial['policy'];rows=[]
with torch.no_grad():
 for index,(group,row) in enumerate(zip(groups,s['records'])):
  assert row['group']==index and row['task_ids']==[r['task_id'] for r in group] and row['controls']==2048
  assert row['physical_controls']==2048+row['warmup_controls'] and row['warmup_controls']==8
  for filename,h in row['artifact_sha256'].items():assert sha(out/filename)==h
  b=torch.load(out/f'batch_group{index}.pt',map_location='cpu',weights_only=False);after=torch.load(out/f'policy_after_group{index}.pt',map_location='cpu',weights_only=False);data=b['data']
  assert all(torch.equal(b['policy_before'][k],v) for k,v in previous.items())
  assert digest(previous)==row['policy_before_sha256'] and digest(after)==row['policy_after_sha256']
  tasks=[TaskTensors(R/r['task_path'],'cpu') for r in group];lengths=torch.tensor([t.length for t in tasks])[None,:].expand(256,8).flatten()
  expected=(lengths-1-data['phase']).float()/1000.
  assert data['goal'].shape==(2048,1001) and data['value_input'].shape==(2048,1666)
  assert torch.equal(data['goal'][:,-1],expected) and torch.equal(data['value_input'][:,1337],expected)
  masks=torch.cat([t.mask for t in tasks]);assert torch.equal(data['mask'].reshape(256,8,2),masks[None,:].expand(256,8,2))
  assert all(torch.isfinite(v).all() for v in data.values()) and not bool((data['action']*(1-data['mask'].repeat_interleave(26,-1))).abs().max())
  model=P.CollectorPolicy(280043);model.load_state_dict(previous);dist=model.distribution(data['obs'],data['goal'])
  lp=(dist.log_prob(data['action'])*data['mask'].repeat_interleave(26,-1)).sum(-1);lp_error=float((lp-data['old_logprob']).abs().max());assert lp_error<=5e-4
  tm={k:v.numpy() for k,v in b['time_major'].items()};carry=np.zeros(8,np.float32);nextv=b['bootstrap'].numpy();adv=np.zeros_like(tm['reward'])
  for tick in range(255,-1,-1):
   alive=1-tm['done'][tick].astype(np.float32);delta=tm['reward'][tick]+np.float32(.99)*nextv*alive-tm['old_value'][tick]
   carry=delta+np.float32(.99*.95)*alive*carry;adv[tick]=carry;nextv=tm['old_value'][tick]
  gae_error=float(np.max(abs(adv-tm['advantage'])));assert gae_error<=2e-5
  assert np.array_equal(tm['episode_id'][1:]-tm['episode_id'][:-1],tm['done'][:-1].astype(np.int64))
  resets=json.loads((out/f'resets_group{index}.json').read_text());assert all(r['seed'] not in c['development_seeds'] and r['training_memory']=='velocity_consistent' for r in resets)
  assert row['runner_audit']['input_checks']>=40 and row['runner_audit']['reset_isolation_checks']>=8
  for k,col in columns.items():
   change=float((after[k][:,col]-previous[k][:,col]).abs().max());assert change>0 and change==row['new_column_changes'][k]
  rows.append(dict(group=index,tasks=row['task_ids'],CPU_behavior_logprob_max_error=lp_error,GAE_max_error=gae_error,migration_mean_max_error=row['migration_mean_max_error'],migration_value_max_error=row['migration_value_max_error'],new_column_changes=row['new_column_changes']))
  seen.extend(row['task_ids']);previous=after
assert len(rows)==5 and len(set(seen))==40 and all(torch.equal(previous[k],v) for k,v in final['policy'].items())
assert digest(initial['policy'])==s['initial_policy_sha256'] and digest(final['policy'])==s['final_policy_sha256']
assert not torch.cuda.is_initialized()
report=dict(run_name=NAME,auditor_version=2,capture_outputs_replayed_before_inspection=True,status='FULL40_GOAL_TIME_NATIVE_PPO_TERMINAL_CPU_AUDIT_PASS',source_and_asset_files_verified=len(grant['source_hashes']),tasks=40,updates=5,controls=10240,warmup_controls=40,
 initial_Adam_steps=31280,final_Adam_steps=31380,initial_policy_and_optimizer_migration_exact=True,rows=rows,receipt=receipt,
 formal=False,quality_passports_allowed=False,training_parent_eligible=False,learning_benefit_demonstrated=False,full_A1_complete=False)
path=R/'reports/a1_goal_time_training_terminal_audit_v2_20261031.json'
with path.open('x') as f:json.dump(report,f,indent=2);f.write('\n')
print(json.dumps(report))
