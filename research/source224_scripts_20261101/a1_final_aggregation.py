"""CPU evidence aggregation only; never generates windows or evaluates a model.

Require all six frozen final evaluations before reading any test arrays.
Original G1 is an absolute threshold decision; paired W1 benefit is separate.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from a1_g1_coverage import g1_criteria,REQUIRED_PHASES
from a1_cluster_uncertainty import paired_cluster_intervals

SEEDS=(23,47,89)
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
 return h.hexdigest()
def describe(p,r):
 p=np.asarray(p);r=np.asarray(r);assert p.shape==r.shape and p.ndim==1
 assert np.isfinite(p).all() and np.isfinite(r).all() and (p>=0).all() and (r>=0).all()
 return dict(n=len(p),position_median_mm=float(np.median(p)) if len(p) else None,orientation_median_deg=float(np.median(r)) if len(r) else None,position_p90_mm=float(np.quantile(p,.9)) if len(p) else None,orientation_p90_deg=float(np.quantile(r,.9)) if len(r) else None,position_le15mm_fraction=float(np.mean(p<=15)) if len(p) else None)
def recompute(data,coverage):
 n=len(data['ids']);assert data['ids'].shape==(n,3) and np.issubdtype(data['ids'].dtype,np.integer) and len(np.unique(data['ids'],axis=0))==n
 for k in ['tasks','objects','strata','position_mm','orientation_deg']:assert data[k].shape==(n,)
 p=data['position_mm'];r=data['orientation_deg'];out=dict(coverage=coverage,overall=describe(p,r))
 out['phases']={}
 for k,v in data.items():
  if k.startswith('phase_') and not k.startswith('phase_exclusive_'):
   assert v.shape==(n,) and v.dtype==np.bool_;out['phases'][k[6:]]=describe(p[v],r[v])
 for col,name in [('tasks','per_task'),('objects','per_object'),('strata','per_stratum')]:out[name]={str(key):describe(p[data[col]==key],r[data[col]==key]) for key in np.unique(data[col])}
 out['baselines']={b:describe(data['baseline_'+b+'_position_mm'],data['baseline_'+b+'_orientation_deg']) for b in ['persistence','constant_velocity','gravity']}
 return out
def pair_uncertainty(a,b,episodes,families,resamples=5000):
 assert np.array_equal(a['ids'],b['ids'])
 for k in ['tasks','objects','strata']+[k for k in a if k.startswith('phase_')]:assert np.array_equal(a[k],b[k]),k
 masks={'overall':np.ones(len(a['ids']),dtype=bool)}
 for col in ['objects','strata']:
  for v in np.unique(a[col]):masks[col+':'+str(v)]=a[col]==v
 for phase in (*REQUIRED_PHASES,'switch'):masks['phase:'+phase]=a['phase_'+phase]
 result={}
 for name,m in masks.items():
  result[name]={}
  for kind,clusters in [('initialization_family',families),('episode',episodes)]:
   if kind=='episode' and name!='overall':continue
   result[name][kind]=paired_cluster_intervals(a['ids'][m],b['ids'][m],a['position_mm'][m],a['orientation_deg'][m],b['position_mm'][m],b['orientation_deg'][m],np.asarray(clusters)[m],kind,seed=301046,resamples=resamples)
 return result
def preflight(manifest,decision,evaluation_dirs):
 d=read(decision);assert d['status']=='FROZEN_BEFORE_LOCKED_TEST';assert len(d['checkpoints'])==len(d['checkpoint_sha256s'])==6 and len(set(d['checkpoint_sha256s']))==6
 assert len(evaluation_dirs)==6 and len(set(map(str,evaluation_dirs)))==6
 result={}
 for folder in evaluation_dirs:
  p=read(Path(folder)/'evaluation_provenance.json');key=(p['kind'],p['seed'])
  assert key not in result and key in {(k,s) for k in ['W0','W1'] for s in SEEDS}
  assert p['update']==2000 and p['physical_steps']==0 and p['manifest_sha256']==sha(manifest) and p['decision_sha256']==sha(decision)
  assert p['checkpoint_sha256'] in d['checkpoint_sha256s'] and sha(p['checkpoint'])==p['checkpoint_sha256']
  for horizon in [8,32]:
   for sampling in ['balanced','natural']:
    assert (Path(folder)/f'H{horizon}_{sampling}.npz').is_file() and (Path(folder)/f'H{horizon}_{sampling}.json').is_file()
  result[key]=(Path(folder),p)
 assert set(result)=={(k,s) for k in ['W0','W1'] for s in SEEDS}
 assert {p['checkpoint_sha256'] for _,p in result.values()}==set(d['checkpoint_sha256s'])
 evidence=d['development_evidence'];assert len(evidence)==3 and len({e['run'] for e in evidence})==3
 for seed in SEEDS:
  checkpoint=Path(result['W1',seed][1]['checkpoint']);matches=[e for e in evidence if e['run']==checkpoint.parent.name];assert len(matches)==1
  e=matches[0];path=checkpoint.parent/'validation_2000/criteria.json';stored=read(path)
  assert sha(path)==e['sha256'] and stored==e['development_criteria'] and stored['split']=='development'
  assert set(stored['criteria'])=={'balanced','natural'} and all(all(v is True for v in row.values()) for row in stored['criteria'].values())
  assert stored['all_present_criteria_pass']=={'balanced':True,'natural':True}
 return result
def matched_training(checkpoints,manifest_sha,seed):
 import torch
 evidence={};initial={};curves={}
 for kind,path in checkpoints.items():
  cp=torch.load(path,map_location='cpu',weights_only=False);c=cp['training_configuration'];m=cp['model_configuration'];assert cp['formal'] and cp['update']==2000 and cp['manifest_sha256']==manifest_sha
  assert cp['seed']==c['seed']==seed and m['kind']==kind and m['hidden']==[2048]*3 and m['activation']=='SiLU' and m['sdf_input']==(168 if kind=='W1' else 0)
  assert (m['common_input'],m['state'],m['delta'])==(671,287,116)
  for layer,shape in [(0,(2048,671+(168 if kind=='W1' else 0))),(2,(2048,2048)),(4,(2048,2048)),(6,(116,2048))]:
   assert tuple(cp['model'][f'net.{layer}.weight'].shape)==shape and tuple(cp['model'][f'net.{layer}.bias'].shape)==(shape[0],)
  assert c['formal'] and (c['updates'],c['microbatches'],c['microbatch_size'],c['effective_batch'],c['horizon'])==(2000,40,512,20480,8)
  assert all(torch.isfinite(v).all() for v in cp['model'].values())
  assert set(int(s['step']) for s in cp['optimizer']['state'].values())=={2000}
  directory=Path(path).parent;curves[kind]=[json.loads(x) for x in (directory/'learning_curve.jsonl').read_text().splitlines()]
  assert [x['update'] for x in curves[kind]]==list(range(1,2001))
  assert all(np.isfinite(x['loss']) and np.isfinite(x['preclip_gradient_norm']) and x['training_windows']==x['update']*20480 for x in curves[kind])
  z=torch.load(directory/'checkpoint_0000.pt',map_location='cpu',weights_only=False);assert z['update']==0 and not z['optimizer']['state'] and z['seed']==cp['seed']
  norm=torch.load(c['normalization'],map_location='cpu',weights_only=False);nm=norm['metadata'];assert nm==cp['normalization_metadata'] and nm['split']=='train' and nm['manifest_sha256']==manifest_sha and nm['seed']==280052 and nm['normalization_version']==2
  for key in ['input_mean','input_std','delta_std','loss_std']:assert torch.equal(z['model'][key],cp['model'][key]) and torch.equal(cp['model'][key],norm[key])
  initial[kind]=z['model'];evidence[kind]=dict(configuration=c,normalization_metadata=cp['normalization_metadata'],normalization_sha256=sha(c['normalization']),initial_checkpoint_sha256=sha(directory/'checkpoint_0000.pt'),final_checkpoint_sha256=sha(path),learning_curve_sha256=sha(directory/'learning_curve.jsonl'))
 assert [x['batch_ids_sha256'] for x in curves['W0']]==[x['batch_ids_sha256'] for x in curves['W1']]
 assert evidence['W0']['normalization_metadata']==evidence['W1']['normalization_metadata']
 assert initial['W0'].keys()==initial['W1'].keys()
 for k,v in initial['W0'].items():
  w=initial['W1'][k]
  if k=='net.0.weight':assert torch.equal(v,w[:,:v.shape[1]]) and torch.count_nonzero(w[:,v.shape[1]:])==0
  else:assert torch.equal(v,w),k
 evidence.update(initial_common_function_identical=True,all_2000_batch_hashes_identical=True)
 return evidence
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--manifest',type=Path,required=True);ap.add_argument('--decision',type=Path,required=True);ap.add_argument('--evaluations',type=Path,nargs=6,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
 assert not a.output.exists();evaluations=preflight(a.manifest,a.decision,a.evaluations)
 from a1_data_sources import ROOT
 from a1_frozen_integrity import verify_frozen_manifest
 from a1_episode_contract import is_complete_episode
 from a1_episode_data import EpisodeShard,split_family
 from a1_contact_phase_reporting import phases
 meta=read(a.manifest);assert meta['formal'] and len(meta['shards'])==120 and meta['controls']>=12000000
 assert all(row['controls']>=100000 for row in meta['shards']);integrity=verify_frozen_manifest(ROOT,meta)
 probe=read(ROOT/'configs/a1_probe40_v1.json');expected={x['task_id'] for x in probe['tasks']};assert len(expected)==40 and {(r['task_id'],r['quality']) for r in meta['shards']}=={(t,q) for t in expected for q in ['20','50','80']}
 import resource
 soft,hard=resource.getrlimit(resource.RLIMIT_NOFILE);needed=64+40*len(meta['shards'])
 if soft<needed:assert hard>=needed;resource.setrlimit(resource.RLIMIT_NOFILE,(needed,hard))
 shards=[EpisodeShard(ROOT/r['path']) for r in meta['shards']];familysplit={};seen=set()
 tasks={t['task_id']:t for t in probe['tasks']}
 for shard in shards:
  task=tasks[shard.meta['task_id']];assert shard.meta['stratum']==task['stratum'] and shard.meta['object_key']==task['object_key'] and shard.meta['source_family']==task['source_family']
  with (shard.path/'episodes.jsonl').open() as records:
   for line in records:
    if not line.strip():continue
    ep=json.loads(line);assert ep['family']==shard.meta['source_family']+':'+str(ep['seed']);assert ep['split']==split_family(ep['family']) and ep['metadata']['formal'] and ep['metadata']['policy_noise_sigma']==.1
    assert ep['episode_sha256'] not in seen;seen.add(ep['episode_sha256']);familysplit.setdefault(ep['family'],ep['split']);assert familysplit[ep['family']]==ep['split']
 results={};training={};uncertainty={};population={};fixed_cache={}
 for seed in SEEDS:
  training[str(seed)]=matched_training({kind:evaluations[kind,seed][1]['checkpoint'] for kind in ['W0','W1']},sha(a.manifest),seed);arrays={};coverage={};clusters={}
  for kind in ['W0','W1']:
   folder,prov=evaluations[kind,seed];summaries={}
   for horizon in [8,32]:
    eligible={sh.meta['task_id'] for sh in shards for e in sh.episodes if e['split']=='test' and is_complete_episode(e) and e['controls']>=horizon}
    cov=dict(expected_task_ids=sorted(expected),expected_object_keys=meta['object_keys'],missing_task_ids=sorted(expected-eligible));coverage[horizon]=cov
    fixed_path=folder.parent/'fixed_windows_v1'/f'test_H{horizon}.npz'
    if horizon not in fixed_cache:
     with np.load(fixed_path,allow_pickle=False) as z:fixed_cache[horizon]={k:z[k] for k in z.files}
    fixed=fixed_cache[horizon];assert str(fixed['manifest_sha256'])==sha(a.manifest) and str(fixed['split'])=='test' and int(fixed['horizon'])==horizon
    for sampling in ['balanced','natural']:
     label=f'H{horizon}_{sampling}';file=folder/(label+'.npz')
     with np.load(file,allow_pickle=False) as z:data={k:z[k] for k in z.files}
     assert np.array_equal(data['ids'],fixed[sampling]);eps=[];fams=[];contacts=[]
     for i,(sid,eid,t) in enumerate(data['ids']):
      assert sid>=0 and eid>=0 and t>=0;sh=shards[int(sid)];ep=sh.episodes[int(eid)];assert ep['split']=='test' and is_complete_episode(ep) and t+horizon<=ep['controls']
      assert data['tasks'][i]==sh.meta['task_id'] and data['objects'][i]==sh.meta['object_key'] and data['strata'][i]==sh.meta['stratum']
      offset=ep['offsets']['contact']+int(t);contacts.append(np.asarray(sh.arrays['contact'][offset:offset+horizon+1]));eps.append(str(sid)+':'+str(eid));fams.append(ep['family'])
     labels=phases(np.stack(contacts))
     for name,value in labels.items():assert np.array_equal(value,data['phase_'+name])
     summary=recompute(data,cov);stored=read(folder/(label+'.json'));assert stored['split']=='test'
     for key in ['overall','phases','per_task','per_object','per_stratum']:assert summary[key]==stored[key],(seed,kind,label,key)
     summaries[label]=summary;arrays[kind,label]=data;clusters[label]=(eps,fams)
     population[f'{kind}_{seed}_{label}']=dict(windows=len(eps),episodes=len(set(eps)),initialization_families=len(set(fams)),file_sha256=sha(file))
   criteria=g1_criteria(summaries,coverage);assert criteria==read(folder/'criteria.json')['criteria']
   results[f'{kind}_{seed}']=dict(criteria=criteria,original_G1_pass=all(all(v is True for v in values.values()) for values in criteria.values()),summaries=summaries,provenance=prov)
  for label in clusters:uncertainty[f'{seed}_{label}']=pair_uncertainty(arrays['W0',label],arrays['W1',label],*clusters[label])
 assert len({training[str(s)][k]['normalization_sha256'] for s in SEEDS for k in ['W0','W1']})==1
 result=dict(status='SIX_FINAL_EVALUATIONS_AGGREGATED',manifest_sha256=sha(a.manifest),decision_sha256=sha(a.decision),integrity=integrity,training=training,evaluations=results,populations=population,paired_uncertainty=uncertainty,all_three_W1_seeds_pass_original_G1=all(results[f'W1_{s}']['original_G1_pass'] for s in SEEDS),all_three_W0_seeds_pass_original_G1=all(results[f'W0_{s}']['original_G1_pass'] for s in SEEDS),full_A1_complete=False,scientific_judgment='Absolute G1 and W1-W0 benefit are separate. FullA1 completion stillrequirescollectorpassport/protocol/cost provenance and scientific review. Missing or negative subgroup evidence must remain visible; no A2 control claim.')
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:result[k] for k in ['status','all_three_W1_seeds_pass_original_G1','all_three_W0_seeds_pass_original_G1','full_A1_complete']}))
if __name__=='__main__':main()
