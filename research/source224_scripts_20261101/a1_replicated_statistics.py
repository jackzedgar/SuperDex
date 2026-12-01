"""Descriptive paired seed-cluster bootstrap for one fixed-task training pair."""
import numpy as np

def paired_development_statistics(after,before,seeds,bootstrap_seed=281500,resamples=10000):
 seeds=list(seeds)
 if len(seeds)!=16 or len(set(seeds))!=16:raise ValueError('Exactly16unique predeclared development seeds required')
 if resamples<1000:raise ValueError('At least1000bootstrap resamples required')
 matrices={};per_seed=[]
 for tag,rows in [('after',after),('before',before)]:
  selected=[r for r in rows if r.get('evaluation_set')=='fresh']
  index={(r['seed'],r['repeat']):r for r in selected}
  expected={(s,r) for s in seeds for r in (0,1)}
  if len(selected)!=32 or set(index)!=expected:raise ValueError('Missing,duplicated or unexpected freshdevelopment replay')
  matrices[tag]={}
  for metric in ['regular_success','strict_success']:
   values=[[index[s,r][metric] for r in (0,1)] for s in seeds]
   if not all(type(x) is bool for row in values for x in row):raise ValueError('Success fields must be boolean')
   matrices[tag][metric]=np.asarray(values,dtype=float)
  for i,s in enumerate(seeds):
   if tag=='after':per_seed.append(dict(seed=s))
   per_seed[i][tag]=[dict(repeat=r,regular=index[s,r]['regular_success'],strict=index[s,r]['strict_success'],controls=index[s,r]['controls'],failure_reason=index[s,r]['failure_reason']) for r in (0,1)]
 rng=np.random.default_rng(bootstrap_seed);ids=rng.integers(16,size=(resamples,16));stats={}
 for metric in ['regular_success','strict_success']:
  means={tag:matrices[tag][metric].mean(1) for tag in matrices};delta=means['after']-means['before']
  result={}
  for tag,v in {**means,'paired_after_minus_before':delta}.items():
   draws=v[ids].mean(1);interval=np.quantile(draws,[.025,.975]).tolist();degenerate=bool(np.all(v==v[0]))
   result[tag]=dict(estimate=float(v.mean()),percentile95=interval,degenerate_observed_clusters=degenerate,interval_caution='No between-condition variability observed; a degenerate empirical interval is not certainty about unseen conditions.' if degenerate else None)
  result['per_repeat']={tag:[dict(successes=int(matrices[tag][metric][:,r].sum()),n=16) for r in (0,1)] for tag in matrices}
  result['paired_seed_directions']=dict(after_better=int((delta>0).sum()),same=int((delta==0).sum()),before_better=int((delta<0).sum()))
  stats[metric]=result
 return dict(independent_conditions=16,physical_replays_per_condition=2,training_seeds_per_arm=1,bootstrap_seed=bootstrap_seed,resamples=resamples,resampling='Uniform seed-cluster resampling,keepingbothreplaysandbotharms together.',interpretation='Descriptive paired percentile intervals for one task and one trained policy per arm. They do not establish generalization over tasks or training seeds,or full A1/G1.',statistics=stats,per_condition=per_seed,full_A1_complete=False)
