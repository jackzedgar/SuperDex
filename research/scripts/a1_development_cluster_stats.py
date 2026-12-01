"""Descriptive paired resampling across source-family and shared seed axes."""
import numpy as np
from a1_pooled_shared_protocol import summarize_development

def paired_development_stats(current,baseline,tasks,seeds,resamples=10000,bootstrap_seed=281812):
 assert len(current)==len(baseline)==2
 ids=[t['task_id'] for t in tasks];families=sorted({t['source_family'] for t in tasks});family_of={t['task_id']:t['source_family'] for t in tasks}
 for group in [current,baseline]:
  assert group[0]['policy_sha256']==group[1]['policy_sha256']
  for d in group:
   check=summarize_development(d['all_conditions'],ids,seeds);assert check['regular_success_rate']==d['regular_success_rate'] and check['strict_success_rate']==d['strict_success_rate']
 maps=[[{(r['task'],r['seed']):r for r in d['all_conditions']} for d in group] for group in [current,baseline]]
 cells=np.zeros((len(families),len(seeds)));values={metric:np.zeros((2,len(families),len(seeds))) for metric in ['regular_success','strict_success']}
 for task in ids:
  fi=families.index(family_of[task])
  for si,seed in enumerate(seeds):
   cells[fi,si]+=2
   for condition in range(2):
    for metric,v in values.items():v[condition,fi,si]+=sum(m[(task,seed)][metric] for m in maps[condition])
 rng=np.random.default_rng(bootstrap_seed);family_draws=rng.integers(len(families),size=(resamples,len(families)));seed_draws=rng.integers(len(seeds),size=(resamples,len(seeds)));denom=cells[family_draws[:,:,None],seed_draws[:,None,:]].sum((1,2));result={}
 for metric,v in values.items():
  sampled=[v[k][family_draws[:,:,None],seed_draws[:,None,:]].sum((1,2))/denom for k in range(2)];estimates=[float(v[k].sum()/cells.sum()) for k in range(2)];stats={}
  for name,estimate,draws in [('current',estimates[0],sampled[0]),('baseline',estimates[1],sampled[1]),('paired_difference',estimates[0]-estimates[1],sampled[0]-sampled[1])]:
   stats[name]=dict(estimate=estimate,descriptive_percentile95=np.quantile(draws,[.025,.975]).tolist(),degenerate_observed_resampling=bool(np.ptp(draws)==0))
  stats['per_replay_counts']={name:[sum(row[metric] for row in d['all_conditions']) for d in group] for name,group in [('current',current),('baseline',baseline)]};result[metric]=stats
 return dict(source_families=len(families),shared_randomization_seeds=len(seeds),unique_task_seed_combinations=160,physical_replays_per_combination=2,physical_episodes_per_checkpoint=320,resamples=resamples,bootstrap_seed=bootstrap_seed,statistics=result,interpretation='Descriptivepairedsensitivity:resamplesource-familyandsharedseedaxesindependently,keepalltasksandbothphysicalreplaysinsideeachselectedcell. Onlyfoursharedseedsandonesharedpolicytrainingseed;theseintervalsdonotestablishunseen-conditioncoverageorgeneralization.160task-seedcombinationsarenot160iidexperimentalunits. Adegenerateempiricalintervalisnotcertaintyaboutnewconditions.')
