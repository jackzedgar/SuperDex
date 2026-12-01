"""Batch known references for policy inference; physical worlds remain separate."""
import torch

class LaneIndexedReference:
 def __init__(self,values):
  assert len(values)>0 and all(v.shape[1:]==values[0].shape[1:] and v.device==values[0].device for v in values)
  length=max(len(v) for v in values)
  self.values=torch.stack([torch.cat([v,v[-1:].expand(length-len(v),*v.shape[1:])]) for v in values])
  self.lanes=torch.arange(len(values),device=values[0].device)[:,None]
 def __getitem__(self,index):return self.values[self.lanes,index]

class PolicyTaskBatch:
 def __init__(self,tasks):
  assert len(tasks) in (8,40) and len({t.meta['task_id'] for t in tasks})==len(tasks)
  self.task_ids=[t.meta['task_id'] for t in tasks]
  self.mask=torch.cat([t.mask for t in tasks]);self.bps=torch.stack([t.bps for t in tasks]);self.length=torch.tensor([t.length for t in tasks],device=tasks[0].ref.device)[:,None]
  assert self.mask.shape==(len(tasks),2) and self.bps.shape[0]==len(tasks)
  self.ref=LaneIndexedReference([t.ref for t in tasks]);self.ref_sdf=LaneIndexedReference([t.ref_sdf for t in tasks])

def balanced_task_groups(manifest):
 rows=manifest['tasks'];strata=sorted({r['stratum'] for r in rows});assert len(rows)==40 and len(strata)==4 and len({r['task_id'] for r in rows})==40
 grouped={s:[r for r in rows if r['stratum']==s] for s in strata};assert all(len(v)==10 for v in grouped.values())
 return [[row for s in strata for row in grouped[s][2*g:2*g+2]] for g in range(5)]
