"""Candidate training reset mixture over independent original A1 worlds.

This module does not alter the evaluation environment, physics, actor inputs,
reward or success thresholds. It has not yet passed a GPU integration probe.
"""
import copy
import numpy as np
import torch
import warp as wp
from a1_multitask_original_pool import MultiTaskOriginalPool
from a1_reset_memory import apply_velocity_reset_memory
from a1_reference_reset_schedule import draw_reference_reset,tag_episode_from_reset

class ReferenceMixturePool(MultiTaskOriginalPool):
 def __init__(self,task_paths,policy,parent_worker_rng,*,phase0_probability,
              original_memory_at_phase0,mixture_seed,excluded_seeds,validate=False):
  if not 0<=phase0_probability<=1:raise ValueError('Invalid phase0 probability')
  self.phase0_probability=float(phase0_probability)
  self.original_memory_at_phase0=bool(original_memory_at_phase0)
  self.mixture_seed=int(mixture_seed);self.excluded_seeds=frozenset(excluded_seeds)
  self.mixture_rngs={};self.episode_reset_index={}
  super().__init__(task_paths,policy,parent_worker_rng,validate=validate)

 @torch.no_grad()
 def reset_lane(self,i):
  e=self.envs[i]
  if i not in self.mixture_rngs:
   self.mixture_rngs[i]=np.random.default_rng(np.random.SeedSequence([self.mixture_seed,int(self.lane_seeds[i]),i]))
  draw=draw_reference_reset(self.rngs[i],self.mixture_rngs[i],e.task.length,
                           self.phase0_probability,self.original_memory_at_phase0,self.excluded_seeds)
  self.stream.synchronize();others=[k for k in range(self.n) if k!=i]
  if self.validate:
   prior=[self.state_history[others].clone(),self.action_history[others].clone(),self.context[others].clone(),self.phase[others].clone()]
  with torch.cuda.stream(e.torch_stream):
   wp.set_stream(e.stream);e.reset(draw['phase'],seed=draw['seed'],randomize=True)
   if draw['memory']=='velocity_consistent':apply_velocity_reset_memory(e)
   else:
    assert draw['phase']==0
    w=e._world(e.qpos[:,:e.task.nu])
    assert torch.equal(e.ctrl,e.qpos[:,:e.task.nu])
    assert torch.equal(e.history,w[:,:,None].expand(-1,-1,3,-1))
    assert torch.equal(e.servo,w[:,:,:6])
  self.stream.wait_stream(e.torch_stream)
  with torch.cuda.stream(self.stream):
   self.state_history[i:i+1].copy_(e.state()[:,None].expand(-1,3,-1));self.action_history[i].zero_()
   self.context[i:i+1].copy_(e.context);self.phase[i:i+1].copy_(e.phase);self.last_action[i].zero_()
   if self.validate:
    actual=[self.state_history[others],self.action_history[others],self.context[others],self.phase[others]]
    assert all(torch.equal(a,b) for a,b in zip(prior,actual));self.audit['reset_isolation_checks']+=1
  self.ep_ids[i]+=1;self.ep_returns[i]=0.;self.ep_controls[i]=0
  record=dict(lane=i,episode_id=self.ep_ids[i],task=e.task.meta['task_id'],phase=draw['phase'],seed=draw['seed'],
              reset_mode='uniform_reference' if self.phase0_probability==0 else 'phase0_reference_mixture',
              training_memory=draw['memory'],phase0_probability=self.phase0_probability,
              forced_phase0=draw['forced_phase0'],uniform_phase=draw['uniform_phase'],seed_rejections=draw['seed_rejections'])
  assert e.context_record['seed']==record['seed'] and int(e.phase)==record['phase']
  self.reset_records.append(record);self.episode_reset_index[(i,self.ep_ids[i])]=record

 @torch.no_grad()
 def rollout(self,n=2048,should_stop=lambda:False):
  first=len(self.episodes)
  try:return super().rollout(n,should_stop)
  finally:
   for j in range(first,len(self.episodes)):
    ep=self.episodes[j]
    self.episodes[j]=tag_episode_from_reset(ep,self.episode_reset_index[(ep['lane'],ep['episode_id'])])

 def rng_state(self):
  return dict(super().rng_state(),mixture_seed=self.mixture_seed,
              mixture_lanes={str(i):copy.deepcopy(r.bit_generator.state) for i,r in self.mixture_rngs.items()})
