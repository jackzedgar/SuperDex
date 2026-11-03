"""Isolated goal-time interface prototype; never imported by active experiments.

The extra goal scalar is remaining control steps / 1000. This is invertible on
the original task range and is appended after the legacy feature clipping.
"""
import copy
import torch
from torch import nn
import a1_policy_legacy as legacy

OBS_DIM=legacy.OBS_DIM
LEGACY_GOAL_DIM=legacy.GOAL_DIM
GOAL_DIM=LEGACY_GOAL_DIM+1
VALUE_DIM=legacy.VALUE_DIM+1
VALUE_TIME_INDEX=337+LEGACY_GOAL_DIM
TIME_SCALE=1000.0
INTERFACE_VERSION='goal_remaining_steps_v2_matched_mask'
_TIME_MODE=None

def set_time_mode(mode):
 global _TIME_MODE
 assert mode in ('remaining','masked')
 assert _TIME_MODE is None or _TIME_MODE==mode,'Do not change a captured policy interface'
 _TIME_MODE=mode

def time_scalar(length,phase,dtype):
 assert _TIME_MODE is not None,'Configure interface before building policy graphs'
 remaining=(length-1-phase).clamp_min(0).to(dtype)/TIME_SCALE
 return torch.zeros_like(remaining) if _TIME_MODE=='masked' else remaining

def policy_inputs(task,state_history,action_history,phase):
 obs,goal=legacy.policy_inputs(task,state_history,action_history,phase)
 length=task.length
 if isinstance(length,torch.Tensor):
  assert length.numel() in [1,phase.numel()]
  length=length.reshape(-1)
 remaining=time_scalar(length,phase,goal.dtype)
 return obs,torch.cat([goal,remaining[:,None]],-1)

def insert_zero_column(tensor,index):
 assert tensor.ndim==2 and 0<=index<=tensor.shape[1]
 return torch.cat([tensor[:,:index],torch.zeros_like(tensor[:,:1]),tensor[:,index:]],1)

def upgrade_legacy_state_dict(state):
 assert state['encoder.0.weight'].shape[1]==LEGACY_GOAL_DIM
 assert state['critic.0.weight'].shape[1]==legacy.VALUE_DIM
 result={k:v.clone() for k,v in state.items()}
 result['encoder.0.weight']=insert_zero_column(state['encoder.0.weight'],LEGACY_GOAL_DIM)
 result['critic.0.weight']=insert_zero_column(state['critic.0.weight'],VALUE_TIME_INDEX)
 return result

def upgrade_legacy_optimizer_state(optimizer_state,parameter_names):
 result=copy.deepcopy(optimizer_state)
 ids=[i for group in result['param_groups'] for i in group['params']]
 assert len(ids)==len(set(ids))==len(parameter_names)
 assert len(set(parameter_names))==len(parameter_names)
 for pid,name in zip(ids,parameter_names):
  if name not in ['encoder.0.weight','critic.0.weight']:continue
  columns=LEGACY_GOAL_DIM if name=='encoder.0.weight' else legacy.VALUE_DIM
  index=LEGACY_GOAL_DIM if name=='encoder.0.weight' else VALUE_TIME_INDEX
  for key,value in result['state'].get(pid,{}).items():
   if key in ['exp_avg','exp_avg_sq','max_exp_avg_sq']:
    assert value.ndim==2 and value.shape[1]==columns
    result['state'][pid][key]=insert_zero_column(value,index)
 return result

class CollectorPolicy(legacy.CollectorPolicy):
 def __init__(self,seed=280043):
  super().__init__(seed)
  for layers,index in [(self.encoder,LEGACY_GOAL_DIM),(self.critic,VALUE_TIME_INDEX)]:
   old=layers[0]
   new=nn.Linear(old.in_features+1,old.out_features,device=old.weight.device,dtype=old.weight.dtype)
   with torch.no_grad():
    new.weight.copy_(insert_zero_column(old.weight,index));new.bias.copy_(old.bias)
   layers[0]=new
