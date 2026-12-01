"""Exploratory privileged collector; not the deployable original A1 actor."""
import torch
from torch import nn
from a1_exact_feedback_policy import ExactFeedbackPolicy

def context_from_value(value):
 assert value.shape[-1]==1665
 return value[...,1337:1613]

class ContextFeedbackPolicy(ExactFeedbackPolicy):
 def __init__(self,parent_state,knots,arm,stats,seed=280055):
  super().__init__(parent_state,knots,arm,seed)
  self.context_projection=nn.Linear(276,128,bias=False)
  nn.init.zeros_(self.context_projection.weight)
  self.register_buffer('context_mean',torch.tensor(stats['mean'],dtype=torch.float32))
  self.register_buffer('context_scale',torch.tensor(stats['scale'],dtype=torch.float32))
  assert self.context_mean.shape==self.context_scale.shape==(276,)
  assert torch.isfinite(self.context_mean).all() and torch.isfinite(self.context_scale).all() and (self.context_scale>0).all()
 def normalized_context(self,context):
  assert context.shape[-1]==276
  return ((context-self.context_mean)/self.context_scale).clamp(-5,5)
 def components(self,obs,goal,phase,context):
  z=torch.tanh(self.base.encoder(goal));x=torch.cat([z,obs],-1)
  base=torch.tanh(self.base.decoder(x))
  hidden=self.residual[0](x)+self.context_projection(self.normalized_context(context))
  res=.1*torch.tanh(self.residual[1:](hidden))
  return base,self.phase_bias(phase),res
 def distribution(self,obs,goal,phase,context):
  base,bias,res=self.components(obs,goal,phase,context)
  return torch.distributions.Normal((base+bias+res).clamp(-1,1),self.fixed_std.expand_as(base),validate_args=False)
 def act(self,obs,goal,value_input,mask,phase):
  d=self.distribution(obs,goal,phase,context_from_value(value_input));a=d.mean+d.stddev*torch.randn_like(d.mean);active=mask.repeat_interleave(26,-1)
  return a*active,(d.log_prob(a)*active).sum(-1),self.value(value_input)
