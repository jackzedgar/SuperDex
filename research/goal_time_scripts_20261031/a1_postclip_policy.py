"""Original observation-only residual, with explicit teacher-clamp placement."""
import torch
from a1_exact_feedback_policy import ExactFeedbackPolicy

class PostClipFeedbackPolicy(ExactFeedbackPolicy):
 def __init__(self,parent_state,knots,arm,placement,seed=280055):
  super().__init__(parent_state,knots,arm,seed)
  assert placement in ('before','after');self.placement=placement
 def distribution(self,obs,goal,phase):
  base,bias,res=self.components(obs,goal,phase)
  teacher=base+bias
  if self.placement=='after':teacher=teacher.clamp(-1,1)
  mean=(teacher+res).clamp(-1,1)
  return torch.distributions.Normal(mean,self.fixed_std.expand_as(mean),validate_args=False)
