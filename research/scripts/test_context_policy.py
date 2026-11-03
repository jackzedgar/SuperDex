import unittest
import numpy as np
import torch
from a1_policy import CollectorPolicy
from a1_exact_feedback_policy import ExactFeedbackPolicy
from a1_context_policy import ContextFeedbackPolicy,context_from_value

torch.set_num_threads(1)
class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.parent=CollectorPolicy(280043).state_dict()
  cls.knots=np.random.default_rng(2).normal(0,.1,(4,52)).astype(np.float32)
 def make(self):return ContextFeedbackPolicy(self.parent,self.knots,'candidate',dict(mean=[0]*276,scale=[1]*276))
 def test_zero_projection_equivalence_and_frozen_actor(self):
  a=self.make();b=ExactFeedbackPolicy(self.parent,self.knots,'candidate')
  with torch.no_grad():
   a.residual[-1].weight.normal_(0,.03);b.residual.load_state_dict(a.residual.state_dict())
  obs=torch.randn(4,546,requires_grad=True);g=torch.randn(4,1000);ph=torch.tensor([0,5,55,97]);c=torch.randn(4,276)
  x=a.distribution(obs,g,ph,c).mean;y=b.distribution(obs,g,ph).mean
  self.assertTrue(torch.equal(x,y))
  self.assertTrue(torch.equal(torch.autograd.grad(x.sum(),obs,retain_graph=True)[0],torch.autograd.grad(y.sum(),obs)[0]))
  self.assertTrue(a.frozen_actor_unchanged(self.parent))
 def test_context_order_mask_alignment_and_gradient(self):
  a=self.make();o=torch.randn(4,546);g=torch.randn(4,1000);p=torch.tensor([0,2,20,97]);c=torch.randn(4,276)
  value=torch.zeros(4,1665);value[:,1337:1613]=c
  self.assertTrue(torch.equal(context_from_value(value),c))
  with torch.no_grad():a.residual[-1].weight.normal_(0,.03);a.context_projection.weight.normal_(0,.01)
  x=a.distribution(o,g,p,c).mean;order=torch.tensor([2,0,3,1])
  self.assertTrue(torch.allclose(x[order],a.distribution(o[order],g[order],p[order],c[order]).mean,atol=1e-6))
  self.assertGreater(float((x-a.distribution(o,g,p,c.flip(0)).mean).abs().max()),1e-6)
  x.sum().backward();self.assertGreater(float(a.context_projection.weight.grad.abs().max()),0)
  self.assertTrue(all(v.grad is None for n,v in a.base.named_parameters() if not n.startswith('critic.')))
 def test_finite_normalization_bounds_and_trainable_set(self):
  a=self.make();c=torch.full((2,276),1e20)
  self.assertTrue(torch.equal(a.normalized_context(c),torch.full_like(c,5)))
  trainable=[n for n,p in a.named_parameters() if p.requires_grad]
  self.assertTrue(all(n.startswith(('base.critic.','residual.','context_projection.')) for n in trainable))
  self.assertTrue(torch.equal(a.fixed_std,torch.full((52,),.03)))
if __name__=='__main__':unittest.main()
