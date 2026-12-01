import unittest,types
import numpy as np,torch
from a1_policy import CollectorPolicy
from a1_exact_feedback_policy import ExactFeedbackPolicy
from a1_postclip_policy import PostClipFeedbackPolicy
torch.set_num_threads(1)
class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.parent=CollectorPolicy(280043).state_dict();cls.knots=np.random.default_rng(9).uniform(-2,2,(4,52)).astype(np.float32)
 def make(self,placement):return PostClipFeedbackPolicy(self.parent,self.knots,'candidate',placement)
 def test_identical_initial_action_and_all_weights(self):
  a=self.make('after');b=self.make('before');original=ExactFeedbackPolicy(self.parent,self.knots,'candidate')
  o=torch.randn(98,546);g=torch.randn(98,1000);p=torch.arange(98)
  self.assertTrue(torch.equal(a.distribution(o,g,p).mean,b.distribution(o,g,p).mean))
  self.assertTrue(torch.equal(b.distribution(o,g,p).mean,original.distribution(o,g,p).mean))
  self.assertTrue(all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items()))
 def test_inward_residual_reachable_after_teacher_clamp(self):
  def toy(placement,value):
   m=PostClipFeedbackPolicy.__new__(PostClipFeedbackPolicy);torch.nn.Module.__init__(m);m.placement=placement;m.fixed_std=torch.full((52,),.03)
   m.delta=torch.nn.Parameter(torch.tensor(value))
   m.components=types.MethodType(lambda self,o,g,p:(torch.full((1,52),.5),torch.ones(1,52),(.1*torch.tanh(self.delta)).expand(1,52)),m)
   return m
  a=toy('after',-.2);b=toy('before',-.2);x=a.distribution(None,None,None).mean;y=b.distribution(None,None,None).mean
  self.assertTrue((x<1).all());self.assertTrue((y==1).all());x.sum().backward();y.sum().backward()
  self.assertGreater(float(a.delta.grad),0);self.assertEqual(float(b.delta.grad),0)
  # At zero output, physical mean is identical, and inward descent is available.
  a=toy('after',0.);b=toy('before',0.);self.assertTrue(torch.equal(a.distribution(None,None,None).mean,b.distribution(None,None,None).mean))
  a.distribution(None,None,None).mean.sum().backward();b.distribution(None,None,None).mean.sum().backward()
  self.assertGreater(float(a.delta.grad),0);self.assertEqual(float(b.delta.grad),0)
 def test_original_limits_and_no_privileged_inputs(self):
  a=self.make('after');o=torch.randn(4,546);g=torch.randn(4,1000);p=torch.tensor([0,7,55,97])
  with torch.no_grad():a.residual[-1].weight.normal_(0,1)
  d=a.distribution(o,g,p);self.assertLessEqual(float(d.mean.abs().max()),1)
  self.assertLessEqual(float(a.components(o,g,p)[2].abs().max()),.100001)
  d.mean.sum().backward();self.assertTrue(a.frozen_actor_unchanged(self.parent))
  self.assertTrue(all(v.grad is None for n,v in a.base.named_parameters() if not n.startswith('critic.')))
  self.assertFalse(any('context' in n for n in a.state_dict()))
if __name__=='__main__':unittest.main()
