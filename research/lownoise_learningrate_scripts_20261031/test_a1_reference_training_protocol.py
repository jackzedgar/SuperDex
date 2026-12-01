import unittest
from a1_reference_training_protocol import group_index,reset_protocol,validate_configuration
class ReferenceTrainingProtocolTests(unittest.TestCase):
 def test_each_complete_cycle_balances_all40tasks(self):
  counts=[0]*40
  for i in range(240):
   for task in range(8*group_index(i),8*(group_index(i)+1)):counts[task]+=256
   if (i+1)%30==0:self.assertEqual(set(counts),{(i+1)*2048//40})
 def test_group_boundary_and_invalid_iteration(self):
  self.assertEqual([group_index(i) for i in [0,5,6,29,30]],[0,0,1,4,0])
  for i in [-1,.5]:
   with self.assertRaises(ValueError):group_index(i)
 def test_three_truthful_distinct_reset_protocols(self):
  a=reset_protocol(0,False,1);b=reset_protocol(.5,False,1);c=reset_protocol(.5,True,1)
  self.assertEqual(a['reset_mode'],'uniform_reference');self.assertEqual(b['reset_mode'],'phase0_reference_mixture');self.assertEqual(c['reset_mode'],'phase0_reference_mixture')
  self.assertFalse(b['original_memory_at_phase0']);self.assertTrue(c['original_memory_at_phase0'])
 def test_unregistered_and_ambiguous_parameters_rejected(self):
  for p,orig,seed in [(.7,False,1),(0,True,1),(.5,1,1),(.5,True,-1)]:
   with self.assertRaises(ValueError):reset_protocol(p,orig,seed)
 def test_fixed_endpoint_and_smoke_cannot_be_mislabeled(self):
  r=reset_protocol(.5,True,4)
  c=dict(phase0_probability=.5,original_memory_at_phase0=True,mixture_seed=4,training_reset_protocol=r,reset_mode=r['reset_mode'],global_batch=2048,workers=1,development_seeds=[280046,280047,280048,280049],smoke=True,updates=30,development_milestones=[30],development_replays=1,quality_passports_allowed=False,early_learning_stop=False)
  validate_configuration(c)
  for key,value in [('quality_passports_allowed',True),('early_learning_stop',True),('reset_mode','uniform_reference'),('updates',29)]:
   with self.assertRaises(AssertionError):validate_configuration(dict(c,**{key:value}))
if __name__=='__main__':unittest.main()
