import copy,unittest
from a1_replicated_collector_qualification import qualify_replicated_development,ExcludingDevelopmentSeedRNG
from a1_pooled_shared_protocol import summarize_development

class QualificationTests(unittest.TestCase):
 tasks=[f't{i}' for i in range(40)];seeds=[280046,280047,280048,280049]
 def row(self,n):
  rows=[dict(task=t,seed=s,regular_success=i*4+j<n,strict_success=False) for i,t in enumerate(self.tasks) for j,s in enumerate(self.seeds)]
  return dict(summarize_development(rows,self.tasks,self.seeds),policy_sha256='fixed',updates=120,controls=2956459)
 def check(self,replays):return qualify_replicated_development(replays,self.tasks,self.seeds)
 def test_band_edges_are_preserved(self):self.assertEqual(self.check([self.row(24),self.row(48)])['eligible_qualities'],['20'])
 def test_one_favorable_replay_is_insufficient(self):self.assertEqual(self.check([self.row(24),self.row(23)])['eligible_qualities'],[])
 def test_duplicate_condition_rejected(self):
  a=self.row(25);a['all_conditions'][-1]=copy.deepcopy(a['all_conditions'][0])
  with self.assertRaises(AssertionError):self.check([a,self.row(25)])
 def test_mismatched_policy_rejected(self):
  a=self.row(25);a['policy_sha256']='different'
  with self.assertRaises(AssertionError):self.check([a,self.row(25)])
 def test_false_reported_rate_rejected(self):
  a=self.row(25);a['regular_success_rate']=.50
  with self.assertRaises(AssertionError):self.check([a,self.row(25)])
 def test_seed_exclusion_does_not_change_phase_draw(self):
  class RNG:
   def __init__(self):self.values=iter([9,280046,280049,77]);self.bit_generator=object()
   def integers(self,*args,**kw):return next(self.values)
  raw=RNG();rng=ExcludingDevelopmentSeedRNG(raw,[9,*self.seeds]);self.assertEqual(rng.integers(99),9);self.assertEqual(rng.integers(2**31),77);self.assertEqual(rng.rejections,2);self.assertIs(rng.bit_generator,raw.bit_generator)
if __name__=='__main__':unittest.main()
