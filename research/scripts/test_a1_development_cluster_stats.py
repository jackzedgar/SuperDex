import unittest,copy
from a1_development_cluster_stats import paired_development_stats
from a1_pooled_shared_protocol import summarize_development
class ClusterStatsTests(unittest.TestCase):
 tasks=[dict(task_id=f't{i}',source_family=f'f{i//5}') for i in range(40)];seeds=[1,2,3,4]
 def data(self,positive,tag):
  rows=[dict(task=t['task_id'],seed=s,regular_success=i<positive,strict_success=False) for i,t in enumerate(self.tasks) for s in self.seeds]
  return dict(summarize_development(rows,[t['task_id'] for t in self.tasks],self.seeds),policy_sha256=tag)
 def test_paired_zero_and_four_seed_clusters(self):
  a=self.data(5,'a');d=paired_development_stats([a,a],[a,a],self.tasks,self.seeds,1000);self.assertEqual(d['shared_randomization_seeds'],4);self.assertEqual(d['source_families'],8);self.assertEqual(d['statistics']['regular_success']['paired_difference']['descriptive_percentile95'],[0,0]);self.assertTrue(d['statistics']['regular_success']['paired_difference']['degenerate_observed_resampling'])
 def test_one_family_gain_and_order_invariance(self):
  a=self.data(5,'a');b=self.data(0,'b');d=paired_development_stats([a,a],[b,b],self.tasks,self.seeds,1000);self.assertEqual(d['statistics']['regular_success']['paired_difference']['estimate'],.125);a=copy.deepcopy(a);a['all_conditions'].reverse();self.assertEqual(d,paired_development_stats([a,a],[b,b],self.tasks,self.seeds,1000))
 def test_duplicate_condition_rejected(self):
  a=self.data(5,'a');b=self.data(0,'b');a['all_conditions'][-1]=a['all_conditions'][0]
  with self.assertRaises(AssertionError):paired_development_stats([a,a],[b,b],self.tasks,self.seeds,1000)
 def test_unmatched_replay_policy_rejected(self):
  a=self.data(5,'a');b=self.data(0,'b')
  with self.assertRaises(AssertionError):paired_development_stats([a,b],[b,b],self.tasks,self.seeds,1000)
if __name__=='__main__':unittest.main()
