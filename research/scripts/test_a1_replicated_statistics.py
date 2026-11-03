import unittest
from a1_replicated_statistics import paired_development_statistics
class Tests(unittest.TestCase):
 def rows(self,success):
  return [dict(seed=s,repeat=r,evaluation_set='fresh',regular_success=bool(success(s,r)),strict_success=False,controls=98,failure_reason=0) for s in range(16) for r in range(2)]
 def calc(self,a,b):return paired_development_statistics(a,b,list(range(16)),resamples=2000)
 def test_pairing_and_duplicate_replay_not_independent(self):
  a=self.rows(lambda s,r:s<8);x=self.calc(a,list(reversed(a)))
  self.assertEqual(x['independent_conditions'],16);self.assertEqual(x['physical_replays_per_condition'],2)
  self.assertEqual(x['statistics']['regular_success']['paired_after_minus_before']['percentile95'],[0.,0.])
 def test_direction_and_all_zero_caution(self):
  x=self.calc(self.rows(lambda s,r:True),self.rows(lambda s,r:False))
  self.assertEqual(x['statistics']['regular_success']['paired_after_minus_before']['estimate'],1.)
  self.assertTrue(x['statistics']['strict_success']['after']['degenerate_observed_clusters'])
  self.assertIsNotNone(x['statistics']['strict_success']['after']['interval_caution'])
 def test_missing_and_duplicate_replay_rejected(self):
  a=self.rows(lambda s,r:s<8)
  with self.assertRaises(ValueError):self.calc(a[:-1],a)
  with self.assertRaises(ValueError):self.calc(a[:-1]+[a[0]],a)
 def test_replay_means_preserved_and_deterministic(self):
  a=self.rows(lambda s,r:r==0);b=self.rows(lambda s,r:False);x=self.calc(a,b)
  self.assertEqual(x['statistics']['regular_success']['after']['estimate'],.5);self.assertEqual(x,self.calc(a,b))
if __name__=='__main__':unittest.main()
