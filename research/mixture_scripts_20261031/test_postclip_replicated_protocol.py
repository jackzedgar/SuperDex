import unittest
from a1_postclip_replicated_protocol import validate_initializer,schedule,paired_gate
class Tests(unittest.TestCase):
 def test_schedule_counts_and_no_duplicate_independent_claim(self):
  s=schedule([1,2,3,4],list(range(10,26)));self.assertEqual(len(s),36);self.assertEqual(len({x['seed'] for x in s}),20)
  with self.assertRaises(AssertionError):schedule([10,2,3,4],list(range(10,26)))
 def test_both_repeats_must_pass_and_missing_fails(self):
  fresh=list(range(10,26));s=schedule([1,2,3,4],fresh)
  def rows(n):return [dict(seed=x['seed'],repeat=x['repeat'],evaluation_set=x['set'],regular_success=x['seed']<10+n,strict_success=False) for x in s]
  a,b=rows(8),rows(4);self.assertTrue(paired_gate(a,b,fresh)['local_gate_passed'])
  self.assertFalse(paired_gate(a[:-1],b,fresh)['local_gate_passed'])
  a[-16]['regular_success']=False;self.assertFalse(paired_gate(a,b,fresh)['local_gate_passed'])
 def test_failed_retention_never_relabeled_pass(self):
  s=dict(gate_passed=False,regular=2,n=3,controls=[98]*3,network_updates=0,all_weights_unchanged=True)
  a=dict(status='RETENTION_GATE_FAILED_NO_PPO',CPU_same_function_verified_on_all_recorded_inputs=True,records=[dict(exact_CPU_action_equality=True,max_recorded_action_reconstruction_error=1e-6)]*9,gate_reinterpreted_as_pass=False)
  self.assertIn('VARIABILITY',validate_initializer(s,a));a['gate_reinterpreted_as_pass']=True
  with self.assertRaises(AssertionError):validate_initializer(s,a)
if __name__=='__main__':unittest.main()
