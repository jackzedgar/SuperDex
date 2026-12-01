import unittest
from a1_pooled_shared_protocol import validate_packet_metadata,summarize_development,checkpoint_commit_matches
class Tests(unittest.TestCase):
 def test_stale_policy_and_wrong_group_rejected(self):
  groups=[[dict(task_id=f'{g}-{i}') for i in range(8)] for g in range(5)]
  p=dict(iteration=0,rank=0,controls=688,policy_sha256='same',group=0,task_ids=[x['task_id'] for x in groups[0]],behavior_logprob_max_error=0.)
  self.assertTrue(validate_packet_metadata(p,0,0,'same',groups))
  with self.assertRaises(AssertionError):validate_packet_metadata(p,0,0,'newpolicy',groups)
  p['group']=1
  with self.assertRaises(AssertionError):validate_packet_metadata(p,0,0,'same',groups)
 def test_missing_or_duplicate_development_condition_rejected(self):
  tasks=[str(i) for i in range(40)];seeds=list(range(4));rows=[dict(task=t,seed=s,regular_success=False,strict_success=False) for t in tasks for s in seeds]
  self.assertEqual(summarize_development(rows,tasks,seeds)['n'],160)
  with self.assertRaises(AssertionError):summarize_development(rows[:-1],tasks,seeds)
  with self.assertRaises(AssertionError):summarize_development(rows[:-1]+[rows[0]],tasks,seeds)
 def test_checkpoint_needs_matching_committed_marker(self):
  cp=dict(new_updates=3,controls=10000);marker=dict(cp,checkpoint_sha256='good')
  self.assertTrue(checkpoint_commit_matches(cp,marker,'good'))
  self.assertFalse(checkpoint_commit_matches(cp,None,'good'));self.assertFalse(checkpoint_commit_matches(cp,marker,'wrong'))
  self.assertFalse(checkpoint_commit_matches(dict(new_updates=4,controls=12048),marker,'good'))
if __name__=='__main__':unittest.main()
