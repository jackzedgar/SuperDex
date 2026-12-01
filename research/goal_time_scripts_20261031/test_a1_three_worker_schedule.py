import unittest
from a1_three_worker_schedule import rollout_controls,group_index,at_block_start,at_cycle_end
class Tests(unittest.TestCase):
 def test_every_global_update_is_original2048(self):
  for i in range(300):
   c=[rollout_controls(i,r) for r in range(3)];self.assertEqual(sum(c),2048);self.assertTrue(all(x%8==0 for x in c))
 def test_each_cycle_exposes_every_task_equally(self):
  for cycle in range(10):
   per_group=[0]*5
   for i in range(cycle*30,(cycle+1)*30):
    for r in range(3):per_group[group_index(i,r)]+=rollout_controls(i,r)
   self.assertEqual(per_group,[12288]*5);self.assertEqual([x//8 for x in per_group],[1536]*5)
 def test_three_distinct_groups_and_stable_block(self):
  for b in range(10):
   expected=[group_index(6*b,r) for r in range(3)];self.assertEqual(len(set(expected)),3)
   for i in range(6*b,6*b+6):self.assertEqual([group_index(i,r) for r in range(3)],expected)
   self.assertTrue(at_block_start(6*b))
 def test_cycle_end_and_invalid_inputs(self):
  self.assertFalse(at_cycle_end(0));self.assertTrue(at_cycle_end(30));self.assertFalse(at_cycle_end(31))
  for fn in [rollout_controls,group_index]:
   with self.assertRaises(ValueError):fn(-1,0)
   with self.assertRaises(ValueError):fn(0,3)
if __name__=='__main__':unittest.main()
