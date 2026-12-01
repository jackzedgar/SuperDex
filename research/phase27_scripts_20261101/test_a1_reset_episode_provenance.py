import unittest
from a1_reference_reset_schedule import tag_episode_from_reset

class ResetEpisodeProvenanceTests(unittest.TestCase):
 def setUp(self):
  self.ep=dict(lane=1,episode_id=4,task='test',seed=71,start_phase=0,reset_mode='uniform_reference',reset_memory_mode='velocity_consistent',controls=19)
  self.reset=dict(lane=1,episode_id=4,task='test',seed=71,phase=0,reset_mode='phase0_reference_mixture',training_memory='original',phase0_probability=.5,forced_phase0=True,uniform_phase=17)
 def test_original_memory_replaces_inherited_label_without_changing_measurements(self):
  result=tag_episode_from_reset(self.ep,self.reset)
  self.assertEqual(result['reset_memory_mode'],'original');self.assertEqual(result['reset_mode'],'phase0_reference_mixture')
  self.assertEqual(result['controls'],19);self.assertTrue(result['forced_phase0'])
  self.assertEqual(self.ep['reset_memory_mode'],'velocity_consistent')
 def test_every_identity_field_and_start_phase_are_checked(self):
  for key in ['lane','episode_id','task','seed','phase']:
   bad=dict(self.reset);bad[key]='mismatch'
   with self.assertRaises(ValueError):tag_episode_from_reset(self.ep,bad)
 def test_natural_phase0_in_the_mixture_retains_actual_metadata(self):
  result=tag_episode_from_reset(self.ep,dict(self.reset,forced_phase0=False,uniform_phase=0))
  self.assertFalse(result['forced_phase0']);self.assertEqual(result['reset_memory_mode'],'original')
if __name__=='__main__':unittest.main()
