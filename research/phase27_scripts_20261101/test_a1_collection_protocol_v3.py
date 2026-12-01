import copy,unittest
from a1_reference_training_protocol import reset_protocol
from a1_collection_protocol_v3 import formal_collection_reset_mode,FROZEN_COLLECTION_PROTOCOL
class CollectionV3Tests(unittest.TestCase):
 def example(self,p=.5,original=True):
  protocol=reset_protocol(p,original,281952)
  cfg=dict(phase0_probability=p,original_memory_at_phase0=original,mixture_seed=281952,training_reset_protocol=protocol,reset_mode=protocol['reset_mode'],global_batch=2048,workers=1,development_seeds=[280046,280047,280048,280049],smoke=False,updates=240,development_milestones=[0,120,240],development_replays=2,quality_passports_allowed=True,early_learning_stop=False)
  passport=dict(schema_version=3,collection_protocol=copy.deepcopy(FROZEN_COLLECTION_PROTOCOL),reset_mode='uniform_reference',training_reset_mode=cfg['reset_mode'],training_reset_protocol=copy.deepcopy(protocol))
  return {'configuration':cfg},passport
 def test_all_three_training_arms_preserve_identical_collection(self):
  for p,original in [(0,False),(.5,False),(.5,True)]:
   checkpoint,passport=self.example(p,original);self.assertEqual(formal_collection_reset_mode(checkpoint,passport),'uniform_reference')
 def test_legacy_uniform_passport_remains_accepted(self):
  self.assertEqual(formal_collection_reset_mode({'configuration':{'reset_mode':'uniform_reference'}},{'reset_mode':'uniform_reference'}),'uniform_reference')
 def test_collection_physics_or_noise_cannot_be_changed(self):
  for key,value in [('reset_mode','formal_episode_start'),('reset_memory_mode','velocity_consistent'),('policy_noise_sigma',.2)]:
   checkpoint,passport=self.example();passport['collection_protocol'][key]=value
   with self.assertRaises(AssertionError):formal_collection_reset_mode(checkpoint,passport)
 def test_training_provenance_mismatch_and_smoke_rejected(self):
  checkpoint,passport=self.example();passport['training_reset_protocol']['original_memory_at_phase0']=False
  with self.assertRaises(AssertionError):formal_collection_reset_mode(checkpoint,passport)
  checkpoint,passport=self.example();checkpoint['configuration']['smoke']=True
  with self.assertRaises(AssertionError):formal_collection_reset_mode(checkpoint,passport)
 def test_mixture_cannot_use_legacy_uniform_label(self):
  checkpoint,passport=self.example();passport['schema_version']=1
  with self.assertRaises(AssertionError):formal_collection_reset_mode(checkpoint,passport)
if __name__=='__main__':unittest.main()
