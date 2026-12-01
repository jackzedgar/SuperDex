import copy,json,unittest
from pathlib import Path
from a1_lownoise_learningrate_configuration import validate_configuration
class LearningRateConfigurationTests(unittest.TestCase):
 def setUp(self):self.c=json.loads((Path(__file__).resolve().parents[1]/'configs/a1_reference_lownoise_learningrate_lr1e5_20261031.json').read_text())
 def test_registered_configuration_is_accepted_without_mutation(self):
  before=copy.deepcopy(self.c);validate_configuration(self.c);self.assertEqual(self.c,before)
 def test_other_learning_rates_or_candidates_rejected(self):
  for k,v in [('learning_rate',3e-5),('learning_rate',float('nan')),('learning_rate_candidate','other'),('run','unregistered')]:
   c=copy.deepcopy(self.c);c[k]=v
   with self.assertRaises(AssertionError):validate_configuration(c)
 def test_noise_and_random_seeds_match_control(self):
  for k,v in [('initial_noise_sigma',None),('continuation_candidate','original_noise'),('action_seed',282200),('reset_seed',282201),('mixture_seed',282202)]:
   c=copy.deepcopy(self.c);c[k]=v
   with self.assertRaises(AssertionError):validate_configuration(c)
 def test_exposure_and_development_schedule_preserved(self):
  for k,v in [('global_batch',4096),('workers',2),('updates',120),('development_milestones',[0,240]),('development_replays',1),('quality_passports_allowed',False)]:
   c=copy.deepcopy(self.c);c[k]=v
   with self.assertRaises(AssertionError):validate_configuration(c)
 def test_adaptive_stop_or_larger_process_bound_rejected(self):
  for k,v in [('early_learning_stop',True),('internal_limit_seconds',12601)]:
   c=copy.deepcopy(self.c);c[k]=v
   with self.assertRaises(AssertionError):validate_configuration(c)
if __name__=='__main__':unittest.main()
