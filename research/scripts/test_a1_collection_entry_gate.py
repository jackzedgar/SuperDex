"""CPU-only entry tests: synthetic fixtures never reach a real GPU or data writer."""
import copy,hashlib,json,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import torch
import collect_a1_episodes as entry
from a1_reference_training_protocol import reset_protocol
from a1_collection_protocol import FROZEN_COLLECTION_PROTOCOL
class ReachedValidatedGPUConstruction(Exception):pass
class EntryGateTests(unittest.TestCase):
 def fixture(self):
  protocol=reset_protocol(.5,True,281952)
  cfg=dict(phase0_probability=.5,original_memory_at_phase0=True,mixture_seed=281952,training_reset_protocol=protocol,reset_mode=protocol['reset_mode'],global_batch=2048,workers=1,development_seeds=[280046,280047,280048,280049],smoke=False,updates=240,development_milestones=[0,120,240],development_replays=2,quality_passports_allowed=True,early_learning_stop=False)
  checkpoint=dict(formal=True,smoke=False,configuration=cfg)
  passport=dict(schema_version=3,collection_protocol=copy.deepcopy(FROZEN_COLLECTION_PROTOCOL),reset_mode='uniform_reference',training_reset_mode=cfg['reset_mode'],training_reset_protocol=copy.deepcopy(protocol),quality='20',status='DEVELOPMENT_BAND_REACHED',probe40_frozen=True,formal=True,task_ids=['CPU_ONLY_SYNTHETIC_FIXTURE'])
  return checkpoint,passport
 def invoke(self,worlds,checkpoint,passport,expected):
  with tempfile.TemporaryDirectory(prefix='cpu_collection_gate_',dir=entry.RUN) as directory:
   root=Path(directory);cp=root/'fixture_not_a_policy.pt';cp.write_bytes(b'CPU ONLY INVALID POLICY BYTES')
   pp=dict(passport,checkpoint_sha256=hashlib.sha256(cp.read_bytes()).hexdigest());path=root/'fixture_not_a_quality_passport.json';path.write_text(json.dumps(pp))
   argv=['collect_a1_episodes.py','--task','CPU_ONLY_SYNTHETIC_FIXTURE','--checkpoint',str(cp),'--quality','20','--controls','1','--output',str(root/'no_data_may_be_written'),'--passport',str(path),'--independent-worlds',str(worlds)]
   with patch.object(sys,'argv',argv),patch.object(entry.torch,'load',return_value=checkpoint) as loader,patch.object(entry,'A1Env',side_effect=ReachedValidatedGPUConstruction) as env,patch.object(entry,'CollectorPolicy',side_effect=ReachedValidatedGPUConstruction) as policy:
    with self.assertRaises(expected):entry.main()
    loader.assert_called_once_with(cp,map_location='cpu',weights_only=False)
    if expected is AssertionError:env.assert_not_called();policy.assert_not_called()
    elif worlds==1:env.assert_called_once();policy.assert_not_called()
    else:env.assert_not_called();policy.assert_called_once()
   self.assertFalse((root/'no_data_may_be_written').exists());self.assertFalse(torch.cuda.is_initialized())
 def test_invalid_mixed_training_metadata_rejected_before_both_GPU_paths(self):
  for worlds in [1,8]:
   checkpoint,passport=self.fixture();passport['training_reset_protocol']['original_memory_at_phase0']=False
   self.invoke(worlds,checkpoint,passport,AssertionError)
 def test_smoke_checkpoint_cannot_be_promoted_by_passport_flag(self):
  for worlds in [1,8]:
   checkpoint,passport=self.fixture();checkpoint['formal']=False;checkpoint['smoke']=True
   self.invoke(worlds,checkpoint,passport,AssertionError)
 def test_valid_metadata_reaches_both_execution_paths_without_actual_GPU_or_data(self):
  for worlds in [1,8]:
   checkpoint,passport=self.fixture();self.invoke(worlds,checkpoint,passport,ReachedValidatedGPUConstruction)
if __name__=='__main__':unittest.main()
