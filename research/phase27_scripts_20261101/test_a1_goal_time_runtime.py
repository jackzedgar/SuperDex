import unittest,torch
from pathlib import Path
import a1_policy as P
class Tests(unittest.TestCase):
 def test_actual_parent_migration_and_parameter_order(self):
  root=Path(__file__).resolve().parents[1]
  cp=torch.load(root/'runs/a1_full_20261028/reference_PPO_phase0_velocity_20261031_001/checkpoint_final.pt',map_location='cpu',weights_only=False)
  old=P.legacy.CollectorPolicy(280043);old.load_state_dict(cp['policy']);new=P.CollectorPolicy(280043);new.load_state_dict(P.upgrade_legacy_state_dict(cp['policy']))
  self.assertEqual([n for n,_ in old.named_parameters()],[n for n,_ in new.named_parameters()])
  opt=P.upgrade_legacy_optimizer_state(cp['optimizer'],[n for n,_ in old.named_parameters()])
  self.assertEqual({int(v['step']) for v in opt['state'].values()},{31280})
  self.assertEqual(P.GOAL_DIM,1001);self.assertEqual(P.VALUE_DIM,1666)
  self.assertTrue(torch.equal(new.encoder[0].weight[:,:1000],old.encoder[0].weight))
  self.assertEqual(int(torch.count_nonzero(new.encoder[0].weight[:,1000])),0)
  self.assertFalse(torch.cuda.is_initialized())
