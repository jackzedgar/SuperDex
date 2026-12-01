import copy
import unittest
import torch
from a1_continuation_initialization import initialize_policy, validate_parent

class TinyPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.mean = torch.nn.Parameter(torch.tensor([.1, -.2]))
        self.logstd = torch.nn.Parameter(torch.tensor([-.9, -1.]))

class ContinuationTests(unittest.TestCase):
    def setUp(self):
        self.parent = dict(formal=True,smoke=False,controls=3202219,iteration=1564,new_updates=240,configuration=dict(run='reference_PPO_phase0_velocity_20261031_001'),optimizer=dict(state={0:dict(step=31280,exp_avg=torch.tensor([.7]))}),policy_sha256='verified-parent',policy=copy.deepcopy(TinyPolicy().state_dict()))
        self.config = dict(parent_controls=3202219,parent_iteration=1564,parent_adam_steps=31280,parent_policy_sha256='verified-parent',continuation_candidate='original_noise',initial_noise_sigma=None,updates=240,global_batch=2048,phase0_probability=.5,original_memory_at_phase0=False)
    def test_identity(self):
        policy=TinyPolicy();initialize_policy(policy,self.parent,self.config)
        self.assertTrue(all(torch.equal(v,self.parent['policy'][k]) for k,v in policy.state_dict().items()))
    def test_noise_changes_only_logstd(self):
        self.config.update(continuation_candidate='sigma0p2',initial_noise_sigma=.2)
        policy=TinyPolicy();initialize_policy(policy,self.parent,self.config)
        self.assertTrue(torch.equal(policy.mean,self.parent['policy']['mean']))
        torch.testing.assert_close(policy.logstd.exp(),torch.full((2,),.2))
        self.assertTrue(torch.equal(self.parent['policy']['logstd'],torch.tensor([-.9,-1.])))
        self.assertEqual(self.parent['optimizer']['state'][0]['step'],31280)
        self.assertEqual(float(self.parent['optimizer']['state'][0]['exp_avg'][0]),float(torch.tensor(.7)))
    def test_rejects_wrong_lineage(self):
        self.parent['configuration']['run']='different-run'
        with self.assertRaises(AssertionError):validate_parent(self.parent,self.config)
    def test_rejects_mixed_optimizer_steps(self):
        self.parent['optimizer']['state'][1]=dict(step=31279)
        with self.assertRaises(AssertionError):validate_parent(self.parent,self.config)
    def test_rejects_smoke_and_unregistered_noise(self):
        self.parent['smoke']=True
        with self.assertRaises(AssertionError):validate_parent(self.parent,self.config)
        self.parent['smoke']=False;self.config['initial_noise_sigma']=.1
        with self.assertRaises(AssertionError):validate_parent(self.parent,self.config)

if __name__=='__main__':unittest.main()
