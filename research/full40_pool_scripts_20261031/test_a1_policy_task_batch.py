"""CPU tests include actual frozen40 references; no physical rollouts or test data."""
import json,unittest
from pathlib import Path
import torch
from a1_policy_task_batch import PolicyTaskBatch,balanced_task_groups
from a1_policy import policy_inputs
from a1_task_runtime import TaskTensors
R=Path(__file__).resolve().parents[1]
class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  torch.set_num_threads(1);cls.manifest=json.loads((R/'configs/a1_probe40_v1.json').read_text());cls.groups=balanced_task_groups(cls.manifest)
 def test_groups_exhaust_frozen40_once(self):
  ids=[r['task_id'] for g in self.groups for r in g];self.assertEqual(len(set(ids)),40)
  for group in self.groups:
   for stratum in self.manifest['strata']:self.assertEqual(sum(r['stratum']==stratum for r in group),2)
 def test_actual_reference_batch_matches_serial_at_different_phases(self):
  gen=torch.Generator().manual_seed(281600)
  for group in self.groups+[[r for g in self.groups for r in g]]:
   tasks=[TaskTensors(R/r['task_path'],'cpu') for r in group];batch=PolicyTaskBatch(tasks)
   for mode in ['start','mixed','last']:
    phases=torch.tensor([0 if mode=='start' else (t.length-2 if mode=='last' else (i*37+5)%(t.length-1)) for i,t in enumerate(tasks)])
    states=torch.stack([t.ref[max(0,int(p)-2):int(p)+1] if int(p)>=2 else t.ref[int(p):int(p)+1].expand(3,-1) for t,p in zip(tasks,phases)])
    actions=.1*torch.randn((len(tasks),3,52),generator=gen)*batch.mask[:,None].repeat_interleave(26,-1)
    obs,goal=policy_inputs(batch,states,actions,phases)
    for i,t in enumerate(tasks):
     a,b=policy_inputs(t,states[i:i+1],actions[i:i+1],phases[i:i+1]);torch.testing.assert_close(obs[i:i+1],a,rtol=0,atol=2e-5);torch.testing.assert_close(goal[i:i+1],b,rtol=0,atol=2e-5)
    self.assertTrue(bool(torch.isfinite(obs).all() and torch.isfinite(goal).all()))
 def test_duplicate_task_batch_rejected(self):
  t=TaskTensors(R/self.groups[0][0]['task_path'],'cpu')
  with self.assertRaises(AssertionError):PolicyTaskBatch([t]*8)
 def test_duplicate40_task_batch_rejected(self):
  t=TaskTensors(R/self.groups[0][0]['task_path'],'cpu')
  with self.assertRaises(AssertionError):PolicyTaskBatch([t]*40)
 def test_unregistered_batch_size_rejected(self):
  tasks=[TaskTensors(R/r['task_path'],'cpu') for r in self.groups[0][:7]]
  with self.assertRaises(AssertionError):PolicyTaskBatch(tasks)
if __name__=='__main__':unittest.main()
