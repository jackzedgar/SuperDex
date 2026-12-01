import copy,unittest
from a1_lownoise_learningrate_budget import ARMS,PHASE,scoped_registry
class ComparisonBudgetTests(unittest.TestCase):
 def request(self,arm):
  return dict(name='reference_lownoise_learningrate_'+arm+'_20261031_001',node='1202b',gpu=ARMS[arm],phase=PHASE,limit_seconds=12600,max_process_gpu_mib=8192,free_gpu_floor_mib=8192,command=['lownoise_learningrate_scripts_20261031/train_a1_reference_lownoise_learningrate.py','--config','configs/a1_reference_lownoise_learningrate_'+arm+'_20261031.json'])
 def test_exact_single_arm_receive_bounded_scope_without_mutating_registry(self):
  registry={'maximum_single_validation_seconds':2700,'global_cap_seconds':1188000,'nodes':{'1202b':{'account':'sun1245'}}};before=copy.deepcopy(registry)
  for arm in ARMS:
   result=scoped_registry(registry,self.request(arm));self.assertEqual(result['maximum_single_validation_seconds'],12600);self.assertEqual(result['global_cap_seconds'],1188000)
  self.assertEqual(registry,before)
 def test_other_jobs_nodes_gpus_durations_and_commands_rejected(self):
  for key,value in [('name','unregistered'),('node','source'),('gpu',3),('phase','implementation'),('limit_seconds',14401),('max_process_gpu_mib',16384),('free_gpu_floor_mib',4096),('command',['different.py'])]:
   r=self.request('lr1e5');r[key]=value
   with self.assertRaises(AssertionError):scoped_registry({'maximum_single_validation_seconds':2700},r)
if __name__=='__main__':unittest.main()
