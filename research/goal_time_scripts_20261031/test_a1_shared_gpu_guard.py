import unittest
from a1_shared_gpu_guard import other_workload_changed
class SharedGpuGuardTests(unittest.TestCase):
 def test_existing_reservation_and_own_allocations_are_allowed(self):
  self.assertFalse(other_workload_changed([{'pid':1,'memory_mib':262}],[{'pid':1,'memory_mib':262},{'pid':2,'memory_mib':7900}],2))
 def test_new_external_process_causes_yield_even_when_small(self):
  self.assertTrue(other_workload_changed([{'pid':1,'memory_mib':262}],[{'pid':1,'memory_mib':262},{'pid':3,'memory_mib':12}],2))
 def test_external_growth_and_unknown_measurement_cause_yield(self):
  for amount in [775,None]:self.assertTrue(other_workload_changed([{'pid':1,'memory_mib':262}],[{'pid':1,'memory_mib':amount}],2))
 def test_external_exit_does_not_cause_yield(self):
  self.assertFalse(other_workload_changed([{'pid':1,'memory_mib':262}],[],2))
if __name__=='__main__':unittest.main()
