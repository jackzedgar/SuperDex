import unittest,json,tempfile
from pathlib import Path
import numpy as np
from a1_final_aggregation import recompute,pair_uncertainty,preflight
class Tests(unittest.TestCase):
 def fixture(self):
  d=dict(ids=np.array([[i,0,0] for i in range(4)]),position_mm=np.array([1.,2.,3.,4.]),orientation_deg=np.ones(4),tasks=np.array(['a']*4),objects=np.array(['o']*4),strata=np.array(['s']*4))
  for name in ['free','onset','sustained','break_contact','slip','switch']:d['phase_'+name]=np.array([True,False,True,False])
  for b in ['persistence','constant_velocity','gravity']:
   for c in ['position_mm','orientation_deg']:d['baseline_'+b+'_'+c]=np.ones(4)
  return d
 def test_recompute_and_missing_population(self):
  d=self.fixture();d['phase_slip'][:]=False;r=recompute(d,{})
  self.assertEqual(r['overall']['position_median_mm'],2.5);self.assertEqual(r['phases']['slip']['n'],0);self.assertIsNone(r['phases']['slip']['position_p90_mm'])
 def test_pairing_enforces_order(self):
  d=self.fixture();b={k:v.copy() for k,v in d.items()};b['ids']=b['ids'][::-1]
  with self.assertRaises(AssertionError):pair_uncertainty(d,b,list('abcd'),list('aabb'),resamples=1000)
 def test_family_units_and_identical_pair(self):
  d=self.fixture();r=pair_uncertainty(d,d,list('abcd'),list('aabb'),resamples=1000)['overall']
  self.assertEqual(r['initialization_family']['clusters'],2);self.assertEqual(r['episode']['clusters'],4)
  self.assertEqual(r['initialization_family']['paired_W1_minus_W0']['percentile95'],[[0.,0.]]*5)
 def test_duplicate_windows_and_nonfinite_rejected(self):
  d=self.fixture();d['ids'][1]=d['ids'][0]
  with self.assertRaises(AssertionError):recompute(d,{})
  d=self.fixture();d['position_mm'][0]=np.nan
  with self.assertRaises(AssertionError):recompute(d,{})
 def test_missing_six_results_rejected_before_any_array_read(self):
  with tempfile.TemporaryDirectory(prefix='a1_final_test_',dir=Path(__file__).resolve().parent) as tmp:
   p=Path(tmp)/'decision.json';p.write_text(json.dumps(dict(status='FROZEN_BEFORE_LOCKED_TEST',checkpoints=list(range(6)),checkpoint_sha256s=list(range(6)))))
   with self.assertRaises(AssertionError):preflight(Path(tmp)/'missing_manifest.json',p,[Path(tmp)/'missing_evaluation']*5)
if __name__=='__main__':unittest.main()
