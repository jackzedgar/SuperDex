import unittest,copy
import numpy as np
from a1_reference_reset_schedule import draw_reference_reset

class ResetScheduleTests(unittest.TestCase):
 def test_uniform_arm_preserves_original_random_stream(self):
  a=np.random.default_rng(42);b=np.random.default_rng(42);mix=np.random.default_rng(43)
  for _ in range(1000):
   phase=int(b.integers(248));seed=int(b.integers(2**31));r=draw_reference_reset(a,mix,249,0,False,set());self.assertEqual((r['phase'],r['seed'],r['memory']),(phase,seed,'velocity_consistent'))
  self.assertEqual(a.bit_generator.state,b.bit_generator.state)
 def test_arms_share_seed_stream_and_mixture_decisions(self):
  rngs=[np.random.default_rng(44) for _ in range(3)];mixes=[np.random.default_rng(45) for _ in range(3)]
  for _ in range(1000):
   a,b,c=[draw_reference_reset(r,m,99,p,orig,{280046,280047,280048,280049}) for r,m,p,orig in zip(rngs,mixes,[0,.5,.5],[False,False,True])]
   self.assertEqual(a['seed'],b['seed']);self.assertEqual(b['seed'],c['seed']);self.assertEqual(b['phase'],c['phase']);self.assertEqual(b['forced_phase0'],c['forced_phase0']);self.assertEqual(c['memory'],'original' if c['phase']==0 else 'velocity_consistent')
 def test_reserved_seed_redraw_preserves_phase(self):
  class R:
   def __init__(self):self.values=iter([17,280046,280049,77])
   def integers(self,*args):return next(self.values)
  class M:
   def random(self):return .75
  r=draw_reference_reset(R(),M(),99,.5,True,{280046,280049});self.assertEqual((r['phase'],r['seed'],r['seed_rejections']),(17,77,2));self.assertEqual(r['memory'],'velocity_consistent')
 def test_probability_one_and_two_frame_task(self):
  for n in [2,99,654]:
   r=draw_reference_reset(np.random.default_rng(10),np.random.default_rng(11),n,1,True,set());self.assertEqual((r['phase'],r['memory']),(0,'original'))
 def test_invalid_schedules_rejected(self):
  for n,p in [(1,.5),(99,-.1),(99,1.1)]:
   with self.assertRaises(ValueError):draw_reference_reset(np.random.default_rng(1),np.random.default_rng(2),n,p,True,set())
if __name__=='__main__':unittest.main()
