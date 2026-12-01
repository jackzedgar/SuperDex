import ast,unittest,tempfile,json,hashlib,shutil,threading,time
from pathlib import Path

source=Path(__file__).resolve().parents[1]/'scripts/train_a1_shared_collector.py'
class BudgetStopTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory(dir=Path(__file__).parent);self.out=Path(self.tmp.name);(self.out/'ipc').mkdir()
  self.checkpoint=dict(controls=1662123,iteration=812,bands={},formal=True)
  self.ns=dict(stop=False,time=time,json=json,hashlib=hashlib,shutil=shutil,load=lambda p:self.checkpoint,write=lambda p,v:p.write_text(json.dumps(v)))
  module=ast.parse(source.read_text());nodes=[n for n in module.body if isinstance(n,ast.FunctionDef) and n.name in ['halt','wait','expected_signal_interruption','commit_bounded_stop']]
  exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),self.ns)
  (self.out/'checkpoint_latest.pt').write_bytes(b'last committed policy optimizer and generator')
  (self.out/'ipc/updated_0000811.json').write_text(json.dumps(dict(controls=1662123)))
 def tearDown(self):self.tmp.cleanup()
 def test_signal_during_wait_preserves_common_checkpoint_and_pending_rollouts(self):
  (self.out/'ipc/rollout_0000812_rank0.pt').write_bytes(b'uncommitted')
  timer=threading.Timer(.03,self.ns['halt']);timer.start()
  try:
   with self.assertRaises(InterruptedError) as caught:self.ns['wait'](self.out/'missing',self.out)
  finally:timer.join()
  self.assertTrue(self.ns['expected_signal_interruption'](caught.exception,self.out))
  self.ns['commit_bounded_stop'](self.out,15989)
  self.assertEqual((self.out/'checkpoint_final.pt').read_bytes(),(self.out/'checkpoint_latest.pt').read_bytes())
  self.assertTrue((self.out/'ipc/rollout_0000812_rank0.pt').exists())
  summary=json.loads((self.out/'summary.json').read_text());self.assertEqual(summary['real_controls'],1662123);self.assertEqual(summary['status'],'bounded_stop')
 def test_non_signal_peer_error_is_not_reclassified(self):
  self.assertFalse(self.ns['expected_signal_interruption'](InterruptedError('Stopped or peer failed; preserve last common checkpoint'),self.out))
 def test_fatal_peer_failure_is_not_masked_by_own_signal(self):
  self.ns['stop']=True;(self.out/'fatal_rank2.json').write_text(json.dumps(dict(error="RuntimeError('CUDA out of memory')")))
  self.assertFalse(self.ns['expected_signal_interruption'](InterruptedError('Stopped or peer failed; preserve last common checkpoint'),self.out))
 def test_other_interrupted_error_is_not_masked(self):
  self.ns['stop']=True
  self.assertFalse(self.ns['expected_signal_interruption'](InterruptedError('unrelated IO failure'),self.out))
 def test_uncommitted_latest_checkpoint_rejected(self):
  (self.out/'ipc/updated_0000811.json').write_text(json.dumps(dict(controls=1653931)))
  with self.assertRaises(AssertionError):self.ns['commit_bounded_stop'](self.out,15989)
  self.assertFalse((self.out/'summary.json').exists());self.assertFalse((self.out/'checkpoint_final.pt').exists())
 def test_stop_before_first_update_uses_initial_checkpoint(self):
  (self.out/'checkpoint_latest.pt').rename(self.out/'checkpoint_initial.pt');self.checkpoint.update(controls=1227947,iteration=600)
  self.ns['commit_bounded_stop'](self.out,60)
  self.assertEqual(json.loads((self.out/'summary.json').read_text())['real_controls'],1227947)
if __name__=='__main__':unittest.main()
