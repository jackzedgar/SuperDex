"""Bounded CPU-only candidate preprocessing; preserves existing benchmark assets."""
import getpass,hashlib,json,os,signal,socket,subprocess,time,traceback
from pathlib import Path
R=Path(__file__).resolve().parents[1]
NAME='reference_collision_repair_20261101_003'
RUN=R/'runs/a1_full_20261028'/NAME
REG=R/'reports/a1_collision_retarget_registration_v3_20261101.json'
CONFIG=R/'configs/a1_collision_retarget_candidates_v3_20261101.json'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');t.replace(p)
def identity(pid):
 p=Path('/proc')/str(pid)/'stat'
 if not p.exists():return None
 v=p.read_text();parts=v[v.rfind(')')+2:].split();return dict(pid=pid,start_ticks=parts[19],state=parts[0])
def verify_old(reg):
 for name,h in reg['protected_hashes'].items():assert sha(R/name)==h,('Protected artifact changed',name)

def main():
 assert (socket.gethostname(),getpass.getuser())==('Lambda','youran')
 assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
 os.nice(10)
 reg=json.loads(REG.read_text());config=json.loads(CONFIG.read_text())
 assert sha(CONFIG)==reg['candidate_manifest_sha256'] and len(config['candidates'])==4
 for name,h in reg['private_sources'].items():assert sha(R/name)==h,name
 assert not (RUN/'receipt.json').exists(),'Never repeat a started attempt'
 started=time.time();rows=[];child=None;child_id=None
 receipt=dict(name=NAME,status='running',supervisor=identity(os.getpid()),started=started,GPU_used=False,physical_steps=0,neural_optimizer_steps=0,old_probe40_changed=False,rows=rows)
 write(RUN/'receipt.json',receipt)
 try:
  verify_old(reg)
  for index,row in enumerate(config['candidates']):
   target=R/'data/a1_processed/tasks'/row['task_id']
   assert not target.exists(),'Each new candidate has a new task directory'
   receipt.update(current_task=row['task_id'],current_index=index);write(RUN/'receipt.json',receipt)
   command=[str(R/'.venv-mjw/bin/python'),'collision_retarget_v3_scripts_20261101/repair_reference_collision_v3.py','--config',str(CONFIG),'--index',str(index)]
   env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONNOUSERSITE='1',PYTHONUTF8='1')
   begin=time.monotonic()
   with (RUN/(row['task_id']+'.log')).open('x') as log:
    child=subprocess.Popen(command,cwd=str(R),env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    child_id=identity(child.pid);assert child_id
    receipt['child']=child_id;write(RUN/'receipt.json',receipt)
    reason='completed'
    while child.poll() is None:
     receipt['seconds']=time.time()-started;receipt['current_seconds']=time.monotonic()-begin;write(RUN/'receipt.json',receipt)
     if time.monotonic()-begin>600:
      assert identity(child.pid)['start_ticks']==child_id['start_ticks']
      os.killpg(child.pid,signal.SIGTERM)
      try:child.wait(timeout=5)
      except subprocess.TimeoutExpired:
       assert identity(child.pid)['start_ticks']==child_id['start_ticks'];os.killpg(child.pid,signal.SIGKILL);child.wait()
      reason='CPU_wall_limit';break
     time.sleep(2)
    rc=child.wait()
   record=dict(task_id=row['task_id'],selection_rule=row['selection_rule'],returncode=rc,reason=reason,wall_seconds=time.monotonic()-begin)
   for filename in ['qualification.json','error.json']:
    p=target/filename
    if p.exists():record[filename]=json.loads(p.read_text());record[filename+'_sha256']=sha(p)
   record['produced_files']={str(p.relative_to(R)):sha(p) for p in target.iterdir() if p.is_file()} if target.exists() else {}
   rows.append(record);child=None;child_id=None;receipt['child']=None
   verify_old(reg);write(RUN/'receipt.json',receipt)
  receipt.update(status='finished',reason='all_registered_candidates_attempted',seconds=time.time()-started,original_artifact_hashes_verified=len(reg['protected_hashes']),all_preprocessing_completed=all(r['returncode']==0 for r in rows),physical_qualification=False,formal_qualification=False)
 except BaseException:
  receipt.update(status='failed',reason='supervisor_exception',traceback=traceback.format_exc(),seconds=time.time()-started)
  if child is not None and child.poll() is None:
   assert identity(child.pid)['start_ticks']==child_id['start_ticks'];os.killpg(child.pid,signal.SIGTERM)
   try:child.wait(timeout=5)
   except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
  raise
 finally:write(RUN/'receipt.json',receipt)

if __name__=='__main__':main()
