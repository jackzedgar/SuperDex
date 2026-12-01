"""Explicit four-hour grants for the three registered matched PPO arms only.

The original short-validation registry and budget module remain unchanged.
"""
import copy,hashlib,json,time,uuid
ARMS={'lr1e5':6}
PHASE='revision25_lownoise_learningrate_continuation'

def scoped_registry(registry,request):
 arm=next((a for a in ARMS if request['name']=='reference_lownoise_learningrate_'+a+'_20261031_001'),None)
 assert arm is not None and request['node']=='1202b' and request['gpu']==ARMS[arm]
 assert request['phase']==PHASE and request['limit_seconds']==12600
 assert request['max_process_gpu_mib']==8192 and request['free_gpu_floor_mib']>=8192
 assert request['command']==['lownoise_learningrate_scripts_20261031/train_a1_reference_lownoise_learningrate.py','--config','configs/a1_reference_lownoise_learningrate_'+arm+'_20261031.json']
 result=copy.deepcopy(registry);result['maximum_single_validation_seconds']=12600
 return result

def reserve_training(request,budget):
 from a1_remote_budget import make_remote_grant,canonical_hash
 assert budget.socket.gethostname()=='Lambda' and budget.getpass.getuser()=='youran'
 R=budget.ROOT;registry=json.loads((R/'configs/a1_remote_nodes_20261030.json').read_text())
 effective=scoped_registry(registry,request)
 path=(R/request['job_registration_path']).resolve();assert path.is_relative_to(R/'reports')
 assert hashlib.sha256(path.read_bytes()).hexdigest()==request['job_registration_sha256']
 registration=json.loads(path.read_text());registered=registration['jobs'][request['name']]
 for k in ['node','gpu','gpu_uuid','phase','limit_seconds','max_process_gpu_mib','free_gpu_floor_mib','command','source_hashes']:assert registered[k]==request[k],k
 audit_path=R/registration['training_preflight_audit']
 assert hashlib.sha256(audit_path.read_bytes()).hexdigest()==registration['training_preflight_audit_sha256']
 audit=json.loads(audit_path.read_text());assert audit['status']=='FULL40_SINGLE_WORKER_PPO_PREFLIGHT_CPU_AUDIT_PASS' and audit['updates']==30 and audit['new_controls']==61440 and audit['final_Adam_steps']==27080
 c=json.loads((R/request['command'][2]).read_text())
 parent_audit=json.loads((R/registration['parent_terminal_audit']).read_text())
 assert hashlib.sha256((R/registration['parent_terminal_audit']).read_bytes()).hexdigest()==registration['parent_terminal_audit_sha256']
 assert parent_audit['status']=='REFERENCE_COMPARISON_ARM_TERMINAL_CPU_AUDIT_PASS' and parent_audit['final_Adam_steps']==31280
 assert c['parent_sha256']==registration['parent_checkpoint_sha256']
 for rel,h in request['source_hashes'].items():
  p=(R/rel).resolve();assert p.is_relative_to(R) and hashlib.sha256(p.read_bytes()).hexdigest()==h,rel
 from a1_lownoise_learningrate_configuration import validate_configuration
 validate_configuration(c)
 c=json.loads((R/request['command'][2]).read_text());assert not c['smoke'] and c['updates']==240 and c['workers']==1
 grant=budget.mutate(lambda ledger:make_remote_grant(request,ledger,budget.PHASES,effective,time.time(),uuid.uuid4().hex))
 directory=budget.RUN/'remote_grants';directory.mkdir(exist_ok=True);destination=directory/(grant['name']+'.json');assert not destination.exists();budget.atomic(destination,grant)
 return dict(grant=grant,grant_sha256=canonical_hash(grant),path=str(destination.relative_to(R)))
